#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9 §3: recuperación de la Wikipedia científica ES/EN sobre bda_wikipedia_v5.

retrieve(conn, question, mode='vector'|'fts'|'hybrid', vector_backend='exact'|'hnsw', ...)
- Todas las entradas del usuario se pasan mediante placeholders psycopg (%s).
- FTS por lengua; híbrido RRF (dos ramas y fusión en UNA sentencia SQL).
- Unidades de cita: documents.document_id (estables), no índices de chunk.
- Para baseline exacto, SET LOCAL enable_indexscan=off y EXPLAIN en la MISMA tx.
- El índice puede devolver menos de k bajo filtros; no se rellena en silencio.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
import os
import time
from typing import Any

MODEL_NAME = 'intfloat/multilingual-e5-base'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
DATABASE = 'bda_wikipedia_v5'
HNSW_INDEX = 'chunks_embedding_hnsw_cosine_lab9'
VALID_MODES = {'vector', 'fts', 'hybrid', 'crosslingual'}
VALID_BACKENDS = {'exact', 'hnsw'}
DEFAULT_RRF_K = 60
_MODEL = None


def connect():
    import psycopg
    conn = psycopg.connect(connect_timeout=15, autocommit=True)
    actual = conn.execute('SELECT current_database()').fetchone()[0]
    if actual != DATABASE:
        conn.close()
        raise RuntimeError(f'PGDATABASE={actual!r}; se requiere {DATABASE!r}. No consultar la BD equivocada.')
    return conn


def encode_query(question: str):
    """La consulta usa query:, nunca passage:. E5 devuelve vectores normalizados."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL.encode('query: ' + question, normalize_embeddings=True).tolist()


def vector_literal(vector):
    vals = list(vector)
    if len(vals) != 768 or any(not math.isfinite(float(x)) for x in vals):
        raise ValueError('El vector de consulta debe tener 768 valores reales finitos')
    return '[' + ','.join(format(float(x), '.9g') for x in vals) + ']'


def _validate(k, mode, vector_backend, candidate_k, ef_search, rrf_k, filters, iterative_scan):
    if mode not in VALID_MODES or vector_backend not in VALID_BACKENDS:
        raise ValueError(f'Modo/backend inválidos: {mode!r}/{vector_backend!r}')
    if not (1 <= k <= 100) or not (k <= candidate_k <= 1000):
        raise ValueError('Requiere 1 <= k <= candidate_k <= 1000')
    if not (10 <= ef_search <= 1000) or not (1 <= rrf_k <= 1000):
        raise ValueError('ef_search debe estar en 10..1000 y rrf_k en 1..1000')
    if iterative_scan not in {'off', 'strict_order'}:
        raise ValueError('iterative_scan debe ser off o strict_order')
    if filters is None:
        filters = {}
    if not isinstance(filters, dict):
        raise ValueError('filters debe ser diccionario')
    allowed = {'language','topic','source_category','word_count_min','word_count_max'}
    unknown = set(filters) - allowed
    if unknown:
        raise ValueError(f'Filtros desconocidos: {sorted(unknown)}')
    if 'language' in filters and filters['language'] not in {'es','en'}:
        raise ValueError('language debe ser es/en')
    if 'topic' in filters and filters['topic'] not in {'fisica','matematicas','quimica','astronomia'}:
        raise ValueError('topic no reconocido')
    for key in ('source_category',):
        if key in filters and (not isinstance(filters[key],str) or not filters[key].strip()):
            raise ValueError(f'{key} debe ser texto no vacío')
    for key in ('word_count_min', 'word_count_max'):
        if key in filters and (type(filters[key]) is not int or filters[key] < 0):
            raise ValueError(f'{key} debe ser entero no negativo')
    if filters.get('word_count_min',0) > filters.get('word_count_max',10**15):
        raise ValueError('Rango word_count invertido')
    return filters


def filter_sql(filters, c='c', d='d'):
    """Fragmentos SQL exclusivamente de una lista blanca; valores parametrizados."""
    clauses, params = [], []
    for key, expr, op in (
        ('language', f'{c}.language', '='),
        ('topic', f'{d}.topic', '='),
        ('source_category', f'{d}.source_category', '='),
        ('word_count_min', f'{d}.word_count', '>='),
        ('word_count_max', f'{d}.word_count', '<='),
    ):
        if key in filters:
            clauses.append(f'{expr} {op} %s')
            params.append(filters[key])
    return (' AND ' + ' AND '.join(clauses)) if clauses else '', params


# Source names/URLs live in documents. Baseline strategy is explicit for Lab 12.
_RESULT_COLS = "c.document_id, c.strategy_id, c.chunk_index, c.language, c.chunk_text, d.title, d.source_url, d.topic, d.source_category"
_RESULT_NAMES = ['document_id','strategy_id','chunk_index','language','chunk_text',
                 'title','source_url','topic','source_category']
_FTS_MATCH = """((c.language='es' AND c.search_vector @@ websearch_to_tsquery('pg_catalog.spanish'::regconfig, %s))
                  OR (c.language='en' AND c.search_vector @@ websearch_to_tsquery('pg_catalog.english'::regconfig, %s)))"""
_FTS_RANK = """ts_rank(c.search_vector, CASE WHEN c.language='es'
                  THEN websearch_to_tsquery('pg_catalog.spanish'::regconfig, %s)
                  ELSE websearch_to_tsquery('pg_catalog.english'::regconfig, %s) END)"""


def prepare_fts_query(question, fts_policy='strict'):
    """Strict: websearch original. OR: términos literales disyuntivos."""
    if fts_policy == 'strict':
        return question
    if fts_policy != 'or':
        raise ValueError('fts_policy debe ser strict u or')
    tokens = re.findall(r'[^\W_]+', unicodedata.normalize('NFC', question))
    unique = {}
    for token in tokens:
        unique.setdefault(token.casefold(), token)
    # Comillas impiden interpretar las palabras OR y los signos como operadores.
    return ' OR '.join('"' + token + '"' for token in unique.values())


def build_query(question, vector, mode, k, filters, candidate_k, rrf_k, fts_policy='strict'):
    fts_question = prepare_fts_query(question, fts_policy)
    where_sql, fvals = filter_sql(filters)
    base_join = 'FROM public.chunks c JOIN public.documents d ON d.document_id=c.document_id'
    if mode == 'vector':
        sql = f'''SELECT {_RESULT_COLS}, c.embedding <=> %s::vector AS score
                  {base_join} WHERE c.strategy_id=%s {where_sql}
                  ORDER BY c.embedding <=> %s::vector LIMIT %s'''
        return sql, [vector, STRATEGY, *fvals, vector, k]
    if mode == 'fts':
        sql = f'''SELECT {_RESULT_COLS}, {_FTS_RANK} AS score
                  {base_join} WHERE c.strategy_id=%s AND {_FTS_MATCH} {where_sql}
                  ORDER BY score DESC, c.document_id, c.strategy_id, c.chunk_index LIMIT %s'''
        return sql, [fts_question, fts_question, STRATEGY, fts_question, fts_question, *fvals, k]
    # RRF does not create new candidates; FULL JOIN produces the union of the two branches.
    sql = f'''
        WITH vec_candidates AS MATERIALIZED (
            SELECT c.document_id, c.strategy_id, c.chunk_index, c.embedding <=> %s::vector AS distance
            {base_join} WHERE c.strategy_id=%s {where_sql}
            ORDER BY c.embedding <=> %s::vector LIMIT %s
        ),
        vec_ranked AS (
            SELECT document_id, strategy_id, chunk_index,
                   ROW_NUMBER() OVER (ORDER BY distance, document_id, strategy_id, chunk_index) AS vr
            FROM vec_candidates
        ),
        fts_candidates AS MATERIALIZED (
            SELECT c.document_id, c.strategy_id, c.chunk_index, {_FTS_RANK} AS fscore
            {base_join} WHERE c.strategy_id=%s AND {_FTS_MATCH} {where_sql}
            ORDER BY fscore DESC, c.document_id, c.strategy_id, c.chunk_index LIMIT %s
        ),
        fts_ranked AS (
            SELECT document_id, strategy_id, chunk_index,
                   ROW_NUMBER() OVER (ORDER BY fscore DESC, document_id, strategy_id, chunk_index) AS fr
            FROM fts_candidates
        ),
        fused AS (
            SELECT COALESCE(v.document_id, f.document_id) AS document_id,
                   COALESCE(v.strategy_id, f.strategy_id) AS strategy_id,
                   COALESCE(v.chunk_index, f.chunk_index) AS chunk_index,
                   COALESCE(1.0 / (%s + v.vr), 0.0) + COALESCE(1.0 / (%s + f.fr), 0.0) AS rrf_score,
                   v.vr, f.fr
            FROM vec_ranked v FULL OUTER JOIN fts_ranked f
                USING (document_id, strategy_id, chunk_index)
        )
        SELECT {_RESULT_COLS}, fused.rrf_score AS score, fused.vr, fused.fr
        FROM fused JOIN public.chunks c USING (document_id, strategy_id, chunk_index)
                   JOIN public.documents d ON d.document_id=c.document_id
        ORDER BY fused.rrf_score DESC, c.document_id, c.strategy_id, c.chunk_index LIMIT %s
    '''
    params = [vector, STRATEGY, *fvals, vector, candidate_k,
              fts_question, fts_question, STRATEGY, fts_question, fts_question, *fvals, candidate_k,
              rrf_k, rrf_k, k]
    return sql, params


def _index_names(explain):
    root = explain[0] if isinstance(explain,list) else explain
    node = root.get('Plan', root)
    names = []
    def walk(n):
        if n.get('Index Name'):
            names.append(n['Index Name'])
        for p in n.get('Plans',[]):
            walk(p)
    walk(node)
    return names


def retrieve(conn, question: str, *, k=10, mode='hybrid', filters=None,
             vector_backend='exact', candidate_k=50, ef_search=20,
             iterative_scan='off', rrf_k=DEFAULT_RRF_K,
             query_vector=None, explain=False, require_hnsw=False, fts_policy='strict',
             query_language=None):
    """Devuelve chunks con document_id, source_url y score; opcionalmente EXPLAIN.

    La búsqueda exacta se fuerza mediante SET LOCAL dentro de la misma transacción.
    HNSW puede infra-devolver bajo filtros: no se rellenan resultados en silencio.
    """
    if not isinstance(question,str) or not question.strip():
        raise ValueError('Pregunta vacía')
    # LAB12_CROSSLINGUAL_DISPATCH_V1
    if mode == 'crosslingual':
        from crosslingual_lab12 import retrieve_crosslingual
        return retrieve_crosslingual(
            conn, question, k=k, filters=filters, vector_backend=vector_backend,
            candidate_k=candidate_k, ef_search=ef_search, iterative_scan=iterative_scan,
            rrf_k=rrf_k, query_vector=query_vector, explain=explain,
            require_hnsw=require_hnsw, fts_policy=fts_policy, query_language=query_language)
    filters = _validate(k, mode, vector_backend, candidate_k, ef_search, rrf_k, filters, iterative_scan)
    if query_vector is not None and mode == 'fts':
        raise ValueError('FTS no acepta un embedding de consulta')
    prepare_fts_query(question, fts_policy)
    literal = vector_literal(query_vector if query_vector is not None else encode_query(question)) if mode != 'fts' else None
    sql, params = build_query(question, literal, mode, k, filters, candidate_k, rrf_k, fts_policy=fts_policy)
    t0 = time.perf_counter()
    with conn.transaction():
        if mode != 'fts':
            if vector_backend == 'exact':
                conn.execute('SET LOCAL enable_indexscan = off')
            else:
                conn.execute('SELECT set_config(\'hnsw.ef_search\', %s, true)', (str(ef_search),))
                conn.execute('SELECT set_config(\'hnsw.iterative_scan\', %s, true)', (iterative_scan,))
                if require_hnsw:
                    conn.execute('SET LOCAL enable_seqscan = off')
        plan = conn.execute('EXPLAIN (FORMAT JSON) ' + sql, params).fetchone()[0] if (explain or require_hnsw) else None
        used = _index_names(plan) if plan is not None else []
        if require_hnsw and HNSW_INDEX not in used:
            raise RuntimeError(f'EXPLAIN no usó HNSW: {used}; no atribuir resultados al índice')
        if vector_backend == 'exact' and plan is not None and HNSW_INDEX in used:
            raise RuntimeError('El plan exacto utilizó HNSW; detener evaluación')
        data = conn.execute(sql, params).fetchall()
    fields = _RESULT_NAMES + ['score'] + (['vector_rank','fts_rank'] if mode == 'hybrid' else [])
    results = [dict(zip(fields, r)) for r in data]
    return {
        'question': question, 'mode': mode, 'vector_backend': vector_backend if mode != 'fts' else None,
        'fts_policy': fts_policy if mode != 'vector' else None,
        'fts_query': prepare_fts_query(question, fts_policy) if mode != 'vector' else None,
        'filters': filters, 'k': k, 'candidate_k': candidate_k if mode == 'hybrid' else None,
        'results': results, 'count': len(results), 'latency_ms': round((time.perf_counter()-t0)*1000, 3),
        'explain': plan if explain else None, 'plan_indexes': used if plan is not None else None,
    }


if __name__ == '__main__':
    with connect() as db:
        result = retrieve(db, '¿Qué es el movimiento de precesión?', mode='hybrid', explain=True)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str)[:8000])

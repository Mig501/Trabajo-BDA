#!/usr/bin/env python3
"""Lab 8 / sección 4.1 y 4.2: smoke tests de E5 vs PostgreSQL.

SOLO LECTURA: no modifica documentos, chunks ni ingestion_runs.
Verifica autoconsulta con embedding regenerado desde el texto guardado,
convención query/passage y empates por texto idéntico.

El ranking es global (sin filtro por idioma, tema o estrategia en la búsqueda),
por distancia coseno exacta (no crea ni requiere índice vectorial).
La selección para las pruebas sí toma la estrategia baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

MODEL_NAME = 'intfloat/multilingual-e5-base'
STRATEGY_ID = 'fixed_256_no_overlap_e5_v1'
DIMENSION = 768
PREFIX_QUERY = 'query: '
PREFIX_PASSAGE = 'passage: '
INPUT_BUDGET = 256


def pgvector_literal(vector: Any) -> str:
    return '[' + ','.join(format(float(x), '.9g') for x in vector) + ']'


def stable_sort_key(seed: int, document_id: str, chunk_index: int) -> str:
    key = f'{seed}|{document_id}|{chunk_index}'
    return hashlib.sha256(key.encode('utf-8')).hexdigest()


def select_examples(conn: Any, count_per_language: int, seed: int) -> list[dict]:
    # Se selecciona por estrategia, pero la búsqueda posterior es global.
    rows = conn.execute('''
      SELECT document_id, chunk_index, language, chunk_text, input_token_count
      FROM chunks
      WHERE strategy_id = %s
      ORDER BY document_id, chunk_index
    ''', (STRATEGY_ID,)).fetchall()
    selected: list[dict] = []
    for lang in ('es', 'en'):
        lang_rows = [r for r in rows if r[2] == lang]
        if len(lang_rows) < count_per_language:
            raise RuntimeError(f'No hay {count_per_language} chunks en {lang}: solo {len(lang_rows)}')
        chosen = sorted(lang_rows, key=lambda r: (stable_sort_key(seed, r[0], r[1]), r[0], r[1]))[:count_per_language]
        for doc, ix, lan, content, count in chosen:
            selected.append({'document_id': doc, 'chunk_index': int(ix), 'language': lan,
                             'chunk_text': content, 'input_token_count': int(count)})
    return selected


def vector_search(conn: Any, vector_literal: str, limit: int = 10) -> list[dict]:
    # Búsqueda exacta en TODA la tabla, sin filtros ni ANN.
    rows = conn.execute('''
      WITH query_vector AS (SELECT %s::vector AS v)
      SELECT c.document_id, c.strategy_id, c.chunk_index, c.language, c.chunk_text,
             (c.embedding <=> query_vector.v)::float8 AS cosine_distance
      FROM chunks AS c CROSS JOIN query_vector
      ORDER BY (c.embedding <=> query_vector.v), c.document_id, c.strategy_id, c.chunk_index
      LIMIT %s
    ''', (vector_literal, limit)).fetchall()
    return [{'document_id': r[0], 'strategy_id': r[1], 'chunk_index': int(r[2]),
             'language': r[3], 'chunk_text': r[4], 'distance': float(r[5])} for r in rows]


def stored_distance(conn: Any, document_id: str, chunk_index: int, vector_literal: str) -> float:
    row = conn.execute('''
      SELECT (embedding <=> %s::vector)::float8
      FROM chunks WHERE document_id=%s AND strategy_id=%s AND chunk_index=%s
    ''', (vector_literal, document_id, STRATEGY_ID, chunk_index)).fetchone()
    if not row:
        raise RuntimeError(f'Chunk no encontrado: {document_id}#{chunk_index}')
    return float(row[0])


def count_tied_text_duplicates(conn: Any, content: str) -> int:
    return int(conn.execute('SELECT count(*) FROM chunks WHERE chunk_text=%s', (content,)).fetchone()[0])


def verify_db_model(conn: Any) -> None:
    row = conn.execute('''SELECT embedding_dimension,max_seq_length,query_prefix,passage_prefix
      FROM embedding_models WHERE model_name=%s''', (MODEL_NAME,)).fetchone()
    if row != (DIMENSION, 512, PREFIX_QUERY, PREFIX_PASSAGE):
        raise RuntimeError(f'Configuración modelo en DB inesperada: {row!r}')
    row = conn.execute('''SELECT chunk_size_tokens,overlap_tokens,model_name
      FROM chunking_strategies WHERE strategy_id=%s''', (STRATEGY_ID,)).fetchone()
    if row != (INPUT_BUDGET, 0, MODEL_NAME):
        raise RuntimeError(f'Configuración de baseline inesperada: {row!r}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Lab 8, smoke test 4.1 y 4.2 (sin alterar DB)')
    parser.add_argument('--per-language', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--distance-tolerance', type=float, default=1e-4,
                        help='Distancia coseno máxima para autoconsulta')
    parser.add_argument('--tie-tolerance', type=float, default=1e-5,
                        help='Margen para aceptar empates únicamente con texto idéntico')
    parser.add_argument('--out', type=Path, default=Path('results/lab8/smoke_tests'))
    args = parser.parse_args()
    if args.per_language < 1 or args.batch_size < 1 or args.top_k < 1:
        parser.error('--per-language, --batch-size y --top-k deben ser positivos')
    if args.distance_tolerance <= 0 or args.tie_tolerance <= 0:
        parser.error('Las tolerancias deben ser positivas')
    try:
        import numpy as np
        import psycopg
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit(f'Falta dependencia en el entorno Python: {e}')

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        conn = psycopg.connect(autocommit=True, connect_timeout=15)
    except Exception as exc:
        raise SystemExit(f'No se pudo conectar con PostgreSQL: {exc}')

    try:
        verify_db_model(conn)
        examples = select_examples(conn, args.per_language, args.seed)
        print(f'Seleccionados: {len(examples)} chunks ({args.per_language} es + {args.per_language} en)')
        print('Cargando modelo:', MODEL_NAME)
        model = SentenceTransformer(MODEL_NAME)
        dim = model.get_embedding_dimension() if hasattr(model, 'get_embedding_dimension') else model.get_sentence_embedding_dimension()
        if dim != DIMENSION or int(model.max_seq_length) != 512:
            raise RuntimeError(f'Dimensión/longitud de modelo inesperada: {dim}/{model.max_seq_length}')
        for ex in examples:
            actual_count = len(model.tokenizer(PREFIX_PASSAGE + ex['chunk_text'], add_special_tokens=True,
                                               truncation=False, verbose=False)['input_ids'])
            ex['actual_token_count'] = actual_count
            if actual_count != ex['input_token_count'] or actual_count > INPUT_BUDGET:
                raise RuntimeError(f'Tokens guardados != tokens reales en {ex["document_id"]}#{ex["chunk_index"]}: '
                                   f'{ex["input_token_count"]}!={actual_count}')

        passages = [PREFIX_PASSAGE + ex['chunk_text'] for ex in examples]
        generated = model.encode(passages, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False, batch_size=args.batch_size)
        if generated.shape != (len(examples), DIMENSION) or not np.isfinite(generated).all():
            raise RuntimeError('Embeddings regenerados tienen dimensión errónea o valores no finitos')

        failures = []
        ties = []
        for i, ex in enumerate(examples):
            lit = pgvector_literal(generated[i])
            neighbors = vector_search(conn, lit, limit=max(args.top_k, 10))
            self_dist = stored_distance(conn, ex['document_id'], ex['chunk_index'], lit)
            top = neighbors[0]
            is_self_top = (top['document_id']==ex['document_id'] and
                           top['strategy_id']==STRATEGY_ID and top['chunk_index']==ex['chunk_index'])
            top_is_same_text = top['chunk_text'] == ex['chunk_text']
            tied = (not is_self_top and top_is_same_text and
                    abs(top['distance']-self_dist) <= args.tie_tolerance and
                    self_dist <= args.distance_tolerance)
            # Si el self está en primer lugar, o hay empate con texto IDENTICO y
            # la distancia al embedding recomputado es prácticamente cero, pasa.
            passed = (self_dist <= args.distance_tolerance and (is_self_top or tied))
            if not passed:
                failures.append(ex['document_id'] + '#' + str(ex['chunk_index']))
            if tied:
                ties.append(ex['document_id'] + '#' + str(ex['chunk_index']))
            ex['self_distance'] = self_dist
            ex['top_distance'] = top['distance']
            ex['top_document_id'] = top['document_id']
            ex['top_chunk_index'] = top['chunk_index']
            ex['self_top1'] = is_self_top
            ex['tie_identical_text'] = tied
            ex['identical_text_chunks_in_db'] = count_tied_text_duplicates(conn, ex['chunk_text']) if tied else 1
            ex['passed'] = passed
            ex['top10'] = [{'id':n['document_id'], 'chunk_index':n['chunk_index'],
                            'distance':round(n['distance'], 9)} for n in neighbors[:10]]
            print(f'  {ex["language"]} {ex["document_id"]}#{ex["chunk_index"]}: '
                  f'self_dist={self_dist:.9g}; top1={top["document_id"]}#{top["chunk_index"]}; '
                  f'{"EMPATE" if tied else "OK" if passed else "FALLO"}')

        # Prueba de prefijos: escoger un chunk de cada idioma para evitar una
        # prueba accidentalmente dependiente de un único contenido/idioma.
        prefix_results=[]
        for lang in ('es','en'):
            ex = next(e for e in examples if e['language']==lang)
            emb_pass = model.encode([PREFIX_PASSAGE + ex['chunk_text']], normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)[0]
            emb_query = model.encode([PREFIX_QUERY + ex['chunk_text']], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)[0]
            # Similitud geométrica entre ambos embeddings; mismo criterio que pgvector coseno.
            cos_sim = float(np.dot(emb_pass, emb_query)/(np.linalg.norm(emb_pass)*np.linalg.norm(emb_query)))
            pref_distance = max(0.0, 1.0-cos_sim)
            qneighbors = vector_search(conn, pgvector_literal(emb_query), limit=max(args.top_k, 10))
            q_rank = next((i+1 for i,n in enumerate(qneighbors)
                           if n['document_id']==ex['document_id'] and
                           n['strategy_id']==STRATEGY_ID and n['chunk_index']==ex['chunk_index']), None)
            # Si hay duplicados exactos, el fragmento podría no aparecer en el
            # top-k por el empate. Guardamos también coincidencia del contenido.
            same_text_rank = next((i+1 for i,n in enumerate(qneighbors)
                                   if n['chunk_text']==ex['chunk_text']), None)
            # El prefijo debe alterar el embedding, pero el mismo fragmento
            # (o una copia literal idéntica) debe seguir entre los 10 primeros.
            prefix_ok = pref_distance > 1e-6
            query_top_ok = q_rank is not None or same_text_rank is not None
            if not prefix_ok:
                failures.append('prefix_' + lang + '_distance_zero')
            if not query_top_ok:
                failures.append('prefix_' + lang + '_not_in_top10')
            result = {'language':lang, 'document_id':ex['document_id'], 'chunk_index':ex['chunk_index'],
                      'query_vs_passage_cosine_distance':pref_distance,
                      'query_search_self_rank_topk':q_rank,
                      'query_search_same_text_rank_topk':same_text_rank,
                      'query_top10_ids': [n['document_id'] + '#' + str(n['chunk_index']) for n in qneighbors[:10]],
                      'passed_prefix_difference':prefix_ok,
                      'passed_query_topk':query_top_ok,
                      'query_self_in_top_k':q_rank is not None,
                      'query_identical_text_in_top_k':same_text_rank is not None}
            prefix_results.append(result)
            print(f'Prefijos {lang}: distancia(query,passage)={pref_distance:.7f}; '
                  f'posición del mismo chunk en top{max(args.top_k,10)}={q_rank}')

        status = 'OK' if not failures else 'FAIL'
        report = {'status':status,'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                  'model':MODEL_NAME, 'strategy':STRATEGY_ID,
                  'sample_per_language':args.per_language,'seed':args.seed,
                  'cosine_tolerance':args.distance_tolerance,'tie_tolerance':args.tie_tolerance,
                  'retrieval':{'distance':'cosine','mode':'exact sequential search','no_filters':True},
                  'self_retrieval':{'tested':len(examples), 'passed':sum(ex['passed'] for ex in examples),
                                    'failed':len([x for x in examples if not x['passed']]),
                                    'valid_identical_text_ties':len(ties),
                                    'max_self_distance':max(ex['self_distance'] for ex in examples),
                                    'examples':examples},
                  'prefix':{'tested':len(prefix_results),'passed':sum(x['passed_prefix_difference'] and x['passed_query_topk'] for x in prefix_results),
                            'examples':prefix_results},
                  'failures':failures,
                  'notes':['No se modifica la BD. No se crean índices ni se insertan vectores.',
                           'La comparación con passage: se hace regenerando embeddings desde el chunk_text ALMACENADO.',
                           'Los empates solo se aceptan si el texto del primer resultado coincide literalmente.',
                           'La similitud query/passage debe diferir; el ranking query es informativo.']}
        outfile = args.out / 'informe_smoke_semantico.json'
        outfile.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        summary = (f'SMOKE 4.1 self-retrieval: {report["self_retrieval"]["passed"]}/{len(examples)}; '
                   f'empatan por texto idéntico: {len(ties)}; '
                   f'distancia máxima: {report["self_retrieval"]["max_self_distance"]:.9g}\n'
                   f'SMOKE 4.2 prefijos: {report["prefix"]["passed"]}/{len(prefix_results)}; '
                   f'ESTADO: {status}\n')
        print('\n'+summary, end='')
        (args.out / 'resumen_smoke_semantico.txt').write_text(summary,encoding='utf-8')
        print('Informe:', outfile)
        return 0 if not failures else 1
    finally:
        conn.close()


if __name__ == '__main__':
    sys.exit(main())

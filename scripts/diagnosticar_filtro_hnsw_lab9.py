#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9 §3.3: distinguir plan natural exacto vs HNSW controlado bajo filtro.

No cambia índices ni filas. Para el experimento controlado impide un plan
'Sort + join' al forzar el camino ANN con GUCs SOLO en la transacción.
La condición de categoría permanece en WHERE; no se limita artificialmente
el conjunto de candidatos mediante un CTE sin filtro.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from retriever_lab9 import (connect, retrieve, encode_query, vector_literal,
                            HNSW_INDEX, STRATEGY, _index_names)

FILTER = {'source_category': 'Category:Discoverers of chemical elements'}
QUESTIONS = [
    '¿Quién descubrió nuevos elementos químicos?',
    'What is the history of the periodic table?',
    'Who discovered the neutron?',
    '¿Qué es el movimiento de precesión?',
    'What chemical elements were discovered in the nineteenth century?',
    '¿Quiénes contribuyeron al descubrimiento de los elementos químicos?',
]

# NOTA: el filtro es una subconsulta escalar correlacionada, no un INNER JOIN.
# Con ello el planificador puede recorrer chunks por distancia y aplicar
# el filtro después de visitar cada candidato (como en el caso pgvector).
# La PK de documents garantiza una fila como máximo en la subconsulta.
SQL_HNSW = '''
    SELECT c.document_id, c.strategy_id, c.chunk_index,
           c.embedding <=> %s::vector AS distance
    FROM public.chunks AS c
    WHERE c.strategy_id = %s
      AND (SELECT d.source_category
             FROM public.documents AS d
            WHERE d.document_id = c.document_id) = %s
    ORDER BY c.embedding <=> %s::vector
    LIMIT %s
'''


def sql_params(vector: str, k: int, category: str):
    return [vector, STRATEGY, category, vector, k]


def compact(result: dict):
    return {
        'count': result['count'],
        'latency_ms': result['latency_ms'],
        'plan_indexes': result.get('plan_indexes'),
        'chunk_ids': [[x['document_id'], x['strategy_id'], x['chunk_index']]
                      for x in result['results']],
    }


def run_controlled(conn, vector: str, k: int, category: str,
                   *, ef_search: int, iterative_scan: str):
    """Exige evidencia de HNSW. No reetiqueta otros planes como ANN."""
    from time import perf_counter
    params = sql_params(vector, k, category)
    t0 = perf_counter()
    with conn.transaction():
        conn.execute('SET LOCAL enable_seqscan = off')
        conn.execute('SET LOCAL enable_sort = off')
        conn.execute('SELECT set_config(\'hnsw.ef_search\', %s, true)',
                     (str(ef_search),))
        conn.execute('SELECT set_config(\'hnsw.iterative_scan\', %s, true)',
                     (iterative_scan,))
        plan = conn.execute('EXPLAIN (FORMAT JSON) ' + SQL_HNSW,
                            params).fetchone()[0]
        indexes = _index_names(plan)
        if HNSW_INDEX not in indexes:
            return {'status': 'PLAN_SIN_HNSW', 'count': None,
                    'plan_indexes': indexes, 'plan': plan,
                    'note': 'No ejecutar ni atribuir esta consulta a HNSW'}
        rows = conn.execute(SQL_HNSW, params).fetchall()
    return {
        'status': 'HNSW_CONFIRMADO',
        'count': len(rows),
        'latency_ms': round((perf_counter() - t0) * 1000, 3),
        'plan_indexes': indexes,
        'chunk_ids': [list(row[:3]) for row in rows],
        'ef_search': ef_search,
        'iterative_scan': iterative_scan,
        'plan': plan,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/lab9/rag/diagnostico_filtro_hnsw.json')
    p.add_argument('--k', type=int, default=10)
    a = p.parse_args()
    if not (1 <= a.k <= 100):
        raise ValueError('k debe estar entre 1 y 100')
    category = FILTER['source_category']
    reports = []
    with connect() as db:
        idx = db.execute('''SELECT indexdef FROM pg_indexes
                            WHERE schemaname='public' AND tablename='chunks'
                              AND indexname=%s''', (HNSW_INDEX,)).fetchone()
        if not idx or 'USING hnsw' not in idx[0]:
            raise RuntimeError(f'No existe el índice HNSW {HNSW_INDEX}. '
                               'Revisa su reconstrucción antes de probar filtros.')
        eligible = db.execute('''SELECT count(*) FROM public.chunks c
            JOIN public.documents d USING (document_id)
            WHERE c.strategy_id=%s AND d.source_category=%s''',
            (STRATEGY, category)).fetchone()[0]
        if eligible < a.k:
            raise RuntimeError(f'El filtro solo selecciona {eligible} chunks (<k={a.k}).')
        print(f'Filtro: {category} | elegibles={eligible} | k={a.k}', flush=True)
        for q in QUESTIONS:
            print('Pregunta:', q, flush=True)
            v = encode_query(q)
            natural = retrieve(db, q, k=a.k, mode='vector',
                               query_vector=v, filters=FILTER,
                               vector_backend='hnsw', ef_search=20,
                               iterative_scan='off', explain=True,
                               require_hnsw=False)
            r = {'question': q, 'filter': FILTER, 'eligible_chunks': eligible,
                 'natural_planner': compact(natural)}
            print('  Plan normal:', natural['plan_indexes'],
                  '| resultados:', natural['count'], '/', a.k, flush=True)
            forced = run_controlled(db, vector_literal(v), a.k, category,
                                    ef_search=20, iterative_scan='off')
            r['hnsw_before'] = forced
            if forced['status'] != 'HNSW_CONFIRMADO':
                print('  No se pudo confirmar HNSW con el SQL de diagnóstico.', flush=True)
                reports.append(r)
                continue
            print('  HNSW confirmado, sin remedio:', forced['count'], '/', a.k,
                  flush=True)
            if forced['count'] < a.k:
                fixed = run_controlled(db, vector_literal(v), a.k, category,
                                       ef_search=200, iterative_scan='strict_order')
                r['hnsw_after_iterative'] = fixed
                print('  HNSW iterativo:', fixed['status'],
                      fixed['count'], '/', a.k, flush=True)
                exact = retrieve(db, q, k=a.k, mode='vector',
                                 query_vector=v, filters=FILTER,
                                 vector_backend='exact', explain=True)
                r['exact_reference'] = compact(exact)
                print('  Exacta con filtro:', exact['count'], '/', a.k,
                      '| índices:', exact['plan_indexes'], flush=True)
                reports.append(r)
                # Solo se documenta como resuelto cuando el remedio usa HNSW y llega a k.
                if fixed['status'] == 'HNSW_CONFIRMADO' and fixed['count'] == a.k:
                    break
            else:
                reports.append(r)
    witness = next((r for r in reports
                    if r.get('hnsw_before', {}).get('status') == 'HNSW_CONFIRMADO'
                    and r['hnsw_before']['count'] is not None
                    and r['hnsw_before']['count'] < a.k), None)
    resolved = bool(witness and witness.get('hnsw_after_iterative', {}).get('status')
                    == 'HNSW_CONFIRMADO'
                    and witness['hnsw_after_iterative']['count'] == a.k)
    status = ('FALLO_Y_REMEDIO_CONFIRMADOS' if resolved else
              'FALLO_HNSW_SIN_REMEDIO_COMPLETO' if witness else
              'NO_SE_OBSERVO_FALLO_HNSW')
    report = {
        'status': status, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'database': 'bda_wikipedia_v5', 'index': HNSW_INDEX,
        'filter': FILTER, 'k': a.k, 'eligible_chunks': eligible,
        'controlled_experiment': 'SELECT con subconsulta escalar correlacionada; '
                                 'SET LOCAL enable_seqscan=off, enable_sort=off; '
                                 'no es planificador normal de producción',
        'queries_tested': len(reports), 'example': witness, 'all_tests': reports,
    }
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                    encoding='utf-8')
    print('ESTADO:', status, '| Informe:', path, flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9 section 2: reproducible HNSW/IVFFlat build and ANN vs exact.

Uses the immutable 200-query sample and stable exact reference from section 1.
Never recomputes embeddings. Never modifies corpus rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DB_EXPECTED = 'bda_wikipedia_v5'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
INDEXES = {'hnsw': 'chunks_embedding_hnsw_cosine_lab9', 'ivfflat': 'chunks_embedding_ivfflat_cosine_lab9'}
REF_DIR = 'results/lab9/indices/referencia_exacta'
TIE_AUDIT_DIR = 'results/lab9/indices/auditoria_empates'
OUT_DIR = 'results/lab9/indices/experimentos'
QUERY_SQL = '''SELECT document_id, strategy_id, chunk_index,
                      embedding <=> %s::vector AS distance
               FROM public.chunks
               WHERE strategy_id = %s
               ORDER BY embedding <=> %s::vector
               LIMIT %s'''


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f'Se protege el resultado existente: {path}. No se sobrescribe.')
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write('\n')
    tmp.replace(path)


def read_json(path: Path):
    if not path.is_file():
        raise RuntimeError(f'No existe el archivo requerido: {path}')
    with path.open('r', encoding='utf-8-sig') as fp:
        return json.load(fp)


def connect():
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError('Falta psycopg en el entorno Python activo') from exc
    con = psycopg.connect(connect_timeout=15, autocommit=True)
    db = con.execute('SELECT current_database()').fetchone()[0]
    if db != DB_EXPECTED:
        con.close()
        raise RuntimeError(f'Base equivocada: {db!r}; se necesita {DB_EXPECTED!r}. Ajusta PGDATABASE.')
    return con


def ann_indexes(con):
    return con.execute('''
        SELECT ci.relname, am.amname, pi.indisvalid, pi.indisready,
               pg_get_indexdef(ci.oid), pg_relation_size(ci.oid)
        FROM pg_index pi
        JOIN pg_class ci ON ci.oid=pi.indexrelid
        JOIN pg_class ct ON ct.oid=pi.indrelid
        JOIN pg_namespace ns ON ns.oid=ct.relnamespace
        JOIN pg_am am ON am.oid=ci.relam
        WHERE ns.nspname='public' AND ct.relname='chunks'
          AND am.amname IN ('hnsw','ivfflat')
        ORDER BY ci.relname''').fetchall()


def check_corpus_count(con):
    n = con.execute('SELECT COUNT(*) FROM public.chunks').fetchone()[0]
    selected = con.execute('SELECT COUNT(*) FROM public.chunks WHERE strategy_id=%s', (STRATEGY,)).fetchone()[0]
    if n != 50257 or selected != n:
        raise RuntimeError(f'Corpus distinto: chunks={n}, estrategia={selected}; se esperaban 50257.')
    return n


def corpus_fingerprint(con):
    digest = hashlib.sha256()
    with con.cursor() as cur:
        cur.execute('''SELECT document_id,strategy_id,chunk_index,language
                       FROM public.chunks WHERE strategy_id=%s
                       ORDER BY language,document_id,strategy_id,chunk_index''', (STRATEGY,))
        for row in cur:
            digest.update(json.dumps(tuple(row), ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
            digest.update(b'\n')
    return digest.hexdigest()


def load_reference(con, ref_dir: Path, audit_dir: Path):
    sample = read_json(ref_dir / 'muestra_consultas_200.json')
    truth = read_json(audit_dir / 'ground_truth_exacto_k10_estable.json')
    audit = read_json(audit_dir / 'informe_empates_referencia.json')
    if audit['status'] != 'OK_REFERENCIA_DETERMINISTA':
        raise RuntimeError('La auditoría de empates no está aprobada')
    if sample['db'] != DB_EXPECTED or truth['db'] != DB_EXPECTED:
        raise RuntimeError('Archivos de referencia de otra base')
    if sample['strategy'] != STRATEGY or truth['strategy'] != STRATEGY:
        raise RuntimeError('Estrategia de fragmentación diferente')
    if sample['distance_operator'] != '<=>' or truth['distance_operator'] != '<=>':
        raise RuntimeError('La referencia no emplea coseno')
    if sample['sample_keys_sha256'] != truth['sample_keys_sha256']:
        raise RuntimeError('Las huellas de la muestra y el ground truth difieren')
    if sample['corpus_keys_sha256'] != truth['corpus_keys_sha256']:
        raise RuntimeError('Las huellas del corpus en los archivos difieren')
    if check_corpus_count(con) != sample['corpus_chunks']:
        raise RuntimeError('El tamaño del corpus ya no coincide')
    if corpus_fingerprint(con) != sample['corpus_keys_sha256']:
        raise RuntimeError('El corpus ha cambiado desde que se congelaron las consultas')
    if len(sample['queries']) != 200 or len(truth['results']) != 200 or truth['k'] != 10:
        raise RuntimeError('Se exigen 200 consultas y 10 vecinos por consulta')
    for i, (q, r) in enumerate(zip(sample['queries'], truth['results']), 1):
        if r['query_index'] != i or key(q) != key(r['query']) or len(r['neighbors']) != 10:
            raise RuntimeError(f'Muestra / referencia no alineadas en consulta {i}')
    ties = set(map(int, audit.get('queries_with_boundary_tie_or_near_tie', [])))
    return sample, truth, ties


def key(d):
    return str(d['document_id']), str(d['strategy_id']), int(d['chunk_index'])


def load_vectors(con, sample):
    vectors = []
    for q in sample['queries']:
        r = con.execute('''SELECT embedding::text FROM public.chunks
                           WHERE document_id=%s AND strategy_id=%s AND chunk_index=%s''', key(q)).fetchone()
        if r is None:
            raise RuntimeError(f'No se encuentra el chunk de consulta {key(q)}')
        vectors.append(r[0])
    return vectors


def index_plan_nodes(node):
    yield node
    for child in node.get('Plans', []):
        yield from index_plan_nodes(child)


def extract_index_plan(explain_result):
    payload = explain_result
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, list):
        payload = payload[0]
    root = payload.get('Plan', payload)
    names = [str(n.get('Index Name')) for n in index_plan_nodes(root) if n.get('Index Name')]
    return {'uses_indexes': names, 'root_node': root.get('Node Type'), 'plan': payload}


def percentile(values, p):
    vals = sorted(values)
    if not vals:
        raise ValueError('Sin tiempos')
    pos = (len(vals) - 1) * p / 100
    left = math.floor(pos)
    right = math.ceil(pos)
    return vals[left] if left == right else vals[left] * (right - pos) + vals[right] * (pos - left)


def ivf_lists(rows):
    return max(1, int(rows / 1000) if rows <= 1_000_000 else round(math.sqrt(rows)))


def ivf_values(lists):
    start = max(1, round(math.sqrt(lists)))
    values = [start, 10, 14, 20, 28, 35, 42, lists - 1]
    return sorted({v for v in values if start <= v < lists})


def hnsw_values():
    return [10, 20, 30, 40, 60, 80, 120, 160, 240, 400]


def get_index_by_kind(con, kind):
    entries = ann_indexes(con)
    if len(entries) != 1:
        raise RuntimeError('Para atribuir latencia al índice correcto debe existir exactamente '
                           f'un índice ANN en chunks; encontrados: {[(x[0],x[1]) for x in entries]}. '
                           'Mide HNSW antes de construir IVFFlat; después elimina solo el índice ya medido.')
    idx = entries[0]
    if (idx[0], idx[1]) != (INDEXES[kind], kind) or not idx[2] or not idx[3]:
        raise RuntimeError(f'Índice ANN distinto al esperado: {idx}')
    if 'vector_cosine_ops' not in idx[4]:
        raise RuntimeError('La clase de operadores del índice no es vector_cosine_ops')
    return idx


def run_build(args):
    kind = args.kind
    out = Path(args.out)
    filename = out / f'construccion_{kind}.json'
    if filename.exists():
        raise RuntimeError(f'Informe de construcción ya existente: {filename}; no sobrescribir')
    with connect() as con:
        rows = check_corpus_count(con)
        if ann_indexes(con):
            raise RuntimeError(f'Antes de construir {kind} deben retirarse los otros índices ANN medidos. '
                               f'Actuales: {[(x[0], x[1]) for x in ann_indexes(con)]}')
        old_mem = con.execute('SHOW maintenance_work_mem').fetchone()[0]
        old_workers = con.execute('SHOW max_parallel_maintenance_workers').fetchone()[0]
        notices = []
        def capture(diag):
            message = getattr(diag, 'message_primary', None) or str(diag)
            notices.append(message)
            if 'hnsw graph no longer fits' in message.lower():
                print(f'AVISO POSTGRESQL: {message}', flush=True)
        con.add_notice_handler(capture)
        if kind == 'hnsw':
            if args.maintenance_mb < 64 or args.maintenance_mb > 1536:
                raise RuntimeError('maintenance_mb debe estar en 64..1536; comprueba el --shm-size de Docker')
            con.execute("SELECT set_config('maintenance_work_mem', %s, false)", (f'{args.maintenance_mb}MB',))
            sql = (f'CREATE INDEX {INDEXES[kind]} ON public.chunks '
                   'USING hnsw (embedding vector_cosine_ops) '
                   'WITH (m = 16, ef_construction = 64)')
        else:
            lists = ivf_lists(rows)
            sql = (f'CREATE INDEX {INDEXES[kind]} ON public.chunks '
                   f'USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})')
        print(f'BASE: {DB_EXPECTED} | chunks: {rows} | índice: {kind}', flush=True)
        print(f'Antes maintenance_work_mem={old_mem}, parallel_workers={old_workers}', flush=True)
        print('SQL:', sql, flush=True)
        print('INICIO construcción (no cerrar la consola)', flush=True)
        tic = time.perf_counter()
        con.execute(sql)
        elapsed = time.perf_counter() - tic
        idx = get_index_by_kind(con, kind)
        report = {
            'status': 'OK', 'created_utc': utc_now(), 'database': DB_EXPECTED, 'rows': rows,
            'index_name': idx[0], 'method': kind, 'operator': '<=>', 'operator_class': 'vector_cosine_ops',
            'index_definition': idx[4], 'build_time_seconds': elapsed,
            'index_size_bytes': idx[5], 'index_size_mib': idx[5] / 1024**2,
            'maintenance_work_mem_before': old_mem,
            'maintenance_work_mem_during': con.execute('SHOW maintenance_work_mem').fetchone()[0],
            'max_parallel_maintenance_workers': con.execute('SHOW max_parallel_maintenance_workers').fetchone()[0],
            'postgres_version': con.execute('SHOW server_version').fetchone()[0],
            'pgvector_version': con.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],
            'notices': notices,
            'graph_memory_notice': [s for s in notices if 'hnsw graph no longer fits' in s.lower()],
            'build_parameters': {'m': 16, 'ef_construction': 64} if kind == 'hnsw' else {'lists': lists, 'rule': 'rows / 1000, rows <= 1,000,000'},
            'note': 'Tiempo medido en sesión local; no ejecutar construcciones en paralelo para comparar tiempos sin contención.'
        }
        write_json(filename, report)
        print(f'ESTADO: OK | índice={kind} | construcción={elapsed:.2f} s | tamaño={report["index_size_mib"]:.2f} MiB')
        print('Aviso de memoria HNSW:', 'SÍ' if report['graph_memory_notice'] else 'NO')
        print('Informe:', filename)


def score_neighbors(found, truth_result, tied):
    expected = {key(v) for v in truth_result['neighbors']}
    threshold = float(truth_result['neighbors'][9]['distance'])
    strict = len(set(key(v) for v in found) & expected)
    # Solo se concede crédito adicional a distancias realmente empatadas en el puesto 10.
    tie_adjusted = 0
    for candidate in found:
        if key(candidate) in expected or (tied and float(candidate['distance']) <= threshold + 1e-10):
            tie_adjusted += 1
    return strict, tie_adjusted


def benchmark(args):
    kind = args.kind
    out = Path(args.out)
    output = out / f'resumen_{kind}.json'
    latency_csv = out / f'latencias_{kind}.csv'
    if output.exists() or latency_csv.exists():
        raise RuntimeError('Ya existen resultados de medición; no se sobrescriben: '+str(output))
    if args.passes < 3:
        raise RuntimeError('Se necesitan al menos 3 pasadas: 1 calentamiento y 2 medidas')
    build = read_json(out / f'construccion_{kind}.json')
    with connect() as con:
        idx = get_index_by_kind(con, kind)
        if build.get('index_name') != idx[0]:
            raise RuntimeError('Índice actual no coincide con el informe de construcción')
        con.execute('SET default_transaction_read_only = on')
        sample, truth, ties = load_reference(con, Path(args.ref_dir), Path(args.audit_dir))
        vectors = load_vectors(con, sample)
        values = ivf_values(int(build['build_parameters']['lists'])) if kind == 'ivfflat' else hnsw_values()
        print(f'BASE: {DB_EXPECTED} | {sample["corpus_chunks"]} chunks | 200 consultas', flush=True)
        print(f'Índice único: {idx[0]} | sweep: {values} | referencia SHA: {sample["sample_keys_sha256"][:12]}...', flush=True)
        print('No se incluyen filtros; latencias de SELECT + fetchall, 1 calentamiento + 3 pasadas medidas', flush=True)
        detail = []
        values_summary = []
        for value in values:
            setting = 'ivfflat.probes' if kind == 'ivfflat' else 'hnsw.ef_search'
            con.execute('SELECT set_config(%s,%s,false)', (setting, str(value)))
            explain_samples = []
            plan_counter = Counter()
            for i, vector in enumerate(vectors, 1):
                explain = con.execute('EXPLAIN (FORMAT JSON) ' + QUERY_SQL,
                                      (vector, STRATEGY, vector, 10)).fetchone()[0]
                parsed = extract_index_plan(explain)
                found = parsed['uses_indexes']
                plan_counter['expected' if idx[0] in found else 'other'] += 1
                if i in (1, 100, 200):
                    explain_samples.append({'query_index': i, 'used_indexes': found, 'plan': parsed['plan']})
            if plan_counter['other']:
                values_summary.append({
                    'parameter': value, 'parameter_name': setting, 'status': 'PLAN_NO_USA_INDICE',
                    'plan_index_uses': plan_counter['expected'], 'plan_other_uses': plan_counter['other'],
                    'explain_examples': explain_samples,
                    'note': 'Sin medición ANN: el plan no usa el índice requerido para todas las consultas.'})
                print(f'{setting}={value}: plan distinto en {plan_counter["other"]}/200 consultas; NO contado como ANN', flush=True)
                # Normalmente ocurre con probes altos; no se falsean los tiempos como indexados.
                continue
            latencies = []
            total_hits = total_tie_hits = total_returns = 0
            for pas in range(1, args.passes + 1):
                for i, vector in enumerate(vectors, 1):
                    tick = time.perf_counter()
                    rows = con.execute(QUERY_SQL, (vector, STRATEGY, vector, 10)).fetchall()
                    elapsed = (time.perf_counter() - tick) * 1000
                    found = [{'document_id': r[0], 'strategy_id': r[1], 'chunk_index': r[2], 'distance': float(r[3])}
                             for r in rows]
                    strict, tie_adj = score_neighbors(found, truth['results'][i - 1], i in ties)
                    detail.append({
                        'method': kind, 'parameter': value, 'pass': pas,
                        'warmup': 1 if pas == 1 else 0, 'query_index': i,
                        'language': sample['queries'][i-1]['language'],
                        'elapsed_ms': round(elapsed, 6), 'returned': len(found),
                        'strict_hits': strict, 'tie_aware_hits': tie_adj,
                    })
                    if pas > 1:
                        latencies.append(elapsed)
                        total_hits += strict
                        total_tie_hits += tie_adj
                        total_returns += len(found)
                print(f'{setting}={value}, pasada {pas}/{args.passes} completada', flush=True)
            denominator = 200 * 10 * (args.passes - 1)
            result = {
                'parameter': value, 'parameter_name': setting, 'status': 'OK',
                'median_latency_ms': statistics.median(latencies), 'p95_latency_ms': percentile(latencies, 95),
                'recall_at_10': total_hits / denominator,
                'recall_at_10_tie_aware': total_tie_hits / denominator,
                'returned_total': total_returns,
                'queries_missing_results': sum(1 for r in detail if r['parameter'] == value and r['pass'] > 1 and r['returned'] != 10),
                'measurements': len(latencies), 'plan_index_uses': plan_counter['expected'],
                'plan_other_uses': 0, 'explain_examples': explain_samples,
            }
            values_summary.append(result)
            print(f'{setting}={value}: recall@10={result["recall_at_10"]:.4f} '
                  f'({result["recall_at_10_tie_aware"]:.4f} ajustado), '
                  f'mediana={result["median_latency_ms"]:.3f} ms, '
                  f'faltan resultados={result["queries_missing_results"]}', flush=True)
            if result['recall_at_10'] >= args.target and sum(x['status'] == 'OK' for x in values_summary) >= 2 and not args.full_sweep:
                print(f'OBJETIVO: recall@10 >= {args.target:.2f} alcanzado; fin del barrido.', flush=True)
                break
        if not any(x['status'] == 'OK' for x in values_summary):
            raise RuntimeError('Ningún valor utilizó el índice real; revisar EXPLAIN, NO atribuir resultados a ANN.')
        out.mkdir(parents=True, exist_ok=True)
        with latency_csv.open('w', encoding='utf-8-sig', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=['method','parameter','pass','warmup','query_index','language','elapsed_ms','returned','strict_hits','tie_aware_hits'])
            writer.writeheader()
            writer.writerows(detail)
        report = {
            'status': 'OK', 'created_utc': utc_now(), 'method': kind,
            'index': idx[0], 'index_size_bytes': idx[5],
            'operator': '<=>', 'operator_class': 'vector_cosine_ops', 'k': 10,
            'sample_size': 200, 'sample_keys_sha256': sample['sample_keys_sha256'],
            'corpus_keys_sha256': sample['corpus_keys_sha256'],
            'passes': args.passes, 'warmup_discarded': 1,
            'reference_file': str(Path(args.audit_dir) / 'ground_truth_exacto_k10_estable.json'),
            'tie_adjusted_only_query_indices': sorted(ties),
            'build_report': str(out / f'construccion_{kind}.json'),
            'full_sweep': args.full_sweep, 'target_recall': args.target,
            'values': values_summary,
            'methodology': 'Identical 200 passage embeddings and fixed exact k10; same SQL as lab 9 section 1. '
                          'EXPLAIN (FORMAT JSON) for every query and every parameter BEFORE timing. '
                          'No forced planner index use. 1 warmup pass then measured passes; per-query execute+fetchall. '
                          'Primary recall@10 is strict set overlap vs stable reference; tied boundary reported separately.'
        }
        write_json(output, report)
        print(f'ESTADO: OK | índice {kind} medido | archivo {output}', flush=True)
        print(f'Latencias detalladas: {latency_csv}', flush=True)


def compare(args):
    out = Path(args.out)
    target = args.target
    h = read_json(out / 'resumen_hnsw.json')
    v = read_json(out / 'resumen_ivfflat.json')
    hb = read_json(out / 'construccion_hnsw.json')
    vb = read_json(out / 'construccion_ivfflat.json')
    exact = read_json(Path(args.ref_dir) / 'resumen_busqueda_exacta.json')
    if h['sample_keys_sha256'] != v['sample_keys_sha256']:
        raise RuntimeError('Las muestras HNSW e IVFFlat no coinciden')
    if h['corpus_keys_sha256'] != v['corpus_keys_sha256']:
        raise RuntimeError('Los índices se midieron sobre corpus distintos')
    if exact['sample_keys_sha256'] != h['sample_keys_sha256']:
        raise RuntimeError('La muestra del baseline no coincide con las medidas ANN')
    def select(data):
        valid = [r for r in data['values'] if r['status'] == 'OK']
        meeting = [r for r in valid if r['recall_at_10'] >= target]
        return min(meeting, key=lambda x: x['parameter']) if meeting else (max(valid, key=lambda x: x['recall_at_10']) if valid else None)
    rows = [
        {'method': 'exact', 'parameters': '-', 'query_parameter': '-', 'build_seconds': 0,
         'size_mib': 0, 'median_ms': exact['exact_latency_median_ms'], 'recall_at_10': 1.0, 'meets_target': True}
    ]
    for method, d, build in [('ivfflat', v, vb), ('hnsw', h, hb)]:
        best = select(d)
        if best is None:
            raise RuntimeError(f'Sin medidas ANN válidas para {method}')
        rows.append({
            'method': method,
            'parameters': build['build_parameters'],
            'query_parameter': {best['parameter_name']: best['parameter']},
            'build_seconds': build['build_time_seconds'], 'size_mib': build['index_size_mib'],
            'median_ms': best['median_latency_ms'], 'recall_at_10': best['recall_at_10'],
            'recall_at_10_tie_aware': best['recall_at_10_tie_aware'],
            'meets_target': best['recall_at_10'] >= target,
            'speedup_vs_exact': exact['exact_latency_median_ms'] / best['median_latency_ms'],
        })
    result = {'status': 'OK', 'target': target, 'created_utc': utc_now(),
              'db': DB_EXPECTED, 'corpus_chunks': 50257, 'sample_size': 200, 'rows': rows,
              'decision': 'No automática. Elegir con recall igualado, tiempos, tamaño, construcción y uso previsto.',
              'warning': 'La latencia se midió en sesiones separadas; ejecutar en condiciones similares. '
                         'Si hay un empate k10, contrastar también recall ajustado sin sustituir el principal.'}
    write_json(out / 'comparativa_indices_lab9.json', result)
    lines = ['# Lab 9 - Comparación de índices sobre 50.257 chunks', '',
             f'Recall objetivo: **{target:.2f}**; 200 consultas fijas; distancia coseno.', '',
             '| Método | Parámetro de construcción | Tiempo (s) | Tamaño (MiB) | Parámetro consulta | Mediana (ms) | Recall@10 |',
             '|---|---|---:|---:|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {str(r['parameters'])} | {r['build_seconds']:.2f} | {r['size_mib']:.2f} | {r['query_parameter']} | {r['median_ms']:.3f} | {r['recall_at_10']:.4f} |")
    lines.extend(['', 'Las series completas están en `resumen_hnsw.json` y `resumen_ivfflat.json`;',
                  'las latencias por consulta y pasada en `latencias_*.csv`.',
                  'Los EXPLAIN muestreados están en cada valor de `resumen_*.json`.',
                  'El método exacto no requiere un índice ANN y su recall por definición es 1,00.',
                  'La decisión final requiere también las restricciones de memoria, construcción y reconstrucción del Lab 12.'])
    md = out / 'comparativa_indices_lab9.md'
    if md.exists():
        raise RuntimeError(f'Se protege el informe existente: {md}')
    md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('ESTADO: OK | comparativa creada')
    for r in rows:
        print(f"{r['method']}: {r['median_ms']:.3f} ms, recall={r['recall_at_10']:.4f}, construcción={r['build_seconds']:.1f} s, tamaño={r['size_mib']:.2f} MiB")
    print('Informe:', md)


def drop_index(args):
    if not args.confirm_drop:
        raise RuntimeError('DROP requiere --confirm-drop explícito y un informe de medida válido')
    summary_path = Path(args.out) / f'resumen_{args.kind}.json'
    summary = read_json(summary_path)
    if summary['status'] != 'OK':
        raise RuntimeError('No se elimina un índice sin medición correcta')
    with connect() as con:
        idx = get_index_by_kind(con, args.kind)
        if idx[0] != summary['index']:
            raise RuntimeError('Índice distinto al medido')
        con.execute(f'DROP INDEX public.{INDEXES[args.kind]}')
        print(f'Índice eliminado de forma explícita: {INDEXES[args.kind]}')
        print('Los 50.257 chunks y embeddings permanecen intactos; el informe está conservado.')



def exact_check(args):
    """EXPLAIN y consulta exacta en LA MISMA sesión y transacción que fuerza búsqueda exacta."""
    out = Path(args.out) / 'comprobacion_busqueda_exacta_con_indice.json'
    if out.exists():
        raise RuntimeError(f'Ya existe la comprobación: {out}')
    with connect() as con:
        sample, truth, ties = load_reference(con, Path(args.ref_dir), Path(args.audit_dir))
        vector = load_vectors(con, sample[:1])[0]
        con.execute('BEGIN')
        try:
            con.execute('SET LOCAL enable_indexscan = off')
            con.execute('SET LOCAL enable_bitmapscan = off')
            plan = extract_index_plan(con.execute('EXPLAIN (FORMAT JSON) ' + QUERY_SQL,
                                                  (vector, STRATEGY, vector, 10)).fetchone()[0])
            returned = con.execute(QUERY_SQL, (vector, STRATEGY, vector, 10)).fetchall()
            if any(name in INDEXES.values() for name in plan['uses_indexes']):
                raise RuntimeError('El plan de búsqueda exacta todavía utiliza un índice ANN')
            candidates = [{'document_id': r[0], 'strategy_id': r[1], 'chunk_index': r[2], 'distance': float(r[3])}
                          for r in returned]
            strict, tie_adj = score_neighbors(candidates, truth['results'][0], 1 in ties)
            if strict != 10 and tie_adj != 10:
                raise RuntimeError('La búsqueda forzada exacta no coincide con la referencia estable')
            settings = con.execute('SHOW enable_indexscan').fetchone()[0], con.execute('SHOW enable_bitmapscan').fetchone()[0]
        finally:
            con.execute('ROLLBACK')
    report = {
        'status': 'OK', 'created_utc': utc_now(), 'database': DB_EXPECTED,
        'session_settings': {'enable_indexscan': settings[0], 'enable_bitmapscan': settings[1]},
        'index_scan_names_in_plan': plan['uses_indexes'],
        'plan': plan['plan'], 'reference_overlap': strict, 'tie_adjusted_overlap': tie_adj,
        'note': 'SET LOCAL y EXPLAIN + SELECT fueron ejecutados en la MISMA sesión y transacción. '
                'La evaluación del laboratorio 11 deberá repetirlo dentro de su propia conexión.'
    }
    write_json(out, report)
    print('ESTADO: OK | búsqueda exacta forzada sin índice ANN')
    print('Salida:', out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=['build', 'benchmark', 'compare', 'drop', 'exact-check'], required=True)
    ap.add_argument('--kind', choices=['hnsw', 'ivfflat'])
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--ref-dir', default=REF_DIR)
    ap.add_argument('--audit-dir', default=TIE_AUDIT_DIR)
    ap.add_argument('--maintenance-mb', type=int, default=512,
                    help='Solo HNSW; verificar previamente Docker --shm-size y memoria RAM')
    ap.add_argument('--passes', type=int, default=4)
    ap.add_argument('--target', type=float, default=0.95)
    ap.add_argument('--full-sweep', action='store_true')
    ap.add_argument('--confirm-drop', action='store_true')
    a = ap.parse_args(argv)
    if a.phase not in ('compare', 'exact-check') and not a.kind:
        ap.error('--kind obligatorio para build, benchmark y drop')
    if a.phase == 'build':
        run_build(a)
    elif a.phase == 'benchmark':
        benchmark(a)
    elif a.phase == 'compare':
        compare(a)
    elif a.phase == 'drop':
        drop_index(a)
    elif a.phase == 'exact-check':
        exact_check(a)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)

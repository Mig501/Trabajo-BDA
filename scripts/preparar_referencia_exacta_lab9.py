#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9, sección 1: muestra fija de 200 chunks y referencia exacta (coseno).

Solo SELECT. No construye índices ni recalcula embeddings.
Pensado para PostgreSQL + pgvector del proyecto BDA Wikipedia científico.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_STRATEGY = "fixed_256_no_overlap_e5_v1"
DEFAULT_DB = "bda_wikipedia_v5"
SAMPLE_NAME = "muestra_consultas_200.json"
GT_NAME = "ground_truth_exacto_k10.json"
LATENCIES_NAME = "latencias_exactas.csv"
SUMMARY_NAME = "resumen_busqueda_exacta.json"


def allocate_proportional(counts: dict[str, int], n: int) -> dict[str, int]:
    """Reparto de restos mayores, estable y sin reducir la muestra total."""
    total = sum(counts.values())
    if n < 1 or total < n:
        raise ValueError(f"Tamaño de muestra no válido: {n} para {total} chunks")
    quotas = {lang: n * count / total for lang, count in counts.items()}
    assigned = {lang: math.floor(q) for lang, q in quotas.items()}
    missing = n - sum(assigned.values())
    order = sorted(counts, key=lambda x: (-(quotas[x] - assigned[x]), x))
    for lang in order[:missing]:
        assigned[lang] += 1
    if any(assigned[k] > counts[k] for k in counts):
        raise RuntimeError("No es posible muestrear sin reemplazo")
    return assigned


def canonical_key(row: tuple | list) -> tuple[str, str, int]:
    return str(row[0]), str(row[1]), int(row[2])


def key_dict(key: tuple[str, str, int]) -> dict:
    return {"document_id": key[0], "strategy_id": key[1], "chunk_index": key[2]}


def write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    temp.replace(path)


def approx_quantile(values: list[float], percentile: int) -> float:
    """Interpolación lineal usual de percentiles para distribución de latencias."""
    if not values:
        raise ValueError("Sin latencias")
    sorted_values = sorted(values)
    pos = (len(sorted_values) - 1) * percentile / 100
    left = int(math.floor(pos))
    right = int(math.ceil(pos))
    return sorted_values[left] * (right - pos) + sorted_values[right] * (pos - left) if left != right else sorted_values[left]


def connect_readonly():
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Falta psycopg: ejecuta este script en el entorno Advanced_DBs") from exc
    conn = psycopg.connect(connect_timeout=15, autocommit=True)
    # Protección contra cambios accidentales. Todas las operaciones siguientes son SELECT/SHOW.
    conn.execute("SET default_transaction_read_only = on")
    return conn


def inspect_database(conn, expected_db: str, strategy: str):
    db = conn.execute("SELECT current_database()").fetchone()[0]
    if db != expected_db:
        raise RuntimeError(
            f"Base de datos inesperada: {db!r}, se esperaba {expected_db!r}. "
            "Comprueba PGDATABASE antes de ejecutar."
        )
    ann_indexes = conn.execute(
        """
        SELECT idx.relname, am.amname
        FROM pg_index pi
        JOIN pg_class idx ON idx.oid = pi.indexrelid
        JOIN pg_class tbl ON tbl.oid = pi.indrelid
        JOIN pg_namespace ns ON ns.oid = tbl.relnamespace
        JOIN pg_am am ON am.oid = idx.relam
        WHERE ns.nspname = 'public'
          AND tbl.relname = 'chunks'
          AND am.amname IN ('hnsw', 'ivfflat')
        ORDER BY idx.relname
        """
    ).fetchall()
    if ann_indexes:
        raise RuntimeError(
            f"Ya existen índices ANN en chunks: {ann_indexes}. "
            "La sección 1 requiere una referencia exacta antes de crearlos; "
            "no borrarlos automáticamente."
        )
    counts = dict(conn.execute(
        "SELECT language, COUNT(*) FROM chunks WHERE strategy_id = %s GROUP BY language",
        (strategy,),
    ).fetchall())
    if set(counts) != {"en", "es"}:
        raise RuntimeError(f"Idiomas inesperados para la estrategia {strategy}: {counts}")
    return db, counts


def load_chunk_keys(conn, strategy: str) -> list[tuple]:
    rows = conn.execute(
        """
        SELECT document_id, strategy_id, chunk_index, language
        FROM chunks
        WHERE strategy_id = %s
        ORDER BY language, document_id, strategy_id, chunk_index
        """,
        (strategy,),
    ).fetchall()
    return [(str(d), str(s), int(i), str(lang)) for d, s, i, lang in rows]


def select_sample(rows: list[tuple], seed: int, n: int) -> tuple[list[dict], dict]:
    counts = Counter(row[3] for row in rows)
    quotas = allocate_proportional(dict(counts), n)
    rng = random.Random(seed)
    chosen = []
    for lang in sorted(quotas):
        pool = [row for row in rows if row[3] == lang]
        for d, s, idx, language in rng.sample(pool, quotas[lang]):
            chosen.append({**key_dict((d, s, idx)), "language": language})
    rng.shuffle(chosen)
    return chosen, quotas


def get_vectors(conn, sample: list[dict]) -> list[str]:
    result = []
    for index, row in enumerate(sample, 1):
        found = conn.execute(
            """SELECT embedding::text, vector_norm(embedding)
               FROM chunks
               WHERE document_id = %s AND strategy_id = %s AND chunk_index = %s""",
            (row["document_id"], row["strategy_id"], row["chunk_index"]),
        ).fetchone()
        if found is None:
            raise RuntimeError(f"Ha desaparecido el chunk muestreado: {row}")
        vec, norm = found
        if not (abs(norm - 1.0) <= 0.001):
            raise RuntimeError(f"Embedding no normalizado en la consulta {index}: norma {norm}")
        row["vector_norm"] = float(norm)
        result.append(vec)
    return result


def exact_knn(conn, strategy: str, vector_text: str, k: int) -> list[dict]:
    # La expresión ORDER BY es el operador <=> directamente, sin envoltorios.
    # Es la MISMA consulta que se usará después con índices, al cambiar el plan.
    rows = conn.execute(
        """
        SELECT document_id, strategy_id, chunk_index,
               embedding <=> %s::vector AS distance
        FROM chunks
        WHERE strategy_id = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (vector_text, strategy, vector_text, k),
    ).fetchall()
    if len(rows) != k:
        raise RuntimeError(f"Se esperaban {k} vecinos; obtenidos {len(rows)}")
    return [{**key_dict(canonical_key(row)), "distance": float(row[3])} for row in rows]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def persist_csv(path: Path, records: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["pass", "warmup", "query_index", "query_language", "elapsed_ms", "top10_equals_reference"],
        )
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/lab9/indices/referencia_exacta")
    ap.add_argument("--expected-db", default=DEFAULT_DB)
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-size", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--passes", type=int, default=4, help="1 warmup + >=2 pasadas medidas")
    ap.add_argument("--overwrite", action="store_true", help="Sobrescribe los resultados, pero no la BD")
    args = ap.parse_args(argv)
    if args.passes < 3:
        ap.error("Debe haber al menos 3 pasadas: una de calentamiento y dos medidas")
    if args.k < 1:
        ap.error("k debe ser >=1")

    out = Path(args.out)
    paths = [out / SAMPLE_NAME, out / GT_NAME, out / LATENCIES_NAME, out / SUMMARY_NAME]
    if not args.overwrite and any(path.exists() for path in paths):
        existing = [str(path) for path in paths if path.exists()]
        raise RuntimeError(
            "Los archivos de referencia ya existen: " + ", ".join(existing) +
            ". Se protege la referencia fija: usa otra ruta --out, "
            "o --overwrite solo si quieres repetir exactamente el mismo experimento."
        )

    with connect_readonly() as conn:
        db, counts = inspect_database(conn, args.expected_db, args.strategy)
        rows = load_chunk_keys(conn, args.strategy)
        if len(rows) != sum(counts.values()):
            raise RuntimeError("Discrepancia entre inventario y conteo de chunks")
        sample, quotas = select_sample(rows, args.seed, args.sample_size)
        print(f"Base: {db} | chunks: {len(rows)} | idiomas: {counts}", flush=True)
        print(f"Muestra fija: {len(sample)} | reparto: {quotas} | seed: {args.seed}", flush=True)
        print("Operador: <=> (coseno) | referencia exacta sin índices ANN", flush=True)
        print(f"Pasadas: {args.passes} (1 de calentamiento, {args.passes - 1} medidas)", flush=True)
        vectors = get_vectors(conn, sample)
        # Fingerprint de las claves completas para detectar modificaciones de corpus.
        keys_fingerprint = hashlib.sha256()
        for row in rows:
            keys_fingerprint.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            keys_fingerprint.update(b"\n")
        sample_fingerprint = hashlib.sha256()
        for item in sample:
            key = (item["document_id"], item["strategy_id"], item["chunk_index"], item["language"])
            sample_fingerprint.update(json.dumps(key, ensure_ascii=False).encode("utf-8"))
            sample_fingerprint.update(b"\n")

        out.mkdir(parents=True, exist_ok=True)
        sample_payload = {
            "purpose": "Lab 9, section 1.2 - stored passage embeddings used as queries",
            "created_utc": now_utc(),
            "db": db,
            "table": "public.chunks",
            "strategy": args.strategy,
            "distance_operator": "<=>",
            "index_operator_class": "vector_cosine_ops",
            "seed": args.seed,
            "count": len(sample),
            "k": args.k,
            "corpus_chunks": len(rows),
            "corpus_by_language": counts,
            "sample_by_language": quotas,
            "corpus_keys_sha256": keys_fingerprint.hexdigest(),
            "sample_keys_sha256": sample_fingerprint.hexdigest(),
            "queries": sample,
        }
        write_json_atomic(paths[0], sample_payload)
        latency_rows = []
        golden = []
        pass_summary = []
        ref_variations = 0
        self_missing = 0
        self_first_not = 0
        total_start = time.perf_counter()

        # Las consultas ya están mezcladas mediante el seed y mantienen el mismo
        # orden en todas las pasadas. Cronometramos el execute + fetchall, NO la
        # obtención de embeddings desde la tabla.
        for pass_number in range(1, args.passes + 1):
            pass_latencies = []
            pass_start = time.perf_counter()
            for i, (query, vector) in enumerate(zip(sample, vectors), 1):
                tic = time.perf_counter()
                neighbors = exact_knn(conn, args.strategy, vector, args.k)
                elapsed_ms = (time.perf_counter() - tic) * 1000
                pass_latencies.append(elapsed_ms)
                neighbor_keys = [canonical_key((r["document_id"], r["strategy_id"], r["chunk_index"])) for r in neighbors]
                query_key = canonical_key((query["document_id"], query["strategy_id"], query["chunk_index"]))
                if pass_number == 1:
                    if query_key not in neighbor_keys:
                        self_missing += 1
                    elif neighbor_keys[0] != query_key:
                        self_first_not += 1
                    golden.append({
                        "query_index": i,
                        "query": key_dict(query_key),
                        "language": query["language"],
                        "neighbors": neighbors,
                    })
                    matches = True
                else:
                    reference = golden[i - 1]["neighbors"]
                    ref_set = {canonical_key((n["document_id"], n["strategy_id"], n["chunk_index"])) for n in reference}
                    matches = set(neighbor_keys) == ref_set
                    if not matches:
                        ref_variations += 1
                latency_rows.append({
                    "pass": pass_number,
                    "warmup": 1 if pass_number == 1 else 0,
                    "query_index": i,
                    "query_language": query["language"],
                    "elapsed_ms": f"{elapsed_ms:.6f}",
                    "top10_equals_reference": 1 if matches else 0,
                })
                if i % 25 == 0 or i == len(sample):
                    print(
                        f"Pasada {pass_number}/{args.passes} | {i}/{len(sample)} | "
                        f"mediana parcial {statistics.median(pass_latencies):.3f} ms",
                        flush=True,
                    )
            measured_pass = pass_number != 1
            pass_summary.append({
                "pass": pass_number,
                "warmup": not measured_pass,
                "median_latency_ms": statistics.median(pass_latencies),
                "p95_latency_ms": approx_quantile(pass_latencies, 95),
                "total_elapsed_s": time.perf_counter() - pass_start,
            })
            if pass_number == 1:
                write_json_atomic(paths[1], {
                    "purpose": "Lab 9, section 1.3 - fixed exact top-k, passage embeddings",
                    "db": db,
                    "corpus_keys_sha256": keys_fingerprint.hexdigest(),
                    "sample_keys_sha256": sample_fingerprint.hexdigest(),
                    "distance_operator": "<=>",
                    "strategy": args.strategy,
                    "k": args.k,
                    "query_count": len(sample),
                    "reference_generated_from": "First (warmup) exact pass; no ANN indexes",
                    "results": golden,
                })
                print(f"Ground truth guardado en {paths[1]}", flush=True)
        persist_csv(paths[2], latency_rows)
        measured = [float(r["elapsed_ms"]) for r in latency_rows if r["warmup"] == 0]
        measured_pass_medians = [r["median_latency_ms"] for r in pass_summary if not r["warmup"]]
        summary = {
            "status": "OK",
            "db": db,
            "strategy": args.strategy,
            "cosine_operator": "<=>",
            "index_operator_class": "vector_cosine_ops",
            "corpus_chunks": len(rows),
            "corpus_language_counts": counts,
            "sample_size": len(sample),
            "sample_language_counts": quotas,
            "seed": args.seed,
            "top_k": args.k,
            "passes": args.passes,
            "warmup_discarded": 1,
            "measured_executions": len(measured),
            "exact_latency_median_ms": statistics.median(measured),
            "exact_latency_p95_ms": approx_quantile(measured, 95),
            "median_of_measured_pass_medians_ms": statistics.median(measured_pass_medians),
            "pass_stats": pass_summary,
            "total_script_benchmark_seconds": time.perf_counter() - total_start,
            "query_self_missing_from_topk": self_missing,
            "query_self_not_rank1": self_first_not,
            "exact_topk_set_variations_vs_warmup": ref_variations,
            "corpus_keys_sha256": keys_fingerprint.hexdigest(),
            "sample_keys_sha256": sample_fingerprint.hexdigest(),
            "queries_file": SAMPLE_NAME,
            "ground_truth_file": GT_NAME,
            "latencies_file": LATENCIES_NAME,
            "methodology": (
                "SQL: SELECT ... embedding <=> parameter FROM chunks "
                "WHERE strategy_id=... ORDER BY embedding <=> parameter LIMIT k. "
                "Wall-clock perf_counter around execute+fetchall, 1 warmup pass discarded, "
                "median over all timed query executions. Same query order each pass. "
                "Stored passage embeddings, not real user queries."
            ),
        }
        write_json_atomic(paths[3], summary)
        print("\nESTADO: OK | ground truth exacto y métricas guardados", flush=True)
        print(f"Consultas: {len(sample)} | idiomas: {quotas}", flush=True)
        print(f"Latencia mediana exacta: {summary['exact_latency_median_ms']:.3f} ms", flush=True)
        print(f"p95: {summary['exact_latency_p95_ms']:.3f} ms", flush=True)
        if ref_variations:
            print(
                f"AVISO: {ref_variations} top-k difieren entre pasadas exactas. "
                "Posibles empates; revisa antes de comparar recall de índices.",
                flush=True,
            )
        if self_missing or self_first_not:
            print(
                f"AVISO: autovecino fuera de top-k={self_missing}, no rank1={self_first_not}. "
                "Puede haber embeddings repetidos/empates.",
                flush=True,
            )
        for p in paths:
            print(f"Archivo: {p}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

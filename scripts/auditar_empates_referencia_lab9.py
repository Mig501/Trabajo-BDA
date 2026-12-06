#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9: audita top-10 exactos variables sin alterar muestra, mediciones ni BD.

Genera una referencia determinista únicamente si los 200 top-10 previos
son compatibles con la ordenación exacta y posibles empates de distancia.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_STRATEGY = "fixed_256_no_overlap_e5_v1"
DEFAULT_DB = "bda_wikipedia_v5"
SAMPLE = "muestra_consultas_200.json"
REFERENCE = "ground_truth_exacto_k10.json"
LATENCIES = "latencias_exactas.csv"
SUMMARY = "resumen_busqueda_exacta.json"
TOL = 1e-10  # Para clasificar cuasi-empates, NO para alterar distancias ni orden.


def key(d: dict) -> tuple[str, str, int]:
    return (str(d["document_id"]), str(d["strategy_id"]), int(d["chunk_index"]))


def key_json(d: dict) -> dict:
    return {"document_id": str(d["document_id"]), "strategy_id": str(d["strategy_id"]), "chunk_index": int(d["chunk_index"])}


def near_equal(x: float, y: float, tolerance: float = TOL) -> bool:
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tolerance


def dump_json(p: Path, data: dict) -> None:
    with p.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")


def read_json(p: Path) -> dict:
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)


def read_variations(p: Path) -> tuple[list[int], int]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    changed = [int(r["query_index"]) for r in rows if r["warmup"] == "0" and r["top10_equals_reference"] == "0"]
    return sorted(set(changed)), len(changed)


def db_fingerprint(conn, strategy: str) -> tuple[str, int, dict]:
    rows = conn.execute(
        "SELECT document_id, strategy_id, chunk_index, language "
        "FROM chunks WHERE strategy_id=%s ORDER BY language, document_id, strategy_id, chunk_index",
        (strategy,),
    ).fetchall()
    sha = hashlib.sha256()
    counts = Counter()
    for doc, strat, index, language in rows:
        counts[str(language)] += 1
        sha.update(json.dumps((str(doc), str(strat), int(index), str(language)), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        sha.update(b"\n")
    return sha.hexdigest(), len(rows), dict(counts)


def assert_preconditions(conn, sample: dict, reference: dict, strategy: str) -> dict:
    db = conn.execute("SELECT current_database()").fetchone()[0]
    if db != DEFAULT_DB:
        raise RuntimeError(f"Conectado a {db!r}, se necesita {DEFAULT_DB!r}. Ajusta PGDATABASE.")
    ann = conn.execute(
        "SELECT c.relname, am.amname FROM pg_index i "
        "JOIN pg_class c ON c.oid=i.indexrelid "
        "JOIN pg_class t ON t.oid=i.indrelid "
        "JOIN pg_namespace n ON n.oid=t.relnamespace "
        "JOIN pg_am am ON am.oid=c.relam "
        "WHERE n.nspname='public' AND t.relname='chunks' AND am.amname IN ('hnsw','ivfflat')"
    ).fetchall()
    if ann:
        raise RuntimeError(f"Hay índices ANN {ann}; no ejecutar este diagnóstico en esta etapa.")
    if sample.get("strategy") != strategy or reference.get("strategy") != strategy:
        raise RuntimeError("Estrategia de chunking distinta en los archivos de referencia")
    if sample.get("distance_operator") != "<=>" or reference.get("distance_operator") != "<=>":
        raise RuntimeError("La referencia no emplea coseno <=>")
    if sample.get("sample_keys_sha256") != reference.get("sample_keys_sha256"):
        raise RuntimeError("Las huellas de la muestra y el ground truth NO coinciden")
    fingerprint, n, by_lang = db_fingerprint(conn, strategy)
    if fingerprint != sample.get("corpus_keys_sha256") or fingerprint != reference.get("corpus_keys_sha256"):
        raise RuntimeError("El inventario actual de chunks difiere del utilizado para crear la referencia")
    if len(sample["queries"]) != 200 or len(reference["results"]) != 200 or reference.get("k") != 10:
        raise RuntimeError("Se esperaba muestra de 200 consultas y ground truth con k=10")
    for i, (q, r) in enumerate(zip(sample["queries"], reference["results"]), 1):
        if r["query_index"] != i or key(q) != key(r["query"]) or len(r["neighbors"]) != 10:
            raise RuntimeError(f"Incoherencia de claves de consulta en posición {i}")
    return {"db": db, "chunks": n, "language_counts": by_lang, "corpus_keys_sha256": fingerprint}


def load_vector(conn, q: dict) -> str:
    row = conn.execute(
        "SELECT embedding::text FROM chunks WHERE document_id=%s AND strategy_id=%s AND chunk_index=%s",
        key(q),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"No se encuentra la consulta {key(q)}")
    return str(row[0])


def exact_deterministic(conn, vector: str, strategy: str, limit: int = 11) -> list[dict]:
    # Solo para construir/diagnosticar la REFERENCIA EXACTA. NO añadir
    # claves secundarias a las consultas ANN: podrían impedir usar el índice.
    rows = conn.execute(
        "SELECT document_id, strategy_id, chunk_index, embedding <=> %s::vector AS distance "
        "FROM chunks WHERE strategy_id=%s "
        "ORDER BY embedding <=> %s::vector, document_id, strategy_id, chunk_index LIMIT %s",
        (vector, strategy, vector, limit),
    ).fetchall()
    return [{"document_id": str(d), "strategy_id": str(s), "chunk_index": int(i), "distance": float(dist)}
            for d, s, i, dist in rows]


def exact_distance_of_key(conn, vector: str, candidate: dict) -> float:
    row = conn.execute(
        "SELECT embedding <=> %s::vector FROM chunks "
        "WHERE document_id=%s AND strategy_id=%s AND chunk_index=%s",
        (vector, *key(candidate)),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"No se encuentra el vecino original {key(candidate)}")
    return float(row[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", default="results/lab9/indices/referencia_exacta")
    parser.add_argument("--out", default="results/lab9/indices/auditoria_empates")
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY)
    args = parser.parse_args(argv)
    source = Path(args.ref_dir)
    dest = Path(args.out)
    if not all((source / n).is_file() for n in (SAMPLE, REFERENCE, LATENCIES, SUMMARY)):
        raise RuntimeError(f"Faltan archivos originales en {source}; no los regenere ni modifique")
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"La carpeta de salida {dest} no está vacía; no sobrescribir resultados")
    sample = read_json(source / SAMPLE)
    original = read_json(source / REFERENCE)
    discrepant, variation_count = read_variations(source / LATENCIES)

    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Se necesita psycopg en Advanced_DBs") from exc

    with psycopg.connect(connect_timeout=15, autocommit=True) as conn:
        conn.execute("SET default_transaction_read_only = on")
        checked = assert_preconditions(conn, sample, original, args.strategy)
        print(f"Base: {checked['db']} | {checked['chunks']} chunks | muestra intacta: 200", flush=True)
        print(f"Variaciones registradas: {variation_count} en {len(discrepant)} consultas: {discrepant}", flush=True)
        new_results = []
        audit_rows = []
        serious = []
        ties = []
        for i, (q, old) in enumerate(zip(sample["queries"], original["results"]), 1):
            vector = load_vector(conn, q)
            ranked = exact_deterministic(conn, vector, args.strategy, 11)
            if len(ranked) != 11:
                raise RuntimeError(f"Menos de 11 vecinos en consulta {i}")
            dist10, dist11 = ranked[9]["distance"], ranked[10]["distance"]
            strict_tie = dist10 == dist11
            near_tie = near_equal(dist10, dist11)
            canonical = ranked[:10]
            canon_keys = {key(v) for v in canonical}
            old_keys = {key(v) for v in old["neighbors"]}
            outside = [n for n in old["neighbors"] if key(n) not in canon_keys]
            invalid_original = []
            for item in outside:
                actual_distance = exact_distance_of_key(conn, vector, item)
                if actual_distance > dist10 + TOL:
                    invalid_original.append({"key": key_json(item), "stored_distance": item.get("distance"), "current_distance": actual_distance})
            if invalid_original:
                serious.append(i)
            if near_tie:
                ties.append(i)
            if i in discrepant or near_tie or outside:
                audit_rows.append({
                    "query_index": i,
                    "query": key_json(q),
                    "variation_recorded": i in discrepant,
                    "rank10_distance": dist10,
                    "rank11_distance": dist11,
                    "rank11_minus_rank10": dist11 - dist10,
                    "strict_tie_at_boundary": strict_tie,
                    "near_tie_at_boundary_tol_1e_10": near_tie,
                    "previous_vs_canonical_overlap": len(canon_keys & old_keys),
                    "previous_only_neighbors": [key_json(x) for x in outside],
                    "invalid_previous_neighbors": invalid_original,
                    "canonical_rank10": key_json(ranked[9]),
                    "canonical_rank11": key_json(ranked[10]),
                })
            new_results.append({
                "query_index": i,
                "query": key_json(q),
                "language": q["language"],
                "neighbors": canonical,
            })
            if i % 25 == 0:
                print(f"Auditoría: {i}/200", flush=True)
    # Emite auditoría tanto si hay empates como si aparece una inconsistencia.
    dest.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "REQUIERE_REVISION" if serious else "OK_REFERENCIA_DETERMINISTA",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "db": checked["db"],
        "corpus_keys_sha256": checked["corpus_keys_sha256"],
        "sample_keys_sha256": sample["sample_keys_sha256"],
        "original_ground_truth_file": str(source / REFERENCE),
        "original_latency_file": str(source / LATENCIES),
        "variation_executions": variation_count,
        "queries_with_variations": discrepant,
        "queries_with_boundary_tie_or_near_tie": ties,
        "queries_with_original_neighbor_outside_top10_not_explained_by_tie": serious,
        "tolerance_for_diagnostic_only": TOL,
        "observations": audit_rows,
        "notes": [
            "El criterio principal es igualdad exacta de distancia en los puestos 10 y 11.",
            "La tolerancia 1e-10 se usa solo para diagnosticar cuasi-empates, no cambia el ranking.",
            "La referencia estable añade desempate (document_id,strategy_id,chunk_index) únicamente en búsqueda EXACTA.",
            "No añadir ORDER BY secundario a las consultas ANN sin comprobar EXPLAIN: podría impedir el uso del índice.",
            "Las latencias de búsqueda exacta originales NO se recalculan ni se sobrescriben.",
        ],
    }
    dump_json(dest / "informe_empates_referencia.json", report)
    print(f"Empates/cuasi-empates en frontera k=10: {len(ties)} | inconsistencias: {len(serious)}", flush=True)
    for item in audit_rows:
        if item["variation_recorded"] or item["invalid_previous_neighbors"]:
            print(
                f"Consulta {item['query_index']}: d10={item['rank10_distance']:.12f}, "
                f"d11={item['rank11_distance']:.12f}, "
                f"empate_exacto={item['strict_tie_at_boundary']}, "
                f"solapamiento={item['previous_vs_canonical_overlap']}/10",
                flush=True,
            )
    if serious:
        print("ESTADO: REQUIERE_REVISION | No se genera un ground truth nuevo", flush=True)
        print(f"Informe: {dest / 'informe_empates_referencia.json'}", flush=True)
        return 2
    stable = {
        "purpose": "Lab 9, section 1.3 - deterministic exact top-10 of the SAME 200 queries",
        "db": checked["db"],
        "corpus_keys_sha256": checked["corpus_keys_sha256"],
        "sample_keys_sha256": sample["sample_keys_sha256"],
        "distance_operator": "<=>",
        "strategy": args.strategy,
        "k": 10,
        "query_count": 200,
        "reference_generated_from": (
            "Exact cosine search, no ANN; ties ordered by "
            "document_id,strategy_id,chunk_index; original latencies preserved"
        ),
        "original_ground_truth_file": str(source / REFERENCE),
        "results": new_results,
    }
    dump_json(dest / "ground_truth_exacto_k10_estable.json", stable)
    print("ESTADO: OK | ground truth determinista generado sin cambiar la muestra", flush=True)
    print(f"Informe: {dest / 'informe_empates_referencia.json'}", flush=True)
    print(f"Referencia: {dest / 'ground_truth_exacto_k10_estable.json'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, KeyError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
"""Extrae un subcorpus compatible con el preflight estricto de Lab 8.

No cambia textos, identificadores, modelo, chunking ni PostgreSQL.
Solo prepara una PROPUESTA de exclusión auditable de los documentos
que fallaron en el preflight completo; requiere revisión del usuario.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

EXPECTED_SOURCE_SHA = "66aea6c37bcc1349d61d897b157d15e3b7a5da22b08c8bee59dacce248f2616f"
EXPECTED_FAILURES = {"wiki:en:33888515", "wiki:en:49649202", "wiki:es:7331999"}
EXPECTED_DOCS = 6992
MIN_CHUNKS = 50000


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl"))
    parser.add_argument("--preflight", type=Path, default=Path("results/lab8/preflight_v5/preflight_chunking_full.json"))
    parser.add_argument("--out", type=Path, default=Path("data/lab8/preparacion_v5_compatible"))
    args = parser.parse_args()

    actual_source_sha = digest_file(args.corpus)
    if actual_source_sha != EXPECTED_SOURCE_SHA:
        raise SystemExit(f"ERROR: el corpus no es la versión v5 aprobada: {actual_source_sha}")
    report = json.loads(args.preflight.read_text(encoding="utf-8"))
    if report.get("input_sha256") != EXPECTED_SOURCE_SHA:
        raise SystemExit("ERROR: el preflight no corresponde a esta versión exacta del corpus")
    errors = report.get("failures", [])
    ids = {x["document_id"] for x in errors}
    if len(errors) != len(ids) or ids != EXPECTED_FAILURES:
        raise SystemExit(f"ERROR: se esperaban exclusivamente 3 IDs fallidos; encontrados: {sorted(ids)}")
    metrics = report.get("metrics", {})
    if (report.get("documents_selected") != EXPECTED_DOCS or
        metrics.get("documents_valid") != EXPECTED_DOCS - len(ids) or
        metrics.get("chunks_valid", 0) < MIN_CHUNKS):
        raise SystemExit(f"ERROR: cifras del preflight incompatibles: {metrics}")

    out_lines = []
    found = {}
    counts = Counter()
    all_ids = set()
    with args.corpus.open("r", encoding="utf-8", newline="") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            ident = doc["document_id"]
            if ident in all_ids:
                raise SystemExit(f"ERROR: documento duplicado: {ident}")
            all_ids.add(ident)
            if ident in ids:
                found[ident] = {"title": doc.get("title"), "language": doc["language"],
                                "reason": next(e["error"] for e in errors if e["document_id"] == ident)}
            else:
                out_lines.append(line if line.endswith("\n") else line + "\n")
                counts[doc["language"]] += 1
    if len(all_ids) != EXPECTED_DOCS or len(found) != len(ids):
        raise SystemExit("ERROR: faltan documentos o IDs excluidos respecto al preflight")

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "documentos_lab8.jsonl"
    # No sobrescribir una versión distinta sin intervención explícita.
    if target.exists():
        existing = digest_file(target)
        wanted = hashlib.sha256("".join(out_lines).encode("utf-8")).hexdigest()
        if existing != wanted:
            raise SystemExit("ERROR: ya existe un subcorpus diferente en la salida. No sobrescribir.")
    else:
        temp = args.out / "documentos_lab8.jsonl.tmp"
        with temp.open("w", encoding="utf-8", newline="") as f:
            f.writelines(out_lines)
        temp.replace(target)

    final_hash = digest_file(target)
    meta = {
        "status": "PROPUESTA_PENDIENTE_APROBACION",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(args.corpus),
        "source_sha256": actual_source_sha,
        "subcorpus_path": str(target),
        "subcorpus_sha256": final_hash,
        "documents_before": EXPECTED_DOCS,
        "documents_after": len(out_lines),
        "by_language": dict(counts),
        "excluded": found,
        "preflight_chunks_for_valid_documents": metrics["chunks_valid"],
        "embeddings_regenerated": False,
        "postgresql_modified": False,
        "text_of_retained_documents_changed": False,
        "notes": [
            "El usuario debe aprobar estas 3 exclusiones; no equivalen a limpieza validada.",
            "El recuento de chunks procede del preflight estricto, no de PostgreSQL.",
            "Antes de continuar, comprobar que ningún ID excluido está ya en la BD.",
            "Conservar el corpus v5 íntegro como fuente original de trazabilidad."
        ]
    }
    (args.out / "informe_subcorpus_compatible.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out / "exclusiones_tokenizacion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["document_id", "title", "language", "reason", "decision_humana"])
        writer.writeheader()
        for ident in sorted(found):
            writer.writerow({"document_id": ident, **found[ident], "decision_humana": ""})
    print("PROPUESTA: subcorpus compatible generado; NO se ha modificado PostgreSQL")
    print("Documentos:", len(out_lines), "| idiomas:", dict(counts))
    print("Chunks preflight estimados:", metrics["chunks_valid"])
    print("Exclusiones que requieren aprobación:", ", ".join(sorted(ids)))
    print("SHA256:", final_hash)
    print("Informe:", args.out / "informe_subcorpus_compatible.json")


if __name__ == "__main__":
    main()

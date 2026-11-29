#!/usr/bin/env python3
"""Lab 8 BDA: revisión documentada de v5, SIN ingesta ni escrituras SQL.

Fases: prepare (crear plantillas) y check (validar decisiones manuales y SHA256).
No edita el corpus, las decisiones originales, ni las bases de datos.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

APPROVAL = {"APROBAR", "CORREGIR", "REVISAR"}
TABLE_FILES = {
    "exclusiones": "revision_exclusiones.csv",
    "recortes": "revision_recortes.csv",
    "especiales": "revision_casos_especiales.csv",
    "control": "revision_40_documentos.csv",
}
FIELDS = ["id", "titulo", "idioma", "tipo_revision", "accion_propuesta",
          "justificacion_o_extracto", "decision_humana", "comentario_revisor"]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_hash(corpus: Path, report: dict) -> str:
    expected = report.get("output_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("El informe no contiene output_sha256 valido")
    actual = sha256_file(corpus)
    if actual != expected:
        raise ValueError(f"Corpus v5 distinto al informe. Esperado {expected}, obtenido {actual}")
    return actual


def make_line(id_, title, lang, category, proposal, evidence):
    return dict(id=id_, titulo=title, idioma=lang, tipo_revision=category,
                accion_propuesta=proposal, justificacion_o_extracto=evidence,
                decision_humana="", comentario_revisor="")


def do_prepare(args):
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    actual_sha = verify_hash(args.corpus, report)
    dec = read_csv(args.decisions)
    sample = read_csv(args.sample)
    exclusions = read_csv(args.exclusions) if args.exclusions else []
    exclusion_by_id = {r.get("source_document_id", ""): r for r in exclusions}
    result = {k: [] for k in TABLE_FILES}
    seen = set()
    for r in dec:
        doc_id = r["source_document_id"].strip()
        if doc_id in seen:
            raise ValueError(f"ID duplicado en decisiones: {doc_id}")
        seen.add(doc_id)
        action = r["recommended_action"].strip()
        evidence = " | ".join(x for x in [r.get("reason_from_audit", ""), r.get("review_note", "")] if x)
        if action == "EXCLUIR":
            source = exclusion_by_id.get(doc_id, {})
            # La evidencia de v5 prevalece, pero nunca sugiere que sea revisión humana.
            excerpt = source.get("excerpt_original", "").strip()
            if excerpt:
                evidence += " | EXTRACTO: " + excerpt[:900]
            group = "exclusiones"
        elif action == "REVISAR_RECORTE":
            group = "recortes"
        elif action in ("CONSERVAR", "PRESERVAR_APENDICE"):
            group = "especiales"
        else:
            raise ValueError(f"Accion desconocida: {action} ({doc_id})")
        result[group].append(make_line(doc_id, r.get("title", ""), doc_id.split(":")[1],
                                       r.get("issue_type", ""), action, evidence))
    for r in sample:
        doc_id = r["document_id"].strip()
        evidence = f"URL: {r.get('url','')} | PALABRAS: {r.get('word_count','')}"
        evidence += f" | INICIO: {r.get('start','')[:900]} | FINAL: {r.get('end','')[-900:]}"
        result["control"].append(make_line(doc_id, r.get("title", ""), r.get("language", ""),
                                             "control_extremos", "REVISAR_DOCUMENTO", evidence))
    counts = {k: len(v) for k, v in result.items()}
    if counts != {"exclusiones": 80, "recortes": 19, "especiales": 2, "control": 40}:
        raise ValueError(f"Recuento v5 inesperado; comprobar entradas: {counts}")
    args.out.mkdir(parents=True, exist_ok=True)
    for group, filename in TABLE_FILES.items():
        target = args.out / filename
        if target.exists() and not args.force:
            raise FileExistsError(f"NO sobrescribir revisiones existentes: {target}. Usa check o --force conscientemente.")
    for group, filename in TABLE_FILES.items():
        write_csv(args.out / filename, result[group])
    manifest = {"status": "PENDIENTE_REVISION_HUMANA", "corpus_sha256": actual_sha,
                "documents": report.get("prepared_documents"), "chunks_estimated": report.get("chunk_count"),
                "counts": counts, "not_an_approval": "Las propuestas automatizadas nunca cuentan como validacion humana."}
    (args.out / "manifest_revision.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Plantillas preparadas:", args.out)
    for k,v in counts.items(): print(f"  {k}: {v}")
    print("SHA256 v5 correcto:", actual_sha)
    print("ESTADO: PENDIENTE_REVISION_HUMANA (no se modifico BD ni corpus)")


def do_check(args):
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    actual_sha = verify_hash(args.corpus, report)
    totals, pending_examples, correction_examples = {}, [], []
    for group, filename in TABLE_FILES.items():
        target = args.out / filename
        if not target.exists():
            raise FileNotFoundError(f"Falta plantilla: {target}; ejecutar prepare")
        rows = read_csv(target)
        counts = Counter()
        seen = set()
        for r in rows:
            key = r.get("id", "").strip()
            if not key or key in seen:
                raise ValueError(f"ID vacio/duplicado: {target}, {key}")
            seen.add(key)
            answer = r.get("decision_humana", "").strip().upper()
            if answer and answer not in APPROVAL:
                raise ValueError(f"Valor no valido en {target} {key}: {answer}. Permitidos: {sorted(APPROVAL)}")
            if answer == "CORREGIR" and not r.get("comentario_revisor", "").strip():
                raise ValueError(f"CORREGIR requiere explicacion: {key}")
            counts[answer or "PENDIENTE"] += 1
            if not answer or answer == "REVISAR":
                pending_examples.append(f"{group}: {key} {r.get('titulo','')}")
            elif answer == "CORREGIR":
                correction_examples.append(f"{group}: {key} {r.get('titulo','')}")
        totals[group] = {"total": len(rows), **dict(counts)}
    expected = {"exclusiones": 80, "recortes": 19, "especiales": 2, "control": 40}
    for k,num in expected.items():
        if totals[k]["total"] != num:
            raise ValueError(f"Se ha alterado la lista de revision {k}: {totals[k]['total']} != {num}")
    if pending_examples:
        state = "PENDIENTE_REVISION_HUMANA"
    elif correction_examples:
        state = "CAMBIOS_EN_CORPUS_REQUERIDOS"
    else:
        state = "VALIDACION_DOCUMENTAL_REGISTRADA"
    result = {"status": state, "corpus_sha256_verificado": actual_sha,
              "documents": report.get("prepared_documents"), "chunks_estimated": report.get("chunk_count"),
              "revisiones": totals, "pendientes": pending_examples,
              "correcciones": correction_examples,
              "aviso": "El estado expresa decisiones escritas por el revisor; no modifica ni certifica el contenido por si mismo. No se ha realizado ninguna ingesta."}
    path = args.out / "informe_validacion_calidad.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ESTADO:", state)
    for k,v in totals.items(): print(f" {k}: {v}")
    print("SHA256 comprobado:", actual_sha)
    print("Informe:", path)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["prepare", "check"], required=True)
    p.add_argument("--decisions", type=Path, default=Path("decisiones_calidad_v5.csv"))
    p.add_argument("--exclusions", type=Path, default=Path("data/lab8/preparacion_v5_candidata/exclusiones_propuestas_revision.csv"))
    p.add_argument("--sample", type=Path, default=Path("data/lab8/preparacion_v5_candidata/muestra_revision_extremos.csv"))
    p.add_argument("--report", type=Path, default=Path("data/lab8/preparacion_v5_candidata/informe_preparacion.json"))
    p.add_argument("--corpus", type=Path, default=Path("data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl"))
    p.add_argument("--out", type=Path, default=Path("results/lab8/validacion_v5"))
    p.add_argument("--force", action="store_true", help="Solo prepare: sobrescribe anotaciones manuales existentes")
    args = p.parse_args()
    try:
        if args.phase == "prepare": do_prepare(args)
        else: do_check(args)
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

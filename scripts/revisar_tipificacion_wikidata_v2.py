#!/usr/bin/env python3
"""Auditoría local de P31 para el piloto de metadatos Wikipedia BDA.

No realiza peticiones de red, no modifica el corpus, no infiere años de descubrimiento
ni lugares históricos de ciudadanía o nacimiento. Las etiquetas de tipo son
propuestas para validar, no clases ontológicas demostradas.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

# Identificadores P31 observados en el piloto; las etiquetas inglesas se conservan
# para interpretación manual, pero la clasificación usa IDs estables.
CLASES = {
    "persona": {"Q5"},
    "objeto_astronomico": {"Q3863", "Q217526", "Q265392", "Q59423687", "Q6999", "Q1060455", "Q5961276", "Q1348589", "Q99527517"},
    "institucion_o_instalacion": {"Q62832"},
    "instrumento_o_tecnologia": {"Q130825", "Q131502", "Q1395149"},
    "experimento": {"Q101965", "Q77872752", "Q1384471", "Q147027"},
    "teoria_o_ley": {"Q3144351", "Q17737", "Q4115113", "Q9357058", "Q214070", "Q3239681", "Q408891", "Q5090444", "Q130249235", "Q3966116"},
    "fenomeno_o_concepto": {"Q1293220", "Q483247", "Q100724091", "Q107715", "Q33104303", "Q7908077", "Q483372", "Q24034552", "Q1166625", "Q142305732", "Q1790144", "Q36161", "Q643921", "Q33104279", "Q2348536", "Q29430681"},
    "publicacion_o_obra": {"Q7725634", "Q47461344", "Q384515", "Q277759", "Q133492", "Q10916116", "Q223393", "Q18219090"},
    "historia_o_cronologia": {"Q17524420", "Q186117", "Q21040055"},
    "sustancia_o_elemento": {"Q847705", "Q11344"},
}
# No significa 'eliminar': son indicios de material ficticio/no pertinente,
# que se deben revisar a mano para evitar falsos positivos.
RIESGO_FICCION = {
    "Q1114461", "Q15632617", "Q15711870", "Q15773347", "Q15773317", "Q3855553", "Q89050960", "Q14831768", "Q13002315", "Q4271324", "Q8028", "Q924827", "Q1643932", "Q21191134", "Q11424", "Q7889", "Q1055307", "Q3526250", "Q6058157", "Q979507", "Q2934676", "Q21070568",
}
RIESGO_FUERA = {"Q167270", "Q132325", "Q96251375", "Q96264607", "Q839954", "Q11269813", "Q13406463", "Q223393"}


def qids(text: str) -> set[str]:
    return {x.strip() for x in (text or "").split("|") if x.strip()}


def classify(row: dict[str, str]) -> dict[str, str]:
    ids = qids(row.get("instance_of_qids", ""))
    findings = []
    if ids & RIESGO_FICCION:
        findings.append("posible_ficcion_mitologia_entretenimiento")
    if ids & RIESGO_FUERA:
        findings.append("posible_tema_tangencial")
    if "Q147027" in ids and "Q27120684" in ids:
        findings.append("experimento_mental_con_elemento_ficticio;no_excluir_automaticamente")

    if "Q5" in ids:
        typ, basis, confidence = "persona", "Q5", "alta"
    else:
        matches = [(name, ids & class_ids) for name, class_ids in CLASES.items() if ids & class_ids]
        # La prioridad se limita a seleccionar tipo principal; conservar todas las P31.
        # Historia y obras heterogéneas siempre requieren validación de pertinencia.
        if matches:
            priority = ["institucion_o_instalacion", "instrumento_o_tecnologia", "experimento", "teoria_o_ley", "objeto_astronomico", "sustancia_o_elemento", "fenomeno_o_concepto", "historia_o_cronologia", "publicacion_o_obra"]
            matches.sort(key=lambda x: priority.index(x[0]) if x[0] in priority else 999)
            typ = matches[0][0]
            basis = "|".join(sorted(matches[0][1]))
            confidence = "media" if typ in ("publicacion_o_obra", "historia_o_cronologia", "fenomeno_o_concepto") else "alta"
            if len({x[0] for x in matches}) > 1:
                findings.append("P31_en_varias_clases;revisar_tipo_principal")
        else:
            typ = "sin_clasificar"
            basis = "P31_presente_no_mapeado" if ids else "P31_ausente"
            confidence = "pendiente"
            findings.append("falta_clasificacion")

    if typ == "persona":
        bio_year = row.get("birth_year", "")
        bio_citizen = row.get("citizenship", "")
    else:
        bio_year = ""
        bio_citizen = ""
        if row.get("citizenship", ""):
            findings.append("P27_en_entidad_no_humana;no_usar_como_filtro")

    if typ == "objeto_astronomico" and row.get("discovery_year", ""):
        # Año de descubrimiento del objeto, NO de cualquier descubrimiento del tema.
        year_scope = "descubrimiento_del_objeto"
    elif row.get("discovery_year", ""):
        year_scope = "P575_revisar_alcance"
    elif row.get("inception_year", ""):
        year_scope = "fundacion_o_creacion_de_entidad"
    elif row.get("publication_year", ""):
        year_scope = "publicacion_de_obra"
    else:
        year_scope = "sin_anio_historico_documentado"

    if typ in ("publicacion_o_obra", "historia_o_cronologia"):
        findings.append("revisar_pertinencia_cientifica")
    if confidence == "pendiente" or any(k in ";".join(findings) for k in ("posible_ficcion", "P31_en_varias", "P27_en_entidad")):
        priority_manual = "alta"
    elif confidence == "media" or findings:
        priority_manual = "media"
    else:
        priority_manual = "baja"
    return {
        "entity_type_v2": typ,
        "entity_type_basis": basis,
        "entity_type_confidence": confidence,
        "revision_prioridad": priority_manual,
        "revision_motivos": ";".join(dict.fromkeys(findings)),
        "person_birth_year_filter": bio_year,
        "person_citizenship_filter": bio_citizen,
        "year_field_semantics": year_scope,
        "country_filter_validated": row.get("country", "") if row.get("country_property") == "P17" else "",
    }


def main():
    parser = argparse.ArgumentParser(description="Auditoría local de tipificación P31: no altera corpus ni consulta Wikidata")
    parser.add_argument("--input", required=True, type=Path, help="metadatos_piloto.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--review-size", default=64, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = args.input.read_bytes()
    with args.input.open(encoding="utf-8-sig", newline="") as inp:
        reader = csv.DictReader(inp)
        if not reader.fieldnames or not {"document_id", "instance_of_qids", "entity_type"} <= set(reader.fieldnames):
            raise ValueError("Faltan columnas esperadas en metadatos_piloto.csv")
        fields = list(reader.fieldnames)
        records = list(reader)
    if len(records) != len({r["document_id"] for r in records}):
        raise ValueError("Documentos duplicados en muestra")

    enrich_fields = list(classify(records[0]).keys()) if records else []
    outputs = [r | classify(r) for r in records]
    with (args.out / "auditoria_tipos_v2.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields + enrich_fields)
        writer.writeheader()
        writer.writerows(outputs)

    pprio = {"alta": 0, "media": 1, "baja": 2}
    # Selección reproducible y prioritaria de ejemplos para revisión manual.
    # Una muestra orientada a errores NO es estimador insesgado de precisión.
    ordered = sorted(outputs, key=lambda r: (pprio[r["revision_prioridad"]], hashlib.sha256(r["document_id"].encode()).hexdigest()))
    review = ordered[: max(0, args.review_size)]
    manual_cols = ["validar_tipo_si_no", "tipo_correcto_si_cambia", "pertinencia_cientifica_si_no", "anio_y_pais_correctos_si_no_na", "comentario_revision"]
    with (args.out / "revision_manual_prioritaria.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields + enrich_fields + manual_cols)
        writer.writeheader()
        for r in review:
            writer.writerow(r | {k:"" for k in manual_cols})

    pertype = collections.Counter(r["entity_type_v2"] for r in outputs)
    oldtype = collections.Counter(r["entity_type"] for r in records)
    risk = collections.Counter(r["revision_prioridad"] for r in outputs)
    report = {
        "status": "PROPUESTAS_TIPOS_P31_PENDIENTES_DE_VALIDACION",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(outputs), "old_types": dict(oldtype), "proposed_types": dict(pertype),
        "manual_review_priorities": dict(risk),
        "manual_review_selected": len(review),
        "wikidata_calls": 0,
        "coverage": {"P31": sum(bool(r.get("instance_of_qids")) for r in records),
                     "birth_year_among_P31_human": sum(bool(r["person_birth_year_filter"]) for r in outputs),
                     "citizenship_among_P31_human": sum(bool(r["person_citizenship_filter"]) for r in outputs)},
        "limitations": [
            "Tipificación propuesta con reglas de QID observados en piloto: NO validación ontológica P279 y NO certeza de relevancia científica.",
            "No hacer exclusiones automáticas por relevancia ni usar ciudadanía como país del descubrimiento.",
            "Los 64 ejemplos priorizan errores potenciales: no permiten estimar precisión global sin una muestra aleatoria separada.",
            "Años P575/P571/publicación/nacimiento no son intercambiables; usar tablas de eventos con evidencias para consultas históricas.",
            "No se modifica ningún documento ni revision_id del corpus."
        ]
    }
    (args.out / "informe_tipos_v2.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    lines = ["AUDITORÍA LOCAL DE TIPOS WIKIDATA — PROPUESTAS V2", f"Registros: {len(outputs)}", f"P31 presentes: {report['coverage']['P31']}", f"Antes sin clasificar: {oldtype['sin_clasificar']}", f"Ahora sin clasificar: {pertype['sin_clasificar']}", "Tipos propuestos:"]
    for name, n in sorted(pertype.items(), key=lambda x: (-x[1],x[0])):lines.append(f"  {name}: {n}")
    lines += [f"Revisión manual prioritaria: {len(review)} registros", "NOTA: categorías propuestas, sin validar; no actualizar aún el corpus ni sus metadatos."]
    (args.out / "resumen_tipos_v2.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))
    print("Salida:",args.out)

if __name__ == "__main__": main()

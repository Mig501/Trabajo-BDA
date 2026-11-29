#!/usr/bin/env python3
"""Lab 8 BDA: propuesta de corpus V5 sin modificar la versión ingerida.

Conserva el JSONL fuente. No adjudica paises, fechas ni tipos de entidad por
heuristicas. Los descartes por longitud/duplicacion y divisiones se registran.
La muestra de control es independiente de la muestra de ingesta.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path

LANGS = {"es", "en"}
TOPICS = {"fisica", "matematicas", "quimica", "astronomia"}
# Encabezados de secciones finales, SOLO cuando aparecen como linea aislada.
TAIL_HEADINGS = {
    "see also", "references", "bibliography", "external links", "further reading",
    "notes", "sources", "works cited", "additional reading",
    "vease tambien", "referencias", "bibliografia", "enlaces externos",
    "notas", "fuentes", "lecturas adicionales", "obras citadas",
}
# Plantillas evidentes que nunca constituyen contenido documental.
BOILERPLATE_LINES = {
    "read more", "leer mas", "accept cookies", "aceptar cookies",
    "back to top", "volver arriba", "privacy policy", "politica de privacidad",
    "skip to content", "ir al contenido",
}
INVISIBLE = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u2060\u00ad"), None)
FLAG_RE = re.compile(r"\b(?:fictional character|fictional superhero|comic book character|"
                     r"personaje ficticio|personaje de c[oó]mic|supervillano ficticio)\b", re.I)


def unaccent(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalise_for_hash(s: str) -> str:
    # Unicode + casefold + colapso de TODOS los espacios; solo para hash.
    s = unicodedata.normalize("NFC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def sha_text(s: str) -> str:
    return hashlib.sha256(normalise_for_hash(s).encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def heading_key(s: str) -> str:
    return unaccent(s).casefold().strip(" .:;-\t")


# Solo eliminar estas cabeceras si son literalmente la ultima linea.
# No borrar texto cientifico ni subtitulos con contenido.
EMPTY_FINAL_HEADINGS = {
    "gallery", "galeria", "list of discovered minor planets",
    "lista de ediciones", "appointments",
    "notas y referencias", "sedes", "futuras", "anteriores",
}


def recover_evans_supernovae(raw: str) -> list[str]:
    """Conservar solo líneas SN del apéndice, con el texto literal de la fuente.

    El resto de References/Books queda fuera del texto de embeddings. Si cambian
    la revisión o el formato de la fuente, abortar: nunca reconstruir de memoria.
    """
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = next((i for i, line in enumerate(lines)
                  if heading_key(line) == "list of supernova discoveries"), None)
    end = next((i for i, line in enumerate(lines)
                if start is not None and i > start and heading_key(line) == "books by robert evans"), None)
    if start is None or end is None or end <= start:
        raise ValueError("Robert Evans: delimitadores no encontrados en revision congelada")
    found = [line.strip() for line in lines[start+1:end]
             if re.match(r"^SN\s+\d{4}[A-Za-z]+\b", line.strip())]
    if len(found) != 5 or not all(x.startswith("SN ") for x in found):
        raise ValueError(f"Robert Evans: se esperaban 5 SN de la revision auditada, encontradas {len(found)}")
    return found


def clean_text(raw: str, preserve_tail: bool = False, source_id: str = "") -> tuple[str, list[str]]:
    notes = []
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s2 = unicodedata.normalize("NFC", s.translate(INVISIBLE).replace("\xa0", " "))
    if s2 != raw:
        notes.append("unicode_y_caracteres_invisibles")
    s = s2
    lines = []
    removed_boiler = 0
    for line in s.split("\n"):
        cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        if heading_key(cleaned_line) in BOILERPLATE_LINES:
            removed_boiler += 1
            continue
        lines.append(cleaned_line)
    if removed_boiler:
        notes.append(f"lineas_plantilla_eliminadas:{removed_boiler}")
    # Cortar apendices finales, no secciones cientificas intermedias.
    total_words = sum(len(x.split()) for x in lines)
    seen_words = 0
    for i, line in enumerate(lines):
        if not preserve_tail and heading_key(line) in TAIL_HEADINGS and len(line.split()) <= 4:
            after = total_words - seen_words
            if seen_words >= 150 and seen_words >= total_words * 0.45 and after <= total_words * 0.55:
                notes.append(f"apendice_final_eliminado:{line}@linea{i+1}")
                lines = lines[:i]
                break
        seen_words += len(line.split())
    if preserve_tail:
        notes.append("apendice_preservado_por_decision")
    # Cabeceras finales sin contenido: retirar SOLO la ultima linea aislada.
    while lines and not lines[-1].strip():
        lines.pop()
    removed_headers = []
    while lines and heading_key(lines[-1]) in EMPTY_FINAL_HEADINGS:
        removed_headers.append(lines.pop())
        while lines and not lines[-1].strip():
            lines.pop()
    if removed_headers:
        notes.append("cabeceras_finales_vacias:" + ",".join(removed_headers))
    s = "\n".join(lines)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    # Dos correcciones basadas en texto de la revision original, no en inferencias.
    if source_id == "wiki:en:3628502":
        sn = recover_evans_supernovae(raw)
        if not s.endswith("List of supernova discoveries"):
            raise ValueError("Robert Evans: final del texto conservado distinto al auditado")
        s += "\nPhotographic\n" + "\n".join(sn)
        notes.append("supernovas_recuperadas_del_apendice:5")
    if source_id == "wiki:es:1618845":
        # El origen termina literalmente con esta frase interrumpida.
        if not re.search(r"(?:^|\n)Para Jung,\s*$", s):
            raise ValueError("Unus mundus: final de fuente diferente al auditado")
        s = re.sub(r"\nPara Jung,\s*$", "", s).rstrip()
        notes.append("frase_incompleta_del_origen_retirada:Para Jung,")
    return s, notes


def split_blocks(text: str) -> list[str]:
    """Dividir por parrafos; si un bloque es >6000 palabras, por saltos de linea.
    Nunca se corta dentro de un parrafo real, aun cuando sea excepcionalmente largo.
    """
    blocks = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) > 6000:
            # Algunas fuentes vienen con parrafos artificialmente unidos por \n.
            blocks.extend(x.strip() for x in para.split("\n") if x.strip())
        else:
            blocks.append(para)
    return blocks


def segment_article(text: str, target_words: int, max_words: int, min_words: int) -> tuple[list[str], list[str]]:
    words = len(text.split())
    if words <= max_words:
        return [text], []
    blocks = split_blocks(text)
    parts, acc, n = [], [], 0
    warnings = []
    for b in blocks:
        w = len(b.split())
        if w > max_words:
            warnings.append(f"parrafo_indivisible_de_{w}_palabras")
        if acc and n + w > target_words:
            parts.append("\n\n".join(acc))
            acc, n = [], 0
        acc.append(b)
        n += w
    if acc:
        parts.append("\n\n".join(acc))
    # Evitar una parte residual inferior al minimo cuando fusionarla sea viable.
    if len(parts) > 1 and len(parts[-1].split()) < min_words:
        if len(parts[-2].split()) + len(parts[-1].split()) <= max_words:
            parts[-2] += "\n\n" + parts.pop()
        else:
            warnings.append(f"parte_final_corta:{len(parts[-1].split())}")
    # La división por longitud puede separar una frase introductoria terminada
    # en dos puntos de la lista que introduce (caso real: Hipatia). Mover SOLO
    # el párrafo completo a la siguiente parte, respetando límites y sin
    # perder/repetir palabras. No afecta al chunking baseline de 256 tokens.
    for i in range(len(parts) - 1):
        paragraphs = parts[i].split("\n\n")
        if len(paragraphs) < 2:
            continue
        intro = paragraphs[-1]
        iw = len(intro.split())
        if (intro.rstrip().endswith(":") and 1 <= iw <= 75
                and len(parts[i].split()) - iw >= min_words
                and len(parts[i+1].split()) + iw <= max_words):
            parts[i] = "\n\n".join(paragraphs[:-1])
            parts[i+1] = intro + "\n\n" + parts[i+1]
            warnings.append("intro_lista_movida_a_parte_siguiente")
    for p in parts:
        if len(p.split()) > max_words:
            warnings.append(f"parte_supera_maximo:{len(p.split())}")
    return parts, warnings


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def percentile95(nums: list[int]) -> float:
    vals = sorted(nums)
    if not vals:
        return 0
    x = (len(vals) - 1) * 0.95
    lo, hi = math.floor(x), math.ceil(x)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (x-lo), 1)


def length_stats(records: list[dict]) -> dict:
    if not records:
        return {"n": 0, "min": None, "median": None, "p95": None, "max": None}
    w = [r["word_count"] for r in records]
    return {"n": len(w), "min": min(w), "median": statistics.median(w),
            "p95": percentile95(w), "max": max(w)}


def filter_statistics(docs: list[dict]) -> list[dict]:
    n = len(docs)
    output = []
    def record(field: str, cond: str, subset: list[dict]):
        if n:
            output.append({"field": field, "condition": cond,
                           "matching_docs": len(subset), "all_docs": n,
                           "selectivity_pct": round(100 * len(subset)/n, 3),
                           "chunks": "PENDIENTE_INGESTA"})
    for lang in ("es", "en"):
        record("language", lang, [d for d in docs if d["language"] == lang])
    for topic in sorted(TOPICS):
        record("topic", topic, [d for d in docs if d["topic"] == topic])
    for lang in ("es", "en"):
        for topic in sorted(TOPICS):
            record("language+topic", f"{lang}+{topic}",
                   [d for d in docs if d["language"] == lang and d["topic"] == topic])
    for cat, _ in Counter(d.get("source_category") for d in docs if d.get("source_category")).most_common(30):
        record("source_category", cat, [d for d in docs if d.get("source_category") == cat])
    for low, high in ((250, 500), (500, 1000), (1000, 2000), (2000, 5000), (5000, 6001)):
        record("word_count", f"[{low},{high})", [d for d in docs if low <= d["word_count"] < high])
    for field in ("entity_type", "country", "citizenship"):
        for val, _ in Counter(str(d[field]) for d in docs if d.get(field) not in (None, "", [])).most_common(12):
            record(field, val, [d for d in docs if str(d.get(field)) == val])
    for field in ("event_year", "discovery_year", "birth_year"):
        if any(isinstance(d.get(field), int) for d in docs):
            for a, b in ((1601, 1700), (1701, 1800), (1801, 1900), (1901, 2000), (2001, 2100)):
                record(field, f"[{a},{b}]", [d for d in docs if isinstance(d.get(field), int) and a <= d[field] <= b])
    return output


def main() -> int:
    p = argparse.ArgumentParser(description="Preparacion de corpus, Lab 8 seccion 1")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True, help="CSV con 98 propuestas documentadas")
    p.add_argument("--apply-proposals", action="store_true", help="APLICA propuestas sin aprobar: solo genera corpus PROVISIONAL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-docs", type=int)
    p.add_argument("--require-source-sha256", type=str, default="", help="Aborta si el corpus fuente no coincide")
    p.add_argument("--min-words", type=int, default=250)
    p.add_argument("--split-words", type=int, default=5000)
    p.add_argument("--max-words", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--review-per-language", type=int, default=20)
    p.add_argument("--ingest-per-stratum", type=int, default=10)
    p.add_argument("--count-tokens", action="store_true", help="recalcula chunks 256 E5 en todos los documentos preparados")
    p.add_argument("--model", default="intfloat/multilingual-e5-base")
    args = p.parse_args()
    if args.max_words < args.split_words or args.split_words <= args.min_words:
        p.error("--max-words >= --split-words > --min-words")
    if not args.corpus.is_file():
        p.error("No existe archivo de entrada: " + str(args.corpus))
    if args.out.resolve() == args.corpus.parent.resolve():
        p.error("Usa una carpeta de salida DIFERENTE de la del corpus fuente")
    if args.require_source_sha256 and sha_file(args.corpus) != args.require_source_sha256.lower():
        raise ValueError("SHA256 del corpus original diferente al esperado: abortando")
    if not args.decisions.is_file():
        p.error("No existe CSV de decisiones: " + str(args.decisions))
    action_rows = {}
    with args.decisions.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = (row.get("source_document_id") or "").strip()
            if not sid or sid in action_rows:
                raise ValueError("ID vacio o duplicado en decisiones: " + sid)
            action_rows[sid] = row
    allowed = {"", "EXCLUIR", "CONSERVAR", "PRESERVAR_APENDICE", "REVISAR_RECORTE"}
    for sid, row in action_rows.items():
        if (row.get("decision") or "").strip().upper() not in allowed:
            raise ValueError("Decision no soportada para " + sid)
        if (row.get("recommended_action") or "").strip().upper() not in allowed:
            raise ValueError("Propuesta no soportada para " + sid)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Carpeta de salida no vacia, elige otra: " + str(args.out))
    args.out.mkdir(parents=True, exist_ok=True)

    def effective_action(sid: str) -> str:
        row = action_rows.get(sid, {})
        manual = (row.get("decision") or "").strip().upper()
        if manual:
            return manual
        if args.apply_proposals:
            proposal = (row.get("recommended_action") or "").strip().upper()
            return proposal if proposal != "REVISAR_RECORTE" else ""
        return ""

    action_counter = Counter()
    proposals_applied_count = Counter()
    pending_review = []
    by_source_id = set()
    by_page = set()
    by_hash = {}
    docs, audit, mapping, line_docs = [], [], [], Counter()
    exclusion_review = []
    raw_count = 0
    filtered_reasons = Counter()
    cleaning_count = Counter()
    for line_no, line in enumerate(args.corpus.open(encoding="utf-8-sig"), 1):
        if not line.strip():
            continue
        raw_count += 1
        source = json.loads(line)
        if not isinstance(source, dict):
            raise ValueError(f"Linea {line_no}: no es JSON objeto")
        source_id = str(source.get("document_id") or "")
        lang = str(source.get("language") or "")
        topic = str(source.get("topic") or "")
        title = str(source.get("title") or "")
        text = source.get("text")
        if not source_id or not title or lang not in LANGS or topic not in TOPICS or not isinstance(text, str):
            raise ValueError(f"Linea {line_no}: ID/titulo/idioma/tema/texto invalidos")
        if source_id in by_source_id:
            raise ValueError(f"document_id de origen duplicado: {source_id}")
        by_source_id.add(source_id)
        page_key = (lang, str(source.get("page_id")))
        if page_key in by_page:
            raise ValueError(f"page_id repetido para idioma: {page_key}")
        by_page.add(page_key)
        if not source.get("page_id") or not source.get("revision_id"):
            raise ValueError(f"Falta revision_id o page_id: {source_id}")

        action = effective_action(source_id)
        decision_row = action_rows.get(source_id, {})
        if action and not (decision_row.get("decision") or "").strip():
            proposals_applied_count[action] += 1
        if action == "EXCLUIR":
            flag = FLAG_RE.search(text[:2500])
            exclusion_review.append({
                "source_document_id": source_id, "title": title, "language": lang,
                "topic": topic, "flag_textual": flag.group(0) if flag else "NO_DETECTADO_EN_2500",
                "excerpt_original": re.sub(r"\s+", " ", text[:700]).strip(),
                "recommended_action": decision_row.get("recommended_action", ""),
                "decision_humana": decision_row.get("decision", ""),
                "revision_humana": "", "comentario": ""
            })
            filtered_reasons["exclusion_tematica_propuesta"] += 1
            action_counter["EXCLUIR"] += 1
            audit.append({"source_document_id": source_id, "document_id": "", "title": title,
                          "action": "EXCLUIR", "reason": "decision_tematica_provisional_v5",
                          "details": "Propuesta revisada por extractos; pendiente de aprobacion humana",
                          "review_status": "provisional" if not (action_rows[source_id].get("decision") or "").strip() else "decision_explicita"})
            continue
        if action == "PRESERVAR_APENDICE":
            action_counter["PRESERVAR_APENDICE"] += 1
        if action == "CONSERVAR":
            action_counter["CONSERVAR"] += 1
        if not action or action == "REVISAR_RECORTE":
            if source_id in action_rows:
                pending_review.append(source_id)
        # En Robert Evans la accion se interpreta de modo selectivo; no mantener
        # su bibliografia entera solo para recuperar la lista de supernovas.
        preserve_tail = action == "PRESERVAR_APENDICE" and source_id != "wiki:en:3628502"
        clean, notes = clean_text(text, preserve_tail=preserve_tail, source_id=source_id)
        for note in notes:
            cleaning_count[note.split(":", 1)[0]] += 1
        word_count = len(clean.split())
        if word_count < args.min_words:
            filtered_reasons["bajo_minimo_tras_limpieza"] += 1
            audit.append({"source_document_id": source_id, "document_id": "", "title": title,
                          "action": "EXCLUIR", "reason": f"menos_de_{args.min_words}_palabras_tras_limpieza",
                          "details": f"{word_count}", "review_status": "automatico_regla_longitud"})
            continue
        if FLAG_RE.search(clean[:2500]):
            audit.append({"source_document_id": source_id, "document_id": source_id, "title": title,
                          "action": "REVISAR", "reason": "posible_tema_entretenimiento",
                          "details": "no se excluye automaticamente", "review_status": "pendiente"})
        if notes:
            audit.append({"source_document_id": source_id, "document_id": source_id, "title": title,
                          "action": "LIMPIEZA", "reason": ";".join(notes),
                          "details": f"palabras_antes:{len(text.split())};despues:{word_count}",
                          "review_status": "verificar_muestra"})
        # Una linea repetida en mas documentos puede indicar un resto de plantilla.
        unique_lines = set(x.strip() for x in clean.splitlines()
                           if 30 <= len(x.strip()) <= 250 and len(x.split()) >= 5)
        line_docs.update(unique_lines)
        parts, warnings = segment_article(clean, args.split_words, args.max_words, args.min_words)
        for warning in warnings:
            audit.append({"source_document_id": source_id, "document_id": "", "title": title,
                          "action": "REVISAR", "reason": "segmentacion_no_ideal",
                          "details": warning, "review_status": "pendiente"})
        parent_hash = sha_text(clean)
        for index, part_text in enumerate(parts, 1):
            if len(parts) == 1:
                doc_id = source_id
            else:
                # Ancla a todo el contenido de la parte: estable bajo reordenaciones,
                # y distinto aunque varias partes repitan su parrafo inicial.
                fingerprint = hashlib.sha256(part_text.encode("utf-8")).hexdigest()[:16]
                doc_id = f"{source_id}#part-{fingerprint}"
            new_hash = sha_text(part_text)
            if new_hash in by_hash:
                other = by_hash[new_hash]
                filtered_reasons["duplicado_texto_normalizado"] += 1
                audit.append({"source_document_id": source_id, "document_id": doc_id, "title": title,
                              "action": "EXCLUIR", "reason": "hash_normalizado_duplicado",
                              "details": f"igual_a:{other}", "review_status": "automatico_duplicado"})
                continue
            by_hash[new_hash] = doc_id
            d = dict(source)
            d.update(document_id=doc_id, source_document_id=source_id,
                     parent_document_id=source_id, part_index=index, part_count=len(parts),
                     text=part_text, word_count=len(part_text.split()), text_sha256=new_hash,
                     source_clean_text_sha256=parent_hash)
            # Metadatos NO avalados por las fuentes actuales: vacios por decision explicita.
            for field in ("entity_type", "country", "citizenship", "birth_year", "event_year",
                          "discovery_year", "inception_year"):
                d.setdefault(field, None)
            d["metadata_validation_status"] = "pendiente_enriquecimiento"
            docs.append(d)
            mapping.append({"source_document_id": source_id, "document_id": doc_id,
                            "title": title, "language": lang, "part_index": index,
                            "part_count": len(parts), "source_revision_id": source.get("revision_id"),
                            "word_count": d["word_count"]})

    if args.expected_docs == 6920:
        must = {"wiki:en:3628502", "wiki:en:3543893", "wiki:en:45520029", "wiki:es:1618845"}
        if not must.issubset(by_source_id):
            raise ValueError("No aparecen todos los articulos especiales en el corpus fuente; abortando")
    if args.expected_docs is not None and raw_count != args.expected_docs:
        raise ValueError(f"Esperados {args.expected_docs} documentos FUENTE; encontrados {raw_count}")
    if len(set(d["document_id"] for d in docs)) != len(docs):
        raise ValueError("IDs finales duplicados: comprobar anclaje de segmentos")
    docs.sort(key=lambda d: (d["language"], d["topic"], d["document_id"]))

    chunks_by_lang = Counter()
    chunk_count = None
    if args.count_tokens:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        overhead = len(tokenizer("passage: ")["input_ids"])
        usable = 256 - overhead
        if usable <= 0:
            raise ValueError("Tokens del prefijo ocupan todo el chunk")
        for doc in docs:
            # No truncar; verbose=False elimina avisos de longitud >512 del tokenizer.
            ids = tokenizer(doc["text"], add_special_tokens=False, verbose=False)["input_ids"]
            c = max(1, math.ceil(len(ids)/usable))
            doc["chunk_count_baseline"] = c
            chunks_by_lang[doc["language"]] += c
        chunk_count = sum(chunks_by_lang.values())

    write_jsonl(args.out / "documentos_lab8.jsonl", docs)
    write_csv(args.out / "exclusiones_propuestas_revision.csv", exclusion_review,
              ["source_document_id", "title", "language", "topic", "flag_textual",
               "excerpt_original", "recommended_action", "decision_humana",
               "revision_humana", "comentario"])
    write_csv(args.out / "mapa_ids_documentos.csv", mapping,
              ["source_document_id", "document_id", "title", "language", "part_index", "part_count",
               "source_revision_id", "word_count"])
    write_csv(args.out / "auditoria_calidad.csv", audit,
              ["source_document_id", "document_id", "title", "action", "reason", "details", "review_status"])
    write_csv(args.out / "lineas_repetidas.csv",
              [{"line": x, "documents_with_line": cnt} for x, cnt in line_docs.most_common(200) if cnt >= 3],
              ["line", "documents_with_line"])
    selectivity = filter_statistics(docs)
    if args.count_tokens:
        for row in selectivity:
            # Recalculo sobre chunks SOLO para filtros especificados, sin SQL aun.
            field, condition = row["field"], row["condition"]
            def passes(d):
                if field == "language": return d["language"] == condition
                if field == "topic": return d["topic"] == condition
                if field == "language+topic": return f"{d['language']}+{d['topic']}" == condition
                if field == "source_category": return d.get("source_category") == condition
                if field == "word_count":
                    a, b = map(int, re.findall(r"\d+", condition)); return a <= d["word_count"] < b
                if field in ("event_year", "discovery_year", "birth_year"):
                    a, b = map(int, re.findall(r"\d+", condition))
                    return isinstance(d.get(field), int) and a <= d[field] <= b
                return str(d.get(field)) == condition
            row["chunks"] = sum(d["chunk_count_baseline"] for d in docs if passes(d))
            row["selectivity_chunks_pct"] = round(100 * row["chunks"] / chunk_count, 3) if chunk_count else 0
    write_csv(args.out / "selectividad_filtros.csv", selectivity,
              ["field", "condition", "matching_docs", "all_docs", "selectivity_pct", "chunks", "selectivity_chunks_pct"])

    rng = random.Random(args.seed)
    review = []
    for lang in sorted(LANGS):
        candidates = [d for d in docs if d["language"] == lang]
        review.extend(rng.sample(candidates, min(args.review_per_language, len(candidates))))
    review.sort(key=lambda d: (d["language"], d["document_id"]))
    write_jsonl(args.out / "muestra_revision_completa.jsonl", review)
    write_csv(args.out / "muestra_revision_extremos.csv", [
        {"document_id": d["document_id"], "language": d["language"], "title": d["title"],
         "word_count": d["word_count"], "url": d.get("url", ""),
         "start": d["text"][:900], "end": d["text"][-900:],
         "clean_enough": "", "decision": "", "comments": ""} for d in review
    ], ["document_id", "language", "title", "word_count", "url", "start", "end",
        "clean_enough", "decision", "comments"])

    strata = defaultdict(list)
    for d in docs:
        strata[(d["language"], d["topic"])].append(d)
    ingest_sample = []
    for key in sorted(strata):
        ingest_sample.extend(rng.sample(strata[key], min(args.ingest_per_stratum, len(strata[key]))))
    write_jsonl(args.out / "muestra_ingesta_lab8.jsonl", ingest_sample)
    by_lang = Counter(d["language"] for d in docs)
    report = {
        "status": "CORPUS_V5_PROVISIONAL_NO_INGERIR",
        "decisions_csv_sha256": sha_file(args.decisions),
        "apply_proposals": args.apply_proposals,
        "decisions_applied": dict(action_counter),
        "recommendations_applied_without_manual_approval": dict(proposals_applied_count),
        "decisions_pending": len(pending_review),
        "decisions_pending_ids": pending_review,
        "warning": "NO INGESTAR: aprobar decisiones tematicas y verificar muestra; BD v2 requiere reconstruccion controlada",
        "source": str(args.corpus), "source_sha256": sha_file(args.corpus),
        "original_documents": raw_count, "prepared_documents": len(docs),
        "source_documents_split": sum(1 for x in Counter(r["source_document_id"] for r in mapping).values() if x>1),
        "excluded": dict(filtered_reasons),
        "by_language": dict(by_lang),
        "by_language_topic": dict(Counter(f"{d['language']}:{d['topic']}" for d in docs)),
        "document_length_words": {"all": length_stats(docs),
                                  **{lang: length_stats([d for d in docs if d["language"]==lang]) for lang in sorted(LANGS)}},
        "cleaning_actions": dict(cleaning_count),
        "alerts_total": len(audit),
        "metadata_coverage": {field: sum(1 for d in docs if d.get(field) not in (None, "", []))
                              for field in ("topic", "source_category", "source_categories", "entity_type", "country",
                                            "citizenship", "birth_year", "event_year")},
        "count_tokens": args.count_tokens, "chunk_count": chunk_count,
        "chunks_by_language": dict(chunks_by_lang),
        "chunk_pct_by_language": {k: round(v*100/chunk_count,2) for k,v in chunks_by_lang.items()} if chunk_count else None,
        "output_sha256": sha_file(args.out / "documentos_lab8.jsonl"),
        "review_docs": len(review), "ingest_sample_docs": len(ingest_sample),
        "quality_gates": {"thematic_exclusions_without_human_approval": sum(1 for r in action_rows.values() if (r.get("recommended_action") or "").strip().upper() == "EXCLUIR" and not (r.get("decision") or "").strip()),
                          "review_trims_pending": len(pending_review),
                          "control_documents_pending_review": len(review),
                          "source_truncation_unus_mundus": "fragmento_final_retirado_pero_origen_incompleto",
                          "db_v2_must_not_be_reused": True},
        "metadata_baseline_policy": {
            "independent_fields": ["topic", "source_category", "word_count"],
            "types_in_postgresql": {"topic":"TEXT", "source_category":"TEXT", "word_count":"INTEGER"},
            "useful_filters": ["topic", "source_category", "word_count"],
            "optional_fields": ["entity_type", "country", "citizenship", "birth_year"],
            "note": "topic = disciplina; source_category = categoria Wikipedia; word_count = longitud documental; sin inventar fechas historicas"
        },
        "quality_note": "Auditar muestra_revision_extremos.csv y lineas_repetidas.csv antes de fijar el corpus."
    }
    (args.out / "informe_preparacion.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "PREPARACION CORPUS LAB 8 - WIKIPEDIA CIENTIFICA",
        f"Documentos fuente: {raw_count:,} | documentos citables preparados: {len(docs):,}",
        f"Articulos divididos: {report['source_documents_split']}",
        f"Exclusiones por motivo: {dict(filtered_reasons)}",
        f"Documentos por idioma: {dict(by_lang)}",
        "Longitudes palabras (min, mediana, p95, max): " + str(report["document_length_words"]),
        f"Chunks E5 256 tokens: {chunk_count if chunk_count is not None else 'NO CONTADOS'}",
        f"Por idioma en chunks: {dict(chunks_by_lang)}",
        f"Avisos/operaciones de limpieza: {len(audit)}",
        f"Control manual: {len(review)} documentos; ingesta de prueba: {len(ingest_sample)} documentos",
        f"Decisiones aplicadas: {dict(action_counter)}; pendientes: {len(pending_review)}",
        "ESTADO: CANDIDATO V5 PROVISIONAL; no ingerir ni modificar PostgreSQL todavia",
        "SALIDA: " + str(args.out),
    ]
    (args.out / "resumen_preparacion.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

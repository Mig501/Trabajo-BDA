#!/usr/bin/env python3
"""Revisión reproducible de calidad del corpus BDA Lab 8.

Solo LEE el corpus original/preparado y auditorías; no cambia PostgreSQL
ni archivos de preparación. Genera evidencias comparables para la revisión.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_SOURCE = '3d77f55c37b794d6d29e937bcaa4cdcc7e015701456a0d853cfbafe9d8e383fb'
EXPECTED_PREPARED = '093d1934776157ce64dfd2e9628ee82fa1e03a4af1aaaee60ac1c7b21cb24f03'
TAIL_HEADER = re.compile(r'(?i)(?:apendice_final_eliminado:)(.*?)@linea(\d+)')
WATCH_HEADINGS = {
    'gallery', 'list of discovered minor planets', 'lista de ediciones',
    'galeria', 'galería', 'references', 'referencias', 'bibliography',
    'bibliografía', 'notes', 'notas', 'sources', 'fuentes', 'external links',
    'enlaces externos', 'see also', 'véase también', 'vease tambien',
}


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonl_by_id(path: Path, id_field: str) -> tuple[dict, int]:
    result = {}
    n = 0
    with path.open('r', encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}, línea {lineno}: JSON inválido') from exc
            key = str(r.get(id_field, ''))
            if not key or key in result:
                raise ValueError(f'{path}, línea {lineno}: {id_field} vacío o repetido: {key}')
            result[key] = r
            n += 1
    return result, n


def read_csv(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def excerpt(text: str, n: int = 700) -> str:
    return text[:n].replace('\x00', '')


def main() -> None:
    ap = argparse.ArgumentParser(description='Preparar evidencias de calidad Lab 8, sin mutar corpus/BD')
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--prepared', type=Path, required=True)
    ap.add_argument('--audit', type=Path, required=True)
    ap.add_argument('--sample', type=Path, required=True)
    ap.add_argument('--repeated', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--drop-pct', type=float, default=20.0)
    ap.add_argument('--allow-hash-diff', action='store_true', help='Solo para probar con otra versión, NO recomendado en el proyecto')
    args = ap.parse_args()

    paths = [args.original, args.prepared, args.audit, args.sample, args.repeated]
    for p in paths:
        if not p.is_file():
            ap.error(f'No existe el archivo: {p}')
    sha_orig, sha_prepared = digest_file(args.original), digest_file(args.prepared)
    if not args.allow_hash_diff and (sha_orig != EXPECTED_SOURCE or sha_prepared != EXPECTED_PREPARED):
        ap.error('Las huellas del corpus NO coinciden con las verificadas en Lab 8. '
                 f'original={sha_orig}; preparado={sha_prepared}. '
                 'No mezcles auditoría con otra versión. Si es una prueba deliberada, usa --allow-hash-diff.')

    orig, n_orig = jsonl_by_id(args.original, 'document_id')
    prep, n_prep = jsonl_by_id(args.prepared, 'document_id')
    children = defaultdict(list)
    for d in prep.values():
        source_id = d.get('source_document_id') or d.get('parent_document_id') or d.get('document_id')
        if source_id not in orig:
            raise ValueError(f'Sin artículo de origen para: {source_id}')
        children[source_id].append(d)
    audit = read_csv(args.audit)
    sample = read_csv(args.sample)
    repeated = read_csv(args.repeated)
    out = args.out
    if out.resolve() in {p.parent.resolve() for p in paths}:
        ap.error('Selecciona carpeta de salida distinta de entradas')
    out.mkdir(parents=True, exist_ok=True)

    issues = []
    counts = Counter()
    removed_dir = out / 'recortes_texto'
    removed_dir.mkdir(exist_ok=True)
    for row in audit:
        kind, reason, sid = row.get('action', ''), row.get('reason', ''), row.get('source_document_id', '')
        if sid not in orig:
            raise ValueError(f'La auditoría menciona artículo inexistente en origen: {sid}')
        article = orig[sid]
        first = sorted(children.get(sid, []), key=lambda x: int(x.get('part_index') or 1))
        original_text = article.get('text', '')
        current_text = '\n\n'.join(x.get('text', '') for x in first)
        if kind == 'LIMPIEZA':
            m = re.search(r'palabras_antes:(\d+);despues:(\d+)', row.get('details', ''))
            if not m:
                continue
            before, after = map(int, m.groups())
            pct = (before - after) * 100.0 / before if before else 0.0
            if pct < args.drop_pct:
                continue
            hm = TAIL_HEADER.search(reason)
            removed_heading, line_no = (hm.group(1), int(hm.group(2))) if hm else ('SIN_LOCALIZAR', None)
            lines = original_text.splitlines()
            # La limpieza conserva la cantidad de saltos de línea antes de cortar.
            # Este recorte es evidencia a revisar, no garantía de alineación perfecta.
            tail = '\n'.join(lines[line_no - 1:]) if line_no is not None and line_no <= len(lines) else ''
            fname = re.sub(r'[^A-Za-z0-9_-]', '_', sid) + '.txt'
            (removed_dir / fname).write_text(
                f'ARTÍCULO: {article.get("title", "")}\nID: {sid}\n'
                f'MARCADOR: {removed_heading} (línea {line_no})\n'
                f'PALABRAS ANTES: {before}; DESPUÉS: {after}; RECORTE: {pct:.2f}%\n\n'
                '==== ÚLTIMOS 1500 CARACTERES CONSERVADOS ====\n'
                + current_text[-1500:] + '\n\n==== TEXTO ORIGINAL DESDE ENCABEZADO ====\n' + tail,
                encoding='utf-8')
            issues.append({
                'priority': 'ALTA', 'issue_type': 'recorte_mayor_20pct', 'source_document_id': sid,
                'language': article.get('language'), 'topic': article.get('topic'),
                'title': article.get('title'), 'drop_pct': f'{pct:.2f}',
                'reason': f'apéndice: {removed_heading}; línea {line_no}',
                'evidence_kept': current_text[-700:], 'evidence_removed': excerpt(tail),
                'full_evidence_path': str(removed_dir / fname), 'decision': '', 'notes': ''
            })
            counts['recortes_grandes'] += 1
        elif kind == 'REVISAR' and reason == 'posible_tema_entretenimiento':
            hit = re.search(r'(?i)fictional character|fictional superhero|comic book character|personaje ficticio|personaje de c[oó]mic|supervillano ficticio', current_text[:2500])
            issues.append({
                'priority': 'ALTA', 'issue_type': 'relevancia_cientifica', 'source_document_id': sid,
                'language': article.get('language'), 'topic': article.get('topic'),
                'title': article.get('title'), 'drop_pct': '',
                'reason': f'heurística por texto: {hit.group(0) if hit else "sin término visible"}',
                'evidence_kept': excerpt(current_text, 1000), 'evidence_removed': '',
                'full_evidence_path': '', 'decision': '', 'notes': ''
            })
            counts['dudas_tematicas'] += 1

    controls = []
    for row in sample:
        doc_id = row.get('document_id', '')
        if doc_id not in prep:
            raise ValueError(f'Muestra de control contiene documento no preparado: {doc_id}')
        last = row.get('end', '') or ''
        last_line = last.strip().splitlines()[-1].strip() if last.strip() else ''
        may_have_heading = last_line.casefold().strip(' :;-').strip() in WATCH_HEADINGS
        controls.append({
            'document_id': doc_id, 'language': row.get('language'), 'title': row.get('title'),
            'word_count': row.get('word_count'), 'beginning': row.get('start'),
            'ending': row.get('end'), 'flag_isolated_heading': 'SI' if may_have_heading else '',
            'correct_beginning': '', 'correct_ending': '', 'review_decision': '', 'notes': ''
        })
    issues.sort(key=lambda r: (r['issue_type'], -(float(r['drop_pct']) if r['drop_pct'] else 0), str(r['title'])))
    issue_headers = ['priority','issue_type','source_document_id','language','topic','title','drop_pct',
                     'reason','evidence_kept','evidence_removed','full_evidence_path','decision','notes']
    write_csv(out / 'revision_prioritaria.csv', issues, issue_headers)
    write_csv(out / 'revision_40_documentos.csv', controls,
              ['document_id','language','title','word_count','beginning','ending',
               'flag_isolated_heading','correct_beginning','correct_ending','review_decision','notes'])
    write_csv(out / 'lineas_repetidas_revision.csv', [
        {'line': row.get('line', ''), 'documents_with_line': row.get('documents_with_line', ''),
         'is_boilerplate': '', 'decision': '', 'notes': ''}
        for row in repeated], ['line','documents_with_line','is_boilerplate','decision','notes'])

    already_ingested = sorted({r['source_document_id'] for r in issues})
    stats = {
        'status':'PENDIENTE_REVISION_HUMANA',
        'original_sha256':sha_orig, 'prepared_sha256':sha_prepared,
        'original_articles':n_orig, 'prepared_documents':n_prep,
        'audit_rows':len(audit), 'prioritized_cases':len(issues),
        'large_removals':counts['recortes_grandes'],
        'thematic_flags':counts['dudas_tematicas'],
        'sample_documents':len(controls),
        'sample_possible_isolated_headings':sum(x['flag_isolated_heading']=='SI' for x in controls),
        'repeated_line_types':len(repeated),
        'unique_articles_to_review':len(already_ingested),
        'nothing_modified':True,
        'warnings':[
            'Los textos recortados deben validarse; porcentaje de recorte no equivale a error.',
            'Los casos temáticos son solo sospechas; no excluir automáticamente.',
            'Los 40 documentos necesitan revisión visual de inicio y fin.',
            'NO ejecutar ingesta completa hasta fijar versión y decidir cómo tratar los 240 documentos ya ingeridos.',
        ]
    }
    (out/'informe_cierre_calidad.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    summary = '\n'.join([
        'BDA LAB 8 — REVISION DE CIERRE DE CALIDAD (SIN CAMBIOS)',
        f'Artículos originales: {n_orig}; documentos preparados: {n_prep}',
        f'SHA256 origen: {sha_orig}', f'SHA256 preparados: {sha_prepared}',
        f'Recortes grandes >= {args.drop_pct:g}%: {stats["large_removals"]}',
        f'Dudas temáticas: {stats["thematic_flags"]}',
        f'Artículos distintos a revisar en prioridad: {stats["unique_articles_to_review"]}',
        f'Documentos de control: {len(controls)}',
        f'Extremos con posible encabezado aislado: {stats["sample_possible_isolated_headings"]}',
        f'Tipos de líneas repetidas: {len(repeated)}',
        'ESTADO: PENDIENTE_REVISION_HUMANA; NO modifica el corpus ni la BD',
        f'Salida: {out}',
    ]) + '\n'
    (out/'resumen_cierre_calidad.txt').write_text(summary,encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auditoría conservadora de metadatos para corpus de Wikipedia científica.

No altera el corpus. Usa P31/P17/P27/P575/P585/P571/P577/P569 con
semánticas distintas y trazabilidad por QID/propiedad. Guarda caché reanudable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

API_URL = 'https://www.wikidata.org/w/api.php'
TOPICS = ('fisica', 'matematicas', 'quimica', 'astronomia')
LANGUAGES = ('es', 'en')
QID_RE = re.compile(r'^Q[1-9][0-9]*$')
DATE_PROPS = {
    'discovery_year': 'P575',
    'point_in_time_year': 'P585',
    'inception_year': 'P571',
    'publication_year': 'P577',
    'birth_year': 'P569',
}
PROPS = ['P31', 'P17', 'P27', *DATE_PROPS.values()]
METADATA_COLUMNS = [
    'document_id','language','topic','title','source_category','wikidata_id',
    'wikidata_url','revision_id','url',
    'instance_of_qids','instance_of_labels_en',
    'entity_type','entity_type_rule',
    'country_qid','country','country_property',
    'citizenship_qid','citizenship',
    'discovery_year','event_year','point_in_time_year',
    'inception_year','publication_year','birth_year',
    'metadata_notes','wikidata_checked_at_utc',
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def write_csv(path: Path, records, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)


def read_corpus(path: Path):
    rows = []
    ids = set()
    with path.open(encoding='utf-8-sig') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f'JSONL incorrecto, línea {line_num}: {e}') from e
            if not isinstance(d, dict):
                raise ValueError(f'Línea {line_num}: se esperaba un objeto')
            for key in ('document_id', 'language', 'topic'):
                if not d.get(key):
                    raise ValueError(f'Línea {line_num}: falta {key}')
            if d['document_id'] in ids:
                raise ValueError(f'ID duplicado: {d["document_id"]}')
            ids.add(d['document_id'])
            rows.append(d)
    return rows


def stratified_sample(rows, sample_size: int, seed: int):
    if sample_size == 0:
        return sorted(rows, key=lambda d: d['document_id'])
    buckets = defaultdict(list)
    for d in rows:
        buckets[(d['language'], d['topic'])].append(d)
    keys = sorted(buckets)
    rng = random.Random(seed)
    for k in keys:
        rng.shuffle(buckets[k])
    selected = []
    base = sample_size // len(keys)
    leftover = sample_size % len(keys)
    for i, k in enumerate(keys):
        n = min(len(buckets[k]), base + (1 if i < leftover else 0))
        selected.extend(buckets[k][:n])
        buckets[k] = buckets[k][n:]
    # Redistribute any shortage deterministically without duplicating documents.
    pending = sample_size - len(selected)
    if pending > 0:
        extra = []
        for k in keys:
            extra.extend(buckets[k])
        rng.shuffle(extra)
        selected.extend(extra[:pending])
    return sorted(selected, key=lambda d: d['document_id'])


def qids_from_claims(ent, prop):
    statements = (ent.get('claims') or {}).get(prop) or []
    statements = [s for s in statements if s.get('rank') != 'deprecated']
    if any(s.get('rank') == 'preferred' for s in statements):
        statements = [s for s in statements if s.get('rank') == 'preferred']
    ids = set()
    for s in statements:
        v = ((s.get('mainsnak') or {}).get('datavalue') or {}).get('value')
        if isinstance(v, dict) and v.get('entity-type') == 'item':
            qid = v.get('id') or (f'Q{v["numeric-id"]}' if 'numeric-id' in v else '')
            if QID_RE.fullmatch(str(qid)):
                ids.add(str(qid))
    return sorted(ids)


def unique_year(ent, prop):
    statements = (ent.get('claims') or {}).get(prop) or []
    statements = [s for s in statements if s.get('rank') != 'deprecated']
    if any(s.get('rank') == 'preferred' for s in statements):
        statements = [s for s in statements if s.get('rank') == 'preferred']
    years = set()
    problems = []
    for s in statements:
        v = ((s.get('mainsnak') or {}).get('datavalue') or {}).get('value')
        if not isinstance(v, dict) or 'time' not in v:
            continue
        if v.get('precision', 0) < 9:
            problems.append('precision_inferior_a_anio')
            continue
        m = re.match(r'^([+-])(\d{4,})-', str(v['time']))
        if not m:
            problems.append('fecha_invalida')
            continue
        year = int(m.group(2)) * (-1 if m.group(1) == '-' else 1)
        if year <= 0 or year > 2100:
            problems.append('anio_fuera_de_rango_para_piloto')
            continue
        years.add(year)
    if len(years) == 1:
        return next(iter(years)), problems
    if len(years) > 1:
        problems.append('anios_incompatibles')
    return '', problems


def entity_type_from_instance(instance_ids, labels):
    if 'Q5' in instance_ids:
        return 'persona', 'P31:Q5'
    if any(x in instance_ids for x in ('Q3918', 'Q43229')):
        return 'institucion', 'P31:clase_directa_Q3918_o_Q43229'
    names = [labels.get(x, '').lower() for x in instance_ids]
    institution_terms = ('university', 'research institute', 'scientific society',
                         'academy of sciences', 'observatory', 'laboratory',
                         'educational institution', 'research organization',
                         'research organisation', 'college', 'institute of technology')
    instrument_terms = ('scientific instrument', 'observational instrument',
                        'measuring instrument', 'telescope', 'microscope', 'spectrometer')
    discovery_terms = ('scientific discovery', 'invention', 'scientific theory')
    event_terms = ('scientific event', 'historical event', 'scientific experiment')
    for term_list, typ in [
        (institution_terms,'institucion'),
        (instrument_terms,'instrumento'),
        (discovery_terms,'descubrimiento_o_invencion'),
        (event_terms,'acontecimiento'),
    ]:
        if any(any(term == name or name.startswith(term + ' ') for term in term_list)
               for name in names):
            return typ, 'P31:etiqueta_clase_heuristica_REVISAR'
    return 'sin_clasificar', 'P31:sin_equivalencia_verificada'


class Wikidata:
    def __init__(self, cache: Path, contact: str, delay: float, timeout: float):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': f'BDA-Scientific-RAG-MetadataAudit/1.0 ({contact})',
            'Accept': 'application/json',
        })
        self.delay = delay
        self.timeout = timeout
        self.remote_calls = 0

    def call(self, params):
        request = {'action': 'wbgetentities', 'format': 'json',
                   'formatversion': 2, **params}
        for n in range(5):
            try:
                resp = self.session.get(API_URL, params=request, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if n == 4:
                        resp.raise_for_status()
                    retry_header = resp.headers.get('Retry-After', '')
                    retry = float(retry_header) if retry_header.replace('.', '', 1).isdigit() else 2**n + 1
                    time.sleep(min(45, max(2, retry)))
                    continue
                resp.raise_for_status()
                data = resp.json()
                if 'error' in data:
                    raise RuntimeError(f'Error Wikidata API: {data["error"]}')
                self.remote_calls += 1
                time.sleep(self.delay)
                return data.get('entities', {})
            except (requests.Timeout, requests.ConnectionError):
                if n == 4:
                    raise
                time.sleep(2**n + 1)
        raise RuntimeError('Demasiados reintentos API Wikidata')

    def get_items(self, ids, cache_kind, props):
        dest = self.cache / cache_kind
        dest.mkdir(parents=True, exist_ok=True)
        results, uncached = {}, []
        for q in sorted(set(ids)):
            if not QID_RE.fullmatch(str(q)):
                continue
            path = dest / f'{q}.json'
            if path.exists():
                results[q] = json.loads(path.read_text(encoding='utf-8'))
            else:
                uncached.append(q)
        for ix in range(0, len(uncached), 25):
            batch = uncached[ix:ix+25]
            entities = self.call({'ids': '|'.join(batch), 'props': props,
                                  'languages': 'es|en', 'languagefallback': '1'})
            for q in batch:
                ent = entities.get(q) or {'id':q, 'missing':True}
                atomic_json(dest / f'{q}.json', ent)
                results[q] = ent
            print(f'  Wikidata {cache_kind}: {min(ix+25,len(uncached))}/{len(uncached)} IDs nuevos', flush=True)
        return results


def label_of(ent, preferred='es'):
    labels = ent.get('labels') or {}
    other = 'en' if preferred == 'es' else 'es'
    for lang in (preferred, other):
        v = labels.get(lang)
        if isinstance(v, dict) and v.get('value'):
            return v['value']
    return ''


def process(d, entities, labels, timestamp):
    qid = str(d.get('wikidata_id') or '')
    ent = entities.get(qid, {})
    issues = []
    if not QID_RE.fullmatch(qid):
        issues.append('wikidata_id_ausente_o_invalido')
    elif ent.get('missing'):
        issues.append('item_wikidata_no_disponible')
    types = qids_from_claims(ent, 'P31')
    raw_labels = {q:label_of(labels.get(q, {}), preferred='en') for q in types}
    typ, rule = entity_type_from_instance(types, {q:raw_labels[q].lower() for q in types})
    country_ids = qids_from_claims(ent, 'P17')
    citizen_ids = qids_from_claims(ent, 'P27')
    country_id = country_ids[0] if len(country_ids) == 1 else ''
    citizen_id = citizen_ids[0] if len(citizen_ids) == 1 else ''
    if len(country_ids) > 1:
        issues.append('P17_multiples_paises')
    if len(citizen_ids) > 1:
        issues.append('P27_multiples_ciudadanias')
    if typ != 'persona' and citizen_id:
        issues.append('P27_en_entidad_no_persona_verificar')
    dates = {}
    for field, prop in DATE_PROPS.items():
        dates[field], errs = unique_year(ent, prop)
        issues.extend(f'{prop}:{x}' for x in errs)
    # P585 no se extrapola a eventos de personas u objetos.
    event_year = dates['point_in_time_year'] if typ == 'acontecimiento' else ''
    if not event_year and dates['point_in_time_year']:
        issues.append('P585_no_convertido_a_event_year_por_tipo')
    country_label = label_of(labels.get(country_id, {})) if country_id else ''
    citizen_label = label_of(labels.get(citizen_id, {})) if citizen_id else ''
    if country_id and not country_label:
        issues.append('etiqueta_pais_no_disponible')
    if citizen_id and not citizen_label:
        issues.append('etiqueta_ciudadania_no_disponible')
    return {
        'document_id':d['document_id'],
        'language':d['language'],
        'topic':d['topic'],
        'title':d.get('title',''),
        'source_category':d.get('source_category',''),
        'wikidata_id':qid,
        'wikidata_url':f'https://www.wikidata.org/wiki/{qid}' if QID_RE.fullmatch(qid) else '',
        'revision_id':d.get('revision_id',''),
        'url':d.get('url',''),
        'instance_of_qids':'|'.join(types),
        'instance_of_labels_en':'|'.join(f'{q}:{raw_labels[q]}' for q in types),
        'entity_type':typ,
        'entity_type_rule':rule,
        'country_qid':country_id,
        'country':country_label,
        'country_property':'P17' if country_id else '',
        'citizenship_qid':citizen_id,
        'citizenship':citizen_label,
        'discovery_year':dates['discovery_year'],
        'event_year':event_year,
        'point_in_time_year':dates['point_in_time_year'],
        'inception_year':dates['inception_year'],
        'publication_year':dates['publication_year'],
        'birth_year':dates['birth_year'],
        'metadata_notes':'|'.join(sorted(set(issues))),
        'wikidata_checked_at_utc':timestamp,
    }


def summarize(rows, total_docs, stratum_counts, calls):
    total = len(rows)
    def count(key):
        return sum(bool(r.get(key)) for r in rows)
    fields = ['entity_type', 'instance_of_qids', 'country', 'citizenship',
              'discovery_year', 'event_year', 'point_in_time_year',
              'inception_year', 'publication_year', 'birth_year']
    coverage = {k:{'documents': count(k) if k != 'entity_type' else
                    sum(r['entity_type'] != 'sin_clasificar' for r in rows),
                    'pct':round(100 * (count(k) if k != 'entity_type' else
                    sum(r['entity_type'] != 'sin_clasificar' for r in rows)) / max(1,total),2)} for k in fields}
    by_language = defaultdict(lambda: Counter())
    for r in rows:
        by_language[r['language']]['documents'] += 1
        for k in fields:
            if r.get(k) and (k != 'entity_type' or r[k] != 'sin_clasificar'):
                by_language[r['language']][k] += 1
    combinations = Counter((r['language'],r['topic']) for r in rows)
    p31 = Counter()
    for r in rows:
        for q in r['instance_of_qids'].split('|'):
            if q:
                p31[q] += 1
    return {
        'status':'AUDITORIA_PILOTO_NO_ENRIQUECIMIENTO_VALIDADO',
        'timestamp_utc':utc_now(),
        'documents_in_corpus':total_docs,
        'sample_documents':total,
        'sampling':'estratificado_ES_EN_x_4_temas_semilla_fija; NO aleatorio uniforme del corpus completo',
        'sample_strata':{f'{a}:{b}':c for (a,b),c in sorted(combinations.items())},
        'wikidata_remote_calls':calls,
        'coverage':coverage,
        'entity_types':dict(Counter(r['entity_type'] for r in rows)),
        'top_p31':p31.most_common(30),
        'by_language':{k:dict(v) for k,v in sorted(by_language.items())},
        'revisions_unchanged': True,
        'warnings':[
            'Metadatos de Wikidata consultados en vivo, no congelados con las revisiones de Wikipedia.',
            'P17 (país) es distinto de P27 (ciudadanía); no convertir la nacionalidad de personas en lugar de descubrimiento.',
            'P575 indica descubrimiento; P571 creación; P585 punto temporal; P569 nacimiento; no intercambiar.',
            'Clasificación heurística por etiqueta P31 requiere validación manual.',
            'La ausencia de una propiedad en Wikidata no justifica inferirla del texto sin comprobación.',
            'Tras nuevos metadatos, auditar de nuevo preguntas cross-lingual y consultas con filtros.',
        ]
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', default='data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl')
    ap.add_argument('--out', default='data/corpus_wikipedia_ciencia/metadatos_piloto')
    ap.add_argument('--sample-size', type=int, default=400,
                    help='0 = todos los documentos, >0 = muestra estratificada')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--contact', default='https://github.com/Mig501/Trabajo-BDA')
    ap.add_argument('--delay', type=float, default=0.6)
    ap.add_argument('--timeout', type=float, default=35)
    args = ap.parse_args()
    if args.sample_size < 0:
        ap.error('--sample-size no puede ser negativo')
    corpus = Path(args.corpus)
    if not corpus.is_file():
        ap.error(f'No existe el corpus: {corpus}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    docs = read_corpus(corpus)
    sample = stratified_sample(docs, args.sample_size, args.seed)
    print(f'Corpus: {len(docs):,} documentos; muestra: {len(sample):,} documentos', flush=True)
    qids = sorted({str(x.get('wikidata_id')) for x in sample
                   if QID_RE.fullmatch(str(x.get('wikidata_id') or ''))})
    print(f'IDs Wikidata válidos a consultar: {len(qids)}', flush=True)
    client = Wikidata(out/'cache', args.contact, args.delay, args.timeout)
    entities = client.get_items(qids, 'entities', 'claims|labels')
    related = set()
    for e in entities.values():
        for p in ('P31','P17','P27'):
            related.update(qids_from_claims(e, p))
    labels = client.get_items(sorted(related), 'labels', 'labels')
    ts = utc_now()
    processed = [process(d, entities, labels, ts) for d in sample]
    write_csv(out/'metadatos_piloto.csv', processed, METADATA_COLUMNS)
    manual = []
    # Balanced review by strata, bias toward uncertainties.
    groups = defaultdict(list)
    for r in processed:
        groups[(r['language'],r['topic'])].append(r)
    for k, group in sorted(groups.items()):
        ranked = sorted(group, key=lambda r: (
            -bool(r['metadata_notes']),
            r['entity_type'] != 'sin_clasificar',
            r['document_id']))
        for r in ranked[:8]:
            manual.append({**r, 'manual_entity_type_ok':'',
                           'manual_country_ok':'', 'manual_year_semantics_ok':'',
                           'manual_notes':''})
    write_csv(out/'muestra_revision_manual.csv', manual,
              METADATA_COLUMNS + ['manual_entity_type_ok','manual_country_ok',
                                  'manual_year_semantics_ok','manual_notes'])
    report = summarize(processed,len(docs),None,client.remote_calls)
    report['input_sha256'] = hashlib.sha256(corpus.read_bytes()).hexdigest()
    report['seed'] = args.seed
    report['sample_size_requested'] = args.sample_size
    atomic_json(out/'informe_metadatos.json', report)
    lines = [
        'AUDITORIA PILOTO METADATOS WIKIDATA — BDA',
        '='*52,
        f'Corpus: {len(docs):,} artículos (sin modificar)',
        f'Muestra estratificada: {len(sample):,} artículos; QIDs consultados: {len(qids):,}',
        f'Peticiones Wikidata nuevas: {client.remote_calls}',
        'Cobertura de campos:',
    ]
    for field, v in report['coverage'].items():
        lines.append(f'  {field}: {v["documents"]}/{len(sample)} ({v["pct"]} %)')
    lines += [f'Tipos de entidad: {report["entity_types"]}',
              f'Salida: {out}',
              'IMPORTANTE: país P17 ≠ ciudadanía P27; año descubrimiento P575 ≠ fundación P571.',
              'Los valores derivados de etiquetas P31 son PROVISIONALES y necesitan revisión manual.',
              'No se ha modificado el corpus ni sus revisiones.']
    (out/'resumen_metadatos.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, RuntimeError) as exc:
        sys.exit(f'ERROR al consultar Wikidata: {exc}. Las respuestas ya descargadas siguen en caché; repite el comando.')

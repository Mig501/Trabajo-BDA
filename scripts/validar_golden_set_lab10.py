"""Validate the Lab 10 CSVs and source metadata, without retrieval or LLM calls."""
import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'lab10'
REPORT = ROOT / 'results' / 'lab10' / 'validacion_golden_set.json'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
Q_HEADER = ['query_id', 'query', 'query_language', 'cross_lingual', 'filters', 'source_doc']
U_HEADER = ['query_id', 'query', 'query_language']
TOPICS = {'fisica', 'matematicas', 'quimica', 'astronomia'}
LANGS = {'es', 'en'}
KEYS = {'language', 'topic', 'source_category', 'word_count_min', 'word_count_max'}
EXPECTED_TOPICS = {'fisica': 13, 'matematicas': 13, 'quimica': 12, 'astronomia': 12}


def read_csv(path, expected, errors):
    try:
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != expected:
                errors.append(f'{path.name}: cabecera incorrecta: {reader.fieldnames!r}')
                return []
            rows = []
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    errors.append(f'{path.name}, linea {reader.line_num}: numero de columnas incorrecto')
                    continue
                rows.append(row)
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        errors.append(f'{path.name}: {exc}')
        return []


def check_ids(rows, expected, name, errors):
    counts = Counter(r['query_id'] for r in rows)
    if len(rows) != len(expected):
        errors.append(f'{name}: {len(rows)} filas; esperadas {len(expected)}')
    for key, n in counts.items():
        if n > 1:
            errors.append(f'{name}: identificador duplicado {key!r}')
    if missing := expected - counts.keys():
        errors.append(f'{name}: IDs ausentes: {sorted(missing)}')
    if extra := counts.keys() - expected:
        errors.append(f'{name}: IDs inesperados: {sorted(extra)}')


def parse_filter(raw):
    if not raw.strip():
        return {}
    def unique_keys(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f'clave JSON duplicada: {k}')
            obj[k] = v
        return obj
    f = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(f, dict) or set(f) - KEYS:
        raise ValueError('debe ser un objeto JSON con claves admitidas')
    if 'language' in f and f['language'] not in ('es', 'en'):
        raise ValueError('language debe ser es o en')
    if 'topic' in f and f['topic'] not in tuple(TOPICS):
        raise ValueError('topic no admitido')
    if 'source_category' in f and (not isinstance(f['source_category'], str) or not f['source_category'].strip()):
        raise ValueError('source_category debe ser texto no vacio')
    for key in ('word_count_min', 'word_count_max'):
        if key in f and (type(f[key]) is not int or f[key] < 0):
            raise ValueError(f'{key} debe ser un entero no negativo')
    if f.get('word_count_min', 0) > f.get('word_count_max', float('inf')):
        raise ValueError('limites de longitud invertidos')
    return f


def matches(doc, f):
    for key in ('language', 'topic', 'source_category'):
        if key in f and doc[key] != f[key]:
            return False
    if 'word_count_min' in f and (doc['word_count'] is None or doc['word_count'] < f['word_count_min']):
        return False
    if 'word_count_max' in f and (doc['word_count'] is None or doc['word_count'] > f['word_count_max']):
        return False
    return True


def load_metadata():
    try:
        import psycopg as pg
    except ImportError:
        import psycopg2 as pg
    conn = pg.connect('')
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT current_database()')
            database = cur.fetchone()[0]
            if database != 'bda_wikipedia_v5':
                raise ValueError(f'base de datos incorrecta: {database}')
            cur.execute('''
                SELECT d.document_id, d.language, d.topic, d.source_category,
                       d.word_count, COUNT(c.document_id)
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.document_id
                    AND c.strategy_id = %s
                GROUP BY d.document_id, d.language, d.topic,
                         d.source_category, d.word_count
            ''', (STRATEGY,))
            return {r[0]: dict(zip(('language','topic','source_category','word_count','chunks'), r[1:])) for r in cur.fetchall()}
    finally:
        conn.close()


def main():
    errors, warnings = [], []
    q = read_csv(DATA / 'questions.csv', Q_HEADER, errors)
    u = read_csv(DATA / 'unanswerable.csv', U_HEADER, errors)
    check_ids(q, {str(i) for i in range(1,51)}, 'questions.csv', errors)
    check_ids(u, {f'U{i}' for i in range(1,6)}, 'unanswerable.csv', errors)
    seen = {}
    for r in q + u:
        key = r['query_id']
        normalized = ' '.join(unicodedata.normalize('NFC', r['query']).casefold().split())
        if not normalized:
            errors.append(f'{key}: pregunta vacia')
        elif normalized in seen:
            errors.append(f'{key}: pregunta duplicada de {seen[normalized]}')
        else:
            seen[normalized] = key
        if r['query_language'] not in LANGS:
            errors.append(f'{key}: idioma no valido')
    q_lang = Counter(r['query_language'] for r in q)
    u_lang = Counter(r['query_language'] for r in u)
    for name, counts in [('questions.csv', q_lang), ('unanswerable.csv', u_lang)]:
        if not LANGS <= counts.keys():
            errors.append(f'{name}: deben aparecer ambos idiomas')
    if q_lang != {'es':25, 'en':25}:
        warnings.append('Distribucion de idiomas con respuesta distinta de 25 ES / 25 EN')
    if u_lang != {'es':3, 'en':2}:
        warnings.append('Distribucion unanswerable distinta de 3 ES / 2 EN')

    print('Consultando metadatos de PostgreSQL...', flush=True)
    try:
        docs = load_metadata()
    except Exception as exc:
        docs = None
        errors.append(f'No se pudo validar PostgreSQL: {exc}')
    active = {k:v for k,v in (docs or {}).items() if v['chunks'] > 0}
    total = sum(v['chunks'] for v in active.values())
    if docs is not None and not total:
        errors.append('No hay chunks para la estrategia activa')
    if docs is not None and (len(active), total) != (6989, 50257):
        warnings.append('El corpus activo difiere del recuento anterior de 6989 documentos / 50257 chunks')

    details, topics, directions = [], Counter(), Counter()
    cross = filtered = language_only = 0
    for r in q:
        key = r['query_id']
        print(f'Validando Q{key}...', flush=True)
        cross_flag = r['cross_lingual']
        if cross_flag not in ('0','1'):
            errors.append(f'Q{key}: cross_lingual debe ser 0 o 1')
        cross += cross_flag == '1'
        try:
            f = parse_filter(r['filters'])
        except (ValueError, TypeError) as exc:
            errors.append(f'Q{key}: filtro invalido: {exc}')
            f = None
        if f is not None:
            filtered += bool(set(f) - {'language'})
            language_only += set(f) == {'language'}
            if cross_flag == '1' and 'language' in f:
                errors.append(f'Q{key}: filtro de idioma en pregunta cross-lingual; revisar')
        src = r['source_doc']
        if not src.strip():
            errors.append(f'Q{key}: source_doc vacio')
        d = (docs or {}).get(src)
        detail = {'query_id':key, 'source_doc':src, 'filters':f}
        if docs is not None:
            if d is None:
                errors.append(f'Q{key}: fuente inexistente: {src}')
            else:
                detail['source_metadata'] = d
                topics[d['topic']] += 1
                if d['chunks'] == 0:
                    errors.append(f'Q{key}: fuente sin chunks activos')
                if cross_flag == '1':
                    directions[f"{r['query_language']}->{d['language']}"] += 1
                    if r['query_language'] == d['language']:
                        errors.append(f'Q{key}: idioma de fuente igual al de pregunta cross-lingual')
                elif cross_flag == '0' and r['query_language'] != d['language']:
                    warnings.append(f'Q{key}: fuente en idioma distinto aunque cross_lingual=0')
                if f is not None:
                    detail['source_matches_filter'] = matches(d, f)
                    if not detail['source_matches_filter']:
                        errors.append(f'Q{key}: fuente no satisface el filtro')
            if f is not None:
                eligible = [v for v in active.values() if matches(v, f)]
                n = sum(v['chunks'] for v in eligible)
                detail.update(eligible_documents=len(eligible), eligible_chunks=n,
                              selectivity_pct=round(100*n/total, 4) if total else None)
                if not n:
                    errors.append(f'Q{key}: filtro sin chunks elegibles')
                elif f and n == total:
                    warnings.append(f'Q{key}: el filtro no reduce el corpus activo')
        details.append(detail)
    cross_pct = 100*cross/len(q) if q else 0
    if cross_pct < 20:
        errors.append('Menos del 20% de preguntas marcadas cross-lingual')
    if filtered < 20:
        errors.append('Menos de 20 preguntas con filtros distintos de solo idioma')
    if docs is not None and topics != EXPECTED_TOPICS:
        warnings.append('Distribucion tematica distinta de la planificada')
    if cross != 13 or filtered != 24:
        warnings.append('Cuotas distintas del recuento provisional de 13 cross-lingual y 24 filtros')
    summary = {'answerable':len(q), 'unanswerable':len(u), 'languages_answerable':dict(q_lang),
               'languages_unanswerable':dict(u_lang), 'cross_lingual_declared':cross,
               'cross_lingual_pct':round(cross_pct,2), 'cross_directions':dict(directions),
               'non_language_only_filters':filtered, 'language_only_filters':language_only,
               'topics_answerable':dict(topics), 'active_documents':len(active) if docs is not None else None,
               'active_chunks':total if docs is not None else None, 'strategy':STRATEGY}
    report = {'status':'ERROR' if errors else 'OK', 'summary':summary, 'errors':errors,
              'warnings':warnings, 'per_question':details,
              'manual_checks_not_repeated':['relevance', 'cross_lingual absence in query language', 'unanswerable absence', 'no-context Ollama answers'],
              'review_decisions':{str(i):'keep_original' for i in (19,21,25,33,42,48)}}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n' + json.dumps(summary, ensure_ascii=False, indent=2))
    for label, items in [('ERROR', errors), ('AVISO', warnings)]:
        for item in items:
            print(f'{label}: {item}')
    print(f'\nESTADO: {report["status"]} | Errores: {len(errors)} | Avisos: {len(warnings)}')
    print(f'Informe: {REPORT.relative_to(ROOT)}')
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Diagnóstico offline de fusión ponderada y stopwords. No cambia el retriever ni la BD."""
import json
import re
import unicodedata
from pathlib import Path
from statistics import mean

K = 5
CANDIDATES = 50
RRF_K = 60
WEIGHTS = (0.25, 0.5, 1.0)
OUT = Path(__file__).resolve().parents[1] / 'results/lab9/rag/evaluacion_fusion.json'
CONFIG = {'ES': 'pg_catalog.spanish', 'EN': 'pg_catalog.english'}


def key(row):
    return row['document_id'], row['strategy_id'], row['chunk_index']


def cleaned_question(db, q, lang):
    """Elimina stopwords en la lengua de origen; conserva tokens sin stemming doble."""
    tokens = list(dict.fromkeys(t.casefold() for t in re.findall(r'[^\W_]+', unicodedata.normalize('NFC', q))))
    rows = db.execute('''SELECT token, length(to_tsvector(%s::regconfig, token)) > 0
                         FROM unnest(%s::text[]) WITH ORDINALITY AS t(token, ord)
                         ORDER BY ord''', (CONFIG[lang], tokens)).fetchall()
    return ' '.join(t for t, keep in rows if keep), [t for t, keep in rows if not keep]


def fuse(vec, fts, weight):
    # Replica desempate interno de RRF para candidatos vectoriales ya recuperados.
    vec = sorted(vec, key=lambda x: (float(x['score']), key(x)))
    fts = sorted(fts, key=lambda x: (-float(x['score']), key(x)))
    merged = {}
    for branch, rows in (('vector_rank', vec), ('fts_rank', fts)):
        for rank, row in enumerate(rows, 1):
            record = merged.setdefault(key(row), {**row, 'vector_rank': None, 'fts_rank': None})
            record[branch] = rank
    for row in merged.values():
        vr, fr = row['vector_rank'], row['fts_rank']
        row['score'] = (1/(RRF_K+vr) if vr is not None else 0) + (weight/(RRF_K+fr) if fr is not None else 0)
    return sorted(merged.values(), key=lambda x: (-x['score'], key(x)))[:K]


def evidence(row, lang):
    # Control específico de estas dos preguntas, no un evaluador general de relevancia.
    text = unicodedata.normalize('NFC', row['chunk_text']).casefold()
    if lang == 'EN':
        return bool(re.search(r'\bvyatkin\b', text))
    return bool(re.search(r'(?:redescub\w*|rediscover\w*|excavat\w*|excav\w*)[^.!?\n]{0,100}\b1908\b|\b1908\b[^.!?\n]{0,100}(?:redescub\w*|rediscover\w*|excavat\w*|excav\w*)', text))


def summarize(rows, lang):
    ranks = [i for i, row in enumerate(rows, 1) if evidence(row, lang)]
    return {'hit_at_5': int(bool(ranks)), 'evidence_at_5': len(ranks),
            'first_evidence_rank': ranks[0] if ranks else None,
            'reciprocal_rank': 1/ranks[0] if ranks else 0,
            'results': [{**{n: r.get(n) for n in ('document_id','strategy_id','chunk_index','title','language','source_url','vector_rank','fts_rank')},
                         'score': float(r['score']), 'evidence': evidence(r, lang), 'text': r['chunk_text']} for r in rows]}


def main():
    from retriever_lab9 import connect, retrieve, encode_query, prepare_fts_query
    from probar_retrieval_lab9 import TEST_QUESTIONS
    reports = []
    with connect() as db:
        for lang, q in TEST_QUESTIONS:
            if lang not in CONFIG or 'ulugh beg' not in q.casefold():
                raise ValueError('Este diagnóstico solo admite las dos preguntas originales de Ulugh Beg.')
            emb = encode_query(q)
            clean, removed = cleaned_question(db, q, lang)
            if not clean:
                raise ValueError('Consulta vacía tras eliminar stopwords')
            own = lang.lower()
            other = 'en' if own == 'es' else 'es'
            for filters in ({}, {'topic': 'astronomia'}, {'language': own}, {'language': other}):
                common = dict(filters=filters, vector_backend='exact', candidate_k=CANDIDATES)
                vec = retrieve(db, q, mode='vector', k=CANDIDATES, query_vector=emb, **common)['results']
                raw = retrieve(db, q, mode='fts', k=CANDIDATES, fts_policy='or', **common)['results']
                cleaned = retrieve(db, clean, mode='fts', k=CANDIDATES, fts_policy='or', **common)['results']
                strict = retrieve(db, q, mode='hybrid', k=K, fts_policy='strict', query_vector=emb, **common)['results']
                raw_sql = retrieve(db, q, mode='hybrid', k=K, fts_policy='or', query_vector=emb, **common)['results']
                raw_offline = fuse(vec, raw, 1.0)
                # Comparación diagnóstica; empates en frontera de top 50 pueden alterar candidatos.
                same = [key(x) for x in raw_offline] == [key(x) for x in raw_sql]
                variants = {'vector': summarize(vec[:K], lang), 'strict_sql': summarize(strict, lang),
                            'or_sql': summarize(raw_sql, lang), 'or_offline_w1': summarize(raw_offline, lang)}
                for name, rows in (('or', raw), ('clean_or', cleaned)):
                    for w in WEIGHTS:
                        if name == 'or' and w == 1.0:
                            continue
                        variants[f'{name}_w{w:g}'] = summarize(fuse(vec, rows, w), lang)
                reports.append({'language':lang, 'question':q, 'filters':filters,
                    'clean_question':clean, 'removed_stopwords':removed,
                    'raw_fts_query':prepare_fts_query(q,'or'), 'clean_fts_query':prepare_fts_query(clean,'or'),
                    'counts':{'vector':len(vec),'raw_fts':len(raw),'clean_fts':len(cleaned)},
                    'raw_offline_matches_sql':same, 'variants':variants})
                print(f'\n{lang} {filters} | OR offline coincide SQL={same} | stopwords={removed}', flush=True)
                for name, result in variants.items():
                    print(f'  {name:20s} evidencia={result["evidence_at_5"]}/{K} primera={result["first_evidence_rank"]}')
    if not reports:
        raise RuntimeError('No se evaluó ninguna pregunta')
    summary = {}
    for name in reports[0]['variants']:
        rows = [r['variants'][name] for r in reports]
        summary[name] = {'hits':sum(x['hit_at_5'] for x in rows), 'cases':len(rows),
                         'evidence_total':sum(x['evidence_at_5'] for x in rows),
                         'mrr_at_5':mean(x['reciprocal_rank'] for x in rows)}
    status = 'DIAGNOSTICO_COMPLETADO' if all(r['raw_offline_matches_sql'] for r in reports) else 'REVISAR_EQUIVALENCIA_SQL_OFFLINE'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'status':status,'k':K,'candidate_k':CANDIDATES,'rrf_k':RRF_K,
         'note':'Control exploratorio de evidencia literal, no benchmark independiente; fusión ponderada en Python, no SQL.',
         'summary':summary,'reports':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nRESUMEN:')
    for name, result in summary.items():
        print(name, result)
    print('ESTADO:', status, '| Informe:', OUT)


if __name__ == '__main__':
    main()

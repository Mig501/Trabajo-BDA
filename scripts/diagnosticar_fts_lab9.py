#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnóstico de solo lectura: FTS ES/EN, selectividad y contribución RRF."""
import json
import math
from pathlib import Path

from retriever_lab9 import connect, retrieve, encode_query, STRATEGY, DEFAULT_RRF_K
from probar_retrieval_lab9 import TEST_QUESTIONS

OUT = Path('results/lab9/rag/diagnostico_fts.json')
CONFIG = {'ES': 'pg_catalog.spanish', 'EN': 'pg_catalog.english'}
CLEAN = {
    'ES': '¿En qué año se redescubrió el Observatorio de Ulugh Beg?',
    'EN': 'Who rediscovered the Ulugh Beg Observatory in 1908?',
}
VARIANTS = {
    'ES': {'keywords_and': 'Ulugh Beg observatorio', 'name_and': 'Ulugh Beg',
           'keywords_or': 'Ulugh OR Beg OR observatorio', 'positive_control': 'planeta'},
    'EN': {'keywords_and': 'Ulugh Beg observatory', 'name_and': 'Ulugh Beg',
           'keywords_or': 'Ulugh OR Beg OR observatory', 'positive_control': 'star'},
}
CANDIDATES = 50
K = 5


def key(row):
    return row['document_id'], row['strategy_id'], row['chunk_index']


def brief(row):
    return {**{k: row[k] for k in ('document_id', 'strategy_id', 'chunk_index', 'language', 'title')},
            'score': float(row['score']), 'vector_rank': row.get('vector_rank'),
            'fts_rank': row.get('fts_rank'), 'snippet': row['chunk_text'][:180]}


def inspect_fts(db, text, lang):
    cfg = CONFIG[lang]
    query = db.execute('SELECT websearch_to_tsquery(%s::regconfig, %s)::text', (cfg, text)).fetchone()[0]
    count = db.execute('''SELECT count(*) FROM public.chunks c
                         JOIN public.documents d ON d.document_id=c.document_id
                         WHERE c.strategy_id=%s AND c.language=%s
                         AND c.search_vector @@ websearch_to_tsquery(%s::regconfig, %s)''',
                       (STRATEGY, lang.lower(), cfg, text)).fetchone()[0]
    actual = retrieve(db, text, mode='fts', k=K, filters={'language': lang.lower()}, explain=True)
    consistent = actual['count'] == min(count, K)
    print(f'  {lang} | {query} | matches={count} | retriever={actual["count"]} | consistente={consistent}', flush=True)
    return {'text': text, 'tsquery': query, 'matches': count, 'retriever_count': actual['count'],
            'consistent': consistent, 'plan_indexes': actual['plan_indexes'],
            'results': [brief(x) for x in actual['results']]}


def inspect_rrf(db, text, lang):
    filters = {'language': lang.lower()}
    embedding = encode_query(text)
    common = dict(filters=filters, candidate_k=CANDIDATES, vector_backend='exact')
    v = retrieve(db, text, k=CANDIDATES, mode='vector', query_vector=embedding, explain=True, **common)
    f = retrieve(db, text, k=CANDIDATES, mode='fts', **common)
    h = retrieve(db, text, k=K, mode='hybrid', query_vector=embedding, explain=True, **common)
    vkeys = {key(x) for x in v['results']}
    fkeys = {key(x) for x in f['results']}
    f_ranks = {key(x): i for i, x in enumerate(f['results'], 1)}
    audit = []
    for x in h['results']:
        vr, fr = x['vector_rank'], x['fts_rank']
        expected = sum(1 / (DEFAULT_RRF_K + r) for r in (vr, fr) if r is not None)
        audit.append({**brief(x), 'expected_score': expected,
                      'score_ok': math.isclose(float(x['score']), expected, rel_tol=1e-9, abs_tol=1e-12),
                      'rank_range_ok': all(r is None or 1 <= r <= CANDIDATES for r in (vr, fr)) and (vr is not None or fr is not None),
                      'fts_rank_ok': fr == f_ranks.get(key(x)),
                      'in_standalone_union': key(x) in vkeys | fkeys,
                      'vector_membership_ok': (vr is not None) == (key(x) in vkeys),
                      'filter_ok': x['language'] == lang.lower()})
    both = sum(x['vector_rank'] is not None and x['fts_rank'] is not None for x in audit)
    fts_only = sum(x['vector_rank'] is None and x['fts_rank'] is not None for x in audit)
    vector_only = sum(x['vector_rank'] is not None and x['fts_rank'] is None for x in audit)
    flags = ('score_ok', 'rank_range_ok', 'fts_rank_ok', 'in_standalone_union', 'vector_membership_ok', 'filter_ok')
    audit_ok = bool(audit) and all(all(x[z] for z in flags) for x in audit)
    print(f'  RRF {lang} {text!r}: vector={v["count"]}, fts={f["count"]}, híbrido={h["count"]}, '
          f'ambos={both}, solo_fts={fts_only}, solo_vector={vector_only}, auditoría={audit_ok}', flush=True)
    return {'text': text, 'language': lang, 'filters': filters, 'counts': {'vector': v['count'], 'fts': f['count'], 'hybrid': h['count']},
            'candidate_overlap': len(vkeys & fkeys), 'both': both, 'fts_only': fts_only, 'vector_only': vector_only,
            'audit_ok': audit_ok, 'vector_indexes': v['plan_indexes'], 'hybrid_indexes': h['plan_indexes'],
            'results': audit}


def main():
    report = {'strategy': STRATEGY, 'candidate_k': CANDIDATES, 'k': K, 'encoding': {}, 'fts': {}, 'rrf': []}
    with connect() as db:
        for lang, original in TEST_QUESTIONS:
            clean = CLEAN[lang]
            report['encoding'][lang] = {'original': original, 'clean': clean, 'identical': original == clean,
                                        'original_escaped': original.encode('unicode_escape').decode('ascii')}
            print(f'\n{lang} | pregunta original = {report["encoding"][lang]["original_escaped"]} | coincide con limpia={original == clean}', flush=True)
            cases = {'original': original, 'clean': clean, **VARIANTS[lang]}
            # Cada pregunta se consulta en ambas configuraciones, como en el retriever.
            report['fts'][lang] = {label: {target: inspect_fts(db, text, target) for target in CONFIG}
                                   for label, text in cases.items()}
        print('\n--- RRF: controles positivos con backend exacto ---', flush=True)
        for lang in CONFIG:
            for text in ('Ulugh Beg', VARIANTS[lang]['positive_control']):
                report['rrf'].append(inspect_rrf(db, text, lang))
    report['positive_controls_ok'] = all(report['fts'][lang]['positive_control'][lang]['retriever_count'] > 0 for lang in CONFIG)
    report['fts_consistency_ok'] = all(x['consistent'] for cases in report['fts'].values() for targets in cases.values() for x in targets.values())
    report['rrf_contribution_demonstrated_by_language'] = {
        lang: any(x['language'] == lang and x['audit_ok'] and x['counts']['vector'] > 0 and x['counts']['fts'] > 0 and x['both'] > 0 for x in report['rrf'])
        for lang in CONFIG}
    report['status'] = ('CONTROLES_FTS_Y_RRF_OK' if report['positive_controls_ok'] and report['fts_consistency_ok']
                        and all(x['audit_ok'] for x in report['rrf']) and all(report['rrf_contribution_demonstrated_by_language'].values())
                        else 'REVISAR_DIAGNOSTICO')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'\nESTADO: {report["status"]} | Informe: {OUT}', flush=True)


if __name__ == '__main__':
    main()

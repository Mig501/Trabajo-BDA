#!/usr/bin/env python3
"""Comparación strict/OR con las mismas preguntas, embeddings y filtros."""
import json
import math
from pathlib import Path
from retriever_lab9 import connect, retrieve, encode_query, prepare_fts_query
from probar_retrieval_lab9 import TEST_QUESTIONS

K = 5
CANDIDATES = 50
OUT = Path('results/lab9/rag/comparacion_fts_strict_or.json')


def key(r):
    return (r['document_id'], r['strategy_id'], r['chunk_index'])


def brief(r):
    return {**{k: r.get(k) for k in ('document_id', 'strategy_id', 'chunk_index', 'title', 'language', 'source_url', 'vector_rank', 'fts_rank')},
            'score': float(r['score']), 'snippet': r['chunk_text'][:500]}


def audit(hyb, vec, fts):
    v = {key(r) for r in vec['results']}
    f = {key(r): i for i, r in enumerate(fts['results'], 1)}
    errors = []
    both = only_f = only_v = 0
    for r in hyb['results']:
        vr, fr = r['vector_rank'], r['fts_rank']
        both += vr is not None and fr is not None
        only_f += vr is None and fr is not None
        only_v += vr is not None and fr is None
        rk = key(r)
        expected = sum(1 / (60 + rank) for rank in (vr, fr) if rank is not None)
        if (not math.isclose(float(r['score']), expected, rel_tol=1e-9, abs_tol=1e-12)
                or (vr is not None and not 1 <= vr <= CANDIDATES)
                or (vr is None and fr is None)
                or fr != f.get(rk)
                or (vr is not None) != (rk in v)):
            errors.append(list(rk))
    return {'both': both, 'fts_only': only_f, 'vector_only': only_v, 'audit_ok': not errors, 'errors': errors}


def main():
    reports = []
    with connect() as db:
        for lang, q in TEST_QUESTIONS:
            own = lang.lower()
            other = 'en' if own == 'es' else 'es'
            embedding = encode_query(q)
            for filters in ({}, {'topic': 'astronomia'}, {'language': own}, {'language': other}):
                common = dict(filters=filters, vector_backend='exact', candidate_k=CANDIDATES, explain=True)
                vec = retrieve(db, q, mode='vector', k=CANDIDATES, query_vector=embedding, **common)
                report = {'language': lang, 'question': q, 'filters': filters,
                          'vector_count': vec['count'], 'vector_top': [brief(r) for r in vec['results'][:K]], 'policies': {}}
                print(f'\n{lang} {filters} | vector={vec["count"]}', flush=True)
                for policy in ('strict', 'or'):
                    fts = retrieve(db, q, mode='fts', k=CANDIDATES, fts_policy=policy, **common)
                    hyb = retrieve(db, q, mode='hybrid', k=K, query_vector=embedding, fts_policy=policy, **common)
                    a = audit(hyb, vec, fts)
                    report['policies'][policy] = {'fts_query': prepare_fts_query(q, policy),
                        'fts_count': fts['count'], 'hybrid_count': hyb['count'], 'audit': a,
                        'fts_indexes': fts['plan_indexes'], 'hybrid_indexes': hyb['plan_indexes'],
                        'fts_latency_ms': fts['latency_ms'], 'hybrid_latency_ms': hyb['latency_ms'],
                        'fts_top': [brief(r) for r in fts['results'][:K]],
                        'hybrid_top': [brief(r) for r in hyb['results']]}
                    print(f'  {policy}: FTS={fts["count"]}, hybrid={hyb["count"]}, ambos={a["both"]}, solo FTS={a["fts_only"]}, audit={a["audit_ok"]}')
                    print('   FTS:', [(r['title'], r['language']) for r in fts['results'][:3]])
                    print('   RRF:', [(r['title'], r['language']) for r in hyb['results'][:3]])
                reports.append(report)
    ok = all(p['audit']['audit_ok'] for r in reports for p in r['policies'].values())
    status = 'AUDITORIAS_OK' if ok else 'REVISAR_AUDITORIAS'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'status': status, 'k': K, 'candidate_k': CANDIDATES, 'reports': reports}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ESTADO:', status, '| Informe:', OUT)


if __name__ == '__main__':
    main()

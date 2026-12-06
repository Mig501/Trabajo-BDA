#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verifica 3 modos, procedencia RRF, filtros y pregunta cross-language."""
import argparse
import json
from pathlib import Path
from retriever_lab9 import connect,retrieve,STRATEGY

TEST_QUESTIONS=[
    ('ES','¿En qué año se redescubrió el Observatorio de Ulugh Beg?'),
    ('EN','Who rediscovered the Ulugh Beg Observatory in 1908?'),
]

def brief(r):
    return {'document_id':r['document_id'],'title':r['title'],
            'chunk_index':r['chunk_index'],'language':r['language'],
            'score':float(r['score']),'snippet':r['chunk_text'][:170]}

def key(r):
    return r['document_id'],r['strategy_id'],r['chunk_index']


def run(q,db,backend,k,candidate_k,filters):
    vec=retrieve(db,q,k=candidate_k,mode='vector',filters=filters,vector_backend=backend)
    fts=retrieve(db,q,k=candidate_k,mode='fts',filters=filters)
    hyb=retrieve(db,q,k=k,mode='hybrid',filters=filters,vector_backend=backend,candidate_k=candidate_k)
    union={key(x) for x in vec['results']} | {key(x) for x in fts['results']}
    outsiders=[key(x) for x in hyb['results'] if key(x) not in union]
    if outsiders:
        raise RuntimeError('RRF devolvió candidatos ajenos a ambas ramas: '+str(outsiders))
    return {'question':q,'filters':filters,'mode':'hybrid',
            'counts':{'vector':vec['count'],'fts':fts['count'],'hybrid':hyb['count']},
            'hybrid_outside_candidates':outsiders,
            'results':{label:[brief(x) for x in val['results'][:k]] for label,val in
                       [('vector',vec),('fts',fts),('hybrid',hyb)]}}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/lab9/rag/retrieval_smoke.json')
    p.add_argument('--backend',choices=['exact','hnsw'],default='exact')
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--candidate-k',type=int,default=50)
    args=p.parse_args()
    reports=[]
    with connect() as db:
        for lang,q in TEST_QUESTIONS:
            for f in ({},{'topic':'astronomia'},{'language':'es'} if lang=='EN' else {'language':'en'}):
                print(f'Prueba {lang}, filtros={f}',flush=True)
                report=run(q,db,args.backend,args.k,args.candidate_k,f)
                reports.append(report)
                print('Resultados:',report['counts'],'| ajenos RRF:',len(report['hybrid_outside_candidates']))
                for name,rows in report['results'].items():
                    print(name,':',[(x['title'],x['language']) for x in rows[:3]])
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'status':'OK','backend':args.backend,'reports':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    print('ESTADO: OK | Informe:',out)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9 §3.3: demuestra falta de k en HNSW con filtro, y remedio documentado.

No cambia índices, datos ni parámetros globales. Inspecciona EXPLAIN en misma tx.
"""
import argparse
import json
from pathlib import Path
from retriever_lab9 import connect,retrieve

FILTER = {'source_category':'Category:Discoverers of chemical elements'}
QUESTIONS=[
 '¿Quién descubrió nuevos elementos químicos?',
 'What is the history of the periodic table?',
 'Explain the history of astronomy and celestial observation',
 '¿Qué es el movimiento de precesión?',
 'Who discovered the neutron?',
 '¿Qué matemáticos trabajaron sobre geometría no euclidiana?',
 'What were the main achievements of the Apollo program?',
 '¿Cómo se desarrolló la teoría electromagnética?',
]

def compact(result):
    return {'count':result['count'],'latency_ms':result['latency_ms'],
            'plan_indexes':result['plan_indexes'],
            'ids':[str(r['document_id']) for r in result['results']]}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/lab9/rag/diagnostico_filtro_hnsw.json')
    p.add_argument('--k',type=int,default=10)
    a=p.parse_args()
    reports=[]
    with connect() as db:
        eligible=db.execute('''SELECT count(*) FROM chunks c JOIN documents d USING(document_id)
                                WHERE d.source_category=%s''',(FILTER['source_category'],)).fetchone()[0]
        if eligible<a.k: raise RuntimeError('El filtro no tiene suficientes chunks; elegir otro')
        for q in QUESTIONS:
            print('Pregunta:',q,flush=True)
            b=retrieve(db,q,mode='vector',k=a.k,filters=FILTER,vector_backend='hnsw',
                       ef_search=20,iterative_scan='off',explain=True,require_hnsw=True)
            record={'question':q,'filter':FILTER,'eligible_chunks':eligible,'before':compact(b)}
            print('  HNSW 20 sin remedio:',b['count'],'/',a.k)
            if b['count']<a.k:
                a1=retrieve(db,q,mode='vector',k=a.k,filters=FILTER,vector_backend='hnsw',
                            ef_search=200,iterative_scan='strict_order',explain=True,require_hnsw=True)
                record['after_iterative']=compact(a1)
                print('  Con iterative strict + ef=200:',a1['count'],'/',a.k)
                if a1['count']<a.k:
                    exact=retrieve(db,q,mode='vector',k=a.k,filters=FILTER,vector_backend='exact',explain=True)
                    record['exact_fallback']=compact(exact)
                    print('  Fallback exacto:',exact['count'],'/',a.k)
                reports.append(record)
                break
            reports.append(record)
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    observed=next((x for x in reports if x['before']['count']<a.k),None)
    payload={'status':'CASO_DOCUMENTADO' if observed else 'NO_SE_OBSERVO_EN_LAS_PREGUNTAS_PROBADAS',
             'filter':FILTER,'eligible_chunks':eligible,'k':a.k,'queries_tested':len(reports),
             'example':observed,'all_tests':reports}
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ESTADO:',payload['status'],'| Informe:',path)

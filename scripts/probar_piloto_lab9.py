#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prueba answer() con las cinco preguntas piloto reales P01-P05 de la propuesta.
Guarda resultados para revisión manual de evidencia/citas; NO puntúa fidelidad automática.
"""
import argparse
import csv
import json
from datetime import datetime,timezone
from pathlib import Path
from retriever_lab9 import connect
from rag_lab9 import answer

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--questions',default='data/preguntas_piloto_lab9.csv')
    p.add_argument('--out',default='results/lab9/rag/piloto_preguntas_5.json')
    p.add_argument('--backend',choices=['exact','hnsw'],default='exact')
    p.add_argument('--mode',choices=['vector','fts','hybrid'],default='hybrid')
    p.add_argument('--k',type=int,default=10)
    a=p.parse_args()
    rows=list(csv.DictReader(open(a.questions,encoding='utf-8-sig',newline='')))
    if len(rows)!=5 or {r['question_id'] for r in rows}!={f'P{i:02}' for i in range(1,6)}:
        raise SystemExit('Se esperaban exactamente las cinco preguntas P01-P05')
    findings=[]
    with connect() as db:
        for row in rows:
            gold_id=row['source_document_id']
            present=db.execute('SELECT EXISTS(SELECT 1 FROM documents WHERE document_id=%s)',(gold_id,)).fetchone()[0]
            if not present:
                print(f'AVISO: documento de referencia {gold_id} no figura en el corpus final')
            print('CONSULTA',row['question_id'],row['question'],flush=True)
            result=answer(db,row['question'],k=a.k,mode=a.mode,vector_backend=a.backend)
            result['question_id']=row['question_id']
            result['expected_answer']=row['expected_answer']
            result['gold_document_id']=gold_id
            result['gold_document_present']=present
            result['gold_doc_retrieved']=gold_id in {s['document_id'] for s in result['sources']}
            findings.append(result)
            print('RESPUESTA:',result['answer'][:650],flush=True)
            print('CITAS:',result['citations']['cited_document_ids'],
                  '| ref en contexto:',result['gold_doc_retrieved'],'| inventadas:',result['citations']['invented_numbers'])
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),
                                'model':findings[0].get('llm',{}).get('model'),
                                'backend':a.backend,'mode':a.mode,'results':findings},
                                ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('ESTADO: PRUEBA COMPLETADA | revisar manualmente soporte de citas |',path)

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
            audit=result['citations']
            cited_ids=audit['cited_document_ids']
            result['cited_ids_exist_in_db']=all(
                db.execute('SELECT EXISTS(SELECT 1 FROM documents WHERE document_id=%s)',(did,)).fetchone()[0]
                for did in cited_ids)
            result['gold_doc_cited']=gold_id in cited_ids
            result['generation_ok']=bool(result['answer'].strip()) and (
                result.get('abstained_without_llm',False) or
                result.get('llm',{}).get('generation_ok',False))
            result['citation_structure_ok']=bool(result['generation_ok'] and
                not audit['invented_numbers'] and result['cited_ids_exist_in_db'] and
                (cited_ids or audit['abstention_detected']))
            findings.append(result)
            print('RESPUESTA:',result['answer'][:650] or '[VACÍA]',flush=True)
            print('GENERACIÓN:',result['generation_ok'],
                  '| finish:',result.get('llm',{}).get('finish_reason'),
                  '| citas válidas sintácticamente:',result['citation_structure_ok'],
                  '| ref citada:',result['gold_doc_cited'],flush=True)
            print('CITAS:',result['citations']['cited_document_ids'],
                  '| ref en contexto:',result['gold_doc_retrieved'],'| inventadas:',result['citations']['invented_numbers'])
    generation_ok=sum(r['generation_ok'] for r in findings)
    citation_ok=sum(r['citation_structure_ok'] for r in findings)
    technical_ok=generation_ok==citation_ok==len(findings)
    summary={'generation_ok':generation_ok,'citation_structure_ok':citation_ok,
             'gold_doc_retrieved':sum(r['gold_doc_retrieved'] for r in findings),
             'gold_doc_cited':sum(r['gold_doc_cited'] for r in findings),
             'abstentions':sum(r['citations']['abstention_detected'] for r in findings),
             'cases':len(findings)}
    status='PENDIENTE_REVISION_MANUAL' if technical_ok else 'FALLO_VALIDACION_TECNICA'
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),
                                'model':findings[0].get('llm',{}).get('model'),
                                'backend':a.backend,'mode':a.mode,'status':status,
                                'summary':summary,'results':findings},
                                ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('RESUMEN:',summary)
    print('ESTADO:',status,'| revisar manualmente respuestas y soporte de citas |',path)
    if not technical_ok:
        raise SystemExit(1)

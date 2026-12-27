#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exporta evidencia de chunks para preguntas cuyo Hit@5 cambia en chunking.

Desde la raiz del proyecto:
  python scripts/exportar_evidencia_chunking.py
  python scripts/exportar_evidencia_chunking.py --query-ids 11,26,27,43

Lee el ultimo analysis_candidates.json de chunking, reejecuta solo busquedas
vectoriales exactas y guarda los top-5 chunks/documentos del baseline y chunking.
No modifica PostgreSQL, juicios ni resultados existentes.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'results/lab12/runs'
BASE='fixed_256_no_overlap_e5_v1'
ALT='fixed_256_overlap_64_e5_v1'


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def latest_candidates():
    found=[]
    for p in RUNS.glob('chunking_*/analysis_candidates.json'):
        try:
            d=json.loads(p.read_text(encoding='utf-8-sig'))
        except (OSError,ValueError):
            continue
        if d.get('provisional') is False:
            found.append((p.stat().st_mtime_ns,p,d))
    require(found,'No encuentro analysis_candidates.json definitivo de chunking')
    _,path,data=max(found)
    return path,data


def get_top_documents(db,rlib,pool,q,strategy,vector,requested=5):
    old_retriever=rlib.STRATEGY
    old_pool=pool.STRATEGY
    try:
        rlib.STRATEGY=strategy
        pool.STRATEGY=strategy
        eligible=pool.eligible_documents(db,q['filters'])
        total=sum(eligible.values())
        require(total>0,f'Q{q["query_id"]}/{strategy}: sin chunks elegibles')
        k=min(10,total)
        seen={}; attempts=[]
        while True:
            result=rlib.retrieve(db,q['query'],mode='vector',k=k,
                filters=q['filters'] or None,vector_backend='exact',
                candidate_k=max(50,k),query_vector=vector,explain=True)
            rows=result['results']
            require(not (set(result['plan_indexes'] or []) & {rlib.HNSW_INDEX}),
                    f'Q{q["query_id"]}/{strategy}: plan aproximado')
            require(all(r['strategy_id']==strategy and r['document_id'] in eligible for r in rows),
                    f"Q{q['query_id']}/{strategy}: resultado fuera de estrategia/filtro")
            attempts.append(k)
            for row in rows:
                if row['document_id'] not in seen:
                    seen[row['document_id']]=dict(document_id=row['document_id'],
                        language=row['language'],title=row['title'],source_url=row['source_url'],
                        topic=row['topic'],source_category=row['source_category'],
                        chunk_index=row['chunk_index'],chunk_text=row['chunk_text'],
                        score=float(row['score']))
                    if len(seen)>=requested: break
            if len(seen)>=requested or len(rows)<k or k>=total:
                break
            k=min(total,100,k*2)
            require(k>attempts[-1],f'Q{q["query_id"]}: limite para reunir documentos')
        return list(seen.values())[:requested],attempts
    finally:
        rlib.STRATEGY=old_retriever
        pool.STRATEGY=old_pool


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path)
    parser.add_argument('--query-ids',default='11,26,27,43',
                        help='IDs separados por coma. Por defecto incluye dos mejoras cross-lingual, una filtrada y una regresion.')
    args=parser.parse_args()
    if args.candidates:
        path=args.candidates.resolve()
        data=json.loads(path.read_text(encoding='utf-8-sig'))
    else:
        path,data=latest_candidates()
    require(data.get('provisional') is False,'Candidatos provisionales. Ejecuta primero la evaluacion final.')
    wanted=[x.strip() for x in args.query_ids.split(',') if x.strip()]
    require(len(wanted)==len(set(wanted)),'IDs duplicados')
    candidates={str(c['query_id']):c for c in data.get('candidates',[])}
    missing=set(wanted)-candidates.keys()
    require(not missing,f'IDs sin cambios de ranking en analysis_candidates: {sorted(missing)}')
    qids=[candidates[qid] for qid in wanted]
    import retriever_lab9 as rlib
    import construir_pool_lab10 as pool
    require(rlib.MODEL_NAME=='intfloat/multilingual-e5-base','Modelo distinto al baseline')
    evidence=[]
    with rlib.connect() as db:
        require(db.execute('SELECT current_database()').fetchone()[0]==rlib.DATABASE,'BD inesperada')
        for c in qids:
            q=dict(query_id=str(c['query_id']),query=c['query'],filters=c['filters'],
                   source_doc=c['source_doc'])
            vec=rlib.encode_query(q['query'])
            by={}
            for name,strategy,expected in (
                ('baseline',BASE,c['baseline']),('chunking',ALT,c['experiment'])):
                docs,attempts=get_top_documents(db,rlib,pool,q,strategy,vec)
                expected_ids=[x['doc_id'] for x in expected[:5]]
                actual_ids=[x['document_id'] for x in docs]
                require(actual_ids==expected_ids,
                        f'Q{q["query_id"]}/{name}: top5 real {actual_ids} difiere de candidatos {expected_ids}')
                labels={x['doc_id']:x['relevant'] for x in expected}
                for rank,d in enumerate(docs,1):
                    d.update(rank=rank,relevant=labels.get(d['document_id']))
                by[name]=dict(top5=docs,k_attempts=attempts)
            evidence.append(dict(query_id=q['query_id'],query=q['query'],
                cross_lingual=c['cross_lingual'],filters=c['filters'],source_doc=c['source_doc'],
                baseline_hit=c['baseline_hit'],experiment_hit=c['experiment_hit'],
                baseline_mrr=c['baseline_mrr'],experiment_mrr=c['experiment_mrr'],
                baseline_source_rank=c['baseline_source_rank'],
                experiment_source_rank=c['experiment_source_rank'],rankings=by))
    out=path.with_name('question_chunk_evidence.json')
    require(not out.exists(),f'No sobrescribir evidencia existente: {out}')
    payload=json.dumps(dict(candidate_file=str(path),created_at_utc=datetime.now(timezone.utc).isoformat(),
        note='Exact vector retrieval. Each listed chunk is the first returned chunk for that document.',
        questions=evidence),ensure_ascii=False,indent=2)+'\n'
    fd,tmp=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        os.replace(tmp,out)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print(f'EVIDENCIA EXPORTADA | preguntas={len(evidence)} | chunks={sum(len(x["rankings"][m]["top5"]) for x in evidence for m in ("baseline","chunking"))}')
    print('Archivo:',out)


if __name__=='__main__': main()

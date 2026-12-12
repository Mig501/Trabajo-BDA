#!/usr/bin/env python3
"""Lab 11, seccion 1. Evaluacion documental del baseline, sin LLM.
Ejecutar desde el proyecto: python scripts/evaluar_baseline_lab11.py
No modifica PostgreSQL, el golden set ni el pool. No sobrescribe results/baseline.
"""
from __future__ import annotations
import csv
import hashlib
import json
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/lab10'
OUT = ROOT / 'results/baseline'
CHECKS = ROOT / 'results/lab11/baseline_checks'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
MODEL = 'intfloat/multilingual-e5-base'
MODES = ('vector', 'fts', 'hybrid')
Q_FIELDS = ['query_id','query','query_language','cross_lingual','filters','source_doc']
J_FIELDS = ['query_id','doc_id','relevant']
R_FIELDS = ['query_id','mode','rank','document_id','language','chunk_index','chunk_rank']
METRICS = ['hit@5','precision@5','MRR@5','source@10']
PER_FIELDS = ['query_id','mode',*METRICS,'source_rank','document_ids','documents_returned']
GROUPS = ('all','cross_lingual','filtered','neither')
OUTPUT_FILES = ('results_per_query.csv','metrics.csv','unjudged.csv','explain.txt','config.txt')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read_csv(path, header):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f, strict=True)
        require(rd.fieldnames == header, f'{path}: cabecera incorrecta {rd.fieldnames}')
        rows = list(rd)
        require(all(None not in r and all(v is not None for v in r.values()) for r in rows),f'{path}: fila incompleta')
        return rows


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def load_inputs():
    questions = read_csv(DATA/'questions.csv', Q_FIELDS)
    judgments = read_csv(DATA/'judgments.csv', J_FIELDS)
    print(f'Preguntas leidas: {len(questions)} | Juicios leidos: {len(judgments)}', flush=True)
    require(bool(questions),'Golden set vacio')
    qmap = {q['query_id']:q for q in questions}
    require(len(qmap)==len(questions),'IDs de preguntas duplicados')
    for q in questions:
        require(q['query_id'].isdigit() and q['query'].strip() and q['source_doc'].strip(),f'Pregunta invalida: {q}')
        require(q['cross_lingual'] in ('0','1') and q['query_language'] in ('es','en'),f'Q{q["query_id"]}: metadatos invalidos')
        q['parsed_filters'] = json.loads(q['filters'] or '{}')
        require(isinstance(q['parsed_filters'],dict),f'Q{q["query_id"]}: filters no es objeto JSON')
    labels = defaultdict(dict)
    for r in judgments:
        qid,did,v = r['query_id'],r['doc_id'],r['relevant']
        require(qid in qmap and did.strip(),f'Juicio sin pregunta/documento valido: {r}')
        require(v in ('0','1'),f'Juicio distinto de 0 o 1: {r}')
        require(did not in labels[qid],f'Juicio duplicado: {qid}, {did}')
        labels[qid][did] = int(v)
    for q in questions:
        qid=q['query_id']
        require(bool(labels[qid]),f'Q{qid}: no tiene juicios')
        require(labels[qid].get(q['source_doc'])==1,f'Q{qid}: source_doc no juzgado como 1')
    ranks=defaultdict(list)
    for r in read_csv(DATA/'pool_runs.csv', R_FIELDS):
        qid,mode=r['query_id'],r['mode']
        require(qid in qmap and mode in MODES,f'Run invalido: {r}')
        ranks[qid,mode].append((int(r['rank']),r['document_id']))
    pool={}
    for qid in qmap:
        for mode in MODES:
            pairs=sorted(ranks[qid,mode]); ids=[d for _,d in pairs]
            require(len(ids)<=5 and len(set(ids))==len(ids) and [i for i,_ in pairs]==list(range(1,len(ids)+1)),f'Q{qid}/{mode}: ranking del pool invalido')
            pool[qid,mode]=ids
    return sorted(questions,key=lambda q:int(q['query_id'])),labels,pool


def score(ids, labels, source):
    require(len(ids)<=10 and len(set(ids))==len(ids),'Ranking documental invalido')
    positions=[i for i,d in enumerate(ids[:5],1) if labels.get(d)==1]
    rank=ids.index(source)+1 if source in ids else None
    return {'hit@5':int(bool(positions)), 'precision@5':len(positions)/5,
            'MRR@5':1/positions[0] if positions else 0.0,
            'source@10':int(rank is not None), 'source_rank':rank}


def self_test():
    assert score(['a','b','c'],{'a':0,'b':1,'c':1},'c')=={'hit@5':1,'precision@5':.4,'MRR@5':.5,'source@10':1,'source_rank':3}
    assert score([],{'s':1},'s')=={'hit@5':0,'precision@5':0,'MRR@5':0,'source@10':0,'source_rank':None}
    assert score(['a','b','c','d','e','s'],{'s':1},'s')=={'hit@5':0,'precision@5':0,'MRR@5':0,'source@10':1,'source_rank':6}
    assert score(['a','b','c','d','s'],{'s':1},'s')['MRR@5']==.2
    assert score(['unknown'],{'s':1},'s')['precision@5']==0


def group_ids(questions):
    return {'all':{q['query_id'] for q in questions},
            'cross_lingual':{q['query_id'] for q in questions if q['cross_lingual']=='1'},
            'filtered':{q['query_id'] for q in questions if q['parsed_filters']},
            'neither':{q['query_id'] for q in questions if q['cross_lingual']=='0' and not q['parsed_filters']}}


def first_distinct(rows):
    return list(dict.fromkeys(r['document_id'] for r in rows))[:10]


def save_plan(fp, result, title, forbidden, exact):
    plan=result.get('explain'); indexes=result.get('plan_indexes')
    require(plan is not None and isinstance(indexes,(list,tuple,set)),f'{title}: falta EXPLAIN real')
    fp.write(f'\n=== {title} ===\nIndices: {sorted(indexes)}\n')
    fp.write(json.dumps(plan,ensure_ascii=False,indent=2,default=str)+'\n'); fp.flush()
    if exact:
        require(not(set(indexes)&forbidden),f'{title}: se uso indice de embeddings {set(indexes)&forbidden}')
    return set(indexes)


def retrieve_ten(db, retrieve, q, mode, vec, eligible, forbidden, fp, cfg):
    total=sum(eligible.values())
    require(total>0,f'Q{q["query_id"]}: sin chunks elegibles')
    # Misma secuencia de k y candidate_k del pool hasta 5 documentos; luego ampliar.
    k=min(cfg['initial_k'],total)
    initial_prefix=None
    while True:
        candidate=max(cfg['initial_candidate_k'],k)
        kw=dict(k=k,mode=mode,filters=q['parsed_filters'] or None,vector_backend='exact',
                candidate_k=candidate,rrf_k=cfg['rrf_k'],fts_policy=cfg['fts_policy'],explain=mode!='fts')
        if mode!='fts': kw['query_vector']=vec
        result=retrieve(db,q['query'],**kw)
        rows=list(result['results'])
        require(len(rows)<=k and result.get('count',len(rows))==len(rows),'Recuento de chunks incoherente')
        require(all(r['document_id'] in eligible and r.get('strategy_id')==STRATEGY for r in rows),'Resultado fuera de estrategia o filtro')
        keys=[(r['document_id'],r['chunk_index']) for r in rows]
        require(len(keys)==len(set(keys)),'Chunks duplicados')
        if mode!='fts':
            save_plan(fp,result,f'EXACT Q{q["query_id"]} {mode} k={k} candidate_k={candidate}',forbidden,True)
            require(len(rows)==k,f'{mode}: faltan chunks exactos ({len(rows)}/{k})')
        ids=first_distinct(rows)
        exhausted=len(rows)<k or k==total or len(ids)==len(eligible)
        if initial_prefix is None and (len(ids)>=5 or exhausted): initial_prefix=ids[:5]
        if len(ids)>=10 or exhausted:
            return ids,initial_prefix,k,candidate
        # API Lab 9 admite k<=100. No simular agotamiento ni dar metricas incompletas.
        require(k<100,f'Q{q["query_id"]}/{mode}: limite k=100 sin 10 documentos ni agotamiento; ampliar API antes de evaluar')
        k=min(total,100,k*2)


def aggregate(rows, groups):
    out=[]
    for mode in MODES:
        for group,ids in groups.items():
            selected=[r for r in rows if r['mode']==mode and r['query_id'] in ids]
            require(len(selected)==len(ids),f'Grupo incompleto: {mode}/{group}')
            out.append(dict(mode=mode,group=group,n_questions=len(selected),**{m:mean(r[m] for r in selected) if selected else '' for m in METRICS}))
            if selected:
                source5=mean(int(r['source_rank'] is not None and r['source_rank']<=5) for r in selected)
                require(mean(r['hit@5'] for r in selected)+1e-12>=source5,f'Invariante hit@5 >= source@5 incumplida: {mode}/{group}')
    return out


def positive_control(db,retrieve,questions,encode_query,fp,forbidden,cfg):
    require(bool(forbidden),'No existe indice de embeddings: no se puede hacer control positivo')
    q=next((x for x in questions if not x['parsed_filters']),None)
    require(q is not None,'No hay pregunta sin filtros para control del indice')
    vec=encode_query(q['query'])
    controls={}
    for mode in ('vector','hybrid'):
        kw=dict(k=10,mode=mode,filters=None,candidate_k=cfg['initial_candidate_k'],rrf_k=cfg['rrf_k'],fts_policy=cfg['fts_policy'],query_vector=vec,explain=True)
        exact=retrieve(db,q['query'],vector_backend='exact',**kw)
        save_plan(fp,exact,f'CONTROL Q{q["query_id"]} {mode}: exact',forbidden,True)
        indexed=retrieve(db,q['query'],vector_backend='hnsw',**kw)
        used=save_plan(fp,indexed,f'CONTROL Q{q["query_id"]} {mode}: exact desactivado; plan natural',forbidden,False)
        forced=False
        if not used&forbidden:
            forced=True
            # Control adicional: no interviene en las metricas. El helper desactiva seqscan.
            indexed=retrieve(db,q['query'],vector_backend='hnsw',require_hnsw=True,**kw)
            used=save_plan(fp,indexed,f'CONTROL Q{q["query_id"]} {mode}: exact desactivado + require_hnsw (seqscan off)',forbidden,False)
        require(bool(used&forbidden),f'Control positivo {mode} sin indice de embeddings')
        controls[mode]=dict(query_id=q['query_id'],indexes=sorted(used&forbidden),forced_seqscan_off=forced)
    return controls


def manual_cases(rows,labels,questions):
    # Tres preguntas: primera con acierto vector, primera con fallo vector, y una con menos de 5 elegibles si existe.
    chosen=[]
    for pred in (lambda r:r['mode']=='vector' and r['hit@5']==1,
                 lambda r:r['mode']=='vector' and r['hit@5']==0,
                 lambda r:r['mode']=='vector' and r['documents_returned']<5):
        case=next((r for r in rows if pred(r) and r['query_id'] not in chosen),None)
        if case: chosen.append(case['query_id'])
    for q in questions:
        if len(chosen)>=3: break
        if q['query_id'] not in chosen: chosen.append(q['query_id'])
    lines=['Comprobacion manual requerida por 1.3: calcule a mano antes de comparar con results_per_query.csv.']
    for qid in chosen:
        q=next(q for q in questions if q['query_id']==qid)
        lines.extend(['',f'Q{qid}: {q["query"]}',f'Fuente: {q["source_doc"]}'])
        for r in rows:
            if r['query_id']!=qid: continue
            lines.append(r['mode'])
            for i,did in enumerate(json.loads(r['document_ids']),1):
                lines.append(f'  {i}. {did} | juicio={labels[qid].get(did,"no juzgado")}')
            if not r['documents_returned']: lines.append('  Sin resultados')
    return '\n'.join(lines)+'\n'


def main():
    self_test()
    require(not OUT.exists(),f'{OUT} ya existe; no se sobrescribe el baseline. Reviselo o archive manualmente antes de repetir.')
    from retriever_lab9 import connect,retrieve,encode_query,STRATEGY as ACTIVE, MODEL_NAME
    from construir_pool_lab10 import eligible_documents,START_K,CANDIDATE_K,RRF_K,FTS_POLICY,STRATEGY as POOL_STRATEGY
    require(ACTIVE==POOL_STRATEGY==STRATEGY and MODEL_NAME==MODEL,'Configuracion del baseline distinta a la esperada')
    cfg=dict(initial_k=START_K,initial_candidate_k=CANDIDATE_K,rrf_k=RRF_K,fts_policy=FTS_POLICY)
    require(cfg==dict(initial_k=10,initial_candidate_k=50,rrf_k=60,fts_policy='strict'),'Configuracion del pool ha cambiado')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    stage=CHECKS/stamp; stage.mkdir(parents=True,exist_ok=False)
    paths=[DATA/n for n in ('questions.csv','judgments.csv','pool_runs.csv')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    questions,labels,pool=load_inputs(); groups=group_ids(questions)
    print('Grupos:',{g:len(ids) for g,ids in groups.items()},flush=True)
    t0=time.perf_counter(); rows=[]; unjudged=set(); mismatches=[]; attempts=[]
    with connect() as db, (stage/'explain.txt').open('w',encoding='utf-8') as fp:
        # Una sesion, misma configuracion de recuperacion; retrieve() hace SET LOCAL y EXPLAIN en su tx.
        require(db.execute('SELECT current_database()').fetchone()[0]=='bda_wikipedia_v5','Base de datos inesperada')
        counts=db.execute('SELECT count(*),count(DISTINCT document_id) FROM chunks WHERE strategy_id=%s',(STRATEGY,)).fetchone()
        require(tuple(counts)==(50257,6989),f'Corpus baseline cambiado: {counts}')
        forbidden={r[0] for r in db.execute("""SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='chunks' AND (indexdef ILIKE '%embedding%' OR indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        fp.write(f'Indices de embeddings detectados: {sorted(forbidden)}\n')
        docs={r[0]:r[1] for r in db.execute('SELECT document_id,language FROM documents')}
        for q in questions:
            qid=q['query_id']; require(all(d in docs for d in labels[qid]),f'Q{qid}: juicio con documento inexistente')
            require(q['cross_lingual']=='0' or all(v==0 or docs[d]!=q['query_language'] for d,v in labels[qid].items()),f'Q{qid}: etiqueta cross_lingual inconsistente')
        for i,q in enumerate(questions,1):
            qid=q['query_id']; eligible=eligible_documents(db,q['parsed_filters'])
            require(q['source_doc'] in eligible,f'Q{qid}: fuente fuera del filtro')
            vec=encode_query(q['query'])
            print(f'[{i:02d}/{len(questions)}] Q{qid}',flush=True)
            for mode in MODES:
                ids,prefix,k,candidate=retrieve_ten(db,retrieve,q,mode,vec,eligible,forbidden,fp,cfg)
                expected=pool[qid,mode]
                if prefix!=expected or ids[:5]!=expected:
                    mismatches.append(dict(query_id=qid,mode=mode,pool=expected,initial_prefix=prefix,final_prefix=ids[:5],k=k,candidate_k=candidate))
                unjudged.update((qid,d) for d in ids[:5] if d not in labels[qid])
                rows.append(dict(query_id=qid,mode=mode,**score(ids,labels[qid],q['source_doc']),document_ids=json.dumps(ids,ensure_ascii=False),documents_returned=len(ids)))
                attempts.append(dict(query_id=qid,mode=mode,k=k,candidate_k=candidate,documents=len(ids)))
                print(f'  {mode:7s}: {len(ids)} documentos | k={k} | top5 pool: {"OK" if prefix==expected and ids[:5]==expected else "DIFERENTE"}',flush=True)
        controls=positive_control(db,retrieve,questions,encode_query,fp,forbidden,cfg)
    write_csv(stage/'unjudged.csv',['query_id','doc_id'],[dict(query_id=q,doc_id=d) for q,d in sorted(unjudged,key=lambda x:(int(x[0]),x[1]))])
    (stage/'pool_comparison.json').write_text(json.dumps(dict(comparisons=len(rows),mismatches=mismatches,attempts=attempts),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'Top5 comparados: {len(rows)} | discrepancias: {len(mismatches)} | pares no juzgados: {len(unjudged)}',flush=True)
    if unjudged: print('AVISO: pares sin juicio tratados como no relevantes; consultar unjudged.csv',flush=True)
    require(not mismatches and not unjudged,f'Baseline no reproducible; NO publicar metricas. Diagnostico: {stage}')
    require(all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name] for p in paths),'Entradas cambiaron durante la evaluacion')
    write_csv(stage/'results_per_query.csv',PER_FIELDS,rows)
    metrics=aggregate(rows,groups)
    write_csv(stage/'metrics.csv',['mode','group','n_questions',*METRICS],metrics)
    conf=dict(date_utc=datetime.now(timezone.utc).isoformat(),model=MODEL,strategy=STRATEGY,vector_backend='exact',**cfg,k_documents=10,judgment_depth=5,groups={g:len(ids) for g,ids in groups.items()},input_sha256=hashes,baseline_chunks=counts[0],baseline_documents=counts[1],embedding_indexes=sorted(forbidden),positive_controls=controls,pool_top5_mismatches=len(mismatches),unjudged_pairs=len(unjudged),seconds_total=round(time.perf_counter()-t0,3),notes=['source@10 measures known source, not full recall','Precision denominator is always 5; empty results count as zero','filtered includes language-only; groups may overlap','Approximate control not included in metrics','No LLM; no database writes','Manual metric verification still required'])
    (stage/'config.txt').write_text(json.dumps(conf,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (stage/'manual_check.txt').write_text(manual_cases(rows,labels,questions),encoding='utf-8')
    # Copia de los cinco entregables en un directorio temporal; publicacion sin sobrescribir.
    temp=OUT.with_name(f'baseline_tmp_{stamp}'); temp.mkdir()
    try:
        for name in OUTPUT_FILES: shutil.copy2(stage/name,temp/name)
        require(not OUT.exists(),'Otro proceso ha creado results/baseline')
        temp.rename(OUT)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    print('\nMETRICAS GLOBALES')
    for r in metrics:
        if r['group']=='all': print(r)
    print('Control positivo HNSW:',json.dumps(controls,ensure_ascii=False))
    print('ESTADO: BASELINE GENERADO | comprobaciones automaticas OK')
    print('Resultados:',OUT)
    print('Evidencias adicionales:',stage)
    print('Pendiente: comprobar manualmente las metricas de tres preguntas con manual_check.txt y results_per_query.csv')


if __name__=='__main__':
    main()

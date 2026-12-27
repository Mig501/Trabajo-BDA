#!/usr/bin/env python3
"""Lab 11/12: evaluador unico, por configuracion. Siempre exacto.
python scripts/evaluar_lab12.py --configuration baseline-test
No modifica PostgreSQL, el golden set, el pool ni results/baseline.
"""
from __future__ import annotations
import argparse
import csv
import importlib
import inspect
import os
import re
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
CHECKS = ROOT / 'results/lab12'
ALT = 'fixed_256_overlap_64_e5_v1'
COUNTS = { 'fixed_256_no_overlap_e5_v1': (50257,6989), ALT: (63895,6989) }
METRIC_FIELDS = ['mode','group','n_questions','hit@5','precision@5','MRR@5','source@10']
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


def retrieve_ten(db, retrieve, q, mode, vec, eligible, forbidden, fp, cfg, strategy=STRATEGY):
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
        require(all(r['document_id'] in eligible and r.get('strategy_id')==strategy for r in rows),'Resultado fuera de estrategia o filtro')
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


def aggregate(rows, groups, modes=MODES):
    out=[]
    for mode in modes:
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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str)+'\n', encoding='utf-8')


def baseline_files():
    require(OUT.is_dir() and not OUT.is_symlink(),'Falta results/baseline original')
    require(all((OUT/n).is_file() for n in OUTPUT_FILES),'Baseline incompleto')
    require(not read_csv(OUT/'unjudged.csv',['query_id','doc_id']),'Baseline con juicios pendientes')
    return {str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*')) if p.is_file()}


def original_vector(questions, labels):
    """Verificar referencia guardada recalculando el score con los juicios actuales."""
    raw=read_csv(OUT/'results_per_query.csv',PER_FIELDS)
    rows=[r for r in raw if r['mode']=='vector']
    qm={q['query_id']:q for q in questions}
    require(len(rows)==len(qm) and {r['query_id'] for r in rows}==set(qm),'Baseline vector incompleto')
    for r in rows:
        qid=r['query_id']; ids=json.loads(r['document_ids'])
        require(len(ids)==int(r['documents_returned']),'Baseline: recuento incorrecto')
        require(all(d in labels[qid] for d in ids[:5]),f'Q{qid}: juicio original ausente')
        calc=score(ids,labels[qid],qm[qid]['source_doc'])
        require(all(float(r[m])==calc[m] for m in METRICS),f'Q{qid}: metricas originales cambiaron')
        require(r['source_rank']==str(calc['source_rank'] or ''),f'Q{qid}: source_rank distinto')
    return rows


def frozen_reference(questions, labels, baseline_hashes, configuration):
    """Primer test anclado al hash de Lab 11; despues solo se permite append."""
    baseline_cfg=json.loads((OUT/'config.txt').read_text(encoding='utf-8-sig'))
    old=baseline_cfg['input_sha256']
    for name in ('questions.csv','pool_runs.csv'):
        require(digest(DATA/name)==old[name],f'{name} no coincide con Lab 11')
    require(baseline_cfg['strategy']==STRATEGY and baseline_cfg['model']==MODEL
            and baseline_cfg['vector_backend']=='exact','Referencia con configuracion inesperada')
    hashes={n:digest(DATA/n) for n in ('questions.csv','unanswerable.csv','pool_runs.csv')}
    judgments=read_csv(DATA/'judgments.csv',J_FIELDS)
    path=CHECKS/'frozen_reference.json'
    if path.exists():
        ref=json.loads(path.read_text(encoding='utf-8'))
        require(ref['baseline_files']==baseline_hashes,'Archivos de results/baseline modificados')
        require(ref['frozen_input_sha256']==hashes,'Preguntas, unanswerable o pool modificados')
        prior=ref['judgments']
        require(judgments[:len(prior)]==prior,'Juicios anteriores modificados, eliminados o reordenados')
    else:
        require(configuration=='baseline-test','Ejecute primero --configuration baseline-test')
        require(digest(DATA/'judgments.csv')==old['judgments.csv'],
                'El judgments.csv inicial difiere de Lab 11. Restaure/verifique la version entregada antes de iniciar.')
        require(len(questions)==50 and len(judgments)==259,'Golden set inicial inesperado')
        require(len(read_csv(DATA/'unanswerable.csv', csv_header(DATA/'unanswerable.csv')))==5,
                'Se esperaban cinco preguntas sin respuesta')
        ref=dict(baseline_files=baseline_hashes,frozen_input_sha256=hashes,
                 original_judgment_count=len(judgments),
                 note='unanswerable.csv anclado al primer test local: Lab 11 no guardo su hash')
    ref['judgments']=judgments
    return ref


def csv_header(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return next(csv.reader(f))


def compare_baseline_rows(original, current):
    actual={r['query_id']:r for r in current}
    require(len(actual)==len(current)==len(original),'Numero de filas vector diferente')
    diffs=[]
    for old in original:
        new=actual[old['query_id']]
        fields=[k for k in PER_FIELDS
                if (float(old[k])!=float(new[k]) if k in METRICS
                    else old[k]!=('' if new[k] is None else str(new[k])))]
        if fields: diffs.append(dict(query_id=old['query_id'],fields=fields,old=old,new=new))
    return diffs


def compare_baseline_metrics(metrics):
    old={r['group']:r for r in read_csv(OUT/'metrics.csv',METRIC_FIELDS) if r['mode']=='vector'}
    require(set(old)==set(GROUPS),'Grupos del baseline incompletos')
    for r in metrics:
        p=old[r['group']]
        require(int(p['n_questions'])==r['n_questions'] and
                all(float(p[m])==float(r[m]) if p[m]!='' else r[m]=='' for m in METRICS),
                f'Metricas originales diferentes: {r["group"]}')


def eligible_for_strategy(db, pool_module, filters, strategy):
    """Misma funcion de elegibilidad del pool, cambiando solo la estrategia."""
    previous=pool_module.STRATEGY
    try:
        pool_module.STRATEGY=strategy
        return pool_module.eligible_documents(db,filters)
    finally:
        pool_module.STRATEGY=previous


def make_retrieve(rlib, args, q, strategy, adapter):
    # La API anterior utilizaba una estrategia global. Si hay un parametro
    # explicito, usarlo; en otro caso cambiar el global solo durante esa llamada.
    if adapter is not None:
        def execute(db, question, **kw):
            return adapter.retrieve_experiment(db,question,query_language=q['query_language'],**kw)
        return execute
    if strategy==STRATEGY:
        return rlib.retrieve
    def execute(db, question, **kw):
        if 'strategy_id' in inspect.signature(rlib.retrieve).parameters:
            return rlib.retrieve(db,question,strategy_id=strategy,**kw)
        if 'strategy' in inspect.signature(rlib.retrieve).parameters:
            return rlib.retrieve(db,question,strategy=strategy,**kw)
        previous=rlib.STRATEGY
        try:
            rlib.STRATEGY=strategy
            return rlib.retrieve(db,question,**kw)
        finally:
            rlib.STRATEGY=previous
    return execute


def read_config(args):
    name=args.configuration
    if name=='baseline-test':
        return STRATEGY,'Ninguno: reproduccion del baseline vectorial',None
    if name=='chunking':
        return ALT,'Chunking: 256 tokens sin overlap -> 256 tokens con overlap nominal 64',None
    require(name=='crosslingual' or re.fullmatch(r'optional_[a-z0-9_]+',name),
            'Configuracion no admitida')
    require(args.adapter and args.change and '\n' not in args.change and '\r' not in args.change,
            'El experimento necesita --adapter MODULO y --change "un solo cambio"')
    adapter=importlib.import_module(args.adapter)
    require(callable(getattr(adapter,'retrieve_experiment',None)),
            'El modulo debe exportar retrieve_experiment() compatible con retrieve()')
    return STRATEGY,args.change,adapter


def export_comparison(stage, configuration, original, current, metrics, questions, groups, labels, provisional):
    """Tablas de seccion 1.3 y candidatos para analisis humano, sin juzgar documentos."""
    b={r['query_id']:r for r in original}; e={r['query_id']:r for r in current}
    om={r['group']:r for r in read_csv(OUT/'metrics.csv',METRIC_FIELDS) if r['mode']=='vector'}
    table=[]
    for r in metrics:
        group=r['group']
        for name,rec in [('baseline',om[group]),(configuration,r)]:
            table.append(dict(group=group,n_questions=r['n_questions'],configuration=name,
                              **{m:rec[m] for m in METRICS},provisional=int(provisional)))
    write_csv(stage/'table2.csv',['group','n_questions','configuration',*METRICS,'provisional'],table)
    categories={(1,0):'only_baseline',(0,1):'only_experiment',(1,1):'both_succeed',(0,0):'both_fail'}
    counts=[]
    for group in ('cross_lingual','all','filtered','neither'):
        cases={k:[] for k in categories.values()}
        for qid in sorted(groups[group],key=int):
            cases[categories[int(b[qid]['hit@5']),int(e[qid]['hit@5'])]].append(qid)
        counts.append(dict(group=group,total=len(groups[group]),**{k:len(v) for k,v in cases.items()},
                           **{k+'_ids':json.dumps(v) for k,v in cases.items()},provisional=int(provisional)))
    write_csv(stage/'table3.csv',list(counts[0]),counts)
    candidates=[]
    for q in questions:
        qid=q['query_id']; before=b[qid]; after=e[qid]
        if float(before['hit@5'])==float(after['hit@5']) and float(before['MRR@5'])==float(after['MRR@5']): continue
        def ranking(r):
            return [dict(rank=i,doc_id=d,relevant=labels[qid].get(d))
                    for i,d in enumerate(json.loads(r['document_ids']),1)]
        candidates.append(dict(query_id=qid,query=q['query'],cross_lingual=q['cross_lingual'],
                               filters=q['parsed_filters'],source_doc=q['source_doc'],
                               baseline=ranking(before),experiment=ranking(after),
                               baseline_source_rank=before['source_rank'],experiment_source_rank=after['source_rank'],
                               baseline_hit=int(before['hit@5']),experiment_hit=int(after['hit@5']),
                               baseline_mrr=float(before['MRR@5']),experiment_mrr=float(after['MRR@5'])))
    json_file(stage/'analysis_candidates.json',dict(provisional=provisional,candidates=candidates))


def publish(stage, destination, stamp):
    """Conservar todas las ejecuciones en CHECKS/runs. Nunca tocar baseline."""
    require(destination.parent.resolve()==(ROOT/'results').resolve()
            and destination.name!='baseline' and not destination.is_symlink()
            and destination.resolve()!=OUT.resolve(),'Ruta de resultados no permitida')
    temp=destination.with_name(destination.name+'_tmp_'+stamp)
    temp.mkdir()
    archive=None
    try:
        for name in OUTPUT_FILES: shutil.copy2(stage/name,temp/name)
        if destination.exists():
            prior=json.loads((destination/'config.txt').read_text(encoding='utf-8'))
            require(prior.get('evaluator')=='lab12_unified_v1' and prior.get('configuration')==destination.name,
                    f'No sustituir directorio no creado por este evaluador: {destination}')
            archive=CHECKS/'runs'/('previous_'+destination.name+'_'+stamp)
            destination.rename(archive)
        temp.rename(destination)
    except BaseException:
        if archive is not None and archive.exists() and not destination.exists(): archive.rename(destination)
        raise
    finally:
        if temp.exists(): shutil.rmtree(temp)


def run(args):
    self_test()
    require(args.configuration in ('baseline-test','crosslingual','chunking') or
            re.fullmatch(r'optional_[a-z0-9_]+',args.configuration),'Configuracion invalida')
    if args.configuration in ('baseline-test','chunking'):
        require(not args.adapter and not args.change,'No se permiten cambios adicionales')
    strategy,change,adapter=read_config(args)
    destination=ROOT/'results'/('baseline_test' if args.configuration=='baseline-test' else args.configuration)
    initial_files=baseline_files()
    paths=[DATA/n for n in ('questions.csv','judgments.csv','unanswerable.csv','pool_runs.csv')]
    hashes={p.name:digest(p) for p in paths}
    questions,labels,pool=load_inputs(); groups=group_ids(questions)
    print('Grupos:',{g:len(ids) for g,ids in groups.items()},flush=True)
    ref=frozen_reference(questions,labels,initial_files,args.configuration)
    original=original_vector(questions,labels)
    import retriever_lab9 as rlib
    import construir_pool_lab10 as pool_module
    require(rlib.STRATEGY==pool_module.STRATEGY==STRATEGY and rlib.MODEL_NAME==MODEL,
            'Configuracion de referencia modificada')
    cfg=dict(initial_k=pool_module.START_K,initial_candidate_k=pool_module.CANDIDATE_K,
             rrf_k=pool_module.RRF_K,fts_policy=pool_module.FTS_POLICY)
    require(cfg==dict(initial_k=10,initial_candidate_k=50,rrf_k=60,fts_policy='strict'),
            'Configuracion original alterada')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    stage=CHECKS/'runs'/(destination.name+'_'+stamp)
    stage.mkdir(parents=True,exist_ok=False)
    rows=[]; unjudged=set(); mismatches=[]; attempts=[]; t0=time.perf_counter()
    cross_limitations=[]
    with rlib.connect() as db, (stage/'explain.txt').open('w',encoding='utf-8') as fp:
        require(db.execute('SELECT current_database()').fetchone()[0]=='bda_wikipedia_v5','BD inesperada')
        all_counts={}
        for st in {STRATEGY,strategy}:
            counts=db.execute('SELECT count(*),count(DISTINCT document_id) FROM chunks WHERE strategy_id=%s',(st,)).fetchone()
            require(tuple(counts)==COUNTS[st],f'Corpus/estrategia {st} incorrecto: {counts}')
            all_counts[st]=list(counts)
        forbidden={r[0] for r in db.execute("""SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='chunks' AND (indexdef ILIKE '%embedding%' OR indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        fp.write(f'Indices de embeddings detectados: {sorted(forbidden)}\n')
        docs={r[0]:r[1] for r in db.execute('SELECT document_id,language FROM documents')}
        for q in questions:
            qid=q['query_id']
            require(all(d in docs for d in labels[qid]),f'Q{qid}: juicio con documento inexistente')
            same=[d for d,v in labels[qid].items() if v==1 and docs[d]==q['query_language']]
            if q['cross_lingual']=='1' and same: cross_limitations.append(dict(query_id=qid,doc_ids=same))
        for i,q in enumerate(questions,1):
            qid=q['query_id']
            eligible=eligible_for_strategy(db,pool_module,q['parsed_filters'],strategy)
            require(q['source_doc'] in eligible,f'Q{qid}: fuente fuera del filtro')
            require(all(d in eligible for d in labels[qid]),f'Q{qid}: juicio fuera de los filtros')
            vec=rlib.encode_query(q['query'])
            retrieve=make_retrieve(rlib,args,q,strategy,adapter)
            ids,prefix,k,candidate=retrieve_ten(db,retrieve,q,'vector',vec,eligible,forbidden,fp,cfg,strategy)
            if args.configuration=='baseline-test' and (prefix!=pool[qid,'vector'] or ids[:5]!=pool[qid,'vector']):
                mismatches.append(qid)
            new=[d for d in ids[:5] if d not in labels[qid]]
            unjudged.update((qid,d) for d in new)
            rows.append(dict(query_id=qid,mode='vector',**score(ids,labels[qid],q['source_doc']),
                             document_ids=json.dumps(ids,ensure_ascii=False),documents_returned=len(ids)))
            attempts.append(dict(query_id=qid,k=k,candidate_k=candidate,documents=len(ids)))
            print(f'[{i:02}/{len(questions)}] Q{qid}: {len(ids)} documentos | k={k} | no juzgados={len(new)}',flush=True)
        if unjudged:
            qm={q['query_id']:q for q in questions}
            with (stage/'review_documents.jsonl').open('w',encoding='utf-8') as f:
                for qid,did in sorted(unjudged,key=lambda t:(int(t[0]),t[1])):
                    rec=db.execute('SELECT title,language,clean_text FROM documents WHERE document_id=%s',(did,)).fetchone()
                    require(rec is not None,f'Documento inexistente: {did}')
                    q=qm[qid]
                    f.write(json.dumps(dict(query_id=qid,query=q['query'],source_doc=q['source_doc'],
                                            filters=q['parsed_filters'],doc_id=did,title=rec[0],
                                            language=rec[1],document_text=rec[2],relevant=''),
                                       ensure_ascii=False)+'\n')
    write_csv(stage/'unjudged.csv',['query_id','doc_id'],[dict(query_id=q,doc_id=d) for q,d in sorted(unjudged,key=lambda x:(int(x[0]),x[1]))])
    metrics=aggregate(rows,groups,('vector',))
    write_csv(stage/'results_per_query.csv',PER_FIELDS,rows)
    write_csv(stage/'metrics.csv',METRIC_FIELDS,metrics)
    if args.configuration=='baseline-test':
        diffs=compare_baseline_rows(original,rows)
        json_file(stage/'baseline_comparison.json',dict(rows_compared=len(rows),differences=diffs,pool_mismatches=mismatches))
        require(not diffs and not mismatches and not unjudged,
                f'Baseline no reproducible. Revisar {stage}')
        compare_baseline_metrics(metrics)
    require(all(digest(p)==hashes[p.name] for p in paths),'Entradas modificadas durante la ejecucion')
    require(baseline_files()==initial_files,'Baseline modificado durante la ejecucion')
    provisional=bool(unjudged)
    conf=dict(evaluator='lab12_unified_v1',configuration=destination.name,only_change=change,
              date_utc=datetime.now(timezone.utc).isoformat(),model=MODEL,strategy=strategy,
              vector_backend='exact',mode='vector',**cfg,k_documents=10,judgment_depth=5,
              groups={g:len(ids) for g,ids in groups.items()},input_sha256=hashes,corpus_counts=all_counts,
              embedding_indexes=sorted(forbidden),unjudged_pairs=len(unjudged),
              status='PROVISIONAL' if provisional else 'COMPLETE',adapter=args.adapter,
              adapter_sha256=digest(Path(adapter.__file__)) if adapter else None,
              retriever_sha256=digest(Path(rlib.__file__)),baseline_files=initial_files,
              cross_lingual_same_language_relevant=len(cross_limitations),
              seconds_total=round(time.perf_counter()-t0,3))
    json_file(stage/'config.txt',conf)
    json_file(stage/'crosslingual_limitations.json',cross_limitations)
    json_file(stage/'attempts.json',attempts)
    if args.configuration!='baseline-test':
        export_comparison(stage,args.configuration,original,rows,metrics,questions,groups,labels,provisional)
    publish(stage,destination,stamp)
    # Checkpoint de juicios: las siguientes evaluaciones solo pueden añadir filas.
    tmp=CHECKS/'frozen_reference.tmp'
    json_file(tmp,ref); os.replace(tmp,CHECKS/'frozen_reference.json')
    print('\nMETRICAS GLOBALES:',next(r for r in metrics if r['group']=='all'))
    print('Pares sin juzgar:',len(unjudged),'| cross-lingual con relevante del mismo idioma:',len(cross_limitations))
    if args.configuration=='baseline-test':
        print(f'BASELINE REPRODUCIDO | {len(rows)} filas identicas | metricas identicas | 0 sin juzgar')
    elif provisional:
        print('PROVISIONAL: juzgar manualmente review_documents.jsonl, añadir filas al final de judgments.csv y repetir.')
    else:
        print('EXPERIMENTO COMPLETO | 0 sin juzgar | tablas 2 y 3 disponibles')
    print('Resultados:',destination,'\nEvidencias:',stage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration','--config',default='baseline-test',
                        help='baseline-test, chunking, crosslingual u optional_<nombre>')
    parser.add_argument('--adapter',help='Modulo Python de una tecnica (seccion 2 u opcional)')
    parser.add_argument('--change',help='Descripcion de una unica modificacion')
    parser.add_argument('--self-test',action='store_true',help='Pruebas de metricas sin PostgreSQL')
    args=parser.parse_args()
    if args.self_test:
        self_test(); print('SELF-TEST: OK'); return
    run(args)


if __name__=='__main__':
    main()

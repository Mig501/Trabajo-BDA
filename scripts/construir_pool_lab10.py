#!/usr/bin/env python3
"""Lab 10 §2: pool documental exacto, ciego y acumulativo.
Guardar en scripts/. No genera preguntas ni juicios, salvo source_doc=1 exigido.
Ejecutar: python scripts/construir_pool_lab10.py
"""
import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/lab10'
QUESTIONS = DATA / 'questions.csv'
JUDGE = DATA / 'pool_to_judge.csv'
RUNS = DATA / 'pool_runs.csv'
REPORT = ROOT / 'results/lab10/resumen_pool.json'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
MODES = ('vector', 'fts', 'hybrid')
K_DOCS = 5
START_K = 10
CANDIDATE_K = 50
RRF_K = 60
FTS_POLICY = 'strict'
Q_FIELDS = ['query_id','query','query_language','cross_lingual','filters','source_doc']
J_FIELDS = ['query_id','query','document_id','language','title','chunk','relevant']
R_FIELDS = ['query_id','mode','rank','document_id','language','chunk_index','chunk_rank']
FILTERS = {'language':('language','='), 'topic':('topic','='),
           'source_category':('source_category','='),
           'word_count_min':('word_count','>='), 'word_count_max':('word_count','<=')}


def read_csv(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f, strict=True)
        if rd.fieldnames != fields:
            raise ValueError(f'{path}: cabecera inesperada {rd.fieldnames}')
        rows = list(rd)
        if any(None in r or any(v is None for v in r.values()) for r in rows):
            raise ValueError(f'{path}: fila mal formada')
        return rows


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def question_context(q):
    return {k:q[k] for k in ('query','query_language','cross_lingual','source_doc')} | {'filters':json.loads(q['filters']) if q['filters'].strip() else {}}


def first_distinct(rows):
    seen, kept = set(), []
    for pos, r in enumerate(rows, 1):
        if not isinstance(r, Mapping):
            raise TypeError('retrieve()[results] debe contener diccionarios')
        did = r['document_id']
        if did in seen:
            continue
        chunk = r['chunk_text']
        if not isinstance(chunk, str) or not chunk.strip():
            raise ValueError(f'Chunk vacío: {did}')
        seen.add(did); kept.append((pos,r))
        if len(kept)==K_DOCS:
            break
    return kept


def eligible_documents(db, filters):
    if not isinstance(filters, dict) or set(filters)-FILTERS.keys():
        raise ValueError(f'Filtros no admitidos: {filters}')
    where, vals = [], [STRATEGY]
    for key, value in filters.items():
        column, op = FILTERS[key]
        where.append(f'd.{column} {op} %s'); vals.append(value)
    sql = ('SELECT d.document_id, count(*) FROM documents d JOIN chunks c '
           'ON d.document_id=c.document_id WHERE c.strategy_id=%s')
    if where: sql += ' AND ' + ' AND '.join(where)
    sql += ' GROUP BY d.document_id'
    return dict(db.execute(sql, vals).fetchall())


def retrieve_distinct(db, retrieve, q, filters, mode, vec, eligible, forbidden):
    """Expandir k, no buscar cinco relevantes. Registrar cada intento y EXPLAIN.
    En hybrid se conserva candidate_k=50 hasta que k necesita superar ese límite.
    Si se amplía candidate_k, se conserva el último ranking RRF completo.
    """
    total = sum(eligible.values())
    if total < 1:
        raise ValueError('No hay chunks elegibles para una pregunta con respuesta')
    k = min(START_K,total)
    attempts = []
    while True:
        candidate = max(CANDIDATE_K,k)
        kwargs = dict(k=k,mode=mode,filters=filters or None,vector_backend='exact',
                      candidate_k=candidate,rrf_k=RRF_K,fts_policy=FTS_POLICY,
                      explain=(mode != 'fts'))
        if mode != 'fts': kwargs['query_vector'] = vec
        result = retrieve(db,q,**kwargs)
        if not isinstance(result,Mapping) or 'results' not in result:
            raise TypeError('Se esperaba el diccionario de retriever_lab9.retrieve() con results')
        rows = list(result['results'])
        if len(rows)>k or ('count' in result and result['count']!=len(rows)):
            raise RuntimeError(f'{mode}: recuento de chunks incoherente')
        if any(r['document_id'] not in eligible or r.get('strategy_id',STRATEGY)!=STRATEGY for r in rows):
            raise RuntimeError(f'{mode}: resultado ajeno al filtro o estrategia')
        keys = [(r['document_id'],r['chunk_index']) for r in rows]
        if len(keys)!=len(set(keys)):
            raise RuntimeError(f'{mode}: chunks duplicados')
        indexes = result.get('plan_indexes')
        if mode != 'fts':
            if not isinstance(indexes,(list,tuple,set)):
                raise RuntimeError('Falta plan_indexes de EXPLAIN; no se puede certificar búsqueda exacta')
            unexpected = set(indexes) & forbidden
            if unexpected:
                raise RuntimeError(f'{mode}: EXPLAIN usa índice de embeddings {unexpected}')
            # Exact vector e hybrid tienen al menos k candidatos vectoriales elegibles.
            if len(rows)<k:
                raise RuntimeError(f'{mode}: devolvió {len(rows)} de {k} chunks elegibles; revisar retriever')
        kept = first_distinct(rows)
        attempt = dict(k=k,candidate_k=candidate,chunks=len(rows),documents=len(kept),
                       plan_indexes=sorted(indexes) if indexes is not None else None)
        for field in ('plan','explain_plan','plan_json','explain_json'):
            if result.get(field) is not None: attempt[field]=result[field]
        attempts.append(attempt)
        if len(kept)==K_DOCS:
            reason='five_distinct_documents'; break
        if len(kept)==len(eligible):
            reason='all_eligible_documents'; break
        if len(rows)<k:
            reason='mode_exhausted'; break
        if k==total:
            reason='all_eligible_chunks_examined'; break
        k=min(total,k*2)
    if len(kept)<K_DOCS and reason=='five_distinct_documents':
        raise AssertionError('Parada incoherente')
    return kept, dict(documents=len(kept),stop_reason=reason,attempts=attempts,
                      final_k=k,final_candidate_k=candidate)


def merge_prior(old_rows, current, questions, old_contexts, metadata, eligibility):
    """Conservar pares y juicios de preguntas sin cambios. No transferir etiquetas
    a preguntas con texto/filtros/fuente modificados. Los originales se respaldan.
    """
    seen = set(); preserved=0; retained=0; archived=0
    for old in old_rows:
        qid,did=old['query_id'],old['document_id']; key=(qid,did)
        if key in seen: raise ValueError(f'Par duplicado en archivo anterior: {key}')
        seen.add(key)
        if old['relevant'] not in ('','0','1'):
            raise ValueError(f'Juicio no válido en {key}: {old["relevant"]!r}')
        q=questions.get(qid)
        if (q is None or old['query'] != q['query'] or
                (qid in old_contexts and {k:v for k,v in old_contexts[qid].items() if k != 'cross_lingual'} != {k:v for k,v in question_context(q).items() if k != 'cross_lingual'}) or
                did not in eligibility.get(qid,set())):
            archived+=1; continue
        if key not in current:
            title,lang=metadata[did]
            current[key]={**old,'title':title,'language':lang}; retained+=1
        elif old['relevant'] in ('0','1'):
            if did==q['source_doc'] and old['relevant']=='0':
                raise ValueError(f'{key}: juicio anterior contradice source_doc=1; revisar manualmente')
            current[key]['relevant']=old['relevant']
        if old['relevant'] in ('0','1'):
            if current[key]['relevant']!=old['relevant']:
                raise AssertionError(f'Juicio perdido: {key}')
            preserved+=1
    return dict(preserved_judgments=preserved,retained_prior_pairs=retained,archived_changed_or_ineligible_pairs=archived)


def main():
    from retriever_lab9 import connect, retrieve, encode_query, STRATEGY as ACTIVE_STRATEGY
    if ACTIVE_STRATEGY!=STRATEGY: raise RuntimeError(f'Estrategia distinta: {ACTIVE_STRATEGY}')
    start=time.perf_counter()
    raw=QUESTIONS.read_bytes(); sha=hashlib.sha256(raw).hexdigest()
    questions=read_csv(QUESTIONS,Q_FIELDS)
    qmap={q['query_id']:q for q in questions}
    if len(qmap)!=len(questions) or len(questions)<50:
        raise ValueError('Se necesitan al menos 50 preguntas con IDs únicos')
    if any(not q['query_id'].isdigit() or not q['query'].strip() or not q['source_doc'].strip() for q in questions):
        raise ValueError('IDs, preguntas o fuentes no válidos')
    questions.sort(key=lambda q:int(q['query_id']))
    if len(questions)==50 and set(qmap)!={str(i) for i in range(1,51)}:
        raise ValueError('Se esperaban los IDs 1–50')
    old_rows=read_csv(JUDGE,J_FIELDS) if JUDGE.exists() else []
    old_raw=JUDGE.read_bytes() if JUDGE.exists() else None
    old_report=json.loads(REPORT.read_text(encoding='utf-8-sig')) if REPORT.exists() else {}
    old_contexts=old_report.get('question_contexts',{})
    # Un informe antiguo puede carecer de contexto: no se transfieren juicios manuales
    # si no es posible verificar que los filtros/las fuentes no cambiaron.
    if old_rows and not old_contexts and any(r['relevant'] in ('0','1') for r in old_rows):
        if old_report.get('queries_sha256')!=sha:
            raise RuntimeError('Hay juicios previos pero no se puede verificar el contexto de las preguntas; conserva los archivos y revisa antes de regenerar')
    pool,runs,audit,best,eligibility={},[],[],{},{}
    print('Conectando a PostgreSQL...',flush=True)
    with connect() as db:
        dbname=db.execute('SELECT current_database()').fetchone()[0]
        if dbname!='bda_wikipedia_v5': raise RuntimeError(f'Base inesperada: {dbname}')
        metadata={did:(title,lang) for did,title,lang in db.execute('SELECT document_id,title,language FROM documents')}
        # Detectar TODOS los índices aproximados y cualquier índice sobre embedding,
        # sin depender de un nombre HNSW concreto.
        forbidden={r[0] for r in db.execute("""SELECT indexname FROM pg_indexes
          WHERE tablename='chunks' AND (indexdef ILIKE '%embedding%' OR
          indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        print('Índices de embeddings que EXPLAIN no debe usar:',sorted(forbidden),flush=True)
        total=db.execute('SELECT count(*) FROM chunks WHERE strategy_id=%s',(STRATEGY,)).fetchone()[0]
        for i,q in enumerate(questions,1):
            qid,query,source=q['query_id'],q['query'],q['source_doc']
            filters=question_context(q)['filters']
            eligible=eligible_documents(db,filters); eligibility[qid]=set(eligible)
            if source not in eligible or source not in metadata:
                raise RuntimeError(f'Q{qid}: fuente inexistente o fuera del filtro/estrategia')
            print(f'[{i:02d}/{len(questions)}] Q{qid}',flush=True)
            vec=encode_query(query)
            audit_row=dict(query_id=qid,eligible_documents=len(eligible),eligible_chunks=sum(eligible.values()),modes={})
            for mi,mode in enumerate(MODES):
                t=time.perf_counter()
                kept,detail=retrieve_distinct(db,retrieve,query,filters,mode,vec,eligible,forbidden)
                for rank,(chunk_rank,r) in enumerate(kept,1):
                    did=r['document_id']; title,lang=metadata[did]; key=(qid,did)
                    candidate=(chunk_rank,mi)
                    if key not in best or candidate<best[key]:
                        best[key]=candidate
                        pool[key]=dict(query_id=qid,query=query,document_id=did,title=title,language=lang,chunk=r['chunk_text'],relevant='')
                    runs.append(dict(query_id=qid,mode=mode,rank=rank,document_id=did,language=lang,
                                     chunk_index=r['chunk_index'],chunk_rank=chunk_rank))
                detail['seconds']=round(time.perf_counter()-t,3)
                audit_row['modes'][mode]=detail
                print(f'  {mode:7s}: {len(kept)} documentos | k={detail["final_k"]} | {detail["stop_reason"]} | {detail["seconds"]:.3f}s',flush=True)
            key=(qid,source); title,lang=metadata[source]
            retrieved=key in pool
            if not retrieved:
                # No es un chunk recuperado. Se adjunta el primero real de la fuente.
                r=db.execute('SELECT chunk_index,chunk_text FROM chunks WHERE strategy_id=%s AND document_id=%s ORDER BY chunk_index LIMIT 1',(STRATEGY,source)).fetchone()
                if not r or not r[1]: raise RuntimeError(f'Q{qid}: fuente sin texto')
                pool[key]=dict(query_id=qid,query=query,document_id=source,title=title,language=lang,chunk=r[1],relevant='1')
                audit_row['source_fallback_chunk_index']=r[0]
            pool[key]['relevant']='1'
            audit_row['source_retrieved']=retrieved
            audit_row['initial_pool_documents']=sum(a==qid for a,b in pool)
            audit.append(audit_row)
    merge=merge_prior(old_rows,pool,qmap,old_contexts,metadata,eligibility)
    judge_rows=[pool[key] for key in sorted(pool,key=lambda key:(int(key[0]),key[1]))]
    for q in questions:
        if pool[(q['query_id'],q['source_doc'])]['relevant']!='1':
            raise AssertionError('Falta fuente relevante')
    if any((r['query_id'],r['document_id']) not in pool for r in runs): raise AssertionError('Run sin par')
    for a in audit:
        a['accumulated_pool_documents']=sum(qid==a['query_id'] for qid,did in pool)
    if QUESTIONS.read_bytes()!=raw or (JUDGE.read_bytes() if JUDGE.exists() else None)!=old_raw:
        raise RuntimeError('Los archivos de entrada cambiaron durante la ejecución; no se sobrescribe nada')
    report=dict(status='POOL_GENERADO',questions=len(questions),queries_sha256=sha,
        question_contexts={q['query_id']:question_context(q) for q in questions},database=dbname,strategy=STRATEGY,corpus_chunks=total,
        configuration=dict(vector_backend='exact',k_documents=K_DOCS,initial_k=START_K,initial_candidate_k=CANDIDATE_K,rrf_k=RRF_K,fts_policy=FTS_POLICY,modes=MODES),
        embedding_indexes_forbidden=sorted(forbidden),pool_pairs=len(judge_rows),run_rows=len(runs),
        pending_judgments=sum(r['relevant']=='' for r in judge_rows),
        sources_marked_relevant=len(questions),sources_retrieved=sum(a['source_retrieved'] for a in audit),
        sources_added=sum(not a['source_retrieved'] for a in audit),
        per_mode_documents=dict(Counter(r['mode'] for r in runs)),
        modes_with_fewer_than_five=[dict(query_id=a['query_id'],mode=m,documents=d['documents'],reason=d['stop_reason']) for a in audit for m,d in a['modes'].items() if d['documents']<K_DOCS],
        hybrid_expanded_candidate_queries=[a['query_id'] for a in audit if a['modes']['hybrid']['final_candidate_k']>CANDIDATE_K],
        elapsed_seconds=round(time.perf_counter()-start,3),merge=merge,per_query=audit)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    # Preparar todos los temporales antes de sustituir. Copia de los 3 archivos
    # anteriores para conservar también los rankings de configuraciones pasadas.
    paths=(JUDGE,RUNS,REPORT); temps=[p.with_suffix(p.suffix+'.tmp') for p in paths]
    write_csv(temps[0],J_FIELDS,judge_rows); write_csv(temps[1],R_FIELDS,runs)
    if read_csv(temps[0],J_FIELDS)!=judge_rows or len(read_csv(temps[1],R_FIELDS))!=len(runs):
        raise RuntimeError('Error de verificación de escritura CSV')
    if any(p.exists() for p in paths):
        backup=ROOT/'results/lab10/pool_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup.mkdir(parents=True)
        for p in paths:
            if p.exists(): shutil.copy2(p,backup/p.name)
        report['backup']=str(backup.relative_to(ROOT))
    temps[2].write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    for temp,path in zip(temps,paths): temp.replace(path)
    print('\nESTADO: POOL GENERADO | revisión manual pendiente',flush=True)
    print(f'Preguntas: {len(questions)} | pares: {len(judge_rows)} | pendientes: {report["pending_judgments"]}')
    print(f'Fuentes relevantes: {len(questions)}/{len(questions)} | recuperadas: {report["sources_retrieved"]} | añadidas: {report["sources_added"]}')
    print('Modos con menos de cinco (causa registrada):',len(report['modes_with_fewer_than_five']))
    print('Hybrid: preguntas con ampliación de candidate_k:',report['hybrid_expanded_candidate_queries'])
    print('Juicios anteriores conservados:',merge['preserved_judgments'])
    print('EXPLAIN: ningún índice de embeddings detectado en las búsquedas vector/hybrid')
    print('Tiempo:',report['elapsed_seconds'],'s')
    print('Informe:',REPORT.relative_to(ROOT))


if __name__=='__main__':
    main()

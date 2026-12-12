#!/usr/bin/env python3
"""Lab 11, seccion 3: tablas y diagnostico de solo lectura, sin LLM.
Ejecutar: python scripts/analizar_modos_lab11.py
No modifica el baseline, los juicios ni el recuperador.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from collections import Counter

from evaluar_baseline_lab11 import (ROOT, DATA, OUT, STRATEGY, MODEL, MODES,
    PER_FIELDS, METRICS, read_csv, write_csv, load_inputs, require, score, group_ids, aggregate)


def analyze_counts(questions, labels, rows):
    qmap={q['query_id']:q for q in questions}
    ids=list(qmap)
    results={(r['query_id'],r['mode']):r for r in rows}
    require(len(results)==len(rows)==len(ids)*len(MODES),'CSV con filas duplicadas o incompletas')
    require(set(results)=={(q,m) for q in ids for m in MODES},'IDs/modos incorrectos')
    for (qid,mode),r in results.items():
        docs=json.loads(r['document_ids'])
        require(isinstance(docs,list) and all(isinstance(d,str) for d in docs),'document_ids no valido')
        require(int(r['documents_returned'])==len(docs),'Recuento de documentos incoherente')
        require(all(d in labels[qid] for d in docs[:5]),'Top5 con documentos no juzgados')
        calculated=score(docs,labels[qid],qmap[qid]['source_doc'])
        require(all(abs(float(r[k])-calculated[k])<1e-10 for k in METRICS),f'Metricas incoherentes Q{qid}/{mode}')
        require((int(r['source_rank']) if r['source_rank'] else None)==calculated['source_rank'],'source_rank incoherente')
        r.update(calculated,docs=docs,documents_returned=len(docs))
    pair_rows=[]
    for first,second in combinations(MODES,2):
        groups={name:[] for name in ('only_first','only_second','both_succeed','both_fail')}
        for qid in ids:
            a,b=(results[qid,m]['hit@5'] for m in (first,second))
            groups[{(1,0):'only_first',(0,1):'only_second',(1,1):'both_succeed',(0,0):'both_fail'}[a,b]].append(qid)
        pair_rows.append(dict(first=first,second=second,**{k:len(v) for k,v in groups.items()},total=len(ids),
                              **{k+'_ids':json.dumps(v) for k,v in groups.items()}))
    short=[]
    for mode in MODES:
        fewer=[q for q in ids if results[q,mode]['documents_returned']<5]
        empty=[q for q in fewer if not results[q,mode]['documents_returned']]
        first=[q for q in ids if results[q,mode]['MRR@5']==1]
        short.append(dict(mode=mode,fewer_than_5=len(fewer),none=len(empty),fewer_ids=json.dumps(fewer),none_ids=json.dumps(empty),first_relevant_at_1=len(first)))
    return results,pair_rows,short


def select_cases(questions,results):
    # Criterios reproducibles, fijados antes de mirar los rankings ampliados.
    candidates=[q for q in questions if any(results[q['query_id'],m]['hit@5']==0 for m in MODES)]
    chosen=[]
    def pick(predicate):
        q=next((x for x in candidates if x not in chosen and predicate(x)),None)
        if q is not None: chosen.append(q)
    def fail(q): return results[q['query_id'],'vector']['hit@5']==0
    def cross(q): return q['cross_lingual']=='1'
    def filt(q): return bool(q['parsed_filters'])
    def found(q): return results[q['query_id'],'vector']['source@10']==1
    def disagreement(q): return len({results[q['query_id'],m]['hit@5'] for m in MODES})>1
    pick(lambda q:q['query_id']=='1')
    pick(lambda q:cross(q) and fail(q) and found(q))
    pick(lambda q:cross(q) and fail(q) and not found(q))
    # Un caso cross-lingual adicional si alguno de los dos subtipos no existe.
    if sum(cross(q) for q in chosen)<2: pick(lambda q:cross(q) and fail(q))
    pick(lambda q:filt(q) and not cross(q) and fail(q))
    pick(lambda q:q['query_id']=='25' and disagreement(q))
    for predicate in (lambda q:cross(q),lambda q:filt(q),disagreement,fail,lambda q:True):
        if len(chosen)<5: pick(predicate)
    while len(chosen)<5 and any(q not in chosen for q in candidates): pick(lambda q:True)
    require(len(chosen)>=5,'Menos de cinco preguntas fallidas disponibles')
    # No se escogen por la facilidad de explicar su causa.
    return chosen


def full_rank(db, rlib, q, mode, vec, eligible, forbidden, filters, top_keep=5):
    """SQL del recuperador, sin el limite publico k<=100; examina todos los chunks elegibles.
    RRF usa una ventana ampliada a todos los candidatos. No sustituye el ranking del baseline.
    """
    total=sum(eligible.values())
    require(total>0,'Sin chunks elegibles')
    literal=None if mode=='fts' else rlib.vector_literal(vec)
    sql,params=rlib.build_query(q['query'],literal,mode,total,filters,total,60,fts_policy='strict')
    seen=set(); top=[]; source=None; prefix=[]; n=0
    with db.transaction():
        db.execute('SET TRANSACTION READ ONLY')
        if mode!='fts': db.execute('SET LOCAL enable_indexscan = off')
        plan=db.execute('EXPLAIN (FORMAT JSON) '+sql,params).fetchone()[0]
        indexes=rlib._index_names(plan)
        require(not(set(indexes)&forbidden),'Se uso un indice aproximado')
        cur=db.execute(sql,params)
        names=[c.name for c in cur.description]
        for n,raw in enumerate(cur,1):
            row=dict(zip(names,raw)); did=row['document_id']
            require(row['strategy_id']==STRATEGY and did in eligible,'Resultado fuera de estrategia o filtro')
            if did in seen: continue
            seen.add(did); pos=len(seen)
            if pos<=10: prefix.append(did)
            if pos<=top_keep or did==q['source_doc']:
                rec={k:row.get(k) for k in ('document_id','title','language','topic','source_category','source_url','chunk_index','chunk_text','score','vr','fr')}
                rec.update(document_rank=pos,chunk_rank=n)
                if rec['score'] is not None: rec['score']=float(rec['score'])
                if pos<=top_keep: top.append(rec)
                if did==q['source_doc']: source=rec
    if mode=='vector': require(n==total and len(seen)==len(eligible),'Busqueda vectorial exhaustiva incompleta')
    return dict(mode=mode,eligible_chunks=total,eligible_documents=len(eligible),chunks_returned=n,
                documents_returned=len(seen),top10=prefix,top5=top,source=source,
                source_rank=source['document_rank'] if source else None,indexes=indexes,
                candidate_k=total if mode=='hybrid' else None)


def source_evidence(db,q):
    src=q['source_doc']
    cur=db.execute('SELECT document_id,title,language,topic,source_category,word_count,clean_text FROM documents WHERE document_id=%s',(src,))
    raw=cur.fetchone(); require(raw is not None,'Fuente inexistente')
    meta=dict(zip([c.name for c in cur.description],raw))
    cfg={'es':'pg_catalog.spanish','en':'pg_catalog.english'}[meta['language']]
    query,terms=db.execute('SELECT websearch_to_tsquery(%s::regconfig,%s)::text, tsvector_to_array(to_tsvector(%s::regconfig,%s))',(cfg,q['query'],cfg,q['query'])).fetchone()
    terms=set(terms); chunks=[]; union=set()
    for idx,txt,lex,matched in db.execute('''SELECT chunk_index,chunk_text,tsvector_to_array(search_vector),
        search_vector @@ websearch_to_tsquery(%s::regconfig,%s)
        FROM chunks WHERE document_id=%s AND strategy_id=%s ORDER BY chunk_index''',(cfg,q['query'],src,STRATEGY)):
        common=terms&set(lex); union|=common
        chunks.append(dict(chunk_index=idx,chunk_text=txt,matched_lexemes=sorted(common),missing_lexemes=sorted(terms-common),strict_match=matched))
    require(chunks,'Fuente sin chunks')
    best=max(chunks,key=lambda c:len(c['matched_lexemes']))
    tsqueries={lang:db.execute('SELECT websearch_to_tsquery(%s::regconfig,%s)::text',(conf,q['query'])).fetchone()[0] for lang,conf in [('es','pg_catalog.spanish'),('en','pg_catalog.english')]}
    return dict(metadata=meta,config=cfg,tsquery=query,tsqueries=tsqueries,query_lexemes=sorted(terms),
                missing_in_entire_source=sorted(terms-union),source_chunks=len(chunks),
                strict_matching_source_chunks=sum(c['strict_match'] for c in chunks),best_lexical_chunk=best,chunks=chunks)


def format_case(q,case,labels):
    ev=case['source_evidence']; meta=ev['metadata']; lines=[f'=== Q{q["query_id"]} ===',q['query'],
        f'Idioma pregunta: {q["query_language"]} | cross_lingual={q["cross_lingual"]} | filtros={json.dumps(q["parsed_filters"],ensure_ascii=False)}',
        f'Fuente: {meta["document_id"]} | {meta["title"]} | {meta["language"]} | {meta["word_count"]} palabras | {ev["source_chunks"]} chunks',
        'TSQUERY ES: '+ev['tsqueries']['es'],'TSQUERY EN: '+ev['tsqueries']['en'],
        'Lexemas de la pregunta ausentes en toda la fuente (config de la fuente): '+str(ev['missing_in_entire_source']),
        f'Chunks fuente que satisfacen FTS strict: {ev["strict_matching_source_chunks"]}/{ev["source_chunks"]}',
        f'Mejor chunk por coincidencia lexica: {ev["best_lexical_chunk"]["chunk_index"]} | faltan: {ev["best_lexical_chunk"]["missing_lexemes"]}']
    for mode,res in case['modes'].items():
        lines.append(f'\n{mode.upper()}: hit@5 baseline={res["baseline_hit"]} | fuente rank documental ampliado={res["source_rank"]} | chunks={res["chunks_returned"]} | documentos={res["documents_returned"]} | top10 coincide={res["top10_matches_baseline"]}')
        # Mostrar ranking original, no sustituir por el ampliado cuando haya empates.
        for rec in res['baseline_top5']:
            did=rec['document_id']; lines.append(f'  {rec["document_rank"]}. {did} | {rec["title"]} | {rec["language"]} | juicio={labels.get(did,"no juzgado")} | chunk {rec["chunk_index"]}\n     {rec["chunk_text"]}')
        if not res['baseline_top5']: lines.append('  Sin resultados')
        if res['source']: lines.append(f'  Primer chunk de la fuente: {res["source"]["chunk_index"]} | rank chunk={res["source"]["chunk_rank"]}\n     {res["source"]["chunk_text"]}')
    if 'without_filters' in case:
        w=case['without_filters']; lines.append(f'\nControl vector sin filtros: fuente rank documental={w["source_rank"]} (no incluido en las metricas)')
    lines.append('\nCausa: PENDIENTE DE REVISION HUMANA. Los fragmentos son evidencia, no juicios nuevos.')
    return '\n'.join(lines)+'\n'


def main():
    from retriever_lab9 import STRATEGY as ACTIVE, MODEL_NAME, connect, retrieve, encode_query
    import retriever_lab9 as rlib
    from construir_pool_lab10 import eligible_documents
    require(ACTIVE==STRATEGY and MODEL_NAME==MODEL,'Configuracion del recuperador cambiada')
    cfg=json.loads((OUT/'config.txt').read_text(encoding='utf-8-sig'))
    require(cfg['strategy']==STRATEGY and cfg['model']==MODEL and cfg['vector_backend']=='exact' and cfg['fts_policy']=='strict' and cfg['rrf_k']==60,'Baseline no esperado')
    for name,digest in cfg['input_sha256'].items():
        require(hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest,f'Entrada del baseline modificada: {name}')
    questions,labels,_=load_inputs()
    rows=read_csv(OUT/'results_per_query.csv',PER_FIELDS)
    results,pairs,short=analyze_counts(questions,labels,rows)
    # aggregate espera filas numericas y group_ids usa los filtros originales.
    metrics=aggregate(rows,group_ids(questions))
    original=read_csv(OUT/'metrics.csv',['mode','group','n_questions',*METRICS])
    require(len(metrics)==len(original),'Numero de grupos inesperado')
    for a,b in zip(metrics,original):
        require(a['mode']==b['mode'] and a['group']==b['group'] and a['n_questions']==int(b['n_questions']) and all(abs(a[k]-float(b[k]))<1e-10 for k in METRICS),'metrics.csv no coincide con filas')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    dest=ROOT/'results/lab11/search_mode_analysis'/stamp; dest.mkdir(parents=True,exist_ok=False)
    write_csv(dest/'table4.csv',['mode','group','n_questions',*METRICS],metrics)
    write_csv(dest/'table5.csv',list(pairs[0]),pairs)
    write_csv(dest/'table6.csv',list(short[0]),short)
    print('\nTABLA 5',flush=True)
    for r in pairs: print(json.dumps(r,ensure_ascii=False),flush=True)
    print('\nTABLA 6',flush=True)
    for r in short: print(json.dumps(r,ensure_ascii=False),flush=True)
    chosen=select_cases(questions,results)
    print('Preguntas seleccionadas:',[q['query_id'] for q in chosen],flush=True)
    # Reutilizar exactamente los parametros de la ultima llamada de cada pregunta/modo.
    evidence=ROOT/'results/lab11/baseline_checks/20261212T183256_164742Z/pool_comparison.json'
    attempts={(a['query_id'],a['mode']):a for a in json.loads(evidence.read_text(encoding='utf-8'))['attempts']}
    cases=[]; table7=[]
    with connect() as db:
        db.execute('SET default_transaction_read_only = on')
        counts=db.execute('SELECT count(*),count(DISTINCT document_id) FROM chunks WHERE strategy_id=%s',(STRATEGY,)).fetchone()
        require(tuple(counts)==(50257,6989),'Corpus del baseline cambiado')
        forbidden={r[0] for r in db.execute("""SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='chunks' AND (indexdef ILIKE '%embedding%' OR indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        for q in chosen:
            qid=q['query_id']; filters=q['parsed_filters']; eligible=eligible_documents(db,filters)
            require(q['source_doc'] in eligible,'Fuente no cumple los filtros')
            vec=encode_query(q['query']); ev=source_evidence(db,q)
            case=dict(query_id=qid,question=q['query'],query_language=q['query_language'],cross_lingual=q['cross_lingual'],filters=filters,source_evidence=ev,modes={})
            print(f'\nQ{qid} | documentos elegibles={len(eligible)} | chunks={sum(eligible.values())}',flush=True)
            for mode in MODES:
                a=attempts[qid,mode]; saved=results[qid,mode]
                kwargs=dict(k=a['k'],candidate_k=a['candidate_k'],mode=mode,filters=filters or None,vector_backend='exact',rrf_k=60,fts_policy='strict',explain=True)
                if mode!='fts': kwargs['query_vector']=vec
                initial=retrieve(db,q['query'],**kwargs)
                require(not(set(initial.get('plan_indexes') or [])&forbidden),'Baseline repetido con indice aproximado')
                top=[]; seen=set(); prefix=[]
                for r in initial['results']:
                    if r['document_id'] in seen: continue
                    seen.add(r['document_id']); prefix.append(r['document_id'])
                    if len(top)<5: top.append(dict(r,document_rank=len(seen)))
                require(prefix[:10]==saved['docs'],f'Q{qid}/{mode}: el ranking original ya no coincide; no diagnosticar otro baseline')
                res=full_rank(db,rlib,q,mode,vec,eligible,forbidden,filters)
                res.update(baseline_top5=top,baseline_hit=saved['hit@5'],baseline_source_rank=saved['source_rank'],top10_matches_baseline=res['top10']==saved['docs'])
                case['modes'][mode]=res
                print(f'  {mode}: hit@5={saved["hit@5"]} | fuente rank ampliado={res["source_rank"]} | documentos={res["documents_returned"]} | top10 coincide={res["top10_matches_baseline"]}',flush=True)
            if filters:
                unfiltered=eligible_documents(db,{})
                case['without_filters']=full_rank(db,rlib,q,'vector',vec,unfiltered,forbidden,{},top_keep=0)
            cases.append(case)
            (dest/f'Q{qid}_evidence.json').write_text(json.dumps(case,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
            (dest/f'Q{qid}_source.txt').write_text(ev['metadata']['clean_text'],encoding='utf-8')
            (dest/f'Q{qid}_review.txt').write_text(format_case(q,case,labels[qid]),encoding='utf-8')
            modes=case['modes']; table7.append(dict(query_id=qid,question=q['query'],cross_lingual=q['cross_lingual'],filters=json.dumps(filters,ensure_ascii=False),failed_modes=';'.join(m for m in MODES if not modes[m]['baseline_hit']),**{m+'_source_rank':modes[m]['source_rank'] for m in MODES},what_it_returns_instead='',reason=''))
    write_csv(dest/'table7_pending_review.csv',list(table7[0]),table7)
    (dest/'review_all.txt').write_text('\n'.join((dest/f'Q{q["query_id"]}_review.txt').read_text(encoding='utf-8') for q in chosen),encoding='utf-8')
    print('\nESTADO: TABLAS Y EVIDENCIAS GENERADAS | causas pendientes de revision humana',flush=True)
    print('Salida:',dest,flush=True)


if __name__=='__main__': main()

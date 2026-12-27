#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 12, tecnica A: busqueda exacta por idioma y reservas documentales.

Instalar la opcion nueva de retrieve() (una sola vez):
    python scripts/crosslingual_lab12.py --install
Verificar los tres modos originales contra los rankings congelados:
    python scripts/crosslingual_lab12.py --check
Evaluar con el programa unico:
    python scripts/evaluar_lab12.py --configuration crosslingual --adapter crosslingual_lab12 --change "Technique A: document-level ES/EN alternating reservations, question language first"
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

LANGUAGES = ('es','en')
BASELINE_STRATEGY = 'fixed_256_no_overlap_e5_v1'
CHANGE = 'Technique A: document-level ES/EN alternating reservations, question language first'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def document_query(rlib, literal, language, filters, k):
    """Una consulta exacta por idioma; selecciona el mejor chunk de cada
    documento y ordena representantes antes de chunks secundarios.

    Se usa la misma distancia, conversion del vector, estrategia y funcion
    de filtros que la consulta vectorial original. JOIN al texto al final
    para no ordenar textos ni embeddings completos.
    """
    branch = dict(filters)
    require(branch.get('language',language)==language,'Filtro de idioma incompatible')
    branch['language']=language
    where_sql, fvals=rlib.filter_sql(branch)
    sql=f"""
        WITH candidates AS (
            SELECT c.document_id, c.strategy_id, c.chunk_index,
                   c.embedding <=> %s::vector AS score,
                   ROW_NUMBER() OVER (
                       PARTITION BY c.document_id
                       ORDER BY c.embedding <=> %s::vector, c.chunk_index
                   ) AS doc_chunk_rank
            FROM public.chunks c
            JOIN public.documents d ON d.document_id=c.document_id
            WHERE c.strategy_id=%s {where_sql}
        ), kept AS (
            SELECT document_id, strategy_id, chunk_index, score, doc_chunk_rank
            FROM candidates
            ORDER BY (doc_chunk_rank <> 1), score, document_id, strategy_id, chunk_index
            LIMIT %s
        )
        SELECT {rlib._RESULT_COLS}, kept.score, kept.doc_chunk_rank
        FROM kept
        JOIN public.chunks c USING (document_id, strategy_id, chunk_index)
        JOIN public.documents d ON d.document_id=c.document_id
        ORDER BY (kept.doc_chunk_rank <> 1), kept.score,
                 c.document_id, c.strategy_id, c.chunk_index
    """
    return sql,[literal,literal,rlib.STRATEGY,*fvals,k],branch


def merge_results(by_language, query_language, k):
    """RR de documentos, empieza idioma de pregunta, presta plazas vacias.
    Si hay menos de k docs elegibles, los representantes salen todos antes
    de otros chunks. Asi retrieve() conserva su contrato de hasta k chunks.
    """
    order=(query_language, next(lang for lang in LANGUAGES if lang!=query_language))
    representatives={lang:deque() for lang in order}
    extras=[]; all_keys=set(); doc_languages={}
    for lang in order:
        branch=by_language.get(lang,[])
        for row in branch:
            require(row['language']==lang,'Fila de otro idioma')
            key=(row['document_id'],row['strategy_id'],row['chunk_index'])
            require(key not in all_keys,'Chunk duplicado en consultas por idioma')
            all_keys.add(key)
            prior=doc_languages.setdefault(row['document_id'],lang)
            require(prior==lang,'Documento aparece en ambos idiomas')
            if row['doc_chunk_rank']==1: representatives[lang].append(row)
            else: extras.append(row)
    results=[]; seen=set()
    while len(results)<k and any(representatives.values()):
        for lang in order:
            if len(results)==k: break
            if representatives[lang]:
                row=representatives[lang].popleft()
                require(row['document_id'] not in seen,'Representante repetido')
                seen.add(row['document_id'])
                results.append(row)
    # Si hay >=k documentos, no se alcanza este tramo. Si hay menos, los
    # extras nunca cambian sus posiciones ni las metricas documentales.
    if len(results)<k:
        require(all(r['document_id'] in seen for r in extras),'Chunk secundario sin representante')
        extras.sort(key=lambda r:(float(r['score']),r['document_id'],r['strategy_id'],r['chunk_index']))
        results.extend(extras[:k-len(results)])
    require(len(results)==min(k,len(all_keys)),'Recuento incoherente')
    return results


def retrieve_crosslingual(conn,question,*,k=10,filters=None,vector_backend='exact',
                           candidate_k=50,ef_search=20,iterative_scan='off',
                           rrf_k=60,query_vector=None,explain=False,require_hnsw=False,
                           fts_policy='strict',query_language=None):
    """No conoce respuestas, fuentes ni etiquetas de evaluacion.
    query_language debe ser es/en (idioma de la pregunta, no de la respuesta).
    """
    import retriever_lab9 as rlib
    require(isinstance(question,str) and question.strip(),'Pregunta vacia')
    require(query_language in LANGUAGES,'El modo crosslingual requiere query_language=es/en')
    require(vector_backend=='exact' and not require_hnsw,'Tecnica A: solo busqueda exacta')
    require(rlib.STRATEGY==BASELINE_STRATEGY,'Tecnica A: debe usar los chunks del baseline')
    filters=rlib._validate(k,'vector',vector_backend,candidate_k,ef_search,rrf_k,filters,iterative_scan)
    rlib.prepare_fts_query(question,fts_policy)
    literal=rlib.vector_literal(query_vector if query_vector is not None else rlib.encode_query(question))
    # Interseccion de filtros: jamas sustituir un filtro de idioma existente.
    languages=[lang for lang in LANGUAGES if filters.get('language',lang)==lang]
    require(bool(languages),'No hay idiomas permitidos')
    t0=time.perf_counter()
    by_language={}; branches=[]; indexes=set()
    with conn.transaction():
        conn.execute('SET LOCAL enable_indexscan = off')
        # Todos los EXPLAIN y las consultas reales se hacen en esta misma tx.
        for lang in languages:
            sql,params,branch_filters=document_query(rlib,literal,lang,filters,k)
            plan=conn.execute('EXPLAIN (FORMAT JSON) '+sql,params).fetchone()[0] if explain else None
            used=rlib._index_names(plan) if plan is not None else []
            require(rlib.HNSW_INDEX not in used,'El plan exacto utilizo HNSW')
            indexes.update(used)
            raw=conn.execute(sql,params).fetchall()
            fields=rlib._RESULT_NAMES+['score','doc_chunk_rank']
            require(all(len(r)==len(fields) for r in raw),'Columnas de consulta inesperadas')
            records=[dict(zip(fields,row)) for row in raw]
            require(len(records)<=k,'Demasiados resultados')
            require(all(r['strategy_id']==BASELINE_STRATEGY and r['language']==lang for r in records),
                    'Resultado fuera de idioma o estrategia')
            by_language[lang]=records
            branches.append(dict(language=lang,filters=branch_filters,returned_chunks=len(records),
                                 distinct_documents=sum(r['doc_chunk_rank']==1 for r in records),
                                 plan_indexes=used,explain=plan))
    merged=merge_results(by_language,query_language,k)
    unique=list({r['document_id']:r['language'] for r in merged}.values())
    # Una comprobacion explicita del reparto cuando ambas ramas tienen suficientes documentos.
    counts=Counter(r['language'] for r in merged if r['doc_chunk_rank']==1)
    if len(languages)==2:
        availability={b['language']:b['distinct_documents'] for b in branches}
        other=next(lang for lang in LANGUAGES if lang!=query_language)
        for depth in (5,10):
            if k>=depth and availability[query_language]>=(depth+1)//2 and availability[other]>=depth//2:
                require(Counter(unique[:depth])==Counter({query_language:(depth+1)//2,other:depth//2}),
                        'Reserva de posiciones incumplida')
    evidence=dict(technique='A',reservation='alternating distinct documents; query language first',
                  query_language=query_language,search_count=len(languages),llm_calls=0,
                  top5_languages=unique[:5],top10_languages=unique[:10],
                  distinct_documents_by_language=dict(counts),searches=branches)
    # No cambiar los campos habituales de retrieve(). doc_chunk_rank es solo
    # interno; cada fila sigue siendo un chunk con su score de distancia.
    results=[{name:value for name,value in r.items() if name!='doc_chunk_rank'} for r in merged]
    return dict(question=question,mode='crosslingual',vector_backend='exact',
                filters=filters,k=k,candidate_k=None,fts_policy=None,fts_query=None,
                results=results,count=len(results),latency_ms=round((time.perf_counter()-t0)*1000,3),
                query_language=query_language,search_count=len(languages),llm_calls=0,
                document_reservations=evidence,
                explain=evidence if explain else None,plan_indexes=sorted(indexes) if explain else None)


def retrieve_experiment(conn,question,*,query_language,mode='vector',**kwargs):
    """Adaptador para evaluar_lab12.py; llama a la nueva opcion de retrieve()."""
    import retriever_lab9 as rlib
    require(mode=='vector','El experimento compara contra el modo vectorial')
    result=rlib.retrieve(conn,question,mode='crosslingual',query_language=query_language,**kwargs)
    require(result['mode']=='crosslingual','No se activo la nueva tecnica')
    return result


# Instalacion pequena y verificable sobre la version del recuperador facilitada.
MARKER = '# LAB12_CROSSLINGUAL_DISPATCH_V1'
MODE_OLD = "VALID_MODES = {'vector', 'fts', 'hybrid'}"
MODE_NEW = "VALID_MODES = {'vector', 'fts', 'hybrid', 'crosslingual'}"
SIGNATURE_OLD = "query_vector=None, explain=False, require_hnsw=False, fts_policy='strict'):"
SIGNATURE_NEW = "query_vector=None, explain=False, require_hnsw=False, fts_policy='strict',\n             query_language=None):"
VALIDATE_LINE = '    filters = _validate(k, mode, vector_backend, candidate_k, ef_search, rrf_k, filters, iterative_scan)'
DISPATCH = """    # LAB12_CROSSLINGUAL_DISPATCH_V1
    if mode == 'crosslingual':
        from crosslingual_lab12 import retrieve_crosslingual
        return retrieve_crosslingual(
            conn, question, k=k, filters=filters, vector_backend=vector_backend,
            candidate_k=candidate_k, ef_search=ef_search, iterative_scan=iterative_scan,
            rrf_k=rrf_k, query_vector=query_vector, explain=explain,
            require_hnsw=require_hnsw, fts_policy=fts_policy, query_language=query_language)
"""


def patch_original(text):
    if MARKER in text:
        require(MODE_NEW in text and SIGNATURE_NEW in text and DISPATCH in text,
                'Instalacion anterior no coincide; revisar manualmente')
        return text
    for part in (MODE_OLD,SIGNATURE_OLD,VALIDATE_LINE):
        require(text.count(part)==1,'El recuperador no coincide con la version facilitada: '+part)
    changed=text.replace(MODE_OLD,MODE_NEW,1).replace(SIGNATURE_OLD,SIGNATURE_NEW,1)
    changed=changed.replace(VALIDATE_LINE,DISPATCH+VALIDATE_LINE,1)
    ast.parse(changed)
    # Al quitar los tres cambios, el original se recupera byte a byte
    # (aqui se trabaja con el texto normalizado a LF).
    reverted=changed.replace(MODE_NEW,MODE_OLD,1).replace(SIGNATURE_NEW,SIGNATURE_OLD,1).replace(DISPATCH,'',1)
    require(reverted==text,'Se alteraron otras partes del recuperador')
    return changed


def install(path):
    raw=path.read_bytes()
    bom=raw.startswith(b'\xef\xbb\xbf')
    newline='\r\n' if b'\r\n' in raw else '\n'
    text=raw.decode('utf-8-sig').replace('\r\n','\n')
    updated=patch_original(text)
    if text==updated:
        print('INSTALACION YA REALIZADA | sin cambios'); return
    backup=path.with_name(path.name+'.bak_lab12_crosslingual')
    require(not backup.exists() or backup.read_bytes()==raw,'Backup existente distinto; no sobrescribir')
    if not backup.exists():
        with backup.open('xb') as f: f.write(raw)
    payload=updated.replace('\n',newline).encode('utf-8-sig' if bom else 'utf-8')
    temp=path.with_name(path.name+'.tmp_lab12')
    require(not temp.exists(),'Fichero temporal preexistente: '+str(temp))
    try:
        with temp.open('xb') as f: f.write(payload)
        os.replace(temp,path)
    finally:
        if temp.exists(): temp.unlink()
    print('INSTALACION OK | modo crosslingual añadido | 3 modos originales conservados')
    print('Backup original:',backup)
    print('SHA256 original:',hashlib.sha256(raw).hexdigest())
    print('SHA256 nuevo:',hashlib.sha256(payload).hexdigest())


def check_original_modes():
    """Compara las 150 filas originales con una nueva ejecución de los modos
    originales. No modifica baseline ni golden set. Usa el evaluador unico."""
    import retriever_lab9 as rlib
    import construir_pool_lab10 as pool
    import evaluar_lab12 as ev
    require(MARKER in Path(rlib.__file__).read_text(encoding='utf-8-sig'),'Instale primero el modo')
    require(rlib.STRATEGY==BASELINE_STRATEGY and rlib.MODEL_NAME==ev.MODEL,'Configuracion base incorrecta')
    initial=ev.baseline_files()
    questions,labels,old_pool=ev.load_inputs()
    cfg=dict(initial_k=pool.START_K,initial_candidate_k=pool.CANDIDATE_K,
             rrf_k=pool.RRF_K,fts_policy=pool.FTS_POLICY)
    require(cfg==dict(initial_k=10,initial_candidate_k=50,rrf_k=60,fts_policy='strict'),'Configuracion del pool alterada')
    original=ev.read_csv(ev.OUT/'results_per_query.csv',ev.PER_FIELDS)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    stage=ev.CHECKS/'regression'/stamp; stage.mkdir(parents=True,exist_ok=False)
    rows=[]; mismatches=[]
    with rlib.connect() as db,(stage/'explain.txt').open('w',encoding='utf-8') as fp:
        forbidden={r[0] for r in db.execute("""SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='chunks' AND (indexdef ILIKE '%embedding%' OR indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        counts=db.execute('SELECT count(*),count(DISTINCT document_id) FROM chunks WHERE strategy_id=%s',(BASELINE_STRATEGY,)).fetchone()
        require(tuple(counts)==(50257,6989),'Corpus baseline alterado')
        for i,q in enumerate(questions,1):
            qid=q['query_id']; vec=rlib.encode_query(q['query'])
            eligible=pool.eligible_documents(db,q['parsed_filters'])
            for mode in ev.MODES:
                ids,prefix,k,candidate=ev.retrieve_ten(db,rlib.retrieve,q,mode,vec,eligible,forbidden,fp,cfg)
                require(all(d in labels[qid] for d in ids[:5]),f'Q{qid}/{mode}: sin juicio')
                if ids[:5]!=old_pool[qid,mode] or prefix!=old_pool[qid,mode]:
                    mismatches.append(dict(query_id=qid,mode=mode))
                rows.append(dict(query_id=qid,mode=mode,**ev.score(ids,labels[qid],q['source_doc']),
                                 document_ids=json.dumps(ids,ensure_ascii=False),documents_returned=len(ids)))
            print(f'[{i:02}/{len(questions)}] Q{qid}: vector, fts, hybrid',flush=True)
    diffs=[]
    for mode in ev.MODES:
        diffs.extend(ev.compare_baseline_rows([r for r in original if r['mode']==mode],
                                             [r for r in rows if r['mode']==mode]))
    ev.write_csv(stage/'results_per_query.csv',ev.PER_FIELDS,rows)
    ev.json_file(stage/'comparison.json',dict(rows_compared=len(rows),differences=diffs,pool_mismatches=mismatches))
    require(ev.baseline_files()==initial,'Baseline modificado')
    require(not diffs and not mismatches,f'Regresion detectada: {stage}')
    print(f'REGRESION OK | {len(rows)} filas identicas | vector, fts, hybrid | baseline intacto')
    print('Evidencias:',stage)


def self_test():
    def row(lang,doc,chunk,rank,score):
        return dict(language=lang,document_id=doc,strategy_id=BASELINE_STRATEGY,
                    chunk_index=chunk,doc_chunk_rank=rank,score=score)
    es=[row('es','es'+str(n),0,1,n/100) for n in range(10)]
    en=[row('en','en'+str(n),0,1,n/100) for n in range(10)]
    for lang in LANGUAGES:
        r=merge_results({'es':es,'en':en},lang,10)
        assert [x['language'] for x in r]==[lang,next(x for x in LANGUAGES if x!=lang)]*5
    assert [r['document_id'] for r in merge_results({'es':es,'en':en[:1]},'en',5)]==['en0','es0','es1','es2','es3']
    assert [r['document_id'] for r in merge_results({'es':es},'en',5)]==['es0','es1','es2','es3','es4']
    small=[row('es','a',0,1,.1),row('es','a',1,2,.2),row('es','a',2,3,.3)]
    assert len(merge_results({'es':small},'es',10))==3
    assert len(merge_results({'es':small},'en',2))==2
    assert merge_results({},'es',10)==[]
    try: merge_results({'es':[es[0],es[0]]},'es',10)
    except RuntimeError: pass
    else: raise AssertionError('No detecta duplicado')
    print('SELF-TEST OK | reservas, idioma unico, agotamiento, chunks secundarios y duplicados')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--install',action='store_true')
    action.add_argument('--check',action='store_true')
    action.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.install: install(Path(__file__).with_name('retriever_lab9.py'))
    elif args.check: check_original_modes()
    else: self_test()


if __name__=='__main__':
    main()

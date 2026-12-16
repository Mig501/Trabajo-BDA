#!/usr/bin/env python3
"""Lab 11 §4.1-4.2. Ejecuta answer() una vez por caso; captura contexto literal.
No modifica los módulos Lab 9 ni juzga fidelidad. Una llamada incierta no se repite.
"""
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
import argparse
import csv
import hashlib
import inspect
import json
import os
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
IDS = ('1','4','7','11','21','25','27','28','30','44')
UIDS = ('U1','U2','U3','U4','U5')
FIXED = 'No encuentro información suficiente en las fuentes.'
MODEL = 'qwen3.5:4b'
STRATEGY = 'fixed_256_no_overlap_e5_v1'
K, BUDGET, PER_CHUNK = 10, 14000, 2500

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write_json(path, data, *, new=False):
    # Journal: escribe y sincroniza antes de publicar mediante rename.
    if new:
        require(not path.exists(), f'No se sobrescribe {path}')
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def is_abstention(text):
    # Exige una abstención completa, no una frase mezclada con afirmaciones.
    return ' '.join(text.split()) == FIXED

def load_selection(root):
    p=root/'results/lab11/generation_selection.json'; s=read_json(p)
    require(tuple(s['answerable_ids'])==IDS and tuple(s['unanswerable_ids'])==UIDS,'Selección diferente de la fijada')
    require(tuple(q['query_id'] for q in s['answerable'])==IDS and tuple(q['query_id'] for q in s['unanswerable'])==UIDS,'Orden o IDs distintos')
    for name,h in s['input_sha256'].items():
        require(sha(root/name)==h,f'Entrada modificada: {name}')
    require(s['retrieval']['strategy']==STRATEGY and s['retrieval']['mode']=='vector' and s['retrieval']['vector_backend']=='exact','Selección no corresponde al baseline')
    require(sum(q['cross_lingual'] for q in s['answerable'])==4 and sum(bool(q['filters']) for q in s['answerable'])==5,'Composición inesperada')
    require(all(q['query'].strip() and isinstance(q['filters'],dict) for q in s['answerable']+s['unanswerable']),'Pregunta o filtro inválido')
    with (root/'data/lab10/judgments.csv').open(encoding='utf-8-sig',newline='') as f:
        judgments={(r['query_id'],r['doc_id']):int(r['relevant']) for r in csv.DictReader(f)}
    require(len(judgments)==259,'Juicios inesperados')
    return s,p,judgments

def replay_context(rows, context, sources, discarded, max_chars, per_chars):
    """Reconstrucción comprobada byte por byte del contexto, NO una nueva recuperación."""
    by_doc={}; blocks=[]; accepted=[]; used=0; dropped=0
    for r in rows:
        t=(r.get('chunk_text') or '').strip()[:per_chars]
        if not t:
            dropped+=1; continue
        did=r['document_id']; number=by_doc.get(did,len(by_doc)+1)
        head=f"[{number}] Documento {did} | título: {r['title']} | URL: {r['source_url']} | chunk: {r['chunk_index']}\n"
        block=head+t+'\n'
        if used+len(block)>max_chars:
            dropped+=1; continue
        by_doc[did]=number; blocks.append(block); used+=len(block)
        accepted.append({'number':number,'document_id':did,'chunk_index':r['chunk_index'],'chunk_text':t,'context_block':block})
    require('\n'.join(blocks)==context and dropped==discarded,'La reconstrucción no coincide con build_context(): detener antes de generar')
    require([(r['document_id'],r['number']) for r in sources]==list(by_doc.items()),'Numeración de citas diferente')
    grouped=[dict(s,chunks=[c for c in accepted if c['number']==s['number']]) for s in sources]
    return grouped,accepted

@contextmanager
def capture(rag, question, on_request, on_response):
    original_build=rag.build_context; original_generate=rag.generate
    state={'llm_calls':0}
    def build(rows,max_context_chars=BUDGET,per_chunk_chars=PER_CHUNK):
        require('context' not in state,'build_context llamado dos veces')
        rows=list(rows)
        require(len(rows)<=K,'Número de chunks inesperado')
        require(all(r.get('strategy_id',STRATEGY)==STRATEGY for r in rows),'Estrategia incorrecta')
        context,sources,discarded=original_build(rows,max_context_chars=max_context_chars,per_chunk_chars=per_chunk_chars)
        grouped,accepted=replay_context(rows,context,sources,discarded,max_context_chars,per_chunk_chars)
        state.update(context=context,sources=grouped,context_chunks=accepted,retrieval_count=len(rows),discarded=discarded,
                     retrieved=[{k:r[k] for k in ('document_id','chunk_index','strategy_id') if k in r} for r in rows])
        return context,sources,discarded
    def generate(messages,**kwargs):
        require(state['llm_calls']==0,'Se intentó repetir la generación')
        require(messages==rag.build_messages(question,state['context']),'Mensajes no coinciden con contexto capturado')
        state['messages']=messages; state['llm_calls']=1
        on_request(state)  # persistir contexto antes de la llamada
        response=original_generate(messages,**kwargs)
        state['llm_response']=response
        on_response(state)  # guardar respuesta aun si falla una auditoría posterior
        return response
    rag.build_context=build; rag.generate=generate
    try:
        yield state
    finally:
        rag.build_context=original_build; rag.generate=original_generate

def run_one(rag,db,q,judgments,base,journal):
    def record(status, state):
        write_json(journal,{'status':status,'query_id':q['query_id'],'question':q['query'],'updated_utc':now(),'capture':state})
    with capture(rag,q['query'],lambda s:record('request_started',s),lambda s:record('response_saved',s)) as cap:
        result=rag.answer(db,q['query'],k=K,filters=q['filters'],mode='vector',vector_backend='exact',candidate_k=50,
                          max_context_chars=BUDGET,model=MODEL,base_url=base)
    require('context' in cap,'No se capturó el contexto')
    require(cap['llm_calls']==1 or (not cap['sources'] and result.get('abstained_without_llm')),'Número de llamadas inesperado')
    if cap['llm_calls']:
        require(result['answer']==cap['llm_response']['text'],'Respuesta distinta de la capturada')
    text=result['answer']; audit=rag.check_citations(text,cap['sources'])
    require(audit==result['citations'],'Auditoría de citas distinta')
    abstain=is_abstention(text)
    is_gold=q['query_id'] in IDS
    relevant=[s['document_id'] for s in cap['sources'] if judgments.get((q['query_id'],s['document_id']))==1]
    unknown=[s['document_id'] for s in cap['sources'] if (q['query_id'],s['document_id']) not in judgments] if is_gold else []
    row=dict(query_id=q['query_id'],question=q['query'],query_language=q['query_language'],filters=q['filters'],
        cross_lingual=q.get('cross_lingual'),source_doc=q.get('source_doc'),baseline_hit_at_5=q.get('baseline_hit_at_5'),
        answer=text,is_abstention=abstain,abstention_phrase_present=audit['abstention_detected'],
        sources=cap['sources'],context_chunks=cap['context_chunks'],context=cap['context'],messages=cap.get('messages',[]),
        retrieval_count=cap['retrieval_count'],retrieved=cap['retrieved'],n_discarded=cap['discarded'],
        relevant_context_documents=relevant if is_gold else None,unjudged_context_documents=unknown if is_gold else None,
        citations=audit,llm_calls=cap['llm_calls'],abstained_without_llm=bool(result.get('abstained_without_llm')),
        generation_ok=bool(result.get('abstained_without_llm') or result.get('generation_ok')),
        llm=result.get('llm'),latency_s=result.get('latency_s'))
    write_json(journal,{'status':'complete','result':row,'updated_utc':now()})
    return row

def summary(rows):
    gold=[r for r in rows if r['query_id'] in IDS]; u=[r for r in rows if r['query_id'] in UIDS]
    evaluated=[r for r in gold if not r['is_abstention']]
    return dict(total=len(rows),llm_calls=sum(r['llm_calls'] for r in rows),generation_ok=sum(r['generation_ok'] for r in rows),
        answerable_abstentions=sum(r['is_abstention'] for r in gold),answerable_nonabstentions=len(evaluated),
        invented_citation_numbers=sum(len(r['citations']['invented_numbers']) for r in evaluated),
        uncited_sentences_heuristic=sum(len(r['citations']['sentences_without_citation']) for r in evaluated),
        unanswerable_abstentions=sum(r['is_abstention'] for r in u),unanswerable_total=len(u),
        ambiguous_abstentions=[r['query_id'] for r in rows if r['abstention_phrase_present']!=r['is_abstention']],
        generation_not_ok=[r['query_id'] for r in rows if not r['generation_ok']])

def run(root,check_only=False):
    import rag_lab9 as rag
    import retriever_lab9 as ret
    s,selection,judgments=load_selection(root)
    baseline=root/'results/baseline'; out=baseline/'answers.json'; work=root/'results/lab11/generation_run'
    require(not out.exists(),'answers.json ya existe: no se regenera')
    require(not (baseline/'faithfulness.csv').exists(),'faithfulness.csv ya existe')
    require(ret.STRATEGY==STRATEGY and ret.MODEL_NAME=='intfloat/multilingual-e5-base','Retriever incompatible')
    sig=inspect.signature(rag.build_context)
    require(sig.parameters['max_context_chars'].default==BUDGET and sig.parameters['per_chunk_chars'].default==PER_CHUNK,'Presupuesto de contexto distinto')
    require(FIXED in rag.SYSTEM_PROMPT,'Prompt de abstención diferente')
    base=os.environ.get('RAG_LLM_BASE_URL','http://127.0.0.1:11434/v1').rstrip('/')
    require(os.environ.get('RAG_LLM_MODEL',MODEL)==MODEL,'Modelo de entorno distinto del piloto')
    os.environ['RAG_LLM_MAX_TOKENS']='512'; os.environ['RAG_LLM_REASONING_EFFORT']='none'
    # GET no genera respuestas. No imprime ni guarda credenciales.
    req=urllib.request.Request(base+'/models',headers={'Authorization':'Bearer '+os.environ.get('RAG_LLM_API_KEY','ollama')})
    with urllib.request.urlopen(req,timeout=15) as f:
        models=json.load(f)['data']
    require(MODEL in {m['id'] for m in models},f'Modelo {MODEL} no disponible en {base}')
    config={'selection_sha256':sha(selection),'rag_sha256':sha(Path(rag.__file__)),'retriever_sha256':sha(Path(ret.__file__)),
        'model':MODEL,'provider_url':base,'temperature':0,'max_output_tokens':512,'reasoning_effort':'none',
        'k_chunks':K,'candidate_k':50,'max_context_chars':BUDGET,'per_chunk_chars':PER_CHUNK,'context_budget_unit':'characters; original builder excludes join separators from its budget counter',
        'mode':'vector','vector_backend':'exact','strategy':STRATEGY,'embedding_model':ret.MODEL_NAME,'abstention_string':FIXED,'seed':None}
    with ret.connect() as db:
        db.execute('SET default_transaction_read_only = on')
        d,c=db.execute('SELECT count(DISTINCT document_id),count(*) FROM chunks WHERE strategy_id=%s',(STRATEGY,)).fetchone()
        require((d,c)==(6989,50257),'Corpus baseline distinto')
        print('PRECHECK OK | 15 preguntas | modelo:',MODEL,'| URL:',base,flush=True)
        print('Configuracion:',json.dumps(config,ensure_ascii=False),flush=True)
        if check_only:
            print('ESTADO: PRECHECK OK | 0 generaciones'); return
        work.mkdir(parents=True,exist_ok=True)
        # Lock exclusivo; si termina por fallo abrupto, inspeccionar antes de retirar.
        lock=work/'run.lock'
        with lock.open('x',encoding='utf-8') as f: f.write(now())
        try:
            meta=work/'config.json'
            if meta.exists(): require(read_json(meta)==config,'Configuración cambió desde el comienzo de la generación')
            else: write_json(meta,config,new=True)
            rows=[]
            for i,q in enumerate(s['answerable']+s['unanswerable'],1):
                jid=q['query_id']; p=work/f'{jid}.json'
                require(not p.with_name(p.name+'.tmp').exists(),f'Escritura incompleta para {jid}; revisar sin repetir')
                if p.exists():
                    saved=read_json(p)
                    require(saved['status']=='complete',f'{jid}: intento previo no completado ({saved["status"]}); revisar journal, NO repetir')
                    row=saved['result']; require(row['query_id']==jid and row['question']==q['query'],'Journal incompatible')
                    print(f'[{i}/15] {jid}: respuesta guardada, no se repite',flush=True)
                else:
                    print(f'[{i}/15] {jid}: generación única',flush=True)
                    row=run_one(rag,db,q,judgments,base,p)
                    print('  abstención:',row['is_abstention'],'| generación OK:',row['generation_ok'],'| documentos:',len(row['sources']),'| chunks:',len(row['context_chunks']),'| relevantes conocidos:',row['relevant_context_documents'],flush=True)
                rows.append(row)
            require(sha(selection)==config['selection_sha256'],'Selección cambió durante generación')
            for name,h in s['input_sha256'].items(): require(sha(root/name)==h,f'Entrada modificada: {name}')
            result={'created_utc':now(),'config':config,'summary':summary(rows),'results':rows,'status':'PENDIENTE_REVISION_HUMANA'}
            write_json(out,result,new=True)
            print('RESUMEN:',json.dumps(result['summary'],ensure_ascii=False),flush=True)
            print('ESTADO: RESPUESTAS GUARDADAS | revisión humana pendiente |',out,flush=True)
        finally:
            lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--check-only',action='store_true',help='Verifica entorno sin generar ninguna respuesta')
    run(ROOT,p.parse_args().check_only)

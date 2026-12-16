#!/usr/bin/env python3
"""Lab 11, 4.1: fijar las preguntas ANTES de generar. No usa BD ni LLM."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
IDS = ('1','4','7','11','21','25','27','28','30','44')
UIDS = ('U1','U2','U3','U4','U5')
EXPECTED_HIT = {'1':0,'4':1,'7':0,'11':0,'21':1,'25':1,'27':0,'28':1,'30':1,'44':1}
EXPECTED_CROSS = {'7','11','21','28'}
EXPECTED_FILTER = {'7','11','21','25','27'}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == fields, f'Cabecera inesperada en {path}: {reader.fieldnames}')
        rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows),f'Fila invalida en {path}')
    return rows

def prepare(root):
    data = root/'data/lab10'; baseline = root/'results/baseline'
    out = root/'results/lab11/generation_selection.json'
    require(not (baseline/'answers.json').exists(), 'Ya existen respuestas: no se cambia la seleccion.')
    require(not (baseline/'faithfulness.csv').exists(), 'Ya existe faithfulness.csv: no se cambia la seleccion.')
    conf = json.loads((baseline/'config.txt').read_text(encoding='utf-8-sig'))
    require(conf['strategy']=='fixed_256_no_overlap_e5_v1' and conf['model']=='intfloat/multilingual-e5-base' and conf['vector_backend']=='exact','Baseline inesperado')
    require(conf['baseline_chunks']==50257 and conf['baseline_documents']==6989, 'Corpus baseline inesperado')
    paths = {f'data/lab10/{n}':data/n for n in ('questions.csv','judgments.csv','pool_runs.csv','unanswerable.csv')}
    paths.update({f'results/baseline/{n}':baseline/n for n in ('results_per_query.csv','metrics.csv','unjudged.csv','explain.txt','config.txt')})
    hashes = {k:sha(p) for k,p in paths.items()}
    for n in ('questions.csv','judgments.csv','pool_runs.csv'):
        require(hashes[f'data/lab10/{n}']==conf['input_sha256'][n],f'{n} no coincide con la evaluacion original')
    qs = read_csv(data/'questions.csv',['query_id','query','query_language','cross_lingual','filters','source_doc'])
    us = read_csv(data/'unanswerable.csv',['query_id','query','query_language'])
    js = read_csv(data/'judgments.csv',['query_id','doc_id','relevant'])
    rows = read_csv(baseline/'results_per_query.csv',['query_id','mode','hit@5','precision@5','MRR@5','source@10','source_rank','document_ids','documents_returned'])
    qmap = {q['query_id']:q for q in qs}; umap={q['query_id']:q for q in us}
    require(len(qs)==len(qmap)==50 and set(qmap)=={str(i) for i in range(1,51)},'Preguntas answerable invalidas')
    require(len(us)==len(umap)==5 and set(umap)==set(UIDS),'Preguntas unanswerable invalidas')
    require(all(q['query'].strip() and q['query_language'] in ('es','en') for q in qs+us),'Texto o idioma invalido')
    require(len(js)==259 and all(j['query_id'] in qmap and j['relevant'] in ('0','1') and j['doc_id'] for j in js),'Juicios inesperados')
    jmap={(j['query_id'],j['doc_id']):j['relevant'] for j in js}
    require(len(jmap)==len(js) and all(jmap.get((q['query_id'],q['source_doc']))=='1' for q in qs),'Juicios duplicados o fuente sin juicio positivo')
    rmap={(r['query_id'],r['mode']):r for r in rows}
    require(len(rows)==len(rmap)==150 and set(rmap)=={(i,m) for i in qmap for m in ('vector','fts','hybrid')},'Ranking baseline incompleto')
    selected=[]
    for i in IDS:
        q=dict(qmap[i]); q['filters']=json.loads(q['filters'] or '{}')
        require(isinstance(q['filters'],dict) and q['cross_lingual'] in ('0','1'),f'Q{i}: metadatos invalidos')
        require((q['cross_lingual']=='1')==(i in EXPECTED_CROSS),f'Q{i}: cross-lingual distinto de lo previsto')
        require(bool(q['filters'])==(i in EXPECTED_FILTER),f'Q{i}: filtros distintos de lo previsto')
        r=rmap[i,'vector']; hit=float(r['hit@5'])
        require(hit==EXPECTED_HIT[i],f'Q{i}: Hit@5 distinto de lo previsto')
        selected.append({**q,'cross_lingual':int(q['cross_lingual']),'baseline_hit_at_5':int(hit),'baseline_source_at_10':int(float(r['source@10']))})
    langs=Counter(q['query_language'] for q in selected)
    require(langs=={'es':5,'en':5},f'Idiomas inesperados: {langs}')
    summary={'answerable':len(selected),'unanswerable':len(us),'cross_lingual':sum(q['cross_lingual'] for q in selected),'filtered':sum(bool(q['filters']) for q in selected),'languages':dict(langs),'baseline_hits':sum(q['baseline_hit_at_5'] for q in selected)}
    payload={'purpose':'Lab 11 section 4.1: fixed diagnostic selection before generation; not a random sample', 'answerable_ids':list(IDS),'unanswerable_ids':list(UIDS),'summary':summary,'answerable':selected,'unanswerable':[dict(umap[i],filters={}) for i in UIDS], 'input_sha256':hashes,'retrieval':{'mode':'vector','vector_backend':'exact','strategy':conf['strategy'],'model':conf['model']},'selection_reason':'Includes five cases of section 3.2 and five additional successful retrieval cases; balanced question languages; no generation observed when selecting.'}
    require(all(sha(p)==hashes[k] for k,p in paths.items()),'Entradas cambiaron durante la comprobacion')
    if out.exists():
        saved=json.loads(out.read_text(encoding='utf-8-sig')); stamp=saved.pop('created_utc',None)
        require(bool(stamp) and saved==payload,'La seleccion ya existe y es distinta; no se sobrescribe')
        print('Seleccion existente identica; se conserva fecha original:',stamp)
    else:
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(),**payload),f,ensure_ascii=False,indent=2);f.write('\n')
    print('Preguntas:',', '.join('Q'+i for i in IDS))
    print('Sin respuesta:',', '.join(UIDS))
    print('Resumen:',json.dumps(summary,ensure_ascii=False))
    print('ESTADO: SELECCION FIJADA | 0 generaciones | baseline intacto')
    print('Archivo:',out)

if __name__=='__main__':
    prepare(ROOT)

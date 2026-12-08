#!/usr/bin/env python3
"""Lab 10 §3.5: validate, update cross-lingual labels, export and package.
Save in scripts/ and run from the project. No retrieval or LLM calls.
Uses metadata helpers from validar_golden_set_lab10.py.
"""
import csv
import io
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from validar_golden_set_lab10 import load_metadata, parse_filter, matches

ROOT = Path(__file__).resolve().parents[1]
Q = ['query_id','query','query_language','cross_lingual','filters','source_doc']
U = ['query_id','query','query_language']
P = ['query_id','query','document_id','language','title','chunk','relevant']
J = ['query_id','doc_id','relevant']
OLD = 'old_contexts[qid]!=question_context(q)'
NEW = "{k:v for k,v in old_contexts[qid].items() if k != 'cross_lingual'} != {k:v for k,v in question_context(q).items() if k != 'cross_lingual'}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path, header):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == header, f'{path.name}: cabecera incorrecta')
        rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows), f'{path.name}: filas mal formadas')
    return rows


def csv_bytes(fields, rows):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
    return f.getvalue().encode('utf-8')


def validate(questions, unanswerable, pool, docs):
    qmap = {q['query_id']:q for q in questions}
    require(len(questions) == len(qmap) and len(questions) >= 50, 'IDs de preguntas duplicados o menos de 50 preguntas')
    require(all(qid.isdigit() for qid in qmap), 'IDs de preguntas no numericos')
    require(len(unanswerable)==5 and {u['query_id'] for u in unanswerable}=={f'U{i}' for i in range(1,6)}, 'IDs unanswerable incorrectos')
    for name, rows in [('questions', questions), ('unanswerable',unanswerable)]:
        require(all(r['query'].strip() and r['query_language'] in ('es','en') for r in rows), f'{name}: pregunta vacia o idioma incorrecto')
        require({r['query_language'] for r in rows}=={'es','en'}, f'{name}: faltan idiomas')
    texts = [' '.join(r['query'].casefold().split()) for r in questions+unanswerable]
    require(len(texts)==len(set(texts)), 'Preguntas duplicadas')
    groups = defaultdict(list); seen=set()
    for r in pool:
        qid,did=r['query_id'],r['document_id']; key=(qid,did)
        require(qid in qmap and r['query']==qmap[qid]['query'], f'Par sin pregunta vigente: {key}')
        require(key not in seen, f'Par duplicado: {key}'); seen.add(key)
        require(r['relevant'] in ('0','1'), f'Juicio pendiente/invalido: {key}')
        require(did in docs, f'Documento inexistente: {did}')
        require(r['language']==docs[did]['language'], f'Idioma incorrecto en pool: {key}')
        groups[qid].append(r)
    updated=[]; changes=[]; distribution=Counter(); directions=Counter(); topics=Counter(); filter_types=Counter()
    cross=0; filtered=0
    for q in questions:
        qid=q['query_id']; src=q['source_doc']; lang=q['query_language']; flag=q['cross_lingual']
        require(flag in ('0','1'), f'Q{qid}: cross_lingual invalido')
        require(src in docs and docs[src]['chunks']>0, f'Q{qid}: fuente inexistente o sin chunks')
        f=parse_filter(q['filters']); require(matches(docs[src],f), f'Q{qid}: fuente no cumple el filtro')
        keys=set(f); filtered+=bool(keys-{'language'})
        if not keys: kind='none'
        elif keys=={'language'}: kind='language_only'
        elif keys <= {'word_count_min','word_count_max'}: kind='word_count'
        elif keys=={'source_category'}: kind='source_category'
        elif keys=={'topic'}: kind='topic'
        else: kind='combined'
        filter_types[kind]+=1; topics[docs[src]['topic']]+=1
        rel=[r for r in groups[qid] if r['relevant']=='1']
        require(any(r['document_id']==src for r in rel), f'Q{qid}: falta fuente relevante')
        distribution[len(rel)]+=1
        same=[r['document_id'] for r in rel if docs[r['document_id']]['language']==lang]
        new=dict(q)
        if flag=='1' and same:
            new['cross_lingual']='0'; changes.append((qid,same))
        if new['cross_lingual']=='1':
            require('language' not in f, f'Q{qid}: filtro de idioma en cross-lingual')
            cross+=1; directions[f'{lang}->{docs[src]["language"]}']+=1
        updated.append(new)
    require(cross*5>=len(questions), f'Cuota cross-lingual insuficiente: {cross}/{len(questions)}')
    require(filtered>=20, f'Filtros computables insuficientes: {filtered}')
    judgments=[dict(query_id=r['query_id'],doc_id=r['document_id'],relevant=r['relevant']) for r in pool]
    counts=Counter(r['relevant'] for r in judgments)
    stats=dict(questions=len(questions),unanswerable=len(unanswerable),languages=dict(Counter(q['query_language'] for q in questions)),unanswerable_languages=dict(Counter(q['query_language'] for q in unanswerable)),cross_lingual=cross,cross_lingual_pct=100*cross/len(questions),directions=dict(directions),filtered=filtered,filter_types=dict(filter_types),topics=dict(topics),judgments=len(judgments),relevant=counts['1'],nonrelevant=counts['0'],mean_relevant=counts['1']/len(questions),distribution=dict(sorted(distribution.items())),changes=changes)
    return updated,judgments,stats


def make_summary(s):
    return '\n'.join([
        'LAB 10 — Golden set composition / Composición del Golden Set',
        'Entrega de seguimiento — 8 December 2026', '',
        f"Answerable questions: {s['questions']}", f"Unanswerable questions (separate): {s['unanswerable']}",
        'Answerable language distribution: '+json.dumps(s['languages'],ensure_ascii=False),
        'Unanswerable language distribution: '+json.dumps(s['unanswerable_languages'],ensure_ascii=False),
        f"Cross-lingual: {s['cross_lingual']} ({s['cross_lingual_pct']:.2f}%)",
        'Cross-lingual directions: '+json.dumps(s['directions']),
        f"Questions with non-language-only filters: {s['filtered']}",
        'Filter types: '+json.dumps(s['filter_types']),
        'Source topics: '+json.dumps(s['topics']), '',
        f"Judged query-document pairs: {s['judgments']}", f"Relevant (1): {s['relevant']}", f"Non-relevant (0): {s['nonrelevant']}",
        f"Mean relevant documents per answerable question: {s['mean_relevant']:.4f}",
        'Distribution (relevant documents: number of questions): '+json.dumps(s['distribution']),
        'Pending judgments: 0', '',
        'Review: Q3 and Q6 were reclassified from cross-lingual to non-cross-lingual after manual judgments found relevant English documents. Their question text and judgments are unchanged.',
        'No-context Ollama review: Q19, Q21, Q25, Q33, Q42 and Q48 retained; partial, ambiguous or incomplete outputs are limitations of those checks.',
        'Pooling limitation: unjudged documents may be relevant; evaluation treats them as non-relevant. The baseline pool covers the first five distinct documents per mode plus source documents. FTS strict returned no candidates for the 50 original questions, but four simple control queries returned results.',
        'Document-level relevance does not establish that the retrieved chunk contains the answer. Generation and passage-level failures are evaluated separately.',
        'The five unanswerable questions were manually checked after regenerating retrieval reports; absence is supported by searches, not an exhaustive proof.',
        'The golden set is not frozen until the end of Lab 11.', ''
    ])


def patch_pool(text):
    if NEW in text:
        return text
    require(text.count(OLD)==1, 'No se reconoce la version del programa pool; no se modificara automaticamente')
    result=text.replace(OLD,NEW,1)
    compile(result,'construir_pool_lab10.py','exec')
    return result


def main():
    data=ROOT/'data/lab10'; results=ROOT/'results/lab10'; program=ROOT/'scripts/construir_pool_lab10.py'
    qp=data/'questions.csv'; up=data/'unanswerable.csv'; pp=data/'pool_to_judge.csv'; cp=data/'relevance_criterion.txt'; jp=data/'judgments.csv'; sp=results/'resumen_composicion_golden_set.txt'
    require(cp.is_file() and cp.read_text(encoding='utf-8-sig').strip(), 'Falta relevance_criterion.txt o esta vacio')
    original={p:p.read_bytes() for p in (qp,up,pp,cp,program)}
    q=read_csv(qp,Q); u=read_csv(up,U); p=read_csv(pp,P)
    print('Validando identificadores y filtros contra PostgreSQL...',flush=True)
    updated,j,stats=validate(q,u,p,load_metadata())
    patch=patch_pool(original[program].decode('utf-8-sig')).encode('utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    require(all(path.read_bytes()==raw for path,raw in original.items()),'Archivos cambiaron durante validacion; cierra el visor y repite')
    results.mkdir(parents=True,exist_ok=True)
    backup=results/'entrega_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); backup.mkdir(parents=True)
    for path in (qp,up,pp,cp,program,jp,sp):
        if path.exists(): shutil.copy2(path,backup/path.name)
    payload={qp:csv_bytes(Q,updated),jp:csv_bytes(J,j),sp:make_summary(stats).encode('utf-8'),program:patch}
    entries={'questions.csv':payload[qp],'unanswerable.csv':csv_bytes(U,u),'judgments.csv':payload[jp],'relevance_criterion.txt':original[cp].decode('utf-8-sig').encode('utf-8'),'resumen_composicion_golden_set.txt':payload[sp],'construir_pool_lab10.py':patch}
    zip_path=results/'entrega_lab10.zip'; tmpzip=zip_path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmpzip,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in entries.items(): z.writestr(name,content)
    with zipfile.ZipFile(tmpzip) as z:
        require(z.testzip() is None and set(z.namelist())==set(entries),'ZIP invalido')
        require(all(z.read(n)==b for n,b in entries.items()),'ZIP no coincide con los datos validados')
    for path,content in payload.items():
        tmp=path.with_suffix(path.suffix+'.entrega.tmp'); tmp.write_bytes(content); tmp.replace(path)
    tmpzip.replace(zip_path)
    print('\nESTADO: ENTREGA GENERADA | validacion tecnica OK')
    print('Copia de seguridad:',backup)
    print('ZIP:',zip_path)
    print('Archivos:',', '.join(entries))
    print('No se han modificado los juicios del pool ni los textos de las preguntas.')


if __name__=='__main__':
    try: main()
    except (ValueError,OSError,csv.Error) as exc:
        sys.exit(f'ERROR: {exc}')

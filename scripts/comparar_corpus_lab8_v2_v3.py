#!/usr/bin/env python3
"""Compara el corpus preparado v2 con el candidato v3; NO toca la BD."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    docs={}
    with path.open(encoding='utf-8-sig') as f:
        for lineno,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line)
            key=row['document_id']
            if key in docs: raise ValueError(f"Duplicado {key}, linea {lineno}")
            docs[key]=row
    return docs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    a=read(args.before); b=read(args.after)
    before_ids=set(a);after_ids=set(b)
    introduced=after_ids-before_ids
    deleted=before_ids-after_ids
    shared=before_ids&after_ids
    changed={k for k in shared if a[k]['text']!=b[k]['text']}
    changed_meta={k for k in shared if (a[k]['language'],a[k].get('topic'),a[k].get('source_category')) != (b[k]['language'],b[k].get('topic'),b[k].get('source_category'))}
    rows=[]
    for tag,ids in (('ELIMINADO',deleted),('NUEVO',introduced),('TEXTO_MODIFICADO',changed),('METADATOS_CAMBIADOS',changed_meta)):
        for k in sorted(ids):
            d=b.get(k,a.get(k)); rows.append({'tipo':tag,'document_id':k,'source_document_id':d.get('source_document_id'),'language':d.get('language'),'title':d.get('title'),'word_count':d.get('word_count'),'sha_v2':a.get(k,{}).get('text_sha256',''),'sha_v3':b.get(k,{}).get('text_sha256','')})
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'diferencias_v2_v3.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['tipo','document_id','source_document_id','language','title','word_count','sha_v2','sha_v3']); w.writeheader(); w.writerows(rows)
    la=Counter(d['language'] for d in a.values());lb=Counter(d['language'] for d in b.values())
    hc=Counter(d['text_sha256'] for d in b.values())
    report={'sha256_v2':digest(args.before),'sha256_v3':digest(args.after),'docs_v2':len(a),'docs_v3':len(b),'by_language_v2':dict(la),'by_language_v3':dict(lb), 'ids_removed':len(deleted),'ids_added':len(introduced),'texts_changed_with_same_id':len(changed),'metadata_changed_with_same_id':len(changed_meta),'normalized_text_hash_collisions':sum(v-1 for v in hc.values() if v>1),'requires_db_rebuild':bool(deleted or introduced or changed or changed_meta),'warning':'Si hay diferencias, la BD actual no representa el corpus v3. NO ejecutar ingesta idempotente sobre v2 para mezclar versiones.'}
    (args.out/'informe_diferencias.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()

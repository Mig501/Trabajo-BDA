#!/usr/bin/env python3
"""Compara dos JSONL preparados sin modificar ningún archivo de origen."""
import argparse, hashlib, json, collections
from pathlib import Path

def load(path):
    d={}
    for n,line in enumerate(path.open(encoding="utf-8"),1):
        if not line.strip(): continue
        item=json.loads(line); key=item["document_id"]
        if key in d: raise ValueError(f"ID duplicado {key} en {path}:{n}")
        d[key]=item
    return d

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--before",required=True,type=Path)
    p.add_argument("--after",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    before=load(a.before); after=load(a.after)
    removed=sorted(before.keys()-after.keys()); added=sorted(after.keys()-before.keys())
    common=before.keys()&after.keys()
    changed=sorted(x for x in common if before[x]["text_sha256"]!=after[x]["text_sha256"])
    meta_changed=sorted(x for x in common if any(before[x].get(k)!=after[x].get(k) for k in ("topic","source_category","language")))
    hashlist=[r["text_sha256"] for r in after.values()]
    duplicates=len(hashlist)-len(set(hashlist))
    result={"sha256_v4":digest(a.before),"sha256_v5":digest(a.after),
      "docs_v4":len(before),"docs_v5":len(after),
      "by_language_v5":dict(collections.Counter(d["language"] for d in after.values())),
      "ids_removed":len(removed),"ids_added":len(added),
      "texts_changed_with_same_id":len(changed),
      "metadata_changed_with_same_id":len(meta_changed),
      "normalized_text_hash_collisions":duplicates,
      "removed_ids":removed,"added_ids":added,"changed_ids":changed,
      "requires_db_rebuild":bool(removed or added or changed or meta_changed),
      "status":"NO_MEZCLAR_VERSIONES_EN_POSTGRESQL"}
    (a.out/"informe_diferencias.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("V4 -> V5 | eliminados",len(removed),"añadidos",len(added),"texto modificado",len(changed))
    print("Informe:",a.out/"informe_diferencias.json")
if __name__=="__main__":main()

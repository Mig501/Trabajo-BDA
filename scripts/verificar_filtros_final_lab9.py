#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 9 §3.3: verifica filtros V5 y repite diagnóstico HNSW con el más selectivo.
Solo lectura; no modifica ni crea objetos en PostgreSQL.
"""
import csv
import json
import re
from pathlib import Path
from retriever_lab9 import (connect, retrieve, encode_query, vector_literal,
                            STRATEGY, HNSW_INDEX, _index_names)

CSV = Path("data/lab8/preparacion_v5_candidata/selectividad_filtros.csv")
OUT = Path("results/lab9/rag/verificacion_final_filtros.json")
K = 10
EF = 20

def filters_for(row):
    field, val = row["field"], row["condition"]
    if field == "language+topic":
        lang, topic = val.split("+")
        return {"language":lang,"topic":topic}
    if field == "word_count":
        lo, hi = map(int, re.fullmatch(r"\[(\d+),(\d+)\)", val).groups())
        return {"word_count_min":lo,"word_count_max":hi-1}
    if field in {"language","topic","source_category"}:
        return {field:val}
    raise ValueError(field)

def independent_where(f):
    mapping = {"language":("d.language","="),"topic":("d.topic","="),
               "source_category":("d.source_category","="),
               "word_count_min":("d.word_count",">="),"word_count_max":("d.word_count","<=")}
    return "".join(f" AND {mapping[key][0]} {mapping[key][1]} %s" for key in f), list(f.values())

def eligible_ids(db, f):
    where, vals = independent_where(f)
    return [r[0] for r in db.execute(
        "SELECT d.document_id FROM documents d WHERE TRUE"+where+" ORDER BY d.document_id",vals)]

def lexical_sample(db, ids):
    # Una consulta de una palabra real del corpus, para que FTS tenga un control positivo.
    for text, lang, did, idx in db.execute(
        "SELECT chunk_text,language,document_id,chunk_index FROM chunks "
        "WHERE strategy_id=%s AND document_id=ANY(%s) ORDER BY document_id,chunk_index LIMIT 20",
        (STRATEGY,ids)):
        cfg = "pg_catalog.spanish" if lang=="es" else "pg_catalog.english"
        for word in dict.fromkeys(re.findall(r"[^\W\d_]{5,}",text)):
            ok = db.execute("SELECT search_vector @@ websearch_to_tsquery(%s::regconfig,%s) "
                            "FROM chunks WHERE document_id=%s AND strategy_id=%s AND chunk_index=%s",
                            (cfg,word,did,STRATEGY,idx)).fetchone()[0]
            if ok:
                return word
    raise RuntimeError("No se encontró un término de control positivo")

def forced_hnsw(db, ids, vector, scan):
    # Restringir los mismos documentos mediante ANY evita el JOIN de la consulta
    # de diagnóstico. No cambia la población elegible ni el índice.
    sql = """SELECT document_id,chunk_index,embedding <=> %s::vector AS distance
             FROM chunks WHERE strategy_id=%s AND document_id=ANY(%s)
             ORDER BY embedding <=> %s::vector LIMIT %s"""
    args = (vector,STRATEGY,ids,vector,K)
    with db.transaction():
        for setting in ("enable_seqscan","enable_bitmapscan","enable_sort"):
            db.execute("SET LOCAL "+setting+" = off")
        db.execute("SET LOCAL enable_indexscan = on")
        db.execute("SELECT set_config('hnsw.ef_search',%s,true)",(str(EF),))
        db.execute("SELECT set_config('hnsw.iterative_scan',%s,true)",(scan,))
        plan = db.execute("EXPLAIN (FORMAT JSON) "+sql,args).fetchone()[0]
        indexes = _index_names(plan)
        if HNSW_INDEX not in indexes:
            return {"scan":scan,"confirmed_hnsw":False,"indexes":indexes,"plan":plan,"count":None}
        rows = db.execute(sql,args).fetchall()
    return {"scan":scan,"confirmed_hnsw":True,"indexes":indexes,"plan":plan,
            "count":len(rows),"filter_ok":all(r[0] in set(ids) for r in rows),
            "keys":[[r[0],r[1]] for r in rows]}

def main():
    with CSV.open(encoding="utf-8-sig",newline="") as fh:
        rows = list(csv.DictReader(fh))
    report = {"csv":str(CSV),"strategy":STRATEGY,"k":K,"ef_search":EF,
              "counts":[],"mode_checks":[]}
    with connect() as db:
        total = db.execute("SELECT count(*) FROM chunks WHERE strategy_id=%s",(STRATEGY,)).fetchone()[0]
        report["total_chunks_db"] = total
        for row in rows:
            f = filters_for(row)
            ids = eligible_ids(db,f)
            n = db.execute("SELECT count(*) FROM chunks WHERE strategy_id=%s AND document_id=ANY(%s)",
                           (STRATEGY,ids)).fetchone()[0]
            report["counts"].append({"field":row["field"],"condition":row["condition"],"filters":f,
                "csv_chunks":int(row["chunks"]),"db_chunks":n,"csv_docs":int(row["matching_docs"]),
                "db_docs":len(ids),"selectivity_pct":100*n/total})
        least = min(report["counts"],key=lambda x:x["db_chunks"])
        report["most_selective"] = least
        print("Chunks reales:",total,"| Condiciones:",len(rows))
        print("Más selectivo:",least["condition"],"|",least["db_chunks"],"|",least["selectivity_pct"],"%")
        # Un control positivo por familia de filtros, no una evaluación de relevancia.
        for family in ("language","topic","language+topic","source_category","word_count"):
            item = least if family == least["field"] else next(x for x in report["counts"]
                if x["field"]==family and x["db_chunks"]>=K)
            f = item["filters"]
            ids = eligible_ids(db,f)
            idset = set(ids)
            q = lexical_sample(db,ids)
            vec = encode_query(q)
            for mode in ("vector","fts","hybrid"):
                kwargs = {} if mode=="fts" else {"query_vector":vec}
                r = retrieve(db,q,k=K,mode=mode,filters=f,vector_backend="exact",**kwargs)
                ok = bool(r["results"]) and all(x["document_id"] in idset for x in r["results"])
                record = {"field":family,"filters":f,"query":q,"mode":mode,
                          "count":r["count"],"filter_ok":ok}
                report["mode_checks"].append(record)
                print(family,mode,"n=",r["count"],"filtro correcto=",ok)
        ids = eligible_ids(db,least["filters"])
        question = "Which physicists made important contributions to physics?" if least["condition"]=="Category:Physicist stubs" else lexical_sample(db,ids)
        vec = encode_query(question)
        exact = retrieve(db,question,k=K,mode="vector",filters=least["filters"],
                         vector_backend="exact",query_vector=vec,explain=True)
        literal = vector_literal(vec)
        before = forced_hnsw(db,ids,literal,"off")
        after = forced_hnsw(db,ids,literal,"strict_order")
        report["hnsw"] = {"question":question,"filter":least["filters"],
                          "exact_count":exact["count"],"exact_indexes":exact["plan_indexes"],
                          "before":before,"after":after}
        print("Exacto:",exact["count"],"| HNSW off:",before["count"],"| HNSW iterativo:",after["count"])
        modes_ok = all(x["filter_ok"] for x in report["mode_checks"])
        confirmed = before["confirmed_hnsw"] and after["confirmed_hnsw"]
        if not confirmed or not modes_ok or exact["count"]!=K or not before.get("filter_ok") or not after.get("filter_ok"):
            status = "REVISAR"
        elif before["count"]==K:
            status = "FILTROS_OK_SIN_FALLO_HNSW_EN_ESTE_CASO"
        elif after["count"]==K:
            status = "FILTROS_OK_FALLO_Y_REMEDIO_CONFIRMADOS"
        else:
            status = "REVISAR_REMEDIO_HNSW"
        report["status"] = status
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print("ESTADO:",report["status"],"|",OUT)

if __name__=="__main__":
    main()

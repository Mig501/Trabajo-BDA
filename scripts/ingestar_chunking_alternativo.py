#!/usr/bin/env python3
"""BDA: alternative fixed-token chunking, 256 total / 64 nominal overlapping body-token positions.
Sample is read-only. Full audits the whole corpus before inserting any chunks.
Run from the project with the same PostgreSQL environment as Lab 9.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from ingestar_lab8 import (MODEL_NAME, BUDGET, DIMENSION, PASSAGE_PREFIX,
    exact_token_count, embed_vectors, balanced_sample, hash_normalized,
    quantiles, postgres_size)
from retriever_lab9 import connect

BASE = 'fixed_256_no_overlap_e5_v1'
ALT = 'fixed_256_overlap_64_e5_v1'
OVERLAP = 64
VERSION = 'overlap_v3'
EXPECTED_DOCS = 6989
EXPECTED_BASE_CHUNKS = 50257
OUT = Path(__file__).resolve().parents[1] / 'results' / 'lab11' / 'chunking_alternativo'


def body_count(tok, text):
    return len(tok(text, add_special_tokens=False, truncation=False,
                   verbose=False)['input_ids'])


def overlap_start(tok, text, start, end):
    """Select the last OVERLAP token positions of the preceding literal body.

    Offsets are measured in that body's tokenization (no prefix/specials).
    Retokenizing the isolated suffix can yield a different token count; that
    value is measured separately, not used to redefine the nominal overlap.
    """
    piece = text[start:end]
    enc = tok(piece, add_special_tokens=False, return_offsets_mapping=True,
              truncation=False, verbose=False)
    offsets = enc['offset_mapping']
    if len(offsets) <= OVERLAP:
        raise ValueError(f'Chunk interior sin suficientes tokens para overlap: {start}:{end}')
    a = start + int(offsets[-OVERLAP][0])
    if not start < a < end:
        raise ValueError(f'Offset de overlap invalido: {start}:{a}:{end}')
    actual = body_count(tok, text[a:end])
    if actual <= 0:
        raise ValueError('Overlap sin tokens')
    return a, actual


def make_chunks(text, tok):
    """Return (literal text, real input tokens, start, end, overlap tokens).

    Offsets propose cuts; each slice is retokenized independently. Search
    nearby character positions when a tokenizer boundary cannot yield the
    exact count. If the bounded search fails, use the fullest valid advancing
    slice found under the budget; short interior chunks are audited.
    The overlap is defined on the preceding body token positions; standalone
    re-tokenization is audited, but is not required to equal 64.
    """
    if not text.strip() or not tok.is_fast:
        raise ValueError('Texto vacio o tokenizer no FAST')
    edges = sorted({0, len(text)} | {int(a) for a, _ in tok(
        text, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, verbose=False)['offset_mapping'] if 0 < a < len(text)})
    overhead = exact_token_count(tok, '', PASSAGE_PREFIX)
    target = BUDGET - overhead
    if target <= OVERLAP:
        raise ValueError('Presupuesto insuficiente para overlap')
    out = []
    start = 0
    prev_end = 0
    shared = 0
    def cut_count(a, b):
        return exact_token_count(tok, text[a:b], PASSAGE_PREFIX)
    def boundary(p):
        return p == len(text) or text[p-1:p].isspace() or text[p:p+1].isspace()
    def find_cut(center, lo, hi, count, goal):
        # Prefer exact cuts. If none is found within the bounded search,
        # retain the fullest valid slice; ties prefer the farthest end.
        if lo > hi:
            return None
        center = min(max(center, lo), hi)
        near = edges[bisect_left(edges, max(lo, center-128)):
                     bisect_right(edges, min(hi, center+128))]
        tried = set()
        best = None
        def visit(p):
            nonlocal best
            tried.add(p)
            n = count(p)
            if 0 < n <= goal and text[start:p].strip():
                if best is None or (n,p) > (best[1],best[0]):
                    best = (p,n)
            return n == goal and best is not None and best[0] == p
        for p in sorted(set(near + [center]), key=lambda p:(abs(p-center), not boundary(p), p)):
            if visit(p):
                return (p,goal)
        for radius in (32, 128, 512):
            for p in sorted(range(max(lo,center-radius),min(hi,center+radius)+1),
                            key=lambda p:(abs(p-center), not boundary(p), p)):
                if p not in tried and visit(p):
                    return (p,goal)
        return best
    while start < len(text):
        idx = bisect_right(edges, start)-1
        guess = min(idx+target, len(edges)-1)
        end = edges[guess]
        if end <= start:
            raise ValueError('No avanza el corte')
        count = cut_count(start, end)
        while count > BUDGET and guess > idx+1:
            guess -= 1
            end = edges[guess]
            count = cut_count(start,end)
        while count <= BUDGET and end < len(text):
            j = bisect_right(edges,end)
            if j == len(edges):
                break
            e = edges[j]
            n = cut_count(start,e)
            if n > BUDGET:
                break
            end,count = e,n
            if count == BUDGET:
                break
        # Check the tail near the candidate, including trailing whitespace.
        if len(edges)-bisect_right(edges,end) <= 8:
            n = cut_count(start,len(text))
            if n <= BUDGET:
                end,count = len(text),n
        if end != len(text) and count != BUDGET:
            candidate = find_cut(end, max(start+1,prev_end+1),len(text)-1,
                                 lambda p: cut_count(start,p),BUDGET)
            if candidate is None:
                raise ValueError(f'No hay corte valido bajo 256 desde caracter {start}')
            end,count = candidate
        if not (end > prev_end and text[start:end].strip() and 0 < count <= BUDGET):
            raise ValueError(f'Chunk no valido en {start}:{end}')
        out.append((text[start:end],count,start,end,shared))
        if end == len(text):
            break
        # Standard token-window overlap, projected to literal character offsets.
        # Do not require the isolated suffix to tokenize into exactly 64 tokens.
        nxt, actual_overlap = overlap_start(tok,text,start,end)
        prev_end,start,shared = end,nxt,actual_overlap
    # Independent coverage + retokenization checks.
    rebuilt = []
    last_end = 0
    last_start = -1
    for i,(piece,n,a,b,o) in enumerate(out):
        if not (a > last_start and a <= last_end < b and piece == text[a:b]):
            raise AssertionError('Offsets invalidos o hueco en cobertura')
        if i:
            expected_a, actual_overlap = overlap_start(tok,text,last_start,last_end)
            if a != expected_a or a >= last_end or o != actual_overlap:
                raise AssertionError('Overlap nominal o medido incorrecto')
        if not i and (a != 0 or o != 0):
            raise AssertionError('Primer chunk incorrecto')
        if n != cut_count(a,b) or not 0 < n <= BUDGET:
            raise AssertionError('Presupuesto incorrecto')
        rebuilt.append(text[last_end:b])
        last_start,last_end = a,b
    if last_end != len(text) or ''.join(rebuilt) != text:
        raise AssertionError('Texto original no reconstruible')
    return out


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)


def schema_check(conn):
    m = conn.execute('''SELECT embedding_dimension,max_seq_length,query_prefix,passage_prefix
        FROM embedding_models WHERE model_name=%s''',(MODEL_NAME,)).fetchone()
    if m != (DIMENSION,512,'query: ',PASSAGE_PREFIX):
        raise RuntimeError(f'Modelo inesperado: {m}')
    s = conn.execute('''SELECT strategy_kind,chunk_size_tokens,overlap_tokens,model_name,tokenizer_name
        FROM chunking_strategies WHERE strategy_id=%s''',(BASE,)).fetchone()
    if s != ('fixed_tokens',BUDGET,0,MODEL_NAME,MODEL_NAME):
        raise RuntimeError(f'Baseline inesperado: {s}')
    alt = conn.execute('''SELECT strategy_kind,chunk_size_tokens,overlap_tokens,model_name,tokenizer_name,algorithm_version
        FROM chunking_strategies WHERE strategy_id=%s''',(ALT,)).fetchone()
    if alt is not None and alt != ('fixed_tokens',BUDGET,OVERLAP,MODEL_NAME,MODEL_NAME,VERSION):
        raise RuntimeError(f'Estrategia alternativa incompatible: {alt}')


def corpus_snapshot(conn):
    with conn.transaction():
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        schema_check(conn)
        rows = conn.execute('''SELECT document_id,language,topic,clean_text,text_sha256
            FROM documents ORDER BY document_id''').fetchall()
        base = conn.execute('''SELECT d.document_id, count(c.chunk_index),
            coalesce(string_agg(c.chunk_text,'' ORDER BY c.chunk_index)=d.clean_text,false),
            min(c.chunk_index),max(c.chunk_index)
            FROM documents d LEFT JOIN chunks c ON c.document_id=d.document_id AND c.strategy_id=%s
            GROUP BY d.document_id,d.clean_text ORDER BY d.document_id''',(BASE,)).fetchall()
        if len(rows) != EXPECTED_DOCS or sum(r[1] for r in base) != EXPECTED_BASE_CHUNKS:
            raise RuntimeError('El corpus o el baseline no coinciden con Lab 10')
        bad = [r[0] for r in base if not r[2] or r[3] != 0 or r[4] != r[1]-1]
        if bad:
            raise RuntimeError(f'Baseline no reconstruye el texto: {bad[:10]}')
        # Deterministic SHA256 of exact stored text and document IDs, not JSONL file hash.
        digest = hashlib.sha256()
        docs = []
        for ident,lang,topic,txt,stored in rows:
            if hash_normalized(txt) != stored.strip():
                raise RuntimeError(f'Hash de documento incorrecto: {ident}')
            digest.update(json.dumps([ident,lang,topic,txt],ensure_ascii=False,separators=(',',':')).encode('utf-8')+b'\n')
            docs.append(dict(document_id=ident,language=lang,topic=topic,text=txt))
    return docs,digest.hexdigest()


def register(conn):
    conn.execute('''INSERT INTO chunking_strategies
        (strategy_id,strategy_kind,chunk_size_tokens,overlap_tokens,model_name,tokenizer_name,algorithm_version,description)
        VALUES (%s,'fixed_tokens',%s,%s,%s,%s,%s,%s) ON CONFLICT(strategy_id) DO NOTHING''',
        (ALT,BUDGET,OVERLAP,MODEL_NAME,MODEL_NAME,VERSION,
         'Up to 256 input tokens incl. prefix and specials; exact preferred; bounded-search fallback under budget audited. Nominal overlap: last 64 body-token positions of preceding chunk, literal offsets; standalone overlap counts audited.'))
    schema_check(conn)


def existing(conn,doc,parts):
    rows = conn.execute('''SELECT chunk_index,language,chunk_text,input_token_count,
        abs(1 + (embedding <#> embedding)) <= 0.002
        FROM chunks WHERE document_id=%s AND strategy_id=%s ORDER BY chunk_index''',
        (doc['document_id'],ALT)).fetchall()
    if not rows:
        return False
    expected = [(i,doc['language'],p[0],p[1],True) for i,p in enumerate(parts)]
    if rows != expected:
        raise RuntimeError(f'Chunks alternativos previos incompatibles: {doc["document_id"]}. No sobrescribir.')
    return True


def summarize(plans, failures):
    lengths = [p[1] for _,parts in plans for p in parts]
    overlaps = [p[4] for _,parts in plans for p in parts[1:]]
    short = [dict(document_id=d['document_id'],chunk_index=i,input_token_count=p[1],start=p[2],end=p[3])
             for d,parts in plans for i,p in enumerate(parts[:-1]) if p[1]!=BUDGET]
    langs = defaultdict(lambda: {'documents':0,'chunks':0})
    for d,parts in plans:
        langs[d['language']]['documents'] += 1
        langs[d['language']]['chunks'] += len(parts)
    return dict(documents_valid=len(plans),chunks=len(lengths),failures=failures,
        input_tokens=quantiles(lengths),overlap_tokens_actual=quantiles(overlaps),
        nonfinal_chunks_not_256=len(short),
        nonfinal_short_token_distribution=dict(sorted(Counter(p['input_token_count'] for p in short).items())),
        documents_with_short_nonfinal_chunks=len({p['document_id'] for p in short}),
        nonfinal_short_chunks=short,
        overlap_pairs=len(overlaps),overlap_tokens_nominal=OVERLAP,
        overlap_exact_64_pairs=sum(n==OVERLAP for n in overlaps),
        overlap_actual_distribution=dict(sorted(Counter(overlaps).items())),
        by_language=dict(langs),
        raw_vector_estimate_bytes=len(lengths)*(4*DIMENSION+8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('sample','preflight','full'),default='sample')
    p.add_argument('--sample-size',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--failed-from',type=Path,help='Reaudit only failed documents from a prior JSON report (preflight only)')
    args = p.parse_args()
    if args.failed_from and args.mode != 'preflight':
        p.error('--failed-from solo se admite con --mode preflight')
    if args.sample_size < 1 or args.batch_size < 1:
        p.error('Los tamanos deben ser positivos')
    t0 = time.perf_counter()
    timings = defaultdict(float)
    counts = Counter()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    outfile = OUT / f'{args.mode}_{stamp}.json'
    report = dict(status='ERROR',mode=args.mode,strategy=ALT,model=MODEL_NAME,budget=BUDGET,overlap=OVERLAP,algorithm_version=VERSION,
                  cut_policy='prefer exact 256; if bounded search fails use fullest valid advancing cut <=256; audit all short interior chunks',
                  overlap_definition='last 64 token positions of preceding body, projected to original character offsets; independent suffix token count audited')
    run_id = None
    with connect() as conn:
        try:
            if args.mode == 'full':
                if not conn.execute('SELECT pg_try_advisory_lock(hashtext(%s)::bigint)',(ALT,)).fetchone()[0]:
                    raise RuntimeError('Ya se esta ejecutando otra ingesta alternativa')
            print('Comprobando corpus y baseline en PostgreSQL...',flush=True)
            tick = time.perf_counter()
            docs,sha = corpus_snapshot(conn)
            timings['database'] += time.perf_counter()-tick
            chosen = balanced_sample(docs,args.sample_size,42) if args.mode=='sample' else docs
            if args.failed_from:
                previous = json.loads(args.failed_from.read_text(encoding='utf-8-sig'))
                if previous.get('strategy') != ALT or previous.get('corpus_sha256') != sha:
                    raise RuntimeError('Informe previo de otra estrategia o corpus')
                wanted = {r['document_id'] for r in previous.get('failures',[])}
                chosen = [d for d in docs if d['document_id'] in wanted]
                if not wanted or len(chosen)!=len(wanted):
                    raise RuntimeError('Informe previo sin fallos o IDs desconocidos')
                report['failed_from'] = str(args.failed_from)

            report.update(corpus_sha256=sha,corpus_sha256_kind='ordered exact DB text and IDs, not JSONL file',
                          documents_selected=len(chosen))
            before_size = postgres_size(conn)
            from sentence_transformers import SentenceTransformer
            tick = time.perf_counter()
            model = SentenceTransformer(MODEL_NAME)
            dim = model.get_embedding_dimension() if hasattr(model,'get_embedding_dimension') else model.get_sentence_embedding_dimension()
            if int(dim)!=DIMENSION or int(model.max_seq_length)!=512 or not model.tokenizer.is_fast:
                raise RuntimeError('Modelo o tokenizer incompatible con baseline')
            timings['model_load'] += time.perf_counter()-tick
            report['device'] = str(model.device)
            report['prefix_special_overhead'] = exact_token_count(model.tokenizer,'',PASSAGE_PREFIX)
            print(f'Modo: {args.mode} | documentos: {len(chosen)} | dispositivo: {model.device} | overhead: {report["prefix_special_overhead"]}',flush=True)
            plans,failures = [],[]
            tick = time.perf_counter()
            for i,d in enumerate(chosen,1):
                try:
                    plans.append((d,make_chunks(d['text'],model.tokenizer)))
                except Exception as e:
                    failures.append(dict(document_id=d['document_id'],error=str(e)))
                    print('ERROR CHUNKING:',d['document_id'],str(e),flush=True)
                if i%100==0 or i==len(chosen):
                    print(f'CHUNKING {i}/{len(chosen)} | validos={len(plans)} | errores={len(failures)}',flush=True)
            timings['chunking'] += time.perf_counter()-tick
            report.update(summarize(plans,failures))
            if failures:
                raise RuntimeError('Auditoria de chunking fallida; no se ha iniciado la escritura')
            if args.mode == 'sample':
                tick = time.perf_counter()
                for d,parts in plans:
                    vectors = embed_vectors(model,[x[0] for x in parts],args.batch_size)
                    counts['sample_embeddings'] += len(vectors)
                timings['embedding'] += time.perf_counter()-tick
            elif args.mode == 'full':
                register(conn)
                run_id = conn.execute('''INSERT INTO ingestion_runs(corpus_sha256,strategy_id,notes)
                    VALUES (%s,%s,%s) RETURNING run_id''',(sha,ALT,json.dumps({'mode':'full','hash_kind':report['corpus_sha256_kind'],'overlap_definition':report['overlap_definition'],'algorithm_version':VERSION}))).fetchone()[0]
                report['run_id']=run_id
                # Batches spanning documents, but commit each whole document atomically.
                for pos in range(0,len(plans),16):
                    pending=[]
                    tick=time.perf_counter()
                    for d,parts in plans[pos:pos+16]:
                        if existing(conn,d,parts):
                            counts['documents_skipped']+=1
                            counts['chunks_skipped']+=len(parts)
                        else:
                            pending.append((d,parts))
                    timings['database']+=time.perf_counter()-tick
                    if pending:
                        tick=time.perf_counter()
                        vectors=embed_vectors(model,[part[0] for _,parts in pending for part in parts],args.batch_size)
                        timings['embedding']+=time.perf_counter()-tick
                        off=0
                        tick=time.perf_counter()
                        for d,parts in pending:
                            n=len(parts)
                            with conn.transaction():
                                actual=conn.execute('SELECT clean_text,language FROM documents WHERE document_id=%s FOR SHARE',(d['document_id'],)).fetchone()
                                if actual!=(d['text'],d['language']):
                                    raise RuntimeError('Documento cambiado durante la ingesta')
                                with conn.cursor() as cur:
                                    cur.executemany('''INSERT INTO chunks(document_id,strategy_id,chunk_index,language,chunk_text,input_token_count,embedding)
                                        VALUES (%s,%s,%s,%s,%s,%s,%s::vector)''',
                                        [(d['document_id'],ALT,i,d['language'],part[0],part[1],vectors[off+i]) for i,part in enumerate(parts)])
                            off+=n
                            counts['documents_processed_new']+=1
                            counts['chunks_inserted']+=n
                        timings['database']+=time.perf_counter()-tick
                    done=min(pos+16,len(plans))
                    if pos%160==0 or done==len(plans):
                        print(f'INGESTA {done}/{len(plans)} | nuevos={counts["chunks_inserted"]} | existentes={counts["chunks_skipped"]}',flush=True)
                tick=time.perf_counter()
                for d,parts in plans:
                    if not existing(conn,d,parts):
                        raise RuntimeError(f'Falta documento alternativo: {d["document_id"]}')
                actual=conn.execute('SELECT count(*),count(DISTINCT document_id) FROM chunks WHERE strategy_id=%s',(ALT,)).fetchone()
                if actual!=(report['chunks'],len(docs)):
                    raise RuntimeError(f'Totales alternativos inesperados: {actual}')
                _,after_sha=corpus_snapshot(conn)
                if after_sha!=sha:
                    raise RuntimeError('Corpus cambiado durante la ingesta')
                timings['database']+=time.perf_counter()-tick
                report['chunks_persisted']=actual[0]
                report['documents_persisted']=actual[1]
                conn.execute('''UPDATE ingestion_runs SET finished_at=clock_timestamp(),status='succeeded',
                    documents_seen=%s,documents_inserted=0,chunks_seen=%s,chunks_inserted=%s,chunks_skipped=%s,
                    seconds_chunking=%s,seconds_embedding=%s,seconds_database=%s,seconds_total=%s WHERE run_id=%s''',
                    (len(docs),report['chunks'],counts['chunks_inserted'],counts['chunks_skipped'],timings['chunking'],timings['embedding'],timings['database'],time.perf_counter()-t0,run_id))
            report['size_before_bytes']=before_size
            report['size_after_bytes']=postgres_size(conn)
            report['status']='OK'
        except BaseException as e:
            report['error']=str(e)
            if run_id is not None:
                try:
                    conn.execute('''UPDATE ingestion_runs SET finished_at=clock_timestamp(),status='failed',
                        documents_seen=%s,documents_inserted=0,chunks_inserted=%s,chunks_skipped=%s,
                        seconds_chunking=%s,seconds_embedding=%s,seconds_database=%s,seconds_total=%s,notes=%s WHERE run_id=%s''',
                        (counts['documents_processed_new']+counts['documents_skipped'],counts['chunks_inserted'],counts['chunks_skipped'],timings['chunking'],timings['embedding'],timings['database'],time.perf_counter()-t0,json.dumps({'error':str(e)}),run_id))
                except Exception as update_error:
                    report['run_update_error']=str(update_error)
            raise
        finally:
            report['counters']=dict(counts)
            report['seconds']={**timings,'total':round(time.perf_counter()-t0,3)}
            write_json(outfile,report)
            print(f'Informe: {outfile}',flush=True)
    print(f'ESTADO: OK | modo={args.mode} | docs={report["documents_valid"]} | chunks={report["chunks"]}')
    print('Tokens:',report['input_tokens'])
    print('Overlap nominal:',OVERLAP,'| overlap medido:',report['overlap_tokens_actual'])
    print('Distribucion overlap medido:',report['overlap_actual_distribution'])
    print('Pares con overlap medido exactamente 64:',report['overlap_exact_64_pairs'],'/',report['overlap_pairs'])
    print('Chunks interiores distintos de 256:',report['nonfinal_chunks_not_256'])
    print('Distribucion interiores cortos:',report['nonfinal_short_token_distribution'])
    print('Documentos con interiores cortos:',report['documents_with_short_nonfinal_chunks'])
    print('Contadores:',dict(counts))
    print('Tiempo total (s):',report['seconds']['total'])
    if args.mode!='full':
        print('Sin escrituras en PostgreSQL.')

if __name__=='__main__':
    main()

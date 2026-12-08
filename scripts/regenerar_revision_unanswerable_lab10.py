#!/usr/bin/env python3
"""Regenera las evidencias U1-U5 para revisión humana. No asigna juicios."""
import csv
import json
import time
from pathlib import Path
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/lab10'
MODES = ('vector', 'fts', 'hybrid')
FIELDS = ['query_id', 'query', 'query_language']
STRATEGY = 'fixed_256_no_overlap_e5_v1'


def load_questions(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Cabecera inesperada: {reader.fieldnames}')
        rows = list(reader)
    if len(rows) != 5 or {r['query_id'] for r in rows} != {f'U{i}' for i in range(1, 6)}:
        raise ValueError('Se esperaban exactamente las cinco preguntas U1-U5')
    if any(None in r or not r['query'] or r['query_language'] not in ('es', 'en') for r in rows):
        raise ValueError('Pregunta incompleta o idioma no válido')
    return sorted(rows, key=lambda r: r['query_id'])


def checked_results(response):
    if not isinstance(response, Mapping) or 'results' not in response:
        raise TypeError('retrieve() debe devolver un diccionario con results')
    rows = list(response['results'])
    if len(rows) > 10 or ('count' in response and response['count'] != len(rows)):
        raise ValueError('Recuento incoherente')
    for r in rows:
        if not isinstance(r, Mapping):
            raise TypeError('Resultado no es un diccionario')
        if not r['document_id'] or not isinstance(r['chunk_text'], str) or not r['chunk_text'].strip():
            raise ValueError('Resultado sin identificador o texto real')
        if r.get('strategy_id', STRATEGY) != STRATEGY:
            raise ValueError('Estrategia de chunks inesperada')
    return rows


def main():
    from retriever_lab9 import connect, retrieve, encode_query, STRATEGY as ACTIVE_STRATEGY
    if ACTIVE_STRATEGY != STRATEGY:
        raise RuntimeError(f'Estrategia inesperada: {ACTIVE_STRATEGY}')
    questions = load_questions(DATA / 'unanswerable.csv')
    start = time.perf_counter()
    summary = []
    with connect() as db:
        if db.execute('SELECT current_database()').fetchone()[0] != 'bda_wikipedia_v5':
            raise RuntimeError('Base de datos inesperada')
        forbidden = {r[0] for r in db.execute("""SELECT indexname FROM pg_indexes
            WHERE tablename='chunks' AND (indexdef ILIKE '%embedding%' OR
            indexdef ILIKE '%USING hnsw%' OR indexdef ILIKE '%USING ivfflat%')""")}
        for q in questions:
            qid, query = q['query_id'], q['query']
            print(f'\n{qid}: generando embedding...', flush=True)
            vec = encode_query(query)
            lines = [f'LAB 10 - {qid}', query, f'Idioma: {q["query_language"]}',
                     'k=10 | exact | candidate_k=50 | rrf_k=60 | FTS strict | sin filtros',
                     'EVIDENCIA PARA REVISION MANUAL. No contiene juicios automáticos.', '']
            documents = {}
            counts = {}
            for mode in MODES:
                t = time.perf_counter()
                kwargs = dict(k=10, mode=mode, filters=None, vector_backend='exact',
                              candidate_k=50, rrf_k=60, fts_policy='strict', explain=mode!='fts')
                if mode != 'fts':
                    kwargs['query_vector'] = vec
                response = retrieve(db, query, **kwargs)
                rows = checked_results(response)
                if mode != 'fts':
                    indexes = response.get('plan_indexes')
                    if not isinstance(indexes, (list, tuple, set)) or forbidden.intersection(indexes):
                        raise RuntimeError(f'{qid}/{mode}: no se pudo verificar búsqueda exacta')
                counts[mode] = len(rows)
                lines += ['='*80, f'MODO: {mode.upper()}', f'Resultados: {len(rows)}', '='*80]
                for rank, r in enumerate(rows, 1):
                    did = r['document_id']
                    if did not in documents:
                        metadata = db.execute('SELECT title, language, clean_text FROM documents WHERE document_id=%s', (did,)).fetchone()
                        if metadata is None or not metadata[2]:
                            raise RuntimeError(f'Documento inexistente o vacío: {did}')
                        documents[did] = metadata
                    title, lang, _ = documents[did]
                    lines += [f'RESULTADO {rank}', f'Documento: {did}', f'Título: {title}',
                              f'Idioma: {lang}', f'Chunk: {r["chunk_index"]}', 'TEXTO:',
                              r['chunk_text'], '-'*80]
                print(f'  {mode.upper():7s}: {len(rows)} chunks | {len({r["document_id"] for r in rows})} documentos | {time.perf_counter()-t:.3f}s', flush=True)
            lines += ['', '='*80, 'DOCUMENTOS COMPLETOS RECUPERADOS (SIN DUPLICADOS)', '='*80]
            for did, (title, lang, fulltext) in sorted(documents.items()):
                lines += [f'Documento: {did}', f'Título: {title}', f'Idioma: {lang}', '', fulltext, '-'*80]
            output = DATA / f'revision_unanswerable_{qid}.txt'
            if output.exists():
                raise FileExistsError(f'Ya existe {output}. Renómbralo antes de regenerar para conservar tu evidencia.')
            output.write_text('\n'.join(lines)+'\n', encoding='utf-8')
            summary.append({'query_id':qid, 'chunks_by_mode':counts, 'distinct_documents':len(documents), 'file':str(output.relative_to(ROOT))})
            print(f'  Informe: {output.relative_to(ROOT)} | documentos únicos: {len(documents)}', flush=True)
    report = ROOT / 'results/lab10/resumen_revision_unanswerable.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({'status':'PENDIENTE_REVISION_MANUAL', 'questions':summary, 'elapsed_seconds':round(time.perf_counter()-start,3)}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('\nESTADO: 5 INFORMES GENERADOS | revisión manual pendiente')
    print(f'Tiempo: {time.perf_counter()-start:.3f}s')
    print(f'Resumen: {report.relative_to(ROOT)}')


if __name__ == '__main__':
    main()

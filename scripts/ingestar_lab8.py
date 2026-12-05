#!/usr/bin/env python3
"""BDA Lab 8 sección 3: ingesta reproducible, reanudable e idempotente.

Usa el esquema EXACTO de sql/schema.sql de la sección 2 (BDA Wikipedia).
El modo sample y full usan el MISMO código y el MISMO corpus preparado.
Por diseño nunca reescribe embeddings ni documentos previamente ingeridos.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
from typing import Any

MODEL_NAME = 'intfloat/multilingual-e5-base'
STRATEGY_ID = 'fixed_256_no_overlap_e5_v1'
PASSAGE_PREFIX = 'passage: '
BUDGET = 256
DIMENSION = 768
VALID_LANGS = {'es', 'en'}


def hash_normalized(text: str) -> str:
    normalized = unicodedata.normalize('NFC', text).casefold()
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(2 ** 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_documents(path: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    ids = set()
    with path.open('r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                ident = doc['document_id']
                txt = doc['text']
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f'JSONL incorrecto en línea {lineno}: {exc}') from exc
            if ident in ids:
                raise ValueError(f'ID duplicado en corpus: {ident}')
            if not isinstance(txt, str) or not txt.strip():
                raise ValueError(f'Texto vacío de {ident}')
            if doc.get('language') not in VALID_LANGS:
                raise ValueError(f'Idioma inválido de {ident}')
            if hash_normalized(txt) != doc.get('text_sha256'):
                raise ValueError(f'SHA256 normalizado inconsistente en {ident}. ¡No ingerir!')
            ids.add(ident)
            docs.append(doc)
    if not docs:
        raise ValueError('Corpus vacío')
    return docs


def balanced_sample(docs: list[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Asignación proporcional mediante restos mayores en idioma x materia.

    Selección determinista: ordenar por SHA256 de semilla+ID, independiente
    del orden del fichero; no depende de random.sample en plataformas distintas.
    """
    if size < 1:
        raise ValueError('--sample-size debe ser >=1')
    if size >= len(docs):
        return sorted(docs, key=lambda d: d['document_id'])
    grouped = defaultdict(list)
    for d in docs:
        grouped[(d['language'], d['topic'])].append(d)
    exact = {key: size * len(rows) / len(docs) for key, rows in grouped.items()}
    quotas = {key: math.floor(val) for key, val in exact.items()}
    remaining = size - sum(quotas.values())
    for key in sorted(grouped, key=lambda x: (-exact[x] + quotas[x], x))[:remaining]:
        quotas[key] += 1
    chosen = []
    for key in sorted(grouped):
        rows = sorted(grouped[key], key=lambda d: hashlib.sha256(
            f'{seed}|{d["document_id"]}'.encode('utf-8')).hexdigest())
        chosen.extend(rows[:quotas[key]])
    assert len(chosen) == size
    return sorted(chosen, key=lambda d: d['document_id'])


def quantiles(vals: list[int | float]) -> dict[str, float | int | None]:
    if not vals:
        return {'min': None, 'mean': None, 'median': None, 'p95': None, 'max': None}
    values = sorted(vals)
    # percentil 95 con interpolación lineal (estilo numpy)
    k = (len(values) - 1) * 0.95
    lo = int(k)
    hi = math.ceil(k)
    p95 = float(values[lo] + (values[hi] - values[lo]) * (k - lo))
    return {'min': values[0], 'mean': round(statistics.mean(values), 3),
            'median': statistics.median(values), 'p95': round(p95, 3),
            'max': values[-1]}


def exact_token_count(tokenizer: Any, chunk_text: str, prefix: str = PASSAGE_PREFIX) -> int:
    # Se cuenta EXACTAMENTE lo que se envía a encode(): prefijo + texto + especiales.
    return len(tokenizer(prefix + chunk_text, add_special_tokens=True,
                         truncation=False, verbose=False)['input_ids'])


def fixed_chunk_original_text(text: str, tokenizer: Any, budget: int = BUDGET,
                              prefix: str = PASSAGE_PREFIX) -> list[tuple[str, int]]:
    """Chunks contiguos del texto ORIGINAL, no de texto reconstruido con decode().

    Usa los offsets del tokenizador rápido para proponer cortes de ~252 tokens,
    y RE-tokeniza cada fragmento con prefijo+especiales. Ajusta el corte cuando
    cambia la tokenización en el límite. Asegura exactitud, sin solape ni pérdida.
    Un chunk interior puede quedar en 255 (corte indivisible del tokenizador);
    se informa de ello en la auditoría. En ningún caso excede el presupuesto.
    """
    if not text or not text.strip():
        raise ValueError('Documento sin texto')
    if not getattr(tokenizer, 'is_fast', False):
        raise RuntimeError('Se necesita un tokenizador Hugging Face FAST con offset_mapping')
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=False, verbose=False)
    offsets = enc['offset_mapping']
    if not offsets:
        raise ValueError('Documento no produce tokens')
    edges = sorted(set([0, len(text)] + [int(start) for start, _ in offsets if 0 < start < len(text)]))
    overhead = exact_token_count(tokenizer, '', prefix)
    if overhead >= budget:
        raise ValueError('El prefijo+tokens especiales ocupan el chunk entero')
    target_body = budget - overhead

    result: list[tuple[str, int]] = []
    start = 0
    while start < len(text):
        idx = bisect_right(edges, start) - 1
        guess_idx = min(idx + max(1, target_body), len(edges) - 1)
        end = edges[guess_idx]
        if end <= start:
            raise ValueError('No se pudo avanzar en el documento')
        count = exact_token_count(tokenizer, text[start:end], prefix)

        # Al re-tokenizar, las palabras en los bordes pueden añadir tokens.
        while count > budget and guess_idx > idx + 1:
            guess_idx -= 1
            end = edges[guess_idx]
            count = exact_token_count(tokenizer, text[start:end], prefix)
        if count > budget:
            # Casos anómalos (p. ej. token desconocido muy largo), buscar corte
            # por caracteres, sin descartar ni reordenar texto.
            for char_end in range(start + 1, end + 1):
                candidate = exact_token_count(tokenizer, text[start:char_end], prefix)
                if candidate <= budget:
                    end, count = char_end, candidate
                else:
                    break
            if count > budget:
                raise ValueError(f'Ni siquiera se puede formar un chunk bajo el límite en {start}')

        # Intentar completar el chunk con límites de token posteriores.
        while end < len(text):
            next_idx = bisect_right(edges, end)
            if next_idx >= len(edges):
                break
            next_end = edges[next_idx]
            next_count = exact_token_count(tokenizer, text[start:next_end], prefix)
            if next_count > budget:
                # Puede caber parte de un token siguiente; avanzar hasta 256 si es posible.
                if count < budget:
                    # Normalmente hay unos pocos caracteres entre bordes de tokens.
                    for char_end in range(end + 1, min(next_end, end + 64) + 1):
                        char_count = exact_token_count(tokenizer, text[start:char_end], prefix)
                        if char_count <= budget:
                            end, count = char_end, char_count
                            if count == budget:
                                break
                    # No seguir explorando a través del token que desbordó.
                break
            end, count = next_end, next_count
            if count == budget:
                break

        chunk_text = text[start:end]
        if not chunk_text.strip():
            raise ValueError(f'Chunk vacío o solo espacios en offset {start}')
        if not (1 <= count <= budget):
            raise AssertionError('Presupuesto de tokens incumplido')
        result.append((chunk_text, count))
        start = end
    if ''.join(chunk for chunk, _ in result) != text:
        raise AssertionError('Pérdida o duplicación de caracteres en el chunking')
    return result



def repaired_fixed_chunks(text: str, tokenizer: Any,
                          budget: int = BUDGET, prefix: str = PASSAGE_PREFIX
                          ) -> tuple[list[tuple[str, int]], bool]:
    """Mantiene el corte original cuando ya cumple el baseline.

    Solo ante un chunk interior de 255 (o similar), busca cortes alternativos
    cercanos entre chunks adyacentes. Cada fragmento resultante se retokeniza
    con prefijo y especiales. No añade, suprime ni solapa ningún carácter.
    Si no encuentra una solución EXACTA, aborta sin insertar el documento.
    """
    parts = fixed_chunk_original_text(text, tokenizer, budget, prefix)
    if all(n == budget for _, n in parts[:-1]):
        return parts, False

    changed = False
    rounds = 0
    while True:
        bad = next((i for i, (_, n) in enumerate(parts[:-1]) if n != budget), None)
        if bad is None:
            break
        rounds += 1
        if rounds > 30:
            raise RuntimeError('No converge la corrección de límites')

        bounds = [0]
        for chunk, _ in parts:
            bounds.append(bounds[-1] + len(chunk))
        if bounds[-1] != len(text):
            raise AssertionError('Offsets incongruentes en reparación')

        # Ventanas pequeñas primero, para no alterar innecesariamente los
        # demás límites; expandir de forma acotada si hace falta.
        windows = []
        for before, after in ((1,1),(1,2),(2,2),(2,3),(3,3),(3,5)):
            a = max(0, bad - before)
            b = min(len(parts), bad + after + 1)
            if b - a >= 2 and (a,b) not in windows:
                windows.append((a,b))
        repaired = None
        repair_span = None
        for a,b in windows:
            for radius in (48, 128, 320):
                replacement = _search_exact_partition(
                    text, tokenizer, bounds, a, b, radius, budget, prefix
                )
                if replacement is not None:
                    trial = parts[:a] + replacement + parts[b:]
                    # No aceptar una solución que no solucione el problema
                    # original o que introduzca otro chunk interior corto
                    # en la ventana (el último global puede ser más corto).
                    if (trial[bad][1] == budget and
                        all(n == budget for _, n in trial[a:min(b,len(trial)-1)])):
                        repaired = trial
                        repair_span = (a,b)
                        break
            if repaired is not None:
                break
        if repaired is None:
            # Reparación ampliada (solo para casos excepcionales). La búsqueda
            # por haz puede cambiar fronteras más lejanas que la reparación
            # local, pero mantiene intactos TODOS los caracteres del texto.
            extended, diagnostics = _global_strict_partition(text, tokenizer,
                                                               budget, prefix)
            if extended is not None:
                return extended, True
            raise RuntimeError(
                f'No se encontró partición exacta para chunk interior {bad}. '
                f'Diagnóstico global: {diagnostics}. No modificar la BD.'
            )
        parts = repaired
        changed = True
        if ''.join(chunk for chunk, _ in parts) != text:
            raise AssertionError(f'Pérdida de texto tras reparar {repair_span}')

    if ''.join(chunk for chunk, _ in parts) != text:
        raise AssertionError('Se ha perdido o duplicado texto')
    if not all(n == budget for _,n in parts[:-1]):
        raise AssertionError('Hay chunks interiores cortos tras reparar')
    if not all(0 < n <= budget and n == exact_token_count(tokenizer, t, prefix)
               for t,n in parts):
        raise AssertionError('Tokens declarados no coinciden con la retokenización')
    return parts, changed


def _search_exact_partition(text: str, tokenizer: Any, bounds: list[int],
                            a: int, b: int, radius: int,
                            budget: int, prefix: str
                            ) -> list[tuple[str,int]] | None:
    """Redistribución local, manteniendo fijos los extremos [a,b].

    Las fronteras se buscan por caracteres *del texto original*; se exige
    256 tokens reales a todo fragmento que NO sea el último del documento.
    El DFS con memoización permite mover dos o más fronteras conjuntamente.
    """
    start_fixed, end_fixed = bounds[a], bounds[b]
    total_parts = b - a
    @lru_cache(maxsize=40000)
    def tokens(left: int, right: int) -> int:
        return exact_token_count(tokenizer, text[left:right], prefix)

    @lru_cache(maxsize=10000)
    def solve(j: int, left: int) -> tuple[tuple[int,int], ...] | None:
        # j: índice local de la próxima parte
        last = j == total_parts - 1
        global_last = b == len(bounds) - 1
        if last:
            n = tokens(left, end_fixed)
            if 0 < n <= budget and (global_last or n == budget) and text[left:end_fixed].strip():
                return ((end_fixed,n),)
            return None

        expected_end = bounds[a+j+1]
        lo = max(left + 1, expected_end - radius)
        hi = min(end_fixed - (total_parts - j - 1), expected_end + radius)
        if lo > hi:
            return None
        possible = []
        for right in range(lo, hi + 1):
            if text[left:right].strip() and tokens(left,right) == budget:
                # Preferir las fronteras originales; ante empate, caracteres
                # de separación y no cortes dentro de una palabra.
                at_break = (right == len(text) or text[right:right+1].isspace()
                            or text[right-1:right].isspace())
                possible.append((abs(right-expected_end), not at_break, right))
        possible.sort()
        # Como el radio es pequeño, es suficiente explorar las fronteras
        # cercanas en primer lugar. No limitar a una sola: habrá empates.
        for _, _, right in possible[:32]:
            continuation = solve(j+1,right)
            if continuation is not None:
                return ((right,budget),) + continuation
        return None

    solution = solve(0,start_fixed)
    if solution is None:
        return None
    rebuilt = []
    left = start_fixed
    for end, tok_count in solution:
        rebuilt.append((text[left:end], tok_count))
        left = end
    assert left == end_fixed
    return rebuilt



def _global_strict_partition(text: str, tokenizer: Any,
                             budget: int = BUDGET, prefix: str = PASSAGE_PREFIX
                             ) -> tuple[list[tuple[str,int]] | None, str]:
    """Búsqueda excepcional de límites fijos exactos sobre texto ORIGINAL.

    No se llama en documentos válidos. Explora varios cortes posibles en los
    bordes de los tokens y hace backtracking acotado (beam search), permitiendo
    desplazamientos que exceden el radio de 320 caracteres del buscador local.

    En cualquier solución: cada chunk interior tiene 256 tokens reales,
    el último <=256, y concatenación exactamente igual al documento.
    En caso de no hallar solución, se informa en vez de falsear el baseline.
    """
    overhead = exact_token_count(tokenizer, '', prefix)
    desired = budget - overhead
    if desired < 1:
        return None, 'el prefijo ocupa todo el presupuesto'

    # Cache de tokenización de ventanas; evita usar el codificador de embeddings.
    @lru_cache(maxsize=40000)
    def count(left: int, right: int) -> int:
        return exact_token_count(tokenizer, text[left:right], prefix)

    @lru_cache(maxsize=6000)
    def next_bounds(start: int) -> tuple[int, ...]:
        remaining = text[start:]
        # Leemos solo ~300 tokens: suficiente para proponer el siguiente corte.
        encoded = tokenizer(remaining, add_special_tokens=False,
                            truncation=True, max_length=max(300,desired+36),
                            return_offsets_mapping=True, verbose=False)
        offsets = encoded['offset_mapping']
        if len(offsets) < desired - 18:
            return ()
        lo_ix=max(0,desired-22)
        hi_ix=min(len(offsets),desired+23)
        candidates=set()
        for ix in range(lo_ix,hi_ix):
            begin,end=offsets[ix]
            for k in (begin,end):
                for shift in (-12,-8,-4,-2,-1,0,1,2,4,8,12):
                    e=start+int(k)+shift
                    if start < e < len(text):
                        candidates.add(e)
        # Filtro estricto. Evita un chunk de solo espacios.
        exact=[e for e in sorted(candidates)
               if text[start:e].strip() and count(start,e)==budget]
        if not exact:
            return ()
        center=start+int(offsets[min(desired-1,len(offsets)-1)][1])
        # Diversidad: cortes próximos, bordes de palabras y extremos del plateau.
        ranked=sorted(exact,key=lambda e:(
            0 if text[e-1:e].isspace() or text[e:e+1].isspace() else 1,
            abs(e-center), e))
        chosen=[]
        for e in (min(exact),max(exact),*ranked[:24]):
            if e not in chosen:
                chosen.append(e)
        return tuple(chosen[:24])

    # Un límite de recursos evita bloquear el preflight indefinidamente.
    # Si el algoritmo no encuentra solución, devuelve diagnóstico.
    last_reason='sin alternativas exactas'
    for beam_width in (12,36):
        states=[(0.0,0,())]  # (coste, offset de texto, límites)
        max_steps=max(2, len(text)//max(1,desired//4)+10)
        for step in range(max_steps):
            solved=[]
            pending=[]
            for score,start,bounds in states:
                n_remaining=count(start,len(text))
                if 0 < n_remaining <= budget and text[start:].strip():
                    pieces=[]
                    prev=0
                    for end in bounds:
                        pieces.append((text[prev:end],budget))
                        prev=end
                    pieces.append((text[start:],n_remaining))
                    if (''.join(t for t,_ in pieces)==text and
                        all(n==budget for _,n in pieces[:-1]) and
                        all(0<n<=budget for _,n in pieces)):
                        solved.append((score,pieces))
                    continue
                if start >= len(text) or not text[start:].strip():
                    continue
                ends=next_bounds(start)
                if not ends:
                    last_reason=f'sin corte de {budget} tokens desde offset {start} (paso {step})'
                for end in ends:
                    # penalizar los cortes en mitad de una palabra; nunca
                    # rechazar esas opciones por ser necesarias a veces.
                    inside_word=(text[end-1:end].isalnum() and text[end:end+1].isalnum())
                    penalty=2.0 if inside_word else 0.0
                    pending.append((score+penalty+0.001*abs(end-start-1000),
                                    end,bounds+(end,)))
            if solved:
                solved.sort(key=lambda x:x[0])
                return solved[0][1],f'beam={beam_width}; pasos={step}'
            if not pending:
                break
            pending.sort(key=lambda x:(x[0],x[1]))
            distinct=set()
            states=[]
            for st in pending:
                if st[1] not in distinct:
                    states.append(st)
                    distinct.add(st[1])
                    if len(states)>=beam_width:
                        break
    return None,last_reason

def run_chunking_preflight(chosen: list[dict[str,Any]], out: Path,
                           progress_every: int, sha256: str) -> int:
    """Auditoría de TODO el corpus, sin BD y sin generar embeddings."""
    from sentence_transformers import SentenceTransformer
    from collections import Counter
    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer
    if not getattr(tokenizer, 'is_fast', False):
        raise RuntimeError('Se requiere tokenizador rápido con offsets')
    metrics = Counter()
    failures: list[dict[str, str]] = []
    for i, d in enumerate(chosen,1):
        try:
            parts, repaired = repaired_fixed_chunks(d['text'], tokenizer)
            metrics['documents_valid'] += 1
            metrics['chunks_valid'] += len(parts)
            metrics['documents_repaired'] += int(repaired)
            metrics[f'documents_{d["language"]}'] += 1
            metrics[f'chunks_{d["language"]}'] += len(parts)
        except Exception as exc:
            failures.append({'document_id':d['document_id'], 'error':str(exc)})
        if progress_every and i % progress_every == 0:
            print(f'PREFLIGHT {i}/{len(chosen)} | válidos={metrics["documents_valid"]}, '
                  f'reparados={metrics["documents_repaired"]}, errores={len(failures)}',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    report = {
        'status':'OK' if not failures else 'ERROR',
        'mode':'preflight', 'input_sha256':sha256,
        'documents_selected':len(chosen), 'metrics':dict(metrics),
        'failures':failures, 'seconds_total':round(time.perf_counter()-t0,3),
        'note':'Sin acceso a PostgreSQL y sin computar embeddings; '
               'se ha comprobado el texto reconstruido y cada token real.'
    }
    outfile=out/'preflight_chunking_full.json'
    outfile.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('PREFLIGHT:',report['status'], '| docs:',metrics['documents_valid'],
          '| chunks:',metrics['chunks_valid'], '| reparados:',metrics['documents_repaired'],
          '| errores:',len(failures),'\nInforme:',outfile,flush=True)
    if failures:
        for x in failures[:10]:
            print('ERROR:',x['document_id'],x['error'][:180],flush=True)
    return 0 if not failures else 2

def embed_vectors(model: Any, texts: list[str], batch_size: int) -> list[str]:
    import numpy as np
    passages = [PASSAGE_PREFIX + t for t in texts]
    matrix = model.encode(passages, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False,
                          batch_size=batch_size)
    if matrix.ndim != 2 or matrix.shape != (len(passages), DIMENSION):
        raise AssertionError(f'Forma de embeddings inesperada: {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise AssertionError('Embedding no finito')
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3):
        raise AssertionError('Embedding no normalizado')
    return ['[' + ','.join(format(float(x), '.9g') for x in row) + ']' for row in matrix]


def to_text_array(value: Any) -> list[str]:
    if value is None or value == '':
        return []
    if isinstance(value, list):
        return [str(x) for x in value if x is not None and str(x).strip()]
    if isinstance(value, str):
        return [value]
    raise ValueError(f'Tipo de arreglo inválido: {type(value)}')


def document_params(d: dict[str, Any], Jsonb: Any) -> tuple[Any, ...]:
    known = {'document_id','source_document_id','page_id','revision_id','revision_timestamp',
             'retrieved_at_utc','url','title','language','topic','source_category',
             'source_categories','wikidata_id','source_type','license','part_index',
             'part_count','word_count','text','text_sha256','source_clean_text_sha256',
             'metadata_validation_status','entity_type','country','citizenship','birth_year'}
    # Guardar solamente metadatos originales extra; no duplicar el texto en JSONB.
    extra = {k:v for k,v in d.items() if k not in known and k not in
             {'words','letters_ratio','formula_line_ratio','chunk_count_baseline',
              'parent_document_id'}}
    return (
        d['document_id'], d.get('source_document_id') or d['document_id'],
        int(d['page_id']), int(d['revision_id']), d.get('revision_timestamp'),
        d.get('retrieved_at_utc'), d['url'], d['title'], d['language'],
        d['topic'], str(d['source_category']), to_text_array(d.get('source_categories')),
        d.get('wikidata_id'), d.get('source_type'), d.get('license'),
        int(d.get('part_index',1)), int(d.get('part_count',1)), int(d['word_count']),
        d['text'], d['text_sha256'], d['source_clean_text_sha256'],
        d.get('metadata_validation_status') or 'pendiente_enriquecimiento',
        d.get('entity_type'), d.get('country'),
        None if d.get('citizenship') is None else to_text_array(d['citizenship']),
        d.get('birth_year'), Jsonb(extra),
    )


INSERT_DOC = '''
INSERT INTO documents (
 document_id, source_document_id, source_page_id, source_revision_id,
 revision_timestamp, retrieved_at_utc, source_url, title, language, topic,
 source_category, source_categories, wikidata_id, source_type, license_note,
 part_index, part_count, word_count, clean_text, text_sha256,
 source_clean_text_sha256, metadata_validation_status, entity_type,
 country, citizenship, birth_year, extra_metadata
) VALUES (''' + ','.join(['%s'] * 27) + ''') ON CONFLICT (document_id) DO NOTHING'''

INSERT_CHUNK = '''
INSERT INTO chunks
  (document_id, strategy_id, chunk_index, language, chunk_text,
   input_token_count, embedding)
VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
ON CONFLICT (document_id, strategy_id, chunk_index) DO NOTHING'''


def verify_schema(conn: Any) -> None:
    model = conn.execute('''SELECT embedding_dimension, max_seq_length,
      query_prefix, passage_prefix FROM embedding_models WHERE model_name=%s''',
      (MODEL_NAME,)).fetchone()
    if model != (768, 512, 'query: ', 'passage: '):
        raise RuntimeError(f'Configuración de embedding_models inesperada: {model}')
    strategy = conn.execute('''SELECT strategy_kind, chunk_size_tokens, overlap_tokens,
      model_name, tokenizer_name FROM chunking_strategies WHERE strategy_id=%s''',
      (STRATEGY_ID,)).fetchone()
    if strategy != ('fixed_tokens', 256, 0, MODEL_NAME, MODEL_NAME):
        raise RuntimeError(f'Configuración de chunking_strategies inesperada: {strategy}')


def db_rows_for_selection(conn: Any, ids: list[str]) -> list[tuple[Any, ...]]:
    return conn.execute('''SELECT c.language, c.document_id, c.chunk_index,
      c.input_token_count FROM chunks c
      WHERE c.strategy_id=%s AND c.document_id = ANY(%s)
      ORDER BY c.document_id,c.chunk_index''', (STRATEGY_ID, ids)).fetchall()


def postgres_size(conn: Any) -> dict[str, int]:
    row = conn.execute('''SELECT
      pg_relation_size('public.documents'::regclass),
      pg_total_relation_size('public.documents'::regclass),
      pg_relation_size('public.chunks'::regclass),
      pg_total_relation_size('public.chunks'::regclass),
      pg_database_size(current_database())''').fetchone()
    return dict(zip(('documents_heap_bytes','documents_total_bytes',
                     'chunks_heap_bytes','chunks_total_bytes','database_bytes'), row))


def derive_report(conn: Any, chosen: list[dict[str, Any]], counters: Counter,
                  duration: dict[str, float], mode: str, run_id: int,
                  input_sha: str, started: str, sample_size: int | None) -> dict[str, Any]:
    ids = [d['document_id'] for d in chosen]
    rows = db_rows_for_selection(conn, ids)
    per_doc = defaultdict(list)
    per_lang = defaultdict(list)
    wrong_order = []
    for lang, ident, idx, ntok in rows:
        per_doc[ident].append((idx, ntok))
        per_lang[lang].append(ntok)
    for doc in chosen:
        parts = per_doc.get(doc['document_id'], [])
        if not parts or [i for i,_ in parts] != list(range(len(parts))):
            wrong_order.append(doc['document_id'])
    if wrong_order:
        raise RuntimeError(f'Documentos con chunks incompletos/no contiguos: {wrong_order[:10]}')
    by_lang = {}
    for lang in ('es','en'):
        doc_ids = [d['document_id'] for d in chosen if d['language']==lang]
        counts = [len(per_doc[i]) for i in doc_ids]
        lens = per_lang[lang]
        undersized = sum(1 for i in doc_ids for _,tok in per_doc[i][:-1] if tok < BUDGET)
        by_lang[lang] = {
            'documents':len(doc_ids),'chunks':len(lens),
            'avg_chunks_per_document':round(statistics.mean(counts),3) if counts else 0,
            'chunks_per_document_distribution':quantiles(counts),
            'input_tokens_distribution':quantiles(lens),
            'nonfinal_chunks_under_256':undersized,
            'num_chunks_at_256':sum(tok==BUDGET for tok in lens),
        }
    total = len(rows)
    expected_bytes = total * (4 * DIMENSION + 8)
    return {
        'status':'OK', 'run_id':run_id, 'started_at_utc':started,
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),
        'mode':mode,'seed_and_size':sample_size,
        'input_sha256':input_sha,'model':MODEL_NAME,'strategy':STRATEGY_ID,
        'documents_selected':len(chosen),'chunks_in_selection':total,
        'documents_inserted_this_run':counters['documents_inserted'],
        'documents_skipped_this_run':counters['documents_skipped'],
        'chunks_inserted_this_run':counters['chunks_inserted'],
        'chunks_skipped_this_run':counters['chunks_skipped'],
        'seconds':{k:round(v,4) for k,v in duration.items()},
        'chunks_per_second_new':round(counters['chunks_inserted']/duration['total'],3) if duration['total'] else 0,
        'chunks_per_second_all_selected':round(total/duration['total'],3) if duration['total'] else 0,
        'by_language':by_lang,
        'embeddings_estimate_bytes':expected_bytes,
        'postgres_relation_sizes_bytes':postgres_size(conn),
        'notes':['Los tiempos incluyen carga del modelo, lecturas, chunking, embeddings y DB.',
                 'El conteo previo de 51.251 chunks es estimado por cortes de IDs;'
                 'aquí se retokeniza cada chunk real (el total puede variar).',
                 'Solo se leen los documentos del modo indicado, incluso si DB ya contiene otros.']
    }


def main() -> int:
    p = argparse.ArgumentParser(description='Lab8: ingesta E5 baseline idempotente y mediciones')
    p.add_argument('--corpus', type=Path, default=Path('data/lab8/preparacion_v2/documentos_lab8.jsonl'))
    p.add_argument('--mode', choices=('sample','full','preflight'), default='sample')
    p.add_argument('--sample-size', type=int, default=240)
    p.add_argument('--only-document', type=str, default=None,
                   help='Solo para --mode preflight: auditar un único document_id')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--out', type=Path, default=Path('results/lab8/ingesta'))
    p.add_argument('--progress-every', type=int, default=10)
    args = p.parse_args()
    if args.batch_size <= 0:
        p.error('--batch-size debe ser positivo')
    if args.only_document and args.mode != 'preflight':
        p.error('--only-document solo se admite con --mode preflight')
    if args.mode == 'full':
        print('AVISO: ingesta completa. Asegúrate de haber VALIDADO y CONGELADO la limpieza del corpus.')

    try:
        import psycopg
        from psycopg.types.json import Jsonb
    except ImportError:
        raise SystemExit('Falta psycopg3: python -m pip install "psycopg[binary]"')

    t0 = time.perf_counter()
    timing = defaultdict(float)
    docs = load_documents(args.corpus)
    source_sha = sha256_file(args.corpus)
    chosen = balanced_sample(docs, args.sample_size, args.seed) if args.mode == 'sample' else sorted(docs, key=lambda d:d['document_id'])
    if args.only_document:
        chosen = [d for d in chosen if d['document_id']==args.only_document]
        if not chosen:
            raise ValueError(f'No existe --only-document={args.only_document} en el corpus')
    groups = Counter(d['language'] for d in chosen)
    print(f'Modo: {args.mode} | documentos seleccionados: {len(chosen)} | idiomas: {dict(groups)}')
    print('Corpus SHA256:', source_sha)
    if args.mode == 'sample':
        print('NOTA: muestra proporcional construida desde TODO el corpus (no usar la antigua muestra 40/40).')

    os.makedirs(args.out, exist_ok=True)
    if args.mode == 'preflight':
        return run_chunking_preflight(chosen, args.out, max(1,args.progress_every), source_sha)
    counters = Counter()
    model = None
    started = datetime.now(timezone.utc).isoformat()
    # Host/puerto/base/usuario/contraseña se leen de PGHOST, PGPORT, PGDATABASE,
    # PGUSER y PGPASSWORD; nunca se incorporan al código ni al informe.
    conn = psycopg.connect(autocommit=True, connect_timeout=15)
    run_id = None
    try:
        tick = time.perf_counter()
        verify_schema(conn)
        run_id = conn.execute('''INSERT INTO ingestion_runs
           (corpus_sha256, strategy_id, notes) VALUES (%s,%s,%s) RETURNING run_id''',
           (source_sha, STRATEGY_ID, json.dumps({'mode':args.mode,
               'sample_size':args.sample_size if args.mode=='sample' else None,
               'seed':args.seed}, ensure_ascii=False))).fetchone()[0]
        timing['database'] += time.perf_counter() - tick

        for seq, d in enumerate(chosen,1):
            ident = d['document_id']
            tick = time.perf_counter()
            existing = conn.execute('SELECT text_sha256 FROM documents WHERE document_id=%s', (ident,)).fetchone()
            if existing and existing[0].strip() != d['text_sha256']:
                raise RuntimeError(f'Corpus cambiado para {ident}; hash existente no coincide. No sobrescribir.')
            prior = conn.execute('''SELECT COUNT(*), MIN(chunk_index), MAX(chunk_index)
              FROM chunks WHERE document_id=%s AND strategy_id=%s''', (ident, STRATEGY_ID)).fetchone()
            timing['database'] += time.perf_counter() - tick
            n_prior, low, high = prior
            if n_prior:
                if low != 0 or high != n_prior - 1:
                    raise RuntimeError(f'Chunks parciales/no contiguos en {ident}: {prior}')
                counters['documents_skipped'] += 1
                counters['chunks_skipped'] += n_prior
                if args.progress_every and seq % args.progress_every == 0:
                    print(f'{seq}/{len(chosen)} | nuevos docs={counters["documents_inserted"]}, chunks={counters["chunks_inserted"]}, omitidos={counters["documents_skipped"]}')
                continue
            # Cargar modelo SOLO si hay embeddings nuevos: segunda ejecución es barata.
            if model is None:
                started_load = time.perf_counter()
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:
                    raise SystemExit(f'Instala sentence-transformers: {exc}')
                model = SentenceTransformer(MODEL_NAME)
                dim = model.get_embedding_dimension() if hasattr(model,'get_embedding_dimension') else model.get_sentence_embedding_dimension()
                max_len = getattr(model,'max_seq_length',None)
                if int(dim) != DIMENSION or int(max_len) != 512:
                    raise RuntimeError(f'Modelo no coincide con schema.sql: dimensión={dim}, max_len={max_len}')
                if not getattr(model.tokenizer,'is_fast',False):
                    raise RuntimeError('Tokenizador E5 no es FAST, no admite offsets de texto')
                timing['model_load'] += time.perf_counter() - started_load
            tick = time.perf_counter()
            parts, repaired = repaired_fixed_chunks(d['text'], model.tokenizer)
            if repaired:
                print(f'Chunking: fronteras corregidas en {ident}; texto intacto y tokens reales=256',flush=True)
            incomplete = [(i, n) for i, (_, n) in enumerate(parts[:-1]) if n != BUDGET]
            if incomplete:
                raise RuntimeError(
                    f'El baseline exige que solo el último chunk sea corto: {ident}; '
                    f'chunks interiores no llenos (índice,tokens)={incomplete[:8]}. '
                    'No se ingiere este documento hasta corregir el corte.'
                )
            timing['chunking'] += time.perf_counter() - tick
            tick = time.perf_counter()
            vectors = embed_vectors(model, [t for t,_ in parts], args.batch_size)
            timing['embedding'] += time.perf_counter() - tick
            if len(vectors) != len(parts):
                raise AssertionError('Número de embeddings incorrecto')

            tick = time.perf_counter()
            # UNA transacción por documento: inserción de documento y TODOS sus chunks.
            with conn.transaction():
                cur = conn.execute(INSERT_DOC, document_params(d, Jsonb))
                counters['documents_inserted'] += cur.rowcount
                # Caso no usual: existente sin chunks -> solo insertamos chunks.
                for ix, ((chunk_text, tok_count), vector_literal) in enumerate(zip(parts,vectors)):
                    cur = conn.execute(INSERT_CHUNK, (ident, STRATEGY_ID, ix,
                          d['language'], chunk_text, tok_count, vector_literal))
                    counters['chunks_inserted'] += cur.rowcount
            timing['database'] += time.perf_counter()-tick
            if args.progress_every and seq % args.progress_every == 0:
                print(f'{seq}/{len(chosen)} | nuevos docs={counters["documents_inserted"]}, chunks={counters["chunks_inserted"]}, omitidos={counters["documents_skipped"]}')

        # Registrar tiempo hasta finalización del procesamiento, ANTES del informe.
        timing['total'] = time.perf_counter() - t0
        tick = time.perf_counter()
        report = derive_report(conn, chosen, counters, timing, args.mode, run_id,
                               source_sha, started, args.sample_size if args.mode=='sample' else None)
        timing['database'] += time.perf_counter()-tick
        report['seconds']['database'] = round(timing['database'],4)
        # Un update final independiente; no altera el corpus ni los embeddings.
        conn.execute('''UPDATE ingestion_runs SET finished_at=clock_timestamp(), status='succeeded',
          documents_seen=%s, documents_inserted=%s, chunks_seen=%s,
          chunks_inserted=%s, chunks_skipped=%s, seconds_chunking=%s,
          seconds_embedding=%s, seconds_database=%s, seconds_total=%s
          WHERE run_id=%s''', (
            len(chosen),counters['documents_inserted'],report['chunks_in_selection'],
            counters['chunks_inserted'],counters['chunks_skipped'],
            timing['chunking'], timing['embedding'],timing['database'],timing['total'],run_id
          ))
        outfile = args.out / f'ingesta_{args.mode}_run_{run_id}.json'
        outfile.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('ESTADO: OK | run_id:',run_id)
        print('Documentos en selección:', len(chosen), '| chunks:', report['chunks_in_selection'])
        print('Nuevos: documentos=',counters['documents_inserted'],' chunks=',counters['chunks_inserted'])
        print('Omitidos: documentos=',counters['documents_skipped'],' chunks=',counters['chunks_skipped'])
        print('Tiempo total (s):',round(timing['total'],2), '| chunks nuevos/s:',report['chunks_per_second_new'])
        for lang, stats in report['by_language'].items():
            print(f'{lang}: docs={stats["documents"]}, chunks={stats["chunks"]}, tokens={stats["input_tokens_distribution"]}, chunks interiores <256={stats["nonfinal_chunks_under_256"]}')
        print('Informe:',outfile)
        return 0
    except BaseException as exc:
        if run_id is not None:
            try:
                conn.execute('''UPDATE ingestion_runs SET finished_at=clock_timestamp(),status='failed',
                  documents_seen=%s,documents_inserted=%s,chunks_inserted=%s,
                  chunks_skipped=%s,seconds_chunking=%s,seconds_embedding=%s,
                  seconds_database=%s,seconds_total=%s,notes=%s WHERE run_id=%s''',
                  (len(chosen),counters['documents_inserted'],counters['chunks_inserted'],
                   counters['chunks_skipped'],timing['chunking'],timing['embedding'],
                   timing['database'],time.perf_counter()-t0,
                   json.dumps({'error':str(exc),'mode':args.mode},ensure_ascii=False),run_id))
            except Exception as error:
                print('No se pudo actualizar ingestion_runs:',error,file=sys.stderr)
        raise
    finally:
        conn.close()


if __name__ == '__main__':
    sys.exit(main())

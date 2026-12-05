#!/usr/bin/env python3
"""Diagnostico de cortes exactos E5. SOLO LECTURA; no PostgreSQL.

Comprueba en TODOS los limites de caracteres de la zona critica si un
fragmento del texto original retokeniza a exactamente 256 tokens con
'passage: ' y tokens especiales. No corrige ni ingiere documentos.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

MODEL = 'intfloat/multilingual-e5-base'
PREFIX = 'passage: '
BUDGET = 256
DEFAULT_IDS = ('wiki:en:33888515', 'wiki:en:49649202', 'wiki:es:7331999')


def count_tokens(tok, txt: str) -> int:
    return len(tok(PREFIX + txt, add_special_tokens=True,
                   truncation=False, verbose=False)['input_ids'])


def scan_boundary(tok, text: str, offset: int, max_body_tokens: int = 340) -> dict:
    """Examina todos los puntos de corte por caracteres, no solo offsets de tokens.

    La zona termina 96 tokens de cuerpo DESPUES del presupuesto normal;
    esto permite observar saltos de tokenizacion y descartar falsos negativos
    de una busqueda que enumere solo fronteras de tokens.
    """
    if not 0 <= offset < len(text):
        return {'offset': offset, 'error': 'offset fuera del texto'}

    # Unicamente se utiliza la tokenizacion del sufijo para obtener un limite
    # conservador de longitud; TODOS los caracteres hasta ese limite se prueban.
    remainder = text[offset:]
    encoded = tok(remainder, add_special_tokens=False, return_offsets_mapping=True,
                  truncation=True, max_length=max_body_tokens, verbose=False)
    offsets = encoded['offset_mapping']
    if offsets and len(offsets) >= max_body_tokens:
        right = min(len(text), offset + int(offsets[-1][1]) + 128)
    else:
        right = len(text)

    exact = []
    counts = Counter()
    around = []
    previous_n = None
    skips = []
    min_n = None
    max_n = None
    last_lessthan = None
    first_greater = None
    for end in range(offset + 1, right + 1):
        n = count_tokens(tok, text[offset:end])
        min_n = n if min_n is None else min(min_n,n)
        max_n = n if max_n is None else max(max_n,n)
        if n == BUDGET:
            exact.append(end)
        if n <= BUDGET - 1:
            last_lessthan = {'end':end, 'tokens':n}
        if n > BUDGET and first_greater is None:
            first_greater = {'end':end, 'tokens':n}
        if 250 <= n <= 260:
            counts[str(n)] += 1
            if len(around) < 36 and (n in (254,255,256,257,258)):
                around.append({'end':end, 'tokens':n,
                               'context_before':text[max(offset,end-35):end],
                               'context_after':text[end:min(len(text),end+35)]})
        if previous_n is not None and previous_n < 256 and n > 256 and len(skips)<15:
            skips.append({'end':end,'prev_tokens':previous_n,'tokens':n,
                          'before':text[max(offset,end-30):end],
                          'after':text[end:end+30]})
        previous_n = n
    return {
        'offset':offset,'scanned_end':right,
        'positions_scanned':right-offset,
        'min_tokens':min_n,'max_tokens':max_n,
        'exact_256_count':len(exact),
        'first_exact_offsets':exact[:30],
        'last_exact_offsets':exact[-10:],
        'distribution_near_limit':dict(sorted(counts.items())),
        'last_position_under_256':last_lessthan,
        'first_position_over_256':first_greater,
        'jumps_over_256':skips,
        'sample_boundaries':around,
        'interpretation':(
            'Hay fronteras candidatas de 256 tokens desde este offset; '
            'el algoritmo de busqueda anterior podria haberlas descartado.'
            if exact else
            'No existe frontera de 256 tokens EN LA ZONA EXAMINADA desde este offset. '
            'No basta este hallazgo para declarar imposible toda particion global.'
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, default=Path('data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl'))
    p.add_argument('--out', type=Path, default=Path('results/lab8/diagnostico_cortes_v5'))
    args = p.parse_args()

    wanted = set(DEFAULT_IDS)
    docs = {}
    digest = hashlib.sha256()
    with args.corpus.open('rb') as raw:
        for block in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(block)
    with args.corpus.open('r',encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get('document_id') in wanted:
                docs[d['document_id']] = d
    missing = wanted - docs.keys()
    if missing:
        raise SystemExit(f'Faltan documentos en el JSONL: {sorted(missing)}')
    sha = digest.hexdigest()
    print('Corpus SHA256:',sha)
    expected='66aea6c37bcc1349d61d897b157d15e3b7a5da22b08c8bee59dacce248f2616f'
    if sha != expected:
        raise SystemExit('ERROR: SHA256 no coincide con v5 congelado. No analizar corpus distinto.')

    print('Cargando modelo E5 y su mismo tokenizer de ingesta...')
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(MODEL)
    tok=model.tokenizer
    if not tok.is_fast:
        raise RuntimeError('Se requiere tokenizador rapido para el limite de escaneo')

    data={
        'status':'DIAGNOSTICO_SIN_MODIFICACIONES',
        'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'corpus_sha256':sha,
        'model':MODEL,
        'prefix':PREFIX,
        'budget_tokens':BUDGET,
        'notes':['Se prueban TODOS los limites de caracteres de una zona alrededor del primer chunk.',
                 'Sin acceso a PostgreSQL; no se guardan embeddings.',
                 'Un fallo desde offset 2758 no demuestra que otro primer corte no pueda llevar a una solucion.'],
        'documents':{}
    }
    for id_ in DEFAULT_IDS:
        doc=docs[id_]
        text=doc['text']
        offsets=[0]
        if id_=='wiki:en:33888515' and 2758<len(text):
            offsets.append(2758)
        report={
            'title':doc.get('title'),
            'language':doc.get('language'),
            'characters':len(text),
            'whole_document_input_tokens':count_tokens(tok,text),
            'scans':[scan_boundary(tok,text,at) for at in offsets],
        }
        data['documents'][id_]=report
        for s in report['scans']:
            print(f'{id_} | {doc.get("title")} | inicio={s["offset"]} | '
                  f'caracteres_examinados={s["positions_scanned"]} | '
                  f'fronteras_256={s["exact_256_count"]} | '
                  f'saltos_255_a_257={len(s["jumps_over_256"])}')
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'diagnostico_fronteras_e5.json'
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Informe:',path)
    print('ESTADO: DIAGNOSTICO COMPLETADO; no se ha modificado la base de datos.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())

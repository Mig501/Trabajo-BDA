#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Revisor humano reanudable para documentos nuevos de crosslingual o chunking.

Desde la raiz del proyecto:
  python scripts/revisar_juicios_experimento.py --configuration chunking --status
  python scripts/revisar_juicios_experimento.py --configuration chunking --review
  python scripts/revisar_juicios_experimento.py --configuration chunking --append

--review pide al usuario un 0 o 1 y guarda cada respuesta en el directorio
de evidencia de la corrida. --append solo actua cuando todos los documentos
estan juzgados y verifica el prefijo congelado de judgments.csv antes de anadir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/lab10'
RUNS=ROOT/'results/lab12/runs'
CROSS=ROOT/'results/crosslingual'
CHECKS=ROOT/'results/lab12'
J_FIELDS=['query_id','doc_id','relevant']
U_FIELDS=['query_id','doc_id']


def require(condition,message):
    if not condition: raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path,fields):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f,strict=True)
        require(rd.fieldnames==fields,f'{path}: cabecera inesperada {rd.fieldnames}')
        rows=list(rd)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
            f'{path}: fila incompleta')
    return rows


def latest_run(configuration):
    candidates=[]
    for d in RUNS.glob(f'{configuration}_*'):
        cfg=d/'config.txt'; un=d/'unjudged.csv'; review=d/'review_documents.jsonl'
        if not (cfg.is_file() and un.is_file() and review.is_file()): continue
        try: data=json.loads(cfg.read_text(encoding='utf-8-sig'))
        except (ValueError,OSError): continue
        if data.get('configuration')==configuration:
            candidates.append((cfg.stat().st_mtime_ns,d))
    require(candidates,'No encuentro una ejecucion crosslingual con documentos pendientes')
    return max(candidates)[1]


def load_case(run):
    expected=read_csv(run/'unjudged.csv',U_FIELDS)
    pairs=[(r['query_id'],r['doc_id']) for r in expected]
    require(len(pairs)==len(set(pairs)),'unjudged.csv contiene pares duplicados')
    with (run/'review_documents.jsonl').open(encoding='utf-8-sig') as f:
        docs=[json.loads(line) for line in f if line.strip()]
    dmap={}
    for d in docs:
        key=(str(d.get('query_id','')),str(d.get('doc_id','')))
        require(key not in dmap,f'review_documents.jsonl duplicado: {key}')
        require(all(k in d for k in ('query','title','language','document_text')),f'Documento incompleto {key}')
        require(d['language'] in ('es','en') and isinstance(d['document_text'],str) and d['document_text'].strip(),
                f'Texto o idioma invalido para {key}')
        dmap[key]=d
    require(set(pairs)==set(dmap),
            f'unjudged.csv y review_documents.jsonl no coinciden. Pares sin texto: {len(set(pairs)-set(dmap))}, extra: {len(set(dmap)-set(pairs))}')
    return pairs,dmap


def progress_path(run):
    return run/'manual_judgments_progress.csv'


def load_progress(run,pairs):
    path=progress_path(run)
    if not path.exists(): return {}
    rows=read_csv(path,J_FIELDS); results={}
    valid=set(pairs)
    for r in rows:
        key=(r['query_id'],r['doc_id'])
        require(key in valid,f'Juicio fuera de la lista pendiente: {key}')
        require(key not in results,f'Juicio manual duplicado: {key}')
        require(r['relevant'] in ('0','1'),f'Juicio invalido: {key}')
        results[key]=r['relevant']
    return results


def atomic_csv(path,fields,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
            w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def show_status(run,pairs,progress):
    done=len(progress); total=len(pairs)
    print(f'Ejecucion: {run.name}')
    print(f'Pares pendientes: {total} | revisados por ti: {done} | restantes: {total-done}')
    if total:
        seen={key[0] for key in progress}
        print(f'Preguntas con al menos un juicio nuevo: {len(seen)}')
    if total and done==total:
        print('LISTO PARA ANADIR | ejecuta --append cuando termines la revision.')


def review(run,pairs,dmap,progress):
    print(f'Revision humana | {len(pairs)} pares | progreso guardado en cada respuesta.')
    print('Lee la pregunta y el documento completo. Responde 1 si el documento aporta una respuesta, 0 si no.')
    print('Usa s para dejarlo pendiente o q para salir. No se asignaran juicios automaticamente.\n')
    for num,key in enumerate(pairs,1):
        if key in progress: continue
        d=dmap[key]
        print('='*88)
        print(f'Par {num}/{len(pairs)} | pregunta Q{key[0]} | documento {key[1]} | idioma {d["language"]}')
        print(f'Titulo: {d["title"]}')
        print('Pregunta:')
        print(d['query'])
        print('\nDocumento completo:')
        print(d['document_text'])
        while True:
            try: answer=input('\nJuicio manual [1 relevante / 0 no relevante / s saltar / q salir]: ').strip().lower()
            except (EOFError,KeyboardInterrupt):
                print('\nInterrumpido. El progreso anterior esta guardado.')
                return
            if answer=='q':
                print('Revision pausada. Puedes retomarla con --review.')
                return
            if answer=='s':
                print('Se deja pendiente.')
                break
            if answer in ('0','1'):
                progress[key]=answer
                rows=[dict(query_id=q,doc_id=doc,relevant=v)
                      for (q,doc),v in sorted(progress.items(),key=lambda x:(int(x[0][0]),x[0][1]))]
                atomic_csv(progress_path(run),J_FIELDS,rows)
                print(f'Guardado. Llevas {len(progress)}/{len(pairs)}.')
                break
            print('Entrada no valida. Escribe 0, 1, s o q.')


def append_to_golden(run,pairs,progress,configuration):
    require(len(progress)==len(pairs) and set(progress)==set(pairs),
            f'Faltan juicios manuales: {len(pairs)-len(progress)}')
    frozen_path=CHECKS/'frozen_reference.json'
    require(frozen_path.is_file(),'Falta frozen_reference.json del evaluador Lab 12')
    frozen=json.loads(frozen_path.read_text(encoding='utf-8-sig'))
    baseline=ROOT/'results'/configuration
    require(baseline.is_dir(),f'Falta results/{configuration}')
    cfg=json.loads((baseline/'config.txt').read_text(encoding='utf-8-sig'))
    require(cfg.get('configuration')==configuration,f'La carpeta {configuration} tiene otra configuracion')
    require(cfg.get('status')=='PROVISIONAL','La ejecucion no esta marcada provisional')
    require(cfg.get('unjudged_pairs')==len(pairs),'El numero de pares no coincide con esta evaluacion')
    for rel,expected in frozen['baseline_files'].items():
        p=ROOT/'results/baseline'/rel
        require(p.is_file() and digest(p)==expected,f'Archivo baseline modificado: {rel}')
    current_path=DATA/'judgments.csv'
    current=read_csv(current_path,J_FIELDS)
    prior=frozen['judgments']
    require(current[:len(prior)]==prior,'Juicios congelados modificados, eliminados o reordenados')
    current_keys={(r['query_id'],r['doc_id']) for r in current}
    require(len(current_keys)==len(current),'judgments.csv ya contiene pares duplicados')
    require(not (set(pairs)&current_keys),'Hay pares pendientes que ya estan en judgments.csv')
    added=[dict(query_id=q,doc_id=d,relevant=progress[(q,d)])
           for q,d in sorted(pairs,key=lambda x:(int(x[0]),x[1]))]
    require(all(r['relevant'] in ('0','1') for r in added),'Juicio distinto de 0/1')
    # Preparar las lineas CSV antes de abrir el archivo de golden set.
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=J_FIELDS,lineterminator='\n')
    writer.writerows(added)
    payload=buffer.getvalue().encode('utf-8')
    original_hash=digest(current_path)
    with current_path.open('ab') as f:
        if current_path.stat().st_size and not current_path.read_bytes().endswith((b'\n',b'\r')):
            f.write(b'\n')
        f.write(payload);f.flush();os.fsync(f.fileno())
    reread=read_csv(current_path,J_FIELDS)
    require(reread[:len(current)]==current,'La comprobacion posterior detecto cambios en los juicios previos')
    require(reread[len(current):]==added,'Los nuevos juicios no coinciden con el progreso manual')
    require(len(reread)==len(current)+len(added),'Recuento de filas inesperado')
    # Se conserva hash y conteos para el informe. El evaluador ampliara su checkpoint
    # de prefijo tras la siguiente ejecucion, usando estas filas anexadas.
    receipt=dict(run=run.name,judgments_before=len(current),judgments_appended=len(added),
                 judgments_after=len(reread),sha256_before=original_hash,
                 sha256_after=digest(current_path),appended_pairs=added,
                 appended_at_utc=datetime.now(timezone.utc).isoformat())
    receipt_path=run/'append_receipt.json'
    require(not receipt_path.exists(),'Ya existe recibo de anadido. No repetir --append.')
    receipt_path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'ANADIDO OK | {len(added)} juicios al final de judgments.csv')
    print(f'Antes: {len(current)} | Ahora: {len(reread)} | archivo preservado por prefijo')
    print(f'Recibo: {receipt_path}')


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration',choices=('crosslingual','chunking'),default='crosslingual',help='experimento que se esta revisando')
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--review',action='store_true',help='revisar manualmente y guardar progreso')
    action.add_argument('--status',action='store_true',help='mostrar progreso actual')
    action.add_argument('--append',action='store_true',help='anadir todos los juicios completos al final')
    parser.add_argument('--run-dir',type=Path,help='carpeta de evidencia exacta, si quieres fijar la corrida')
    args=parser.parse_args()
    run=args.run_dir.resolve() if args.run_dir else latest_run(args.configuration)
    require(run.is_dir() and run.parent.resolve()==RUNS.resolve(),'Directorio de evidencia no valido')
    pairs,dmap=load_case(run); progress=load_progress(run,pairs)
    if args.status: show_status(run,pairs,progress)
    elif args.review:
        review(run,pairs,dmap,progress);show_status(run,pairs,progress)
    else:
        append_to_golden(run,pairs,progress,args.configuration)


if __name__=='__main__': main()

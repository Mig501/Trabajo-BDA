#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruye el contexto del piloto corregido Lab 9 para revisión manual.
No llama al LLM ni modifica PostgreSQL. No afirma recuperar el contexto histórico
exacto: el informe original no conserva los chunks ni sus hashes.
"""
from pathlib import Path
import json
from datetime import datetime, timezone

from retriever_lab9 import connect, retrieve
from rag_lab9 import build_context

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / 'results/lab9/rag/piloto_preguntas_5_corregido.json'
OUT = ROOT / 'results/lab9/rag/evidencia_piloto_lab9.txt'


def main():
    report = json.loads(IN.read_text(encoding='utf-8-sig'))
    rows = report['results']
    if len(rows) != 5 or {r['question_id'] for r in rows} != {f'P{i:02}' for i in range(1,6)}:
        raise ValueError('Se requieren las cinco preguntas piloto originales.')
    if report['backend'] != 'exact' or report['mode'] != 'hybrid':
        raise ValueError('Este diagnóstico reconstruye el piloto exact/hybrid.')
    lines = ['LAB 9 - REVISIÓN MANUAL DE EVIDENCIA',
             f'Informe de origen: {IN.name}',
             f'Fecha del informe: {report.get("created_utc")}',
             f'Fecha de reconstrucción UTC: {datetime.now(timezone.utc).isoformat()}',
             'Contexto RECONSTRUIDO con retrieve() y build_context().',
             'La igualdad de fuentes no prueba igualdad de todos los chunks históricos.',
             'Configuración del piloto: exact, hybrid, k=10, candidate_k=50, sin filtros,',
             'FTS strict (explícito), RRF por defecto, max_context_chars=14000, per_chunk_chars=2500.', '']
    all_match = True
    with connect() as db:
        for row in rows:
            r = retrieve(db, row['question'], k=10, filters=None, mode='hybrid',
                         vector_backend='exact', candidate_k=50, ef_search=20,
                         iterative_scan='off', fts_policy='strict')
            context, sources, discarded = build_context(r['results'], max_context_chars=14000,
                                                        per_chunk_chars=2500)
            sources_match = sources == row['sources']
            count_match = r['count'] == row['retrieval_count']
            discard_match = discarded == row['n_discarded']
            match = sources_match and count_match and discard_match
            all_match &= match
            cited = row['citations']['cited_document_ids']
            current_cited = [s for s in sources if s['document_id'] in cited]
            lines += ['='*80, row['question_id'], 'PREGUNTA: ' + row['question'],
                      'RESPUESTA GENERADA: ' + row['answer'],
                      'RESPUESTA ESPERADA: ' + row['expected_answer'],
                      'DOCUMENTO GOLD: ' + row['gold_document_id'],
                      'CITAS ORIGINALES: ' + json.dumps(cited, ensure_ascii=False),
                      f'Mismas fuentes y numeración: {sources_match}',
                      f'Mismo recuento: {count_match}; mismo número de descartes: {discard_match}',
                      'FUENTES CITADAS PRESENTES EN LA RECONSTRUCCIÓN: ' + json.dumps(current_cited, ensure_ascii=False),
                      '', 'CONTEXTO RECONSTRUIDO (incluye todas las fuentes):', context, '']
            if not match:
                lines += ['AVISO: hay diferencias respecto al informe original; no atribuir estos textos automáticamente al piloto histórico.', '']
            print(row['question_id'], '| fuentes iguales:', sources_match,
                  '| chunks:', r['count'], '| descartados:', discarded, flush=True)
    lines += ['='*80, 'ESTADO: ' + ('FUENTES_Y_RECUENTOS_COINCIDEN' if all_match else 'RECONSTRUCCION_DIFERENTE'),
              'Pendiente de revisar afirmaciones contra los textos. No es una evaluación semántica automática.']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('ESTADO:', 'FUENTES_Y_RECUENTOS_COINCIDEN' if all_match else 'RECONSTRUCCION_DIFERENTE', '|', OUT)


if __name__ == '__main__':
    main()

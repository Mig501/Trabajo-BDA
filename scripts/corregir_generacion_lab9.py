#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Actualiza exclusivamente la generación y la auditoría del piloto Lab 9.
Ejecutar desde la raíz del proyecto. No usa la BD ni llama a Ollama.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

RAG_EDITS = [(
"""    data=json.dumps({'model':model, 'messages':messages, 'temperature':0,
                     'stream':False}).encode('utf-8')""",
"""    max_tokens=int(os.environ.get('RAG_LLM_MAX_TOKENS','512'))
    if max_tokens <= 0:
        raise ValueError('RAG_LLM_MAX_TOKENS debe ser positivo')
    request_body={'model':model,'messages':messages,'temperature':0,
                  'stream':False,'max_tokens':max_tokens}
    # Configurable para conservar compatibilidad con otros proveedores.
    effort=os.environ.get('RAG_LLM_REASONING_EFFORT','').strip()
    if effort:
        request_body['reasoning_effort']=effort
    data=json.dumps(request_body).encode('utf-8')"""), (
"""    msg=payload['choices'][0]['message']
    return {'text':msg.get('content') or '',
            'finish_reason':payload['choices'][0].get('finish_reason'),""",
"""    choice=payload['choices'][0]
    msg=choice['message']
    text=msg.get('content') or ''
    if not isinstance(text,str):
        raise RuntimeError('El proveedor no devolvió content como texto')
    text=text.strip()
    finish=choice.get('finish_reason')
    reasoning=msg.get('reasoning_content') or msg.get('reasoning') or msg.get('thinking') or ''
    # El razonamiento nunca se utiliza como respuesta ni se guarda como texto.
    return {'text':text, 'finish_reason':finish,
            'generation_ok':bool(text) and finish=='stop',
            'reasoning_chars':len(reasoning) if isinstance(reasoning,str) else None,
            'requested_reasoning_effort':effort or None,
            'requested_max_tokens':max_tokens,"""), (
"""            'citations':check_citations(response['text'],sources),'retrieval_count':retrieved['count'],""",
"""            'citations':check_citations(response['text'],sources),
            'generation_ok':response['generation_ok'],'retrieval_count':retrieved['count'],""")]

PILOT_EDITS = [(
"""            findings.append(result)
            print('RESPUESTA:',result['answer'][:650],flush=True)""",
"""            audit=result['citations']
            cited_ids=audit['cited_document_ids']
            result['cited_ids_exist_in_db']=all(
                db.execute('SELECT EXISTS(SELECT 1 FROM documents WHERE document_id=%s)',(did,)).fetchone()[0]
                for did in cited_ids)
            result['gold_doc_cited']=gold_id in cited_ids
            result['generation_ok']=bool(result['answer'].strip()) and (
                result.get('abstained_without_llm',False) or
                result.get('llm',{}).get('generation_ok',False))
            result['citation_structure_ok']=bool(result['generation_ok'] and
                not audit['invented_numbers'] and result['cited_ids_exist_in_db'] and
                (cited_ids or audit['abstention_detected']))
            findings.append(result)
            print('RESPUESTA:',result['answer'][:650] or '[VACÍA]',flush=True)
            print('GENERACIÓN:',result['generation_ok'],
                  '| finish:',result.get('llm',{}).get('finish_reason'),
                  '| citas válidas sintácticamente:',result['citation_structure_ok'],
                  '| ref citada:',result['gold_doc_cited'],flush=True)"""), (
"""    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)""",
"""    generation_ok=sum(r['generation_ok'] for r in findings)
    citation_ok=sum(r['citation_structure_ok'] for r in findings)
    technical_ok=generation_ok==citation_ok==len(findings)
    summary={'generation_ok':generation_ok,'citation_structure_ok':citation_ok,
             'gold_doc_retrieved':sum(r['gold_doc_retrieved'] for r in findings),
             'gold_doc_cited':sum(r['gold_doc_cited'] for r in findings),
             'abstentions':sum(r['citations']['abstention_detected'] for r in findings),
             'cases':len(findings)}
    status='PENDIENTE_REVISION_MANUAL' if technical_ok else 'FALLO_VALIDACION_TECNICA'
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)"""), (
"""                                'backend':a.backend,'mode':a.mode,'results':findings},""",
"""                                'backend':a.backend,'mode':a.mode,'status':status,
                                'summary':summary,'results':findings},"""), (
"""    print('ESTADO: PRUEBA COMPLETADA | revisar manualmente soporte de citas |',path)""",
"""    print('RESUMEN:',summary)
    print('ESTADO:',status,'| revisar manualmente respuestas y soporte de citas |',path)
    if not technical_ok:
        raise SystemExit(1)""")]


def patch(text, edits, name):
    for old,new in edits:
        if text.count(old)!=1:
            raise RuntimeError(f'{name}: bloque esperado no encontrado exactamente una vez; no se modifica nada. Puede estar ya actualizado o haber cambiado.')
        text=text.replace(old,new,1)
    compile(text,name,'exec')
    return text


def main():
    prepared=[]
    for name,edits in [('rag_lab9.py',RAG_EDITS),('probar_piloto_lab9.py',PILOT_EDITS)]:
        path=ROOT/name
        original=path.read_text(encoding='utf-8-sig')
        backup=path.with_name(path.name+'.bak_generacion')
        if backup.exists():
            raise RuntimeError(f'Ya existe la copia {backup}; no se sobrescribe.')
        prepared.append((path,backup,patch(original,edits,name)))
    for path,backup,_ in prepared:
        shutil.copy2(path,backup)
    for path,backup,updated in prepared:
        path.write_text(updated,encoding='utf-8')
        print('Actualizado:',path,'| copia:',backup)
    print('OK: generación configurable y auditoría del piloto. Retriever intacto.')

if __name__=='__main__':
    main()

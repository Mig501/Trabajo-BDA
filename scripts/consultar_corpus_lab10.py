#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lab 10 §0.3: lectura del corpus; no genera preguntas ni ejecuta retrieve()."""
import argparse
from retriever_lab9 import connect, STRATEGY


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('resumen')
    ls = sub.add_parser('listar')
    ls.add_argument('--language', choices=['es', 'en'])
    ls.add_argument('--topic', choices=['fisica', 'matematicas', 'quimica', 'astronomia'])
    ls.add_argument('--limit', type=int, default=20)
    ls.add_argument('--offset', type=int, default=0)
    for name in ('leer', 'relacionados'):
        sub.add_parser(name).add_argument('document_id')
    a = p.parse_args()
    if a.command == 'listar' and not (1 <= a.limit <= 200 and a.offset >= 0):
        p.error('limit debe estar entre 1 y 200 y offset debe ser >= 0')
    with connect() as db:
        with db.transaction():
            db.execute('SET TRANSACTION READ ONLY')
            if a.command == 'resumen':
                print('Documentos y chunks de la estrategia baseline por idioma y tema:')
                rows = db.execute('''SELECT d.language, d.topic, count(DISTINCT d.document_id), count(c.document_id)
                    FROM documents d LEFT JOIN chunks c ON c.document_id=d.document_id AND c.strategy_id=%s
                    GROUP BY d.language,d.topic ORDER BY d.language,d.topic''', (STRATEGY,)).fetchall()
                for lang, topic, docs, chunks in rows:
                    print(f'{lang:2} {topic:12} documentos={docs:5} chunks={chunks:6}')
                print(f'TOTAL: documentos={sum(r[2] for r in rows)} chunks={sum(r[3] for r in rows)}')
                for lang in ('es', 'en'):
                    print(f'{lang}: documentos={sum(r[2] for r in rows if r[0]==lang)} chunks={sum(r[3] for r in rows if r[0]==lang)}')
                n, total = db.execute("SELECT count(*) FILTER (WHERE NULLIF(btrim(wikidata_id),'') IS NOT NULL), count(*) FROM documents").fetchone()
                pairs = db.execute("""SELECT count(*) FROM (SELECT wikidata_id FROM documents
                    WHERE NULLIF(btrim(wikidata_id),'') IS NOT NULL GROUP BY wikidata_id
                    HAVING count(DISTINCT language)=2) s""").fetchone()[0]
                print(f'Documentos con Wikidata ID: {n}/{total}')
                print(f'IDs Wikidata presentes en ambos idiomas: {pairs} (indicio, no prueba de equivalencia de contenido)')
            elif a.command == 'listar':
                cond, values = [], []
                for field in ('language', 'topic'):
                    value = getattr(a, field)
                    if value is not None:
                        cond.append(field + '=%s')  # nombres fijos, valores parametrizados
                        values.append(value)
                sql = 'SELECT document_id, language, topic, word_count, title FROM documents'
                if cond:
                    sql += ' WHERE ' + ' AND '.join(cond)
                sql += ' ORDER BY document_id LIMIT %s OFFSET %s'
                for row in db.execute(sql, (*values, a.limit, a.offset)):
                    print(' | '.join(map(str, row)))
            else:
                row = db.execute('''SELECT document_id, title, language, topic, source_category,
                    word_count, wikidata_id, source_url, clean_text FROM documents WHERE document_id=%s''',
                    (a.document_id,)).fetchone()
                if row is None:
                    raise SystemExit('Documento inexistente en la base de datos.')
                labels = ('ID', 'Titulo', 'Idioma', 'Tema', 'Categoria', 'Palabras', 'Wikidata ID', 'URL')
                for label, value in zip(labels, row[:8]):
                    print(f'{label}: {value}')
                if a.command == 'leer':
                    print('\n' + row[8])
                elif not row[6] or not row[6].strip():
                    print('\nSin Wikidata ID: no se puede comprobar correspondencia por este campo.')
                else:
                    other = db.execute('''SELECT document_id, language, title, word_count FROM documents
                        WHERE wikidata_id=%s AND language<>%s ORDER BY document_id''', (row[6],row[2])).fetchall()
                    print('\nDocumentos con el mismo Wikidata ID en otro idioma:')
                    for item in other:
                        print(' | '.join(map(str,item)))
                    if not other:
                        print('No hay coincidencias por Wikidata ID; esto NO demuestra ausencia de respuesta en otro idioma.')
                    print('Lee los textos para comprobar el contenido real.')


if __name__ == '__main__':
    main()

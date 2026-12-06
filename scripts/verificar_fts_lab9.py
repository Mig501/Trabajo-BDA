#!/usr/bin/env python3
"""Auditoría de FTS real: columna GENERATED, GIN, stemming, ejemplos por idioma."""
from retriever_lab9 import connect

with connect() as db:
    with db.transaction():
        info=db.execute("""
            SELECT is_generated, data_type FROM information_schema.columns
            WHERE table_schema='public' AND table_name='chunks' AND column_name='search_vector'
        """).fetchone()
        if info is None or info[0] != 'ALWAYS':
            raise RuntimeError(f'No es GENERATED ALWAYS: {info}')
        indexes=db.execute("""
            SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='public' AND tablename='chunks'
            AND indexname='chunks_search_vector_gin_lab9'
        """).fetchall()
        if not indexes or 'using gin' not in indexes[0][1].lower():
            raise RuntimeError('No se encuentra índice GIN chunks_search_vector_gin_lab9')
        print('FTS:',info, '| índice:',indexes[0][0])
        for lang,cfg,one,many in [('en','english','film','films'),('es','spanish','planeta','planetas')]:
            one_lex=db.execute('SELECT to_tsvector(%s::regconfig,%s)::text',(f'pg_catalog.{cfg}',one)).fetchone()[0]
            many_lex=db.execute('SELECT to_tsvector(%s::regconfig,%s)::text',(f'pg_catalog.{cfg}',many)).fetchone()[0]
            match=db.execute('SELECT to_tsvector(%s::regconfig,%s) @@ plainto_tsquery(%s::regconfig,%s)',
                       (f'pg_catalog.{cfg}',many,f'pg_catalog.{cfg}',one)).fetchone()[0]
            print(f'{lang} {one}/{many}:',one_lex,many_lex, '| plural->singular:',match)
            if not match: raise RuntimeError(f'No hay stemming correcto en {lang}')
            rows=db.execute("""SELECT chunk_text,search_vector::text FROM chunks WHERE language=%s
                         AND search_vector <> ''::tsvector AND chunk_index=0
                         ORDER BY document_id LIMIT 2""",(lang,)).fetchall()
            for text,tsv in rows:
                print(f'[{lang}] texto={text[:110]!r} | lexemas={tsv[:150]!r}')
        # Buscar efectivamente un chunk plural de la base con consulta en singular.
        for lang,cfg,pairs in (
            ('en','english',[('stars','star'),('particles','particle'),('planets','planet')]),
            ('es','spanish',[('planetas','planeta'),('estrellas','estrella'),('partículas','partícula')]),
        ):
            found=False
            for plural,singular in pairs:
                rows=db.execute("""SELECT c.document_id, c.chunk_index, left(c.chunk_text,100)
                     FROM public.chunks c
                     WHERE c.language=%s AND c.chunk_text ILIKE %s
                     AND c.search_vector @@ plainto_tsquery(%s::regconfig, %s)
                     LIMIT 2""",(lang,'%'+plural+'%',f'pg_catalog.{cfg}',singular)).fetchall()
                if rows:
                    print(f'[{lang}] CASO REAL: singular={singular}, plural={plural}, matches={rows}')
                    found=True
                    break
            if not found:
                print(f'[{lang}] AVISO: ejemplos de plural probados ausentes; revisa otras palabras en chunks')
        print('ESTADO: OK | FTS ES/EN + GIN comprobados')

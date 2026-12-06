-- Laboratorio 9, sección 3.1. Ejecutar contra bda_wikipedia_v5.
-- La columna chunks.search_vector ya está GENERATED ALWAYS AS ... STORED en schema.sql.
-- No se reescriben los chunks ni sus embeddings.
CREATE INDEX IF NOT EXISTS chunks_search_vector_gin_lab9
    ON public.chunks USING gin (search_vector);
ANALYZE public.chunks;

-- Demostración de stemming ES y EN; ambas deben devolver true.
SELECT 'en_singular_plural' AS prueba,
       to_tsvector('pg_catalog.english'::regconfig,'The films') @@
       plainto_tsquery('pg_catalog.english'::regconfig,'film') AS correcto
UNION ALL
SELECT 'es_singular_plural',
       to_tsvector('pg_catalog.spanish'::regconfig,'Los planetas') @@
       plainto_tsquery('pg_catalog.spanish'::regconfig,'planeta');

SELECT language, chunk_text, search_vector
FROM public.chunks
WHERE search_vector <> ''::tsvector
  AND chunk_index=0
ORDER BY language, document_id
LIMIT 6;

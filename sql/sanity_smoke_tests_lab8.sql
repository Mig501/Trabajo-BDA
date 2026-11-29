-- BDA Lab 8, sección 4.3: consultas reproducibles de calidad.
-- Compatible con el esquema exacto de sql/schema.sql.
-- Ejecutar con: psql -v ON_ERROR_STOP=1 -f sql/sanity_smoke_tests_lab8.sql
-- Usar de nuevo después de la ingesta completa (sección 5.3).
\echo '--- DOCUMENTOS Y CHUNKS POR IDIOMA ---'
WITH totals AS (
  SELECT language, count(*) AS chunks
  FROM chunks WHERE strategy_id='fixed_256_no_overlap_e5_v1'
  GROUP BY language
), total AS (SELECT sum(chunks) AS n FROM totals)
SELECT t.language,
       (SELECT count(*) FROM documents d WHERE d.language=t.language) AS documents,
       t.chunks,
       round(100.0*t.chunks/nullif(total.n,0),2) AS pct_chunks
FROM totals t CROSS JOIN total ORDER BY t.language;

\echo '--- COMPROBACIONES: TODOS ESTOS CONTADORES DEBEN SER CERO ---'
WITH baseline AS (
  SELECT * FROM chunks WHERE strategy_id='fixed_256_no_overlap_e5_v1'
), last_index AS (
  SELECT document_id, max(chunk_index) AS last_idx FROM baseline GROUP BY document_id
)
SELECT
  (SELECT count(*) FROM documents d WHERE NOT EXISTS
    (SELECT 1 FROM baseline c WHERE c.document_id=d.document_id)) AS docs_sin_chunks,
  (SELECT count(*) FROM baseline WHERE chunk_text IS NULL OR btrim(chunk_text)='') AS chunks_texto_vacio,
  (SELECT count(*) FROM baseline WHERE embedding IS NULL) AS embeddings_nulos,
  (SELECT count(*) FROM baseline WHERE vector_dims(embedding) <> 768) AS dims_incorrectas,
  (SELECT count(*) FROM baseline WHERE input_token_count > 256) AS chunks_mayores_256,
  (SELECT count(*) FROM baseline c JOIN documents d USING(document_id)
      WHERE c.language <> d.language) AS desajustes_idioma,
  (SELECT count(*) FROM baseline c JOIN last_index l USING(document_id)
      WHERE c.chunk_index < l.last_idx AND c.input_token_count <> 256) AS chunks_interiores_cortos,
  (SELECT count(*) FROM documents WHERE title IS NULL OR btrim(title)=''
    OR source_url IS NULL OR btrim(source_url)=''
    OR topic IS NULL OR btrim(topic)=''
    OR source_category IS NULL OR btrim(source_category)=''
    OR clean_text IS NULL OR btrim(clean_text)=''
    OR text_sha256 IS NULL) AS documentos_sin_metadatos_obligatorios,
  (SELECT count(*) FROM baseline WHERE left(chunk_text, 9)='passage: ') AS texto_con_prefijo;

\echo '--- CASOS FTS VACIOS (INFORMATIVOS: PUNTUACION PUEDE NO GENERAR LEXEMAS) ---'
SELECT document_id, chunk_index, language, input_token_count, left(chunk_text,80) AS texto
FROM chunks
WHERE strategy_id='fixed_256_no_overlap_e5_v1'
  AND (search_vector IS NULL OR search_vector=''::tsvector)
ORDER BY document_id, chunk_index LIMIT 20;

\echo '--- METADATOS OPCIONALES (NULL EXPLICITOS, NO ERROR) ---'
SELECT count(*) AS docs,
       count(*) FILTER (WHERE entity_type IS NULL) AS entity_type_null,
       count(*) FILTER (WHERE country IS NULL) AS country_null,
       count(*) FILTER (WHERE citizenship IS NULL) AS citizenship_null,
       count(*) FILTER (WHERE birth_year IS NULL) AS birth_year_null,
       count(*) FILTER (WHERE metadata_validation_status='pendiente_enriquecimiento') AS pendiente_enriquecimiento
FROM documents;

\echo '--- ASERCIONES SQL: ERROR SI UN REQUISITO OBLIGATORIO FALLA ---'
DO $smoke$
DECLARE
  n_all BIGINT;
  n_bad BIGINT;
  n_ratio_bad BIGINT;
BEGIN
  SELECT count(*) INTO n_all FROM chunks WHERE strategy_id='fixed_256_no_overlap_e5_v1';
  IF n_all=0 THEN RAISE EXCEPTION 'No hay chunks baseline'; END IF;

  SELECT count(*) INTO n_ratio_bad FROM (
    SELECT language FROM chunks WHERE strategy_id='fixed_256_no_overlap_e5_v1'
    GROUP BY language HAVING count(*)::numeric / n_all <= 0.20
  ) AS minority;
  IF n_ratio_bad<>0 OR (SELECT count(DISTINCT language) FROM chunks
      WHERE strategy_id='fixed_256_no_overlap_e5_v1') <> 2 THEN
    RAISE EXCEPTION 'Distribución por idioma insuficiente: ES y EN deben superar 20%%';
  END IF;

  WITH baseline AS (SELECT * FROM chunks WHERE strategy_id='fixed_256_no_overlap_e5_v1'),
  last_index AS (SELECT document_id,max(chunk_index) AS final FROM baseline GROUP BY document_id),
  bad AS (
    SELECT 1 FROM documents d WHERE NOT EXISTS (SELECT 1 FROM baseline c WHERE c.document_id=d.document_id)
    UNION ALL SELECT 1 FROM baseline c WHERE c.embedding IS NULL OR c.chunk_text IS NULL
      OR btrim(c.chunk_text)='' OR vector_dims(c.embedding)<>768 OR c.input_token_count>256
      OR left(c.chunk_text,9)='passage: '
    UNION ALL SELECT 1 FROM baseline c JOIN documents d USING(document_id) WHERE c.language<>d.language
    UNION ALL SELECT 1 FROM baseline c JOIN last_index l USING(document_id)
      WHERE c.chunk_index < l.final AND c.input_token_count <> 256
    UNION ALL SELECT 1 FROM documents WHERE title IS NULL OR btrim(title)=''
      OR source_url IS NULL OR btrim(source_url)=''
      OR topic IS NULL OR btrim(topic)=''
      OR source_category IS NULL OR btrim(source_category)=''
      OR clean_text IS NULL OR btrim(clean_text)=''
      OR text_sha256 IS NULL
  ) SELECT count(*) INTO n_bad FROM bad;
  IF n_bad>0 THEN RAISE EXCEPTION 'Smoke tests SQL no superados: % incidencias', n_bad; END IF;
  RAISE NOTICE 'OK: % chunks baseline; idiomas >20%%, metadatos obligatorios, FK, tokens y embeddings válidos', n_all;
END
$smoke$;

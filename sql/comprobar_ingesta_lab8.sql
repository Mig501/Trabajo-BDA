-- BDA Lab 8, secciones 3 y 4: verificaciones rápidas sin modificar datos.
-- Ejecutar DESPUÉS de la muestra y repetir tras la segunda ejecución.
\echo '--- MODELO Y BASELINE ---'
SELECT model_name, embedding_dimension, max_seq_length, query_prefix, passage_prefix
FROM embedding_models;
SELECT strategy_id, strategy_kind, chunk_size_tokens, overlap_tokens, model_name
FROM chunking_strategies;

\echo '--- DOCUMENTOS Y CHUNKS POR IDIOMA ---'
SELECT c.language, COUNT(DISTINCT c.document_id) AS documents, COUNT(*) AS chunks,
       ROUND(COUNT(*)::numeric / NULLIF(COUNT(DISTINCT c.document_id), 0), 3) AS chunks_per_doc,
       MIN(c.input_token_count) AS min_tokens,
       ROUND(AVG(c.input_token_count), 2) AS avg_tokens,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY c.input_token_count) AS median_tokens,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY c.input_token_count) AS p95_tokens,
       MAX(c.input_token_count) AS max_tokens
FROM chunks c WHERE c.strategy_id='fixed_256_no_overlap_e5_v1'
GROUP BY c.language ORDER BY c.language;

\echo '--- PRESUPUESTO, IDIOMA, TEXTO SIN PREFIJO ---'
SELECT
 (SELECT COUNT(*) FROM chunks WHERE input_token_count>256 AND strategy_id='fixed_256_no_overlap_e5_v1') AS over_256,
 (SELECT COUNT(*) FROM chunks c JOIN documents d ON c.document_id=d.document_id
  WHERE c.language <> d.language) AS language_mismatch,
 (SELECT COUNT(*) FROM chunks WHERE chunk_text LIKE 'passage: %'
  AND strategy_id='fixed_256_no_overlap_e5_v1') AS starts_with_passage_prefix;

\echo '--- CHUNKS POR ESTRATEGIA ---'
SELECT strategy_id,COUNT(*) AS chunks FROM chunks GROUP BY strategy_id ORDER BY strategy_id;

\echo '--- REGISTRO DE INGESTAS (COMPARAR PRIMERA Y SEGUNDA) ---'
SELECT run_id, status, documents_seen, documents_inserted,
 chunks_seen, chunks_inserted, chunks_skipped,
 ROUND(seconds_total::numeric,2) AS seconds_total,
 ROUND(seconds_embedding::numeric,2) AS seconds_embedding
FROM ingestion_runs ORDER BY run_id DESC LIMIT 10;

\echo '--- SELECTIVIDAD REAL POR TEMA (SOBRE CHUNKS INGESTADOS) ---'
SELECT d.topic, COUNT(*) AS chunks,
 ROUND(100.0*COUNT(*) / NULLIF((SELECT COUNT(*) FROM chunks
    WHERE strategy_id='fixed_256_no_overlap_e5_v1'),0),2) AS pct_of_ingested_chunks
FROM documents d JOIN chunks c ON c.document_id=d.document_id
WHERE c.strategy_id='fixed_256_no_overlap_e5_v1'
GROUP BY d.topic ORDER BY d.topic;

\echo '--- TAMAÑOS REALES (MUESTRA Y LUEGO FULL) ---'
SELECT 'documents' AS relation, pg_size_pretty(pg_relation_size('documents')) AS heap,
       pg_size_pretty(pg_total_relation_size('documents')) AS total
UNION ALL
SELECT 'chunks', pg_size_pretty(pg_relation_size('chunks')),
       pg_size_pretty(pg_total_relation_size('chunks'))
UNION ALL
SELECT 'database', pg_size_pretty(pg_database_size(current_database())),
       pg_size_pretty(pg_database_size(current_database()));

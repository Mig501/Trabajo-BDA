-- Ejecución orientativa tras cargar schema.sql y registrar_baseline.sql
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
SELECT model_name, embedding_dimension, max_seq_length, query_prefix, passage_prefix
FROM embedding_models;
SELECT strategy_id, chunk_size_tokens, overlap_tokens, model_name
FROM chunking_strategies;
SELECT count(*) AS documentos, (SELECT count(*) FROM chunks) AS chunks FROM documents;
SELECT column_name, data_type, udt_name
FROM information_schema.columns
WHERE table_name = 'chunks' AND column_name IN ('embedding','search_vector','input_token_count','language','chunk_text')
ORDER BY column_name;
-- No debería existir ningún índice vectorial o FTS creado por este archivo.
SELECT tablename, indexname, indexdef FROM pg_indexes
WHERE schemaname = 'public' AND tablename IN ('chunks','documents')
ORDER BY tablename, indexname;

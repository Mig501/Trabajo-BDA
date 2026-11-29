-- Configuración (DML) reproducible: SOLO ejecutar tras validar el modelo
-- con scripts/verificar_modelo_lab8.py; los 768 y 512 deben coincidir.
BEGIN;
INSERT INTO embedding_models
    (model_name, embedding_dimension, max_seq_length, query_prefix, passage_prefix, normalized_vectors)
VALUES
    ('intfloat/multilingual-e5-base', 768, 512, 'query: ', 'passage: ', TRUE)
ON CONFLICT (model_name) DO NOTHING;

INSERT INTO chunking_strategies
    (strategy_id, strategy_kind, chunk_size_tokens, overlap_tokens, model_name,
     tokenizer_name, algorithm_version, description)
VALUES
    ('fixed_256_no_overlap_e5_v1', 'fixed_tokens', 256, 0,
     'intfloat/multilingual-e5-base', 'intfloat/multilingual-e5-base',
     'baseline_v1', 'Hasta 256 tokens EXACTOS incluyendo passage: y tokens especiales; sin solapamiento')
ON CONFLICT (strategy_id) DO NOTHING;
COMMIT;

-- BDA - Lab 8, sección 2. PostgreSQL 17 + pgvector.
-- Ejecutar en una BASE DE DATOS VACÍA. No se crean índices ANN ni GIN
-- para reservar su construcción y medición al laboratorio 9.
-- Este archivo contiene solo DDL; la configuración baseline está en
-- sql/registrar_baseline.sql (ejecutar DESPUÉS de verificar el modelo).
BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

-- Convención y dimensiones verificables mediante scripts/verificar_modelo_lab8.py.
CREATE TABLE embedding_models (
    model_name         TEXT PRIMARY KEY,
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension = 768),
    max_seq_length     INTEGER NOT NULL CHECK (max_seq_length >= 256),
    query_prefix       TEXT NOT NULL,
    passage_prefix     TEXT NOT NULL,
    normalized_vectors BOOLEAN NOT NULL DEFAULT TRUE,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT model_name_nonempty CHECK (length(btrim(model_name)) > 0)
);

-- Varias estrategias pueden coexistir para los mismos documentos (Lab 12).
-- chunk_size_tokens incluye prefijo del pasaje y tokens especiales.
CREATE TABLE chunking_strategies (
    strategy_id        TEXT PRIMARY KEY,
    strategy_kind      TEXT NOT NULL,  -- p. ej. fixed_tokens, sentences
    chunk_size_tokens  INTEGER NOT NULL CHECK (chunk_size_tokens BETWEEN 1 AND 512),
    overlap_tokens     INTEGER NOT NULL DEFAULT 0 CHECK (overlap_tokens >= 0),
    model_name         TEXT NOT NULL REFERENCES embedding_models(model_name),
    tokenizer_name     TEXT NOT NULL,
    algorithm_version  TEXT NOT NULL,
    description        TEXT,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT overlap_smaller_than_chunk CHECK (overlap_tokens < chunk_size_tokens)
);

-- Un documento = una unidad citable (artículo o parte natural de artículo).
-- Su PK es el ID estable del origen/segmento, NO un contador de ingesta.
CREATE TABLE documents (
    document_id                  TEXT PRIMARY KEY,
    source_document_id           TEXT NOT NULL,
    source_page_id               BIGINT NOT NULL CHECK (source_page_id > 0),
    source_revision_id           BIGINT NOT NULL CHECK (source_revision_id > 0),
    revision_timestamp           TIMESTAMPTZ,
    retrieved_at_utc             TIMESTAMPTZ,
    source_url                   TEXT NOT NULL,
    title                        TEXT NOT NULL,
    language                     TEXT NOT NULL CHECK (language IN ('es', 'en')),
    topic                        TEXT NOT NULL CHECK (topic IN ('fisica','matematicas','quimica','astronomia')),
    source_category              TEXT NOT NULL,
    source_categories            TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    wikidata_id                  TEXT,
    source_type                  TEXT,
    license_note                 TEXT,
    part_index                   INTEGER NOT NULL CHECK (part_index >= 1),
    part_count                   INTEGER NOT NULL CHECK (part_count >= 1),
    word_count                   INTEGER NOT NULL CHECK (word_count >= 1),
    clean_text                   TEXT NOT NULL CHECK (length(btrim(clean_text)) > 0),
    text_sha256                  CHAR(64) NOT NULL UNIQUE,
    source_clean_text_sha256     CHAR(64) NOT NULL,
    metadata_validation_status   TEXT NOT NULL DEFAULT 'pendiente_enriquecimiento',
    -- NULL explícito hasta validación, no valores inventados.
    entity_type                  TEXT,
    country                      TEXT,  -- país de entidad; NO ciudadanía de científicos
    citizenship                  TEXT[], -- puede tener varios valores
    birth_year                   INTEGER,
    -- Los acontecimientos históricos se guardan en scientific_events.
    extra_metadata               JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at                   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT valid_part_range CHECK (part_index <= part_count),
    CONSTRAINT valid_text_hash CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT valid_source_hash CHECK (source_clean_text_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT valid_source_url CHECK (source_url ~ '^https?://'),
    CONSTRAINT unique_source_part UNIQUE (language, source_page_id, source_revision_id, part_index),
    -- Permite FK compuesta que garantiza la coherencia del idioma en chunks.
    CONSTRAINT unique_document_language UNIQUE (document_id, language)
);

-- Embeddings del baseline y de las estrategias futuras en una única tabla.
-- La PK compuesta garantiza ON CONFLICT y coexistencia sin sobrescritura.
CREATE TABLE chunks (
    document_id        TEXT NOT NULL,
    strategy_id        TEXT NOT NULL,
    chunk_index        INTEGER NOT NULL CHECK (chunk_index >= 0), -- comienza en cero
    language           TEXT NOT NULL CHECK (language IN ('es', 'en')),
    chunk_text         TEXT NOT NULL CHECK (length(btrim(chunk_text)) > 0),
    input_token_count  INTEGER NOT NULL CHECK (input_token_count BETWEEN 1 AND 512),
    embedding          VECTOR(768) NOT NULL,
    search_vector      TSVECTOR GENERATED ALWAYS AS (
        CASE
            WHEN language = 'es' THEN to_tsvector('pg_catalog.spanish'::regconfig, chunk_text)
            WHEN language = 'en' THEN to_tsvector('pg_catalog.english'::regconfig, chunk_text)
        END
    ) STORED,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chunks_pkey PRIMARY KEY (document_id, strategy_id, chunk_index),
    CONSTRAINT chunks_document_language_fk FOREIGN KEY (document_id, language)
        REFERENCES documents(document_id, language) ON DELETE CASCADE,
    CONSTRAINT chunks_strategy_fk FOREIGN KEY (strategy_id)
        REFERENCES chunking_strategies(strategy_id)
);

-- Defensa adicional: los tokens reales no deben exceder los límites de
-- la estrategia ni del modelo. El recuento lo realiza el tokenizador real.
CREATE FUNCTION validate_chunk_token_budget()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    strategy_limit INTEGER;
    model_limit INTEGER;
BEGIN
    SELECT s.chunk_size_tokens, m.max_seq_length
      INTO strategy_limit, model_limit
      FROM chunking_strategies AS s
      JOIN embedding_models AS m ON m.model_name = s.model_name
     WHERE s.strategy_id = NEW.strategy_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Estrategia desconocida: %', NEW.strategy_id;
    END IF;
    IF NEW.input_token_count > strategy_limit OR NEW.input_token_count > model_limit THEN
        RAISE EXCEPTION 'Chunk excede presupuesto: % tokens, estrategia %, modelo %',
            NEW.input_token_count, strategy_limit, model_limit;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER chunks_validate_token_budget
BEFORE INSERT OR UPDATE OF input_token_count, strategy_id ON chunks
FOR EACH ROW EXECUTE FUNCTION validate_chunk_token_budget();

-- Opcional: enriquecimiento posterior, con hechos históricos citables.
-- No confundir P569 (nacimiento), P571 (fundación), P575 (descubrimiento).
CREATE TABLE scientific_events (
    event_id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id       TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    event_type        TEXT NOT NULL,
    event_year        INTEGER,
    event_date        DATE,
    country           TEXT,
    evidence_text     TEXT NOT NULL,
    evidence_source   TEXT NOT NULL CHECK (evidence_source IN ('wikipedia_text', 'wikidata')),
    validation_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (validation_status IN ('pending', 'verified', 'rejected')),
    CONSTRAINT scientific_event_type_nonempty CHECK (length(btrim(event_type)) > 0),
    CONSTRAINT scientific_event_evidence_nonempty CHECK (length(btrim(evidence_text)) > 0)
);

-- Medidas reproducibles para el apartado 3.3 y comparación en Lab 12.
CREATE TABLE ingestion_runs (
    run_id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_sha256          CHAR(64) NOT NULL CHECK (corpus_sha256 ~ '^[0-9a-f]{64}$'),
    strategy_id            TEXT NOT NULL REFERENCES chunking_strategies(strategy_id),
    started_at             TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    finished_at            TIMESTAMPTZ,
    status                 TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running','succeeded','failed')),
    documents_seen         INTEGER NOT NULL DEFAULT 0 CHECK (documents_seen >= 0),
    documents_inserted     INTEGER NOT NULL DEFAULT 0 CHECK (documents_inserted >= 0),
    chunks_seen            INTEGER NOT NULL DEFAULT 0 CHECK (chunks_seen >= 0),
    chunks_inserted        INTEGER NOT NULL DEFAULT 0 CHECK (chunks_inserted >= 0),
    chunks_skipped         INTEGER NOT NULL DEFAULT 0 CHECK (chunks_skipped >= 0),
    seconds_chunking      DOUBLE PRECISION CHECK (seconds_chunking >= 0),
    seconds_embedding     DOUBLE PRECISION CHECK (seconds_embedding >= 0),
    seconds_database      DOUBLE PRECISION CHECK (seconds_database >= 0),
    seconds_total         DOUBLE PRECISION CHECK (seconds_total >= 0),
    notes                 TEXT,
    CONSTRAINT run_timing_order CHECK (finished_at IS NULL OR finished_at >= started_at)
);

COMMENT ON TABLE documents IS 'Artículos o partes citables; ID estable y SHA256 de texto limpio normalizado únicos.';
COMMENT ON COLUMN documents.clean_text IS 'Texto limpio original, SIN normalizar a minúsculas; es el que se fragmenta y cita.';
COMMENT ON COLUMN documents.text_sha256 IS 'SHA256 de NFC+casefold+colapso de espacios del texto limpio (calculado en Python).';
COMMENT ON COLUMN documents.citizenship IS 'Ciudadanía de una PERSONA; no debe confundirse con país de un descubrimiento.';
COMMENT ON COLUMN chunks.chunk_text IS 'Texto literal del documento SIN prefijo passage:; usado por FTS y LLM.';
COMMENT ON COLUMN chunks.input_token_count IS 'Tokens efectivamente enviados al modelo, incluidos passage: y especiales.';
COMMENT ON COLUMN chunks.embedding IS 'Embedding de multilingual-e5-base: 768 componentes, L2 normalizado.';
-- Lab 9: búsqueda textual indexada por idioma (columna generada arriba).
CREATE INDEX IF NOT EXISTS chunks_search_vector_gin_lab9
    ON public.chunks USING gin (search_vector);

COMMENT ON COLUMN chunks.search_vector IS 'FTS derivado del texto sin prefijo; spanish/english según idioma del chunk.';
COMMENT ON TABLE scientific_events IS 'Fechas y países ligados a eventos y evidencia; no atribuir un año arbitrario al artículo.';

COMMIT;

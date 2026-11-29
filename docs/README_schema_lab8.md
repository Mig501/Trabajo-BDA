# BDA — Laboratorio 8, sección 2: esquema relacional

## Objetivo y límites

Se entrega `sql/schema.sql` (DDL exclusivo), ejecutable en una base vacía PostgreSQL 17 con `pgvector` instalado, sin índices ANN ni GIN (se medirán en Lab 9). El archivo `sql/registrar_baseline.sql` registra la convención/estrategia baseline (DML separado) **una vez ejecutada la prueba del modelo**. En este paquete no se ingiere ningún documento ni se alteran los datos actuales.

**Fuente de datos esperada:** `data/lab8/preparacion_v2/documentos_lab8.jsonl`, 7.079 unidades citables de 6.920 artículos Wikipedia, SHA256 de salida `093d1934776157ce64dfd2e9628ee82fa1e03a4af1aaaee60ac1c7b21cb24f03`, 51.251 chunks E5 estimados según el conteo preliminar; aún hay incidencias de limpieza por revisar.

## 1. Prueba obligatoria del modelo antes de aplicar el esquema

Desde la raíz del repositorio con el entorno Anaconda correspondiente activado:

```powershell
python scripts/verificar_modelo_lab8.py --out results/lab8/verificacion_modelo.json
```

El script carga realmente `intfloat/multilingual-e5-base`, llama a `get_sentence_embedding_dimension()`, codifica ambos roles, verifica las 768 dimensiones, obtiene `max_seq_length` y verifica que las cadenas completas, **incluidos** los prefijos y los tokens especiales, caben en 256 tokens. El script verifica el máximo esperado de 512. El método `get_sentence_embedding_dimension()` es el método canónico de SentenceTransformers para esta comprobación; si existe `get_embedding_dimension()`, también lo consulta.

La convención está publicada en https://huggingface.co/intfloat/multilingual-e5-base: **`query: `** para consultas y **`passage: `** para pasajes; no se puede inferir cuál es la correcta solo comparando la forma de los embeddings.

**No se ha ejecutado el modelo en el entorno de generación de este paquete** porque no están disponibles las librerías/modelo. Es necesario verificar `status: OK` en tu ordenador antes de considerar definitivo `VECTOR(768)`.

## 2. Ejecutar DDL en Docker (PowerShell, Windows)

Evita modificar la base de otros laboratorios; utiliza una base nueva:

```powershell
# Crear la base una sola vez (fallará si ya existe)
docker exec bdav-pg createdb -U postgres bda_wikipedia

# Copiar DDL al contenedor y ejecutarlo con error-stop
docker cp .\sql\schema.sql bdav-pg:/tmp/bda_schema.sql
docker exec bdav-pg psql -v ON_ERROR_STOP=1 -U postgres -d bda_wikipedia -f /tmp/bda_schema.sql

# Registrar baseline solo si la prueba del modelo devolvió status OK
docker cp .\sql\registrar_baseline.sql bdav-pg:/tmp/bda_baseline.sql
docker exec bdav-pg psql -v ON_ERROR_STOP=1 -U postgres -d bda_wikipedia -f /tmp/bda_baseline.sql

# Verificar estructura y configuración
docker cp .\sql\comprobar_schema.sql bdav-pg:/tmp/bda_check.sql
docker exec bdav-pg psql -v ON_ERROR_STOP=1 -U postgres -d bda_wikipedia -f /tmp/bda_check.sql
```

Si `CREATE EXTENSION vector` falla, comprobar la instalación de pgvector en **ese servidor PostgreSQL**. Las sentencias están agrupadas en una transacción; si hay un fallo el esquema no queda aplicado a medias.

## 3. Modelo relacional y justificación

- **`documents`**: 1 fila por artículo o parte citable, PK `document_id` de Wikipedia/segmento, `source_document_id`, `source_page_id`, `source_revision_id`, URL, título, texto UTF-8 limpio, longitud, SHA256 único del texto normalizado en Python. La división usa índices de parte y relación con la fuente. `UNIQUE(document_id,language)` permite comprobar el idioma de los chunks por FK. `UNIQUE(language,source_page_id,source_revision_id,part_index)` impide cargar una parte dos veces.
- **`embedding_models`**: modelo, tamaño de vector, longitud máxima, convenciones y normalización.
- **`chunking_strategies`**: estrategia y procedencia (tipo, tamaño, solapamiento, tokenizador, modelo, versión). El baseline queda identificado como `fixed_256_no_overlap_e5_v1`.
- **`chunks`**: PK compuesta `(document_id,strategy_id,chunk_index)` (empieza en 0), `input_token_count` (incluye prefijo y especiales), `chunk_text` SIN el prefijo `passage: `, `language` copiado del documento, `embedding VECTOR(768)` y `search_vector` generado con `spanish` o `english` sobre el texto limpio. Una FK compuesta impide idiomas contradictorios. Un trigger verifica los límites de tokens registrados contra estrategia y modelo. En Lab 12 se añadirá otra fila en `chunking_strategies`, sin borrar los chunks baseline.
- **`scientific_events`**: tabla separada opcional para fechas históricas y país de *acontecimientos* con fragmento de evidencia y estado de validación; evita confundir nacimiento, descubrimiento y fundación.
- **`ingestion_runs`**: trazabilidad y duraciones por etapa (chunking, embeddings, BD), cantidades procesadas e insertadas y SHA256 de corpus.

### Mapeo de campos JSONL → SQL

| Campo del JSONL | SQL | Nota |
| --- | --- | --- |
| `document_id` | `documents.document_id` | ID externo, no número autoincremental |
| `source_document_id` | `documents.source_document_id` | ID de artículo antes de dividir |
| `page_id`, `revision_id` | `source_page_id`, `source_revision_id` | `BIGINT` |
| `revision_timestamp`, `retrieved_at_utc` | columnas `TIMESTAMPTZ` | **No** son fechas del descubrimiento |
| `url`, `title`, `text` | `source_url`, `title`, `clean_text` | texto limpio, sin minúsculas forzadas |
| `language`, `topic`, `source_category` | homónimos | `topic` limitado a cuatro materias |
| `source_categories` | `source_categories TEXT[]` | en el JSONL actual es habitualmente **string**, convertir a lista en el loader |
| `wikidata_id`, `source_type`, `license` | `wikidata_id`, `source_type`, `license_note` | procedencia y atribución |
| `part_index`, `part_count`, `word_count` | homónimos | enteros |
| `text_sha256`, `source_clean_text_sha256` | homónimos | SHA256 calculado por `preparar_documentos_lab8_v2.py` |
| `entity_type`, `country`, `citizenship`, `birth_year` | columnas opcionales | mantener NULL si no están validados, ciudadanía sería `TEXT[]` |
| `chunk_text`, `input_token_count`, embedding | `chunks` | se obtendrán en la ingesta real, no son campos del JSONL |

`source_categories` debe normalizarse en Python según el tipo real del campo antes de insertar. Si el texto es una sola categoría, la lista tendrá un elemento; **no** dividir automáticamente sobre signos de puntuación arbitrarios. `extra_metadata JSONB` solo se usará para trazabilidad adicional, no sustituye a campos tipados que necesitemos filtrar.

### Metadatos y filtros

La sección 1.3 exige al menos tres campos de metadatos además de idioma: ya contamos con `topic`, `source_category` y `word_count` (además del conjunto `source_categories`, identificador Wikidata y procedencia). `word_count` es numérico; `topic` y categoría son filtros temáticos con selectividades medidas en `selectividad_filtros.csv`. No contar `source_category` y `source_categories` como si fueran dos dimensiones independientes. `entity_type` y fechas/años históricos no se deben presentar como poblados: están pendientes de validación.

Las preguntas con filtros deben demostrar discriminación; en lab 10 se elegirá un conjunto de >=20 preguntas con filtros y se repetirán mediciones de selectividad sobre documentos y chunks en SQL. La exactitud del `topic` derivado del descubrimiento por categoría aún necesita auditoría.

### Regla de los 256 tokens

Un chunk debe cumplir, calculado sobre la cadena **exacta** que se embebe:

```
len(tokenizer('passage: ' + chunk_text, add_special_tokens=True, truncation=False)['input_ids']) <= 256
```

El presupuesto nominal anterior de 252 tokens útiles procede de restar el prefijo y especiales; se debe verificar cada fragmento real porque las uniones pueden alterar la tokenización. El texto de `chunks.chunk_text`, el `tsvector` y el contexto entregado al LLM llevan texto limpio **sin prefijo**. Los embeddings se generan sobre `'passage: ' + chunk_text`, con `normalize_embeddings=True`; las consultas con `'query: ' + pregunta`. El valor `input_token_count` se calcula con `truncation=False` y se compara con el presupuesto. Por tanto el recuento 51.251 puede variar algo cuando exista el chunker definitivo (nunca truncar silenciosamente).

### Estimación de almacenamiento

`51.251 * (4 * 768 + 8) = 157.853.080 bytes`, aproximadamente **150,54 MiB** solo en vectores de embedding (sin filas, índices, TOAST ni metadatos). Un segundo chunking comparable sumará un volumen similar. El coste real se medirá después de la ingesta con `pg_total_relation_size()`.

### Qué NO incluye todavía

El esquema no crea índices ANN (IVFFlat/HNSW), ni índice GIN sobre `search_vector`; serán objeto de Lab 9. Tampoco ejecuta ingesta ni valida los 40 artículos de control: todavía deben cerrarse las incidencias de limpieza. Los `source_document_id` usados por preguntas de evaluación deberán mapearse a `document_id` para partes, antes de congelar el golden set.

# BDA — Laboratorio 9, sección 3: recuperador ES/EN + RAG

## Datos confirmados

* BD: `bda_wikipedia_v5` (PostgreSQL 17 + pgvector 0.8.6), 6.989 documentos, 50.257 chunks de la estrategia `fixed_256_no_overlap_e5_v1`.
* Modelo de embeddings **local**: `intfloat/multilingual-e5-base`, 768 dimensiones; prefijo **`query: `** en consultas; se normaliza al codificar.
* `chunks.search_vector` **YA EXISTE** y está generada con `to_tsvector('pg_catalog.spanish', ...)` o `english` según el idioma. NO hay que volver a añadir la columna. Solo falta el índice GIN.
* HNSW elegido en Lab 9 §2: `chunks_embedding_hnsw_cosine_lab9`, `m=16`, `ef_construction=64`, consultas con `ef_search=20`; primero verificar que esté construido.
* `documents` es la unidad citable; sus `document_id` son estables.

## Instalación

Extraer el ZIP en la raíz del proyecto `Trabajo-BDA`: se añaden `scripts/`, `sql/`, `tests/`, `docs/`, `data/`. **No reemplaza** `sql/schema.sql` ni ningún script existente.

Configurar en **la misma consola**:

```powershell
$env:PGHOST = '127.0.0.1'
$env:PGPORT = '5432'
$env:PGDATABASE = 'bda_wikipedia_v5'
$env:PGUSER = 'postgres'
$env:PGPASSWORD = Read-Host 'Contraseña PostgreSQL'
```

Asegurar que `docker ps` muestra `bdav-pg`, y usar el entorno conda `Advanced_DBs`.

### 1. Comprobar índice HNSW y crear GIN

```powershell
docker exec bdav-pg psql -U postgres -d bda_wikipedia_v5 -c "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname='public' AND tablename='chunks' ORDER BY indexname;"
Get-Content .\sql\crear_indice_fts_lab9.sql -Raw | docker exec -i bdav-pg psql -U postgres -d bda_wikipedia_v5 -v ON_ERROR_STOP=1
python scripts/actualizar_schema_lab9.py
python scripts/verificar_fts_lab9.py
```

El primer comando debe mostrar **HNSW** y no IVFFlat. Si no está HNSW, **no se puede certificar** la prueba del fallo silencioso; reconstruirlo siguiendo Lab 9 §2 antes de esta parte, conservando el informe original (no borrar resultados). El archivo de creación GIN es idempotente. El script de modificación de schema crea `sql/schema.sql.antes_lab9.bak`; comprueba que en `schema.sql` aparece `CREATE INDEX ... gin (search_vector)`.

### 2. Pruebas estáticas de SQL y citas

```powershell
python -m unittest discover -s tests -p test_retriever_lab9.py -v
```

**Ojo:** estas pruebas no ejecutan consultas reales; los scripts siguientes validan con tu PostgreSQL.

### 3. Probar `retrieve()` en tres modos y los filtros

```powershell
python scripts/probar_retrieval_lab9.py --backend exact
python scripts/probar_retrieval_lab9.py --backend hnsw
```

El script prueba la misma pregunta ES y EN en modo `vector`, `fts` e `hybrid`, con filtro de tema, idioma y sin filtro. Para cada caso, compara los chunks devueltos por híbrido contra la **unión de los candidatos vectoriales y FTS**, con `candidate_k=50`, y falla si hay algún resultado híbrido externo a esa unión. Registra el informe en `results/lab9/rag/retrieval_smoke.json` (el segundo ensayo sobrescribiría el primero: usar `--out results/lab9/rag/retrieval_smoke_hnsw.json` para conservar ambos).

El FTS no traduce el texto: en la prueba EN→ES es posible que vectorial encuentre el documento y FTS no lo encuentre. Eso es una observación empírica, no una garantía.

Parámetros `retrieve()`:

```python
from retriever_lab9 import connect, retrieve
with connect() as db:
    r = retrieve(db, "¿Qué observatorio redescubrió Vyatkin?", k=10,
                 mode='hybrid', vector_backend='exact', candidate_k=50,
                 filters={'topic':'astronomia', 'language':'es'}, explain=True)
    for ch in r['results']:
        print(ch['document_id'], ch['title'], ch['score'])
```

Filtros permitidos: `language` (`es`/`en`), `topic` (`fisica`, `matematicas`, `quimica`, `astronomia`), `source_category` (cadena literal exacta), `word_count_min`, `word_count_max` (enteros). Los cinco se parametrizan mediante `%s`; están presentes en **ambas ramas** de RRF. SQL exacto usa `SET LOCAL enable_indexscan = off` y se ejecuta en una transacción, sin alterar configuración de otras sesiones. La opción `explain=True` guarda el plan de esa misma consulta y sesión. La opción `require_hnsw=True` detiene la prueba si el plan no contiene el índice seleccionado.

### 4. Fallo silencioso de HNSW al filtrar

```powershell
python scripts/diagnosticar_filtro_hnsw_lab9.py
```

Consulta con filtro `source_category = 'Category:Discoverers of chemical elements'` (~1,06 %). Para varias preguntas, intenta HNSW con `ef_search=20, iterative_scan=off`, verifica por `EXPLAIN` el índice real y compara con `strict_order, ef_search=200` si falta algún resultado. Si sigue devolviendo menos de `k=10`, consulta exacta para documentar un **fallback**. No inventa incidencias: si ninguna de las preguntas probadas experimenta fallo, devuelve `NO_SE_OBSERVO_EN_LAS_PREGUNTAS_PROBADAS` y habrá que ampliar el diagnóstico. Output: `results/lab9/rag/diagnostico_filtro_hnsw.json`.

Aun con el modo iterativo pueden existir límites de escaneo o un plan sin índice. La solución documentada por pgvector es `hnsw.iterative_scan = strict_order`, respaldada en 0.8.6; alternativamente aumentar `ef_search`, usar índice parcial o exacta según el filtro. Comparar número de resultados y latencia antes/después.

### 5. `answer()` con Ollama y cinco preguntas **reales** P01–P05

```powershell
ollama list
# Si no está el servidor iniciado en tu ordenador, inícialo según tu instalación.
$env:RAG_LLM_BASE_URL = 'http://127.0.0.1:11434/v1'
$env:RAG_LLM_MODEL = 'qwen3.5:4b'
python scripts/probar_piloto_lab9.py --backend exact --mode hybrid
```

Las cinco preguntas son las del piloto anterior, conservadas en `data/preguntas_piloto_lab9.csv`: 1904 Chemical Society, Observatorio de Ulugh Beg, Uraniborg, Severn and King Trial, Reysa Bernson. El script verifica si el documento de referencia aún pertenece al subcorpus compatible, ejecuta `answer()` y guarda respuesta, fuentes, números citados, IDs estables, latencias e inventadas en `results/lab9/rag/piloto_preguntas_5.json`. **La validación de que una cita realmente respalda el texto exige revisión humana; comprobar [1] sintácticamente no garantiza veracidad.**

Para otros modelos OpenAI-compatibles, configurar solo `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL` y, si es externa, `RAG_LLM_API_KEY` **por variables de entorno**. No incluir claves en el código ni subirlas a Git; antes de una API externa comprobar licencias de los textos, documentar proveedor/modelo/fechas y asegurar Ollama como alternativa local. Este proyecto puede completarse únicamente con Ollama.

El `build_context()` usa un límite conservador **de caracteres**, no un conteo exacto de tokens del LLM. Registrar esa simplificación y revisar si se produce truncamiento en contextos largos.

## Qué entregar / conservar

* `sql/schema.sql` actualizado y `sql/crear_indice_fts_lab9.sql`.
* `scripts/retriever_lab9.py`, `scripts/rag_lab9.py` y scripts de prueba.
* `results/lab9/rag/retrieval_smoke*.json` (3 modos, filtros, preguntas EN/ES).
* `results/lab9/rag/diagnostico_filtro_hnsw.json` con filtro, # resultados antes/después y remedio.
* `results/lab9/rag/piloto_preguntas_5.json` + revisión de citas.
* Evidencia de `EXPLAIN` exacto e índice en la **sesión de la consulta real** (para Lab 11).

## Cambios realizados a PostgreSQL

Solamente `CREATE INDEX ... USING GIN(search_vector)` y `ANALYZE chunks`. No se modifica la columna existente, la ingesta, los embeddings, el corpus ni el índice HNSW elegido. `scripts/actualizar_schema_lab9.py` afecta solo a tu copia local de schema.sql, con backup.

### Nota metodológica

Las preguntas piloto P01–P05 tienen documento de referencia en el corpus *anterior*, y el script comprueba su presencia en la BD final antes de generar la respuesta. **No se debe alterar el test definitivo del banco de 50 preguntas** para ajustar el RAG durante estas pruebas; el piloto es distinto del test.

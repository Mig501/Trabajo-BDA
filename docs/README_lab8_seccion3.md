# BDA — Lab 8, sección 3: baseline e ingesta idempotente

## Compatibilidad y requisitos

- PostgreSQL 17 + pgvector; **esquema de sección 2 ya ejecutado** en `bda_wikipedia`, y `sql/registrar_baseline.sql` aplicado.
- Fuente: `data/lab8/preparacion_v2/documentos_lab8.jsonl` (7.079 documentos, 51.251 chunks *estimados por tokens*, no necesariamente idénticos al recuento real por chunk).
- Modelo verificado por el usuario: `intfloat/multilingual-e5-base`, 768 dimensiones, max_seq_length=512, `query: ` y `passage: `.
- El texto del documento se guarda en `documents.clean_text`, el texto del chunk sin prefijo en `chunks.chunk_text`, y se genera el embedding únicamente de `passage: ` + chunk_text.
- Precisión: **no se debe ejecutar todavía la ingesta completa** hasta terminar la revisión de limpieza / calidad temática pendiente de la sección 1.

## Instalación

Extraer las carpetas `scripts`, `sql` y `docs` de este ZIP en la raíz de `Trabajo-BDA`. En el entorno Conda de BDA:

```powershell
python -m pip install "psycopg[binary]>=3.2" "sentence-transformers>=3.0"
```

Se requiere conectividad del host a PostgreSQL en Docker. Comprobar puerto publicado:

```powershell
docker port bdav-pg 5432
```

Configurar conexión libpq para esta sesión de PowerShell (ajustar `PGPORT` al publicado por Docker):

```powershell
$env:PGHOST = "127.0.0.1"
$env:PGPORT = "5432"
$env:PGDATABASE = "bda_wikipedia"
$env:PGUSER = "postgres"
$env:PGPASSWORD = Read-Host "Contraseña de PostgreSQL"
```

No guardar la contraseña en los scripts ni en Git.

## Paso A: muestra con idiomas proporcionados

No usar la muestra anterior de 80 documentos (40 ES, 40 EN): no representa la proporción del corpus. Este programa elige **240 documentos** de forma determinista, proporcional por `language × topic` (la proporción esperada es ~28% ES, 72% EN) directamente del mismo JSONL que se usará para la ingesta completa:

```powershell
python scripts/ingestar_lab8.py --mode sample --sample-size 240 --seed 42 --batch-size 32 --corpus data/lab8/preparacion_v2/documentos_lab8.jsonl --out results/lab8/ingesta
```

Salida: `results/lab8/ingesta/ingesta_sample_run_<ID>.json`; contiene muestra, recuentos, distribución de tokens por idioma, tiempos de chunking, embedding, base de datos, velocidad y tamaño PostgreSQL.

La carga inicial del modelo cuenta dentro del tiempo total de la **primera ejecución**. No repetirla antes de registrar sus resultados. Para comparar tiempos con `check_project.py`, tener en cuenta que aquel estimaba **solo** velocidad de embedding y aquí se incluye el proceso entero.

### Cómo se fragmenta

1. Tokenizar el documento completo con el tokenizador rápido real de E5, sin prefijo ni tokens especiales, y obtener offsets de caracteres.
2. Construir cortes de hasta 256 tokens totales, usando como punto inicial una ventana nominal de 252 tokens útiles. Cortar sobre el **texto limpio original**, sin reconstruirlo con `decode`.
3. Retokenizar **cada candidato real** con `passage: ` y tokens especiales, corrigiendo el extremo si fuera necesario; nunca exceder los 256 tokens.
4. Verificar que concatenar exactamente los textos de los chunks reproduce el documento sin pérdida, solapamiento ni reordenación de caracteres. Guardar `input_token_count` observado, no calculado teóricamente.
5. **Validación estricta:** TODOS los chunks excepto el último deben tener exactamente 256 tokens. Si alguno no alcanza esa longitud debido a una retokenización no habitual, el programa **se detiene** e informa del documento e índices problemáticos sin ingerir ese documento; hay que ajustar el algoritmo antes de completar el baseline. El informe también conserva `nonfinal_chunks_under_256` (debe ser 0).

**Cuidado:** el recuento anterior de 51.251 chunks se calculó usando `ceil(tokens_originales/252)` y **no** retokenizó cada texto final; el número almacenado puede variar ligeramente. El nuevo script mide cada chunk realmente enviado al encoder.

## Paso B: volver a ejecutar (idempotencia)

Ejecutar **exactamente el mismo comando** que en el paso A. No deberían insertarse nuevos documentos ni chunks, y no debería cargarse el modelo:

- Primera ejecución: `documents_inserted_this_run > 0`, `chunks_inserted_this_run > 0`.
- Segunda ejecución: `documents_inserted_this_run = 0`, `chunks_inserted_this_run = 0`, `seconds.embedding = 0`, `documents_skipped_this_run = 240`.
- El total `documents_selected` y `chunks_in_selection` debe coincidir en ambas ejecuciones.
- El tiempo total del segundo run debe ser mucho menor.

Cada documento se inserta con **su propia transacción**. Si se interrumpe el programa, la siguiente ejecución omite documentos completos y continúa con los restantes. `ON CONFLICT` usa las restricciones `documents_pkey` y `chunks_pkey` ya presentes en el esquema. Un SHA256 diferente bajo el mismo `document_id` produce un error explícito: nunca se sobrescribe silenciosamente.

## Paso C: consultas SQL de verificación

Desde PowerShell:

```powershell
docker cp .\sql\comprobar_ingesta_lab8.sql bdav-pg:/tmp/comprobar_ingesta_lab8.sql
docker exec bdav-pg psql -v ON_ERROR_STOP=1 -U postgres -d bda_wikipedia -f /tmp/comprobar_ingesta_lab8.sql
```

El resultado para `over_256` y `language_mismatch` debe ser **0**. `starts_with_passage_prefix` también debería ser 0 (aunque un documento genuino pudiera comenzar con ese texto). El SQL muestra las distribuciones por idioma, tamaños reales y logs.

## Paso D: ingesta completa — SOLAMENTE después de validar la limpieza

Con **el mismo archivo preparado validado** que se usó en la muestra, y sin editar los identificadores ni textos ya insertados:

```powershell
python scripts/ingestar_lab8.py --mode full --batch-size 32 --corpus data/lab8/preparacion_v2/documentos_lab8.jsonl --out results/lab8/ingesta
```

Si cambias la limpieza **después** de la muestra, no ejecutes `--mode full` sobre la misma base con textos diferentes. Antes decide una política de versionado o reconstruye una base de prueba limpia; el script impedirá por diseño sobrescribir hashes/documentos existentes. Evita ejecutar el full hasta cerrar la sección 1.

## Mediciones para el informe (Lab 8 §3.3)

- Documentos por idioma, chunks por idioma, media de chunks/documento.
- Tokens reales/chunk por idioma: mínimo, media, mediana, P95, máximo y chunks incompletos fuera de la última posición.
- Tiempo total de ingesta de la muestra, `seconds_chunking`, `seconds_embedding`, `seconds_database`, `seconds_model_load`.
- Velocidad de chunks nuevos/s, frente a la estimación del preflight (que es solo embeddings).
- Espacio esperado para vectores: `(4*768 + 8) * número_de_chunks` bytes, más otras columnas, overhead e índices. Comparar con `pg_relation_size`, `pg_total_relation_size` y `pg_database_size` después del full.
- `ingestion_runs` conserva las medidas de ejecuciones sucesivas y de la estrategia baseline para comparar con Lab 12.

## Limitación de las pruebas incluidas

`tests/test_chunking_lab8.py` usa un tokenizer rápido **simulado**, por lo que prueba la lógica de contigüidad, límites, muestra y hashes, pero no constituye una prueba de E5 real. Debes ejecutar los pasos A–C en tu ordenador. Este paquete se ha contrastado con los nombres y restricciones del `schema.sql` de la sección 2.

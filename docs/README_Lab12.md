# Lab 12 — ingesta y evaluación de experimentos

Este README describe cómo reproducir las dos evaluaciones obligatorias de Lab 12. Los experimentos se miden contra el baseline de búsqueda vectorial exacta. La búsqueda de los experimentos no usa un LLM.

## 1. Corpus de entrada

El corpus no se incluye en el ZIP de Ágora. Descarga `documentos_lab8.jsonl` desde la carpeta de Google Drive y guárdalo en esta ruta:

```text
data/lab8/preparacion_v5_compatible/documentos_lab8.jsonl
```

[Carpeta del corpus en Google Drive](https://drive.google.com/drive/folders/13M-0VokvNOg5fJbj1zL8RQOW7g_gcaoY?usp=drive_link)

La ingesta baseline tiene como ruta predeterminada `preparacion_v2`, por lo que el comando de este README especifica explícitamente el archivo `preparacion_v5_compatible`. Para comprobar el archivo descargado:

```powershell
Get-FileHash .\data\lab8\preparacion_v5_compatible\documentos_lab8.jsonl -Algorithm SHA256
```

Compara el SHA-256 completo, de 64 caracteres hexadecimales, con `input_sha256` del informe de la ingesta baseline guardado en `results/lab8/ingesta`. No uses un hash abreviado.

El enlace de Drive debe permitir lectura y descarga al profesor. Comprueba el acceso en una ventana privada antes de entregar.

## 2. Datos congelados

El evaluador utiliza los siguientes archivos de `data/lab10`:

```text
data/lab10/questions.csv
data/lab10/judgments.csv
data/lab10/unanswerable.csv
data/lab10/pool_runs.csv
data/lab10/changes.txt
```

`questions.csv` y `unanswerable.csv` permanecen congelados. `judgments.csv` conserva los juicios originales y añade al final los juicios manuales de los documentos nuevos. La versión final contiene 407 juicios. No vuelvas a ordenar ni editar las filas anteriores.

Para validar el estado extendido de los juicios, conserva también `results/lab12/frozen_reference.json` y `results/baseline` en sus rutas originales. El evaluador usa ese checkpoint para verificar el prefijo de juicios original y aceptar las filas añadidas.

## 3. Requisitos

- Python 3.12.
- PostgreSQL con pgvector y la base de datos `bda_wikipedia_v5`.
- Ollama y `qwen3.5:4b` solo para reproducir la generación de respuestas de Lab 11. Ollama no se necesita para evaluar los experimentos de recuperación de Lab 12.
- Dependencias Python `numpy`, `sentence-transformers` y `psycopg[binary]`.

Desde PowerShell, en la raíz del proyecto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy sentence-transformers "psycopg[binary]"
```

La primera ingesta puede descargar `intfloat/multilingual-e5-base` si el modelo no está en la caché.

## 4. PostgreSQL

Asegúrate de que PostgreSQL con pgvector está iniciado y que la base `bda_wikipedia_v5` está creada. Configura la conexión de Python con variables de entorno. Ajusta host, usuario y contraseña al entorno local y no guardes contraseñas en el repositorio.

```powershell
$env:PGHOST = "127.0.0.1"
$env:PGPORT = "5432"
$env:PGUSER = "<usuario-local>"
$env:PGPASSWORD = "<contraseña-local>"
$env:PGDATABASE = "bda_wikipedia_v5"
```

Si la base todavía no existe, créala y carga el esquema SQL del proyecto. Si ya existe, no ejecutes de nuevo una inicialización que pueda reemplazar datos.

```powershell
$env:PGDATABASE = "postgres"
createdb bda_wikipedia_v5
$env:PGDATABASE = "bda_wikipedia_v5"
psql -f sql/schema.sql
```

El conjunto de scripts SQL debe crear las tablas, restricciones, validación del presupuesto de tokens y estructuras de búsqueda usadas por el proyecto. La clave única de chunks es `(document_id, strategy_id, chunk_index)`, lo que permite almacenar las dos estrategias en `chunks`.

## 5. Ingestas

Ejecuta los comandos desde la raíz del proyecto. La primera ingesta carga el baseline completo desde el JSONL de Drive:

```powershell
python scripts/ingestar_lab8.py --mode full --corpus data/lab8/preparacion_v5_compatible/documentos_lab8.jsonl
```

Después carga la estrategia alternativa en la misma base, sin volver a insertar documentos:

```powershell
python scripts/ingestar_chunking_alternativo.py --mode full
```

El baseline usa `fixed_256_no_overlap_e5_v1`. La alternativa usa `fixed_256_overlap_64_e5_v1`, con chunks de hasta 256 tokens y solapamiento nominal de 64. La ingesta alternativa registrada contiene 63.895 chunks para los 6.989 documentos. El máximo medido es 256 tokens.

## 6. Evaluación

El evaluador usa búsqueda exacta y guarda la comprobación del baseline en `results/baseline_test`. Las evaluaciones finales se guardan en `results/crosslingual` y `results/chunking`. Ejecuta:

```powershell
python scripts/evaluar_lab12.py --configuration baseline-test
python scripts/evaluar_lab12.py --configuration crosslingual --adapter crosslingual_lab12 --change "Technique A: document-level ES/EN alternating reservations, question language first"
python scripts/evaluar_lab12.py --configuration chunking
```

La primera ejecución debe indicar que las 50 filas y las métricas del baseline son idénticas y que no hay pares sin juzgar. No sobrescribas `results/baseline`.

La técnica cruzada implementa la opción A. Ejecuta búsquedas vectoriales exactas por idioma y alterna documentos, empezando por el idioma de la pregunta. No usa las columnas `cross_lingual` ni `source_doc`, y no traduce preguntas. Por eso no se necesita `translations.csv`.

Después de cada evaluación experimental, revisa `unjudged.csv`. Los resultados finales se obtuvieron después de añadir manualmente los juicios nuevos, y esos archivos deben contener solo la cabecera. Cada carpeta experimental incluye `results_per_query.csv`, `metrics.csv`, `unjudged.csv`, `explain.txt` y `config.txt`.

## 7. Filtros

La columna `filters` de `data/lab10/questions.csv` contiene un objeto JSON. `{}` significa que no se aplica ningún filtro. Las claves admitidas son:

- `language`: `es` o `en`.
- `topic`: `fisica`, `matematicas`, `quimica` o `astronomia`.
- `source_category`: categoría de origen exacta.
- `word_count_min`: mínimo inclusivo de palabras, entero no negativo.
- `word_count_max`: máximo inclusivo de palabras, entero no negativo.

Se pueden combinar claves. El mínimo no puede superar el máximo. Por ejemplo:

```json
{"language":"es","topic":"fisica","word_count_min":1000,"word_count_max":1999}
```

## 8. Generación de respuestas de Lab 11

Las 15 respuestas de Lab 11 están guardadas en `results/baseline/answers.json`. Se generaron una sola vez con Ollama local y `qwen3.5:4b`. No vuelvas a generarlas para reproducir las evaluaciones de Lab 12. No se usó una API externa de LLM.

Si necesitas ejecutar Ollama para otra prueba, instala el modelo:

```powershell
ollama pull qwen3.5:4b
```

El endpoint debe apuntar a la dirección donde escuche Ollama. Ejemplo habitual:

```powershell
$env:RAG_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:RAG_LLM_MODEL = "qwen3.5:4b"
$env:RAG_LLM_API_KEY = "ollama"
```

En el entorno usado para esta ejecución se configuró el host que exponía Ollama en esa máquina. Si `127.0.0.1` no responde, sustituye la dirección por la que tenga configurada `OLLAMA_HOST`.

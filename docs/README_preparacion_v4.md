# Laboratorio 8 — Preparación v4 candidata (NO INGERIR)

## Objetivo

Corregir tres recortes del corpus Wikipedia científica sin modificar el corpus fuente, sin cambiar manualmente sus documentos ni reutilizar la base de datos que contiene la muestra **v2**. Las **77 exclusiones temáticas** siguen siendo **propuestas sin revisión humana**; v4 **no es definitiva**.

## Correcciones verificables

- `wiki:en:3628502` (Robert Evans): recuperar exclusivamente las cinco líneas `SN ...` del apartado `List of supernova discoveries` en la revisión original. Se conserva el encabezado `Photographic` y no se recupera `Books by Robert Evans` (bibliografía religiosa). Si los delimitadores o el número esperado de líneas SN cambian, aborta.
- `wiki:en:3543893` (Cheonsang Yeolcha Bunyajido): revertir la preservación de `See also`, pues mezclaba otra obra científica.
- `wiki:es:1618845` (Unus mundus): retirar el fragmento incompleto `Para Jung,` que precede a `Véase también`. Si no coincide, aborta. El artículo puede quedar excluido por bajar de las 250 palabras; esto aparecerá en la auditoría. No se inventa el final de la frase.
- `wiki:en:45520029` (The Maxwellians): dejar las reseñas bibliográficas fuera del texto principal. La decisión seguirá sujeta a revisión.
- Los otros recortes se cortan igual que en v2/v3; el CSV adjunto conserva las justificaciones y casillas de aprobación vacías.

## Ejecución (PowerShell, raíz de Trabajo-BDA)

Extraer el ZIP conservando `scripts/`, `docs/`, `tests/` y `decisiones_calidad_v4.csv` en la raíz del repositorio.

```powershell
python tests/test_prep_v4.py

python scripts/preparar_documentos_lab8_v4.py --corpus data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --decisions decisiones_calidad_v4.csv --apply-proposals --out data/lab8/preparacion_v4_candidata --expected-docs 6920 --require-source-sha256 3d77f55c37b794d6d29e937bcaa4cdcc7e015701456a0d853cfbafe9d8e383fb --min-words 250 --split-words 5000 --max-words 6000 --review-per-language 20 --ingest-per-stratum 10 --seed 42 --count-tokens --model intfloat/multilingual-e5-base

python scripts/comparar_corpus_lab8_v3_v4.py --before data/lab8/preparacion_v3_candidata/documentos_lab8.jsonl --after data/lab8/preparacion_v4_candidata/documentos_lab8.jsonl --out results/lab8/comparacion_v3_v4
```

No reutilizar carpetas de salida no vacías. El programa abortará. `--apply-proposals` es solo para producir un candidato de evaluación. **Omitirlo cuando se aplique exclusivamente una lista de decisiones humanas explícitas.**

## Archivos que revisar

- `data/lab8/preparacion_v4_candidata/resumen_preparacion.txt`
- `data/lab8/preparacion_v4_candidata/informe_preparacion.json`
- `results/lab8/comparacion_v3_v4/informe_diferencias.json`
- `data/lab8/preparacion_v4_candidata/exclusiones_propuestas_revision.csv`

**Puertas de calidad aún abiertas**: validar exclusiones temáticas, revisar los 40 comienzos/finales de control, y confirmar al menos tres metadatos independientes útiles para los filtros. El recuento final E5 debe confirmarse con el chunker real (retokenización), no solo el estimador.

## Estado de PostgreSQL

NO ejecutar `ingestar_lab8.py --mode full` contra la base `bda_wikipedia`: contiene registros v2. Al aprobar corpus v4, crear una base nueva bajo otro nombre o recrear conscientemente la anterior tras guardar mediciones; repetir smoke tests de la nueva muestra y solo después ingestar el resto. Revisar referencias golden de documentos divididos cuyos IDs hayan cambiado.

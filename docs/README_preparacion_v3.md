# Lab 8 BDA — Corpus documental v3 (CANDIDATO, NO INGERIR)

## Punto de partida

- Corpus fuente: `data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl` (6.920 artículos; SHA256 `3d77f55c37b794d6d29e937bcaa4cdcc7e015701456a0d853cfbafe9d8e383fb`).
- Corpus preparado v2: `data/lab8/preparacion_v2/documentos_lab8.jsonl` (7.079 documentos, SHA256 `093d1934776157ce64dfd2e9628ee82fa1e03a4af1aaaee60ac1c7b21cb24f03`).
- PostgreSQL contiene una MUESTRA v2 de 240 documentos: **NO tocar ni completar la ingesta sobre la BD actual antes de decidir la versión definitiva.**

## Qué cambia frente a v2

1. Los encabezados que quedan literalmente al final sin contenido (`Gallery`, `List of discovered minor planets`, `Lista de ediciones`, `Appointments`) se eliminan solo si aparecen como última línea aislada.
2. CSV de decisiones con 98 casos detectados. Las 77 entradas catalogadas como posibles personajes ficticios aparecen como **propuesta `EXCLUIR`**, no como verdad comprobada. `Mrs. Miniver's problem` se propone `CONSERVAR` porque es un problema matemático, aunque mencione un personaje ficticio.
3. En dos artículos se propone `PRESERVAR_APENDICE` porque las secciones cortadas pueden contener datos científicos: `Robert Evans (astronomer)` (lista de supernovas) y `Cheonsang Yeolcha Bunyajido` (descripciones históricas). Esto conserva TODO el apéndice, por lo que hay que validar que no introduzca exceso de bibliografía irrelevante.
4. Otros 18 recortes grandes quedan **pendientes de revisión**. Evitar concluir que eliminaciones grandes son correctas por defecto.
5. Los IDs, hashes, reglas de división, aleatoriedad y campos existentes siguen la v2 en los documentos no modificados. La v3 registra las propuestas y obliga a comparar diferencias antes de aprobarlas.

`--apply-proposals` **aplica las propuestas para generar un candidato v3**, incluso cuando la columna `decision` está vacía. No significa que hayan sido validadas. Si se omite, solamente se aplican decisiones explícitas de `decision` y la limpieza segura de encabezados finales.

## Ejecutar la v3 (PowerShell, desde la raíz del repositorio)

Extraer el ZIP, dejando `scripts/...`, `docs/...` y `decisiones_calidad_v3.csv` en raíz de Trabajo.

```powershell
python scripts/preparar_documentos_lab8_v3.py --corpus data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --decisions decisiones_calidad_v3.csv --apply-proposals --out data/lab8/preparacion_v3_candidata --expected-docs 6920 --require-source-sha256 3d77f55c37b794d6d29e937bcaa4cdcc7e015701456a0d853cfbafe9d8e383fb --min-words 250 --split-words 5000 --max-words 6000 --review-per-language 20 --ingest-per-stratum 10 --seed 42 --count-tokens --model intfloat/multilingual-e5-base
```

**No se debe reutilizar una carpeta de salida existente**: el programa aborta si ya contiene archivos para prevenir mezclas de versiones. Usa un nombre nuevo si repites el proceso, o elimina la salida provisional previa deliberadamente.

Comparar v2/v3:

```powershell
python scripts/comparar_corpus_lab8_v2_v3.py --before data/lab8/preparacion_v2/documentos_lab8.jsonl --after data/lab8/preparacion_v3_candidata/documentos_lab8.jsonl --out results/lab8/comparacion_v2_v3
```

## Resultados para revisar

- `data/lab8/preparacion_v3_candidata/resumen_preparacion.txt`
- `data/lab8/preparacion_v3_candidata/informe_preparacion.json`
- `results/lab8/comparacion_v2_v3/informe_diferencias.json`
- `results/lab8/comparacion_v2_v3/diferencias_v2_v3.csv`
- `decisiones_calidad_v3.csv` (propuestas y columna `decision`, inicialmente vacía)
- La revisión previa de 40 documentos y las 18 eliminaciones importantes que aún no están aprobadas.

La **estimación** de chunks en `informe_preparacion.json` se hace con tokenización base y slicing; la **cantidad definitiva** se determinará con el chunker de ingesta real, que comprueba retokenización. Comprobar que español e inglés representan al menos 20 %.

## Cómo dar decisiones explícitas

Editar `decisiones_calidad_v3.csv` y rellenar `decision` en los casos contrastados:
- `EXCLUIR`: excluir el artículo completo por irrelevancia, con evidencia.
- `CONSERVAR`: conservar el artículo y su comportamiento de limpieza v2.
- `PRESERVAR_APENDICE`: no recortar el apéndice de ese artículo; revisar bibliografía sobrante.
- `REVISAR_RECORTE`: seguirá marcado como pendiente.

Para que la columna `decision` sea la única fuente de verdad, **omitir `--apply-proposals`** en una nueva ejecución v3 en otra carpeta. Los 98 casos se deben revisar; el programa informa cuántos quedan pendientes.

## Estado de la base de datos

NO ejecutar `ingestar_lab8.py --mode full` sobre el candidato. Antes:
1. Corregir/verificar los recortes y exclusiones propuestas y cerrar revisión de 40 inicios/finales.
2. Congelar JSONL definitivo y registrar SHA256.
3. Revisar qué IDs y textos cambian; adaptar las preguntas golden que dependan de IDs de partes.
4. Crear una base nueva para el corpus definitivo o vaciar explícitamente la muestra v2 con un procedimiento de reinicio del esquema comprobado; no mezclar v2/v3 (la idempotencia no actualiza documentos existentes).
5. Repetir la ingesta de muestra, self-retrieval/prefix tests/SQL sanity, luego la ingesta completa.

La salida es deliberadamente `CORPUS_V3_PROVISIONAL_NO_INGERIR`, aun cuando todos los archivos se hayan generado sin errores.

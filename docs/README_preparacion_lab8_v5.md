# Laboratorio 8 (BDA): preparación v5 candidata

## Cambios sobre v4

- Añade **3 exclusiones propuestas** de la muestra aleatoria: *Wendy Simms*, *Jeffrey Epstein* e *I. C. Vissarion*, al listado de 77 propuestas anteriores. **Las 80 siguen sin aprobación humana** (columna `decision` vacía). Ejecutar `--apply-proposals` produce un corpus candidato, no uno certificado.
- Retira solo encabezados **finales y aislados**, como `Notas y referencias` y la secuencia final `Sedes / Futuras / Anteriores`.
- Evita separar un párrafo introductorio que acaba en `:` de la lista del siguiente segmento citable si se puede mover el párrafo íntegro respetando mínimo y máximo. Incluye regresión para *Hipatia*.
- Mantiene la recuperación controlada de las cinco entradas de supernovas de *Robert Evans* y la corrección conservadora del fragmento final incompleto de *Unus mundus*.
- Mantiene el baseline **256 tokens totales E5, overlap 0**. El cambio de límites de partes NO altera la estrategia de chunking.
- No modifica `schema.sql` ni la BD. Con v5, los registros ya ingeridos de v2 deben reconstruirse en **otra base o tras reinicialización consciente**, porque existen textos e IDs diferentes.

## Pruebas

```powershell
python tests/test_prep_v5.py
```

## Generación del candidato v5

```powershell
python scripts/preparar_documentos_lab8_v5.py --corpus data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --decisions decisiones_calidad_v5.csv --apply-proposals --out data/lab8/preparacion_v5_candidata --expected-docs 6920 --require-source-sha256 3d77f55c37b794d6d29e937bcaa4cdcc7e015701456a0d853cfbafe9d8e383fb --min-words 250 --split-words 5000 --max-words 6000 --review-per-language 20 --ingest-per-stratum 10 --seed 42 --count-tokens --model intfloat/multilingual-e5-base
```

## Comparación

```powershell
python scripts/comparar_corpus_lab8_v4_v5.py --before data/lab8/preparacion_v4_candidata/documentos_lab8.jsonl --after data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/comparacion_v4_v5
```

## Tres metadatos suficientes para el esquema actual

Los campos `topic` (disciplina científica), `source_category` (categoría de Wikipedia) y `word_count` (número de palabras, entero) son **tres metadatos distintos**, además de `language`, presentes en todos los documentos y ya soportados por el esquema SQL. La fuente de `topic` es la selección temática del corpus; `source_category` proviene del descubrimiento de Wikipedia; `word_count` es calculado tras la limpieza. Hay filtros con distinta selectividad por `topic` y `source_category`; `word_count` permite filtrar documentos extensos/cortos. Se mantiene `source_categories` como atributo opcional multi-valor. Esto satisface literalmente el mínimo de 3 campos, pero **no equivale a metadatos históricos enriquecidos**. `entity_type`, `country`, `citizenship`, `birth_year` quedan `NULL` de forma deliberada hasta verificar fuentes; no deben inventarse para desbloquear la ingesta.

## Puerta de calidad aún pendiente

- Revisar/aceptar las 80 exclusiones propuestas; las etiquetas recomendadas **no son validación humana**.
- Revisar los 40 documentos de control, especialmente otras entradas fuera de tema, bibliografías y relevancia histórica.
- Recalcular los chunks y la selectividad de filtros sobre v5; comprobar >1000 docs, cada idioma >20% del total de chunks y el objetivo deseable de 50000 chunks.
- NO ingerir v5 sobre la base que contiene v2. Guardar `informe_preparacion.json`, SHA256 y `informe_diferencias.json`.

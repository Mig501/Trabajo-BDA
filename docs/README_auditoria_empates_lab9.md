# Lab 9 · Auditar la referencia exacta antes de crear índices

## Motivo

La sección 1 generó correctamente 200 consultas (146 EN, 54 ES), 200 top-10 exactos y tiempos exactos (mediana 82.328 ms, p95 89.009 ms). No obstante, se registraron **tres ejecuciones con cambios en el conjunto top-10**. PostgreSQL no garantiza un orden estable entre filas con la misma distancia si solo se especifica `ORDER BY embedding <=> ...`.

Este diagnóstico **no sustituye** la muestra ni las latencias. Compara los top-10 almacenados con una ordenación EXACTA determinista (por distancia y después clave compuesta) y analiza el corte entre los puestos 10 y 11. Si los resultados originales son compatibles, crea otro ground truth fijo para los experimentos posteriores, preservando el original como evidencia.

## Instalación

Descomprimir en la raíz de Trabajo-BDA; añadirá `scripts/auditar_empates_referencia_lab9.py` y `tests/test_auditar_empates_referencia_lab9.py`.

## Prueba rápida

```powershell
python tests/test_auditar_empates_referencia_lab9.py
```

## Requisitos

- Conexión PostgreSQL en variables PGHOST, PGPORT, PGDATABASE=bda_wikipedia_v5, PGUSER y PGPASSWORD.
- 4 archivos de la sección 1 existentes en `results/lab9/indices/referencia_exacta/`.
- **Todavía sin índices ANN**, para garantizar búsqueda exacta.
- Los 50.257 chunks de la misma estrategia que cuando se tomó la muestra.

## Ejecución

```powershell
python scripts/auditar_empates_referencia_lab9.py --ref-dir results/lab9/indices/referencia_exacta --out results/lab9/indices/auditoria_empates
```

Tarda aproximadamente lo que una pasada de 200 búsquedas exactas. No escribe en PostgreSQL, no recalcula embeddings, ni modifica los cuatro archivos originales.

## Resultados

1. `informe_empates_referencia.json`: índices de consultas variables, distancia en posiciones 10 y 11, coincidencias con referencia anterior y casos sospechosos.
2. `ground_truth_exacto_k10_estable.json`: referencia fija por **distancia y clave compuesta**; solo se genera si los antiguos top-10 son compatibles con esta referencia, permitiendo empates o cuasi-empates a tolerancia 1e-10.

Si hay discrepancias no justificadas, el programa emite `REQUIERE_REVISION` y no genera nueva referencia; **no empezar los índices** hasta analizar el motivo.

## Metodología futura de índices

- En IVFFlat/HNSW usar `ORDER BY embedding <=> %s::vector LIMIT 10` y el mismo filtro fijo por estrategia.
- No añadir las columnas clave al `ORDER BY` de las consultas ANN, porque se puede impedir el uso del índice vectorial; verificar siempre `EXPLAIN`.
- Calcular recall@10 como intersección de las 10 claves devueltas por índice y los 10 resultados de `ground_truth_exacto_k10_estable.json`, dividido por 10. Indicar en el informe la presencia de empates de distancia; si afectan a recall, informar adicionalmente una métrica tolerante a empates.
- El tiempo exacto de referencia sigue siendo mediana **82.328 ms** (p95 **89.009 ms**), excluyendo el calentamiento.

## Nota

La discrepancia de tres ejecuciones NO implica por sí sola que falten chunks, que los embeddings estén mal ni que la búsqueda aproximada sea defectuosa. El diagnóstico permite distinguir si realmente hay empates o si hay otras incoherencias.

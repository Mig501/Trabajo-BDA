# Lab 9 §3.3 — Diagnóstico corregido de HNSW con filtro

## Motivo

La consulta original de `retriever_lab9.py` usa JOIN de `chunks` y `documents` para `source_category`. El planificador eligió `documents_pkey` y `chunks_pkey` aun con `enable_seqscan = off`. La función `retrieve(... require_hnsw=True)` se detiene correctamente: no debemos llamar a ese plan HNSW.

## Qué cambia

Se sustituye **solo** `scripts/diagnosticar_filtro_hnsw_lab9.py`, sin tocar `retriever_lab9.py`, los documentos, chunks, esquema ni índices.

El nuevo script compara dos casos separados:
1. **Plan natural:** ejecuta `retrieve()` como antes, pero con `require_hnsw=False`, y registra qué índice utiliza PostgreSQL. Si usa B-tree, no lo cuenta como HNSW.
2. **HNSW experimental:** usa un SQL de diagnóstico con filtro de categoría como subconsulta escalar correlacionada sobre `documents`. Las opciones `enable_seqscan=off` y `enable_sort=off` se aplican SOLO a la transacción. El plan `EXPLAIN` debe mostrar `chunks_embedding_hnsw_cosine_lab9`; de lo contrario, no se acepta ninguna medición como HNSW. A continuación compara `ef_search=20` sin escaneo iterativo frente a `ef_search=200` con `hnsw.iterative_scan=strict_order`.

**IMPORTANTE:** el SQL y las opciones de planificación son especiales para provocar/aislar el comportamiento del índice. Su latencia no representa la del plan normal de producción, y no reemplaza los benchmarks del apartado 2. Si el remedio sigue sin devolver k resultados o PostgreSQL sigue sin usar HNSW, el programa lo documenta sin afirmar éxito.

## Instalación

Desde la carpeta raíz `Trabajo-BDA`, antes de extraer el ZIP:

```powershell
Copy-Item .\scripts\diagnosticar_filtro_hnsw_lab9.py .\scripts\diagnosticar_filtro_hnsw_lab9_anterior.py
```

Extraer los directorios `scripts`, `tests`, `docs` del ZIP en la raíz y sustituir únicamente el archivo `scripts/diagnosticar_filtro_hnsw_lab9.py`.

Verificar (sin conexiones):

```powershell
python tests/test_diagnostico_filtro_hnsw_lab9.py
```

Ejecutar (con PostgreSQL `bda_wikipedia_v5`, HNSW instalado, entorno de variables PG configurado):

```powershell
python scripts/diagnosticar_filtro_hnsw_lab9.py --out results/lab9/rag/diagnostico_filtro_hnsw_corregido.json
```

El JSON conserva el plan natural y los `EXPLAIN` de HNSW (antes y después), número de resultados y configuración. Los originales no se sobrescriben.

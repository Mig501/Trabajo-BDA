# Lab 9, sección 2 — Experimentos de índices sobre todo el corpus v5 compatible

**No requiere paquetes nuevos:** Python `psycopg` del entorno `Advanced_DBs`.

## Datos inmutables de partida

- PostgreSQL `bda_wikipedia_v5`: `public.chunks`, **50.257** embeddings de 768 dimensiones (5.033 docs EN, 1.956 ES).
- Estrategia: `fixed_256_no_overlap_e5_v1`; distancia coseno `<=>`; opclass `vector_cosine_ops`.
- Muestra de **200 consultas fijas** (146 EN, 54 ES, semilla 42): `results/lab9/indices/referencia_exacta/muestra_consultas_200.json`.
- Ground truth exacto y desempate auditado: `results/lab9/indices/auditoria_empates/ground_truth_exacto_k10_estable.json`.
- Auditoría: una consulta (138) tiene empate exacto en la frontera top-10. El script registra recall estricto (principal) y otro ajustado (complementario).
- Baseline exacto: mediana **82,328 ms**, p95 **89,009 ms** sobre 4 pasadas (la primera de calentamiento).
- **No regenere los archivos de sección 1 ni el corpus.**

## Parámetros que proceden de pgvector

- IVFFlat: para hasta 1.000.000 filas, `lists ≈ rows/1000`; `50257/1000 = 50,257`, `lists=50`; primera evaluación `probes ≈ sqrt(50) ≈ 7`.
- HNSW: `m=16` y `ef_construction=64` por defecto. Los valores de búsqueda incluyen `ef_search=40` por defecto, además de menores y mayores.
- Objetivo primario: recall@10 estricto **>=0.95** respecto a los mismos resultados exactos.

## Pasos previos (PowerShell desde la raíz de Trabajo-BDA)

```powershell
$env:PGHOST = "127.0.0.1"
$env:PGPORT = "5432"
$env:PGDATABASE = "bda_wikipedia_v5"
$env:PGUSER = "postgres"
$env:PGPASSWORD = Read-Host "Contraseña de PostgreSQL"

docker inspect bdav-pg --format '{{.HostConfig.ShmSize}}'
docker exec bdav-pg psql -U postgres -d bda_wikipedia_v5 -c "SHOW maintenance_work_mem;"
python tests/test_experimentos_indices_lab9.py
```

Compruebe que Docker tiene al menos ~1 GiB de `--shm-size` antes de usar `--maintenance-mb 512`. La guía usa 2 GiB de shm, pero **compruébelo realmente en su contenedor**. También debe haber RAM disponible. El script sube `maintenance_work_mem` **solo para su sesión de construcción** y captura el aviso HNSW `graph no longer fits ... after N tuples` si aparece.

## Secuencia de experimentos fiable

**IMPORTANTE: en la misma tabla, ambos índices tienen el mismo operador coseno.** Si coexisten, el planificador puede elegir uno u otro y atribuir incorrectamente sus latencias. Para impedirlo, el programa exige **exactamente un índice ANN durante cada benchmark**, y comprueba el `EXPLAIN` de las 200 consultas para cada valor.

### 1. Construir primero HNSW

```powershell
python scripts/experimentar_indices_lab9.py --phase build --kind hnsw --maintenance-mb 512
```

Para observar el avance en otra consola:

```powershell
docker exec bdav-pg psql -U postgres -d bda_wikipedia_v5 -c "SELECT phase, tuples_done, tuples_total, blocks_done, blocks_total FROM pg_stat_progress_create_index;"
```

No cerrar la ventana que construye HNSW. Si sale el aviso de `maintenance_work_mem`, no es un fallo y el script lo guarda.

### 2. Medir HNSW mientras es el único índice ANN

```powershell
python scripts/experimentar_indices_lab9.py --phase benchmark --kind hnsw
```

Valores probados en orden: `ef_search` 10, 20, 30, 40, 60, 80, 120, 160, 240, 400, **parando tras al menos dos valores y el primero que alcanza 0,95**, para evitar pruebas innecesarias. Usar `--full-sweep` *desde el principio* si desea medirlos todos. No se sobrescriben resultados existentes.

### 3. Retirar temporalmente HNSW (sin borrar chunks)

**Solo después de comprobar que** `resumen_hnsw.json` se generó correctamente:

```powershell
python scripts/experimentar_indices_lab9.py --phase drop --kind hnsw --confirm-drop
```

Se elimina exclusivamente el índice `chunks_embedding_hnsw_cosine_lab9`; se conservan el corpus y las mediciones de HNSW. Para volver a tener HNSW si resulta elegido al final, habrá que reconstruirlo.

### 4. Construir y medir IVFFlat con `lists = 50`

```powershell
python scripts/experimentar_indices_lab9.py --phase build --kind ivfflat
python scripts/experimentar_indices_lab9.py --phase benchmark --kind ivfflat
```

Barrido `probes`: 7, 10, 14, 20, 28, 35, 42 y 49, terminando tras alcanzar `recall@10 >= 0.95` y al menos dos valores. **Nunca** probar `probes=50` como medición ANN; igualar `lists` puede provocar que el planificador abandone el índice.

### 5. Comparar y decidir (antes de borrar cualquier otro índice)

```powershell
python scripts/experimentar_indices_lab9.py --phase compare
```

Genera `comparativa_indices_lab9.json` y `comparativa_indices_lab9.md`, con búsqueda exacta, IVFFlat y HNSW a recall comparable. Los barridos completos están en `resumen_*.json` y los tiempos individuales en `latencias_*.csv`. El informe incluye tiempo de construcción, tamaño, latencia, recall estricto y recall tolerante con el empate auditado.

### 6. Dejar instalado solo el índice elegido

Si se elige IVFFlat: se deja el índice IVFFlat actual.

Si se elige HNSW, retirar el IVFFlat ya medido y reconstruir HNSW, **usando una carpeta nueva para no pisar el tiempo de construcción original**:

```powershell
python scripts/experimentar_indices_lab9.py --phase drop --kind ivfflat --confirm-drop
python scripts/experimentar_indices_lab9.py --phase build --kind hnsw --maintenance-mb 512 --out results/lab9/indices/reconstruccion_hnsw
```

La comparación se mantiene registrada en la carpeta original. Si no se elige ningún índice, se puede retirar IVFFlat después de comparar.

### 7. Demostrar exact search pese a que exista un índice ANN

```powershell
python scripts/experimentar_indices_lab9.py --phase exact-check
```

Ejecuta `BEGIN; SET LOCAL enable_indexscan=off; SET LOCAL enable_bitmapscan=off; EXPLAIN ...; SELECT ...; ROLLBACK;` en **la misma conexión y transacción**, y verifica que el plan no tenga un índice ANN. Guarda `comprobacion_busqueda_exacta_con_indice.json`. Para la evaluación del Lab 11, habrá que hacer `SET LOCAL` y `EXPLAIN` en la conexión real de evaluación, no confiar solo en una comprobación manual anterior.

## Metodología y precauciones

- La consulta SQL es **idéntica** a la de sección 1: `WHERE strategy_id = ... ORDER BY embedding <=> %s::vector LIMIT 10`, y las 200 consultas conservan su orden. No se añade segundo criterio de orden al benchmark ANN.
- Antes de medir cada parámetro, se verifica **EXPLAIN para las 200 consultas** sin forzar al planificador. Si alguna no usa el índice requerido, el parámetro queda `PLAN_NO_USA_INDICE`, no se le atribuye una latencia ANN falsa. La comparación solo considera medidas reales de índice.
- Se cronometra la ejecución de `SELECT` + transferencia `fetchall()`, no la carga previa del vector de la consulta. Primera pasada de calentamiento, siguientes tres medidas, mediana y p95 sobre ejecuciones medidas.
- `recall_at_10` principal es el solapamiento de identificadores frente al top-10 exacto fijo; el segundo valor tolera únicamente vecinos con distancia empatada en la consulta 138. El recall ANN **no equivale a calidad de respuesta RAG**.
- Los índices se construyen sobre las **50.257 filas**, sin reducir el corpus.
- No ejecutar dos benchmarks o una construcción y un benchmark simultáneamente: CPU, disco y caché distorsionarían la latencia.
- El tiempo de construcción medido es específico de la configuración de memoria y hardware del equipo. No es un valor universal.

## Resultado de cada fase

| Fase | Archivo |
|---|---|
| Build HNSW | `results/lab9/indices/experimentos/construccion_hnsw.json` |
| Benchmark HNSW | `.../resumen_hnsw.json`, `.../latencias_hnsw.csv` |
| Build IVFFlat | `.../construccion_ivfflat.json` |
| Benchmark IVFFlat | `.../resumen_ivfflat.json`, `.../latencias_ivfflat.csv` |
| Comparativa | `.../comparativa_indices_lab9.json` y `.md` |
| Exact check | `.../comprobacion_busqueda_exacta_con_indice.json` |

**Fuentes:** [pgvector README oficial](https://github.com/pgvector/pgvector#hnsw), [IVFFlat](https://github.com/pgvector/pgvector#ivfflat), [Exact Search](https://github.com/pgvector/pgvector#monitoring).

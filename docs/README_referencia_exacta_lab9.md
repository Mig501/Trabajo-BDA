# BDA · Laboratorio 9 · Sección 1

## Lo que hace

- **No crea índices, no inserta documentos, no modifica PostgreSQL.**
- Confirma que está conectando a `bda_wikipedia_v5` y que no existen índices HNSW/IVFFlat en `public.chunks`.
- Selecciona de manera reproducible (semilla 42) **200 chunks**, 146 inglés y 54 español según el corpus actual, sin reemplazo.
- Extrae sus embeddings **ya almacenados** (convención `passage:`; no hace llamadas a Hugging Face).
- Recupera los **10 vecinos exactos** por distancia coseno `<=>` sin índices y los guarda como referencia invariable.
- Ejecuta por defecto **cuatro pasadas** de las mismas 200 consultas; descarta los tiempos de la primera, informa mediana y p95 de las otras tres, y registra cada latencia.
- Comprueba que las consultas medidas posteriormente devuelven el mismo conjunto top10 que la referencia. Si hay variaciones, advierte de empates o falta de estabilidad.

## Instalación

Extraer el ZIP en la raíz del proyecto `Trabajo-BDA`: copia `scripts/` y `tests/`, sin sustituir el código existente del laboratorio 8.

### Pruebas sin base de datos

```powershell
python tests/test_preparar_referencia_exacta_lab9.py
```

### Configurar conexión en la ventana de PowerShell

```powershell
$env:PGHOST = "127.0.0.1"
$env:PGPORT = "5432"
$env:PGDATABASE = "bda_wikipedia_v5"
$env:PGUSER = "postgres"
$env:PGPASSWORD = Read-Host "Contraseña de PostgreSQL"
```

### Ejecutar

```powershell
python scripts/preparar_referencia_exacta_lab9.py --out results/lab9/indices/referencia_exacta --seed 42 --sample-size 200 --k 10 --passes 4
```

Archivos generados:

1. `muestra_consultas_200.json`: las claves compuestas y los idiomas de las 200 consultas, con hashes de inventario y muestra.
2. `ground_truth_exacto_k10.json`: lista de 10 vecinos por consulta, cada uno identificado por `document_id`, `strategy_id`, `chunk_index`, y distancia exacta.
3. `latencias_exactas.csv`: cada consulta de cada pasada; primera pasada marcada como calentamiento.
4. `resumen_busqueda_exacta.json`: total, reparto de idiomas, medianas, percentil 95, anomalías y metodología.

## Importante para los índices de la sección 2

- **No se deben regenerar ni cambiar las 200 claves ni los 10 resultados exactos guardados.**
- Una vez creados HNSW/IVFFlat, cualquier repetición de la búsqueda exacta con una índice existente requiere deshabilitar su uso solo dentro de la sesión de medida (`SET LOCAL enable_indexscan = off`) o quitar temporalmente el índice. La comparación debe usar estas mismas claves y el operador `<=>`.
- No mezclar esta medida de recall@10 contra vecinos exactos con las anotaciones de relevancia del golden set de la sección 11.
- La referencia con chunks de pasaje es una **aproximación técnica**, no una medida representativa de preguntas de usuarios.

## Advertencias

- **Ninguna fila se escribe en PostgreSQL**; `SET default_transaction_read_only = on` se aplica a la conexión.
- Los archivos existentes se protegen frente a sobrescritura; usa `--overwrite` solo de forma consciente o especifica otra carpeta de salida para una nueva ejecución.
- Si hay embeddings repetidos, el autovecino no tiene por qué ser el primero ni los empates del límite top10 perfectamente estables; se registran advertencias.
- La latencia registrada incluye el tiempo cliente-servidor de `execute` y `fetchall`, y excluye la obtención inicial de los vectores, igual que deberá hacerse en las comparaciones de índices posteriores.

# BDA · Lab 8 · Reparación del chunking fijo sin modificar el corpus

## Motivo

La ingesta v5 se detuvo al encontrar `wiki:en:11757994` (Yamabe problem) con un chunk **interior** de 255 tokens reales. La retokenización de los cortes de SentencePiece puede provocar estos resultados aunque el cálculo nominal sea 252 tokens útiles. **No se debe eliminar la aserción, rellenar artificialmente el texto ni modificar el JSONL congelado.**

## Qué contiene el paquete

- `scripts/ingestar_lab8.py`: el script original del Lab 8 con reparación **local y conservadora** de límites y modo `preflight`.
- `tests/test_reparacion_chunking_lab8.py`: pruebas sin base de datos, con tokenizador simulado.

La reparación únicamente se activa si la rutina previa produce chunks interiores de menos de 256 tokens. Busca cortes alternativos cerca de las fronteras afectadas y exige:

1. Todos los chunks interiores = **256 tokens al retokenizar** con `passage: ` y tokens especiales.
2. Chunk final entre 1 y 256 tokens.
3. Concatenación idéntica al documento de origen: **sin eliminar, añadir ni duplicar caracteres**.
4. No solapamiento.

Si no encuentra solución, se detiene y explica el documento: nunca registra un chunk incorrecto en PostgreSQL.

## Instalación, desde Trabajo-BDA (PowerShell)

Haz primero una copia del script que estás usando:

```powershell
Copy-Item .\scripts\ingestar_lab8.py .\scripts\ingestar_lab8_antes_reparacion.py
```

Descomprime el ZIP en la raíz del proyecto y permite sustituir `scripts/ingestar_lab8.py`.

### Pruebas sin PostgreSQL

```powershell
python tests/test_reparacion_chunking_lab8.py
```

Espera `TESTS REPARACIÓN CHUNKING LAB8: OK`.

### Primero: verificar SOLO el documento que falló

```powershell
python scripts/ingestar_lab8.py --mode preflight --only-document wiki:en:11757994 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_v5
```

Debe terminar `PREFLIGHT: OK`, `errores: 0`. El informe JSON muestra si se reajustó el corte.

### Después: verificar todo el corpus sin ingerir ni generar embeddings

```powershell
python scripts/ingestar_lab8.py --mode preflight --progress-every 250 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_v5
```

Solo si termina `PREFLIGHT: OK` y `errores: 0` pasa a la reanudación. Guarda `results/lab8/preflight_v5/preflight_chunking_full.json` para tu informe.

### Reanudar la ingesta

En la **misma sesión donde ya configuraste `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`**, asegúrate de apuntar a v5:

```powershell
$env:PGDATABASE = "bda_wikipedia_v5"
python scripts/ingestar_lab8.py --mode full --batch-size 32 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/ingesta_v5
```

Los documentos ya completados se omiten, sin recalcular sus embeddings. El intento fallido queda registrado como `failed` en `ingestion_runs`, mientras que los documentos confirmados antes del fallo permanecen en la base de datos. **No borres la base ni cambies el SHA256 del corpus.**

## Alcance de las pruebas

El código pasa comprobaciones sintácticas y pruebas offline con un tokenizador simulado; **no se ha podido ejecutar con el tokenizador real E5 ni tu corpus v5 en este entorno**. La validación empírica debe hacerse con los dos comandos `preflight`. Si alguno falla, comparte el `preflight_chunking_full.json` y no reanudes todavía la ingesta.

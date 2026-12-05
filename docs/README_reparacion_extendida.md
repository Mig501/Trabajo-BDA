# Lab 8 · Reparación ampliada del chunking fijo E5

## Motivo

La auditoría completa de `documentos_lab8.jsonl` de v5 identificó **3 documentos sin partición exacta** en la rutina de reparación local:

- `wiki:en:33888515` (chunk interior 3)
- `wiki:en:49649202` (chunk interior 0)
- `wiki:es:7331999` (chunk interior 0)

La reparación local explora pequeñas ventanas (hasta ±320 caracteres y 32 alternativas). **No demostrar que existe una solución dentro de la ventana no significa demostrar que sea imposible**. La nueva versión mantiene la rutina original y, solo cuando esa falla, prueba una búsqueda global acotada con múltiples alternativas.

## Garantías

El programa continúa exigiendo que:

1. Cada chunk **interior** contenga exactamente 256 tokens medidos con `passage: ` y tokens especiales.
2. El último chunk tenga entre 1 y 256 tokens.
3. La concatenación del texto de los chunks reproduzca el texto fuente **carácter por carácter**, sin pérdida ni solapamiento.
4. No se modifique ningún documento, ningún hash del corpus ni PostgreSQL en `--mode preflight`.
5. Si la búsqueda global no encuentra solución, se informa del documento y **no se ingiere**.

La búsqueda ampliada tiene un límite de alternativas: un resultado `ERROR` no demuestra imposibilidad matemática; indica que hay que diagnosticar el documento y el tokenizador, no eliminar la validación.

## Instalación

Desde la carpeta del proyecto `Trabajo-BDA`, antes de sobrescribir el script:

```powershell
Copy-Item .\scripts\ingestar_lab8.py .\scripts\ingestar_lab8_reparacion_local.py
```

Extrae el ZIP en la raíz y sustituye `scripts/ingestar_lab8.py`. Incluye los tests en `tests/`.

## Pruebas sin PostgreSQL

```powershell
python tests/test_reparacion_chunking_lab8.py
python tests/test_chunking_extendido_lab8.py
```

## Probar los tres documentos específicos

```powershell
python scripts/ingestar_lab8.py --mode preflight --only-document wiki:en:33888515 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_33888515
python scripts/ingestar_lab8.py --mode preflight --only-document wiki:en:49649202 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_49649202
python scripts/ingestar_lab8.py --mode preflight --only-document wiki:es:7331999 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_7331999
```

La prueba individual escribe `preflight_chunking_full.json` en su carpeta respectiva. No abre PostgreSQL.

**Solo si todos pasan**:

```powershell
python scripts/ingestar_lab8.py --mode preflight --progress-every 250 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/preflight_v5_extendido
```

### Reanudación (únicamente tras PREFLIGHT: OK)

```powershell
$env:PGDATABASE = "bda_wikipedia_v5"
python scripts/ingestar_lab8.py --mode full --batch-size 32 --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/ingesta_v5
```

La ingesta completa se reanuda con los documentos ya confirmados en PostgreSQL, sin calcular de nuevo sus embeddings. No borres la base. No cambies el corpus congelado.

## Alcance de las pruebas

Se han pasado los tests locales sintéticos y compilación Python. **No se ha podido probar la partición de los tres artículos con el tokenizador E5 real en este entorno**, porque no dispone de la instalación ni de los 6.992 documentos v5. Por eso se debe comprobar primero sobre los tres artículos, sin ingesta.

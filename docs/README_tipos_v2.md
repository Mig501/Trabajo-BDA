# BDA — Auditoría de tipos P31 (v2, prueba local)

## Objetivo

Aprovechar las propiedades `P31` del piloto de 400 artículos para proponer tipos que puedan emplearse como filtros SQL, y detectar artículos potencialmente tangenciales. **No modifica el corpus congelado**, no consulta Wikidata y no genera aún una tabla histórica de eventos.

## Ejecutar en PowerShell (`Advanced_DBs`)

Extraer la carpeta `scripts/` en la raíz de `Trabajo-BDA` y ejecutar:

```powershell
python scripts/revisar_tipificacion_wikidata_v2.py --input data/corpus_wikipedia_ciencia/metadatos_piloto/metadatos_piloto.csv --out data/corpus_wikipedia_ciencia/tipos_v2 --review-size 64
```

## Archivos resultantes

- `resumen_tipos_v2.txt`: recuentos de propuestas.
- `informe_tipos_v2.json`: recuentos, SHA256 y limitaciones.
- `auditoria_tipos_v2.csv`: 400 artículos con propuestas y reglas P31, sin perder datos de origen.
- `revision_manual_prioritaria.csv`: 64 casos priorizados con columnas en blanco para completar manualmente.

**Importante:** los casos de revisión prioritaria no son una muestra aleatoria y no sirven por sí solos para medir la precisión del clasificador. Para medir precisión sin sesgo, revisaremos también una muestra estratificada aleatoria de clases propuestas, sin selección por riesgo.

## Criterios de calidad

- `persona` usa `P31=Q5` de forma explícita.
- Los demás grupos usan únicamente QID observados en la muestra del piloto, con reglas editables y `entity_type_basis`.
- Los tipos no reconocidos se mantienen como `sin_clasificar`, sin inventar uno genérico.
- `revision_motivos` y `revision_prioridad` no se usan para excluir automáticamente: ciencia ficción, personajes ficticios y mitología se marcan como posibles errores de pertenencia temática.
- `P17` (`country`) y `P27` (`citizenship`) permanecen separados, así como años de nacimiento, publicación, descubrimiento y creación.
- No se introduce un campo `event_year` general basado en cualquier fecha. Si necesitamos consultas del tipo “descubrimientos del siglo XIX”, habrá que extraer hechos verificables en una tabla de acontecimientos con su `document_id`/`chunk_id`.

## Qué enviar para analizar la segunda fase

`resumen_tipos_v2.txt`, `informe_tipos_v2.json` y `revision_manual_prioritaria.csv` (después de revisar los casos marcados como relevantes).

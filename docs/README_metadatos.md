# BDA — Auditoría piloto de metadatos Wikidata

## Objetivo
Medir, antes de crear las tablas de PostgreSQL, **qué campos estructurados tienen cobertura real y significado útil para filtrar preguntas**. No se modifica el corpus ampliado ni se generan embeddings.

La auditoría se realiza primero sobre **400 artículos, 50 por idioma (es/en) × disciplina (física, matemáticas, química y astronomía)**. La muestra estratificada usa semilla fija `42`, y por ello permite comparar cobertura entre estratos, **pero no representa las proporciones originales del corpus**.

## Requisitos

- Python en el entorno `Advanced_DBs`.
- `requests`, instalable mediante `python -m pip install requests`.
- Corpus ampliado ya existente: `data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl`.
- Acceso de red a la API de Wikidata.

Extraer el ZIP en la raíz del repositorio `Trabajo-BDA`, conservando `scripts/` y `docs/`.

## Único comando para este paso

```powershell
python scripts/auditar_metadatos_wikidata.py --corpus data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --out data/corpus_wikipedia_ciencia/metadatos_piloto --sample-size 400 --seed 42 --contact "https://github.com/Mig501/Trabajo-BDA" --delay 0.6
```

Consulta mediante `wbgetentities` (25 entidades por petición), con un identificador de cliente explícito, pausas, reintentos y caché reanudable. Si hay un error de red, repetir el mismo comando: los QIDs descargados quedan en `metadatos_piloto/cache/`.

## Qué se registra y qué NO se infiere

| Campo | Wikidata | Semántica | Restricción |
|---|---|---|---|
| `instance_of_qids`, `entity_type` | P31 | Tipo de entidad (persona, institución, instrumento, etc.) | `persona` mediante Q5; otras etiquetas se clasifican provisionalmente y exigen revisión |
| `country` y `country_qid` | P17 | País asociado directamente a **la entidad** | No se deduce de la ciudadanía ni de la nacionalidad del autor |
| `citizenship` | P27 | Ciudadanía de una persona | Se guarda separada; **no** es el país de un descubrimiento |
| `discovery_year` | P575 | Año de descubrimiento/invención de la entidad | No se rellena con su fecha de publicación ni con el nacimiento de su descubridor |
| `point_in_time_year` | P585 | Año asociado al elemento | No se interpreta automáticamente como año de descubrimiento |
| `event_year` | P585 + clasificación | Fecha de un acontecimiento cuando se identifica como tal | Solo se rellena si el tipo de entidad corresponde a acontecimiento |
| `inception_year` | P571 | Año de creación/fundación | No se mezcla con `discovery_year` |
| `publication_year` | P577 | Año de publicación | No se mezcla con `discovery_year` |
| `birth_year` | P569 | Año de nacimiento | No se mezcla con años científicos |
| `revision_id`, `url`, `wikidata_id` | Wikipedia/Wikidata | Trazabilidad | **No** se consideran filtros temáticos |

Para todos los campos se conserva la propiedad y el ID de Wikidata. Si una propiedad ofrece valores incompatibles o no hay un año con precisión suficiente, se deja vacío y se registra el motivo. P585 puede aparecer sin ser un descubrimiento.

**Advertencia:** Wikidata se consulta actualmente y puede haber cambiado respecto de la revisión congelada de cada página de Wikipedia. Es una auditoría de disponibilidad, no una verificación humana de todos los datos históricos. Se dejarán como `NULL` los valores ausentes al diseñar PostgreSQL.

## Archivos de salida

En `data/corpus_wikipedia_ciencia/metadatos_piloto/`:

- `resumen_metadatos.txt`: resultado principal y coberturas.
- `informe_metadatos.json`: coberturas, tipos, estratos, advertencias, checksum del corpus.
- `metadatos_piloto.csv`: valores extraídos y su trazabilidad para los 400 artículos.
- `muestra_revision_manual.csv`: hasta 64 registros con campos para anotar validación de tipo, país y fechas.
- `cache/entities/` y `cache/labels/`: respuestas de Wikidata que se reutilizan en sucesivas ejecuciones.

## Interpretación y próximos pasos

1. Comparar cobertura y precisión de `entity_type`, `country`, `discovery_year`, `inception_year` y otros campos, por idioma y tema.
2. Revisar manualmente los 64 registros propuestos y detectar campos erróneos o demasiado ausentes para utilizarlos en SQL.
3. Diseñar filtros útiles evitando mezclar país de ciudadanía con país de descubrimiento, y publicación con descubrimiento.
4. Solo después ampliar la extracción a todo el corpus con `--sample-size 0` y crear tablas con los campos realmente fiables.
5. Mantener la revisión cross-lingual pendiente sobre el corpus ampliado antes de evaluar TEST.

**Archivos que debes compartir tras la primera ejecución:** `resumen_metadatos.txt`, `informe_metadatos.json` y `muestra_revision_manual.csv`.

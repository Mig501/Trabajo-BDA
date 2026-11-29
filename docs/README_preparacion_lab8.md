# BDA — Laboratorio 8, sección 1: preparación documental

## Objetivo

Transformar el `corpus_ampliado.jsonl` congelado de Wikipedia científica en documentos **limpios, citables y trazables** antes de crear `schema.sql` e ingerir chunks. No se modifica el archivo original. Este script **no** realiza ingesta SQL ni genera embeddings. Opcionalmente cuenta los chunks con el tokenizador E5 para comparar los límites del corpus.

### Decisiones de preparación

1. **Fuente e IDs.** Cada artículo proviene de Wikipedia y mantiene `source_document_id`, `page_id`, `revision_id`, `url` y título. Los artículos que no se dividen conservan el `document_id` de origen. Los artículos divididos obtienen un ID estable `wiki:...#part-<hash_contenido>`, cuyo valor no depende del orden de lectura. `mapa_ids_documentos.csv` enlaza cada nuevo ID con el artículo y su revisión original. **Importante:** los *gold IDs* de preguntas anteriores sobre artículos divididos deben remapearse antes de utilizarlos en la ingesta; nunca asumir que el ID original representa la parte correcta.
2. **Limpieza conservadora.** Unicode NFC, eliminación de caracteres invisibles y normalización de espaciado de líneas; eliminación de mensajes de plantilla explícitos y secciones finales de navegación / referencias cuando se reconocen como encabezados de cola. Se guarda la operación aplicada en la auditoría. No se reescriben los contenidos científicos ni se borra por inferencia temática.
3. **Hash de duplicados.** SHA256 de `NFC(texto).casefold()` con espacios/saltos de línea colapsados en uno. **Solo** para detectar copias documentales y como clave UNIQUE; el texto que se almacena / divide en chunks es el **texto limpio**, no el texto transformado para el hash. Si dos documentos se vuelven iguales tras normalizar, se conserva el primero y se registra el otro.
4. **Unidad citable.** Una página es un documento si no supera 6.000 palabras. Si la supera, se divide buscando párrafos/secciones, con objetivo 5.000 palabras por parte y sin cortar párrafos. Cada parte conserva `source_document_id`, `part_index`, `part_count` y `revision_id`. Se señalan excepciones de párrafos indivisibles. La limpieza puede dejar páginas por debajo del umbral mínimo de **250 palabras**, en cuyo caso se descartan con motivo auditable.
5. **Metadatos.** Para cada documento: `language`, `topic`, `source_category`, `source_categories`, `word_count`, `title` y campos de trazabilidad. `entity_type`, `country`, `event_year`, `discovery_year`, `citizenship` y otros se dejan a `null` mientras no estén contrastados. `revision_timestamp` describe la edición del artículo, **no** una fecha histórica. Categoría de descubrimiento no equivale necesariamente a materia del artículo; los casos dudosos deben revisarse.
6. **Filtros y selectividad.** La herramienta genera condiciones de idioma, tema, combinaciones, categorías y bandas de longitud. `selectividad_filtros.csv` mide qué proporción de **documentos** corresponde a cada condición. Con `--count-tokens` calcula adicionalmente la proporción esperada sobre **chunks**, pendiente de corroborar mediante SQL después de la ingesta. Se necesitan filtros con selectividades variadas; por ejemplo, `topic=quimica` es más amplio que una categoría concreta.
7. **Control humano.** `muestra_revision_completa.jsonl` contiene 20 documentos aleatorios de cada idioma (semilla 42). Revisar contenido, comienzo y final; anotar observaciones en `muestra_revision_extremos.csv`. Revisar también `lineas_repetidas.csv` para identificar restos sistemáticos. Las alertas temáticas no provocan exclusiones automáticas.

## Ejecución (PowerShell, entorno Advanced_DBs)

Desde la raíz de `Trabajo-BDA`:

```powershell
conda activate Advanced_DBs
python scripts/preparar_documentos_lab8_v2.py --corpus data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --out data/lab8/preparacion_v2 --expected-docs 6920 --min-words 250 --split-words 5000 --max-words 6000 --review-per-language 20 --ingest-per-stratum 10 --seed 42 --count-tokens --model intfloat/multilingual-e5-base
```

Si la cuenta real de artículos de entrada no es 6920, el programa falla en lugar de aceptar silenciosamente otra versión. Verificar la ruta y el contador del corpus antes de cambiar ese parámetro.

`--count-tokens` requiere `transformers` y el tokenizador E5 disponibles; utiliza **256 tokens de chunk con 252 tokens de texto** (prefijo `passage: ` más especiales). **No hace los embeddings**, solo cuenta los tokens. Reutiliza la caché de Hugging Face. Para una revisión documental rápida sin tokenizador se puede omitir `--count-tokens`.

## Archivos de salida

| Archivo | Contenido |
|---|---|
| `documentos_lab8.jsonl` | Documentos citables limpios y metadatos; entrada para el diseño de ingesta |
| `mapa_ids_documentos.csv` | ID estable de parte ↔ ID fuente / revisión original |
| `auditoria_calidad.csv` | Limpiezas, exclusiones y señales pendientes de revisión |
| `lineas_repetidas.csv` | Frases idénticas en al menos tres documentos; revisión de plantillas |
| `muestra_revision_extremos.csv` | 20 documentos por idioma, inicio/fin para revisar manualmente |
| `muestra_revision_completa.jsonl` | Textos completos de esos 40 documentos |
| `muestra_ingesta_lab8.jsonl` | Muestra de 80 documentos, 10 por cada uno de los ocho estratos idioma×tema |
| `selectividad_filtros.csv` | Selectividad sobre documentos y, si se contó, chunks |
| `informe_preparacion.json` | Origen, SHA, longitud min/mediana/p95/máximo, idioma, metadatos y contadores |
| `resumen_preparacion.txt` | Resumen de la ejecución |

## Antes del laboratorio 8: lista de comprobación

- [ ] Comparar el recuento de documentos y chunks **tras** la limpieza con el tamaño mínimo y el 20 % por idioma.
- [ ] Leer 20 documentos aleatorios de cada idioma y revisar principalmente comienzos y finales.
- [ ] Examinar las líneas repetidas más frecuentes, sin borrar contenido científico que se repite legítimamente.
- [ ] Resolver candidatos de entretenimiento/irrelevancia de la auditoría; **no hacer descartes masivos por heurística**.
- [ ] Revisar artículos divididos que ya tengan evidencias en las preguntas de evaluación; reconstruir sus gold IDs usando `mapa_ids_documentos.csv` y buscar el fragmento correcto.
- [ ] Elegir al menos tres campos de metadatos además de `language` y documentar los valores nulos. `topic`, `source_category`, `word_count` y categorías originales existen; `entity_type`, país y año histórico necesitan validación adicional.
- [ ] Elegir filtros con selectividades diferentes para el golden set, incluyendo futuras consultas por país/año solo cuando haya cobertura real y una evidencia inequívoca.
- [ ] Solo entonces crear `schema.sql`: `document_id` de origen como clave estable, `text_sha256` UNIQUE, metadatos tipados y tablas para chunks/embeddings 768D. Guardar índices y tiempos según el laboratorio.

**Nota sobre licencias:** conservar URL y revisión para atribución conforme a las condiciones aplicables de Wikipedia; nunca eliminar información de origen de los registros de la base de datos.

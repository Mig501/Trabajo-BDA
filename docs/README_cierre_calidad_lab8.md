# BDA Lab 8 — cierre reproducible de calidad documental

## Finalidad

Esta revisión se ejecuta **antes** de congelar el corpus y lanzar la ingesta completa. Analiza los recortes grandes, los casos de posible irrelevancia temática, los extremos de 20 documentos por idioma y las líneas repetidas. **No limpia, excluye ni reescribe textos, y no conecta a PostgreSQL.** Las decisiones humanas se dejan vacías.

## Uso en Windows PowerShell (desde la raíz del proyecto)

```powershell
python scripts/auditar_cierre_calidad_lab8.py --original data/corpus_wikipedia_ciencia/ampliacion_50k/corpus_ampliado.jsonl --prepared data/lab8/preparacion_v2/documentos_lab8.jsonl --audit data/lab8/preparacion_v2/auditoria_calidad.csv --sample data/lab8/preparacion_v2/muestra_revision_extremos.csv --repeated data/lab8/preparacion_v2/lineas_repetidas.csv --out results/lab8/cierre_calidad
```

La ejecución exige por defecto los SHA256 ya registrados en la preparación (fuente: `3d77f55c...`; preparado: `093d1934...`). Si difieren, **no mezclar versiones**; `--allow-hash-diff` existe solo para pruebas deliberadas.

## Salidas

- `resumen_cierre_calidad.txt`: cifras del análisis y huellas de ambas versiones.
- `informe_cierre_calidad.json`: estadísticas auditables.
- `revision_prioritaria.csv`: 20 recortes de más del 20 % y casos de posible irrelevancia (pueden solaparse); evidencia y columnas `decision`, `notes` en blanco.
- `recortes_texto/`: texto completo de la cola original retirada por cada recorte grande, para evitar decidir basándose solo en el porcentaje.
- `revision_40_documentos.csv`: inicio y final de los 40 documentos del control, con marcadores de encabezados aislados; columnas sin completar para revisión.
- `lineas_repetidas_revision.csv`: líneas repetidas detectadas; **no** se consideran automáticamente plantillas.

## Decisiones que se deben registrar

- `recorte_mayor_20pct`: `ACEPTAR_RECORTE` si todo lo retirado es bibliografía, enlaces o apéndice sin contenido necesario; `CORREGIR_LIMPIEZA` si se ha perdido contenido científico.
- `relevancia_cientifica`: `MANTENER` si es pertinente, `EXCLUIR` si no corresponde al alcance científico, `REVISAR` si hay dudas.
- `revision_40_documentos.csv`: `SI/NO` en `correct_beginning` / `correct_ending`, decisión y observaciones.
- `lineas_repetidas_revision.csv`: señalar solo líneas que sean verdaderamente restos de plantillas repetidas.

No se deben eliminar automáticamente los 78 casos de temática dudosa; la heurística marca incluso textos con menciones legítimas a ficción. El archivo de extremos únicamente contiene 900 caracteres iniciales/finales, no sustituye leer el documento completo cuando haya dudas.

## Nota importante: muestra ya ingerida

PostgreSQL contiene una muestra con 240 documentos/1.783 chunks de `documentos_lab8.jsonl` SHA256 `093d1934...`. Si se cambia el texto definitivo, **no basta reejecutar la ingesta idempotente**: hay que asegurar que los registros antiguos se sustituyen de forma controlada (por ejemplo, en una BD de proyecto recreada para la versión definitiva) antes de la ingesta completa. Conservar los informes de los tests y tiempos de muestra para la memoria.

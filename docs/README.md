# Lab 8 — Propuesta de subcorpus compatible con el baseline estricto

## Motivo
El preflight exacto de 6.992 documentos concluyó con 6.989 válidos, 11 reparados y 3 fallidos. En dos documentos, el diagnóstico de todos los límites de caracteres desde offset 0 comprobó que la retokenización salta de 255 a 257 tokens y no presenta corte con exactamente 256. El tercer documento presenta un salto después de cortes anteriores, sin haber demostrado la imposibilidad de otras particiones globales.

No se debe eliminar la aserción del script ni falsear la longitud real de los chunks. Esta utilidad **solo genera una propuesta reversible de exclusión de 3 documentos**, preservando el JSONL v5 original. Antes de aceptarla, revisar su impacto sobre las preguntas del golden set.

## Ejecutar

Desde la raíz del proyecto:

```powershell
python scripts/preparar_subcorpus_compatible_lab8.py
```

Ficheros nuevos bajo `data/lab8/preparacion_v5_compatible/`:

- `documentos_lab8.jsonl`: subconjunto idéntico al original excepto 3 artículos omitidos.
- `informe_subcorpus_compatible.json`: huellas SHA256 y trazabilidad.
- `exclusiones_tokenizacion.csv`: tres decisiones con columna `decision_humana` inicialmente vacía.

El programa exige que el SHA256 de v5 y el informe de preflight correspondan exactamente a los previstos. No consulta ni modifica PostgreSQL.

## Antes de aceptar

1. Revisar los 3 documentos y confirmar explícitamente las exclusiones.
2. Verificar que ninguno está ya en `bda_wikipedia_v5`:

```powershell
docker exec bdav-pg psql -U postgres -d bda_wikipedia_v5 -c "SELECT document_id FROM documents WHERE document_id IN ('wiki:en:33888515','wiki:en:49649202','wiki:es:7331999');"
```

Si la consulta devuelve alguna fila, **no continuar** hasta analizarla y actualizarla de forma controlada.

3. Ejecutar preflight sobre el subcorpus con la versión estricta del chunker:

```powershell
python scripts/ingestar_lab8.py --mode preflight --progress-every 250 --corpus data/lab8/preparacion_v5_compatible/documentos_lab8.jsonl --out results/lab8/preflight_compatible
```

Solo con `PREFLIGHT: OK`, `errores: 0`, las decisiones aprobadas y recuento válido se podrá evaluar reanudar la ingesta usando este subconjunto.

**Advertencia:** El proyecto exige persistencia de IDs. No se modifican los IDs restantes, pero el subconjunto sí tendrá un nuevo SHA256 y volumen documental. La cifra de chunks puede diferir de 50.257 cuando el tokenizador/ambiente se modifica.

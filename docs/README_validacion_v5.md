# BDA — Lab 8 — Cierre documental v5 (sin ingesta)

Esta fase documenta decisiones de revisión **humana**. El programa no hace llamadas SQL, no carga el modelo E5 ni reescribe el corpus.

## Archivos de entrada (ya generados por la preparación v5)

- `decisiones_calidad_v5.csv` en la raíz del proyecto.
- `data/lab8/preparacion_v5_candidata/exclusiones_propuestas_revision.csv`.
- `data/lab8/preparacion_v5_candidata/muestra_revision_extremos.csv`.
- `data/lab8/preparacion_v5_candidata/informe_preparacion.json`.
- `data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl`.

## 1. Crear las plantillas

```powershell
python scripts/validar_calidad_lab8_v5.py --phase prepare
```

Genera en `results/lab8/validacion_v5/` cuatro CSV para **80 exclusiones**, **19 recortes**, **2 decisiones especiales** y **40 documentos de control**. Rechaza versiones cuyo SHA256 no coincida con el informe.

## 2. Completar la revisión

Abrir los CSV desde Excel o VS Code y rellenar **únicamente** las columnas `decision_humana` y `comentario_revisor`.

Valores válidos: `APROBAR`, `CORREGIR`, `REVISAR`.

- `APROBAR`: se ha examinado el caso y la decisión propuesta es aceptable, o el extremo del documento está correcto.
- `CORREGIR`: la decisión propuesta no es válida, o el documento requiere cambios. Explicar la corrección en `comentario_revisor`. No altera el corpus automáticamente.
- `REVISAR`: necesita examen adicional, no es aprobación.
- Dejar vacío significa revisión pendiente.

**No rellenar `APROBAR` automáticamente.** La revisión debe ser real y apoyarse en la evidencia. Cuando un extracto no sea suficiente, leer el documento completo (`documentos_lab8.jsonl`) o el original congelado.

## 3. Comprobar el estado

```powershell
python scripts/validar_calidad_lab8_v5.py --phase check
```

Se produce `results/lab8/validacion_v5/informe_validacion_calidad.json` con uno de tres estados:

- `PENDIENTE_REVISION_HUMANA` si alguna entrada está vacía o marcada REVISAR.
- `CAMBIOS_EN_CORPUS_REQUERIDOS` si hay una CORREGIR y ninguna pendiente.
- `VALIDACION_DOCUMENTAL_REGISTRADA` cuando todo está APROBAR y el SHA del JSONL coincide.

**Precaución:** no ejecutar de nuevo `prepare` sobre CSV con anotaciones; el script los protege frente a sobrescritura salvo `--force`.

Una aprobación no representa una garantía absoluta de relevancia científica. El informe debe indicar expresamente la limitación de revisión por extractos cuando proceda.

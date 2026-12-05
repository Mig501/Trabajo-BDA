# BDA Lab 8 – diagnóstico de tres artículos con cortes incompatibles

## Objetivo

La versión de reparación ampliada usa un conjunto limitado de fronteras y una búsqueda por haz. Cuando devuelve «no se encontró partición» no demuestra que no haya solución. Esta prueba evalúa **cada límite de caracteres** en la zona de longitud crítica usando exactamente el tokenizador del modelo de ingesta y cuenta **passage: + texto + tokens especiales**.

## Ejecución

Extraer `scripts/` en la raíz de Trabajo-BDA y ejecutar, con `Advanced_DBs` activo:

```powershell
python scripts/diagnosticar_fronteras_e5_lab8.py --corpus data/lab8/preparacion_v5_candidata/documentos_lab8.jsonl --out results/lab8/diagnostico_cortes_v5
```

La prueba no conecta con PostgreSQL, no calcula embeddings y no cambia `documentos_lab8.jsonl`. Comprueba el SHA256 de v5.

## Interpretación

- `fronteras_256 > 0` desde offset 0: existe al menos una primera frontera válida; puede ser un falso negativo del algoritmo anterior.
- `fronteras_256 = 0` desde offset 0: no existe primera frontera válida entre **las posiciones examinadas**; los saltos de tokenización pueden impedir que todos los chunks interiores sean exactamente 256. Este escaneo **no demuestra** inexistencia para cualquier offset arbitrariamente lejano.
- Los informes adicionales desde `offset=2758` solo describen la rama rechazada y **no** prueban que otra secuencia de cortes sea imposible.

Si no hay fronteras iniciales exactas con preservación literal del texto, hay que documentar el conflicto entre los requisitos y consultar al profesor antes de aceptar chunks interiores cortos, añadir texto artificial, eliminar documentos o modificar el texto congelado. No relajar silenciosamente las comprobaciones.

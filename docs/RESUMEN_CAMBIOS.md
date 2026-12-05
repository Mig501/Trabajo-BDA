## Cambios mínimos sobre la ingesta original

- `repaired_fixed_chunks`: no altera documentos que ya pasan el chunking original. Ante un chunk interior corto, ajusta fronteras locales cercanas con retokenización exacta y exige reconstrucción literal del texto.
- `_search_exact_partition`: búsqueda acotada de fronteras (no modifica JSONL ni SQL).
- `--mode preflight`: procesa documentos SIN conectar a PostgreSQL ni calcular embeddings, y guarda `preflight_chunking_full.json`.
- `--only-document`: diagnostica rápidamente un documento concreto en preflight.
- La ingesta normal sigue saltándose documentos existentes antes de volver a cargar el modelo.

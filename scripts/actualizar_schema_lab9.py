#!/usr/bin/env python3
"""Añade DDL de GIN al schema.sql existente, con copia de seguridad."""
from pathlib import Path
import shutil

p=Path('sql/schema.sql')
if not p.exists():
    raise SystemExit('Ejecutar desde la raíz de Trabajo-BDA: falta sql/schema.sql')
s=p.read_text(encoding='utf-8-sig')
needle="COMMENT ON COLUMN chunks.search_vector"
stmt=("-- Lab 9: búsqueda textual indexada por idioma (columna generada arriba).\n"
      "CREATE INDEX IF NOT EXISTS chunks_search_vector_gin_lab9\n"
      "    ON public.chunks USING gin (search_vector);\n\n")
if 'chunks_search_vector_gin_lab9' in s:
    print('OK: schema.sql ya contiene el índice GIN, sin cambios')
elif needle not in s or 'search_vector' not in s or 'GENERATED ALWAYS AS' not in s:
    raise SystemExit('No encuentro la columna GENERATED search_vector o su comentario; revisar schema.sql manualmente')
else:
    backup=p.with_suffix('.sql.antes_lab9.bak')
    if backup.exists():
        raise SystemExit(f'Ya existe la copia {backup}; no sobrescribir, revisar manualmente')
    shutil.copy2(p,backup)
    p.write_text(s.replace(needle,stmt+needle,1), encoding='utf-8')
    print('OK: índice GIN añadido a sql/schema.sql; copia:',backup)

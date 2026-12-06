#!/usr/bin/env python3
"""Añade una política FTS OR experimental sin cambiar el baseline estricto."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'scripts' / 'retriever_lab9.py'
BACKUP = ROOT / 'scripts' / 'retriever_lab9.py.bak_fts_original'

HELPER = '''def prepare_fts_query(question, fts_policy='strict'):
    """Strict: websearch original. OR: términos literales disyuntivos."""
    if fts_policy == 'strict':
        return question
    if fts_policy != 'or':
        raise ValueError('fts_policy debe ser strict u or')
    tokens = re.findall(r'[^\\W_]+', unicodedata.normalize('NFC', question))
    unique = {}
    for token in tokens:
        unique.setdefault(token.casefold(), token)
    # Comillas impiden interpretar las palabras OR y los signos como operadores.
    return ' OR '.join('"' + token + '"' for token in unique.values())


'''


def transform(source):
    if 'def prepare_fts_query(' in source:
        raise ValueError('El retriever ya contiene prepare_fts_query; revisar antes de modificarlo.')
    changes = [
        ('import math\n', 'import math\nimport re\nimport unicodedata\n'),
        ('def build_query(question, vector, mode, k, filters, candidate_k, rrf_k):\n', HELPER + 'def build_query(question, vector, mode, k, filters, candidate_k, rrf_k, fts_policy=\'strict\'):\n    fts_question = prepare_fts_query(question, fts_policy)\n'),
        ('[question, question, STRATEGY, question, question, *fvals, k]', '[fts_question, fts_question, STRATEGY, fts_question, fts_question, *fvals, k]'),
        ('question, question, STRATEGY, question, question, *fvals, candidate_k,', 'fts_question, fts_question, STRATEGY, fts_question, fts_question, *fvals, candidate_k,'),
        ('query_vector=None, explain=False, require_hnsw=False):', "query_vector=None, explain=False, require_hnsw=False, fts_policy='strict'):"),
        ('    literal = vector_literal(query_vector', '    prepare_fts_query(question, fts_policy)\n    literal = vector_literal(query_vector'),
        ('build_query(question, literal, mode, k, filters, candidate_k, rrf_k)', 'build_query(question, literal, mode, k, filters, candidate_k, rrf_k, fts_policy=fts_policy)'),
        ("'filters': filters, 'k': k, 'candidate_k':", "'fts_policy': fts_policy if mode != 'vector' else None,\n        'fts_query': prepare_fts_query(question, fts_policy) if mode != 'vector' else None,\n        'filters': filters, 'k': k, 'candidate_k':"),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f'No se encontró un anclaje único: {old!r}. No se ha modificado el archivo.')
        source = source.replace(old, new, 1)
    compile(source, str(TARGET), 'exec')
    return source


def main():
    original = TARGET.read_text(encoding='utf-8-sig')
    if 'def prepare_fts_query(' in original:
        print('Sin cambios: prepare_fts_query ya existe. Comprueba los tests.')
        return
    updated = transform(original)
    if BACKUP.exists():
        raise FileExistsError(f'Ya existe la copia {BACKUP}; no se sobrescribe.')
    shutil.copy2(TARGET, BACKUP)
    TARGET.write_text(updated, encoding='utf-8')
    print('OK: política strict conservada; nueva política or disponible.')
    print('Copia de seguridad:', BACKUP)


if __name__ == '__main__':
    main()

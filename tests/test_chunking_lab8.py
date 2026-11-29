"""Pruebas sin descarga del modelo ni conexión a PostgreSQL.
No sustituyen la verificación con E5 real en el ordenador del alumno.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import re
import unittest

SRC = Path(__file__).resolve().parents[1] / 'scripts' / 'ingestar_lab8.py'
spec = importlib.util.spec_from_file_location('ingestar_lab8', SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TokenizerFastDePrueba:
    is_fast = True
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False,
                 truncation=False, verbose=False):
        # 1 token por carácter que no sea espacio: sustituto sintético,
        # con offsets reales. El E5 real es WordPiece (test independiente).
        offsets = [(i,i+1) for i,ch in enumerate(text) if not ch.isspace()]
        ids = [1] * len(offsets)
        if add_special_tokens:
            ids = [101] + ids + [102]
        out = {'input_ids':ids}
        if return_offsets_mapping:
            out['offset_mapping'] = offsets
        return out

class TestChunking(unittest.TestCase):
    def test_preserva_bytes_de_texto_y_presupuesto(self):
        token = TokenizerFastDePrueba()
        for source in (
            'La ciencia es importante. ' * 120,
            'a'*601 + '   ' + 'a'*330,
            '🔭 Química, física y matemáticas. ' * 150,
            'a\nb\n' * 500,
            'un artículo de astronomía y química',
        ):
            chunks = m.fixed_chunk_original_text(source, token)
            self.assertEqual(source, ''.join(s for s, _ in chunks))
            for text, count in chunks:
                self.assertEqual(count, m.exact_token_count(token,text))
                self.assertGreater(count, 0)
                self.assertLessEqual(count, 256)

    def test_sample_determinista_y_proporcional(self):
        docs = [{'document_id': f'{l}{topic}{i}', 'language':l, 'topic':topic}
                for l,topic,n in [('es','fisica',200),('es','astronomia',80),
                                  ('en','fisica',500),('en','quimica',220)]
                for i in range(n)]
        s = m.balanced_sample(docs, 100,42)
        self.assertEqual(s,m.balanced_sample(list(reversed(docs)),100,42))
        self.assertEqual(dict(sorted(__import__('collections').Counter(d['language'] for d in s).items())),
                         {'en':72,'es':28})
        self.assertEqual(len({d['document_id'] for d in s}), 100)

    def test_hash_igual_al_preparador(self):
        self.assertEqual(m.hash_normalized('ÁRBOL  doble  ESPACIO\n'),
                         m.hash_normalized('árbol doble espacio'))

    def test_document_mapping_real(self):
        path = Path('/mnt/data/_lab8_v2_test/documentos_lab8.jsonl')
        if not path.exists():
            self.skipTest('El corpus preparado de prueba no está montado')
        with path.open(encoding='utf-8') as f:
            d=json.loads(f.readline())
        self.assertEqual(m.hash_normalized(d['text']),d['text_sha256'])
        params=m.document_params(d,lambda x:x)
        self.assertEqual(len(params),27)
        self.assertEqual(params[0], d['document_id'])
        self.assertEqual(params[18],d['text'])

if __name__ == '__main__':
    unittest.main(verbosity=2)

"""Pruebas locales sin servidor PostgreSQL."""
import importlib.util
import pathlib
import unittest

FILE = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'preparar_referencia_exacta_lab9.py'
spec = importlib.util.spec_from_file_location('lab9ref', FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class SampleTests(unittest.TestCase):
    def test_language_proportions(self):
        self.assertEqual(mod.allocate_proportional({'en': 36694, 'es': 13563}, 200), {'en': 146, 'es': 54})
    def test_sample_is_reproducible(self):
        rows = [('doc' + str(i), 'strategy', 0, 'en' if i < 73 else 'es') for i in range(100)]
        s1, q1 = mod.select_sample(rows, 42, 20)
        s2, q2 = mod.select_sample(rows, 42, 20)
        self.assertEqual(s1, s2)
        self.assertEqual(q1, q2)
        self.assertEqual(len(set((r['document_id'], r['strategy_id'], r['chunk_index']) for r in s1)), 20)
    def test_quantiles(self):
        self.assertEqual(mod.approx_quantile([1, 2, 3], 95), 2.9)

if __name__ == '__main__':
    unittest.main()

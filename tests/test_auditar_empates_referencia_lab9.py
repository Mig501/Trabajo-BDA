import importlib.util
import pathlib
import unittest
import tempfile
import csv

FILE = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'auditar_empates_referencia_lab9.py'
spec = importlib.util.spec_from_file_location('lab9auditoria', FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class AuditoriaTests(unittest.TestCase):
    def test_composite_key(self):
        q = {'document_id': 'a', 'strategy_id': 's', 'chunk_index': 8}
        self.assertEqual(mod.key(q), ('a','s',8))
        self.assertEqual(mod.key_json(q), q)

    def test_exact_tie_vs_near_tie(self):
        self.assertTrue(mod.near_equal(0.5, 0.5))
        self.assertTrue(mod.near_equal(0.5, 0.5 + 2e-11))
        self.assertFalse(mod.near_equal(0.5, 0.5 + 1e-5))

    def test_anomalous_indices_csv(self):
        with tempfile.TemporaryDirectory() as root:
            p = pathlib.Path(root) / 'latencias.csv'
            with p.open('w', encoding='utf-8-sig', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=['query_index','warmup','top10_equals_reference'])
                wr.writeheader()
                for row in [
                    {'query_index':1,'warmup': '1','top10_equals_reference': '1'},
                    {'query_index': 3,'warmup':'0','top10_equals_reference':'0'},
                    {'query_index': 3,'warmup':'0','top10_equals_reference':'0'},
                    {'query_index': 7,'warmup':'0','top10_equals_reference':'0'},
                ]:
                    wr.writerow(row)
            self.assertEqual(mod.read_variations(p), ([3,7],3))

if __name__ == '__main__':
    unittest.main()

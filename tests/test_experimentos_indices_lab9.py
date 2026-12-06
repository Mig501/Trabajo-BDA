import importlib.util
import pathlib
import unittest

script = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'experimentar_indices_lab9.py'
spec = importlib.util.spec_from_file_location('indices_lab9', script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Lab9IndexTests(unittest.TestCase):
    def test_ivfflat_lists(self):
        self.assertEqual(mod.ivf_lists(50257), 50)
        self.assertEqual(mod.ivf_lists(100000), 100)
        self.assertEqual(mod.ivf_lists(2000000), 1414)
        self.assertEqual(mod.ivf_values(50)[0], 7)  # round(sqrt(50))
        self.assertLess(mod.ivf_values(50)[-1], 50)

    def test_key(self):
        d = {'document_id': 'a', 'strategy_id': 'b', 'chunk_index': 3}
        self.assertEqual(mod.key(d), ('a','b',3))

    def test_score_tie(self):
        top = [{'document_id': f'x{i}', 'strategy_id': 's', 'chunk_index': 0, 'distance': 0.1 if i < 9 else 0.2}
               for i in range(10)]
        found = top[:9] + [{'document_id': 'x10', 'strategy_id': 's', 'chunk_index': 0, 'distance': 0.2}]
        self.assertEqual(mod.score_neighbors(found, {'neighbors': top}, False), (9,9))
        self.assertEqual(mod.score_neighbors(found, {'neighbors': top}, True), (9,10))

    def test_parse_explain(self):
        payload = [{'Plan': {'Node Type': 'Limit', 'Plans': [{'Node Type': 'Index Scan', 'Index Name': 'chunks_embedding_hnsw_cosine_lab9'}]}}]
        self.assertEqual(mod.extract_index_plan(payload)['uses_indexes'], ['chunks_embedding_hnsw_cosine_lab9'])
        self.assertFalse(mod.extract_index_plan([{'Plan': {'Node Type': 'Seq Scan'}}])['uses_indexes'])

    def test_percentile(self):
        self.assertEqual(mod.percentile([1.0,2.0,3.0], 50), 2)


if __name__ == '__main__':
    unittest.main()

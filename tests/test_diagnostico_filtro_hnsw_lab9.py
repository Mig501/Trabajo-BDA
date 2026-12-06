import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'scripts'))
import diagnosticar_filtro_hnsw_lab9 as diag


class TestDiagnostico(unittest.TestCase):
    def test_sql_parameterization(self):
        vector = '[0,0]'
        s = 'x\' OR 1=1 --'
        params = diag.sql_params(vector, 10, s)
        self.assertEqual(len(params), diag.SQL_HNSW.count('%s'))
        self.assertNotIn(s, diag.SQL_HNSW)
        self.assertEqual(params[2], s)

    def test_sql_has_a_scalar_filter_not_join(self):
        self.assertIn('FROM public.chunks AS c', diag.SQL_HNSW)
        self.assertIn('(SELECT d.source_category', diag.SQL_HNSW)
        self.assertIn('ORDER BY c.embedding <=> %s::vector', diag.SQL_HNSW)
        self.assertNotIn('JOIN public.documents', diag.SQL_HNSW)

    def test_compact_contains_composite_keys(self):
        r = {'count': 1, 'latency_ms': 2.1, 'plan_indexes': ['idx'],
             'results': [{'document_id':'wiki:en:9', 'strategy_id':'s', 'chunk_index':2}]}
        self.assertEqual(diag.compact(r)['chunk_ids'], [['wiki:en:9','s',2]])


if __name__ == '__main__':
    unittest.main()

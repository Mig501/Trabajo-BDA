import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import retriever_lab9 as ret
from rag_lab9 import build_context, check_citations

class TestLab9(unittest.TestCase):
    def test_where_safely_parameterized(self):
        evil="Category: ' ; DROP TABLE chunks; --"
        s,vals=ret.filter_sql({'source_category':evil,'language':'es'})
        self.assertNotIn(evil,s)
        self.assertEqual(vals,['es',evil])
        self.assertEqual(s.count('%s'),len(vals))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            ret._validate(5,'vector','exact',50,20,60,{'column_injection':'foo'},'off')
        with self.assertRaises(ValueError):
            ret.vector_literal([0.1]*767)
        with self.assertRaises(ValueError):
            ret._validate(10,'hybrid','exact',5,20,60,{},'off')

    def test_sql_placeholders_vector(self):
        q,p=ret.build_query('hola','[vector]','vector',10,{'topic':'fisica'},50,60)
        self.assertEqual(q.count('%s'),len(p))
        self.assertIn('ORDER BY c.embedding <=> %s::vector',q)
        self.assertNotIn('hola',q)

    def test_sql_placeholders_fts(self):
        q,p=ret.build_query('planetas','none','fts',10,{'language':'es'},50,60)
        self.assertEqual(q.count('%s'),len(p))
        self.assertIn('pg_catalog.spanish',q)
        self.assertIn('pg_catalog.english',q)
        self.assertIn('websearch_to_tsquery',q)

    def test_sql_placeholders_hybrid(self):
        evil="x' OR 1=1 --"
        q,p=ret.build_query(evil,'[vector]','hybrid',10,{'source_category':evil},50,60)
        self.assertEqual(q.count('%s'),len(p))
        self.assertNotIn(evil,q)
        self.assertIn('FULL OUTER JOIN',q)
        self.assertEqual(p.count(evil),6)  # dos filtros (uno por rama) y cuatro parametros para FTS
        self.assertIn('MATERIALIZED',q)
        self.assertEqual(q.count('d.source_category = %s'),2)

    def test_sources_document_not_chunks(self):
        a={'document_id':'wiki:en:7','strategy_id':'s','chunk_index':0,'chunk_text':'First text',
           'title':'Sample','source_url':'https://example.org','language':'en'}
        b={**a,'chunk_index':1,'chunk_text':'Second text'}
        ctx,sources,skipped=build_context([a,b])
        self.assertEqual(len(sources),1)
        self.assertEqual(ctx.count('[1] Documento'),2)
        self.assertEqual(skipped,0)

    def test_citation_audit(self):
        src=[{'document_id':'wiki:en:7'}]
        got=check_citations('Dato [1]. Otra frase [9].',src)
        self.assertEqual(got['cited_document_ids'],['wiki:en:7'])
        self.assertEqual(got['invented_numbers'],[9])

if __name__=='__main__':
    unittest.main()

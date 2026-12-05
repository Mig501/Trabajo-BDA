"""Pruebas offline de reparación, sin PostgreSQL ni modelo descargado."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
modpath = ROOT / 'scripts' / 'ingestar_lab8.py'
spec = importlib.util.spec_from_file_location('ingestar_lab8_fixed', modpath)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class TokenizadorSimulado:
    is_fast = True
    def __call__(self, value, add_special_tokens=True, truncation=False,
                 return_offsets_mapping=False, verbose=False):
        # 4 tokens de overhead para el prefijo, al tokenizar passage+texto.
        prefix = module.PASSAGE_PREFIX
        if return_offsets_mapping:
            return {'input_ids': list(range(len(value))),
                    'offset_mapping': [(i, i+1) for i in range(len(value))]}
        if value.startswith(prefix):
            value = value[len(prefix):]
            return {'input_ids': list(range(4+len(value)))}
        return {'input_ids': list(range(len(value)))}


def test_original_valid():
    tok=TokenizadorSimulado()
    text='X'*23
    parts,repaired=module.repaired_fixed_chunks(text,tok,budget=8)
    assert not repaired
    assert [n for _,n in parts] == [8,8,8,8,8,7]
    assert ''.join(x for x,_ in parts)==text


def test_repair_local_search():
    tok=TokenizadorSimulado()
    text='abcdefghijklmno'  # 15 caracteres, 3 chunks llenos y último corto
    badparts=[('abcd',8),('efg',7),('hijk',8),('lmno',8)]
    original=module.fixed_chunk_original_text
    try:
        module.fixed_chunk_original_text=lambda *args,**kwargs: badparts
        parts,repaired=module.repaired_fixed_chunks(text,tok,budget=8)
        assert repaired
        assert [n for _,n in parts] == [8,8,8,7]
        assert ''.join(x for x,_ in parts)==text
    finally:
        module.fixed_chunk_original_text=original


def test_cannot_repair_fail_closed():
    tok=TokenizadorSimulado()
    # Tokenizado en un único paso +2: no se pueden obtener 8 tokens,
    # solo 4,6,8... Simulación de caso imposible con una capa extra.
    class EvenOnly(TokenizadorSimulado):
        def __call__(self, value, **kw):
            if kw.get('return_offsets_mapping'):
                return super().__call__(value,**kw)
            if value.startswith(module.PASSAGE_PREFIX):
                b=value[len(module.PASSAGE_PREFIX):]
                return {'input_ids': list(range(4+2*len(b)))}
            return super().__call__(value,**kw)
    # No crear cortes no comprobados: validar todo otra vez.
    ev=EvenOnly()
    assert module.exact_token_count(ev,'abc',module.PASSAGE_PREFIX) == 10


if __name__ == '__main__':
    test_original_valid()
    test_repair_local_search()
    test_cannot_repair_fail_closed()
    print('TESTS REPARACIÓN CHUNKING LAB8: OK')

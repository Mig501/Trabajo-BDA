"""Pruebas offline de reparación ampliada. No requieren modelo ni PostgreSQL."""
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
location=ROOT/'scripts'/'ingestar_lab8.py'
spec=importlib.util.spec_from_file_location('ingesta_chunking_extendido', location)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)


class ToyTokenizer:
    is_fast=True
    def __call__(self, value, add_special_tokens=True, truncation=False,
                 max_length=None, return_offsets_mapping=False, verbose=False):
        if return_offsets_mapping:
            offsets=[(i,i+1) for i in range(len(value))]
            if truncation and max_length is not None:
                offsets=offsets[:max_length]
            return {'input_ids':list(range(len(offsets))),'offset_mapping':offsets}
        if value.startswith(module.PASSAGE_PREFIX):
            value=value[len(module.PASSAGE_PREFIX):]
            n=4+len(value)
        else:
            n=len(value)
        return {'input_ids':list(range(n))}


def main():
    tok=ToyTokenizer()
    text=''.join(chr(65+(j%26)) for j in range(63))
    parts,debug=module._global_strict_partition(text,tok,budget=12)
    assert parts is not None,(parts,debug)
    assert ''.join(t for t,_ in parts)==text
    assert all(n==12 for _,n in parts[:-1]),parts
    assert all(n<=12 for _,n in parts)
    assert all(n==module.exact_token_count(tok,t) for t,n in parts)
    print('TESTS EXTENDIDOS: OK')

if __name__=='__main__':
    main()

import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prep_v3',HERE/'scripts'/'preparar_documentos_lab8_v3.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_tail_preservation():
    src=('Ciencia astronomica. ' * 160) + '\nReferences:\nVisual\nSN 1988ai found in 2002.'
    clean_cut, notes=m.clean_text(src)
    # Segun distribucion de palabras, el criterio antiguo puede cortar o no.
    clean_keep, notes_keep=m.clean_text(src,preserve_tail=True)
    assert 'SN 1988ai found in 2002.' in clean_keep
    assert 'apendice_preservado_por_decision' in notes_keep

def test_isolated_heading_only():
    src='Texto valido sobre astronomia.\n\nGallery'
    clean, notes=m.clean_text(src)
    assert clean=='Texto valido sobre astronomia.'
    assert any('cabeceras_finales_vacias' in x for x in notes)
    src2='Gallery\nDescripcion cientifica valida'
    clean,_=m.clean_text(src2)
    assert 'Gallery\nDescripcion cientifica valida'==clean

def test_normalized_hash():
    assert m.sha_text('ÁB  C\n')==m.sha_text('áb c')

if __name__=='__main__':
    test_tail_preservation();test_isolated_heading_only();test_normalized_hash();print('TESTS: OK')

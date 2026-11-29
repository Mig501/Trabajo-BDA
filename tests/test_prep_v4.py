#!/usr/bin/env python3
"""Pruebas de regresión para los casos especiales de v4; no requiere internet."""
from pathlib import Path
import sys, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import preparar_documentos_lab8_v4 as m

def test_special_text():
    # Fuente de prueba literal y control de delimitadores.
    raw = ('Stars and astronomical discoveries. ' * 220 + '\nList of supernova discoveries\nReferences:\nVisual\nPhotographic\n'
           + 'SN 1988ai in ESO 293g34.\nSN 1996A. galaxy.\nSN 1996O. Type Ia.\n'
           + 'SN 1996ad. galaxy.\nSN 1996as. Type II\n\nBooks by Robert Evans\n'
           + 'Evans, Robert (1993). Religious book')
    a,notes = m.clean_text(raw,source_id='wiki:en:3628502')
    assert len(m.recover_evans_supernovae(raw)) == 5
    assert 'SN 1988ai' in a and 'SN 1996as' in a
    assert 'Religious book' not in a
    assert 'supernovas_recuperadas_del_apendice:5' in notes
    raw = 'Astronomy of scientific texts. ' * 150 + '\nSee also\nOther work has irrelevant text.'
    clean, notes = m.clean_text(raw,source_id='wiki:en:3543893')
    assert 'Other work has irrelevant' not in clean
    raw = ('Una explicación de astronomía. ' * 150) + '\nPara Jung,\nVéase también\nBibliografía'
    clean,notes=m.clean_text(raw,source_id='wiki:es:1618845')
    assert not clean.endswith('Para Jung,')
    assert any('frase_incompleta_del_origen' in x for x in notes)
    assert m.sha_text('ÁB  C\n')==m.sha_text('áb c')

if __name__=='__main__':
    test_special_text()
    print('TESTS V4: OK')

#!/usr/bin/env python3
"""Regresión de limpieza, división citable y decisiones de exclusión de v5."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import preparar_documentos_lab8_v5 as m

def test_headings():
    raw=("El científico descubrió algo importante. "*150)+"\n\nNotas y referencias"
    clean,notes=m.clean_text(raw)
    assert not clean.endswith("Notas y referencias") and any("cabeceras_finales_vacias" in x for x in notes)
    raw=("La olimpiada reúne a estudiantes. "*150)+"\n\nSedes\n\nFuturas\n\nAnteriores"
    clean,notes=m.clean_text(raw)
    assert not any(clean.endswith(x) for x in ("Sedes","Futuras","Anteriores"))

def test_hypatia_boundary():
    # Las tres secciones son natural-paragraph blocks, no dividir en medio de párrafo.
    first=("Las obras de Hipatia y su historia. "*125).strip()
    intro="Tuvo influencia sobre unas obras griegas muy importantes como:"
    following=("La aritmética de Diofanto de Alejandría. "*90).strip()
    text="\n\n".join((first,intro,following))
    parts,warnings=m.segment_article(text, target_words=900,max_words=1000,min_words=50)
    assert len(parts)==2
    assert parts[1].startswith(intro + "\n\n")
    assert "\n\n".join(parts)==text
    assert "intro_lista_movida_a_parte_siguiente" in warnings

def test_decision_rows():
    path=Path(__file__).resolve().parents[1]/"decisiones_calidad_v5.csv"
    with path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    assert len(rows)==101
    assert sum(r['recommended_action']=="EXCLUIR" for r in rows)==80
    known={r["source_document_id"]:r for r in rows}
    for sid in ("wiki:en:49375192","wiki:en:6253522","wiki:es:4219993"):
        assert known[sid]["recommended_action"]=="EXCLUIR"
        assert not known[sid]["decision"],"No atribuir aprobación humana inexistente"

if __name__=='__main__':
    test_headings();test_hypatia_boundary();test_decision_rows()
    print("TESTS V5: OK")

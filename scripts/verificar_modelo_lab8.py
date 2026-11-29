#!/usr/bin/env python3
"""Verifica dinámicamente el modelo E5: dimensión, límite, prefijos y presupuesto.

No deduce los prefijos del modelo: son la convención documentada por intfloat.
Comprueba que ambos roles pueden codificarse y el tokenizador cuenta tokens
especiales. No modifica el corpus ni la base de datos.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_MODEL = "intfloat/multilingual-e5-base"
EXPECTED_DIM = 768
EXPECTED_MAX_LEN = 512
TOKEN_BUDGET = 256
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def main() -> int:
    p = argparse.ArgumentParser(description="Lab 8: comprobación empírica E5")
    p.add_argument("--model", default=EXPECTED_MODEL)
    p.add_argument("--out", type=Path, default=Path("results/lab8/verificacion_modelo.json"))
    args = p.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except ImportError as e:
        raise SystemExit(f"Faltan dependencias (sentence-transformers, numpy): {e}")

    model = SentenceTransformer(args.model)
    dim = model.get_sentence_embedding_dimension()  # ST canónica
    if hasattr(model, "get_embedding_dimension"):
        dim_alt = model.get_embedding_dimension()
        if dim_alt is not None and int(dim_alt) != int(dim):
            raise AssertionError("Dimensiones inconsistentes entre métodos")
    maximum = getattr(model, "max_seq_length", None)
    if maximum is None:
        maximum = model.get_max_seq_length()
    tok = model.tokenizer

    query_text = QUERY_PREFIX + "¿Quién descubrió un nuevo elemento químico?"
    passage_text = PASSAGE_PREFIX + "En el siglo XIX se produjeron varios descubrimientos científicos."
    vectors = model.encode([query_text, passage_text],
                           normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=False)
    vec_dim = int(vectors.shape[1])
    assert len(vectors.shape) == 2 and vectors.shape[0] == 2, "Forma inesperada"
    assert vec_dim == int(dim), f"encode produjo {vec_dim} dimensiones, API indicó {dim}"
    assert vec_dim == EXPECTED_DIM, f"schema.sql VECTOR({EXPECTED_DIM}) no encaja con {vec_dim}"
    assert int(maximum) == EXPECTED_MAX_LEN, f"Máximo encontrado {maximum}, esperado {EXPECTED_MAX_LEN}"
    assert int(maximum) >= TOKEN_BUDGET
    assert bool(np.isfinite(vectors).all()), "Embeddings contienen NaN o Inf"

    def token_count(text: str) -> int:
        return len(tok(text, truncation=False, add_special_tokens=True)["input_ids"])

    overhead_query = token_count(QUERY_PREFIX)
    overhead_passage = token_count(PASSAGE_PREFIX)
    test_tokens_query = token_count(query_text)
    test_tokens_passage = token_count(passage_text)
    assert max(test_tokens_query, test_tokens_passage) <= TOKEN_BUDGET
    assert overhead_passage < TOKEN_BUDGET

    # Construir un ejemplo cerca del límite y contar los tokens REALES
    # del string completo que verá el modelo, no una suma aproximada.
    synthetic = ("En 1869 se publicó una propuesta científica de clasificación "
                 "de los elementos químicos. " * 100)
    raw_token_ids = tok(synthetic, add_special_tokens=False, truncation=False)["input_ids"]
    nominal_usable = TOKEN_BUDGET - overhead_passage
    fit = None
    for n in range(nominal_usable, max(1, nominal_usable - 32), -1):
        decoded = tok.decode(raw_token_ids[:n], skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
        actual_count = token_count(PASSAGE_PREFIX + decoded)
        if actual_count <= TOKEN_BUDGET:
            fit = (n, actual_count)
            break
    assert fit is not None, "No se logró formar una muestra bajo el límite"

    data = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "OK",
        "model_name": args.model,
        "embedding_dimension_api": int(dim),
        "embedding_dimension_actual": vec_dim,
        "max_seq_length_actual": int(maximum),
        "query_prefix_documented": QUERY_PREFIX,
        "passage_prefix_documented": PASSAGE_PREFIX,
        "query_tokens_test": test_tokens_query,
        "passage_tokens_test": test_tokens_passage,
        "passage_prefix_and_special_tokens": overhead_passage,
        "query_prefix_and_special_tokens": overhead_query,
        "baseline_budget_including_prefix_and_special": TOKEN_BUDGET,
        "nominal_usable_body_tokens": nominal_usable,
        "near_limit_body_tokens": fit[0],
        "near_limit_input_tokens": fit[1],
        "vectors_l2_norm": [float(np.linalg.norm(row)) for row in vectors],
        "note": "Los prefijos no se infieren de encode(): se basan en la convención publicada del modelo E5."
    }
    assert all(math.isclose(x, 1.0, abs_tol=0.0001) for x in data["vectors_l2_norm"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in ("model_name", "embedding_dimension_actual", "max_seq_length_actual",
                 "passage_prefix_and_special_tokens", "nominal_usable_body_tokens",
                 "near_limit_input_tokens", "status"):
        print(f"{name}: {data[name]}")
    print("Informe:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

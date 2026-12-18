"""Candidate pipelines and per-prediction explanations."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from jnc.text import JapaneseTokenizer

FEATURE_SETS = ("char", "word", "word+char")


def _identity(text: str) -> str:
    return text


def build_vectorizer(kind: str):
    char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 3), min_df=3, max_features=200_000, sublinear_tf=True
    )
    word = TfidfVectorizer(
        tokenizer=JapaneseTokenizer(),
        preprocessor=_identity,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
    )
    if kind == "char":
        return char
    if kind == "word":
        return word
    if kind == "word+char":
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(f"unknown feature set {kind!r}")


def build_pipeline(kind: str, C: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", build_vectorizer(kind)),
            ("clf", LogisticRegression(C=C, max_iter=3000)),
        ]
    )


def feature_names(pipeline: Pipeline) -> np.ndarray:
    return np.asarray(pipeline.named_steps["tfidf"].get_feature_names_out())


def explain(pipeline: Pipeline, text: str, class_index: int, top_k: int = 8) -> list[dict]:
    """Terms that pushed this text towards ``class_index``.

    For a linear model the contribution of each term is exactly
    tf-idf value × class weight, so the explanation is faithful, not approximate.
    """
    x = pipeline.named_steps["tfidf"].transform([text])
    weights = pipeline.named_steps["clf"].coef_
    if weights.shape[0] == 1:  # binary problem: one row, positive = classes_[1]
        coef = weights[0] if class_index == 1 else -weights[0]
    else:
        coef = weights[class_index]
    idx = x.indices
    contrib = x.data * coef[idx]
    order = np.argsort(-contrib)[:top_k]
    names = feature_names(pipeline)
    out = []
    for i in order:
        if contrib[i] <= 0:
            break
        term = str(names[idx[i]]).split("__", 1)[-1]  # drop FeatureUnion prefix
        out.append({"term": term, "weight": round(float(contrib[i]), 4)})
    return out

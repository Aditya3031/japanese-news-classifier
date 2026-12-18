import pytest

from jnc.models import FEATURE_SETS, build_pipeline, explain

DOCS = [
    ("試合でゴールを決めた選手が勝利に貢献した", "sports"),
    ("サッカー代表が試合に勝利しゴールを喜んだ", "sports"),
    ("野球の試合で選手がホームランを打った", "sports"),
    ("新しいスマートフォンのカメラ性能が向上した", "tech"),
    ("パソコンとスマートフォンのアプリを比較する", "tech"),
    ("最新パソコンのバッテリー性能を検証した", "tech"),
]


@pytest.mark.parametrize("kind", FEATURE_SETS)
def test_pipeline_learns_toy_topics(kind):
    texts, labels = zip(*DOCS)
    pipe = build_pipeline(kind, C=10).fit(list(texts), list(labels))
    assert pipe.predict(["選手が試合でゴール"])[0] == "sports"
    assert pipe.predict(["スマートフォンとパソコン"])[0] == "tech"


def test_explain_returns_positive_evidence():
    texts, labels = zip(*DOCS)
    pipe = build_pipeline("word", C=10).fit(list(texts), list(labels))
    cls = list(pipe.named_steps["clf"].classes_).index("sports")
    evidence = explain(pipe, "選手が試合でゴールを決めた", cls)
    terms = [e["term"] for e in evidence]
    assert any(t in terms for t in ("選手", "試合", "ゴール"))
    assert all(e["weight"] > 0 for e in evidence)

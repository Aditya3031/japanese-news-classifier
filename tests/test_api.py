import joblib
import pytest
from fastapi.testclient import TestClient

from jnc import api
from jnc.models import build_pipeline
from jnc.text import CATEGORIES


@pytest.fixture
def client(tmp_path, monkeypatch):
    texts = ["試合でゴールを決めた選手", "サッカーの試合に勝利", "スマートフォンの新機能", "パソコンのアプリ"]
    labels = ["sports-watch", "sports-watch", "smax", "smax"]
    pipe = build_pipeline("word", C=10).fit(texts, labels)
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipe, "meta": {"features": "word", "test_macro_f1": 0.9}, "categories": CATEGORIES}, path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    api.load_model.cache_clear()
    yield TestClient(api.app)
    api.load_model.cache_clear()


def test_classify(client):
    res = client.post("/api/classify", json={"text": "選手が試合でゴールを決めた"})
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"]["category"] == "sports-watch"
    assert body["prediction"]["label_en"] == "Sports"
    assert abs(sum(r["probability"] for r in body["ranking"]) - 1) < 1e-3
    assert body["evidence"]


def test_empty_text_rejected(client):
    assert client.post("/api/classify", json={"text": ""}).status_code == 422


def test_missing_model_is_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "none.joblib")
    api.load_model.cache_clear()
    res = TestClient(api.app).post("/api/classify", json={"text": "テスト"})
    assert res.status_code == 503


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200 and "ニュース" in res.text

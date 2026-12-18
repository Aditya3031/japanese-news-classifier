"""Train and evaluate Japanese news topic classifiers.

Compares three feature sets (character n-grams, MeCab word n-grams, both) on
three versions of the text:

  raw     title + body exactly as published
  light   series tags, related-link trailers and URLs removed
  strict  also bylines, the network's own name, credit lines and list markers

The drop from raw to strict measures how much a model "cheats" by recognising
the source site. Hyper-parameters are chosen on a validation split; the test
split is touched once at the end. The best strict-text model is saved.

Usage:
    python scripts/train.py                 # full comparison (~10 min on a laptop CPU)
    python scripts/train.py --quick         # char + word only, one C value
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from jnc.models import FEATURE_SETS, build_pipeline, feature_names  # noqa: E402
from jnc.text import CATEGORIES, LEVELS, prepare  # noqa: E402

DATA = ROOT / "data" / "livedoor.csv"
ARTIFACTS = ROOT / "artifacts"
SEED = 42


def load(level: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(DATA).fillna("")
    texts = [prepare(t, b, level=level) for t, b in zip(df.title, df.body)]
    return texts, df.category.to_numpy()


def split(n: int, y: np.ndarray):
    idx = np.arange(n)
    train, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=SEED)
    return train, val, test


def pick(xs, idx):
    return [xs[i] for i in idx]


def top_terms(pipeline, k: int = 12) -> dict[str, list[str]]:
    names = feature_names(pipeline)
    clf = pipeline.named_steps["clf"]
    out = {}
    for i, cls in enumerate(clf.classes_):
        order = np.argsort(-clf.coef_[i])[:k]
        out[cls] = [str(names[j]).split("__", 1)[-1] for j in order]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    feature_sets = ("char", "word") if args.quick else FEATURE_SETS
    c_grid = (10.0,) if args.quick else (1.0, 10.0, 100.0)

    results = []
    best = None  # (val_f1, pipeline, row, pred, y_te) for strict text
    _, y = load(level="raw")
    train_idx, val_idx, test_idx = split(len(y), y)
    print(f"{len(y)} articles · train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}")

    for level in LEVELS:
        texts, _ = load(level=level)
        X_tr, X_va, X_te = pick(texts, train_idx), pick(texts, val_idx), pick(texts, test_idx)
        y_tr, y_va, y_te = y[train_idx], y[val_idx], y[test_idx]
        for kind in feature_sets:
            scored = []
            for C in c_grid:
                t0 = time.perf_counter()
                pipe = build_pipeline(kind, C=C).fit(X_tr, y_tr)
                val_f1 = f1_score(y_va, pipe.predict(X_va), average="macro")
                scored.append((val_f1, C, pipe, time.perf_counter() - t0))
            val_f1, C, pipe, secs = max(scored, key=lambda s: s[0])
            pred = pipe.predict(X_te)
            row = {
                "text": level,
                "features": kind,
                "C": C,
                "val_macro_f1": round(float(val_f1), 4),
                "test_accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "test_macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
                "train_seconds": round(secs, 1),
            }
            results.append(row)
            print(
                f"{row['text']:<8}{kind:<11} C={C:<6} val F1 {row['val_macro_f1']:.4f}  "
                f"test acc {row['test_accuracy']:.4f}  test F1 {row['test_macro_f1']:.4f}",
                flush=True,
            )
            if level == "strict" and (best is None or val_f1 > best[0]):
                best = (val_f1, pipe, row, pred, y_te)

    _, pipe, row, pred, y_te = best
    ARTIFACTS.mkdir(exist_ok=True)

    labels = list(CATEGORIES)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, labels=labels, display_labels=[CATEGORIES[c][0] for c in labels],
        xticks_rotation=60, cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(f"Test confusion matrix — {row['features']} features, strict cleaning")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion_matrix.png", dpi=130)

    report = {
        "dataset": {"articles": int(len(y)), "train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "selected": row,
        "results": results,
        "per_class": classification_report(y_te, pred, output_dict=True, zero_division=0),
        "top_terms": top_terms(pipe),
        "trained_date": date.today().isoformat(),
    }
    (ARTIFACTS / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": pipe, "meta": row, "categories": CATEGORIES}, ARTIFACTS / "model.joblib", compress=3)
    print(f"\nSelected {row['features']} (strict) — test macro-F1 {row['test_macro_f1']:.4f}")
    print(f"Saved {ARTIFACTS / 'model.joblib'}")


if __name__ == "__main__":
    main()

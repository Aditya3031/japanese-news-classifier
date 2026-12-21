# Japanese News Topic Classifier · ニュース記事トピック分類

[![CI](https://github.com/Aditya3031/japanese-news-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Aditya3031/japanese-news-classifier/actions/workflows/ci.yml)

Classifies Japanese news articles into 9 topics, explains every prediction with the terms that drove
it, and serves the model through a FastAPI service with a small web demo.

The interesting part is not the accuracy, it is **what the model was actually reading**. On the
standard livedoor news corpus a plain model scores 96%, but part of that comes from recognising the
*publisher* (series tags, bylines, the site's own name) rather than the topic. This project measures
that leakage, removes it step by step, and ships the model trained on cleaned text.

**Stack:** Python · scikit-learn · MeCab (fugashi + UniDic) · FastAPI · pytest · Docker

<p align="center"><img src="docs/img/demo.jpg" width="560" alt="Web demo: a movie headline classified as 映画エンタメ with the terms that drove the prediction"></p>

## Results

7,367 articles, stratified 70 / 15 / 15 split (5,156 train / 1,105 validation / 1,106 test).
Regularisation chosen on validation; test set used once. Macro-F1 on the test set:

| Features | Raw text | Light cleaning | Strict cleaning |
|---|---|---|---|
| Character 2–3-grams | **0.962** | **0.946** | **0.941** |
| MeCab words, 1–2-grams | 0.948 | 0.928 | 0.927 |
| Words + characters | 0.957 | 0.946 | 0.941 |

- **Light cleaning** removes series tags (`【Sports Watch】`, `【デジ通】`), "related links" trailers and URLs.
- **Strict cleaning** also removes what the top features of the light model revealed: bylines
  (`記事執筆:`), the network's own name (`livedoor HOMME`), credit lines and decorative list markers.

The shipped model is character n-grams + logistic regression on strictly cleaned text.

![Confusion matrix](artifacts/confusion_matrix.png)

## What the model learned

Top character n-grams per topic (from `artifacts/report.json`):

| Topic | Strongest features | Kind of signal |
|---|---|---|
| Sports | 選手, 試合, 代表, 野球, サッカー | topic |
| Movies | 映画, 公開, 本作, 作品, 演じ | topic |
| Men's lifestyle | ビジネス, 転職, ゴルフ, クルマ | topic (was the site name before strict cleaning) |
| Smartphones | スマートフォン, ています | topic + style (was the byline `記事執筆:` before) |
| Topical news | ネット掲示板 | topic |
| Women's lifestyle (Peachy) | です。, ます。, 女子 | **writing style** (polite register) |
| Electronics | ことだ。, ソニー | **writing style** (plain だ form) + brands |

Findings:

1. **Leakage is real but moderate.** Removing publisher signals costs about 2 points of macro-F1
   (0.962 → 0.941). A model evaluated on raw text overstates how well it reads topics.
2. **Inspecting features finds leaks that metrics don't.** The second cleaning pass came entirely from
   reading the light model's top features; the accuracy drop alone would not have shown *what* leaked.
3. **Character n-grams beat MeCab words** at every cleaning level (0.941 vs 0.927). Japanese compounds
   split unpredictably (スマートフォン → スマート + フォン), and character 2–3-grams capture both kanji
   compounds and katakana loanwords without depending on the dictionary.
4. **Some sites are separable by style, not topic.** Peachy and the electronics site are partly
   recognised by politeness register (です/ます vs だ). That is genuine house style rather than
   boilerplate, so it is reported rather than removed — but a classifier for *topic* on text from
   other publishers would lose this cue.
5. **Hardest class: men's lifestyle (F1 0.86)**, which overlaps with electronics, cars and business.

Per-class F1 (strict, character model): IT 0.985 · smartphones 0.981 · movies 0.974 · sports 0.968 ·
topical news 0.955 · single women's lifestyle 0.931 · electronics 0.920 · women's lifestyle 0.898 ·
men's lifestyle 0.859.

## Explanations

For a linear model the contribution of a term to a class is exactly *tf-idf value × class weight*,
so `/api/classify` returns faithful evidence, not an approximation:

```bash
curl -X POST localhost:8000/api/classify -H "Content-Type: application/json" \
  -d '{"text": "ワールドカップ予選で日本代表が逆転勝利。後半に途中出場したフォワードが決勝ゴールを決めた。"}'
```

```json
{
  "prediction": {"category": "sports-watch", "label_en": "Sports", "label_ja": "Sports Watch", "probability": 0.9543},
  "evidence": [
    {"term": "日本代", "weight": 0.354}, {"term": "本代表", "weight": 0.354},
    {"term": "代表", "weight": 0.3183}, {"term": "出場", "weight": 0.2974}
  ],
  "ranking": ["… all 9 topics with probabilities …"]
}
```

## Project structure

```
scripts/download_data.py   download the corpus and convert it to data/livedoor.csv
scripts/train.py           3 feature sets × 3 cleaning levels; saves model + report + confusion matrix
src/jnc/text.py            NFKC normalisation, boilerplate removal (raw/light/strict), MeCab tokenizer
src/jnc/models.py          TF-IDF pipelines, logistic regression, per-prediction explanations
src/jnc/api.py             FastAPI service (/api/classify, /api/model, /api/health, web demo at /)
tests/                     text cleaning, tokenizer, pipelines, API (pytest)
artifacts/                 trained model, report.json, confusion matrix
```

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python scripts/download_data.py      # ~9 MB, livedoor news corpus
python scripts/train.py              # full comparison, ~45 min on a laptop CPU (--quick for a fast run)
uvicorn jnc.api:app --port 8000      # web demo: http://localhost:8000  · API docs: /docs
python -m pytest
```

A trained model is included in `artifacts/`, so the API and demo run without retraining.

**Docker:** `docker build -t jnc . && docker run -p 8000:8000 jnc`

## Data

[livedoor news corpus](https://www.rondhuit.com/download.html#ldcc) by RONDHUIT, licensed
CC BY-ND 2.1 JP. The corpus is downloaded at run time and is not redistributed in this repository.

## License

Code: MIT, see [LICENSE](LICENSE). Data licensing is described above.

## Behind the project

Why I built this, what I tried, what was hard and what I would improve next: [STORY.md](STORY.md).

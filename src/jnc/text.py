"""Text normalisation, boilerplate removal and Japanese tokenisation."""
from __future__ import annotations

import re
import unicodedata

# Category display names (corpus folder → English / Japanese label).
CATEGORIES = {
    "dokujo-tsushin": ("Single women's lifestyle", "独女通信"),
    "it-life-hack": ("IT & life hacks", "ITライフハック"),
    "kaden-channel": ("Consumer electronics", "家電チャンネル"),
    "livedoor-homme": ("Men's lifestyle", "livedoor HOMME"),
    "movie-enter": ("Movies & entertainment", "映画エンタメ"),
    "peachy": ("Women's lifestyle & beauty", "Peachy"),
    "smax": ("Smartphones & mobile", "エスマックス"),
    "sports-watch": ("Sports", "Sports Watch"),
    "topic-news": ("Topical news", "トピックニュース"),
}

_URL = re.compile(r"https?://\S+")
_BRACKET_TAG = re.compile(r"【[^】]{1,30}】")
# Sections that close most articles: related links / related articles / source credits.
_TRAILER = re.compile(r"(■|◆|●)?\s*(関連リンク|関連記事|関連情報|【関連記事】).*", re.S)


def normalize(text: str) -> str:
    """NFKC (full-width → half-width ASCII, unified kana), lowercase, squeeze spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


# Second-pass signals found by inspecting the top features of a model trained
# on lightly cleaned text: bylines, the network's own name, credit lines and
# decorative list markers that only some sites use.
_BYLINE = re.compile(r"記事執筆\s*[:：]\s*\S*")
_SITE_NAME = re.compile(r"livedoor\s*homme|livedoor|ライブドア|homme", re.I)
_CREDIT = re.compile(r"[（(][^（）()]{0,30}[／/][^（）()]{0,30}[)）]|[（(]文\s*[=＝・:：][^)）]{0,30}[)）]")
_MARKERS = re.compile(r"[■□◆◇●○▼▽★☆※]")

LEVELS = ("raw", "light", "strict")


def strip_boilerplate(text: str, level: str = "strict") -> str:
    """Remove signals that identify the SOURCE SITE rather than the topic.

    The livedoor corpus is built from nine sites, and many articles carry the
    site's own signature: bracketed series tags (【Sports Watch】, 【デジ通】),
    trailing "related links" blocks that name the site, and URLs. A classifier
    that learns those is recognising the publisher, not reading the article.

    Levels: ``raw`` (unchanged), ``light`` (tags, trailers, URLs) and
    ``strict`` (also bylines, the network's name, credit lines, list markers).
    """
    if level == "raw":
        return text
    text = _TRAILER.sub("", text)
    text = _BRACKET_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    if level == "strict":
        text = _BYLINE.sub(" ", text)
        text = _CREDIT.sub(" ", text)
        text = _SITE_NAME.sub(" ", text)
        text = _MARKERS.sub(" ", text)
    return text


def prepare(title: str, body: str, level: str = "strict") -> str:
    """Title + body → normalised text at the given cleaning level."""
    return normalize(strip_boilerplate(f"{title}\n{body}", level))


# Content-word parts of speech (UniDic top-level tags).
_KEEP_POS = {"名詞", "動詞", "形容詞", "形状詞", "副詞"}


class JapaneseTokenizer:
    """MeCab (fugashi + UniDic) tokenizer returning base forms of content words.

    Japanese has no spaces, so word-level features need morphological analysis.
    Using the lemma folds conjugations together (食べた / 食べます → 食べる).
    Picklable: the MeCab tagger is created lazily and dropped on pickling.
    """

    def __init__(self) -> None:
        self._tagger = None

    def _get_tagger(self):
        if self._tagger is None:
            import fugashi

            self._tagger = fugashi.Tagger()
        return self._tagger

    def __call__(self, text: str) -> list[str]:
        tokens = []
        for word in self._get_tagger()(text):
            feature = word.feature
            pos = getattr(feature, "pos1", None)
            if pos not in _KEEP_POS or getattr(feature, "pos2", None) == "数詞":
                continue
            lemma = getattr(feature, "lemma", None) or word.surface
            lemma = lemma.split("-")[0]  # UniDic lemmas may carry a gloss suffix
            if len(lemma) == 1 and lemma.isascii():
                continue
            tokens.append(lemma)
        return tokens

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self._tagger = None

from jnc.text import JapaneseTokenizer, normalize, prepare, strip_boilerplate


def test_normalize_nfkc_and_lowercase():
    assert normalize("ＡＢＣ　ｱｲｳ  テスト") == "abc アイウ テスト"


def test_strip_boilerplate_removes_publisher_signals():
    text = "【Sports Watch】見出し\n本文。http://example.com\n■関連リンク\n・Sports Watch 公式"
    cleaned = strip_boilerplate(text)
    assert "Sports Watch" not in cleaned
    assert "関連リンク" not in cleaned
    assert "http" not in cleaned
    assert "本文" in cleaned


def test_prepare_raw_keeps_signals():
    assert "sports watch" in prepare("【Sports Watch】見出し", "本文", level="raw")


def test_tokenizer_returns_lemmas_of_content_words():
    tokens = JapaneseTokenizer()("新しいカメラを買いました")
    assert "カメラ" in tokens
    assert "買う" in tokens          # 買いました → 買う
    assert "を" not in tokens         # particles dropped


def test_tokenizer_is_picklable():
    import pickle

    tok = pickle.loads(pickle.dumps(JapaneseTokenizer()))
    assert tok("映画を見る")


def test_strict_level_removes_bylines_site_name_and_markers():
    text = "新機能を紹介する。■ポイント\n記事執筆:sora\n(オフィスエムツー/オオノマキ)\nlivedoor HOMME 編集部"
    light = strip_boilerplate(text, level="light")
    strict = strip_boilerplate(text, level="strict")
    assert "記事執筆" in light and "livedoor" in light
    for signal in ("記事執筆", "livedoor", "HOMME", "■", "オオノマキ"):
        assert signal not in strict
    assert "新機能" in strict

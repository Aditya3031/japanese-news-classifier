# The story behind this project

## Where the idea came from

I'm learning Japanese, and I wanted an NLP project that wasn't just another English sentiment classifier.
Japanese is interesting for machine learning because there are no spaces between words, so even "split the
text into words" is a real decision.

I picked the livedoor news corpus because it's the standard Japanese text classification dataset. When I
looked at existing results, people were getting 95%+ accuracy very easily. That made me suspicious. When a
task looks that easy, the model is often using a shortcut.

## What I planned to do

- Build a solid, explainable classifier: TF-IDF plus logistic regression, so I can see exactly which terms
  drive each prediction.
- Compare two ways of splitting Japanese text: MeCab word segmentation and plain character n-grams.
- Find out **what the model is really reading**: the topic, or clues about which website the article came
  from.
- Serve the model through an API with a small web demo.

## The challenges

**The shortcut was real.** Each topic in this corpus comes from a different website. Articles contain
series tags like `【Sports Watch】`, bylines and the site's own name. The model was partly recognising the
publisher, not the topic. I removed these step by step ("light" and then "strict" cleaning) and measured
the drop: from 0.962 to 0.941 macro-F1.

**Metrics alone didn't show the leak.** The second round of cleaning came entirely from reading the model's
top features. The score drop told me *something* leaked, but only looking inside the model told me *what*.
That was the most important lesson of the project.

**Where to stop cleaning.** Some sites are recognisable by writing style. One uses polite です/ます, another
uses plain だ. That's not boilerplate, it's how those sites write. I decided to report it instead of removing
it, but a topic classifier used on other publishers would lose that clue.

**MeCab vs characters.** I expected proper word segmentation to win. It didn't. Character 2–3-grams beat MeCab
words at every cleaning level, because compound words like スマートフォン split unpredictably, while character
n-grams catch them anyway.

**Setup pain.** Getting MeCab and its dictionary to work on Windows and in Docker took more time than I want to
admit.

## What I learned

- High accuracy is a reason to look closer, not to celebrate.
- Interpretable models are a debugging tool, not just a nice extra.
- For Japanese, simple character-level features are a very strong baseline.
- Explanations should be faithful. For a linear model I can give the exact contribution of each term instead
  of an approximation.

## What still needs work

- **Test on other publishers.** The real test of a topic classifier is news from sites it has never seen.
- **Compare with a Japanese BERT model**, to see how much a transformer adds once the shortcuts are gone.
- **Men's lifestyle is the weakest class** (F1 0.86) because it overlaps with electronics, cars and
  business. It needs more or better-defined data.
- **Deploy the demo publicly** so people can try it without running Docker.

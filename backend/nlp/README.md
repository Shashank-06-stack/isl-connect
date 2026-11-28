# NLP module: integration guide

The app talks to translation code **only** through the two interfaces in
[`interface.py`](interface.py):

| Direction | Interface | Input | Output |
|---|---|---|---|
| Sign → Speech | `GlossToTextTranslator.translate(glosses: list[str])` | recognised gloss sequence, e.g. `["YOU", "NAME", "WHAT"]` | `GlossToTextResult(text="What is your name?", ...)` |
| Speech → Sign | `TextToGlossTranslator.translate(text: str)` | English text | `TextToGlossResult(glosses=[GlossToken(...), ...], ...)` |

## Current implementation: rule-based fallback

[`fallback/rules.py`](fallback/rules.py) together with [`fallback/lexicon.json`](fallback/lexicon.json) is a
**transparent baseline**, not a translation model. Every result it returns has
`is_fallback = True`, and the UI labels it "Fallback NLP".

It applies a small set of heuristics:

* **English → gloss**
  * drops articles, copulas and auxiliaries
  * moves time words to the front
  * puts the verb after the object, following the SOV tendency
  * puts negation after the verb
  * puts the wh-word at the end
  * fingerspells unknown words
  * adds non-manual markers: raised eyebrows for yes/no questions, furrowed brows for wh-questions
* **Gloss → English**
  * merges fingerspelled letters into a word
  * moves the wh-word to the front
  * inserts the copula and auxiliaries
  * takes tense from time signs
  * applies basic agreement and verb prepositions

You can extend `lexicon.json` (entries, phrases, gloss_phrases) without touching code.

## Plugging in your own model

1. Create a module anywhere on the Python path, for example `backend/nlp/custom/my_model.py`:

```python
from nlp.interface import (GlossToTextTranslator, GlossToTextResult,
                           TextToGlossTranslator, TextToGlossResult, GlossToken)

class MyGlossToText(GlossToTextTranslator):
    name = "seq2seq-v1"
    is_fallback = False

    def __init__(self):
        self.model = ...  # load weights once

    def translate(self, glosses):
        text = self.model.generate(" ".join(glosses))
        return GlossToTextResult(glosses=glosses, text=text, provider=self.name,
                                 is_fallback=False, confidence="medium")

class MyTextToGloss(TextToGlossTranslator):
    name = "seq2seq-v1"
    is_fallback = False

    def translate(self, text):
        glosses = self.model.to_gloss(text)        # -> ["YOU", "NAME", "WHAT"]
        return TextToGlossResult(text, [GlossToken(g) for g in glosses], self.name, False,
                                 sentence_type="wh-question")
```

2. Point the app at it. Use **either** environment variables:

```bash
set ISL_NLP_GLOSS_TO_TEXT=nlp.custom.my_model:MyGlossToText
set ISL_NLP_TEXT_TO_GLOSS=nlp.custom.my_model:MyTextToGloss
```

or `backend/nlp/config.json`:

```json
{ "gloss_to_text": "nlp.custom.my_model:MyGlossToText",
  "text_to_gloss": "nlp.custom.my_model:MyTextToGloss" }
```

3. Restart the backend, or call `POST /api/nlp/reload`. The System page shows which provider is active.
   If your class fails to load, the error appears there and the app keeps running on the fallback.

## Contract details

* Glosses are UPPER-CASE. Multi-word signs use hyphens (`THANK-YOU`). Single letters `A`–`Z` are fingerspelling.
  Labels starting with `_` (for example `_IDLE`) are background classes and are never passed to you.
* For `TextToGlossResult`, set `GlossToken.kind="fingerspell"` and fill `letters` for words that should be spelled out.
* Gloss names should match the sign-animation manifest (`assets/signs/manifest.json`) so the avatar can find them.
  Any gloss without an asset is shown as *"Animation not available for this sign yet."*
* Keep `translate()` synchronous and reasonably fast (< 300 ms). It is called from a FastAPI worker thread.

REST endpoints: `POST /api/nlp/gloss-to-text {"glosses": [...]}` and `POST /api/nlp/text-to-gloss {"text": "..."}`.

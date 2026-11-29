"""Claude-based translators (both directions), with the rule-based translators as an automatic fallback.

Enabled automatically when an Anthropic API key is available (ANTHROPIC_API_KEY, or the file
backend/data/anthropic_api_key.txt). Any API error, timeout, refusal or invalid answer falls back to the
rules for that request, so translation never stops working.

* Gloss -> English: turns recognised ISL glosses into a natural English sentence.
* English -> gloss: reorders English into ISL gloss order. It may only use signs that exist in the sign
  library (so the avatar never shows an invented gesture); anything else is fingerspelled.
"""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path

from .fallback.rules import Lexicon, RuleBasedGlossToText, RuleBasedTextToGloss
from .interface import (GlossToken, GlossToTextResult, GlossToTextTranslator, TextToGlossResult,
                        TextToGlossTranslator)

MODEL = os.environ.get("ISL_NLP_MODEL", "claude-opus-5-5")
KEY_FILE = Path(__file__).resolve().parent.parent / "data" / "anthropic_api_key.txt"


def api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"].strip()
    if KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
        return k or None
    return None


def available() -> bool:
    if not api_key():
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _client():
    import anthropic

    return anthropic.Anthropic(api_key=api_key(), timeout=25.0, max_retries=1)


def _vocabulary() -> list[str]:
    """Signs the avatar can actually show (sign library) plus its aliases."""
    try:
        from app.services import sign_library

        data = sign_library.load()
        return sorted(set(data.get("signs", {})) | set(data.get("aliases", {})))
    except Exception:
        return []


def _ask(system: str, user: str, schema: dict, max_tokens: int = 2048) -> dict:
    """One Claude call with a JSON-schema answer. Raises on any problem (caller falls back)."""
    client = _client()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the model declines, the API retries on a fallback model in the same call
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined this request")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("answer was cut off")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


class _LRU(OrderedDict):
    def __init__(self, size=256):
        super().__init__()
        self.size = size

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = make()
        self[key] = value
        if len(self) > self.size:
            self.popitem(last=False)
        return value


# ---------------------------------------------------------------- gloss -> English
G2T_SYSTEM = """You translate Indian Sign Language (ISL) gloss sequences into natural English.

The input is a list of ISL glosses produced by a sign recogniser, in signing order. ISL grammar differs
from English: time words usually come first, the verb comes after the object (subject-object-verb),
wh-question words (WHAT, WHERE, WHO, HOW, WHY, WHEN) usually come at the end, negation (NOT, NO) follows
the verb, and there are no articles, copulas or verb endings. Single letters (A, B, C ...) next to each
other are fingerspelling: join them into one word (often a name). Glosses joined by -OR- (e.g.
STORE-OR-SHOP) mean either word; pick the one that fits.

Write one short, natural English sentence (or two if clearly needed) that says what the signer meant.
Do not add facts that are not in the glosses. If the sequence is a single greeting or word, a short
answer like "Hello." is right. confidence: "high" when the meaning is clear, "medium" when you had to
guess some structure, "low" when the glosses do not form a clear message (the recogniser may have made
mistakes)."""

G2T_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "confidence": {"type": "string", "enum": ["high", "medium", "low"]}},
    "required": ["text", "confidence"],
    "additionalProperties": False,
}


class ClaudeGlossToText(GlossToTextTranslator):
    name = f"claude ({MODEL})"
    is_fallback = False

    def __init__(self, lexicon: Lexicon | None = None):
        self.fallback = RuleBasedGlossToText(lexicon or Lexicon())
        self.cache = _LRU()
        self.last_error: str | None = None

    def translate(self, glosses: list[str]) -> GlossToTextResult:
        glosses = [g for g in glosses if g and not g.startswith("_")]
        if not glosses:
            return self.fallback.translate(glosses)
        try:
            data = self.cache.get_or(tuple(glosses), lambda: _ask(G2T_SYSTEM, json.dumps(glosses), G2T_SCHEMA, 1024))
            text = str(data.get("text", "")).strip()
            if not text:
                raise ValueError("empty translation")
            self.last_error = None
            return GlossToTextResult(glosses=glosses, text=text, provider=self.name, is_fallback=False,
                                     confidence=data.get("confidence", "unknown"))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            r = self.fallback.translate(glosses)
            r.notes.append(f"AI translation unavailable ({type(exc).__name__}); used the rule-based fallback")
            return r

    def status(self) -> dict:
        return {"name": self.name, "is_fallback": False, "ready": True, "last_error": self.last_error}


# ---------------------------------------------------------------- English -> gloss
T2G_SYSTEM = """You translate English into Indian Sign Language (ISL) gloss order for a signing avatar.

ISL grammar: time words first (YESTERDAY, TOMORROW, NOW ...), then topic/subject, object, verb
(subject-object-verb); wh-question words (WHAT, WHERE, WHO, HOW, WHY, WHEN) at the end; negation after
the verb; no articles (a, an, the), no copulas (am, is, are, was), no auxiliaries, no verb endings
(use the base sign: going -> GO, ate -> EAT); pronouns I/ME -> I, you -> YOU, he/she -> HE or SHE only if
available, otherwise point words are dropped.

You may ONLY output glosses from the VOCABULARY below (the signs the avatar can show), written exactly as
listed. If a needed word has no sign in the vocabulary, choose a vocabulary sign with the same meaning
(e.g. "glad" -> HAPPY) only when the meaning is truly the same; otherwise output it with kind
"fingerspell" and the English word in "gloss" (names, places and rare words are usually fingerspelled).
Never invent glosses. Keep the signer's meaning; drop words that ISL does not sign.

sentence_type: "statement", "wh-question", "yes-no-question", "greeting" or "mixed".
nonmanual: the facial expression to use, e.g. "raised eyebrows (yes/no question)",
"furrowed brows (wh-question)", or null for a plain statement.

VOCABULARY:
{vocab}"""

T2G_SCHEMA = {
    "type": "object",
    "properties": {
        "tokens": {"type": "array", "items": {
            "type": "object",
            "properties": {"gloss": {"type": "string"}, "kind": {"type": "string", "enum": ["sign", "fingerspell"]},
                           "source": {"type": "string"}},
            "required": ["gloss", "kind", "source"], "additionalProperties": False}},
        "sentence_type": {"type": "string", "enum": ["statement", "wh-question", "yes-no-question", "greeting", "mixed"]},
        "nonmanual": {"type": ["string", "null"]},
    },
    "required": ["tokens", "sentence_type", "nonmanual"],
    "additionalProperties": False,
}


class ClaudeTextToGloss(TextToGlossTranslator):
    name = f"claude ({MODEL})"
    is_fallback = False

    def __init__(self, lexicon: Lexicon | None = None):
        self.fallback = RuleBasedTextToGloss(lexicon or Lexicon())
        self.cache = _LRU()
        self.last_error: str | None = None

    def translate(self, text: str) -> TextToGlossResult:
        text = (text or "").strip()
        vocab = _vocabulary()
        if not text or not vocab:
            return self.fallback.translate(text)
        try:
            system = T2G_SYSTEM.format(vocab=", ".join(vocab))
            data = self.cache.get_or((text, len(vocab)), lambda: _ask(system, text, T2G_SCHEMA, 2048))
            known = set(vocab)
            tokens, notes = [], []
            for t in data.get("tokens", []):
                g = str(t.get("gloss", "")).strip()
                if not g:
                    continue
                if t.get("kind") == "sign" and g.upper() in known:
                    tokens.append(GlossToken(gloss=g.upper(), kind="sign", source=t.get("source", "")))
                else:  # not a sign the avatar has: spell it, never invent a gesture
                    letters = [c for c in re.sub(r"[^A-Za-z0-9]", "", g).upper()]
                    if not letters:
                        continue
                    if t.get("kind") == "sign":
                        notes.append(f"{g}: no sign in the library, fingerspelled")
                    tokens.append(GlossToken(gloss="".join(letters), kind="fingerspell",
                                             source=t.get("source", g), letters=letters))
            if not tokens:
                raise ValueError("no usable glosses")
            nm = data.get("nonmanual")
            if nm:
                tokens[-1].nonmanual = nm
            self.last_error = None
            return TextToGlossResult(input_text=text, glosses=tokens, provider=self.name, is_fallback=False,
                                     sentence_type=data.get("sentence_type", "statement"), notes=notes)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            r = self.fallback.translate(text)
            r.notes.append(f"AI translation unavailable ({type(exc).__name__}); used the rule-based fallback")
            return r

    def status(self) -> dict:
        return {"name": self.name, "is_fallback": False, "ready": True, "last_error": self.last_error}

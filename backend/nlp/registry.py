"""Selects which translator implementations the app uses.

Configuration (first match wins):
  1. Environment variables
        ISL_NLP_GLOSS_TO_TEXT = "package.module:ClassName"
        ISL_NLP_TEXT_TO_GLOSS = "package.module:ClassName"
  2. backend/nlp/config.json   {"gloss_to_text": "...", "text_to_gloss": "..."}
  3. The built-in rule-based fallback.

If a configured provider fails to import or construct, the app logs the error, reports it on the
status page and falls back - it never crashes.
"""
from __future__ import annotations

import importlib
import json
import os
import traceback
from pathlib import Path

from .fallback.rules import Lexicon, RuleBasedGlossToText, RuleBasedTextToGloss
from .interface import GlossToTextTranslator, TextToGlossTranslator

CONFIG_PATH = Path(__file__).with_name("config.json")

_g2t: GlossToTextTranslator | None = None
_t2g: TextToGlossTranslator | None = None
_errors: dict[str, str] = {}


def _spec(key: str, env: str) -> str | None:
    if os.environ.get(env):
        return os.environ[env]
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text()).get(key) or None
        except Exception as exc:
            _errors[key] = f"invalid config.json: {exc}"
    return None


def _load(spec: str, base):
    mod, _, cls = spec.partition(":")
    obj = getattr(importlib.import_module(mod), cls)()
    if not isinstance(obj, base):
        raise TypeError(f"{spec} must subclass {base.__name__}")
    return obj


def load(force: bool = False):
    global _g2t, _t2g
    if _g2t and _t2g and not force:
        return
    _errors.clear()
    lex = Lexicon()
    _g2t = _t2g = None
    for key, env, base, attr in (("gloss_to_text", "ISL_NLP_GLOSS_TO_TEXT", GlossToTextTranslator, "_g2t"),
                                 ("text_to_gloss", "ISL_NLP_TEXT_TO_GLOSS", TextToGlossTranslator, "_t2g")):
        spec = _spec(key, env)
        if spec:
            try:
                globals()[attr] = _load(spec, base)
            except Exception as exc:
                _errors[key] = f"{spec}: {exc}"
                traceback.print_exc()
    # no explicit provider configured: use Claude when an Anthropic API key is available
    if (_g2t is None or _t2g is None) and os.environ.get("ISL_NLP_DISABLE_AI") != "1":
        try:
            from . import claude_provider

            if claude_provider.available():
                if _g2t is None:
                    _g2t = claude_provider.ClaudeGlossToText(lex)
                if _t2g is None:
                    _t2g = claude_provider.ClaudeTextToGloss(lex)
        except Exception as exc:
            _errors["claude"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    if _g2t is None:
        _g2t = RuleBasedGlossToText(lex)
    if _t2g is None:
        _t2g = RuleBasedTextToGloss(lex)


def gloss_to_text() -> GlossToTextTranslator:
    load()
    return _g2t


def text_to_gloss() -> TextToGlossTranslator:
    load()
    return _t2g


def status() -> dict:
    load()
    return {"gloss_to_text": gloss_to_text().status(), "text_to_gloss": text_to_gloss().status(), "errors": dict(_errors)}

"""NLP interfaces. This file is the contract between the app and any translation implementation.

To plug in a real model, implement one or both abstract classes below and point the app at it
(see nlp/README.md). Nothing else in the app needs to change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


@dataclass
class GlossToken:
    """One unit of ISL output.

    kind:
        "sign"         - a lexical sign with a gloss in the sign library
        "fingerspell"  - no sign known; spell it letter by letter (``letters``)
        "classifier"/"other" - reserved for richer translators
    """
    gloss: str
    kind: str = "sign"
    source: str = ""                 # English word(s) this token came from
    letters: list[str] = field(default_factory=list)
    nonmanual: str | None = None     # e.g. "raised eyebrows (yes/no question)"


@dataclass
class TextToGlossResult:
    input_text: str
    glosses: list[GlossToken]
    provider: str
    is_fallback: bool
    sentence_type: str = "statement"  # statement | wh-question | yes-no-question | greeting | mixed
    notes: list[str] = field(default_factory=list)
    dropped_words: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class GlossToTextResult:
    glosses: list[str]
    text: str
    provider: str
    is_fallback: bool
    confidence: str = "unknown"  # low | medium | high | unknown
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class GlossToTextTranslator(ABC):
    """Recognised ISL gloss sequence -> English sentence (Sign-to-Speech direction)."""
    name: str = "unnamed"
    is_fallback: bool = False

    @abstractmethod
    def translate(self, glosses: list[str]) -> GlossToTextResult: ...

    def status(self) -> dict:
        return {"name": self.name, "is_fallback": self.is_fallback, "ready": True}


class TextToGlossTranslator(ABC):
    """English text -> ISL gloss sequence (Speech-to-Sign direction)."""
    name: str = "unnamed"
    is_fallback: bool = False

    @abstractmethod
    def translate(self, text: str) -> TextToGlossResult: ...

    def status(self) -> dict:
        return {"name": self.name, "is_fallback": self.is_fallback, "ready": True}

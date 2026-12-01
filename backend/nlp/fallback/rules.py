"""Rule-based FALLBACK translators.

These are deliberately simple, transparent baselines so the application is usable end-to-end
before the team's NLP model is integrated. They are NOT a complete ISL<->English translation
system. Every result they return is flagged ``is_fallback=True`` and carries notes explaining
what heuristics were applied.

Heuristics used (based on commonly described ISL tendencies; verify with ISL experts):
  * English->ISL: drop articles/copula/auxiliaries, time expressions first, verb after its
    object (SOV tendency), negation after the verb, wh-question word at the end,
    unknown words are fingerspelled.
  * ISL->English: fingerspelled letters are merged into words, wh-words fronted, copula and
    auxiliaries inserted, simple tense from time signs, basic agreement.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..interface import (GlossToken, GlossToTextResult, GlossToTextTranslator, TextToGlossResult,
                         TextToGlossTranslator)

_LEX_PATH = Path(__file__).with_name("lexicon.json")

CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are", "he's": "he is",
    "she's": "she is", "it's": "it is", "what's": "what is", "where's": "where is", "who's": "who is",
    "how's": "how is", "that's": "that is", "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cannot": "can not", "won't": "will not", "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not", "haven't": "have not", "hasn't": "has not", "i've": "i have",
    "i'll": "i will", "you'll": "you will", "we'll": "we will", "i'd": "i would", "let's": "let us",
    "shouldn't": "should not", "wouldn't": "would not", "couldn't": "could not",
}
YES_NO_STARTERS = {"are", "is", "am", "do", "does", "did", "can", "could", "will", "would", "have", "has", "was", "were", "should"}


_TIME_SIGNS = {"MORNING", "AFTERNOON", "EVENING", "NIGHT", "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER",
               "WEEK", "MONTH", "YEAR", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY",
               "SUNDAY", "TIME"}
_lib_cache: dict = {"at": 0.0, "glosses": frozenset()}


def _library_glosses() -> frozenset:
    """Glosses that have an avatar animation (sign library + aliases), refreshed every 30 s.
    Words that match one are signed instead of fingerspelled, even if the lexicon does not list them."""
    import time

    if time.time() - _lib_cache["at"] > 30:
        try:
            from app.services import sign_library

            data = sign_library.load()
            _lib_cache["glosses"] = frozenset(data.get("signs", {})) | frozenset(data.get("aliases", {}))
        except Exception:
            pass
        _lib_cache["at"] = time.time()
    return _lib_cache["glosses"]


class Lexicon:
    def __init__(self, path: Path = _LEX_PATH):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.entries: dict[str, dict] = data["entries"]
        self.phrases = {k: v for k, v in data.get("phrases", {}).items() if not k.startswith("_")}
        self.gloss_phrases = {k: v for k, v in data.get("gloss_phrases", {}).items() if not k.startswith("_")}
        self.stopwords = set(data.get("stopwords", []))
        self.word_to_gloss: dict[str, str] = {}
        self.multi: dict[tuple, list[str]] = {}
        for gloss, e in self.entries.items():
            for form in e.get("en", []):
                words = tuple(form.split())
                if len(words) == 1:
                    self.word_to_gloss.setdefault(form, gloss)
                else:
                    self.multi[words] = [gloss]
        for phrase, glosses in self.phrases.items():
            self.multi[tuple(_tokenize(phrase))] = glosses
        self.max_phrase = max((len(k) for k in self.multi), default=1)

    def lookup(self, word: str) -> str | None:
        if word in self.word_to_gloss:
            return self.word_to_gloss[word]
        stems = []
        for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("d", "")):
            if word.endswith(suf) and len(word) - len(suf) >= 2:
                cand = word[: -len(suf)] + rep
                if cand in self.word_to_gloss:
                    return self.word_to_gloss[cand]
                stems.append(cand)
        lib = _library_glosses()  # a sign the avatar can show, even if the lexicon does not list it
        for cand in [word] + stems:
            if len(cand) > 1 and cand not in self.stopwords and cand.upper() in lib:
                return cand.upper()
        return None

    def pos(self, gloss: str) -> str | None:
        e = self.entries.get(gloss)
        if e:
            return e["pos"]
        if gloss in _library_glosses():
            return "time" if gloss in _TIME_SIGNS else "noun"
        return None


def _tokenize(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    for k, v in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(k)}\b", v, text)
    text = re.sub(r"n't\b", " not", text)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def _split_sentences(text: str):
    parts = re.findall(r"[^.!?]+[.!?]?", text)
    return [p.strip() for p in parts if p.strip()]


class RuleBasedTextToGloss(TextToGlossTranslator):
    name = "rule_based_fallback"
    is_fallback = True

    def __init__(self, lexicon: Lexicon | None = None):
        self.lex = lexicon or Lexicon()

    def translate(self, text: str) -> TextToGlossResult:
        all_tokens: list[GlossToken] = []
        dropped: list[str] = []
        notes = ["Rule-based fallback: approximate ISL gloss order, not a verified translation."]
        types = []
        for sent in _split_sentences(text):
            toks, drop, stype = self._sentence(sent)
            all_tokens += toks
            dropped += drop
            types.append(stype)
        fs = [t.source for t in all_tokens if t.kind == "fingerspell"]
        if fs:
            notes.append(f"No sign in lexicon for: {', '.join(fs)} - will be fingerspelled.")
        if "yes-no-question" in types:
            notes.append("Yes/no questions are marked with raised eyebrows (non-manual), not a separate sign.")
        stype = types[0] if len(set(types)) == 1 and types else ("mixed" if types else "statement")
        return TextToGlossResult(text, all_tokens, self.name, True, stype, notes, dropped)

    def _sentence(self, sent: str):
        words = _tokenize(sent)
        is_q = sent.rstrip().endswith("?")
        yes_no = is_q and bool(words) and words[0] in YES_NO_STARTERS
        # 1) phrase matching + lexical lookup
        items: list[tuple[str, str, str]] = []  # (gloss, pos, source)
        dropped = []
        i = 0
        while i < len(words):
            matched = False
            for n in range(min(self.lex.max_phrase, len(words) - i), 1, -1):
                key = tuple(words[i:i + n])
                if key in self.lex.multi:
                    greeting = key[0] == "good" and len(key) == 2 and key[1] in ("morning", "afternoon", "evening", "night")
                    for g in self.lex.multi[key]:
                        items.append((g, "greeting" if greeting else (self.lex.pos(g) or "noun"), " ".join(key)))
                    i += n
                    matched = True
                    break
            if matched:
                continue
            w = words[i]
            # "going to <verb>" expresses future -> drop "going to"
            if w == "going" and i + 2 < len(words) and words[i + 1] == "to" and self.lex.pos(self.lex.lookup(words[i + 2]) or "") == "verb":
                dropped += ["going", "to"]
                i += 2
                continue
            g = self.lex.lookup(w)
            if g:
                items.append((g, self.lex.pos(g), w))
            elif w in self.lex.stopwords:
                dropped.append(w)
            else:
                items.append((w.upper(), "unknown", w))
            i += 1

        # 2) reorder into the baseline ISL pattern
        greet = [x for x in items if x[1] == "greeting"]
        time = [x for x in items if x[1] == "time"]
        wh = [x for x in items if x[1] == "wh"]
        neg = [x for x in items if x[1] == "neg"]
        verbs = [x for x in items if x[1] in ("verb", "modal")]
        rest = [x for x in items if x[1] not in ("greeting", "time", "wh", "neg", "verb", "modal")]
        ordered = greet + time + rest + verbs + neg + wh

        tokens = []
        for g, pos, src in ordered:
            if pos == "unknown":
                tokens.append(GlossToken(g, "fingerspell", src, letters=[c for c in g if c.isalnum()]))
            else:
                tokens.append(GlossToken(g, "sign", src))
        if yes_no and tokens:
            tokens[-1].nonmanual = "raised eyebrows (yes/no question)"
        if wh:
            for t in tokens:
                if t.gloss in {w[0] for w in wh}:
                    t.nonmanual = "furrowed eyebrows (wh-question)"
        if wh and (is_q or (words and words[0] in {w[2].split()[0] for w in wh})):
            stype = "wh-question"
        elif yes_no:
            stype = "yes-no-question"
        elif greet and len(greet) == len(items):
            stype = "greeting"
        else:
            stype = "statement"
        return tokens, dropped, stype


# ----------------------------------------------------------------- gloss -> text
BE_PRESENT = {"I": "am", "YOU": "are", "WE": "are", "THEY": "are"}
BE_PAST = {"I": "was", "YOU": "were", "WE": "were", "THEY": "were"}
SUBJ_WORD = {"I": "I", "YOU": "you", "HE": "he", "SHE": "she", "WE": "we", "THEY": "they"}
POSS_WORD = {"MY": "my", "YOUR": "your", "HIS": "his", "HER": "her", "OUR": "our", "THEIR": "their",
             "I": "my", "YOU": "your", "HE": "his", "SHE": "her", "WE": "our", "THEY": "their"}


def _third_person(verb: str) -> str:
    if verb == "have":
        return "has"
    if re.search(r"(s|sh|ch|x|o)$", verb):
        return verb + "es"
    if re.search(r"[^aeiou]y$", verb):
        return verb[:-1] + "ies"
    return verb + "s"


class RuleBasedGlossToText(GlossToTextTranslator):
    name = "rule_based_fallback"
    is_fallback = True

    def __init__(self, lexicon: Lexicon | None = None):
        self.lex = lexicon or Lexicon()

    def translate(self, glosses: list[str]) -> GlossToTextResult:
        notes = ["Rule-based fallback: heuristic sentence generation, not full ISL grammar."]
        g = [x.strip().upper() for x in glosses if x and x.strip() and not x.startswith("_")]
        if not g:
            return GlossToTextResult(glosses, "", self.name, True, "unknown", notes)
        # merge runs of fingerspelled letters into words
        merged, run = [], []
        for x in g + [None]:
            if x is not None and len(x) == 1 and x.isalpha():
                run.append(x)
                continue
            if run:
                word = "".join(run)
                merged.append(("NAME:" + word) if len(run) > 1 else word)
                if len(run) > 1:
                    notes.append(f"Merged fingerspelled letters into '{word.capitalize()}'.")
                run = []
            if x is not None:
                merged.append(x)

        sentences, buf = [], []
        for x in merged:  # greetings become their own sentence
            if self.lex.pos(x) == "greeting":
                if buf:
                    sentences.append(buf)
                    buf = []
                sentences.append([x])
            else:
                buf.append(x)
        if buf:
            sentences.append(buf)
        out = [self._sentence(s) for s in sentences]
        unknown = [x for x in merged if not x.startswith("NAME:") and self.lex.pos(x) is None and len(x) > 1]
        if unknown:
            notes.append(f"Glosses not in lexicon (used literally): {', '.join(unknown)}.")
        conf = "low" if unknown or len(merged) > 6 else "medium"
        return GlossToTextResult(glosses, " ".join(o for o in out if o), self.name, True, conf, notes)

    def _word(self, gloss: str) -> str:
        if gloss.startswith("NAME:"):
            return gloss[5:].capitalize()
        e = self.lex.entries.get(gloss)
        if e and e.get("en"):
            return e["en"][0]
        return gloss.lower().replace("-", " ")

    def _sentence(self, toks: list[str]) -> str:
        key = " ".join(toks)
        if key in self.lex.gloss_phrases:
            return self.lex.gloss_phrases[key]
        if len(toks) == 1 and self.lex.pos(toks[0]) == "greeting":
            return self._word(toks[0]).capitalize() + "."
        pos = [("name" if t.startswith("NAME:") else (self.lex.pos(t) or "unknown")) for t in toks]
        tense = "present"
        for t in toks:
            e = self.lex.entries.get(t, {})
            if e.get("tense") in ("past", "future"):
                tense = e["tense"]
        time_words = [self._word(t) for t, p in zip(toks, pos) if p == "time"]
        wh = [t for t, p in zip(toks, pos) if p == "wh"]
        neg = "neg" in pos
        verb = next((t for t, p in zip(toks, pos) if p == "verb"), None)
        modal = next((t for t, p in zip(toks, pos) if p == "modal"), None)
        core = [(t, p) for t, p in zip(toks, pos) if p not in ("time", "wh", "neg", "verb", "modal")]

        # subject: first pronoun / possessive+noun / name
        subj_key, subj_text, rest = None, None, list(core)
        if rest:
            t, p = rest[0]
            if p == "possessive" and len(rest) > 1:
                subj_text = f"{POSS_WORD[t]} {self._word(rest[1][0])}"
                subj_key, rest = "3", rest[2:]
            elif p == "pronoun" and len(rest) > 1 and rest[1][1] == "noun" and verb is None:
                subj_text = f"{POSS_WORD[t]} {self._word(rest[1][0])}"  # YOU NAME -> your name
                subj_key, rest = "3", rest[2:]
            elif p == "pronoun":
                subj_text, subj_key, rest = SUBJ_WORD.get(t, self._word(t)), t, rest[1:]
            elif p in ("name", "noun") and (verb or len(rest) > 1 or wh):
                subj_text = self._word(t) if p == "name" else ("the " + self._word(t) if wh and verb is None else self._word(t))
                subj_key, rest = "3", rest[1:]
        comp = " ".join(self._word(t) for t, _ in rest)
        third = subj_key not in ("I", "YOU", "WE", "THEY")

        if verb is None and modal is None:  # copular sentence
            be = (BE_PAST if tense == "past" else BE_PRESENT).get(subj_key, "was" if tense == "past" else "is")
            if tense == "future":
                be = "will be"
            if wh:
                s = f"{self._word(wh[0])} {be} {subj_text or ''} {comp}".split()
                return _finish(" ".join(s), "?")
            parts = [subj_text or "it", be + (" not" if neg else ""), comp]
        else:
            v_gloss = verb or modal
            e = self.lex.entries.get(v_gloss, {})
            base = self._word(v_gloss)
            prep = e.get("prep")
            obj = comp
            if prep and rest and (self.lex.entries.get(rest[0][0], {}).get("place") or rest[0][1] == "name"):
                obj = f"{prep} {comp}"
            if modal and verb:
                base = f"{self._word(modal)} {self._word(verb)}"
            subj = subj_text or ("you" if not wh else "you")
            if wh:
                aux = {"past": "did", "future": "will"}.get(tense, "does" if third and subj_text else "do")
                if modal:
                    aux = ""
                s = f"{self._word(wh[0])} {aux} {subj} {base} {obj}"
                return _finish(" ".join(s.split()), "?")
            if neg:
                aux = {"past": "did not", "future": "will not"}.get(tense, "does not" if third else "do not")
                vp = f"{aux} {base}" if not modal else base.replace(" ", " not ", 1)
            elif tense == "past":
                vp = e.get("past", base + "ed") if not modal else base
            elif tense == "future":
                vp = f"will {base}" if not modal else base
            else:
                vp = _third_person(base) if third and not modal and subj_text else base
            parts = [subj_text or "", vp, obj]
        sentence = " ".join(p for p in parts if p)
        if time_words:
            sentence = f"{' '.join(time_words)}, {sentence}"
        return _finish(sentence, ".")


def _finish(s: str, punct: str) -> str:
    s = " ".join(s.split()).strip(" ,")
    if not s:
        return ""
    return s[0].upper() + s[1:] + punct

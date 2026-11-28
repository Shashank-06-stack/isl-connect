"""CTC decoding utilities (blank index = 0)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def greedy_decode(log_probs: np.ndarray, blank: int = 0):
    """Best-path decoding.

    log_probs: (T, C). Returns list of (class_index, confidence, start_frame, end_frame),
    where confidence is the mean max-probability of the frames that emitted the token.
    """
    if len(log_probs) == 0:
        return []
    probs = np.exp(log_probs)
    best = probs.argmax(axis=1)
    tokens = []
    prev = blank
    for t, c in enumerate(best):
        if c != blank and c != prev:
            tokens.append([int(c), [float(probs[t, c])], t, t])
        elif c != blank and c == prev and tokens:
            tokens[-1][1].append(float(probs[t, c]))
            tokens[-1][3] = t
        prev = c
    return [(c, float(np.mean(p)), s, e) for c, p, s, e in tokens]


def beam_decode(log_probs: np.ndarray, beam: int = 8, blank: int = 0):
    """CTC prefix beam search. Returns list of (prefix tuple, log score) best-first."""
    T, C = log_probs.shape
    # each prefix -> (log p ending in blank, log p ending in non-blank)
    beams = {(): (0.0, -np.inf)}
    for t in range(T):
        nxt = defaultdict(lambda: (-np.inf, -np.inf))
        lp = log_probs[t]
        top = np.argsort(lp)[-min(C, beam + 1):]
        for prefix, (pb, pnb) in beams.items():
            for c in top:
                p = lp[c]
                if c == blank:
                    b, nb = nxt[prefix]
                    nxt[prefix] = (np.logaddexp(b, np.logaddexp(pb, pnb) + p), nb)
                    continue
                new = prefix + (int(c),)
                b, nb = nxt[new]
                if prefix and prefix[-1] == c:
                    nxt[new] = (b, np.logaddexp(nb, pb + p))
                    b2, nb2 = nxt[prefix]
                    nxt[prefix] = (b2, np.logaddexp(nb2, pnb + p))
                else:
                    nxt[new] = (b, np.logaddexp(nb, np.logaddexp(pb, pnb) + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    return [(list(k), float(np.logaddexp(*v))) for k, v in sorted(beams.items(), key=lambda kv: -np.logaddexp(*kv[1]))]


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]

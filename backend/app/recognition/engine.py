"""Real-time continuous recognition engine.

Consumes one raw landmark frame at a time and emits *committed* glosses - it never
appends a label per frame. Pipeline:

    frames ─► hand-presence segmentation ─► (a) isolated classifier on a sliding window
                                              + probability smoothing
                                              + confidence threshold
                                              + stability requirement
                                              + duplicate suppression
                                         └► (b) CTC decoding of the whole segment
                                              (multi-sign continuous recognition)

Segments
    A segment starts when a hand appears and ends after ``end_idle_frames`` frames without
    hands (the signer lowers their hands). Within a segment several signs may be committed
    when the signer moves continuously from one sign to the next.

Modes
    isolated  sliding-window classifier; commits each time a new sign is stably recognised.
    ctc       BiLSTM/GRU-CTC model decodes the full segment into a gloss sequence; a live partial
              hypothesis is shown while signing and committed when the segment ends.
    auto      the isolated word model when it is loaded (far more accurate on single signs, and it commits
              each sign as it is recognised), otherwise ctc.

Labels starting with "_" (e.g. "_IDLE") are background classes and are never committed.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, fields

import numpy as np


@dataclass
class EngineConfig:
    mode: str = "auto"                 # auto | isolated | ctc
    confidence_threshold: float = 0.70
    window_frames: int = 24            # frames fed to the isolated classifier (~1.6 s at 15 fps)
    min_segment_frames: int = 6         # frames before live predictions start
    min_final_frames: int = 4          # shortest sign still classified when the hands stop (low-fps cameras send few frames)
    end_idle_frames: int = 6           # frames without hands that end a segment
    predict_every: int = 2             # run the classifier every n frames
    smooth_window: int = 4             # number of predictions averaged
    stable_predictions: int = 3        # consecutive identical smoothed tops required to commit
    segment_threshold: float = 0.40    # confidence needed for the whole-segment guess when nothing was committed
    repeat_cooldown_frames: int = 25   # same label cannot be re-committed within a segment before this
    max_segment_frames: int = 450
    rest_detection: bool = True        # hands held low, or held still, count as "not signing"
    rest_low: float = 0.0              # >0: both wrists this many shoulder widths below the shoulders = resting (off: some signs are made low)
    rest_still_frames: int = 10        # all hands nearly motionless for this many frames = resting
    rest_still_motion: float = 0.012   # mean wrist motion per frame (shoulder widths) counted as still
    ctc_partial_every: int = 6
    spelling: bool = False             # fingerspelling mode: use the hand-shape alphabet model
    # continuous signing (several signs without lowering the hands)
    cut_after_commit: bool = True      # after a sign is committed, classify only the frames that follow it...
    cut_below_fps: float = 10.0        # ...but only on slow streams (phones); at laptop frame rates the plain window is better
    cut_min_frames: int = 10           # frames after the cut before the next sign is classified
    # very slow streams (e.g. a phone on weak mobile data): each frame covers so much time that waiting for
    # the usual number of frames makes recognition lag by seconds, so decide on fewer frames
    slow_below_fps: float = 6.0
    slow_predict_every: int = 1        # classify every frame instead of every other one
    slow_stable: int = 3               # agreeing predictions needed to commit (2 below 4 fps)
    slow_cut_min_frames: int = 5       # frames after a committed sign before the next one is classified
    slow_tail_min_frames: int = 6      # shortest leftover worth classifying when the hands stop
    next_extra_stable: int = 1         # extra agreeing predictions needed for the 2nd, 3rd... sign of a run
    no_repeat_in_run: bool = True      # the same sign twice in a row only after a pause (a long sign often commits twice)
    tail_threshold: float = 0.70       # >0: when the hands stop, a sign left after the last commit is still classified
    tail_min_frames: int = 12          # shortest leftover worth classifying

    def update(self, data: dict):
        names = {f.name: f.type for f in fields(self)}
        for k, v in data.items():
            if k in names and v is not None:
                cur = getattr(self, k)
                setattr(self, k, type(cur)(v))
        self.confidence_threshold = float(min(max(self.confidence_threshold, 0.05), 0.99))
        if self.mode not in ("auto", "isolated", "ctc"):
            self.mode = "auto"
        if isinstance(data.get("spelling"), bool):
            self.spelling = data["spelling"]

    def to_dict(self):
        return asdict(self)


class RecognitionEngine:
    def __init__(self, isolated=None, ctc=None, config: EngineConfig | None = None, alphabet=None):
        self.words = isolated
        self.alphabet = alphabet
        self.ctc = ctc
        self.cfg = config or EngineConfig()
        self.transcript: list[str] = []
        self.aspect: float | None = None
        self.resting = False
        self._wrists: deque = deque(maxlen=32)
        self.fps: float | None = None  # measured stream frame rate
        self._last_t = 0.0
        self._dt: float | None = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.transcript = []
        self.frame_idx = 0
        self.last_commit_label = None
        self.last_commit_frame = -10_000
        self._end_segment()

    def _end_segment(self):
        self.active = False
        self.segment: list[np.ndarray] = []
        self.idle = 0
        self.history: deque = deque(maxlen=max(1, self.cfg.smooth_window))
        self.stable = 0
        self.last_top = None
        self.blocked_label = None  # label committed in this segment, blocked until a different sign appears
        self.segment_commits = 0
        self.cut = 0  # index in the segment where the last committed sign was recognised
        self.partial: list[str] = []

    def set_models(self, isolated, ctc, alphabet=None):
        self.words, self.ctc, self.alphabet = isolated, ctc, alphabet

    @property
    def isolated(self):
        """The active isolated classifier: alphabet model in fingerspelling mode, otherwise the word model."""
        if self.cfg.spelling and self.alphabet:
            return self.alphabet
        return self.words or (self.alphabet if not self.ctc else None)

    @property
    def effective_mode(self) -> str | None:
        if self.cfg.spelling:
            return "isolated" if self.alphabet else None
        m = self.cfg.mode
        if m == "ctc" and self.ctc:
            return "ctc"
        if m == "isolated" and self.isolated:
            return "isolated"
        if m == "auto":
            return "isolated" if self.isolated else ("ctc" if self.ctc else None)
        return "isolated" if self.isolated else ("ctc" if self.ctc else None)

    # ------------------------------------------------------------------ rest detection
    def _signing(self, raw: np.ndarray, hands_present: bool) -> bool:
        """True when a hand is actively signing. Hands that are visible but resting (hanging low, or held
        still, e.g. clasped in front of the body) do not count, so a sign ends without leaving the frame."""
        self.resting = False
        if not hands_present or not self.cfg.rest_detection:
            self._wrists.clear()
            return hands_present
        a = self.aspect or 1.0
        pose = raw[:132].reshape(33, 4)
        if pose[11, 3] < 0.3 or pose[12, 3] < 0.3:
            return True  # shoulders not visible: fall back to hand presence
        sw = abs(pose[11, 0] - pose[12, 0])
        if sw < 1e-3:
            return True
        sh_y = (pose[11, 1] + pose[12, 1]) / 2 * a
        hands = raw[132:].reshape(2, 21, 3)
        wr, low = [], []
        for h in hands:
            if np.abs(h[0, :2]).sum() > 0:
                p = np.array([h[0, 0] / sw, h[0, 1] * a / sw])
                wr.append(p)
                low.append((h[0, 1] * a - sh_y) / sw > self.cfg.rest_low)
            else:
                wr.append(None)
        self._wrists.append(wr)
        if self.cfg.rest_low > 0 and low and all(low):
            self.resting = True
            return False
        n = self.cfg.rest_still_frames
        if len(self._wrists) > n and not self.cfg.spelling:  # letters are held still on purpose
            recent = list(self._wrists)[-(n + 1):]
            moves = []
            for k in range(2):
                pts = [f[k] for f in recent]
                if pts[-1] is None:
                    continue
                if any(q is None for q in pts):
                    return True  # hand just appeared: moving into view
                moves.append(np.mean(np.linalg.norm(np.diff(np.stack(pts), axis=0), axis=1)))
            if moves and max(moves) < self.cfg.rest_still_motion:
                self.resting = True
                return False
        return True

    # ------------------------------------------------------------------ main
    def _track_fps(self, fps: float | None):
        now = time.monotonic()
        if fps:
            self.fps = fps
        elif self._last_t:
            dt = now - self._last_t
            if dt < 1.0:  # frames can arrive in bursts: average the interval, not the rate
                self._dt = dt if self._dt is None else 0.95 * self._dt + 0.05 * dt
                self.fps = 1 / max(self._dt, 1e-3)
        self._last_t = now

    @property
    def _cutting(self) -> bool:
        return self.cfg.cut_after_commit and self.fps is not None and self.fps < self.cfg.cut_below_fps

    @property
    def _slow(self) -> bool:
        return self.fps is not None and self.fps < self.cfg.slow_below_fps

    def step(self, raw: np.ndarray, hands_present: bool, aspect: float | None = None, fps: float | None = None) -> dict:
        """aspect = frame height / width; models trained with aspect correction use it to undo the
        stretching between the camera's aspect ratio and the training videos'. fps: the stream's frame rate
        (measured from the call times when not given)."""
        self.frame_idx += 1
        self._track_fps(fps)
        if aspect:
            self.aspect = aspect
        mode = self.effective_mode
        commits: list[dict] = []
        live = None
        segment_ended = False
        hands_present = self._signing(np.asarray(raw, np.float32), hands_present)

        if hands_present:
            self.idle = 0
            if not self.active:
                self._end_segment()
                self.active = True
            self.segment.append(raw)
        elif self.active:
            self.idle += 1
            self.segment.append(raw)
            if self.idle >= self.cfg.end_idle_frames:
                commits += self._finalize(mode)
                segment_ended = True

        if self.active and len(self.segment) > self.cfg.max_segment_frames:
            commits += self._finalize(mode)
            segment_ended = True

        if self.active and mode and len(self.segment) >= self.cfg.min_segment_frames:
            every = self.cfg.slow_predict_every if self._slow else self.cfg.predict_every
            if mode == "isolated" and self.frame_idx % max(1, every) == 0:
                live, c = self._isolated_step()
                commits += c
            elif mode == "ctc" and self.frame_idx % self.cfg.ctc_partial_every == 0:
                self.partial = [g for g, conf, *_ in self.ctc.decode(np.stack(self.segment), aspect=self.aspect) if not g.startswith("_")]

        state = "no_model" if mode is None else ("signing" if self.active else "idle")
        return {
            "state": state,
            "mode": mode,
            "live": live,
            "partial": self.partial if mode == "ctc" and self.active else [],
            "commits": commits,
            "segment_ended": segment_ended,
            "resting": self.resting,
            "segment_frames": len(self.segment) if self.active else 0,
        }

    # -------------------------------------------------------------- isolated
    def _isolated_step(self):
        start = max(0, len(self.segment) - self.cfg.window_frames)
        if self._cutting and self.segment_commits:
            # the frames before the cut belong to the sign already committed: keep them out of the window
            start = max(start, self.cut)
            if len(self.segment) - start < (self.cfg.slow_cut_min_frames if self._slow else self.cfg.cut_min_frames):
                return None, []
        window = np.stack(self.segment[start:])
        probs = self.isolated.predict_proba(window, aspect=self.aspect)
        self.history.append(probs)
        smoothed = np.mean(self.history, axis=0)
        label, conf, top = self.isolated.top(smoothed, 3)
        if label == self.last_top:
            self.stable += 1
        else:
            self.stable = 1
            self.last_top = label
        if (self.blocked_label and label != self.blocked_label and self.stable >= 2
                and conf >= self.cfg.confidence_threshold * 0.6):
            # a different sign (or a transition) is clearly being produced, so the
            # previously committed sign may legitimately be repeated afterwards
            self.blocked_label = None
        commits = []
        base = (max(2, self.cfg.slow_stable - (self.fps < 4)) if self._slow else self.cfg.stable_predictions)
        need = base + (self.cfg.next_extra_stable if self.segment_commits else 0)
        if (conf >= self.cfg.confidence_threshold and self.stable >= need
                and not self._is_duplicate(label)):
            commits.append(self._commit(label, conf, "isolated"))
            self.history.clear()
            self.stable = 0
        live = {"label": label, "confidence": round(conf, 4),
                "top": [{"label": l, "confidence": round(c, 4)} for l, c in top],
                "stable": self.stable, "background": label.startswith("_")}
        return live, commits

    def _is_duplicate(self, label: str) -> bool:
        if label.startswith("_"):
            return True
        if self.cfg.no_repeat_in_run and self.segment_commits and label == self.last_commit_label:
            return True
        if label == self.blocked_label:
            return (self.frame_idx - self.last_commit_frame) < self.cfg.repeat_cooldown_frames
        return False

    def _commit(self, label, conf, source):
        self.transcript.append(label)
        self.last_commit_label = label
        self.last_commit_frame = self.frame_idx
        self.blocked_label = label
        self.segment_commits += 1
        self.cut = len(self.segment)
        return {"gloss": label, "confidence": round(float(conf), 4), "source": source, "frame": self.frame_idx}

    # --------------------------------------------------------------- segment end
    def _finalize(self, mode):
        seg = self.segment[: max(0, len(self.segment) - self.idle)] or self.segment
        commits = []
        if mode and len(seg) >= min(self.cfg.min_segment_frames, self.cfg.min_final_frames):
            arr = np.stack(seg)
            if mode == "ctc":
                for g, conf, *_ in self.ctc.decode(arr, aspect=self.aspect):
                    if g.startswith("_"):
                        continue
                    if np.isnan(conf) or conf >= self.cfg.confidence_threshold * 0.85:
                        commits.append(self._commit(g, 0.0 if np.isnan(conf) else conf, "ctc"))
            elif self.segment_commits == 0:
                # nothing committed while signing: classify the whole segment once
                label, conf, _ = self.isolated.predict(arr, aspect=self.aspect)
                if conf >= self.cfg.segment_threshold and not label.startswith("_"):
                    commits.append(self._commit(label, conf, "isolated-segment"))
            elif self.cfg.tail_threshold > 0 and len(seg) - self.cut >= (
                    self.cfg.slow_tail_min_frames if self._slow else self.cfg.tail_min_frames):
                # continuous signing: the last sign of a run often ends before it was committed live
                label, conf, _ = self.isolated.predict(np.stack(seg[self.cut:]), aspect=self.aspect)
                if (conf >= self.cfg.tail_threshold and not label.startswith("_")
                        and label != self.last_commit_label):
                    commits.append(self._commit(label, conf, "isolated-tail"))
        self._end_segment()
        return commits

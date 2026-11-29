"""Landmark layout, preprocessing and augmentation.

Raw frame layout (RAW_DIM = 258 floats), produced by MediaPipe Holistic:

    [0:132]   pose        33 landmarks x (x, y, z, visibility)
    [132:195] left hand   21 landmarks x (x, y, z)   (zeros when not detected)
    [195:258] right hand  21 landmarks x (x, y, z)   (zeros when not detected)

This is the same "258" keypoint layout used by many public MediaPipe-based
sign-language datasets (Holistic without the face mesh), which makes importing
them straightforward.

Raw data is what we store on disk. ``frames_to_features`` turns a raw sequence
into the body-normalised feature sequence the models consume.
"""
from __future__ import annotations

import numpy as np

POSE_N, HAND_N = 33, 21
POSE_DIM = POSE_N * 4
HAND_DIM = HAND_N * 3
RAW_DIM = POSE_DIM + 2 * HAND_DIM  # 258

POSE_SLICE = slice(0, POSE_DIM)
LH_SLICE = slice(POSE_DIM, POSE_DIM + HAND_DIM)
RH_SLICE = slice(POSE_DIM + HAND_DIM, RAW_DIM)

# Upper-body pose landmarks (nose .. hips). Legs are irrelevant for signing.
UPPER_POSE = list(range(0, 25))

# feature layout: pose xy (25*2) + per hand [shape xyz (63) + body-frame xy (42)] + presence (2)
FEATURE_DIM = len(UPPER_POSE) * 2 + 2 * (HAND_N * 3 + HAND_N * 2) + 2  # 262


def split_raw(raw: np.ndarray):
    """(T, 258) -> pose (T,33,4), left (T,21,3), right (T,21,3)."""
    raw = np.asarray(raw, dtype=np.float32)
    t = raw.shape[0]
    pose = raw[:, POSE_SLICE].reshape(t, POSE_N, 4)
    lh = raw[:, LH_SLICE].reshape(t, HAND_N, 3)
    rh = raw[:, RH_SLICE].reshape(t, HAND_N, 3)
    return pose, lh, rh


def join_raw(pose: np.ndarray, lh: np.ndarray, rh: np.ndarray) -> np.ndarray:
    t = pose.shape[0]
    return np.concatenate([pose.reshape(t, -1), lh.reshape(t, -1), rh.reshape(t, -1)], axis=1).astype(np.float32)


def hand_present(raw: np.ndarray) -> np.ndarray:
    """(T, 258) -> (T, 2) boolean presence for (left, right)."""
    _, lh, rh = split_raw(raw)
    return np.stack([np.abs(lh).sum(axis=(1, 2)) > 1e-6, np.abs(rh).sum(axis=(1, 2)) > 1e-6], axis=1)


def _body_frames(pose: np.ndarray):
    """Per-frame body centre (shoulder midpoint) and scale (shoulder width).

    Frames without a usable pose inherit the nearest valid frame's values.
    """
    t = pose.shape[0]
    ls, rs = pose[:, 11, :2], pose[:, 12, :2]
    vis = np.minimum(pose[:, 11, 3], pose[:, 12, 3])
    valid = (np.abs(ls).sum(1) > 0) & (np.abs(rs).sum(1) > 0) & (vis > 0.3)
    centre = (ls + rs) / 2.0
    scale = np.linalg.norm(ls - rs, axis=1)
    valid &= scale > 1e-3
    if not valid.any():
        return np.tile([[0.5, 0.5]], (t, 1)).astype(np.float32), np.full((t,), 0.25, np.float32)
    idx = np.where(valid)[0]
    # nearest valid index for every frame
    nearest = idx[np.abs(np.arange(t)[:, None] - idx[None, :]).argmin(axis=1)]
    return centre[nearest].astype(np.float32), scale[nearest].astype(np.float32)


# feature index ranges (see frames_to_features): pose 0:50 | L shape 50:113 | L loc 113:155 | R shape 155:218 | R loc 218:260 | presence 260:262
_POSE_F = slice(0, 50)
_LOC_F = (slice(113, 155), slice(218, 260))


def frames_to_features(raw: np.ndarray, hand_only: bool = False) -> np.ndarray:
    """Convert a raw (T, 258) sequence to model features (T, FEATURE_DIM).

    hand_only=True zeroes the body-pose and hand-location features so only hand *shape* remains.
    Used for fingerspelling, where training photos may not show the body at all.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != RAW_DIM:
        raise ValueError(f"expected (T, {RAW_DIM}) raw landmarks, got {raw.shape}")
    pose, lh, rh = split_raw(raw)
    centre, scale = _body_frames(pose)
    c = centre[:, None, :]
    s = scale[:, None, None]

    pose_xy = (pose[:, UPPER_POSE, :2] - c) / s
    pose_xy *= (pose[:, UPPER_POSE, 3:4] > 0.2)  # suppress invisible joints

    feats = [pose_xy.reshape(len(raw), -1)]
    presence = hand_present(raw)
    for k, hand in enumerate((lh, rh)):
        present = presence[:, k][:, None, None]
        wrist = hand[:, :1, :]
        size = np.linalg.norm(hand[:, 9, :2] - hand[:, 0, :2], axis=1)[:, None, None]
        size = np.where(size > 1e-4, size, 1.0)
        shape = (hand - wrist) / size  # hand shape, translation/scale invariant
        loc = (hand[:, :, :2] - c) / s  # where the hand is relative to the body
        feats.append((shape * present).reshape(len(raw), -1))
        feats.append((loc * present).reshape(len(raw), -1))
    feats.append(presence.astype(np.float32))
    out = np.concatenate(feats, axis=1).astype(np.float32)
    if hand_only:
        out[:, _POSE_F] = 0
        for s in _LOC_F:
            out[:, s] = 0
    return np.clip(np.nan_to_num(out), -10.0, 10.0)


def resample(seq: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample a (T, D) sequence to (length, D) along time."""
    seq = np.asarray(seq, dtype=np.float32)
    t = seq.shape[0]
    if t == 0:
        return np.zeros((length, seq.shape[1]), np.float32)
    if t == length:
        return seq
    if t == 1:
        return np.repeat(seq, length, axis=0)
    pos = np.linspace(0, t - 1, length)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    return seq[lo] * (1 - w) + seq[hi] * w


def correct_aspect(raw: np.ndarray, aspect: float | None) -> np.ndarray:
    """Return a copy of raw (T, 258) with every y coordinate multiplied by aspect = image height / width.

    MediaPipe normalises x by the image width and y by the image height, so the same pose is distorted
    differently in a 16:9 video and a 4:3 webcam. After correction both axes are in units of image width.
    Missing landmarks (all zeros) stay zero."""
    raw = np.array(raw, dtype=np.float32, copy=True)
    if not aspect or abs(aspect - 1.0) < 1e-6:
        return raw
    t = raw.shape[0]
    pose = raw[:, :POSE_DIM].reshape(t, POSE_N, 4)
    pose[..., 1] *= aspect
    hands = raw[:, POSE_DIM:].reshape(t, 2 * HAND_N, 3)
    hands[..., 1] *= aspect
    raw[:, :POSE_DIM] = pose.reshape(t, -1)
    raw[:, POSE_DIM:] = hands.reshape(t, -1)
    return raw


def trim_idle(raw: np.ndarray, pad: int = 2) -> np.ndarray:
    """Remove leading/trailing frames where no hand is visible."""
    pres = hand_present(raw).any(axis=1)
    if not pres.any():
        return raw
    idx = np.where(pres)[0]
    a, b = max(0, idx[0] - pad), min(len(raw), idx[-1] + 1 + pad)
    return raw[a:b]


# ----------------------------------------------------------------- augmentation
# MediaPipe pose left/right landmark pairs (eyes, ears, mouth, shoulders, elbows, wrists, hands, hips, legs)
_POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
              (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror_raw(raw: np.ndarray) -> np.ndarray:
    """Horizontal mirror: x -> 1 - x, swap left/right hands and left/right pose landmarks.

    Simulates a left-handed signer (and removes dependence on whether training images were mirrored)."""
    pose, lh, rh = split_raw(np.array(raw, dtype=np.float32, copy=True))
    pres = hand_present(raw)
    pose[..., 0] = np.where(np.abs(pose).sum(-1) > 0, 1.0 - pose[..., 0], 0.0)
    for a, b in _POSE_SWAP:
        pose[:, [a, b]] = pose[:, [b, a]]
    lh[..., 0] = 1.0 - lh[..., 0]
    rh[..., 0] = 1.0 - rh[..., 0]
    lh *= pres[:, 0, None, None]
    rh *= pres[:, 1, None, None]
    return join_raw(pose, rh, lh)

def close_crop_raw(raw: np.ndarray, rng: np.random.Generator, frame_h: float = 0.75) -> np.ndarray:
    """Simulate a signer sitting close to a laptop webcam: zoom in on the upper body so the shoulders span
    25-45% of the frame width, then drop what falls outside the frame (hands lowered to the sides
    disappear, hips and elbows become invisible). Expects aspect-corrected landmarks (y in units of image
    width); frame_h is the frame height in those units (0.75 for a 4:3 webcam)."""
    raw = np.array(raw, dtype=np.float32, copy=True)
    t = len(raw)
    pose = raw[:, :POSE_DIM].reshape(t, POSE_N, 4)
    hands = raw[:, POSE_DIM:].reshape(t, 2, HAND_N, 3)
    ok = (pose[:, 11, 3] > 0.5) & (pose[:, 12, 3] > 0.5) & (pose[:, 0, 3] > 0.5)
    if ok.sum() < 3:
        return raw
    sw = float(np.median(np.abs(pose[ok, 11, 0] - pose[ok, 12, 0])))
    if sw < 1e-3:
        return raw
    z = rng.uniform(0.25, 0.45) / sw
    cx = float(np.median((pose[ok, 11, 0] + pose[ok, 12, 0]) / 2)) + rng.normal(0, 0.03) / z
    ny = float(np.median(pose[ok, 0, 1]))
    nose_to = rng.uniform(0.2, 0.4) * frame_h          # where the nose lands in the frame
    def tf(xy):
        xy[..., 0] = (xy[..., 0] - cx) * z + 0.5
        xy[..., 1] = (xy[..., 1] - ny) * z + nose_to
    pres = np.abs(hands[..., :2]).sum(-1).sum(-1) > 0           # (t, 2)
    tf(pose[..., :2])
    hands_xy = hands[..., :2]
    tf(hands_xy)
    inside = lambda xy: (xy[..., 0] >= 0) & (xy[..., 0] <= 1) & (xy[..., 1] >= 0) & (xy[..., 1] <= frame_h)
    pose[..., 3] = np.where(inside(pose[..., :2]), pose[..., 3], np.minimum(pose[..., 3], 0.05))
    keep = pres & (inside(hands_xy).mean(-1) >= 0.7)            # MediaPipe loses a hand that is mostly out of view
    hands *= keep[..., None, None]
    raw[:, :POSE_DIM] = pose.reshape(t, -1)
    raw[:, POSE_DIM:] = hands.reshape(t, -1)
    return raw


def augment_raw(raw: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Geometric + temporal augmentation applied to a raw (T, 258) sequence."""
    raw = np.array(raw, dtype=np.float32, copy=True)
    pose, lh, rh = split_raw(raw)
    pres = hand_present(raw)

    # small in-plane rotation and anisotropic scale about the image centre
    ang = np.deg2rad(rng.normal(0, 6 * strength))
    sx, sy = 1 + rng.normal(0, 0.06 * strength, 2)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32) * np.array([sx, sy], np.float32)
    shift = rng.normal(0, 0.03 * strength, 2).astype(np.float32)

    def tf(points):
        xy = points[..., :2] - 0.5
        points[..., :2] = xy @ rot.T + 0.5 + shift

    tf(pose)
    tf(lh)
    tf(rh)
    # jitter
    pose[..., :3] += rng.normal(0, 0.004 * strength, pose[..., :3].shape)
    lh += rng.normal(0, 0.003 * strength, lh.shape)
    rh += rng.normal(0, 0.003 * strength, rh.shape)
    lh *= pres[:, 0, None, None]
    rh *= pres[:, 1, None, None]
    out = join_raw(pose, lh, rh)

    # temporal speed change
    if len(out) > 4:
        factor = float(np.clip(rng.normal(1.0, 0.15 * strength), 0.7, 1.35))
        out = resample(out, max(4, int(round(len(out) * factor))))
        # restore exact zeros for missing hands after interpolation
        pres2 = resample(pres.astype(np.float32), len(out)) > 0.5
        out[:, LH_SLICE] *= pres2[:, 0:1]
        out[:, RH_SLICE] *= pres2[:, 1:2]
    return out

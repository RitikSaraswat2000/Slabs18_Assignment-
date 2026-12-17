"""Whole-clip body-trajectory features for the TRAINED model (checkpoint 9).

The same function is used for the public training clips and for our 15 test clips, so both
are described identically. Body points only (RTMW-x); no bat, ball or ground calibration.

Steps for one clip (or one segment of a clip):
  1. Missing frames -> gaps <= 6 frames filled, Savitzky-Golay smoothing (as src.metrics).
  2. Handedness: in the first quarter of the segment, a right-handed batter faces image
     LEFT (off side) from a bowler-end camera, so the nose is left of the ear midpoint.
     If the batter faces right (left-hander), the skeleton is mirrored (x -> -x and left/right
     points swapped), so every clip is described as a right-hander. x: + = leg, - = off.
  3. Scale: T(t) = torso length (shoulder midpoint to hip midpoint) per frame, smoothed with a
     5-frame running median. Per frame because broadcast cameras zoom during the clip.
  4. 11 points relative to the hip centre, in T(t), y up; "hips" = the hip centre relative
     to the feet midpoint (body lowering; absolute hip travel is meaningless when the camera
     moves). Each minus its position at the start of the segment (first 10%).
  5. Time: the whole segment resampled to 32 equal steps -> 11 x 2 x 32 = 704 values.
  6. Plus whole-segment summaries per point (reach off/leg/up/down, path length, final
     position) and a few body values (deepest knee bends, deepest hip drop, smallest torso
     length, fastest hands).
"""
from __future__ import annotations

import numpy as np

from src.metrics import fill_short_gaps, smooth

N_STEPS = 32
NOSE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK = 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
L_HEEL, R_HEEL = 19, 22
LHAND0, RHAND0 = 91, 112
HAND_CORE = [0, 5, 9, 13, 17]
POINTS = ["hands", "l_hand", "r_hand", "l_elbow", "r_elbow", "head", "l_knee", "r_knee", "l_foot", "r_foot", "hips"]


def _swap_map() -> np.ndarray:
    m = np.arange(133)
    pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
             (17, 20), (18, 21), (19, 22)] + [(91 + i, 112 + i) for i in range(21)]
    for a, b in pairs:
        m[a], m[b] = b, a
    return m


SWAP = _swap_map()


def _clean(K: np.ndarray) -> np.ndarray:
    K = K.copy()
    for k in range(K.shape[1]):
        for c in range(2):
            K[:, k, c] = smooth(fill_short_gaps(K[:, k, c], 6))
    return K


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return np.full(n, np.nan)
    src = np.linspace(0, 1, len(x))
    return np.interp(np.linspace(0, 1, n), src[ok], x[ok])


def clip_features(K: np.ndarray, found: np.ndarray, fps: float) -> tuple[dict, dict]:
    """K: (n,133,2) raw RTMW-x keypoints of ONE segment. Returns (features, info)."""
    K = K.astype(float).copy()
    K[~found] = np.nan
    K = _clean(K)
    n = len(K)
    q = slice(0, max(3, n // 4))
    ear_mid = (K[:, LEAR] + K[:, REAR]) / 2
    facing = np.nanmedian(K[q, NOSE, 0] - ear_mid[q, 0])
    left_handed = bool(facing > 0)
    if left_handed:
        K = K[:, SWAP]
        K[..., 0] = -K[..., 0]
    hip = (K[:, LHIP] + K[:, RHIP]) / 2
    sh = (K[:, LSH] + K[:, RSH]) / 2
    tl = np.linalg.norm(sh - hip, axis=1)
    Tt = np.array([np.nanmedian(tl[max(0, i - 2):i + 3]) if np.any(~np.isnan(tl[max(0, i - 2):i + 3])) else np.nan
                   for i in range(n)])
    T = float(np.nanmedian(Tt))
    Tt = np.where(np.isnan(Tt), T, Tt)[:, None]
    lh = np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1)
    rh = np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1)
    pts = {"hands": (lh + rh) / 2, "l_hand": lh, "r_hand": rh, "l_elbow": K[:, LEL], "r_elbow": K[:, REL],
           "head": K[:, NOSE], "l_knee": K[:, LKN], "r_knee": K[:, RKN],
           "l_foot": (K[:, LANK] + K[:, L_HEEL]) / 2, "r_foot": (K[:, RANK] + K[:, R_HEEL]) / 2}
    flip = np.array([1.0, -1.0])
    rel = {k: (v - hip) / Tt * flip for k, v in pts.items()}
    feet_mid = (pts["l_foot"] + pts["r_foot"]) / 2
    rel["hips"] = (hip - feet_mid) / Tt * flip
    s0 = slice(0, max(2, n // 10))
    f = {}
    for k in POINTS:
        d = rel[k] - np.nanmedian(rel[k][s0], axis=0)
        for c, ax in enumerate("xy"):
            r = _resample(d[:, c], N_STEPS)
            for i, v in enumerate(r):
                f[f"seq_{k}_{ax}_{i:02d}"] = v
        x, y = d[:, 0], d[:, 1]
        f[f"sum_{k}_reach_off"] = float(max(0.0, -np.nanmin(x))) if np.any(~np.isnan(x)) else np.nan
        f[f"sum_{k}_reach_leg"] = float(max(0.0, np.nanmax(x))) if np.any(~np.isnan(x)) else np.nan
        f[f"sum_{k}_reach_up"] = float(max(0.0, np.nanmax(y))) if np.any(~np.isnan(y)) else np.nan
        f[f"sum_{k}_reach_down"] = float(max(0.0, -np.nanmin(y))) if np.any(~np.isnan(y)) else np.nan
        steps = np.linalg.norm(np.diff(d, axis=0), axis=1)
        f[f"sum_{k}_path"] = float(np.nansum(steps))
        f[f"sum_{k}_end_x"] = float(_resample(x, N_STEPS)[-1])
        f[f"sum_{k}_end_y"] = float(_resample(y, N_STEPS)[-1])
    f["sum_front_knee_min_deg"] = float(np.nanmin(_angle(K[:, LHIP], K[:, LKN], K[:, LANK])))
    f["sum_back_knee_min_deg"] = float(np.nanmin(_angle(K[:, RHIP], K[:, RKN], K[:, RANK])))
    f["sum_torso_min_ratio"] = float(np.nanmin(tl / Tt[:, 0]))
    hv = np.linalg.norm(np.diff(rel["hands"], axis=0), axis=1) * fps
    f["sum_hands_speed_max"] = float(np.nanmax(hv)) if np.any(~np.isnan(hv)) else np.nan
    info = {"left_handed": left_handed, "T_px": T, "frames": n, "found_frac": float(found.mean())}
    return f, info

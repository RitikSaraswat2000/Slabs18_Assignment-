"""240 time-stamped trajectory features (checkpoint 7).

Alignment: every clip is lined up on the TOP OF THE BACKLIFT = the highest hand point
(hands relative to hips) between the start of the shot episode (T0, src.features_traj) and
the fastest DOWNWARD hand movement inside the episode (the downswing). (A first version
used the fastest movement in any direction, which is often the backlift going up; fixed.)

Sampling: 12 time stamps, top -0.3 s ... top +0.8 s, every 0.1 s.
Points (10): l_hand, r_hand, l_elbow, r_elbow, head, l_knee, r_knee, l_foot, r_foot
             (all relative to the hip centre) and hips (relative to their stance position).
Value:       CHANGE from the batter's own stance position, in torso lengths (T).
             x: + = leg side, - = off side (right-handed batter); y: + = up.
12 x 10 x 2 = 240 features, named TS_<point>_<x|y>_<time>, time like m0.3, p0.0, p0.5.
"""
from __future__ import annotations

import numpy as np

from src.features_extra import HAND_CORE, LHAND0, RHAND0, L_HEEL, R_HEEL

NOSE, LSH, RSH, LEL, REL, LHIP, RHIP, LKN, RKN, LANK, RANK = 0, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16
OFFSETS = [round(-0.3 + 0.1 * i, 1) for i in range(12)]          # -0.3 .. +0.8
POINTS = ["l_hand", "r_hand", "l_elbow", "r_elbow", "head", "hips",
          "l_knee", "r_knee", "l_foot", "r_foot"]


def tag(o: float) -> str:
    return ("m" if o < 0 else "p") + f"{abs(o):.1f}"


def ts_features(K: np.ndarray, t: np.ndarray, T: float, st: slice, fps: float,
                ep_start_s: float, ep_end_s: float) -> dict:
    hip = (K[:, LHIP] + K[:, RHIP]) / 2
    flip = np.array([1.0, -1.0])
    pts = {
        "l_hand": np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1),
        "r_hand": np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1),
        "l_elbow": K[:, LEL], "r_elbow": K[:, REL], "head": K[:, NOSE],
        "l_knee": K[:, LKN], "r_knee": K[:, RKN],
        "l_foot": (K[:, LANK] + K[:, L_HEEL]) / 2, "r_foot": (K[:, RANK] + K[:, R_HEEL]) / 2,
    }
    rel = {k: (v - hip) / T * flip for k, v in pts.items()}
    rel["hips"] = hip / T * flip
    delta = {k: v - np.nanmedian(v[st], axis=0) for k, v in rel.items()}

    # anchor: top of the backlift
    hands = (rel["l_hand"] + rel["r_hand"]) / 2
    a, b = int(np.searchsorted(t, ep_start_s)), int(np.searchsorted(t, ep_end_s))
    b = max(b, a + 2)
    k = 9
    hs = np.vstack([np.convolve(np.pad(hands[:, c], (k // 2, k // 2), mode="edge"), np.ones(k) / k, "valid")
                    for c in range(2)]).T
    down = np.r_[0.0, -np.diff(hs[:, 1])]               # + = hands moving down
    seg = np.arange(a, min(b, len(t) - 1) + 1)
    i_fast = int(seg[np.nanargmax(down[seg])])
    pre = np.arange(a, i_fast + 1)
    i_top = int(pre[np.nanargmax(hs[pre, 1])]) if len(pre) else i_fast
    f = {"TS_anchor_top_s": float(t[i_top]), "TS_anchor_fastest_down_s": float(t[i_fast])}
    for o in OFFSETS:
        j = int(np.argmin(np.abs(t - (t[i_top] + o))))
        inside = 0 <= t[i_top] + o <= t[-1]
        for p in POINTS:
            for c, ax in enumerate("xy"):
                f[f"TS_{p}_{ax}_{tag(o)}"] = float(delta[p][j, c]) if inside else np.nan
    return f

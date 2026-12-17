"""Full-clip trajectory features (checkpoint 8): the whole 0-5 s, no reference moment,
no time stamps.

Points (11): hands (mean of both), l_hand, r_hand, l_elbow, r_elbow, head, knees l/r,
feet l/r (all relative to the hip centre) and hips (relative to their stance position).
Every value is the CHANGE from the point's own stance position (median over 1.0-1.8 s),
in torso lengths (T). x: + = leg side, - = off side (right-handed batter); y: + = up.

Per point, over the FULL clip (0-5 s):
  FC_<pt>_reach_off / _reach_leg / _reach_up / _reach_down   largest change in each direction
  FC_<pt>_max_disp                                           largest distance from stance
  FC_<pt>_path                                               total distance travelled
  FC_<pt>_t_peak_s                                           when the largest distance happens
Order of the hands' movements over the full clip (path simplified to its main turning
points, pieces >= 0.15 T and >= 0.1 s, as approved):
  FC_hands_phases            e.g. "UP > OFF-DOWN > LEG"
  FC_hands_up_then_off / _up_then_leg / _up_then_down / _up_down_up   (1 = yes, 0 = no)
Note: the full clip also contains post-shot movement (relaxing, walking off); it is
included by design (user decision), not filtered out.
"""
from __future__ import annotations

import numpy as np

from src.features_extra import HAND_CORE, LHAND0, RHAND0, L_HEEL, R_HEEL
from src.features_traj import _phases

NOSE, LEL, REL, LHIP, RHIP, LKN, RKN, LANK, RANK = 0, 7, 8, 11, 12, 13, 14, 15, 16
UPS = {"UP", "OFF-UP", "LEG-UP"}
OFFS = {"OFF", "OFF-DOWN"}
LEGS = {"LEG", "LEG-DOWN", "LEG-UP"}
DOWNS = {"DOWN", "OFF-DOWN", "LEG-DOWN"}


def _order(seq: list[str], *groups) -> float:
    """1 if phases from each group appear in this order (not necessarily adjacent)."""
    i = 0
    for g in groups:
        while i < len(seq) and seq[i] not in g:
            i += 1
        if i == len(seq):
            return 0.0
        i += 1
    return 1.0


def full_features(K: np.ndarray, t: np.ndarray, T: float, st: slice, fps: float) -> dict:
    hip = (K[:, LHIP] + K[:, RHIP]) / 2
    flip = np.array([1.0, -1.0])
    lh = np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1)
    rh = np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1)
    pts = {"hands": (lh + rh) / 2, "l_hand": lh, "r_hand": rh, "l_elbow": K[:, LEL], "r_elbow": K[:, REL],
           "head": K[:, NOSE], "l_knee": K[:, LKN], "r_knee": K[:, RKN],
           "l_foot": (K[:, LANK] + K[:, L_HEEL]) / 2, "r_foot": (K[:, RANK] + K[:, R_HEEL]) / 2}
    rel = {k: (v - hip) / T * flip for k, v in pts.items()}
    rel["hips"] = hip / T * flip
    f = {}
    for k, v in rel.items():
        d = v - np.nanmedian(v[st], axis=0)
        ok = ~np.isnan(d[:, 0])
        if ok.sum() < 3:
            continue
        x, y = d[ok, 0], d[ok, 1]
        f[f"FC_{k}_reach_off"] = float(max(0.0, -x.min()))
        f[f"FC_{k}_reach_leg"] = float(max(0.0, x.max()))
        f[f"FC_{k}_reach_up"] = float(max(0.0, y.max()))
        f[f"FC_{k}_reach_down"] = float(max(0.0, -y.min()))
        dist = np.linalg.norm(d[ok], axis=1)
        f[f"FC_{k}_max_disp"] = float(dist.max())
        f[f"FC_{k}_path"] = float(np.linalg.norm(np.diff(d[ok], axis=0), axis=1).sum())
        f[f"FC_{k}_t_peak_s"] = float(t[ok][int(np.argmax(dist))])
    h = rel["hands"] - np.nanmedian(rel["hands"][st], axis=0)
    ok = ~np.isnan(h[:, 0])
    seq = [p[0] for p in _phases(h[ok], t[ok], fps) if p[0] != "STILL"]
    f["FC_hands_phases"] = " > ".join(seq)
    f["FC_hands_side_max"] = max(f.get("FC_hands_reach_off", 0.0), f.get("FC_hands_reach_leg", 0.0))
    f["FC_hands_up_then_off"] = _order(seq, UPS, OFFS)
    f["FC_hands_up_then_leg"] = _order(seq, UPS, LEGS)
    f["FC_hands_up_then_down"] = _order(seq, UPS, DOWNS)
    f["FC_hands_up_down_up"] = _order(seq, UPS, DOWNS, UPS)
    return f

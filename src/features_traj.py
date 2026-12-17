"""Trajectory features T1-T6 (checkpoint 6): the SHAPE and ORDER of the batter's movement,
computed from the whole clip after the stance, and stored next to all other features.

Hands = mean of both hands' wrist + knuckle points (RTMW-x), taken RELATIVE TO THE HIPS,
in torso lengths. x: + = leg side, - = off side (right-handed batter); y: + = up.

First big movement (approved): the shot is the first time after the stance (1.8 s) that the
hands get >= 0.8 T away from their stance position. The episode runs from when they left
the stance area (> 0.15 T away) until they are back within 0.4 T of it AND still
(< 0.5 T/s) for 0.2 s, or at most 1.5 s. (A first version ended at the first return,
which cut the shot off after the backlift; fixed.)
Later movement (relaxing, walking off) is ignored. If the hands never reach 0.8 T, the
episode is the first 1.0 s after they leave the stance area, and T0_big_movement = 0.

 T1 phases   hand path simplified to its main turning points (Ramer-Douglas-Peucker,
             tolerance 0.15 T); each straight piece is a phase labelled by direction (UP,
             DOWN, OFF, LEG and the 4 diagonals). Pieces < 0.15 T or < 0.1 s are dropped
             (approved). (Frame-by-frame direction flickered and lost most phases; fixed.)
             Flags: up then off/off-down; up then leg; up then down; ends still.
 T1 after-top  the first phase that starts at or after the hands' highest point in the
             episode (coaching describes every stroke from the top of the backlift):
             its direction, size, and the hand height (vs hips) at its end. Flags:
             after_top_off (OFF/OFF-DOWN), after_top_leg (LEG/LEG-UP/LEG-DOWN),
             after_top_down (DOWN/LEG-DOWN/OFF-DOWN).
 T2 reach    how far the hands get toward off / leg / up / down from their stance position;
             signed side reach = off reach - leg reach (+ = mostly off).
 T3 order    time of the largest sideways reach minus time of the highest point (s).
 T4 height   hands height above the hips at the moment of the largest sideways reach (T).
 T5 finish   after the lowest hand point of the episode: how far the hands rise again (T),
             and their highest point vs the shoulders (T, + = above shoulders).
 T6 travel   largest hip-centre movement from its stance position during the episode (T).
"""
from __future__ import annotations

import numpy as np

from src.features_extra import HAND_CORE, LHAND0, RHAND0

LSH, RSH, LHIP, RHIP = 5, 6, 11, 12
BIG_T, LEAVE_T, RETURN_T = 0.8, 0.15, 0.4
MAX_EPISODE_S, NO_BIG_EPISODE_S = 1.5, 1.0
PHASE_MIN_T, PHASE_MIN_S = 0.15, 0.1
STILL_SPEED_T = 0.5   # T/s: slower than this = STILL (first principles: ~1 cm per frame)
DIRS = ["LEG", "LEG-UP", "UP", "OFF-UP", "OFF", "OFF-DOWN", "DOWN", "LEG-DOWN"]


def _rdp(p: np.ndarray, eps: float) -> list[int]:
    """Indices of the turning points kept by Ramer-Douglas-Peucker."""
    def rec(a, b):
        if b <= a + 1:
            return []
        seg = p[b] - p[a]
        L = np.linalg.norm(seg)
        q = p[a + 1:b] - p[a]
        dist = np.abs(seg[0] * q[:, 1] - seg[1] * q[:, 0]) / L if L > 0 else np.linalg.norm(q, axis=1)
        k = int(np.argmax(dist))
        if dist[k] <= eps:
            return []
        m = a + 1 + k
        return rec(a, m) + [m] + rec(m, b)
    return [0] + rec(0, len(p) - 1) + [len(p) - 1]


def _phases(p: np.ndarray, t: np.ndarray, fps: float) -> list[tuple[str, float, float, float]]:
    """(direction, start s, end s, size T) for each phase of path p (n,2)."""
    k = 9                                                # 0.15 s moving average before simplifying
    ps = np.vstack([np.convolve(np.pad(p[:, c], (k // 2, k // 2), mode="edge"), np.ones(k) / k, "valid")
                    for c in range(2)]).T
    idx = _rdp(ps, PHASE_MIN_T)
    out = []
    for a, b in zip(idx[:-1], idx[1:]):
        v = ps[b] - ps[a]
        size = float(np.linalg.norm(v))
        dur = t[b] - t[a]
        if size < PHASE_MIN_T or dur < PHASE_MIN_S:
            continue
        ang = np.degrees(np.arctan2(v[1], v[0]))           # 0 = leg, 90 = up, 180 = off
        lab = DIRS[int(((ang + 22.5) % 360) // 45)]
        if out and out[-1][0] == lab:
            o = out[-1]
            out[-1] = (lab, o[1], t[b], o[3] + size)
        else:
            out.append((lab, t[a], t[b], size))
    sp = np.linalg.norm(np.gradient(ps, axis=0), axis=1) * fps
    n_end = max(1, int(0.2 * fps))
    if len(sp) >= n_end and np.all(sp[-n_end:] < STILL_SPEED_T):
        out.append(("STILL", t[-n_end], t[-1], 0.0))
    return out


def _after(seq, first: set, then: set) -> float:
    """1 if a phase in `first` is later followed by a phase in `then`, else 0."""
    for i, ph in enumerate(seq):
        if ph[0] in first and any(q[0] in then for q in seq[i + 1:]):
            return 1.0
    return 0.0


def traj_features(K: np.ndarray, t: np.ndarray, T: float, st: slice, fps: float) -> tuple[dict, dict]:
    hip = (K[:, LHIP] + K[:, RHIP]) / 2
    sh = (K[:, LSH] + K[:, RSH]) / 2
    hands = (np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1)
             + np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1)) / 2
    flip = np.array([1.0, -1.0])
    h = (hands - hip) / T * flip                          # + leg, + up
    shoulder_h = ((sh - hip) / T * flip)[:, 1]
    h0 = np.nanmedian(h[st], axis=0)
    d = np.linalg.norm(h - h0, axis=1)
    hip_d = np.linalg.norm((hip - np.nanmedian(hip[st], axis=0)) / T, axis=1)

    after = np.where(t >= t[st.stop - 1])[0]
    f, ts = {}, {"traj_hands_x_T": h[:, 0], "traj_hands_y_T": h[:, 1], "traj_dist_from_stance_T": d}
    big = after[d[after] >= BIG_T]
    left = after[d[after] > LEAVE_T]
    if len(big):
        b = int(big[0])
        # start of the continuous excursion that reaches the big movement
        near = after[(after < b) & (d[after] <= LEAVE_T)]
        s0 = int(near[-1] + 1) if len(near) else int(after[0])
        e0 = b
        lim = min(len(t) - 1, max(int(np.searchsorted(t, t[s0] + MAX_EPISODE_S)),
                                  int(np.searchsorted(t, t[b] + 0.8))))
        sp = np.r_[0.0, np.linalg.norm(np.diff(h, axis=0), axis=1)] * fps
        n_still = max(1, int(0.2 * fps))
        for i in range(b, lim + 1):
            e0 = i
            w = slice(i - n_still + 1, i + 1)
            if np.all(d[w] <= RETURN_T) and np.all(np.nan_to_num(sp[w], nan=9.9) < STILL_SPEED_T):
                break
        f["T0_big_movement"] = 1.0
    elif len(left):
        s0 = int(left[0])
        e0 = min(len(t) - 1, int(np.searchsorted(t, t[s0] + NO_BIG_EPISODE_S)))
        f["T0_big_movement"] = 0.0
    else:
        s0, e0 = int(after[0]), int(after[-1])
        f["T0_big_movement"] = 0.0
    ep = np.arange(s0, e0 + 1)
    ep = ep[~np.isnan(h[ep, 0])]
    f["T0_episode_start_s"], f["T0_episode_end_s"] = float(t[s0]), float(t[e0])
    if len(ep) < 3:
        return f, ts

    rel = h[ep] - h0
    # T2 reach
    f["T2_reach_off_T"] = float(max(0.0, -rel[:, 0].min()))
    f["T2_reach_leg_T"] = float(max(0.0, rel[:, 0].max()))
    f["T2_reach_up_T"] = float(max(0.0, rel[:, 1].max()))
    f["T2_reach_down_T"] = float(max(0.0, -rel[:, 1].min()))
    f["T2_side_reach_T"] = max(f["T2_reach_off_T"], f["T2_reach_leg_T"])
    f["T2_side_signed_T"] = f["T2_reach_off_T"] - f["T2_reach_leg_T"]
    # T3 order
    i_side = ep[int(np.argmax(np.abs(rel[:, 0])))]
    i_top = ep[int(np.argmax(rel[:, 1]))]
    f["T3_side_after_top_s"] = float(t[i_side] - t[i_top])
    # T4 hand height at the largest sideways reach (vs hips)
    f["T4_height_at_side_reach_T"] = float(h[i_side, 1])
    # T5 finish after the lowest point
    i_low = ep[int(np.argmin(rel[:, 1]))]
    post = ep[ep >= i_low]
    f["T5_rise_after_low_T"] = float(np.nanmax(h[post, 1]) - h[i_low, 1]) if len(post) else np.nan
    f["T5_finish_vs_shoulders_T"] = float(np.nanmax(h[post, 1] - shoulder_h[post])) if len(post) else np.nan
    # T6 whole-body travel
    f["T6_hip_travel_T"] = float(np.nanmax(hip_d[ep]))
    # T1 phases
    seq = _phases(h[ep], t[ep], fps)
    moves = [ph for ph in seq if ph[0] != "STILL"]
    f["T1_phases"] = " > ".join(ph[0] for ph in seq) if seq else ""
    f["T1_n_moves"] = float(len(moves))
    up = {"UP", "OFF-UP", "LEG-UP"}
    f["T1_up_then_off"] = _after(seq, up, {"OFF", "OFF-DOWN"})
    f["T1_up_then_leg"] = _after(seq, up, {"LEG", "LEG-DOWN", "LEG-UP"})
    f["T1_up_then_down"] = _after(seq, up, {"DOWN", "OFF-DOWN", "LEG-DOWN"})
    f["T1_ends_still"] = 1.0 if seq and seq[-1][0] == "STILL" else 0.0
    t_top = t[i_top]
    nxt = [ph for ph in moves if ph[1] >= t_top - 0.05]
    if nxt:
        lab, a, b_, size = nxt[0]
        f["T1_after_top_dir"] = lab
        f["T1_after_top_size_T"] = size
        f["T1_after_top_off"] = 1.0 if lab in ("OFF", "OFF-DOWN") else 0.0
        f["T1_after_top_leg"] = 1.0 if lab in ("LEG", "LEG-UP", "LEG-DOWN") else 0.0
        f["T1_after_top_down"] = 1.0 if lab in ("DOWN", "LEG-DOWN", "OFF-DOWN") else 0.0
        ib = int(np.argmin(np.abs(t - b_)))
        f["T4_height_after_top_T"] = float(h[ib, 1])
    else:
        f["T1_after_top_dir"] = "none"
        for k in ("after_top_size_T", "after_top_off", "after_top_leg", "after_top_down"):
            f[f"T1_{k}"] = 0.0
        f["T4_height_after_top_T"] = np.nan
    return f, ts

"""Compute the spec's pose metrics for every clip (research/shot_metric_spec.md, section 1).

Input : cache/pose/<clip>.npz (from src.extract_pose), calib/setup_<S>_H.json
Output: outputs/metrics/metrics.csv               one row per clip
        outputs/metrics/timeseries/<clip>.csv     every signal, frame by frame
        outputs/metrics/plots/<clip>.png          signals over time

Cleaning (agreed defaults, checkpoint 3):
  Q1  keypoints with confidence < 0.3 -> missing; gaps <= 6 frames filled linearly;
      Savitzky-Golay smoothing, 7-frame window, order 2.
  Q2  frames where the batter box is < 70% of its median height or the box's foot
      point jumps > 30 px from the previous frame -> whole frame missing.
Timing (v3, approved option C: whole-body window + timing confidence):
  stance 1.0-1.8 s (README: clips start 2 s before release).
  The README's 2.0 s release time does not hold on screen, and hand speed alone
  catches the backlift or post-shot movement, so the shot is found from the whole body:
    E(t)  = mean speed of elbows, wrists, hips, knees, ankles (T/s), smoothed 0.25 s
    t_c   = frame of the largest E between 1.8 and 3.6 s
            (3.6 = 2.0 s release + up to 1.0 s ball flight + 0.5 s allowance for the
            README release time being off; the allowance was informed by viewing frames)
    action window = the frames around t_c where E stays >= 30% of E(t_c),
            at most 1.0 s before and 0.6 s after t_c
    follow-through = t_c .. window end
    timing_ratio = E(t_c) / largest E anywhere after the stance outside the window.
            >= 1.5 -> timing "clear"; below that the shot movement does not stand
            out from other movement (e.g. walking off), so timing is uncertain.
  no_swing if the wrists never exceed 2 T/s inside the action window.
  Metrics are taken over the whole action window (max / min / total / net), so a
  slightly wrong t_c matters less. Only F1-F5 and H1 are read around t_c.
  F1-F5, H1 = median over t_c +/- 0.1 s (fix b), not the largest value in the window.
  Ankle swaps (fix c): if the left/right ankle labels match the previous frame
      better when exchanged, the labels are treated as swapped from that frame
      until the next swap. Ankle and knee points in swapped frames -> missing.
  W1 is clipped to 0..1 (hips beyond a foot = all weight on that foot).
Conventions:
  image y points down; "height" is written so that + means up.
  Ground frame (homography): X + toward off side, Y + toward the bowler, metres.
  Right-handed batter: front = left side keypoints, back = right side.
  T = median torso length (shoulder midpoint to hip midpoint) over the stance.

Usage:  python -m src.metrics                    all clips, RTMW-x keypoints -> outputs/metrics_rtmw
        python -m src.metrics --pose rtmpose     old RTMPose-x keypoints -> outputs/metrics
        python -m src.metrics --clips shot_01
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.signal import find_peaks, savgol_filter

from src.features_extra import extra_features, plot_extra
from src.features_traj import traj_features
from src.features_ts import ts_features
from src.features_full import full_features

ROOT = Path(__file__).resolve().parents[1]
POSE_SOURCES = {  # --pose option: which keypoint cache to read, where to write
    "rtmpose": (ROOT / "cache" / "pose", ROOT / "outputs" / "metrics"),
    "rtmw": (ROOT / "cache" / "pose_rtmw_full", ROOT / "outputs" / "metrics_rtmw"),
}
CACHE, OUT = POSE_SOURCES["rtmpose"]

# COCO-17 indices
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16

# Agreed cleaning / timing constants
MIN_SCORE = 0.3          # Q1
MAX_GAP = 6              # Q1 frames
SG_WIN, SG_ORDER = 7, 2  # Q1
BOX_SHRINK = 0.7         # Q2
BOX_JUMP_PX = 30         # Q2
STANCE = (1.0, 1.8)
FOLLOW = 0.4
NO_SWING_SPEED = 2.0     # Q3, T per second
NO_SWING_TC_OFFSET = 0.5 # Q3
MOTION_SMOOTH = 15           # timing v3: frames (0.25 s) moving average of E(t)
SEARCH = (1.8, 3.6)          # timing v3: where t_c may fall, s
WINDOW_FRAC = 0.3            # timing v3: window = E >= this share of E(t_c)
WINDOW_MAX = (1.0, 0.6)      # timing v3: window at most this long before / after t_c, s
TIMING_CLEAR_RATIO = 1.5     # timing v3: peak must be 50% above any other movement
FOOT_AROUND_TC = 0.1         # fix b, s either side of t_c
SWAP_RATIO = 0.5             # fix c: crossed match must be < half the straight match
SWAP_MIN_T = 0.3             # fix c: and the straight match must move > 0.3 T in one frame
W1_MIN_SEP_T = 0.2       # Q8


# ---------------------------------------------------------------- cleaning
def flag_bad_frames(found: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    h = bbox[:, 3] - bbox[:, 1]
    foot = np.c_[(bbox[:, 0] + bbox[:, 2]) / 2, bbox[:, 3]]
    jump = np.r_[0.0, np.linalg.norm(np.diff(foot, axis=0), axis=1)]
    med = np.nanmedian(h)
    with np.errstate(invalid="ignore"):
        bad = (~found) | (h < BOX_SHRINK * med) | (jump > BOX_JUMP_PX)
    return bad


def fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation over NaN runs no longer than max_gap (interior only)."""
    x = x.copy()
    nan = np.isnan(x)
    if nan.all() or not nan.any():
        return x
    idx = np.arange(len(x))
    run_start = None
    for i in range(len(x) + 1):
        is_nan = i < len(x) and nan[i]
        if is_nan and run_start is None:
            run_start = i
        elif not is_nan and run_start is not None:
            a, b = run_start - 1, i  # neighbours
            if a >= 0 and b < len(x) and (b - a - 1) <= max_gap:
                x[a + 1:b] = np.interp(idx[a + 1:b], [a, b], [x[a], x[b]])
            run_start = None
    return x


def smooth(x: np.ndarray) -> np.ndarray:
    """Savitzky-Golay on each NaN-free run long enough for the window."""
    y = x.copy()
    ok = ~np.isnan(x)
    i = 0
    while i < len(x):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(x) and ok[j]:
            j += 1
        if j - i >= SG_WIN:
            y[i:j] = savgol_filter(x[i:j], SG_WIN, SG_ORDER)
        i = j
    return y


def detect_ankle_swaps(kps: np.ndarray, T: float) -> np.ndarray:
    """Fix c. True for frames where the L/R ankle labels look exchanged.

    Compare each frame's ankles with the last frame where both were seen. If
    pairing them crossed (L->R, R->L) is much closer than pairing them straight,
    the labels flipped at this frame; the state holds until the next flip.
    """
    n = len(kps)
    swapped = np.zeros(n, bool)
    state, prev = False, None
    for i in range(n):
        L, R = kps[i, LANK], kps[i, RANK]
        if np.isnan(L).any() or np.isnan(R).any():
            swapped[i] = state
            continue
        if state:                       # compare in the corrected labelling
            L, R = R, L
        if prev is not None:
            pL, pR = prev
            straight = np.linalg.norm(L - pL) + np.linalg.norm(R - pR)
            crossed = np.linalg.norm(L - pR) + np.linalg.norm(R - pL)
            if straight > SWAP_MIN_T * T and crossed < SWAP_RATIO * straight:
                state = not state
                L, R = R, L
        swapped[i] = state
        prev = (L, R)
    return swapped


def clean_keypoints(d) -> tuple[np.ndarray, np.ndarray, dict]:
    kps = d["keypoints"][:, :17].astype(float).copy()   # body points (RTMW has 133)
    sc = d["scores"][:, :17].astype(float)
    bad = flag_bad_frames(d["found"], d["bbox"])
    kps[bad] = np.nan
    kps[sc < MIN_SCORE] = np.nan
    # rough torso length on raw points, only to scale the swap test
    shm = (kps[:, LSH] + kps[:, RSH]) / 2
    hpm = (kps[:, LHIP] + kps[:, RHIP]) / 2
    T_raw = float(np.nanmedian(np.linalg.norm(shm - hpm, axis=1)))
    swapped = detect_ankle_swaps(kps, T_raw)
    idx = np.where(swapped)[0]
    for k in (LANK, RANK, LKN, RKN):
        kps[idx, k] = np.nan
    raw_missing = np.isnan(kps[..., 0])
    for k in range(17):
        for c in range(2):
            kps[:, k, c] = smooth(fill_short_gaps(kps[:, k, c], MAX_GAP))
    info = {"bad_frames": int(bad.sum()), "swap_frames": int(swapped.sum()), "swapped": swapped}
    return kps, raw_missing, info


# ---------------------------------------------------------------- helpers
def clean_all_points(d) -> np.ndarray | None:
    """RTMW-x only: all 133 points, bad frames -> missing, short gaps filled, smoothed.
    No score cut-off (RTMW scores are not 0-1)."""
    if d["keypoints"].shape[1] < 133:
        return None
    K = d["keypoints"].astype(float).copy()
    K[flag_bad_frames(d["found"], d["bbox"])] = np.nan
    for k in range(K.shape[1]):
        for c in range(2):
            K[:, k, c] = smooth(fill_short_gaps(K[:, k, c], MAX_GAP))
    return K


def mid(kps, a, b):
    """Midpoint of two keypoints; falls back to whichever one exists."""
    pa, pb = kps[:, a], kps[:, b]
    m = (pa + pb) / 2
    only_a = np.isnan(pb[:, 0]) & ~np.isnan(pa[:, 0])
    only_b = np.isnan(pa[:, 0]) & ~np.isnan(pb[:, 0])
    m[only_a], m[only_b] = pa[only_a], pb[only_b]
    return m


def to_ground(H, pts):
    out = np.full_like(pts, np.nan)
    ok = ~np.isnan(pts[:, 0])
    if ok.any():
        out[ok] = cv2.perspectiveTransform(pts[ok].reshape(-1, 1, 2), H).reshape(-1, 2)
    return out


def knee_angle(kps, hip, knee, ank):
    a, b, c = kps[:, hip], kps[:, knee], kps[:, ank]
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def signed_extreme(x: np.ndarray, sl: slice) -> float:
    """Q4: value with the largest magnitude in the window, sign kept."""
    w = x[sl]
    if np.all(np.isnan(w)):
        return np.nan
    return float(w[np.nanargmax(np.abs(w))])


def median_in(x: np.ndarray, sl: slice) -> float:
    w = x[sl]
    return float(np.nanmedian(w)) if np.any(~np.isnan(w)) else np.nan


def at(x, i):
    return float(x[i]) if i is not None and 0 <= i < len(x) else np.nan


def body_motion(kps: np.ndarray, T: float, fps: float) -> np.ndarray:
    """E(t): mean speed of elbows, wrists, hips, knees, ankles in T/s, smoothed 0.25 s."""
    idx = [LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK]
    step = np.linalg.norm(np.diff(kps[:, idx], axis=0), axis=2)
    with np.errstate(all="ignore"):
        sp = np.r_[0.0, np.nan_to_num(np.nanmean(step, axis=1))] * fps / T
    return np.convolve(sp, np.ones(MOTION_SMOOTH) / MOTION_SMOOTH, mode="same")


def detect_action(E: np.ndarray, t: np.ndarray) -> tuple[int, int, int, float]:
    """Timing v3: (t_c, window start, window end, timing_ratio)."""
    srch = np.where((t >= SEARCH[0]) & (t <= SEARCH[1]))[0]
    tc = int(srch[np.argmax(E[srch])])
    lo = max(int(np.searchsorted(t, t[tc] - WINDOW_MAX[0])), int(np.searchsorted(t, STANCE[1])))
    hi = min(int(np.searchsorted(t, t[tc] + WINDOW_MAX[1])), len(t) - 1)
    w0 = tc
    while w0 > lo and E[w0 - 1] >= WINDOW_FRAC * E[tc]:
        w0 -= 1
    w1 = tc
    while w1 < hi and E[w1 + 1] >= WINDOW_FRAC * E[tc]:
        w1 += 1
    other = (t >= STANCE[1]) & ((np.arange(len(t)) < w0) | (np.arange(len(t)) > w1))
    rest = float(E[other].max()) if other.any() else 0.0
    ratio = float(E[tc] / rest) if rest > 0 else np.inf
    return tc, w0, w1, ratio


def win(t, a, b):
    idx = np.where((t >= a) & (t <= b))[0]
    return slice(idx[0], idx[-1] + 1) if len(idx) else slice(0, 0)


# ---------------------------------------------------------------- metrics
def clip_metrics(clip: str, release_s: float) -> tuple[dict, pd.DataFrame]:
    d = np.load(CACHE / f"{clip}.npz")
    setup = str(d["setup"])
    fps = float(d["fps"])
    H = np.array(json.loads((ROOT / "calib" / f"setup_{setup}_H.json").read_text())["H_image_to_ground"])
    kps, raw_missing, info = clean_keypoints(d)
    n = len(kps)
    t = np.arange(n) / fps
    st = win(t, *STANCE)

    sh_mid, hip_mid = mid(kps, LSH, RSH), mid(kps, LHIP, RHIP)
    wr = mid(kps, LWR, RWR)
    nose = kps[:, NOSE]
    T = float(np.nanmedian(np.linalg.norm(sh_mid[st] - hip_mid[st], axis=1)))

    # Ground positions of the ankles
    gF, gB = to_ground(H, kps[:, LANK]), to_ground(H, kps[:, RANK])
    gBase = (gF + gB) / 2
    dYF = gF[:, 1] - np.nanmedian(gF[st, 1])
    dXF = gF[:, 0] - np.nanmedian(gF[st, 0])
    dYB = gB[:, 1] - np.nanmedian(gB[st, 1])
    dXB = gB[:, 0] - np.nanmedian(gB[st, 0])
    dYBase = gBase[:, 1] - np.nanmedian(gBase[st, 1])

    # Wrist speed and contact time (Q3)
    v = np.r_[np.nan, np.linalg.norm(np.diff(wr, axis=0), axis=1)] * fps / T
    E = body_motion(kps, T, fps)
    tc, w0, w1, timing_ratio = detect_action(E, t)
    sh = slice(w0, w1 + 1)                       # action window
    peak_v = float(np.nanmax(v[sh])) if np.any(~np.isnan(v[sh])) else np.nan
    no_swing = not (peak_v >= NO_SWING_SPEED)
    around = win(t, t[tc] - FOOT_AROUND_TC, t[tc] + FOOT_AROUND_TC)
    fol = slice(tc, w1 + 1)                      # follow-through = t_c .. window end

    # Heights (+ up), in T
    wr_rel_sh = (sh_mid[:, 1] - wr[:, 1]) / T     # + = wrists above shoulders
    wr_rel_hip = (hip_mid[:, 1] - wr[:, 1]) / T   # + = wrists above hips
    ground_y = np.fmax(kps[:, LANK, 1], kps[:, RANK, 1])  # Q6: lower ankle = planted foot
    back_knee_h = ground_y - kps[:, RKN, 1]
    hip_drop = (hip_mid[:, 1] - np.nanmedian(hip_mid[st, 1])) / T  # + = lower than stance
    sh_w = np.abs(kps[:, LSH, 0] - kps[:, RSH, 0])
    hip_w = np.abs(kps[:, LHIP, 0] - kps[:, RHIP, 0])
    f_knee = knee_angle(kps, LHIP, LKN, LANK)
    ank_gap = np.abs(kps[:, LANK, 1] - kps[:, RANK, 1]) / T

    def wmax(x, sl=sh):
        return float(np.nanmax(x[sl])) if np.any(~np.isnan(x[sl])) else np.nan

    def wmin(x, sl=sh):
        return float(np.nanmin(x[sl])) if np.any(~np.isnan(x[sl])) else np.nan

    m = {"clip": clip, "setup": setup, "T_px": round(T, 1),
         "t_window_start_s": round(float(t[w0]), 3), "t_contact_s": round(float(t[tc]), 3),
         "t_window_end_s": round(float(t[w1]), 3), "body_motion_peak_T_per_s": round(float(E[tc]), 2),
         "timing_ratio": round(timing_ratio, 2), "timing_clear": bool(timing_ratio >= TIMING_CLEAR_RATIO),
         "peak_wrist_speed_T_per_s": round(peak_v, 2), "no_swing": bool(no_swing)}

    # Footwork, ground (m)
    m["F1_front_along_m"] = median_in(dYF, around)
    m["F2_front_across_m"] = median_in(dXF, around)
    m["F3_back_along_m"] = median_in(dYB, around)
    m["F4_back_across_m"] = median_in(dXB, around)
    m["F5_base_along_m"] = median_in(dYBase, around)
    m["F1F3_noise_m"] = float(np.nanmax([np.nanstd(gF[st, 1]), np.nanstd(gB[st, 1])]))  # stance jitter
    m["F6_front_knee_min_deg"] = float(np.nanmin(f_knee[sh])) if np.any(~np.isnan(f_knee[sh])) else np.nan
    gap_d = ank_gap - np.nanmedian(ank_gap[st])
    m["F7_stride_sep_T"] = float(np.nanmax(gap_d[sh])) if np.any(~np.isnan(gap_d[sh])) else np.nan

    # Head
    m["H1_head_over_front_T"] = median_in(np.abs(nose[:, 0] - kps[:, LANK, 0]) / T, around)
    m["H2_head_drop_T"] = wmax((nose[:, 1] - float(np.nanmedian(nose[st, 1]))) / T)  # largest drop in window

    # Weight transfer (Q8)
    a, b, hpt = kps[tc, RANK], kps[tc, LANK], hip_mid[tc]
    seg = b - a
    L = np.linalg.norm(seg)
    m["W1_weight_front_0to1"] = float(np.clip(np.dot(hpt - a, seg) / L**2, 0, 1)) if (L / T) >= W1_MIN_SEP_T else np.nan
    m["W1_flag_feet_too_close"] = bool(not (L / T) >= W1_MIN_SEP_T)

    # Rotation (Q5: spec ratio and per-T)
    sw0, hw0 = float(np.nanmedian(sh_w[st])), float(np.nanmedian(hip_w[st]))
    m["R1_shoulder_open_ratio"] = wmax(sh_w) / sw0 if sw0 > 0 else np.nan
    m["R1_shoulder_width_T"] = wmax(sh_w) / T  # widest in window
    m["R1_stance_shoulder_width_px"] = sw0
    m["R2_hip_open_ratio"] = wmax(hip_w) / hw0 if hw0 > 0 else np.nan
    m["R2_hip_width_T"] = wmax(hip_w) / T
    m["R2_stance_hip_width_px"] = hw0

    # Hands
    steps = np.linalg.norm(np.diff(wr[sh], axis=0), axis=1)
    m["P1_wrist_path_T"] = float(np.nansum(steps)) / T
    # v1 (approved rule 12): hand travel over contact +/- 0.3 s only (the stroke itself)
    cw = win(t, t[tc] - 0.3, t[tc] + 0.3)
    m["P1_wrist_path_contact_T"] = float(np.nansum(np.linalg.norm(np.diff(wr[cw], axis=0), axis=1))) / T
    # P2 whole window: total sideways vs total up-down hand travel (no backlift-top needed)
    dxy = np.abs(np.diff(wr[sh], axis=0))
    sx, sy = float(np.nansum(dxy[:, 0])), float(np.nansum(dxy[:, 1]))
    m["P2_swing_plane_ratio"] = sx / sy if sy > 0 else np.nan
    # P3 whole window: net sideways hand travel, start -> end of window, + = toward off (image left)
    ok = np.where(~np.isnan(wr[sh, 0]))[0]
    m["P3_swing_toward_off_T"] = float(-(wr[sh][ok[-1], 0] - wr[sh][ok[0], 0]) / T) if len(ok) > 1 else np.nan
    m["P4_followthrough_height_T"] = wmax(wr_rel_sh, fol)
    m["P5_lowest_hands_vs_hips_T"] = wmin(wr_rel_hip)
    m["P6_arm_extension_T"] = wmax(np.linalg.norm(wr - sh_mid, axis=1) / T)  # furthest hands from body
    m["hook_wrist_above_nose_T"] = wmax((nose[:, 1] - wr[:, 1]) / T)        # highest hands vs nose

    # Knees / lowering
    k0 = float(np.nanmedian(back_knee_h[st]))
    m["K1_back_knee_ratio"] = float(np.nanmin(back_knee_h[sh]) / k0) if k0 > 0 else np.nan
    m["K2_body_lowering_T"] = wmax(hip_drop)  # lowest hips in window

    # Pose quality in the shot window (Q)
    sc = d["scores"][sh][:, :17]
    groups = {"feet": [LANK, RANK], "wrists": [LWR, RWR], "knees": [LKN, RKN],
              "hips": [LHIP, RHIP], "shoulders": [LSH, RSH], "nose": [NOSE]}
    for g, ids in groups.items():
        m[f"Q_{g}_score"] = float(sc[:, ids].mean())
    m["Q_missing_frac_shot"] = float(raw_missing[sh].mean())
    m["bad_frames_total"] = info["bad_frames"]
    m["ankle_swap_frames"] = info["swap_frames"]

    # Extra features X1-X10 (RTMW-x hand/foot/face points), checkpoint 5
    K = clean_all_points(d)
    extra_ts = {}
    if K is not None:
        K[:, :17] = kps   # body points: use the same cleaned version as above
        xf, extra_ts = extra_features(K, t, T, st, sh, tc, around)
        m.update(xf)
        tf_, traj_ts = traj_features(K, t, T, st, fps)   # T1-T6, checkpoint 6
        m.update(tf_)
        m.update(ts_features(K, t, T, st, fps, tf_["T0_episode_start_s"], tf_["T0_episode_end_s"]))  # 240 TS_
        m.update(full_features(K, t, T, st, fps))   # full-clip 0-5 s trajectory, checkpoint 8
        extra_ts.update(traj_ts)
        (OUT / "plots_extra").mkdir(parents=True, exist_ok=True)
        plot_extra(OUT / "plots_extra" / f"{clip}.png", clip, t, extra_ts, xf, tc, sh.start, sh.stop - 1)

    m = {k: (round(v, 3) if isinstance(v, float) and not np.isnan(v) else v) for k, v in m.items()}

    ts = pd.DataFrame({
        "t_s": t, "front_dY_m": dYF, "front_dX_m": dXF, "back_dY_m": dYB, "back_dX_m": dXB,
        "base_dY_m": dYBase, "wrist_speed_T_per_s": v, "wrist_vs_shoulders_T": wr_rel_sh,
        "wrist_vs_hips_T": wr_rel_hip, "wrist_x_px": wr[:, 0], "shoulder_width_T": sh_w / T,
        "hip_width_T": hip_w / T, "back_knee_height_px": back_knee_h, "hip_drop_T": hip_drop,
        "front_knee_deg": f_knee, "ankle_gap_T": ank_gap, "body_motion_T_per_s": E,
        "frame_missing": raw_missing.all(axis=1),
        "ankle_swap": info["swapped"],
        **extra_ts,
    })
    return m, ts, (t, tc, w0, w1)


# ---------------------------------------------------------------- plots
def plot_clip(clip, m, ts, timing, release_s):
    t, tc, w0, w1 = timing
    fig, ax = plt.subplots(6, 1, figsize=(10, 15), sharex=True)
    def marks(a):
        a.axvspan(*STANCE, color="0.9", label="stance")
        a.axvspan(t[w0], t[w1], ymin=0, ymax=0.05, color="#d62728", alpha=0.5, label="action window")
        sw = ts.ankle_swap.values
        if sw.any():
            for i in np.where(sw)[0]:
                a.axvline(t[i], color="m", alpha=0.08, lw=1)
        a.axvspan(t[tc], t[w1], color="#fde8c8", label="follow-through (t_c .. window end)")
        a.axvline(release_s, color="k", ls="--", lw=1, label="README release (2.0 s)")
        a.axvline(t[tc], color="#d62728", lw=1.2, label="t_c = body-motion peak" + (" [no swing]" if m["no_swing"] else ""))
        a.grid(alpha=0.3)

    a = ax[0]; marks(a)
    a.plot(t, ts.front_dY_m, label="front ankle along pitch (+ toward bowler)")
    a.plot(t, ts.back_dY_m, label="back ankle along pitch")
    a.plot(t, ts.base_dY_m, label="mid-feet along pitch", lw=1, alpha=0.7)
    a.axvspan(t[tc] - FOOT_AROUND_TC, t[tc] + FOOT_AROUND_TC, color="#d62728", alpha=0.12,
              label="F1-F5 measured here (t_c ± 0.1 s)")
    nz = m["F1F3_noise_m"]
    if isinstance(nz, float):
        a.axhspan(-nz, nz, color="#1f77b4", alpha=0.08, label=f"stance jitter ±{nz:.2f} m")
    a.set_ylabel("m"); a.set_title(f"{clip}: footwork along the pitch (ground, ~16 cm/px)")
    a.legend(fontsize=7, loc="upper left", ncol=2)

    a = ax[1]; marks(a)
    a.plot(t, ts.front_dX_m, label="front ankle across (+ toward off)")
    a.plot(t, ts.back_dX_m, label="back ankle across")
    a.set_ylabel("m"); a.set_title("footwork across the pitch (ground, ~1 cm/px)")
    a.legend(fontsize=7, loc="upper left")

    a = ax[2]; marks(a)
    a.plot(t, ts.wrist_vs_shoulders_T, label="wrists vs shoulders (+ above)")
    a.plot(t, ts.wrist_vs_hips_T, label="wrists vs hips (+ above)")
    a.axhline(0, color="0.5", lw=0.8)
    a.set_ylabel("T"); a.set_title("hand height (torso lengths)")
    a.legend(fontsize=7, loc="upper left")

    a = ax[3]; marks(a)
    a.plot(t, ts.wrist_speed_T_per_s, color="#2ca02c", label="wrist speed")
    a.axhline(NO_SWING_SPEED, color="0.5", ls=":", lw=1, label="no-swing line (2 T/s)")
    a.plot(t, ts.body_motion_T_per_s, color="k", lw=1.5, label="whole-body motion E(t)")
    a.axvspan(*SEARCH, ymin=0.95, ymax=1.0, color="0.5", alpha=0.4, label="t_c search 1.8-3.6 s")
    a.set_ylabel("T/s")
    a.set_title(f"wrist speed and whole-body motion   timing ratio {m['timing_ratio']}"
                f" ({'clear' if m['timing_clear'] else 'UNCERTAIN'})")
    a.legend(fontsize=7, loc="upper left")

    a = ax[4]; marks(a)
    a.plot(t, ts.shoulder_width_T, label="shoulder width")
    a.plot(t, ts.hip_width_T, label="hip width")
    a.plot(t, ts.hip_drop_T, label="hip lowering (+ = lower)")
    a.set_ylabel("T"); a.set_title("rotation proxies and body lowering")
    a.legend(fontsize=7, loc="upper left")

    a = ax[5]; marks(a)
    a.plot(t, ts.front_knee_deg, label="front knee angle (deg, 180 = straight)")
    a2 = a.twinx()
    a2.plot(t, ts.back_knee_height_px, color="#8c564b", label="back knee height above ground (px)")
    a.set_ylabel("deg"); a2.set_ylabel("px"); a.set_xlabel("time in clip (s)")
    a.set_title("knees")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")

    for a in ax:
        a.set_xlim(0.8, 5.0)
    fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "plots" / f"{clip}.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--pose", default="rtmw", choices=list(POSE_SOURCES),
                    help="keypoint source: rtmw (RTMW-x, default) or rtmpose (old RTMPose-x)")
    args = ap.parse_args()
    global CACHE, OUT
    CACHE, OUT = POSE_SOURCES[args.pose]
    release_s = yaml.safe_load((ROOT / "config" / "setups.yaml").read_text())["video"]["release_s"]
    clips = args.clips or sorted(p.stem for p in CACHE.glob("*.npz"))
    (OUT / "timeseries").mkdir(parents=True, exist_ok=True)
    rows = []
    for c in clips:
        m, ts, timing = clip_metrics(c, release_s)
        ts.to_csv(OUT / "timeseries" / f"{c}.csv", index=False, float_format="%.4f")
        plot_clip(c, m, ts, timing, release_s)
        rows.append(m)
        print(f"{c}: t_c={m['t_contact_s']}s no_swing={m['no_swing']} T={m['T_px']}px", flush=True)
    path = OUT / "metrics.csv"
    df = pd.DataFrame(rows)
    if args.clips and path.exists():  # update only the requested rows
        old = pd.read_csv(path)
        df = pd.concat([old[~old.clip.isin(df.clip)], df]).sort_values("clip")
    df.to_csv(path, index=False)


if __name__ == "__main__":
    main()

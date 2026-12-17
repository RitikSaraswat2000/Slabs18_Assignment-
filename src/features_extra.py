"""Ten extra batter-only features (checkpoint 5), from RTMW-x's hand, foot and face points
plus body angles. Called by src.metrics for RTMW-x keypoints (133 points).

All are measured in the clip's own action window (or around t_c) and compared with the
batter's own stance (1.0-1.8 s). Image x: + = image right = LEG side for a right-hander
(verified from the stance frames), so "toward off" is written as -dx. Image y points down.

 X1  grip-line angle    line between the two hand centres (top hand = left hand for a
                        right-hander). It follows the bat handle, so it is a BAT PROXY
                        computed from hand points only (approved by the user).
                        0 deg = vertical handle, 90 deg = horizontal handle.
 X2  hands-path shape   share of hand travel in each direction (off / leg / up / down),
                        path straightness, and the DOWNSWING vector: from the highest hand
                        point before t_c to the lowest point after it
                        (angle 0 = straight down, + toward off, - toward leg).
 X3  toe direction      heel -> big toe of each foot in the image, change vs stance.
 X4  heel lift          heel rising relative to its own toes, vs stance (T).
 X5  apparent size      body looks bigger when nearer the camera: median of head width,
                        foot length and shin length vs stance (%), a second depth signal.
 X6  torso foreshorten  torso length vs stance; < 1 = leaning toward the camera.
 X7  shoulder tilt      height of front (left) shoulder above back shoulder, vs stance (T).
                        (An angle is useless here: side-on, the shoulders nearly overlap in x.)
 X8  front elbow        front elbow height vs front shoulder (T, + = above), and the
                        front arm's elbow angle.
 X9  head direction     head yaw proxy (nose vs ear midpoint, T), eye-line tilt, and net
                        sideways head movement in the window (+ = toward off).
 X10 order of events    time of fastest feet, fastest hands and lowest hips inside the
                        window; reported as differences (s).
"""
from __future__ import annotations

import numpy as np

# RTMW-x (COCO-WholeBody) indices
L_BIGTOE, L_SMALLTOE, L_HEEL, R_BIGTOE, R_SMALLTOE, R_HEEL = 17, 18, 19, 20, 21, 22
FACE0 = 23                      # 68 face points 23..90; jaw contour = first 17
LHAND0, RHAND0 = 91, 112        # 21 points each; 0 wrist, 5/9/13/17 knuckles
HAND_CORE = [0, 5, 9, 13, 17]
NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


def _nanmed(x):
    return float(np.nanmedian(x)) if np.any(~np.isnan(x)) else np.nan


def _nanmax(x):
    return float(np.nanmax(x)) if np.any(~np.isnan(x)) else np.nan


def _nanmin(x):
    return float(np.nanmin(x)) if np.any(~np.isnan(x)) else np.nan


def _angle_deg(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def extra_features(K: np.ndarray, t: np.ndarray, T: float, st: slice, sh: slice,
                   tc: int, around: slice) -> tuple[dict, dict]:
    """K: cleaned (n,133,2) keypoints. Returns (features, time series)."""
    n = len(K)
    f, ts = {}, {}
    hL = np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1)   # top hand (RH batter)
    hR = np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1)   # bottom hand
    hands = (hL + hR) / 2

    # X1 grip-line angle: 0 = vertical, 90 = horizontal
    g = hL - hR
    grip_ang = np.degrees(np.arctan2(np.abs(g[:, 0]), np.abs(g[:, 1])))
    grip_len = np.linalg.norm(g, axis=1) / T
    ts["grip_angle_deg"], ts["grip_len_T"] = grip_ang, grip_len
    f["X1_grip_angle_at_tc_deg"] = _nanmed(grip_ang[around])
    f["X1_grip_angle_max_deg"] = _nanmax(grip_ang[sh])
    w = grip_ang[sh]
    f["X1_grip_horizontal_frac"] = float(np.nanmean(w >= 45)) if np.any(~np.isnan(w)) else np.nan
    f["X1_grip_len_T"] = _nanmed(grip_len[sh])   # quality: hands too close = unreliable angle

    # X2 hands-path shape
    d = np.diff(hands[sh], axis=0)
    mag = np.linalg.norm(d, axis=1)
    ok = ~np.isnan(mag)
    tot = float(mag[ok].sum())
    if tot > 0:
        dx, dy = d[ok, 0], d[ok, 1]
        f["X2_path_off_frac"] = float(np.clip(-dx, 0, None).sum() / tot)
        f["X2_path_leg_frac"] = float(np.clip(dx, 0, None).sum() / tot)
        f["X2_path_up_frac"] = float(np.clip(-dy, 0, None).sum() / tot)
        f["X2_path_down_frac"] = float(np.clip(dy, 0, None).sum() / tot)
        hv = hands[sh][~np.isnan(hands[sh, 0])]
        f["X2_path_straightness"] = float(np.linalg.norm(hv[-1] - hv[0]) / tot) if len(hv) > 1 else np.nan
    else:
        for k in ("off", "leg", "up", "down"):
            f[f"X2_path_{k}_frac"] = np.nan
        f["X2_path_straightness"] = np.nan
    pre = np.arange(sh.start, sh.stop)                               # whole action window
    pre = pre[~np.isnan(hands[pre, 1])]
    if len(pre):
        top = int(pre[np.argmin(hands[pre, 1])])
        post = np.arange(top, sh.stop)                               # lowest point after the top
        post = post[~np.isnan(hands[post, 1])]
        bot = int(post[np.argmax(hands[post, 1])]) if len(post) else top
        v = hands[bot] - hands[top]
        f["X2_downswing_angle_deg"] = float(np.degrees(np.arctan2(-v[0], v[1]))) if bot > top else np.nan
        f["X2_downswing_drop_T"] = float(v[1] / T) if bot > top else np.nan
        f["X2_downswing_side_T"] = float(-v[0] / T) if bot > top else np.nan   # + toward off
        f["X2_t_hands_top_s"], f["X2_t_hands_bottom_s"] = float(t[top]), float(t[bot])
    else:
        for k in ("downswing_angle_deg", "downswing_drop_T", "downswing_side_T", "t_hands_top_s", "t_hands_bottom_s"):
            f[f"X2_{k}"] = np.nan

    # X3 toe direction (image angle of heel -> big toe; 0 = image down, + = toward off)
    for side, heel, toe in (("front", L_HEEL, L_BIGTOE), ("back", R_HEEL, R_BIGTOE)):
        v = K[:, toe] - K[:, heel]
        ang = np.degrees(np.arctan2(-v[:, 0], v[:, 1]))
        ts[f"{side}_toe_angle_deg"] = ang
        a0 = _nanmed(ang[st])
        f[f"X3_{side}_toe_angle_stance_deg"] = a0
        turn = (_nanmed(ang[around]) - a0 + 180) % 360 - 180          # wrap to -180..180
        f[f"X3_{side}_toe_turn_deg"] = turn                             # + = turned toward off

    # X4 heel lift (heel above its toes, vs stance), T; + = heel lifted
    for side, heel, toe in (("front", L_HEEL, L_BIGTOE), ("back", R_HEEL, R_BIGTOE)):
        lift = (K[:, toe, 1] - K[:, heel, 1]) / T
        lift = lift - _nanmed(lift[st])
        ts[f"{side}_heel_lift_T"] = lift
        f[f"X4_{side}_heel_lift_max_T"] = _nanmax(lift[sh])

    # X5 apparent size vs stance (%): head width (jaw contour ends), foot lengths, shins
    parts = [np.linalg.norm(K[:, FACE0] - K[:, FACE0 + 16], axis=1),
             np.linalg.norm(K[:, L_HEEL] - K[:, L_BIGTOE], axis=1),
             np.linalg.norm(K[:, R_HEEL] - K[:, R_BIGTOE], axis=1),
             np.linalg.norm(K[:, LKN] - K[:, LANK], axis=1),
             np.linalg.norm(K[:, RKN] - K[:, RANK], axis=1)]
    rel = np.vstack([p / _nanmed(p[st]) for p in parts])
    scale = (np.nanmedian(rel, axis=0) - 1) * 100
    ts["apparent_size_pct"] = scale
    f["X5_size_change_at_tc_pct"] = _nanmed(scale[around])
    f["X5_size_change_max_pct"] = _nanmax(scale[sh])
    f["X5_size_change_min_pct"] = _nanmin(scale[sh])
    f["X5_size_stance_noise_pct"] = float(np.nanstd(scale[st]))

    # X6 torso foreshortening
    shm, hpm = (K[:, LSH] + K[:, RSH]) / 2, (K[:, LHIP] + K[:, RHIP]) / 2
    torso = np.linalg.norm(shm - hpm, axis=1) / T
    ts["torso_ratio"] = torso
    f["X6_torso_ratio_at_tc"] = _nanmed(torso[around])
    f["X6_torso_ratio_min"] = _nanmin(torso[sh])

    # X7 shoulder tilt vs stance; + = front (left) shoulder higher, T
    tilt = (K[:, RSH, 1] - K[:, LSH, 1]) / T
    tilt = tilt - _nanmed(tilt[st])
    ts["shoulder_tilt_T"] = tilt
    f["X7_shoulder_tilt_at_tc_T"] = _nanmed(tilt[around])
    f["X7_shoulder_tilt_max_T"] = _nanmax(tilt[sh])
    f["X7_shoulder_tilt_min_T"] = _nanmin(tilt[sh])

    # X8 front elbow
    el_h = (K[:, LSH, 1] - K[:, LEL, 1]) / T            # + = elbow above shoulder
    el_ang = _angle_deg(K[:, LSH], K[:, LEL], K[:, LWR])
    ts["front_elbow_height_T"], ts["front_elbow_angle_deg"] = el_h, el_ang
    f["X8_front_elbow_height_max_T"] = _nanmax(el_h[sh])
    f["X8_front_elbow_angle_at_tc_deg"] = _nanmed(el_ang[around])

    # X9 head direction
    ear_mid = (K[:, LEAR] + K[:, REAR]) / 2
    yaw = (K[:, NOSE, 0] - ear_mid[:, 0]) / T
    yaw = yaw - _nanmed(yaw[st])
    eye_tilt = (K[:, REYE, 1] - K[:, LEYE, 1]) / T   # + = front (left) eye higher
    side = -(K[:, NOSE, 0] - _nanmed(K[st, NOSE, 0])) / T  # + = toward off
    ts["head_yaw_T"], ts["head_sideways_T"] = yaw, side
    f["X9_head_yaw_at_tc_T"] = _nanmed(yaw[around])
    f["X9_eye_tilt_at_tc_T"] = _nanmed(eye_tilt[around]) - _nanmed(eye_tilt[st])
    f["X9_head_sideways_at_tc_T"] = _nanmed(side[around])
    f["X9_head_sideways_max_abs_T"] = _nanmax(np.abs(side[sh]))

    # X10 order of events inside the window
    feet = np.nanmean(K[:, [LANK, RANK, L_HEEL, R_HEEL, L_BIGTOE, R_BIGTOE]], axis=1)
    fv = np.r_[np.nan, np.linalg.norm(np.diff(feet, axis=0), axis=1)]
    hv_ = np.r_[np.nan, np.linalg.norm(np.diff(hands, axis=0), axis=1)]
    hip_y = hpm[:, 1]
    idx = np.arange(sh.start, sh.stop)
    def t_arg(x, fn):
        w = x[idx]
        return float(t[idx[fn(w)]]) if np.any(~np.isnan(w)) else np.nan
    t_feet = t_arg(fv, np.nanargmax)
    t_hands = t_arg(hv_, np.nanargmax)
    t_low = t_arg(hip_y, np.nanargmax)
    f["X10_t_fastest_feet_s"], f["X10_t_fastest_hands_s"], f["X10_t_lowest_hips_s"] = t_feet, t_hands, t_low
    f["X10_hands_after_feet_s"] = t_hands - t_feet
    f["X10_lowest_hips_after_hands_s"] = t_low - t_hands
    ts["feet_speed_px"], ts["hands_speed_px"] = fv, hv_
    return f, ts


def plot_extra(path, clip, t, ts, f, tc, w0, w1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [
        ("X1 grip-line angle (0 = vertical bat handle, 90 = horizontal)", [("grip_angle_deg", "grip angle, deg")]),
        ("X2 hands: speed (px/frame); top/bottom of downswing marked", [("hands_speed_px", "hands speed")]),
        ("X3 toe direction (+ = toward off), deg", [("front_toe_angle_deg", "front foot"), ("back_toe_angle_deg", "back foot")]),
        ("X4 heel lift vs stance (+ = heel up), T", [("front_heel_lift_T", "front heel"), ("back_heel_lift_T", "back heel")]),
        ("X5 apparent body size vs stance (%)  + = nearer camera", [("apparent_size_pct", "size change")]),
        ("X6 torso length vs stance (< 1 = leaning toward camera)", [("torso_ratio", "torso ratio")]),
        ("X7 shoulder tilt vs stance (+ = front shoulder up), T", [("shoulder_tilt_T", "tilt")]),
        ("X8 front elbow height vs shoulder (+ = above), T", [("front_elbow_height_T", "front elbow")]),
        ("X9 head: yaw and sideways (+ = toward off), T", [("head_yaw_T", "yaw"), ("head_sideways_T", "sideways")]),
        ("X10 feet vs hands speed (px/frame)", [("feet_speed_px", "feet"), ("hands_speed_px", "hands")]),
    ]
    fig, ax = plt.subplots(len(panels), 1, figsize=(10, 2.1 * len(panels)), sharex=True)
    for a, (title, series) in zip(ax, panels):
        a.axvspan(1.0, 1.8, color="0.9")
        a.axvspan(t[w0], t[w1], color="#fde8c8")
        a.axvline(t[tc], color="#d62728", lw=1.2)
        for key, lab in series:
            a.plot(t, ts[key], lw=1.2, label=lab)
        a.set_title(title, fontsize=9)
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="upper left")
    for key, col in (("X2_t_hands_top_s", "#9467bd"), ("X2_t_hands_bottom_s", "#8c564b")):
        if not np.isnan(f.get(key, np.nan)):
            ax[1].axvline(f[key], color=col, ls="--", lw=1)
    ax[0].axhline(45, color="0.5", ls=":", lw=1)
    for key in ("X10_t_fastest_feet_s", "X10_t_fastest_hands_s", "X10_t_lowest_hips_s"):
        if not np.isnan(f.get(key, np.nan)):
            ax[-1].axvline(f[key], color="0.3", ls=":", lw=1)
    fig.suptitle(f"{clip}: extra features (grey = stance, orange = action window, red = t_c)", fontsize=10)
    ax[-1].set_xlim(0.8, 5.0)
    ax[-1].set_xlabel("time in clip (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

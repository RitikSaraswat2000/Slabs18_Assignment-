"""Movement-signature images: the batter's point trajectories over the WHOLE clip.

For every clip (RTMW-x keypoints, cleaned exactly as in src.metrics):
  1. hands path RELATIVE TO THE HIPS (bat-swing shape, whole-body drift removed)
  2. front and back foot paths vs their stance position
  3. head path vs its stance position
  4. hip-centre path vs its stance position (whole-body travel)
  5. hands vs hips over time (sideways and height), with the action window
All in torso lengths (T). Image orientation is kept: left = OFF side, right = LEG side
(right-handed batter), up = up. Colour = time 1.0 -> 5.0 s; dots every 0.5 s.

No classification and no comparison between clips happens here.

Output: outputs/trajectories/<clip>.png and outputs/trajectories/all_hands.png (grid)
Usage:  python -m src.trajectories
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from src.features_extra import HAND_CORE, LHAND0, RHAND0, L_HEEL, R_HEEL
from src.metrics import (LANK, LHIP, LSH, NOSE, RANK, RHIP, RSH, STANCE, clean_all_points,
                         clean_keypoints, mid, win)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "pose_rtmw_full"
METRICS = ROOT / "outputs" / "metrics_rtmw" / "metrics.csv"
OUT = ROOT / "outputs" / "trajectories"
T0, T1 = 1.0, 5.0


def load(clip):
    d = np.load(CACHE / f"{clip}.npz")
    kps, _, _ = clean_keypoints(d)
    K = clean_all_points(d)
    K[:, :17] = kps
    fps = float(d["fps"])
    t = np.arange(len(K)) / fps
    st = win(t, *STANCE)
    hip = mid(K, LHIP, RHIP)
    T = float(np.nanmedian(np.linalg.norm(mid(K, LSH, RSH)[st] - hip[st], axis=1)))
    hL = np.nanmean(K[:, [LHAND0 + i for i in HAND_CORE]], axis=1)
    hR = np.nanmean(K[:, [RHAND0 + i for i in HAND_CORE]], axis=1)
    hands = (hL + hR) / 2
    def rel_stance(p):
        return (p - np.nanmedian(p[st], axis=0)) / T
    tr = {
        "hands_vs_hips": (hands - hip) / T,
        "front_foot": rel_stance((K[:, LANK] + K[:, L_HEEL]) / 2),
        "back_foot": rel_stance((K[:, RANK] + K[:, R_HEEL]) / 2),
        "head": rel_stance(K[:, NOSE]),
        "hips": rel_stance(hip),
    }
    for k in tr:
        tr[k] = tr[k] * np.array([1, -1])   # flip y so + = up (x stays: + = leg, - = off)
    return t, tr


def colored_path(ax, xy, t, cmap="viridis"):
    m = (t >= T0) & (t <= T1) & ~np.isnan(xy[:, 0])
    p, tt = xy[m], t[m]
    if len(p) < 2:
        return None
    seg = np.stack([p[:-1], p[1:]], axis=1)
    lc = LineCollection(seg, cmap=cmap, norm=plt.Normalize(T0, T1), lw=2)
    lc.set_array(tt[:-1])
    ax.add_collection(lc)
    for s in np.arange(T0, T1 + 1e-6, 0.5):
        i = int(np.argmin(np.abs(tt - s)))
        ax.plot(*p[i], "o", ms=4, color=plt.get_cmap(cmap)((s - T0) / (T1 - T0)), mec="k", mew=0.5)
        ax.annotate(f"{s:.1f}", p[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    return lc


def clip_figure(clip, t, tr, row):
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.4, 1])
    titles = [("hands_vs_hips", "hands relative to hips (bat-swing shape)"),
              ("front_foot", "front foot vs stance"), ("back_foot", "back foot vs stance"),
              ("head", "head vs stance")]
    lc = None
    for j, (k, title) in enumerate(titles):
        ax = fig.add_subplot(gs[0, j])
        lc = colored_path(ax, tr[k], t) or lc
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("<- off      x (T)      leg ->", fontsize=7)
        ax.set_ylabel("height (T), + up", fontsize=7)
        if k == "hands_vs_hips":
            ax.plot(0, 0, "k+", ms=10)
            ax.annotate("hips", (0, 0), fontsize=7, xytext=(4, -8), textcoords="offset points")
    ax = fig.add_subplot(gs[1, :])
    h = tr["hands_vs_hips"]
    ax.plot(t, h[:, 0], label="hands sideways vs hips (+ = leg, - = off)")
    ax.plot(t, h[:, 1], label="hands height vs hips (+ = up)")
    ax.plot(t, tr["hips"][:, 1], label="hips height vs stance (- = lower)", lw=1)
    ax.axvspan(*STANCE, color="0.9", label="stance")
    if row is not None:
        ax.axvspan(row["t_window_start_s"], row["t_window_end_s"], color="#fde8c8", label="action window (metrics)")
        ax.axvline(row["t_contact_s"], color="#d62728", lw=1, label="t_c (metrics)")
    ax.set_xlim(T0, T1)
    ax.set_xlabel("time in clip (s)")
    ax.set_ylabel("T")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", ncol=3)
    if lc is not None:
        fig.colorbar(lc, ax=fig.axes[:4], shrink=0.6, label="time (s)")
    fig.suptitle(f"{clip}: movement signature, {T0:.0f}-{T1:.0f} s (left = off side, right = leg side)", fontsize=11)
    fig.savefig(OUT / f"{clip}.png", dpi=105, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(METRICS).set_index("clip") if METRICS.exists() else None
    clips = sorted(p.stem for p in CACHE.glob("*.npz"))
    grid, axs = plt.subplots(3, 5, figsize=(18, 11))
    for c, ax in zip(clips, axs.ravel()):
        t, tr = load(c)
        clip_figure(c, t, tr, rows.loc[c] if rows is not None and c in rows.index else None)
        colored_path(ax, tr["hands_vs_hips"], t)
        ax.plot(0, 0, "k+", ms=8)
        ax.set_title(c, fontsize=10)
        print(c, flush=True)
    grid.suptitle("hands relative to hips, 1-5 s (left = off, right = leg; colour = time)", fontsize=12)
    grid.tight_layout()
    grid.savefig(OUT / "all_hands.png", dpi=90)
    plt.close(grid)


if __name__ == "__main__":
    main()

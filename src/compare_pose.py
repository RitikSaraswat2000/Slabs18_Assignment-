"""Compare the current pose model (RTMPose-x, COCO-17) with RTMW-x (whole-body, 133 points).

Both models get the SAME batter box per frame (from cache/pose/<clip>.npz), so only the
pose model differs. Frames 1.0-3.6 s of every clip are run with RTMW-x.

No labels and no thresholds are involved; everything here is label-free:
  stance_jitter   median frame-to-frame movement of a joint while the batter stands still
                  (1.0-1.8 s), in torso lengths per frame. Lower = steadier.
  limb_cv         coefficient of variation of thigh, shin, upper-arm and forearm length over
                  1.0-3.6 s. Real limbs don't change length; big swings mean wrong points.
                  (2D lengths do change a little with turning, equally for both models.)
  Scores are NOT compared: RTMW's are on a different scale (not 0-1), so no score filter
  is applied to either model here.
  ankle_swaps / wrist_swaps   left/right label flips, same test as src.metrics
  wrist_body_vs_hand (RTMW only)  distance between RTMW's body wrist and its hand-model
                  wrist, in T. Small = the two parts of the model agree.

Output: cache/pose_rtmw/<clip>.npz            RTMW keypoints for 1.0-3.6 s
        outputs/pose_compare/summary.csv       the numbers above, per clip and model
        outputs/pose_compare/<clip>.jpg        side-by-side batter close-ups at 2.4-3.4 s
                                               (left: current, right: RTMW-x)
Usage:  python -m src.compare_pose [--clips shot_01 ...] [--sheets-only]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rtmlib import RTMPose, Wholebody

from src.metrics import detect_ankle_swaps

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "pose"
CACHE_W = ROOT / "cache" / "pose_rtmw"
OUT = ROOT / "outputs" / "pose_compare"

RANGE = (1.0, 3.6)
STANCE = (1.0, 1.8)
SHEET_TIMES = [2.4, 2.6, 2.8, 3.0, 3.2, 3.4]

LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LANK, RANK = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
BODY_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
              (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
FEET_EDGES = [(15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)]
HAND_L, HAND_R = 91, 112  # first point of each hand = wrist
HAND_EDGES = [(0, 4), (0, 8), (0, 12), (0, 16), (0, 20)]  # wrist to each fingertip
LIMBS = {"L_thigh": (LHIP, LKN), "R_thigh": (RHIP, RKN), "L_shin": (LKN, LANK), "R_shin": (RKN, RANK),
         "L_upperarm": (LSH, LEL), "R_upperarm": (RSH, REL), "L_forearm": (LEL, LWR), "R_forearm": (REL, RWR)}


def rtmw_model() -> RTMPose:
    m = Wholebody.MODE["performance"]
    return RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu")


def run_rtmw(clip: str, pose: RTMPose) -> None:
    d = np.load(CACHE / f"{clip}.npz")
    fps, bbox, found = float(d["fps"]), d["bbox"], d["found"]
    f0, f1 = int(round(RANGE[0] * fps)), min(int(round(RANGE[1] * fps)), len(bbox) - 1)
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    n = f1 - f0 + 1
    kps, scs = np.full((n, 133, 2), np.nan), np.zeros((n, 133))
    t0 = time.time()
    for j in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        f = f0 + j
        if found[f]:
            k, s = pose(frame, bboxes=[bbox[f].tolist()])
            kps[j], scs[j] = k[0], s[0]
    cap.release()
    CACHE_W.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_W / f"{clip}.npz", keypoints=kps, scores=scs, frame0=f0, fps=fps,
                        seconds=round(time.time() - t0, 1))
    print(f"{clip}: RTMW-x {n} frames in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ label-free checks
def stats(kps17: np.ndarray, sc17: np.ndarray, t: np.ndarray, name: str) -> dict:
    k = kps17.copy()
    # no score filtering: the two models' scores are on different scales (RTMW's are not 0-1)
    shm, hpm = (k[:, LSH] + k[:, RSH]) / 2, (k[:, LHIP] + k[:, RHIP]) / 2
    st = (t >= STANCE[0]) & (t <= STANCE[1])
    T = float(np.nanmedian(np.linalg.norm(shm[st] - hpm[st], axis=1)))
    out = {"model": name, "T_px": round(T, 1)}
    for nm, idx in (("wrists", [LWR, RWR]), ("ankles", [LANK, RANK]), ("knees", [LKN, RKN]), ("hips", [LHIP, RHIP])):
        step = np.linalg.norm(np.diff(k[st][:, idx], axis=0), axis=2) / T
        out[f"jitter_{nm}_T"] = round(float(np.nanmedian(step)), 4)
    cvs = []
    for nm, (a, b) in LIMBS.items():
        L = np.linalg.norm(k[:, a] - k[:, b], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    out["limb_cv_mean"] = round(float(np.nanmean(cvs)), 3)
    out["limb_cv_worst"] = round(float(np.nanmax(cvs)), 3)
    sw_a = detect_ankle_swaps(k, T)
    kw = k.copy(); kw[:, [LANK, RANK]] = k[:, [LWR, RWR]]
    sw_w = detect_ankle_swaps(kw, T)
    out["ankle_swap_frames"] = int(sw_a.sum())
    out["wrist_swap_frames"] = int(sw_w.sum())
    out["mean_score_body17_own_scale"] = round(float(sc17.mean()), 3)
    out["missing_frac"] = round(float(np.isnan(k[..., 0]).mean()), 3)
    return out, T


def compare(clip: str) -> list[dict]:
    d = np.load(CACHE / f"{clip}.npz")
    w = np.load(CACHE_W / f"{clip}.npz")
    f0, n = int(w["frame0"]), len(w["keypoints"])
    fps = float(w["fps"])
    t = (f0 + np.arange(n)) / fps
    cur_k, cur_s = d["keypoints"][f0:f0 + n].astype(float), d["scores"][f0:f0 + n]
    wk, ws = w["keypoints"], w["scores"]
    a, T = stats(cur_k, cur_s, t, "rtmpose_x_current")
    b, _ = stats(wk[:, :17], ws[:, :17], t, "rtmw_x")
    dist = [np.linalg.norm(wk[:, LWR] - wk[:, HAND_L], axis=1), np.linalg.norm(wk[:, RWR] - wk[:, HAND_R], axis=1)]
    b["wrist_body_vs_hand_T"] = round(float(np.nanmedian(np.r_[dist[0], dist[1]]) / T), 3)
    b["mean_score_hands"] = round(float(ws[:, 91:133].mean()), 3)
    b["mean_score_feet"] = round(float(ws[:, 17:23].mean()), 3)
    a["clip"] = b["clip"] = clip
    return [a, b]


# ------------------------------------------------------------------ visual sheet
def draw(img, k, s, scale, ox, oy, edges, color, thr=0.3, r=3):
    P = lambda i: (int((k[i, 0] - ox) * scale), int((k[i, 1] - oy) * scale))
    for a, b in edges:
        if s[a] >= thr and s[b] >= thr and not np.isnan(k[[a, b]]).any():
            cv2.line(img, P(a), P(b), color, 2, cv2.LINE_AA)
    for i in {i for e in edges for i in e}:
        if s[i] >= thr and not np.isnan(k[i]).any():
            cv2.circle(img, P(i), r, color, -1, cv2.LINE_AA)


def sheet(clip: str) -> None:
    d = np.load(CACHE / f"{clip}.npz")
    w = np.load(CACHE_W / f"{clip}.npz")
    f0, fps = int(w["frame0"]), float(w["fps"])
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    cols = []
    for tt in SHEET_TIMES:
        f = int(round(tt * fps))
        j = f - f0
        if j < 0 or j >= len(w["keypoints"]) or not d["found"][f]:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        x0, y0, x1, y1 = d["bbox"][f]
        cx, h = (x0 + x1) / 2, y1 - y0
        ox, oy = int(cx - 0.6 * h), int(y0 - 0.25 * h)
        ex, ey = int(cx + 0.6 * h), int(y1 + 0.08 * h)
        crop = frame[max(oy, 0):ey, max(ox, 0):ex]
        ox, oy = max(ox, 0), max(oy, 0)
        scale = 420 / crop.shape[0]
        base = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        left, right = base.copy(), base.copy()
        draw(left, d["keypoints"][f].astype(float), d["scores"][f], scale, ox, oy, BODY_EDGES, (0, 255, 0))
        kw, sw = w["keypoints"][j], w["scores"][j]
        draw(right, kw, sw, scale, ox, oy, BODY_EDGES, (0, 255, 0))
        draw(right, kw, sw, scale, ox, oy, FEET_EDGES, (255, 160, 0), r=2)
        for h0 in (HAND_L, HAND_R):
            draw(right, kw[h0:h0 + 21], sw[h0:h0 + 21], scale, ox, oy, HAND_EDGES, (0, 200, 255), r=2)
        cv2.putText(right, "blue=feet orange=hands", (6, 410), 0, 0.45, (255, 255, 255), 1)
        for im, lab in ((left, "current"), (right, "RTMW-x")):
            cv2.putText(im, f"{tt:.1f}s {lab}", (6, 20), 0, 0.55, (0, 255, 255), 2)
        cols.append(np.vstack([left, right]))
    cap.release()
    if cols:
        hmax = max(c.shape[0] for c in cols)
        cols = [cv2.copyMakeBorder(c, 0, hmax - c.shape[0], 0, 4, cv2.BORDER_CONSTANT) for c in cols]
        OUT.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / f"{clip}.jpg"), np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--sheets-only", action="store_true")
    args = ap.parse_args()
    clips = args.clips or sorted(p.stem for p in CACHE.glob("*.npz"))
    if not args.sheets_only:
        pose = rtmw_model()
        for c in clips:
            run_rtmw(c, pose)
    rows = []
    for c in clips:
        sheet(c)
        rows += compare(c)
    df = pd.DataFrame(rows)
    df = df[["clip", "model"] + [x for x in df.columns if x not in ("clip", "model")]]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "summary.csv", index=False)
    print(df.groupby("model").mean(numeric_only=True).T.round(4).to_string())


if __name__ == "__main__":
    main()

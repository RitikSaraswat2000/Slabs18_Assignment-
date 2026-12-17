"""Run 2D pose on the batter in every clip (CPU only).

Per frame:
  1. Cut the setup's crop box out of the frame (calib/setup_<S>.yaml).
  2. Detect people in the crop (YOLOX, rtmlib).
  3. Choose the batter among the detections (rules below).
  4. Run RTMPose (COCO-17 keypoints) on the chosen person only, on the full frame.

Batter selection (pipeline mechanics only, no shot information):
  - Reference point = image position of the ground point 1 m in front of the
    batter's middle stump (from the calibration homography).
  - A candidate is rejected if its box is not person-sized for that distance
    (height outside 70..350 px), or its feet (box bottom) are more than 80 px below
    the reference, i.e. much closer to the camera (the bowler, whose box is cut off
    by the bottom of the crop).
  - Track: prefer the candidate nearest the batter's previous position (if seen in
    the last 15 frames and within 120 px); otherwise nearest the reference point.

Outputs:
  cache/pose/<clip>.npz      keypoints (T,17,2) full-frame px, scores (T,17),
                             found (T,), bbox (T,4), n_candidates (T,)
  outputs/pose/<clip>_overlay.mp4   crop, 2x, skeleton (green ok / red score < 0.3)
  outputs/pose/qc_summary.csv       per-clip quality summary

Usage:
  python -m src.extract_pose                    all clips, mixed models (default:
                                                YOLOX-m detector + RTMPose-x 384x288)
  python -m src.extract_pose --clips shot_01    some clips
  python -m src.extract_pose --mode performance bigger detector (YOLOX-x), slower
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from rtmlib import YOLOX, RTMPose
from rtmlib.tools.solution.body import Body

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "pose"
OUT = ROOT / "outputs" / "pose"

KPT_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
             "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
             "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
            (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (0, 1), (0, 2), (1, 3), (2, 4)]
LOW_SCORE = 0.3

# Selection constants (pixels, full frame)
MIN_H, MAX_H = 70, 350
FEET_BELOW_REF_MAX = 80
TRACK_MAX_JUMP = 120
TRACK_MEMORY = 15


def load_setups():
    cfg = yaml.safe_load((ROOT / "config" / "setups.yaml").read_text())
    clip_to_setup = {c: s for s, info in cfg["setups"].items() for c in info["clips"]}
    return cfg, clip_to_setup


def setup_geometry(setup: str) -> tuple[list[int], np.ndarray]:
    cal = yaml.safe_load((ROOT / "calib" / f"setup_{setup}.yaml").read_text())
    H = np.array(json.loads((ROOT / "calib" / f"setup_{setup}_H.json").read_text())["H_image_to_ground"])
    ref = cv2.perspectiveTransform(np.float64([[[0.0, 1.0]]]), np.linalg.inv(H)).reshape(2)
    return cal["crop_box"], ref


def choose_batter(boxes: np.ndarray, ref: np.ndarray, prev: np.ndarray | None) -> int | None:
    best, best_cost = None, np.inf
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        h = y1 - y0
        if not (MIN_H <= h <= MAX_H):
            continue
        if y1 > ref[1] + FEET_BELOW_REF_MAX:
            continue
        foot = np.array([(x0 + x1) / 2, y1])
        if prev is not None:
            d = np.linalg.norm(foot - prev)
            if d > TRACK_MAX_JUMP:
                continue
        else:
            d = np.linalg.norm(foot - ref)
        if d < best_cost:
            best, best_cost = i, d
    if best is None and prev is not None:  # lost track: fall back to the reference point
        return choose_batter(boxes, ref, None)
    return best


def draw(frame, crop, kps, sc, box, cands, t, found, release_s):
    x0, y0, x1, y1 = crop
    vis = frame[y0:y1, x0:x1].copy()
    vis = cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    off = np.array([x0, y0])
    for b in cands:
        p = ((np.array(b).reshape(2, 2) - off) * 2).astype(int)
        cv2.rectangle(vis, tuple(p[0]), tuple(p[1]), (160, 160, 160), 1)
    if found:
        p = ((np.array(box).reshape(2, 2) - off) * 2).astype(int)
        cv2.rectangle(vis, tuple(p[0]), tuple(p[1]), (0, 255, 0), 1)
        pts = ((kps - off) * 2).astype(int)
        for a, b in SKELETON:
            ok = sc[a] >= LOW_SCORE and sc[b] >= LOW_SCORE
            cv2.line(vis, tuple(pts[a]), tuple(pts[b]), (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
        for k, q in enumerate(pts):
            cv2.circle(vis, tuple(q), 3, (0, 255, 0) if sc[k] >= LOW_SCORE else (0, 0, 255), -1, cv2.LINE_AA)
    label = f"t={t:4.2f}s"
    if abs(t - release_s) < 0.1:
        label += "  RELEASE"
    if not found:
        label += "  NO BATTER"
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    return vis


def to_h264(path: Path) -> None:
    """Re-encode an OpenCV mp4v video as H.264 so VS Code / QuickTime can play it."""
    tmp = path.with_name("tmp_" + path.name)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(tmp)])
    if r.returncode == 0:
        tmp.replace(path)


def process_clip(clip: str, setup: str, det: YOLOX, pose: RTMPose, release_s: float) -> dict:
    crop, ref = setup_geometry(setup)
    x0, y0, x1, y1 = crop
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    kps = np.full((n, 17, 2), np.nan)
    scs = np.zeros((n, 17))
    found = np.zeros(n, bool)
    bbox = np.full((n, 4), np.nan)
    ncand = np.zeros(n, int)

    OUT.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT / f"{clip}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, ((x1 - x0) * 2, (y1 - y0) * 2))
    prev, last_seen = None, -10**9
    t0 = time.time()
    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            n = f
            break
        boxes = det(frame[y0:y1, x0:x1])
        boxes = np.array(boxes, float).reshape(-1, 4) + [x0, y0, x0, y0]
        ncand[f] = len(boxes)
        use_prev = prev if (f - last_seen) <= TRACK_MEMORY else None
        i = choose_batter(boxes, ref, use_prev) if len(boxes) else None
        if i is not None:
            k, s = pose(frame, bboxes=[boxes[i].tolist()])
            kps[f], scs[f], found[f], bbox[f] = k[0], s[0], True, boxes[i]
            prev = np.array([(boxes[i][0] + boxes[i][2]) / 2, boxes[i][3]])
            last_seen = f
        writer.write(draw(frame, crop, kps[f], scs[f], bbox[f], boxes.tolist(), f / fps, found[f], release_s))
    cap.release()
    writer.release()
    to_h264(OUT / f"{clip}_overlay.mp4")

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{clip}.npz", keypoints=kps[:n], scores=scs[:n], found=found[:n],
                        bbox=bbox[:n], n_candidates=ncand[:n], fps=fps, setup=setup,
                        kpt_names=np.array(KPT_NAMES), seconds=round(time.time() - t0, 1))
    return qc_row(CACHE / f"{clip}.npz")


def qc_row(npz_path: Path) -> dict:
    """Quality summary for one clip, computed from its saved keypoint file."""
    d = np.load(npz_path)
    found, scs, ncand = d["found"], d["scores"], d["n_candidates"]
    fs = scs[found]
    return {
        "clip": npz_path.stem, "setup": str(d["setup"]), "frames": int(len(found)),
        "batter_found_pct": round(100 * float(found.mean()), 1),
        "mean_kpt_score": round(float(fs.mean()), 3) if len(fs) else 0.0,
        "pct_frames_mean_score_below_0.3": round(100 * float((fs.mean(1) < LOW_SCORE).mean()), 1) if len(fs) else 100.0,
        "wrist_mean_score": round(float(fs[:, [9, 10]].mean()), 3) if len(fs) else 0.0,
        "ankle_mean_score": round(float(fs[:, [15, 16]].mean()), 3) if len(fs) else 0.0,
        "max_candidates": int(ncand.max()),
        "seconds": float(d["seconds"]) if "seconds" in d.files else "",
    }


def write_qc_summary() -> None:
    """Rebuild qc_summary.csv from every keypoint file in cache/pose/."""
    rows = [qc_row(p) for p in sorted(CACHE.glob("*.npz"))]
    if not rows:
        return
    with (OUT / "qc_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--mode", default="mixed", choices=["mixed", "performance", "balanced", "lightweight"])
    args = ap.parse_args()

    cfg, clip_to_setup = load_setups()
    clips = args.clips or sorted(clip_to_setup)
    # mixed = balanced detector (YOLOX-m, only finds the box) + performance pose (RTMPose-x 384x288)
    det_m = Body.MODE["balanced" if args.mode == "mixed" else args.mode]
    pose_m = Body.MODE["performance" if args.mode == "mixed" else args.mode]
    det = YOLOX(det_m["det"], model_input_size=det_m["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(pose_m["pose"], model_input_size=pose_m["pose_input_size"], backend="onnxruntime", device="cpu")

    for c in clips:
        r = process_clip(c, clip_to_setup[c], det, pose, cfg["video"]["release_s"])
        print(r, flush=True)
        write_qc_summary()  # after every clip, so an interrupted run keeps its table


if __name__ == "__main__":
    main()

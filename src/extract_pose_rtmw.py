"""Re-run pose with RTMW-x (whole-body, 133 points) on every frame, reusing the batter
boxes already chosen by src.extract_pose (cache/pose/<clip>.npz). Only the pose model changes.

RTMW-x point layout (COCO-WholeBody):
  0-16    body, same order as COCO-17 (so src.metrics works unchanged on [:17])
  17-22   feet: L big toe, L small toe, L heel, R big toe, R small toe, R heel
  23-90   face (68)
  91-111  left hand (21, 91 = hand-model wrist)
  112-132 right hand (21, 112 = hand-model wrist)
RTMW scores are NOT on a 0-1 scale (typical values 1-8), unlike RTMPose's.

Outputs:
  cache/pose_rtmw_full/<clip>.npz         keypoints (T,133,2), scores (T,133), plus the
                                          same found / bbox / fps / setup fields as before
  outputs/pose_rtmw/<clip>_overlay.mp4    crop at 2x: body green, feet blue, hands orange
Usage:  python -m src.extract_pose_rtmw [--clips shot_01 ...]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from rtmlib import RTMPose, Wholebody

from src.extract_pose import to_h264

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cache" / "pose"
CACHE = ROOT / "cache" / "pose_rtmw_full"
OUT = ROOT / "outputs" / "pose_rtmw"

BODY = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
        (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (0, 1), (0, 2), (1, 3), (2, 4)]
FEET = [(15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)]
HAND = [(0, 4), (0, 8), (0, 12), (0, 16), (0, 20)]
DRAW_THR = 1.0  # display only: hide points the model is very unsure of (RTMW scale)


def draw(frame, crop, k, s, box, t):
    x0, y0, x1, y1 = crop
    vis = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    off = np.array([x0, y0])
    P = lambda i: tuple(((k[i] - off) * 2).astype(int))
    def edges(E, base, col, r):
        for a, b in E:
            a, b = a + base, b + base
            if s[a] >= DRAW_THR and s[b] >= DRAW_THR:
                cv2.line(vis, P(a), P(b), col, 2, cv2.LINE_AA)
        for i in {i + base for e in E for i in e}:
            if s[i] >= DRAW_THR:
                cv2.circle(vis, P(i), r, col, -1, cv2.LINE_AA)
    if box is not None:
        p = ((np.array(box).reshape(2, 2) - off) * 2).astype(int)
        cv2.rectangle(vis, tuple(p[0]), tuple(p[1]), (0, 255, 0), 1)
        edges(BODY, 0, (0, 255, 0), 3)
        edges(FEET, 0, (255, 160, 0), 2)
        edges(HAND, 91, (0, 200, 255), 2)
        edges(HAND, 112, (0, 200, 255), 2)
    label = f"t={t:4.2f}s RTMW-x" + ("" if box is not None else "  NO BATTER")
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    return vis


def process(clip: str, pose: RTMPose) -> None:
    d = np.load(SRC / f"{clip}.npz")
    setup = str(d["setup"])
    crop = yaml.safe_load((ROOT / "calib" / f"setup_{setup}.yaml").read_text())["crop_box"]
    found, bbox = d["found"], d["bbox"]
    n = len(found)
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    kps, scs = np.full((n, 133, 2), np.nan), np.zeros((n, 133))
    OUT.mkdir(parents=True, exist_ok=True)
    vid = OUT / f"{clip}_overlay.mp4"
    x0, y0, x1, y1 = crop
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, ((x1 - x0) * 2, (y1 - y0) * 2))
    t0 = time.time()
    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        box = None
        if found[f]:
            box = bbox[f].tolist()
            k, s = pose(frame, bboxes=[box])
            kps[f], scs[f] = k[0], s[0]
        wr.write(draw(frame, crop, kps[f], scs[f], box, f / fps))
    cap.release()
    wr.release()
    to_h264(vid)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{clip}.npz", keypoints=kps, scores=scs, found=found, bbox=bbox,
                        n_candidates=d["n_candidates"], fps=fps, setup=setup, model="rtmw-x-l 384x288",
                        seconds=round(time.time() - t0, 1))
    print(f"{clip}: {n} frames in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    m = Wholebody.MODE["performance"]
    pose = RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu")
    for c in args.clips or sorted(p.stem for p in SRC.glob("*.npz")):
        process(c, pose)


if __name__ == "__main__":
    main()

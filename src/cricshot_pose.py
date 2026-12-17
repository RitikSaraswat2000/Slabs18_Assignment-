"""Pose for the extra CricShot10k training clips (100 per class, sampled with seed 0).

Same extraction as src/public_pose.py (every 2nd frame, YOLOX + RTMW-x, IoU tracking, stop at
camera pans / batter lost), with one change to the FIRST lock-on: CricShot10k clips start at the
bowler's release with the camera already closer, so the batter's feet can be lower in the frame
than in the public set. We take, among people near the image centre, the one nearest the camera
(lowest box bottom) whose feet are in the upper 60 % of the frame: the keeper and slips stand
behind the batter; the bowler and non-striker are lower in the frame.

Input : data/cricshot10k/clips/<class>/*.avi   (class names already in the public 10-class set)
Output: cache/cricshot_pose/<class>/<clip>.npz  (same fields as cache/public_pose)

    python -m src.cricshot_pose [--limit N] [--sheet]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose, Body, Wholebody

import src.public_pose as pp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cricshot10k" / "clips"
CACHE = ROOT / "cache" / "cricshot_pose"


def pick_last(boxes, W, H):
    """Lock-on on the LAST frame: by then the camera has zoomed toward the batter, who is the
    tallest person near the centre (the keeper behind is smaller); the bowler is out of shot by then.
    """
    if not len(boxes):
        return None
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    idx = np.where((np.abs(cx - W / 2) <= 0.2 * W) & (h >= 0.06 * H))[0]
    if not len(idx):
        return None
    big = idx[h[idx] >= 0.6 * h[idx].max()]    # a kneeling (sweeping) batter is shorter than the
    return int(big[np.argmax(boxes[big, 3])])   # standing keeper: of the big ones take the FRONT one


def process(path: Path, out: Path, det, pose) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) / 2
    frames, k = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % 2 == 0:
            frames.append(fr)
        k += 1
    cap.release()
    cuts, pan = pp.scene_events(frames)
    stop = min([pan] + [c for c in cuts if c > 0])      # one camera shot only
    frames = frames[:stop]
    n = len(frames)
    H, W = frames[0].shape[:2]
    kps, scs = np.full((n, 133, 2), np.nan), np.zeros((n, 133))
    found, bbox = np.zeros(n, bool), np.full((n, 4), np.nan)
    prev, lost = None, 0
    for i in range(n - 1, -1, -1):                      # backwards from the last frame
        boxes = np.array(det(frames[i]), float).reshape(-1, 4)
        j = pick_last(boxes, W, H) if prev is None else pp.choose(boxes, W, H, prev)
        if j is None:
            if prev is not None:
                lost += 1
                if lost >= 3:
                    break
            continue
        lost = 0
        kk, ss = pose(frames[i], bboxes=[boxes[j].tolist()])
        kps[i], scs[i], found[i], bbox[i] = kk[0], ss[0], True, boxes[j]
        prev = boxes[j]
    if found.any():                                     # keep from the first tracked frame on
        first = int(np.where(found)[0][0])
        kps, scs, found, bbox = kps[first:], scs[first:], found[first:], bbox[first:]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keypoints=kps, scores=scs, found=found, bbox=bbox, fps=fps, width=W, height=H,
                        source=str(path.relative_to(SRC)), cut_frame=stop, cuts=np.array(sorted(cuts), int))
    return n / fps


def sheet(path: Path, npz: Path, out: Path):
    d = np.load(npz)
    cap = cv2.VideoCapture(str(path))
    frames, k = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % 2 == 0:
            frames.append(fr)
        k += 1
    tiles = []
    stop = int(d["cut_frame"])
    off = stop - len(d["found"])
    for i in np.linspace(0, len(frames) - 1, 6).astype(int):
        fr = frames[i].copy()
        j = i - off
        if 0 <= j < len(d["found"]) and d["found"][j]:
            b = d["bbox"][j].astype(int)
            cv2.rectangle(fr, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 3)
            for x, y in d["keypoints"][j][:17]:
                cv2.circle(fr, (int(x), int(y)), 3, (0, 255, 255), -1)
        tiles.append(cv2.resize(fr, (240, 145)))
    cv2.imwrite(str(out), np.hstack(tiles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="clips per class (0 = all)")
    ap.add_argument("--sheet", action="store_true", help="write a check picture per clip")
    args = ap.parse_args()
    bm, wm = Body.MODE["balanced"], Wholebody.MODE["performance"]
    det = YOLOX(bm["det"], model_input_size=bm["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(wm["pose"], model_input_size=wm["pose_input_size"], backend="onnxruntime", device="cpu")
    for cdir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        vids = sorted(cdir.glob("*.avi"))
        if args.limit:
            vids = vids[:args.limit]
        t0 = time.time()
        for v in vids:
            out = CACHE / cdir.name / (v.stem + ".npz")
            if not out.exists():
                try:
                    process(v, out, det, pose)
                except Exception as e:
                    print(f"  FAILED {v.name}: {e}", flush=True)
                    continue
            if args.sheet:
                (CACHE / "_check").mkdir(parents=True, exist_ok=True)
                sheet(v, out, CACHE / "_check" / f"{cdir.name}_{v.stem}.jpg")
        print(f"{cdir.name}: {len(vids)} clips, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

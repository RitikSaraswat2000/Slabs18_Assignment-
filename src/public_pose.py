"""Pose extraction for the PUBLIC training clips (rokmr/cricket-shot, Hugging Face, Apache-2.0
tag; derived from CricShot10 broadcast footage). Our 15 private clips are NOT touched here.

Per clip: YOLOX (balanced) on the full frame -> choose the batter -> RTMW-x (same model as
for our clips) on the chosen box. No pitch calibration exists for broadcast footage.

Broadcast clips start with the wide end-on view (batter small, top centre; bowler, umpire
and non-striker larger in the foreground), may zoom in on the batter, and then CUT or PAN
to the field to follow the ball. So (no shot information used):
  - every 2nd frame is used (25 -> 12.5 fps; trajectories are time-normalised later);
  - after a scene cut (colour-histogram correlation < 0.5) the batter is RE-ACQUIRED as the
    tallest person whose centre is within 25% of the width from the centre (broadcasts often
    cut to a closer camera on the batter just before the shot); if nobody qualifies, the
    segment ends;
  - the segment ends at the first camera pan (global image shift > 6% of the width per used
    frame... raised from 2% to 6% after the check: gentle broadcast drift during the run-up
    triggered 2%; phase correlation) or when the batter is lost for 3 used frames;
  - first frame: among people whose box centre is within 15% of the width from the centre
    and whose feet are in the upper 45% of the frame (far end), the TALLEST = batter (the
    keeper and slips behind are smaller, the bowler and umpire are lower in the frame);
  - then: the box overlapping the previous batter box most (IoU >= 0.2); otherwise lost.
(v1 picked the bowler in one clip, switched to the keeper in another and followed
fielders during pans; fixed after a visual check of 6 clips.)

Output: cache/public_pose/<split>/<class>/<clip>.npz  (keypoints (n,133,2), scores, found,
        bbox, fps, width, height)
Usage:  python -m src.public_pose --per-class 100 --splits train   (random subset, seed 0)
        python -m src.public_pose --splits val test                 (all clips)
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose, Body, Wholebody

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public"
CACHE = ROOT / "cache" / "public_pose"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_split_dirs() -> dict[str, Path]:
    out = {}
    for p in DATA.rglob("*"):
        if p.is_dir() and p.name in ("train", "val", "test") and any(p.iterdir()):
            out.setdefault(p.name, p)
    return out


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def reacquire(boxes: np.ndarray, W: int, H: int) -> int | None:
    if not len(boxes):
        return None
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    idx = np.where((np.abs(cx - W / 2) <= 0.25 * W) & (h >= 0.04 * H))[0]
    return int(idx[np.argmax(h[idx])]) if len(idx) else None


def choose(boxes: np.ndarray, W: int, H: int, prev: np.ndarray | None) -> int | None:
    if not len(boxes):
        return None
    if prev is not None:
        ious = np.array([_iou(b, prev) for b in boxes])
        j = int(np.argmax(ious))
        return j if ious[j] >= 0.2 else None
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    idx = np.where((np.abs(cx - W / 2) <= 0.15 * W) & (boxes[:, 3] <= 0.45 * H) & (h >= 0.04 * H))[0]
    if not len(idx):
        return None
    return int(idx[np.argmax(h[idx])])


def _small_gray(fr):
    return cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def scene_events(frames) -> tuple[set, int]:
    """(indices that start a new shot after a hard cut, first index of a camera pan)."""
    cuts, prev_h, prev_g = set(), None, None
    win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
    for i, fr in enumerate(frames):
        hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        g = _small_gray(fr)
        if prev_h is not None:
            if cv2.compareHist(prev_h, hist, cv2.HISTCMP_CORREL) < 0.5:
                cuts.add(i)
            else:
                (dx, dy), _ = cv2.phaseCorrelate(prev_g, g, win)
                if np.hypot(dx, dy) > 0.06 * 320:
                    return cuts, i
        prev_h, prev_g = hist, g
    return cuts, len(frames)


def process(path: Path, out: Path, det: YOLOX, pose: RTMPose) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    k = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % 2 == 0:          # every 2nd frame
            frames.append(fr)
        k += 1
    cap.release()
    fps = fps / 2
    if not frames:
        return 0.0
    cuts, cut = scene_events(frames)
    frames = frames[:cut]
    n = len(frames)
    if n < 10:
        np.savez_compressed(out, keypoints=np.full((n, 133, 2), np.nan), scores=np.zeros((n, 133)),
                            found=np.zeros(n, bool), bbox=np.full((n, 4), np.nan), fps=fps,
                            width=0, height=0, source=str(path.relative_to(DATA)), cut_frame=cut)
        return 0.0
    H, W = frames[0].shape[:2]
    kps, scs = np.full((n, 133, 2), np.nan), np.zeros((n, 133))
    found, bbox = np.zeros(n, bool), np.full((n, 4), np.nan)
    prev, lost = None, 0
    for i, fr in enumerate(frames):
        boxes = np.array(det(fr), float).reshape(-1, 4)
        if i in cuts and prev is not None:      # new camera: re-acquire the batter
            j = reacquire(boxes, W, H)
            if j is None:
                break
        else:
            j = choose(boxes, W, H, prev)
        if j is None:
            if prev is not None:
                lost += 1
                if lost >= 3:          # batter lost: end the segment here
                    break
            continue
        lost = 0
        k, s = pose(fr, bboxes=[boxes[j].tolist()])
        kps[i], scs[i], found[i], bbox[i] = k[0], s[0], True, boxes[j]
        prev = boxes[j]
    last = int(np.where(found)[0][-1]) + 1 if found.any() else 0
    kps, scs, found, bbox = kps[:last], scs[:last], found[:last], bbox[:last]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keypoints=kps, scores=scs, found=found, bbox=bbox, fps=fps,
                        width=W, height=H, source=str(path.relative_to(DATA)), cut_frame=cut,
                        cuts=np.array(sorted(cuts), int))
    return n / fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--per-class", type=int, default=0, help="random subset per class (0 = all)")
    args = ap.parse_args()
    dirs = find_split_dirs()
    bm, wm = Body.MODE["balanced"], Wholebody.MODE["performance"]
    det = YOLOX(bm["det"], model_input_size=bm["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(wm["pose"], model_input_size=wm["pose_input_size"], backend="onnxruntime", device="cpu")
    rng = random.Random(0)
    for split in args.splits:
        if split not in dirs:
            print(f"split {split} not found", flush=True)
            continue
        for cdir in sorted(p for p in dirs[split].iterdir() if p.is_dir()):
            vids = sorted(p for p in cdir.iterdir() if p.suffix.lower() in VIDEO_EXT)
            if args.per_class and len(vids) > args.per_class:
                vids = sorted(rng.sample(vids, args.per_class))
            t0, dur = time.time(), 0.0
            for v in vids:
                out = CACHE / split / cdir.name / (v.stem + ".npz")
                if out.exists():
                    continue
                try:
                    dur += process(v, out, det, pose)
                except Exception as e:  # keep going on a broken file
                    print(f"  FAILED {v.name}: {e}", flush=True)
            print(f"{split}/{cdir.name}: {len(vids)} clips, {dur:.0f}s video, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Find candidate LEAVE deliveries in downloaded public videos, for a human to confirm.

For every camera segment (hard cut to hard cut) of each video:
  1. keep it only if the first frames show a batter at the far end, near the image centre
     (the usual bowler-end broadcast / net camera) -- same rule as src/public_pose.choose();
  2. track that batter and run RTMW-x on every 2nd frame (12.5 fps, as for the public set);
  3. find the batter's moment of biggest body motion and keep a window around it
     (-1.2 s / +1.0 s, clipped to the segment);
  4. save the pose window to data/public_leave/candidates/<id>.npz and a picture sheet
     (8 frames of the window, cropped around the batter) to outputs/leave_candidates/<id>.jpg.

Nothing is used for training until the user has confirmed which candidates are real leaves.

    python -m src.leave_candidates [--videos ID ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose, Body, Wholebody

from src.public_pose import choose, scene_events, reacquire

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "public_leave" / "raw"
CAND = ROOT / "data" / "public_leave" / "candidates"
SHEETS = ROOT / "outputs" / "leave_candidates"

# video id -> (start s, end s) to search; None = whole video
SEARCH = {   # video id -> list of (start s, end s) spans to search; None = whole video
    "uiQWJg4mb44": [None],      # user link: KL Rahul ball-leaving masterclass (vertical short)
    # user link "Top 5 best leaves": the 5 live (real-speed) bowler-end deliveries after 2:16,
    # spans read off a 0.5 s frame grid; slow-motion replays deliberately left out
    "uiPA4wvVsrs": [(141.0, 144.6), (152.0, 155.6), (171.0, 174.2), (187.0, 191.0), (209.5, 213.0)],
}
MIN_SEG_S = 1.5
WIN = (1.0, 0.6)   # ~1.6 s, close to the public clips' median segment length


def read_frames(path: Path, span):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    a, b = (span or (0, 1e9))
    frames, times, k = [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = k / fps
        if t > b:
            break
        if t >= a and k % 2 == 0:
            frames.append(fr)
            times.append(t)
        k += 1
    return frames, np.array(times), fps / 2


def cut_points(frames):
    cuts, prev = [0], None
    for i, fr in enumerate(frames):
        hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < 0.5:
            cuts.append(i)
        prev = h
    cuts.append(len(frames))
    return cuts


def acquire(boxes, W, H):
    """First lock-on: among people near the centre at the far end, take the one nearest the
    camera (lowest box bottom). In a bowler-end view the keeper and slips stand BEHIND the
    batter, so the tallest person is often the (upright) keeper, not the (crouched) batter."""
    if not len(boxes):
        return None
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    idx = np.where((np.abs(cx - W / 2) <= 0.15 * W) & (boxes[:, 3] <= 0.5 * H)
                   & (h >= 0.04 * H) & (h <= 0.3 * H))[0]
    return int(idx[np.argmax(boxes[idx, 3])]) if len(idx) else None


def track(frames, det, pose):
    """Track the far-end batter through one segment. Returns arrays or None."""
    H, W = frames[0].shape[:2]
    n = len(frames)
    kps, scs = np.full((n, 133, 2), np.nan), np.zeros((n, 133))
    found, bbox = np.zeros(n, bool), np.full((n, 4), np.nan)
    prev, lost, switched = None, 0, False
    for i, fr in enumerate(frames):
        boxes = np.array(det(fr), float).reshape(-1, 4)
        j = acquire(boxes, W, H) if prev is None else choose(boxes, W, H, prev)
        if j is None:
            if prev is None and i >= 3:      # no far-end batter at the start: not a delivery view
                return None
            if prev is not None:
                lost += 1
                if lost >= 3:
                    break
            continue
        if prev is not None:                 # sudden jump in size/position = missed camera cut
            ph, nh = prev[3] - prev[1], boxes[j, 3] - boxes[j, 1]
            pc = np.array([(prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2])
            nc = np.array([(boxes[j, 0] + boxes[j, 2]) / 2, (boxes[j, 1] + boxes[j, 3]) / 2])
            if not (0.8 < nh / ph < 1.25) or np.linalg.norm(nc - pc) > 0.35 * ph:
                # camera switched (usually the zoom onto the batter as the ball arrives):
                # re-acquire once, as the biggest person near the centre; otherwise stop
                r = reacquire(boxes, W, H) if not switched else None
                if r is None or (boxes[r, 3] - boxes[r, 1]) < ph:
                    break
                j, switched = r, True
        lost = 0
        k, s = pose(fr, bboxes=[boxes[j].tolist()])
        kps[i], scs[i], found[i], bbox[i] = k[0], s[0], True, boxes[j]
        prev = boxes[j]
    if found.sum() < 12:
        return None
    return kps, scs, found, bbox


def motion_peak(kps, found, fps):
    """Frame of largest whole-body motion (body points 0-16, in box-height units)."""
    body = kps[:, :17].copy()
    body[~found] = np.nan
    hip = body[:, 11:13].mean(axis=1, keepdims=True)
    sh = body[:, 5:7].mean(axis=1, keepdims=True)
    torso = np.linalg.norm(sh - hip, axis=2, keepdims=True)
    body = (body - hip) / torso              # body-relative, so camera zoom is not "motion"
    v = np.nanmean(np.linalg.norm(np.diff(body, axis=0), axis=2), axis=1)
    v = np.nan_to_num(v)
    v = np.convolve(v, np.ones(5) / 5, mode="same")
    return int(np.argmax(v)) + 1


def sheet(frames, bbox, idxs, label):
    tiles = []
    for i in idxs:
        fr = frames[i]
        H, W = fr.shape[:2]
        b = bbox[i] if np.isfinite(bbox[i]).all() else np.nanmedian(bbox, axis=0)
        cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[3] - b[1])
        half = max(h * 1.3, 60)
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
        tiles.append(cv2.resize(fr[y0:y1, x0:x1], (200, 200)))
    img = np.hstack(tiles)
    cv2.putText(img, label, (4, 16), 0, 0.5, (0, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=list(SEARCH))
    args = ap.parse_args()
    CAND.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    bm, wm = Body.MODE["balanced"], Wholebody.MODE["performance"]
    det = YOLOX(bm["det"], model_input_size=bm["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(wm["pose"], model_input_size=wm["pose_input_size"], backend="onnxruntime", device="cpu")
    index = []
    for vid, span in [(v, sp) for v in args.videos for sp in SEARCH.get(v, [None])]:
        frames, times, fps = read_frames(RAW / f"{vid}.mp4", span)
        cuts = cut_points(frames)
        n_c = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            if (b - a) / fps < MIN_SEG_S:
                continue
            seg = frames[a:b]
            sc, _ = scene_events(seg)            # stop at a cut the coarse pass missed
            stop = min([len(seg)] + [c for c in sc if c > 0])
            seg = seg[:stop]
            if len(seg) / fps < MIN_SEG_S:
                continue
            r = track(seg, det, pose)
            if r is None:
                continue
            kps, scs, found, bbox = r
            p = motion_peak(kps, found, fps)
            s, e = max(0, p - int(WIN[0] * fps)), min(len(seg), p + int(WIN[1] * fps))
            if found[s:e].mean() < 0.6 or e - s < 12:
                continue
            cid = f"{vid}_{times[a]:06.1f}"
            np.savez_compressed(CAND / f"{cid}.npz", keypoints=kps[s:e], scores=scs[s:e],
                                found=found[s:e], bbox=bbox[s:e], fps=fps,
                                width=seg[0].shape[1], height=seg[0].shape[0],
                                source=f"https://youtu.be/{vid}?t={int(times[a + s])}",
                                t_start=float(times[a + s]), t_end=float(times[a + e - 1]))
            idxs = np.linspace(s, e - 1, 8).astype(int)
            label = f"{cid}  {times[a + s]:.1f}-{times[a + e - 1]:.1f}s"
            cv2.imwrite(str(SHEETS / f"{cid}.jpg"), sheet(seg, bbox, idxs, label))
            index.append({"id": cid, "video": vid, "t_start": round(float(times[a + s]), 2),
                          "t_end": round(float(times[a + e - 1]), 2)})
            n_c += 1
        print(f"{vid}: {len(cuts) - 1} segments, {n_c} candidates", flush=True)
    (SHEETS / "index.json").write_text(json.dumps(index, indent=1))
    print(f"total candidates: {len(index)}")


if __name__ == "__main__":
    main()

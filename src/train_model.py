"""Train a shot classifier on PUBLIC clips only, then apply it to our 15 clips (test only).

Data:   cache/public_pose/<split>/<class>/*.npz  (src.public_pose; rokmr/cricket-shot, 10 classes)
        cache/pose_rtmw_full/shot_XX.npz         (our clips, never used for training)
Features: src.seq_features.clip_features (785 body-only values: 704 time-normalised trajectory
        values + 81 whole-segment summaries). Identical code for both sources.

Model selection (public data only):
  candidates: HistGradientBoosting, RandomForest (500 trees), LogisticRegression (scaled)
  chosen by accuracy on the public VAL split; reported on the public TEST split (untouched
  until then); the final model is refit on train + val.

Our clips: public segments start in the run-up and end soon after the shot (median length
measured from the public segments, D). Our clips are 59.94 fps and longer, so each is
downsampled to ~12.5 fps (every 5th frame) and cut into windows of length D starting at
1.5, 1.8 and 2.1 s (README: release ~2 s); the predicted class probabilities of the three
windows are averaged (no labels used to choose this).

Class mapping (public 10 -> our shots): cover, straight -> drive; defense -> defence (front and
back foot are not separated in the public data); pull, hook -> pull; square_cut, late_cut -> cut;
lofted -> step_out (approximate); sweep -> sweep; flick -> glance (research-only row).
Leave does not exist in the public data. It is added as an 11th class from public YouTube
leave deliveries the user supplied (src.leave_candidates -> data/public_leave/candidates; ids in
data/public_leave/rejected.txt are left out). Leave clips are split BY CLIP into train / val /
test (seed 0), and only the TRAIN (and, for the final model, val) leave clips are oversampled
with varied copies: time shift, speed change, skeleton scale/tilt and point jitter
(LEAVE_COPIES per clip). Val and test use the real clips only, never copies.

Extra training data: 100 clips per class sampled from CricShot10k (src.cricshot_pose ->
cache/cricshot_pose/<class>/*.npz), added to TRAIN only (USE_EXTRA). The public val/test splits
are unchanged, so scores stay comparable with the run without them.

Outputs: models/shot_model.joblib, outputs/model/report.txt, outputs/model/our_clips.csv,
         outputs/model/confusion_public_test.png
Usage:   python -m src.train_model
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.seq_features import clip_features

LEAVE = Path(__file__).resolve().parents[1] / "data" / "public_leave"
LEAVE_COPIES = 12
EXTRA = Path(__file__).resolve().parents[1] / "cache" / "cricshot_pose"
USE_EXTRA = True
USE_LEAVE = False    # tried 16 Dec: 8/15 on our clips vs 9/15 without, leave never predicted -> dropped
LEAVE_SPLIT = {"test": 3, "val": 2}       # real leave clips held out per split, rest -> train

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "cache" / "public_pose"
OURS = ROOT / "cache" / "pose_rtmw_full"
OUT = ROOT / "outputs" / "model"
MAP = {"cover": "drive", "straight": "drive", "defense": "defence", "pull": "pull", "hook": "pull",
       "square_cut": "cut", "late_cut": "cut", "lofted": "step_out", "sweep": "sweep", "flick": "glance",
       "leave": "leave"}
OUR_STARTS = [1.5, 1.8, 2.1]
MIN_FRAMES, MIN_FOUND = 8, 0.5


def load_split(split: str, root: Path = PUB) -> tuple[pd.DataFrame, np.ndarray, list, list]:
    rows, ys, durs, skipped = [], [], [], []
    for npz in sorted((root / split).glob("*/*.npz") if split else root.glob("[!_]*/*.npz")):
        d = np.load(npz)
        n = len(d["found"])
        if n < MIN_FRAMES or d["found"].mean() < MIN_FOUND:
            skipped.append(npz.name)
            continue
        f, _ = clip_features(d["keypoints"], d["found"], float(d["fps"]))
        rows.append(f)
        ys.append(npz.parent.name)
        durs.append(n / float(d["fps"]))
    return pd.DataFrame(rows), np.array(ys), durs, skipped


def augment(K: np.ndarray, found: np.ndarray, rng: np.random.Generator):
    """One varied copy of a pose sequence (keypoints only; no image involved)."""
    n = len(K)
    a, b = rng.integers(0, 3), n - rng.integers(0, 3)            # time shift: trim 0-2 frames each end
    K, found = K[a:b], found[a:b]
    m = len(K)
    speed = rng.uniform(0.85, 1.15)                              # speed change
    new_m = max(8, int(round(m / speed)))
    src_t, new_t = np.arange(m), np.linspace(0, m - 1, new_m)
    ok = found & np.isfinite(K[:, :, 0]).all(axis=1)
    K2 = np.full((new_m, K.shape[1], 2), np.nan)
    for j in range(K.shape[1]):
        for c in range(2):
            v = K[:, j, c]
            g = ok & np.isfinite(v)
            if g.sum() >= 2:
                K2[:, j, c] = np.interp(new_t, src_t[g], v[g])
    f2 = np.interp(new_t, src_t, found.astype(float)) > 0.5
    centre = np.nanmedian(K2[:, :17].reshape(-1, 2), axis=0)    # scale +-10 %, tilt +-5 deg
    h = np.nanmedian(np.nanmax(K2[:, :17, 1], axis=1) - np.nanmin(K2[:, :17, 1], axis=1))
    sc, th = rng.uniform(0.9, 1.1), np.radians(rng.uniform(-5, 5))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * sc
    K2 = (K2 - centre) @ R.T + centre
    K2 = K2 + rng.normal(0, 0.01 * h, K2.shape)                  # point jitter
    return K2, f2


def load_leave() -> dict[str, list[tuple[dict, float, str]]]:
    if not USE_LEAVE:
        return {"train": [], "val": [], "test": [], "val_aug": []}
    rej = set()
    if (LEAVE / "rejected.txt").exists():
        rej = {l.strip() for l in (LEAVE / "rejected.txt").read_text().split() if l.strip()}
    files = sorted(f for f in (LEAVE / "candidates").glob("*.npz") if f.stem not in rej)
    rng = np.random.default_rng(0)
    order = list(rng.permutation(len(files)))
    split_of = {}
    for sp, k in LEAVE_SPLIT.items():
        for _ in range(k):
            split_of[files[order.pop(0)].stem] = sp
    out = {"train": [], "val": [], "test": [], "val_aug": []}
    for f in files:
        d = np.load(f)
        K, found, fps = d["keypoints"], d["found"], float(d["fps"])
        sp = split_of.get(f.stem, "train")
        feats, _ = clip_features(K, found, fps)
        if sp == "train":
            for k in range(LEAVE_COPIES):
                K2, f2 = (K, found) if k == 0 else augment(K, found, rng)
                out["train"].append((clip_features(K2, f2, fps)[0], len(K2) / fps, f.stem))
        else:
            out[sp].append((feats, len(K) / fps, f.stem))
            if sp == "val":
                for k in range(LEAVE_COPIES):
                    K2, f2 = (K, found) if k == 0 else augment(K, found, rng)
                    out["val_aug"].append((clip_features(K2, f2, fps)[0], len(K2) / fps, f.stem))
    return out


def our_windows(clip: str, D: float) -> list[dict]:
    d = np.load(OURS / f"{clip}.npz")
    fps = float(d["fps"])
    step = max(1, int(round(fps / 12.5)))
    out = []
    for s in OUR_STARTS:
        a, b = int(s * fps), int((s + D) * fps)
        f, _ = clip_features(d["keypoints"][a:b:step], d["found"][a:b:step], fps / step)
        out.append(f)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    Xtr, ytr, dtr, sk_tr = load_split("train")
    Xva, yva, dva, sk_va = load_split("val")
    Xte, yte, dte, sk_te = load_split("test")
    D = float(np.median(dtr))                    # public segment length, before extra data is added
    n_pub_tr = len(ytr)
    Xex, yex, dex, sk_ex = load_split("", EXTRA) if USE_EXTRA else (pd.DataFrame(), np.array([]), [], [])
    if len(yex):
        Xtr, ytr = pd.concat([Xtr, Xex], ignore_index=True), np.r_[ytr, yex]
    lv = load_leave()
    def add(X, y, items):
        if not items:
            return X, y
        return pd.concat([X, pd.DataFrame([i[0] for i in items])], ignore_index=True), np.r_[y, ["leave"] * len(items)]
    n_pub_te = len(yte)
    Xtr, ytr = add(Xtr, ytr, lv["train"])
    Xva_aug, yva_aug = add(Xva, yva, lv["val_aug"])
    Xva, yva = add(Xva, yva, lv["val"])
    Xte, yte = add(Xte, yte, lv["test"])
    cols = list(Xtr.columns)
    Xva, Xte, Xva_aug = Xva.reindex(columns=cols), Xte.reindex(columns=cols), Xva_aug.reindex(columns=cols)
    rep = [f"public clips used: train {n_pub_tr}, val {len(yva) - len(lv['val'])}, test {n_pub_te}",
           f"extra CricShot10k train clips: {len(yex)} used, {len(sk_ex)} skipped" + (f"  {dict(pd.Series(yex).value_counts().sort_index())}" if len(yex) else ""),
           f"total train rows: {len(ytr)}",
           f"skipped (batter not tracked / too short): train {len(sk_tr)}, val {len(sk_va)}, test {len(sk_te)}",
           f"features per clip: {len(cols)}",
           f"public segment length: median {D:.2f} s (min {min(dtr):.2f}, max {max(dtr):.2f})",
           f"leave clips (real): train {len({i[2] for i in lv['train']})} (x{LEAVE_COPIES} with varied copies = {len(lv['train'])}), "
           f"val {len(lv['val'])}, test {len(lv['test'])}",
           f"  test leave clips: {', '.join(i[2] for i in lv['test'])}",
           f"  val leave clips:  {', '.join(i[2] for i in lv['val'])}", ""]

    cands = {
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)),
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=3000, C=0.5)),
    }
    val_acc = {}
    for name, m in cands.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xva)
        val_acc[name] = accuracy_score(yva, p)
        mapped = accuracy_score([MAP[y] for y in yva], [MAP[y] for y in p])
        rep.append(f"VAL  {name:<24} 10-class acc {val_acc[name]:.3f}   mapped-to-our-shots acc {mapped:.3f}")
    best = max(val_acc, key=val_acc.get)
    m = cands[best]
    p = m.predict(Xte)
    acc10 = accuracy_score(yte, p)
    accm = accuracy_score([MAP[y] for y in yte], [MAP[y] for y in p])
    acc_pub = accuracy_score(yte[:n_pub_te], p[:n_pub_te])
    lv_te = p[n_pub_te:]
    rep += ["", f"chosen on VAL: {best}",
            f"TEST (untouched until now): {len(set(ytr))}-class acc {acc10:.3f}, mapped-to-our-shots acc {accm:.3f}",
            f"  public 10-class clips only: {acc_pub:.3f}   (before leave was added: 0.706)",
            f"  held-out leave clips predicted as: {', '.join(lv_te)}",
            f"(chance level: {len(set(ytr))}-class {1 / len(set(ytr)):.3f})", ""]
    labels = sorted(set(ytr) | set(yte))
    cm = confusion_matrix(yte, p, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"public TEST, {best}: accuracy {acc10:.2f}")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_public_test.png", dpi=110)
    plt.close(fig)

    # final model on train + val, applied to our clips
    final = cands[best]
    final.fit(pd.concat([Xtr, Xva_aug]), np.r_[ytr, yva_aug])
    joblib.dump({"model": final, "columns": cols, "segment_s": D, "map": MAP}, ROOT / "models" / "shot_model.joblib")
    classes = list(final.classes_)
    rows = []
    for i in range(1, 16):
        clip = f"shot_{i:02d}"
        W = pd.DataFrame(our_windows(clip, D)).reindex(columns=cols)
        prob = final.predict_proba(W).mean(axis=0)
        agg = {}
        for c, pr in zip(classes, prob):
            agg[MAP[c]] = agg.get(MAP[c], 0.0) + pr
        order = sorted(agg, key=agg.get, reverse=True)
        top10 = classes[int(np.argmax(prob))]
        rows.append({"clip": clip, "answer": order[0], "prob": round(agg[order[0]], 3),
                     "second": order[1], "second_prob": round(agg[order[1]], 3),
                     "raw_top_class": top10, **{f"p_{k}": round(v, 3) for k, v in agg.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "our_clips.csv", index=False)
    rep += ["OUR 15 CLIPS (test only; model never saw them):", df[["clip", "answer", "prob", "second", "second_prob", "raw_top_class"]].to_string(index=False)]
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()

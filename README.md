# Cricket shot classification from batter pose alone

S18LabX case study. **Question:** which cricket shots can be recognised from the batter's 2D body
keypoints alone, on a CPU, with open-source tools, given 15 private net-session clips?

The aim was not the best possible classifier. It was to find out, step by step, how much a
batter's body coordinates reveal about the shot, and where that information runs out.

**Headline:** a model trained only on public broadcast clips gets **9 of 15** of our clips right,
without seeing any of them. On the public test set it scores **0.714** across 10 classes, or **0.784**
on our merged shot set (chance is 0.10). Cut and sweep are reliable from pose alone. Defence, drives, step-out, pull
and glance are partly possible: the shot group is visible, but the neighbour differs mainly in bat
or ball information. A leave is not possible from pose.

---

## 1. Ground rules we kept

| Rule | How it was kept |
|---|---|
| The 15 clips are **test only** | No clip was used to pick shots, metrics, thresholds, features or model settings. The shot definitions and metrics were written from coaching sources first ([research/shot_metric_spec.md](research/shot_metric_spec.md)). The model is trained on public data only. |
| Body keypoints only | No bat, ball or pixel input reaches a classifier. The hand keypoints stand in for the bat. |
| CPU, open source | rtmlib (YOLOX + RTMPose / RTMW) on ONNX Runtime CPU, and scikit-learn. |
| Clips stay private | `clips/`, all video, extracted data, caches and outputs are git-ignored. This repo holds code, configs and the trained model only. |
| One answer per clip | The rank-1 shot is the answer. There is no rejection threshold and no blending of separate voters. |

## 2. The test data (not in this repo)

- 15 clips, `shot_01.mp4` … `shot_15.mp4`: one delivery each, one net session.
- Portrait 1080×1920, 59.94 fps, 5 s long. Each starts 2 s before ball release.
- Filmed from a tripod behind the bowler's stumps. The camera moved once, between clips 10 and 11:
  setup A is clips 01–10, setup B is clips 11–15.
- All batters are right-handed. The batter is about 170 px tall, with a torso of about 48 px.

These are our own labels, used **only to score** results:

| Clip | Shot | Clip | Shot | Clip | Shot |
|---|---|---|---|---|---|
| 01 | leave | 06 | glance | 11 | forward defence |
| 02 | forward defence | 07 | forward defence | 12 | cover drive |
| 03 | cut (beaten, back foot) | 08 | back-foot cut to spinner | 13 | sweep |
| 04 | step-out lofted | 09 | front-foot leave | 14 | bouncer left |
| 05 | back-foot pull | 10 | straight drive | 15 | back-foot cut to spinner |

## 3. Pipeline

```
video ─► YOLOX-m person detection ─► batter selection + IoU tracking ─► pose (RTMPose-x → RTMW-x)
      ─► cleaning (gap fill, Savitzky–Golay) ─► normalisation (hip origin, torso units)
      ─► Phase 1: hand-written rules on 439 metrics           (no training)
      ─► Phase 2: 785 trajectory features ─► model trained on public clips
```

### 3.1 Detection and pose

| Stage | Model / method | Settings |
|---|---|---|
| Person detection | YOLOX-m (rtmlib "balanced") | 640×640 input |
| Batter selection | Our clips: the person standing at the batter's end. Broadcast clips: front-most of the tall people near the centre. | IoU tracking from frame to frame, re-acquired when the box jumps |
| Pose, first try | RTMPose-x 384×288 | COCO-17 body points |
| Pose, final | **RTMW-x** (rtmw-dw-x-l 384×288) | 133 whole-body points: 17 body, 6 feet, 68 face, 21+21 hands. Its scores run about 1–8, not 0–1. |
| Calibration | Homography from the crease and stump geometry in the Laws of Cricket ([src/calibrate.py](src/calibrate.py)) | 0.9 cm/px across the pitch, about 16 cm/px along it |

**Why RTMW-x:** both models were run on the *same* batter boxes ([src/compare_pose.py](src/compare_pose.py)).

| Measure (mean over 15 clips) | RTMPose-x | RTMW-x |
|---|---|---|
| Torso length, px | 43.3 | 48.1 |
| Wrist jitter (torso units per frame) | 0.0122 | **0.0086** |
| Ankle / knee / hip jitter | .0064 / .0068 / .0084 | **.0050 / .0059 / .0060** |
| Limb-length variation (CV) | 0.169 | 0.163 |
| Left/right ankle swaps | 0.27 | 0.20 |

RTMW-x also gives 21 points per hand. A hand is then the mean of the wrist and four knuckle bases,
which tracks the grip, and so the bat handle, better than the wrist alone.

## 4. Phase 1: rule-based classifier (no training)

Shot definitions and pose metrics came from coaching material and first principles
([research/shot_metric_spec.md](research/shot_metric_spec.md)). They were written down before pose
was run on any clip.

- **Timing (v3):** E(t) is whole-body speed. The contact moment t_c is the peak of E(t) between
  1.8 and 3.6 s. The action window is the span where E ≥ 30% of that peak. A peak-to-baseline
  ratio of 1.5 or more counts as clear timing.
- **Metrics:** 439 columns in families F 8, H 2, K 2, P 7, R 6, X 40, T 27, TS 242, FC 83, Q 7 and W 2.
  They cover feet, hands, knees, posture, reach, extras, trajectories, time-stamped trajectories,
  full-clip features, quality and windows.
  ([src/metrics.py](src/metrics.py), [src/features_extra.py](src/features_extra.py),
  [src/features_traj.py](src/features_traj.py), [src/features_ts.py](src/features_ts.py),
  [src/features_full.py](src/features_full.py))
- **Scoring** ([src/classify.py](src/classify.py), thresholds in `config/thresholds_v*.yaml`):
  - each condition is `s = sigmoid((v − thr) / width)`
  - `score = mean(required) × (0.7 + 0.3 · mean(supporting)) × min(1, timing_ratio / 1.5)`

| Version | What changed | Correct on our 15 | Clips right |
|---|---|---|---|
| v0, RTMPose-x | spec thresholds | 4/14 | 08 11 12 15 |
| v0, RTMW-x | better pose model | 4 | 01 05 12 13 |
| v1 | hand points, extra features | 5 | 01 05 09 13 15 |
| v2 | trajectory shape features | **7** | 01 05 08 09 11 13 15 |
| v3 | time-stamped trajectories | **7** | 01 05 08 09 12 13 15 |
| v4 | full-clip features | 6 | 01 05 08 11 13 15 |

**What Phase 1 taught us:** the rules stalled at about 7/15. Thresholds written from coaching
text do not transfer cleanly to real, noisy 2D pose. Each fix that helped one clip broke another.
That is why we moved to learning the boundaries from labelled public data.

## 5. Phase 2: trained model (public data only)

### 5.1 Training data

| Dataset | Source | Format | Used |
|---|---|---|---|
| **rokmr/cricket-shot** (from CricShot10) | Hugging Face | 10 classes, 125/25/25 clips per class, 1280×720, 25 fps broadcast | 1,750 clips → **1,205 train / 247 val / 245 test** usable |
| **CricShot10k** (Dihan69/CricShot10k, IEEE Access 2026, non-commercial research) | Google Drive, one RAR per class | 15 classes, 896×540, 30 fps, 0.8 s clips | 100 per class sampled (seed 0); **883 usable**, train only |
| YouTube leaves (tried, dropped) | 2 videos picked by us | 14 hand-confirmed leave deliveries | see §6 |

The 10 classes are cover, defense, flick, hook, late_cut, lofted, pull, square_cut, straight and
sweep. Clips were dropped when the batter could not be tracked: 45 train, 3 val and 4 test from the
public set, and 117 from CricShot10k.

Pose extraction for broadcast clips ([src/public_pose.py](src/public_pose.py),
[src/cricshot_pose.py](src/cricshot_pose.py)):
- every 2nd frame
- YOLOX + RTMW-x, the same models as for our clips
- stops at the first camera cut or pan

Broadcast clips start wide, with the batter small and the bowler large. So the CricShot10k batter
is locked on the **last** frame and tracked backwards.

### 5.2 The 785 features ([src/seq_features.py](src/seq_features.py))

The same function describes public clips and our clips.

**11 body points:**
- hands (midpoint of both)
- l_hand, r_hand: each the mean of the wrist + 4 knuckle bases
- l_elbow, r_elbow
- head (nose)
- l_knee, r_knee
- l_foot, r_foot: each ankle + heel
- hips

Every point is measured **relative to the hip centre**. The hip centre is the reference origin,
not the only point. The "hips" point itself is the hip centre relative to the midpoint of the feet,
which captures crouching.

**Normalisation:**
1. Fill gaps of up to 6 frames, then apply Savitzky–Golay smoothing.
2. Mirror left-handers: the nose-versus-ear test in the first quarter of the clip decides, so every
   clip reads as a right-hander (x: + = leg side, − = off side; y: + = up).
3. Use per-frame torso length T(t) (5-frame running median) as the unit, because broadcast cameras
   zoom during a clip.
4. Subtract each point's starting position (the first 10% of the clip).
5. Resample the whole clip to 32 time steps.

| Group | Count | Definition |
|---|---|---|
| Trajectories | 704 | `seq_<point>_<x\|y>_00..31` = 11 points × 2 axes × 32 steps |
| Reach | 44 | furthest off / leg / up / down of each point |
| Path length | 11 | total distance each point travels |
| End position | 22 | final x, y of each point |
| Knees | 2 | smallest front and back knee angle |
| Torso | 1 | smallest torso length / stance torso length (bending) |
| Hand speed | 1 | fastest hand speed |
| **Total** | **785** | |

### 5.3 Models and protocol ([src/train_model.py](src/train_model.py))

| Model | Settings |
|---|---|
| **HistGradientBoosting** (chosen) | 300 iterations, learning rate 0.05, max_leaf_nodes 31, min_samples_leaf 20 |
| RandomForest | 500 trees, median imputer |
| LogisticRegression | imputer + standard scaler, C 0.5, max_iter 3000 |

**Protocol:**
1. Choose the model on public **val**.
2. Score public **test** once.
3. Refit on train + val.
4. Apply to our 15 clips.

For our clips: the public clips have a median length of D = 1.44 s, and they start in the run-up.
So each of our clips is read at about 12 fps (every 5th frame) in three windows of D, starting at
1.5, 1.8 and 2.1 s. The class probabilities of the three windows are averaged.

The 10 public classes are mapped to our shot names:

| Public classes | Our shot |
|---|---|
| cover, straight | drive |
| defense | defence |
| pull, hook | pull |
| square_cut, late_cut | cut |
| lofted | step_out |
| sweep | sweep |
| flick | glance |

## 6. Results

### 6.1 Public data

| Run | Model | Train | Val | Test | Test, merged classes |
|---|---|---|---|---|---|
| 1,205 public clips | **HistGradientBoosting** | 1.000 | 0.725 | 0.706 | 0.747 |
| | RandomForest | 1.000 | 0.717 | 0.698 | 0.743 |
| | LogisticRegression | 0.978 | 0.664 | 0.649 | 0.714 |
| + 14 leaves (×12 augmented copies) | HistGradientBoosting | 1.000 | 0.723 | 0.677 (11 classes) | 0.730 |
| **+ 883 CricShot10k (2,088 rows)** | **HistGradientBoosting** | 1.000 | 0.717 | **0.714** | **0.784** |
| | RandomForest | 1.000 | 0.684 | 0.690 | 0.751 |
| | LogisticRegression | 0.882 | 0.668 | 0.624 | 0.665 |

Chance is 0.10. Full numbers are in `outputs/model/all_accuracies.json` (generated, not committed).

Per-class test accuracy before → after adding CricShot10k:

| Class | Before | After |
|---|---|---|
| cover | .67 | .58 |
| defense | .84 | .84 |
| flick | .71 | .83 |
| hook | .76 | .72 |
| late_cut | .84 | .84 |
| lofted | .75 | .71 |
| pull | .60 | .60 |
| square_cut | .67 | .71 |
| straight | .42 | .50 |
| sweep | .80 | .80 |

The most frequent confusions are cover → straight (5), hook → pull (5), late_cut → defense (4),
pull → hook (4), square → cover (3) and straight → defense (3). These are pairs whose body movement
really is similar; mostly the bat face or the ball direction tells them apart.

**What the model relies on** (random-forest importance, grouped):
- **By body part:** arms (hands + elbows) **49%**, legs (knees + feet) **33%**, head 10%, hips 6%
- **By time:** the last third of the clip carries **41%**, against 19% for the first third

### 6.2 Our 15 clips (never seen in training)

| Clip | Truth | Rules v2 | Model, 1,205 clips | **Final model, + CricShot10k** |
|---|---|---|---|---|
| 01 | leave | ✓ | defence ✗ | defence ✗ |
| 02 | forward defence | ✗ | ✓ | ✓ |
| 03 | cut | ✗ | ✓ | ✓ |
| 04 | step-out lofted | ✗ | ✓ | defence ✗ (0.33 vs step_out 0.30) |
| 05 | pull | ✓ | glance ✗ | ✓ pull 0.66 |
| 06 | glance | ✗ | ✓ | ✓ |
| 07 | forward defence | ✗ | glance ✗ | glance ✗ |
| 08 | cut | ✓ | ✓ | ✓ 0.97 |
| 09 | front-foot leave | ✓ | drive ✗ | defence ✗ |
| 10 | straight drive | ✗ | defence ✗ | defence ✗ |
| 11 | forward defence | ✓ | ✓ | ✓ |
| 12 | cover drive | ✗ | ✓ | ✓ 1.00 |
| 13 | sweep | ✓ | ✓ | ✓ |
| 14 | bouncer left | ✗ | pull ✗ | pull ✗ (raw class: hook) |
| 15 | cut | ✓ | ✓ | ✓ |
| **Total** | | **7/15** | **9/15** | **9/15** |

With the leave class added (§7) the model scored 8/15: clip 11 flipped to drive.

## 7. Experiments that did not work, and why they matter

- **Adding a leave class.** No public dataset has leaves, so we hand-picked 14 leave deliveries
  from two YouTube videos: 9 for training (×12 augmented copies), 2 for val, 3 for test.
  - The augmentations were trimming, ±15% speed, ±10% scale, ±5° tilt and jitter.
  - Our-clip score fell to 8/15, and the model never predicted leave on our clips.
  - A leave is defined by what the bat *doesn't* do. The body stays almost still, so pose alone
    can't separate it from a quiet defence. **Dropped.**
- **Rules beyond v3.** Adding more features to the rules (v4) lowered the score. Rule thresholds
  were the bottleneck, not the number of metrics.
- **More data helps where movement differs.** CricShot10k fixed 05 (pull). Defence and drive stayed
  mixed up, because the trunk and legs move the same way and only the bat follow-through differs.

## 8. Feasibility from body keypoints alone

Full matrix, with defining features, signals, evidence and what is missing:
`S18LabX_Feasibility_Matrix.xlsx` (submitted alongside the code).

| Shot | Verdict | Evidence |
|---|---|---|
| Cut (square / late) | **Reliable from pose alone** | shot_03, 08, 15 all correct; public recall .71 / .84 |
| Sweep | **Reliable from pose alone** | shot_13 correct with every method; public .80; body lowering is unique |
| Forward defence | Partly possible | shot_02, 11 correct, 07 → glance; uncertain clips also land in defence |
| Front-foot drive (cover / straight) | Partly possible | shot_12 correct at 1.00; shot_10 → defence; public .58 / .50 |
| Step-out / lofted | Partly possible | shot_04 right with the first model, a near tie (0.33 vs 0.30) after more data; depth runs along the camera axis |
| Pull (hook as a sub-case) | Partly possible | shot_05 correct after more data; pull and hook confused both ways; hook has no clip of ours |
| Glance / flick | Partly possible | shot_06 correct; shot_07 (defence) also predicted glance |
| Back-foot defence | Partly possible (**untested**: research only) | no clip and no public class |
| Leave (incl. bouncer left) | **Not possible from pose** | shot_01, 09, 14 all wrong with the model; no public data; defined by ball and bat |

## 9. Repository layout

```
src/            all code (run as modules: python -m src.<name>)
  calibrate.py            ground homography per camera setup
  extract_pose.py         YOLOX + RTMPose-x on our clips, batter tracking
  extract_pose_rtmw.py    RTMW-x (133 points) on the same boxes
  compare_pose.py         RTMPose-x vs RTMW-x quality comparison
  metrics.py              cleaning, timing (v3), Phase 1 metrics
  features_extra.py       hand / foot / face extras (X)
  features_traj.py        trajectory shape (T)
  features_ts.py          time-stamped trajectories (TS)
  features_full.py        full-clip features (FC)
  classify.py             Phase 1 rule scorer
  trajectories.py         movement-signature plots
  public_pose.py          pose on rokmr/cricket-shot clips
  cricshot_pose.py        pose on CricShot10k clips
  leave_candidates.py     leave finder for YouTube videos (experiment, dropped)
  seq_features.py         the 785 features (Phase 2)
  train_model.py          training, evaluation, our-clip predictions
config/         camera setups, rule thresholds v0–v4, trajectory templates
calib/          clicked calibration points + fitted homographies (setups A, B)
research/       shot definitions and metric spec (written before any clip was used)
models/         shot_model.joblib (final model, trained on public data only)
```

Not committed (git-ignored): `clips/`, `data/`, `cache/`, `outputs/`, the brief and client files.

## 10. Reproduce

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt            # rtmlib downloads ONNX weights on first run

# our clips -> clips/shot_01.mp4 ... shot_15.mp4 (private, not supplied here)
python -m src.calibrate
python -m src.extract_pose && python -m src.extract_pose_rtmw
python -m src.metrics && python -m src.classify          # Phase 1 rules
python -m src.compare_pose && python -m src.trajectories # analysis plots

# public data -> data/public/cricketshot (Hugging Face rokmr/cricket-shot)
#              -> data/cricshot10k/clips/<class>/*.avi (CricShot10k RARs, extracted)
python -m src.public_pose --splits train val test
python -m src.cricshot_pose
python -m src.train_model                                # Phase 2 model + our-clip results
```

Everything runs on a laptop CPU. Pose on the 1,750 public clips takes about 3 hours, and about
6–8 minutes per 100 CricShot10k clips.

## 11. Limitations and next steps

- One camera angle and 15 clips: each clip is worth 6.7 points of accuracy, so the results are
  indicative only.
- The broadcast training clips (side-on, zooming) differ from our fixed bowler-end phone view.
  Domain shift probably explains part of the defence/drive confusion.
- Ideas we did not try:
  - a "down the wicket" class
  - placing our-clip windows on the motion peak instead of at fixed starts
  - cross-validated hyperparameter search
  - a small temporal network on the 32-step sequences

## Data and licences

- rokmr/cricket-shot: Hugging Face, derived from CricShot10.
- CricShot10k: IEEE Access 2026, for non-commercial research only.
- YouTube clips were used only for the dropped leave experiment and are not redistributed.
- The S18LabX clips are confidential and are deleted at the end of the case study.

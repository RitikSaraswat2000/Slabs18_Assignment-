# Shot definitions and pose-metric spec (draft for review)

Status: **draft, not locked.** Written from coaching sources and first principles only.
No clip was used to choose shots, metrics or thresholds. After review, this file is
committed to git *before* pose is run on any clip (pre-registration).

---

## 0. Assumptions and conventions

| Item | Assumption |
|---|---|
| Batter | Right-handed (RHB), confirmed for all clips. For a left-hander, mirror every off/leg rule (flip X). Front foot = left, back foot = right. |
| Pitch | Standard length: 20.12 m stump to stump (Law 6). Batter-end creases aren't visible, so calibration uses the near-end creases plus the far stumps. |
| Camera | Fixed on a tripod behind the bowler's stumps, looking down the pitch, roughly at head height. Head-on view of the batter. |
| Off side in image | For a RHB seen from behind the bowler, the batter faces the bowler's left, so **off side = image left, leg side = image right**. Check on a stance frame. |
| Timing | Ball release ≈ 2.0 s into each clip (README metadata, not image data). |
| Inputs | Only the batter's 2D body keypoints (COCO-17: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). No bat, ball or other pixels. |
| Label meaning | A label describes the **movement the batter made**. Intent and outcome (beaten, edged, where the ball went) are notes, not labels. A mis-hit keeps its movement label and gets a flag. |

### Two coordinate systems

**A. Ground frame, in metres.** Ankles are near the ground, so a homography from known
pitch markings maps ankle pixels to ground coordinates:
- `X` = across the pitch, **positive toward the off side**
- `Y` = along the pitch, **positive toward the bowler (camera)**

Calibration points come from the Laws of Cricket: the stumps are 22.86 cm wide (Law 8),
the popping crease is 1.22 m in front of the bowling crease (Law 7), and the return creases
are 1.32 m either side of the middle-stump line (Law 7). These are clicked once per camera
setup and are geometry, not classifier inputs.
*Limitation:* the ankle keypoint sits about 8 cm above the ground, so it projects slightly
too far from the camera. That is a systematic offset, so displacements (Δ) mostly cancel it.

**B. Body frame, in image space normalised by torso length `T`.** `T` = distance from the
shoulder midpoint to the hip midpoint, taken as the median over the stance window.
This makes every body-relative metric independent of scale and distance.
Image `y` points down, so "higher" means a smaller `y`. Metrics are written so that
positive means up.

### Time windows
- **Stance (baseline):** 1.0–1.8 s (before release)
- **Shot window:** 2.0–3.2 s (release to release + 1.2 s)
- **Contact estimate (`t_c`):** frame of peak wrist speed inside the shot window
  (wrist speed is a body signal). Pace and spin differ in ball travel time, so `t_c` is
  detected, never fixed.
- **Follow-through:** `t_c` to `t_c` + 0.4 s

---

## 1. Metrics

| ID | Metric | Definition | Unit | Main limitation |
|---|---|---|---|---|
| F1 | Front-foot stride, along pitch | ΔY of front (left) ankle: shot-window extreme minus stance median | m | Foreshortened in head-on view; relies on the homography |
| F2 | Front-foot stride, across | ΔX of front ankle (+ = toward off) | m | Good in this view |
| F3 | Back-foot move, along pitch | ΔY of back (right) ankle (− = back toward stumps) | m | As F1 |
| F4 | Back-foot move, across | ΔX of back ankle (+ = toward off) | m | Good |
| F5 | Base travel | ΔY of the midpoint between both ankles | m | Separates a stride (one foot) from travel (both feet) |
| H1 | Head over front foot | \|x_nose − x_front-ankle\| / T at `t_c` | T | Across offset only; along-pitch offset hidden by the view |
| H2 | Head drop | (nose height in stance − nose height at `t_c`) / T | T | Also drops with knee bend, so read it together with K1 |
| W1 | Weight transfer | Hip midpoint position along the back-ankle → front-ankle line, 0 = over back foot, 1 = over front foot | 0–1 | Head-on view compresses this; weak proxy |
| R1 | Shoulder opening | Apparent shoulder width at `t_c` / stance width. Side-on = narrow, chest-on = wide | ratio | Not signed: can't tell opening from closing on its own (add shoulder-line angle) |
| R2 | Hip opening | Same for hips | ratio | Hip keypoints are the noisiest COCO points |
| P1 | Wrist path length | Total distance moved by the wrist midpoint in the shot window / T | T | Stand-in for the bat; can't see bat face or angle |
| P2 | Swing plane | \|Δx\| / \|Δy\| of wrist midpoint over the downswing (peak height → `t_c`); <0.7 = vertical, >1.5 = horizontal | ratio | Depth hidden: a vertical swing toward the camera can look short |
| P3 | Swing direction | Sign of wrist Δx over the downswing and follow-through (+ = toward off, − = toward leg) | sign | Needs handedness correct |
| P4 | Follow-through height | Highest wrist point in follow-through, relative to the shoulder midpoint / T (+ = above shoulders) | T | Bat can carry on after the hands stop |
| P5 | Lowest hand point | Lowest wrist point in the shot window, relative to the hip midpoint / T (+ = above hips) | T | — |
| K1 | Back-knee drop | Back-knee height above the ankle-ground line at its lowest / the same in stance | ratio | Knee may be hidden behind the front leg in a head-on view |
| K2 | Body lowering | Hip-midpoint drop from stance to `t_c` / T | T | — |
| F6 | Front-knee bend *(footwork proxy, added v0)* | Smallest 2D angle hip–knee–ankle of the front (left) leg in the shot window | degrees | A knee bending toward the camera is foreshortened, so the 2D angle under-reads the bend |
| F7 | Stride separation *(footwork proxy, added v0)* | Change from stance in the image-height gap between the two ankles, \|y_front − y_back\| / T | T | Grows for **both** a forward stride and a back step, so it shows *that* a stride happened, not its direction. Direction comes from F1/F3, K2 and F6 |
| Q | Pose quality | Mean keypoint confidence of the points a rule uses, plus the fraction of missing frames | 0–1 | Used to lower the confidence score, never to decide the shot |

### 1a. Footwork vote (why the proxies were added)

Estimated from the camera geometry (near creases and far stumps, frame 0 only, no
shot information), at the batter's end **one image pixel ≈ 15–16 cm along the pitch but
only ≈ 1 cm across it**. A 0.30 m front-foot stride moves the ankle only about 2 px,
close to keypoint jitter. So F1/F3 are kept, but footwork is decided by a vote of a
direct signal plus proxies:

| Footwork class | Signals voting (each soft-scored, class score = mean) |
|---|---|
| Front foot | F1 ≥ +0.30 m · K2 ≥ 0.25 T · F6 ≤ 150° · F7 ≥ 0.05 T |
| Back foot | F3 ≤ −0.15 m · K2 ≤ 0.10 T · F6 ≥ 160° · F7 ≥ 0.05 T |
| Advance (step-out) | F5 ≥ +0.60 m · F3 ≥ +0.30 m |
| Minimal | F7 < 0.05 T · \|F1\| < 0.30 m · \|F3\| < 0.15 m |

Wherever a shot rule below says "front-foot footwork" or "back-foot footwork", it means
this vote's class score (with the advance and step-out limits still applying). The F1/F3
noise level is also measured from stance jitter and reported. If it's larger than the
threshold, F1/F3 are reported as "not measurable from this camera" and drop out of the vote.

---

## 2. Decision tree (questions asked in order)

```
Q1  Was a shot played?         P1, P5, P4            → Leave | Played
Q2  Which footwork?            vote: F1, F3, F5, F6, F7, K2 → Front | Back | Advance (step-out) | Minimal
Q3  Which swing plane?         P2                    → Vertical | Horizontal
Q4  Defend or attack?          P1, P4                → Compact | Full swing
Q5  Shot-specific checks       F2/F4, P3, R1, K1, H1 → final shot
```
The output is the deepest level reached with confidence ≥ 0.6. For example,
"Front-foot / vertical / attack, 0.82", with the leaf-level split reported separately.
That gap between levels is the **"partly possible"** verdict, shown directly in the output.

---

## 3. The 8 shots

All thresholds are **proposed from first principles** and need your check.
They are written in body-relative or metric units so they can be set without data.
"Req" = required condition; "Sup" = supporting condition (raises confidence, not needed).

### 3.1 Leave
**Coaching definition.** The batter judges the ball to be missing off stump, or too
high or too wide, and lets it pass. They make no attempt to play it, keep the bat away
from the line, and usually lift the hands or tuck them in. Footwork can be front, back
or minimal: the leave is defined by the hands, not the feet.
**Pose signature**
- Req: P1 < 1.5 T (hands travel little); P4 has no follow-through after `t_c`
- Req: P5 > 0 (hands never drop below hip height)
- Sup: wrists rise or stay at or above the shoulders (P4 ≥ −0.2 T)
- Sup: no strong peak in wrist speed (no swing)
**Hardest neighbour:** forward defence when the leave is on the front foot. Separation
depends on the hand path alone.
**Limitations:** the *reason* for leaving (line, length, bounce) is ball information
and can't be seen from pose. A late, "hands-tucked" leave may look like an aborted shot.

### 3.2 Forward defence
**Coaching definition.** A front-foot stride toward the pitch of the ball. Bent front
knee, head over the front knee and close to the line, bat angled down close to the front
pad, soft hands, **no follow-through**.
**Pose signature**
- Req: front-foot footwork: F1 ≥ +0.30 m and F5 < +0.60 m
- Req: compact: P1 between 1.0 and 3.0 T; P4 < −0.5 T (hands finish below shoulders)
- Req: vertical: P2 < 0.7
- Sup: H1 ≤ 0.4 T (head over front foot); H2 ≥ 0.2 T (head comes down)
- Sup: P5 ≤ +0.3 T (hands come down to around hip height near the front pad)
- Sup: R1 ≤ 1.2 (stays side-on)
**Hardest neighbours:** front-foot leave (hands) and front-foot drive (follow-through).

### 3.3 Front-foot drive (straight / off / cover / on, grouped)
**Coaching definition.** A front-foot stride to the pitch of a full ball. Head over
the ball, high front elbow, full swing with a vertical bat, and **a high follow-through
over the front shoulder**. Some coaches teach a "check" finish (wrists held back),
which is shorter.
**Pose signature**
- Req: front-foot footwork: F1 ≥ +0.30 m and F5 < +0.60 m
- Req: vertical: P2 < 0.7
- Req: full swing: P1 ≥ 3.0 T **or** P4 ≥ 0 (hands finish at or above the shoulders)
- Sup: H1 ≤ 0.4 T
- Sub-split, *partly possible at best*: F2 > +0.15 m (stride toward off) suggests a
  cover/off drive; F2 ≈ 0 a straight drive; F2 < 0 an on-drive.
**Hardest neighbour:** forward defence when the drive uses a "check" finish.
**Limitations:** the direction of the drive depends on bat face and ball line, which
pose can't see.

### 3.4 Step-out / lofted shot (using the feet)
**Coaching definition.** Mostly against spin. The batter leaves the crease and moves
down the pitch (both feet travel) to reach the pitch of the ball, then plays a full,
often lofted swing. Coaches warn against committing before judging the length.
**Pose signature**
- Req: advance: F5 ≥ +0.60 m **and** F3 ≥ +0.30 m (the back foot also moves toward
  the bowler); starts close to release
- Req: full swing: P1 ≥ 3.0 T or P4 ≥ 0
- Sup: P4 ≥ +0.5 T (a very high finish suggests a lofted shot)
**Hardest neighbour:** a front-foot drive with a long stride. F5 and F3 separate them,
because in a drive only the front foot travels.
**Limitations:** lofted vs along the ground is mainly a bat-face and ball outcome.
The step-out itself should be among the clearest signals from pose.

### 3.5 Back-foot defence
**Coaching definition.** The back foot moves back and across toward the line of the
ball and the front foot follows. The batter stays tall and side-on, with the head
steady and forward, plays the ball under the eyes with soft hands and has no
follow-through.
**Pose signature**
- Req: back-foot footwork: F3 ≤ −0.15 m and F1 < +0.30 m
- Req: compact and vertical: P1 between 1.0 and 3.0 T; P2 < 0.7; P4 < −0.3 T
- Sup: K2 ≤ 0.2 T (stays tall); R1 ≤ 1.2 (side-on)
- Sup: F4 ≥ +0.05 m (across toward off)
**Hardest neighbour:** a cut, where the hand path goes horizontal toward off.
**Limitations:** coaches disagree on how side-on to stay, so R1 is supporting only.

### 3.6 Cut
**Coaching definition.** Against a short ball wide of off stump. Usually the back foot
goes back and across toward off. The bat comes **horizontally** from high to low, with
arms extending at contact and the ball hit square or behind square on the off side.
*Dissent:* Michael Bevan (PitchVision) teaches a cut without the back foot going back
and across, with weight forward instead. So the footwork rule is supporting, not required.
**Pose signature**
- Req: horizontal: P2 ≥ 1.5
- Req: toward off: P3 = + (wrists travel toward off through contact)
- Sup: F3 ≤ −0.10 m and F4 ≥ +0.10 m (back and across)
- Sup: wrists are far from the body at contact (arm extension); P5 > 0 (hands stay above hips)
**Hardest neighbours:** back-foot defence (swing plane) and pull (direction).
**Limitations:** square cut vs late cut depends on timing and bat face. Being beaten by
the ball is invisible to pose.

### 3.7 Pull (hook as a sub-case)
**Coaching definition.** Against a short ball at chest or waist height. The back foot
goes back toward the stumps and inside the line. The batter **pivots on the back foot,
turns chest-on to the bowler**, and swings horizontally from off to leg. The front leg
often comes off the ground. The **hook** is the same movement for a ball above the
shoulders, with higher hands.
**Pose signature**
- Req: horizontal: P2 ≥ 1.5
- Req: toward leg: P3 = −
- Req: chest opens: R1 ≥ 1.4
- Sup: F3 ≤ −0.10 m (back foot back); W1 low (weight on back foot)
- Hook sub-split: wrist height at `t_c` above the nose → hook (*partly possible*)
**Hardest neighbour:** a sweep (also horizontal toward leg). K1 and K2 separate them.

### 3.8 Sweep
**Coaching definition.** A cross-bat front-foot shot to a full, slow ball, usually on
or outside leg stump. A long front-foot stride with a deeply bent front knee, the **back
knee dropped toward or onto the ground**, the head over or just outside the front knee,
and a horizontal swing toward the leg side.
*Variant:* some players (for example Glenn Maxwell) sweep without the back knee touching
the ground, so K1 has a band rather than requiring contact.
**Pose signature**
- Req: body very low: K2 ≥ 0.6 T **or** K1 ≤ 0.35
- Req: horizontal: P2 ≥ 1.5
- Sup: toward leg: P3 = −
- Sup: F1 ≥ +0.30 m (front-foot stride); H1 ≤ 0.5 T
**Hardest neighbour:** a pull (body height separates them).
**Limitations:** a reverse sweep flips P3 and needs its own rule (outside the 8).

---

## 4. Confidence score

For each rule: `s = sigmoid((value − threshold) / width)`, flipped for "≤" rules, with
`width` = 20% of the threshold's range. Then:
- `shot_score = (mean of required s) × (0.7 + 0.3 × mean of supporting s)`
- If any required `s` < 0.2, the shot is rejected.
- `confidence = shot_score × Q` (pose quality)

Scores are reported for every shot, not just the winner. This is a **confidence score,
not a calibrated probability**: 15 clips can't calibrate probabilities.

---

## 5. Expected feasibility (prior, before testing)

| Shot | Expected verdict | Why |
|---|---|---|
| Leave | Partly | The hand path separates it from a shot; the reason for leaving is ball information |
| Forward defence | Reliable (as a group) | Stride plus compact hands; front-foot leave is the risk |
| Front-foot drive | Reliable as a group; direction only partly | Follow-through; bat face sets the direction |
| Step-out | Reliable | Both feet travel down the pitch, a large and unusual body movement |
| Back-foot defence | Partly | Compact and back; may be confused with a cut played with short hands |
| Cut | Partly to reliable | Horizontal toward off; footwork varies by coach |
| Pull | Reliable as a group; hook only partly | Chest-on rotation plus a horizontal swing toward leg |
| Sweep | Reliable | Body lowering and knee drop are unique |

Research-only rows for the matrix (outside the 8): glance/flick (wrist turn and bat
face, likely not possible), late cut, reverse sweep, back-foot punch, cover vs straight
vs on drive.

---

## 6. Open points for your review
1. Are the threshold values sensible (0.30 m stride, 0.60 m base travel, P2 cut-offs
   0.7 / 1.5, R1 ≥ 1.4)? These are my first-principles proposals, not published numbers.
   I found no paper giving typical stride lengths for each shot.
2. Leave research is the weakest: coaching material is about judgement, not
   body movement. P1/P4/P5 rules are reasoned, not sourced.
3. The off side = image left assumption needs to be confirmed once, from the stance.
4. Do you want the hook as its own row, or as a sub-case of the pull?

---

## Sources
- Forward defence: [Wikipedia](https://en.wikipedia.org/wiki/Forward_defence_(cricket)); [ESPNcricinfo coaching: front-foot defence](https://i.imgci.com/link_to_database/INTERACTIVE/COACHING/BATTING/FRONTFOOT_DEFENCE.html); [Cricketer's Hub](https://cricketershub.com/how-to-play-the-forward-defence-the-ultimate-guide); [BBC Bitesize mirror](https://bbctodays.pages.dev/bitesize/guides/z8334j6/revision/2)
- Back-foot defence: [ESPNcricinfo coaching: back-foot defence](https://i.imgci.com/link_to_database/INTERACTIVE/COACHING/BATTING/BACKFOOT_DEFENCE.html); [Sportplan](https://www.sportplan.net/drills/Cricket/Back-foot-batting/Back-Foot-Defence.jsp); [PitchVision, back foot like Chanderpaul](https://cdn0.pitchvision.com/why-it-makes-sense-to-play-off-the-back-foot-like-chanderpaul)
- Drives: [Cricketer's Hub, cover drive](https://cricketershub.com/how-to-play-the-cover-drive-ultimate-guide); [CricHeroes, straight drive](https://blog.cricheroes.com/how-to-play-a-straight-drive-cricket.md); [Sportplan, cover drive](https://www.sportplan.net/drills/Cricket/Extras/Cover-drive-tfc006.jsp?page=1); [Sportplan, check finish](https://www.sportplan.net/drills/Cricket/features/Innovative-Drillse.jsp)
- Step-out: [Pitchero, coming down the pitch](https://pitchero.com/coaching/cricket/batting/training/coming-down-the-pitch); [PitchVision, using feet to spin](https://cdn0.pitchvision.com/using-feet-to-spin); [Wikipedia, footwork](https://en.wikipedia.org/wiki/Footwork_(cricket))
- Cut: [PitchVision, Michael Bevan](https://cdn1.pitchvision.com/how-to-play-the-cut-shot); [Crictoday](https://crictoday.com/cricket/feature-cricket/cricket-classes-how-to-play-the-cut-shot); [Sportplan](https://www.sportplan.net/drills/Cricket/Extras/Cut-shot-tfc007.jsp)
- Pull / hook: [ESPNcricinfo coaching: pull](https://i.imgci.com/link_to_database/INTERACTIVE/COACHING/BATTING/PULL.html); [Sportplan, pull shot](https://www.sportplan.net/drills/Cricket/Back-foot-batting/Pull-Shot-pullshot.jsp); [Human Kinetics, hook](https://us.humankinetics.com/blogs/excerpt/learn-the-proper-technique-to-perform-the-hook)
- Sweep: [Playo](https://blog.playo.co/sweep-and-reverse-sweep-shot-in-cricket/); [Sikana](https://sikana.tv/en/sport/cricket/sweep-shot); [ZAP Cricket](https://zapcricket.com/blogs/newsroom/sweep-shot-in-cricket); [PitchVision](https://cdn0.pitchvision.com/the-real-secrets-to-mastering-the-sweep-shot)
- Leave: [Cricketer's Hub](https://cricketershub.com/why-do-batsmen-leave-the-ball-in-cricket-and-how-to-do-it); [Warwick coaching notes](https://warwick.ac.uk/insite/staff_interest_groups/cricket/itslibcricket/training/coachescorner/captainscomments); [ESPNcricinfo, to leave or not to leave](https://www.espncricinfo.com/story/to-leave-or-not-to-leave-622586)
- Biomechanics: Taliep, Galal & Vaughan (2007), head position in the front-foot off-drive, *Sports Biomechanics* ([abstract](https://informahealthcare.com/doi/abs/10.1080/14763140701491310)); [Loughborough batting biomechanics](https://lboro.ac.uk/microsites/ssehs/biomechanics/cricket/batting.html)
- Pitch geometry: [MCC Law 7, the creases](https://www.lords.org/mcc/the-laws/the-creases); [MCC Law 8, the wickets](https://lords.org/mcc/laws/the-wickets)

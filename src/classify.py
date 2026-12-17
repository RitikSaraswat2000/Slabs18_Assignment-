"""Rule-based shot classifier (research/shot_metric_spec.md sections 2-4).

Input : outputs/metrics_rtmw/metrics.csv (default) or outputs/metrics/metrics.csv (--pose rtmpose),
        config/thresholds_v0.yaml
Output: outputs/classify_rtmw/ (or outputs/classify/)
          predictions.csv     one row per clip: label, confidence, all 8 scores
          explain/<clip>.md   every rule: value, threshold, soft score

No labels are read here. Thresholds come only from the yaml (spec + approved defaults).

How a clip is scored
  each rule      s = sigmoid((value - thr) / width), flipped for "<="; unmeasurable -> 0.5
  each shot      score = mean(req s) * (0.7 + 0.3 * mean(sup s)); rejected if any req s < 0.2
                 confidence = score * timing_factor, timing_factor = min(1, timing_ratio / 1.5)
                 (approved: the old pose-quality multiplier is dropped because RTMW-x scores
                 are not 0-1; instead a clip is flagged low_pose_quality if > 20% of its
                 action-window frames are missing)
  output label   the best shot if its confidence >= 0.6; otherwise the deepest tree
                 level (played? -> footwork -> swing plane -> compact/full) whose
                 confidence, and every level above it, is >= 0.6; otherwise "uncertain".

Usage:  python -m src.classify
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"rtmw": (ROOT / "outputs" / "metrics_rtmw" / "metrics.csv", ROOT / "outputs" / "classify_rtmw"),
           "rtmpose": (ROOT / "outputs" / "metrics" / "metrics.csv", ROOT / "outputs" / "classify")}
OUT = SOURCES["rtmw"][1]
SHOTS = ["leave", "forward_defence", "drive", "step_out", "back_foot_defence", "cut", "pull", "sweep"]
NEUTRAL = 0.5


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))


class Scorer:
    def __init__(self, cfg: dict, row: pd.Series):
        self.cfg, self.row = cfg, row
        self.dropped: dict[str, str] = {}
        self._prepare()

    # -------------------------------------------------- metric values
    def _prepare(self):
        r = self.row.copy()
        r["R1_open_T"] = r["R1_shoulder_width_T"] - r["R1_stance_shoulder_width_px"] / r["T_px"]
        self.vals = r
        ap = self.cfg["along_pitch"]
        for k in ap["metrics"]:
            v = r[k]
            if pd.notna(v) and abs(v) > ap["max_plausible_abs_m"]:
                self.dropped[k] = f"|{v:.2f}| m > {ap['max_plausible_abs_m']} m (implausible)"
        self.noise = r["F1F3_noise_m"]
        g = self.cfg.get("grip_guard")   # v1 rule 1: hands too close -> grip angle not trusted
        if g and pd.notna(r.get(g["len_metric"], np.nan)) and r[g["len_metric"]] < g["min_len_T"]:
            for k in g["metrics"]:
                self.dropped[k] = f"hands only {r[g['len_metric']]:.2f} T apart (< {g['min_len_T']})"

    def value(self, metric: str, thr: float | None = None):
        """Metric value, or None with a reason if it can't be used."""
        if metric in self.dropped:
            return None, self.dropped[metric]
        v = self.vals.get(metric, np.nan)
        if pd.isna(v):
            return None, "not measured"
        if metric in self.cfg["along_pitch"]["metrics"] and thr is not None \
                and pd.notna(self.noise) and self.noise > abs(thr):
            return None, f"stance jitter {self.noise:.2f} m > |threshold| {abs(thr)} m"
        return float(v), ""

    def width(self, metric):
        return self.cfg["widths"][self.cfg["units"][metric]]

    # -------------------------------------------------- one rule -> (s, detail rows)
    def rule(self, r) -> tuple[float, list[dict]]:
        if isinstance(r, dict) and "mean" in r:
            parts = [self.rule(x) for x in r["mean"]]
            measured = [p[0] for p in parts if p[1][0]["measured"]]
            s = float(np.mean(measured)) if measured else NEUTRAL
            rows = [dict(row, rule="(mean) " + row["rule"]) for p in parts for row in p[1]]
            rows.append({"rule": "  = mean-group", "value": "", "measured": True, "s": s, "note": ""})
            return s, rows
        if isinstance(r, dict) and "any" in r:
            parts = [self.rule(x) for x in r["any"]]
            measured = [p for p in parts if p[1][0]["measured"]]
            s = max(p[0] for p in measured) if measured else NEUTRAL
            rows = [dict(row, rule="(or) " + row["rule"]) for p in parts for row in p[1]]
            rows.append({"rule": "  = or-group (max)", "value": "", "measured": True, "s": s, "note": ""})
            return s, rows
        if r[0] == "vote":
            s, rows = self.vote(r[1])
            return s, rows + [{"rule": f"  = footwork vote '{r[1]}' (mean)", "value": "", "measured": True, "s": s, "note": ""}]
        metric, op = r[0], r[1]
        thr = r[2]
        v, why = self.value(metric, thr if op != "between" else None)
        label = f"{metric} {op} {thr}" + (f"..{r[3]}" if op == "between" else "")
        if v is None:
            return NEUTRAL, [{"rule": label, "value": "n/a", "measured": False, "s": NEUTRAL, "note": why}]
        w = self.width(metric)
        if op == ">=":
            s = sigmoid((v - thr) / w)
        elif op == "<=":
            s = sigmoid((thr - v) / w)
        elif op == "abs<=":
            s = sigmoid((thr - abs(v)) / w)
        elif op == "between":
            s = min(sigmoid((v - r[2]) / w), sigmoid((r[3] - v) / w))
        else:
            raise ValueError(op)
        return s, [{"rule": label, "value": round(v, 3), "measured": True, "s": s, "note": ""}]

    def vote(self, cls: str) -> tuple[float, list[dict]]:
        parts = [self.rule(x) for x in self.cfg["footwork_vote"][cls]]
        measured = [p[0] for p in parts if p[1][0]["measured"]]
        s = float(np.mean(measured)) if measured else NEUTRAL
        rows = [dict(row, rule=f"(vote {cls}) " + row["rule"]) for p in parts for row in p[1]]
        return s, rows

    # -------------------------------------------------- timing confidence
    def timing_factor(self) -> float:
        tc = self.cfg["timing"]
        r = self.row.get("timing_ratio", np.nan)
        return 1.0 if pd.isna(r) else float(min(1.0, r / tc["clear_ratio"]))

    def low_quality(self) -> bool:
        return bool(self.row["Q_missing_frac_shot"] > self.cfg["timing"]["low_quality_missing_frac"])

    # -------------------------------------------------- (old pose-quality factor, no longer used)
    def quality(self, rules) -> float:
        metrics = set()
        def collect(r):
            if isinstance(r, dict):
                for x in r.get("any", r.get("mean", [])):
                    collect(x)
            elif r[0] == "vote":
                for x in self.cfg["footwork_vote"][r[1]]:
                    collect(x)
            else:
                metrics.add(r[0])
        for r in rules:
            collect(r)
        groups = sorted({g for m in metrics for g in self.cfg["quality_groups"].get(m, [])})
        q = np.mean([self.row[f"Q_{g}_score"] for g in groups]) if groups else 1.0
        return float(q * (1 - self.row["Q_missing_frac_shot"]))

    # -------------------------------------------------- trajectory template match (v3)
    def traj_match(self, name: str) -> tuple[float, list[dict]]:
        tm = self.cfg.get("_templates")
        if not tm or name not in tm["shots"]:
            return NEUTRAL, []
        rows, ss = [], []
        def tg(o):
            return ("m" if o < 0 else "p") + f"{abs(o):.1f}"
        for kf in tm["shots"][name]:
            pts = ["l_hand", "r_hand"] if kf["point"] == "hands" else [kf["point"]]
            tol = kf.get("tol", tm["leave_tolerance_T"] if kf.get("ref") == "top" else tm["tolerance_T"])
            for pt in pts:
                for ax in ("x", "y"):
                    if ax not in kf:
                        continue
                    v = self.vals.get(f"TS_{pt}_{ax}_{tg(kf['t'])}", np.nan)
                    if kf.get("ref") == "top" and pd.notna(v):
                        v = v - self.vals.get(f"TS_{pt}_{ax}_p0.0", np.nan)
                    lab = f"traj {pt}.{ax} @top{kf['t']:+.1f}s expect {kf[ax]:+.1f}" + (" (vs top)" if kf.get("ref") == "top" else "")
                    if pd.isna(v):
                        rows.append({"rule": lab, "value": "n/a", "measured": False, "s": NEUTRAL, "note": "outside clip / missing"})
                        continue
                    sc_ = math.exp(-0.5 * ((v - kf[ax]) / tol) ** 2)
                    ss.append(sc_)
                    rows.append({"rule": lab, "value": round(float(v), 2), "measured": True, "s": sc_, "note": f"tol {tol}"})
        return (float(np.mean(ss)) if ss else NEUTRAL), rows

    # -------------------------------------------------- one shot
    def shot(self, name: str) -> dict:
        spec = self.cfg["shots"][name]
        sc = self.cfg["scoring"]
        req = [self.rule(r) for r in spec["req"]]
        sup = [self.rule(r) for r in spec.get("sup", [])]
        req_s = [x[0] for x in req]
        sup_s = [x[0] for x in sup]
        score = float(np.mean(req_s)) * (sc["sup_base"] + sc["sup_weight"] * (float(np.mean(sup_s)) if sup_s else 1.0))
        rule_score = score
        traj_s, traj_rows = self.traj_match(name)
        w = self.cfg.get("trajectory_weight", 0.0)
        score = (1 - w) * rule_score + w * traj_s
        rejected = min(req_s) < sc["reject_if_any_req_below"]
        q = self.timing_factor()
        use_reject = sc.get("use_rejection", True)
        conf = 0.0 if (rejected and use_reject) else score * q
        return {"score": score, "Q": q, "confidence": conf, "rejected": rejected,
                "req": req, "sup": sup, "rule_score": rule_score, "traj_score": traj_s, "traj": traj_rows}


def classify_row(cfg, row) -> tuple[dict, str]:
    S = Scorer(cfg, row)
    shots = {n: S.shot(n) for n in SHOTS}
    th = cfg["scoring"]["report_threshold"]

    # tree levels
    lv = shots["leave"]
    levels = []
    tf = S.timing_factor()
    played_c = (1 - lv["score"]) * tf
    levels.append(("played" if played_c >= lv["confidence"] else "leave",
                   max(played_c, lv["confidence"])))
    votes = {c: S.vote(c)[0] for c in cfg["footwork_vote"]}
    fw = max(votes, key=votes.get)
    levels.append((f"{fw} footwork", votes[fw] * tf))
    planes = {k: S.rule(r)[0] for k, r in cfg["tree"]["swing_plane"].items()}
    pl = max(planes, key=planes.get)
    levels.append((f"{pl} bat", planes[pl] * tf))
    if pl == "vertical":
        ext = {"compact": float(np.mean([S.rule(r)[0] for r in cfg["tree"]["extent"]["compact"]])),
               "full": S.rule(cfg["tree"]["extent"]["full"])[0]}
        e = max(ext, key=ext.get)
        levels.append((e, ext[e] * tf))

    ranked = sorted(SHOTS, key=lambda n: shots[n]["confidence"], reverse=True)
    best, second = ranked[0], ranked[1]
    best_c = shots[best]["confidence"]
    if best_c >= th:
        label, label_conf, depth = best, best_c, "shot"
    else:
        path = []
        for name, c in levels:
            if c < th or (path and path[0] == "leave"):
                break
            path.append(name)
        label = " / ".join(path) if path else "uncertain"
        label_conf = min(c for _, c in levels[:len(path)]) if path else levels[0][1]
        depth = f"level {len(path)}" if path else "none"
    if best == "pull" or label == "pull":
        hs, _ = S.rule(cfg["hook"]["rule"])
        hook = hs >= 0.5
    else:
        hook = None

    out = {"clip": row["clip"], "label": label, "label_confidence": round(label_conf, 3),
           "label_depth": depth, "best_shot": best, "best_shot_conf": round(best_c, 3),
           "second_shot": second, "second_shot_conf": round(shots[second]["confidence"], 3),
           "pull_is_hook": hook,
           "timing_ratio": row.get("timing_ratio", np.nan), "timing_factor": round(tf, 3),
           "low_pose_quality": S.low_quality(),
           "tree_path": " > ".join(f"{n} ({c:.2f})" for n, c in levels),
           "dropped_metrics": "; ".join(f"{k}: {v}" for k, v in S.dropped.items())}
    for n in SHOTS:
        out[f"conf_{n}"] = round(shots[n]["confidence"], 3)
    for n in SHOTS:
        out[f"traj_{n}"] = round(shots[n]["traj_score"], 3)
    for n in SHOTS:
        out[f"rejected_{n}"] = shots[n]["rejected"]
    return out, explain(row["clip"], out, shots, levels, votes, S)


def explain(clip, out, shots, levels, votes, S) -> str:
    L = [f"# {clip}: {out['label']} (confidence {out['label_confidence']}, {out['label_depth']})", ""]
    L += [f"- Best shot: **{out['best_shot']}** {out['best_shot_conf']}; second: {out['second_shot']} {out['second_shot_conf']}",
          f"- Tree: {out['tree_path']}",
          f"- Footwork vote: " + ", ".join(f"{k} {v:.2f}" for k, v in votes.items()),
          f"- Contact t_c = {S.row['t_contact_s']} s; along-pitch stance jitter {S.noise} m"]
    if out["dropped_metrics"]:
        L.append(f"- Dropped as implausible: {out['dropped_metrics']}")
    if out["pull_is_hook"] is not None:
        L.append(f"- Pull sub-case hook: {out['pull_is_hook']}")
    L.append(f"- Action window {S.row.get('t_window_start_s')}-{S.row.get('t_window_end_s')} s; timing ratio "
             f"{out['timing_ratio']} -> timing factor {out['timing_factor']}; low pose quality: {out['low_pose_quality']}")
    L += ["", "## All shots", "", "score = (1-w) x rule score + w x trajectory match; confidence = score x timing factor", "",
          "| shot | rule score | trajectory match | score | timing factor | confidence | rejected |", "|---|---|---|---|---|---|---|"]
    for n in sorted(SHOTS, key=lambda n: shots[n]["confidence"], reverse=True):
        x = shots[n]
        L.append(f"| {n} | {x['rule_score']:.3f} | {x['traj_score']:.3f} | {x['score']:.3f} | {x['Q']:.3f} | {x['confidence']:.3f} | {'yes' if x['rejected'] else ''} |")
    L.append("")
    for n in SHOTS:
        x = shots[n]
        L += [f"## {n}", "", "| kind | rule | value | s | note |", "|---|---|---|---|---|"]
        for kind, parts in (("req", x["req"]), ("sup", x["sup"]), ("traj", [(None, x["traj"])])):
            for _, rows in parts:
                for r in rows:
                    flag = " ⚠" if kind == "req" and r["s"] < 0.2 and not r["rule"].startswith("(") else ""
                    L.append(f"| {kind} | {r['rule']} | {r['value']} | {r['s']:.2f}{flag} | {r['note']} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="rtmw", choices=list(SOURCES))
    ap.add_argument("--rules", default="v1", help="config/thresholds_<rules>.yaml")
    ap.add_argument("--argmax", action="store_true",
                    help="no 0.6 bar and no rejection: the rank-1 shot is always the answer")
    args = ap.parse_args()
    global OUT
    src, OUT = SOURCES[args.pose]
    OUT = OUT / args.rules
    cfg = yaml.safe_load((ROOT / "config" / f"thresholds_{args.rules}.yaml").read_text())
    if cfg.get("trajectory_templates"):
        cfg["_templates"] = yaml.safe_load((ROOT / cfg["trajectory_templates"]).read_text())
    if args.argmax:   # user decision: the rank-1 shot is the answer; no 0.6 bar, no rejection
        cfg["scoring"]["report_threshold"] = 0.0
        cfg["scoring"]["use_rejection"] = False
        OUT = OUT.with_name(OUT.name + "_argmax")
    df = pd.read_csv(src)
    (OUT / "explain").mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in df.iterrows():
        out, md = classify_row(cfg, row)
        (OUT / "explain" / f"{row['clip']}.md").write_text(md)
        rows.append(out)
        print(f"{out['clip']}: {out['label']:<34} {out['label_confidence']:.2f}  timing x{out['timing_factor']:.2f}  "
              f"best={out['best_shot']} {out['best_shot_conf']:.2f}  2nd={out['second_shot']} {out['second_shot_conf']:.2f}")
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()

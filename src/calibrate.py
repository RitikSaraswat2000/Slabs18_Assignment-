"""Ground-plane calibration for each camera setup.

Reads the hand-picked points in calib/setup_<S>.yaml, fits an image->ground
homography, and writes:
  calib/setup_<S>_H.json              homography + accuracy report
  outputs/calibration/setup_<S>_overlay.png        full frame with projected pitch lines
  outputs/calibration/setup_<S>_overlay_batter.png zoom on the batter's end

Usage:  python -m src.calibrate            (both setups)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "calibration"


def load_setups() -> dict:
    return yaml.safe_load((ROOT / "config" / "setups.yaml").read_text())


def frame_at(clip: str, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {idx} of {clip}")
    return img


def correspondences(cal: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Picked stump bases plus derived points on the near popping crease."""
    pts = cal["points"]
    img, world, names = [], [], []
    for name, p in pts.items():
        img.append(p["img"]); world.append(p["world"]); names.append(name)

    # Near popping crease: intersect the horizontal image line y = yc with each
    # image line joining a near stump base to the far stump base of the same X.
    yc = cal["near_popping_crease_y"]
    Yc = cal["near_popping_crease_world_Y"]
    for side in ("off", "middle", "leg"):
        n, f = pts.get(f"near_{side}_stump_base"), pts.get(f"far_{side}_stump_base")
        if n is None or f is None:
            continue
        (xn, yn), (xf, yf) = n["img"], f["img"]
        t = (yn - yc) / (yn - yf)
        img.append([xn + t * (xf - xn), yc])
        world.append([n["world"][0], Yc])
        names.append(f"near_popping_crease_{side}(derived)")
    return np.float64(img), np.float64(world), names


def fit(img: np.ndarray, world: np.ndarray) -> np.ndarray:
    H, _ = cv2.findHomography(img, world, method=0)  # least squares over all points
    return H


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def local_resolution(H: np.ndarray, at_img: tuple[float, float]) -> dict:
    """Metres moved on the ground per 1 px image step, at an image point."""
    p = np.float64([at_img])
    base = apply(H, p)[0]
    dx = apply(H, p + [1, 0])[0] - base
    dy = apply(H, p + [0, 1])[0] - base
    return {
        "cm_per_px_image_x": float(np.hypot(*dx) * 100),
        "cm_per_px_image_y": float(np.hypot(*dy) * 100),
        "along_pitch_cm_per_px_image_y": float(abs(dy[1]) * 100),
        "across_pitch_cm_per_px_image_x": float(abs(dx[0]) * 100),
    }


def draw_world_line(img, Hinv, a, b, color, thick=2, n=60):
    seg = np.linspace(a, b, n)
    pix = apply(Hinv, seg)
    cv2.polylines(img, [np.int32(np.round(pix))], False, color, thick, cv2.LINE_AA)


def overlay(frame, H, img_pts, names, crop_box) -> tuple[np.ndarray, np.ndarray]:
    Hinv = np.linalg.inv(H)
    vis = frame.copy()
    W_RET = 1.32  # return crease half-spacing (Law 7)
    cyan, yellow, magenta, white = (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 255)

    # Centre line and the two outer-stump lines down the whole pitch
    for X, col in ((0.0, white), (0.096, cyan), (-0.096, cyan)):
        draw_world_line(vis, Hinv, (X, -1.5), (X, 20.12), col, 1)
    # Batter end (predicted: these lines are NOT painted / visible)
    draw_world_line(vis, Hinv, (-W_RET, 0.0), (W_RET, 0.0), yellow, 2)          # bowling crease
    draw_world_line(vis, Hinv, (-2.0, 1.22), (2.0, 1.22), yellow, 2)            # popping crease
    for X in (-W_RET, W_RET):
        draw_world_line(vis, Hinv, (X, -1.22), (X, 1.22), yellow, 2)          # return creases
    for Y in (2.0, 3.0, 4.0, 5.0):                                            # 1 m ticks toward bowler
        draw_world_line(vis, Hinv, (-0.5, Y), (0.5, Y), magenta, 1)
    # Near end (visible: should sit on the painted lines)
    draw_world_line(vis, Hinv, (-1.5, 20.12), (1.5, 20.12), yellow, 2)
    draw_world_line(vis, Hinv, (-1.5, 18.90), (1.5, 18.90), yellow, 2)

    for (x, y), name in zip(img_pts, names):
        col = (0, 0, 255) if "derived" not in name else (0, 165, 255)
        cv2.circle(vis, (int(round(x)), int(round(y))), 5, col, 2, cv2.LINE_AA)

    x0, y0, x1, y1 = crop_box
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.putText(vis, "pose crop box", (x0 + 4, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    zoom = cv2.resize(vis[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return vis, zoom


def calibrate(setup: str, info: dict) -> dict:
    cal = yaml.safe_load((ROOT / info["calib"]).read_text())
    src = cal["source_frame"]
    frame = frame_at(src["clip"], src["frame"])

    img_pts, world_pts, names = correspondences(cal)
    H = fit(img_pts, world_pts)
    Hinv = np.linalg.inv(H)

    world_hat = apply(H, img_pts)
    img_hat = apply(Hinv, world_pts)
    per_point = [
        {
            "point": n,
            "img": [round(float(v), 1) for v in i],
            "world": [round(float(v), 3) for v in w],
            "reproj_err_px": round(float(np.hypot(*(ih - i))), 2),
            "ground_err_cm": round(float(np.hypot(*(wh - w)) * 100), 1),
        }
        for n, i, w, ih, wh in zip(names, img_pts, world_pts, img_hat, world_hat)
    ]

    # Resolution where the batter stands (far middle stump base, and 1 m in front of it)
    batter_px = apply(Hinv, np.float64([[0.0, 0.0], [0.0, 1.0]]))
    res = {
        "at_far_stumps": local_resolution(H, tuple(batter_px[0])),
        "at_1m_in_front_of_far_stumps": local_resolution(H, tuple(batter_px[1])),
    }

    # Sensitivity: far stump base height is uncertain by about +-3 px. Refit with the
    # far points moved and report how the along-pitch scale at the batter end changes.
    sens = {}
    for dy in (-3.0, 3.0):
        moved = img_pts.copy()
        for k, n in enumerate(names):
            if n.startswith("far_"):
                moved[k, 1] += dy
        H2 = fit(moved, world_pts)
        r2 = local_resolution(H2, tuple(batter_px[0]))
        sens[f"far_base_y{dy:+.0f}px"] = round(r2["along_pitch_cm_per_px_image_y"], 1)

    OUT.mkdir(parents=True, exist_ok=True)
    vis, zoom = overlay(frame, H, img_pts, names, cal["crop_box"])
    cv2.imwrite(str(OUT / f"setup_{setup}_overlay.png"), vis)
    cv2.imwrite(str(OUT / f"setup_{setup}_overlay_batter.png"), zoom)

    report = {
        "setup": setup,
        "source_frame": src,
        "H_image_to_ground": H.tolist(),
        "points": per_point,
        "resolution": res,
        "along_pitch_cm_per_px_sensitivity": sens,
        "crop_box": cal["crop_box"],
    }
    (ROOT / "calib" / f"setup_{setup}_H.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    setups = load_setups()["setups"]
    for s, info in setups.items():
        r = calibrate(s, info)
        print(f"\n=== Setup {s} (from {r['source_frame']['clip']} frame {r['source_frame']['frame']}) ===")
        print(f"{'point':40s} {'reproj px':>9s} {'ground cm':>9s}")
        for p in r["points"]:
            print(f"{p['point']:40s} {p['reproj_err_px']:9.2f} {p['ground_err_cm']:9.1f}")
        a = r["resolution"]["at_far_stumps"]
        print(f"Resolution at batter's stumps: across {a['across_pitch_cm_per_px_image_x']:.1f} cm/px, "
              f"along {a['along_pitch_cm_per_px_image_y']:.1f} cm/px")
        print(f"Along-pitch cm/px if far bases are off by -3/+3 px: {r['along_pitch_cm_per_px_sensitivity']}")


if __name__ == "__main__":
    main()

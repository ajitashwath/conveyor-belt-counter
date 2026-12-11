"""One-time camera calibration: four belt-plane clicks -> metric top-down view.

What it produces
----------------
A homography H that maps camera pixels to a rectified ("bird's eye") view of the belt
plane.  In that view the belt is a rectangle, and a pixel is a fixed length in metres,
so distances and speeds measured there are metric.

The one known length
--------------------
A homography removes perspective, but it cannot know the real size of the scene.
Clicking four corners of the belt gives shape, not scale.  So the script asks for the
belt width in cm (the near edge you clicked).  Scale = belt_width_metres /
belt_width_rectified_pixels.

The belt length along the belt is the second dimension of the rectangle.  If you know
it (a seam to seam distance, a painted mark), give it and the aspect is exact.  If you
do not, the script estimates it from the mean pixel length of the two long edges.  That
estimate assumes the pixel scale is roughly the same along the belt as across it, which
holds for the "slightly off-angle" fixed cameras this tool is built for.  Speed only
depends on the along-belt scale being consistent, so a small aspect error is harmless
for the speed readout; it would only size the objects slightly wrong.

Usage
-----
    python calibrate.py --source data/synthetic/clip.mp4
    python calibrate.py --source rtsp://user:pass@10.0.0.5/stream1
    python calibrate.py --source clip.mp4 --points 135,500,835,480,690,62,270,80 \
        --width-cm 60 --length-cm 300     # no GUI, good for servers

Click order (in the GUI): near-left, near-right, far-right, far-left, where "near" is
the edge of the belt closest to the camera.  Right-click or press ESC to cancel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
class Rectifier:
    """Camera pixels <-> rectified belt metres, built from a config dict."""

    def __init__(self, calibration: dict):
        self.image_points = np.asarray(calibration["image_points"], dtype=np.float32).reshape(4, 2)
        self.width_m = float(calibration["belt_width_m"])
        self.length_m = float(calibration.get("belt_length_m") or self._estimate_length_m())
        self.px_per_m = float(calibration.get("px_per_m", 300))

        self.w_px = max(8, int(round(self.width_m * self.px_per_m)))
        self.h_px = max(8, int(round(self.length_m * self.px_per_m)))

        # Destination corners: near-left, near-right, far-right, far-left.
        # Rectified y = 0 is the near edge, y = length_m is the far edge, which matches
        # the count direction in config.json (belt moves away from the camera).
        dst = np.array(
            [[0, 0], [self.w_px, 0], [self.w_px, self.h_px], [0, self.h_px]], dtype=np.float32
        )
        self.H = cv2.getPerspectiveTransform(self.image_points, dst)
        self.H_inv = np.linalg.inv(self.H)

    # ---- the estimate used when no belt length is supplied ----------------------------
    def _estimate_length_m(self) -> float:
        p = self.image_points
        near = np.linalg.norm(p[1] - p[0])
        far = np.linalg.norm(p[2] - p[3])
        left = np.linalg.norm(p[3] - p[0])
        right = np.linalg.norm(p[2] - p[1])
        if near < 1e-6:
            return 1.0
        px_per_m = near / max(self.width_m, 1e-6)
        return float((left + right) / 2.0 / px_per_m)

    # ---- transforms -------------------------------------------------------------------
    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, self.H, (self.w_px, self.h_px), flags=cv2.INTER_LINEAR)

    def to_rect(self, x: float, y: float) -> tuple[float, float]:
        """Camera pixel -> rectified metres."""
        v = self.H @ np.array([x, y, 1.0])
        return float(v[0] / v[2] / self.px_per_m), float(v[1] / v[2] / self.px_per_m)

    def to_image(self, xm: float, ym: float) -> tuple[int, int]:
        """Rectified metres -> camera pixel."""
        v = self.H_inv @ np.array([xm * self.px_per_m, ym * self.px_per_m, 1.0])
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    def box_to_image(self, box_m: np.ndarray) -> np.ndarray:
        """Rectified box (x1,y1,x2,y2 metres) -> camera polygon (4x2 int)."""
        x1, y1, x2, y2 = box_m
        pts = [self.to_image(x1, y1), self.to_image(x2, y1), self.to_image(x2, y2), self.to_image(x1, y2)]
        return np.array(pts, dtype=np.int32)

    def describe(self) -> str:
        return (
            f"rectified {self.w_px}x{self.h_px} px, "
            f"{self.width_m:.2f} m x {self.length_m:.2f} m, "
            f"{self.px_per_m:.0f} px/m"
        )


# --------------------------------------------------------------------------------------
# Interactive clicking
# --------------------------------------------------------------------------------------
def click_points(source: str, max_width: int = 1280) -> list[list[int]]:
    """Show the first frame and collect four clicks in the required order."""
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read a frame from {source}")

    if frame.shape[1] > max_width:
        s = max_width / frame.shape[1]
        frame = cv2.resize(frame, None, fx=s, fy=s)
    display = frame.copy()
    clicks: list[list[int]] = []
    labels = ["near-left", "near-right", "far-right", "far-left"]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append([x, y])
            cv2.circle(display, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(display, labels[len(clicks) - 1], (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if len(clicks) > 1:
                cv2.line(display, tuple(clicks[-2]), (x, y), (0, 255, 0), 2)
            if len(clicks) == 4:
                cv2.line(display, tuple(clicks[-1]), tuple(clicks[0]), (0, 255, 0), 2)
            cv2.imshow("calibrate", display)
        if event == cv2.EVENT_RBUTTONDOWN:
            cv2.destroyAllWindows()

    print("Click 4 points in this order: near-left, near-right, far-right, far-left.")
    print("ESC cancels.")
    cv2.namedWindow("calibrate", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("calibrate", on_mouse)
    cv2.imshow("calibrate", display)
    while True:
        if cv2.waitKey(30) == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled.")
        if len(clicks) == 4 and cv2.waitKey(30) == 13:  # Enter accepts
            break
        if len(clicks) == 4 and not cv2.getWindowProperty("calibrate", cv2.WND_PROP_VISIBLE):
            break
    cv2.destroyAllWindows()
    # Undo the display resize so the points are in source pixels.
    sx = 1.0
    if frame.shape[1] != display.shape[1]:
        sx = frame.shape[1] / display.shape[1]
    return [[int(round(p[0] * sx)), int(round(p[1] * sx))] for p in clicks]


# --------------------------------------------------------------------------------------
def load_config(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Belt-plane calibration for the conveyor monitor.")
    ap.add_argument("--source", default="data/synthetic/clip.mp4", help="video file or RTSP URL")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--points", default=None, help="8 numbers: x1,y1,x2,y2,x3,y3,x4,y4")
    ap.add_argument("--width-cm", type=float, default=None, help="belt width across the belt")
    ap.add_argument("--length-cm", type=float, default=None, help="visible belt length (optional)")
    ap.add_argument("--px-per-m", type=float, default=300.0)
    ap.add_argument("--out-video", default=None, help="write the rectified frame for a visual check")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.points:
        vals = [float(v) for v in args.points.split(",")]
        if len(vals) != 8:
            raise SystemExit("--points needs exactly 8 numbers.")
        points = [[int(round(vals[i])), int(round(vals[i + 1]))] for i in range(0, 8, 2)]
    else:
        points = click_points(args.source)

    width_cm = args.width_cm
    if width_cm is None:
        raw = input("Belt width in cm (the near edge you clicked): ").strip()
        width_cm = float(raw)

    length_cm = args.length_cm
    if length_cm is None:
        raw = input("Visible belt length in cm (press Enter to estimate): ").strip()
        length_cm = float(raw) if raw else None

    calib = {
        "image_points": points,
        "belt_width_m": round(width_cm / 100.0, 4),
        "px_per_m": args.px_per_m,
    }
    if length_cm:
        calib["belt_length_m"] = round(length_cm / 100.0, 4)

    rect = Rectifier(calib)
    if "belt_length_m" not in calib:
        calib["belt_length_m"] = round(rect.length_m, 4)
        rect = Rectifier(calib)
    print("Calibration:", rect.describe())

    cfg.setdefault("source", args.source)
    cfg["calibration"] = calib
    cfg.setdefault("belt_speed", {
        "strip_y_m": [0.05, max(0.06, round(rect.length_m - 0.05, 3))],
        "band_len_m": 0.32, "max_mps": 2.0, "tau_s": 0.10, "deadband_mps": 0.006,
    })
    cfg.setdefault("detector", {
        "mode": "auto", "model_path": "models/yolov8n.onnx", "input_size": [640, 360],
        "run_every": 1, "conf_threshold": 0.35, "iou_threshold": 0.5, "class_filter": [],
        "min_area_m2": 0.0015, "hsv_saturation_min": 70, "hsv_value_delta": 28,
        "split_touching": True,
    })
    cfg.setdefault("tracker", {
        "high_conf": 0.5, "low_conf": 0.12, "match_iou": 0.25, "gate_m": 0.12,
        "min_hits": 3, "max_age_s": 0.4, "speed_window_s": 0.4,
    })
    cfg.setdefault("counting", {
        "line_y_m": round(rect.length_m * 0.7, 3), "direction": 1,
        "band_m": 0.035, "min_hits": 6, "min_age_s": 0.25,
    })
    cfg.setdefault("overlay", {"show": True, "rect_panel": True, "write_video": True})

    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved {args.config}.  Counting line at y = {cfg['counting']['line_y_m']} m.")

    # Optional visual check: the rectified belt must look rectangular and upright.
    if args.out_video:
        cap = cv2.VideoCapture(args.source)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit("Cannot read a frame for the rectified check.")
        rect_img = rect.warp(frame)
        os.makedirs(os.path.dirname(args.out_video) or ".", exist_ok=True)
        cv2.imwrite(args.out_video, rect_img)
        print(f"Rectified sample written to {args.out_video}")


if __name__ == "__main__":
    main()

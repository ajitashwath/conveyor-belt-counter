"""Synthetic conveyor generator with exact ground truth.

Why it exists
-------------
A take-home camera demo needs numbers, not just a nice video.  This module renders a
conveyor seen by a fixed, slightly off-angle camera and writes the truth next to it:

  * the belt speed at every real capture time (m/s),
  * how many objects crossed the counting line,
  * each object's true speed (some objects are given 12 % slip on purpose).

It also makes the hard cases, on purpose:
  * objects that touch each other,
  * uneven gaps, so a frame-count pipeline drifts behind,
  * a slowdown, a full stop for 2 s, then a ramp back up,
  * a real-time timestamp file with gaps (simulated dropped frames) while the video
    itself is written at a constant frame rate.  A pipeline that divides by frame
    counts instead of timestamps will be visibly wrong on this clip.
  * lighting drift plus flicker.

Rendering works in the rectified plane first (top-down, metres -> pixels), then a
homography warps that plane into the camera view.  The same four belt corners are
written to config.json, so the pipeline's own rectification is exact and any speed
error you see comes from the pipeline, not from calibration.

Usage:
    python synthetic.py --out data/synthetic            # 20 s, 25 fps, 0.6 x 3.0 m belt
    python synthetic.py --out data/synthetic --seed 7 --duration 30
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# Scene constants.  Metres everywhere except the camera pixels.
# --------------------------------------------------------------------------------------
CAM_W, CAM_H = 960, 540
PX_PER_M = 300            # rectified resolution: 300 px = 1 m
BELT_W_M = 0.60           # belt width, the one known length for calibration
BELT_L_M = 3.00           # visible belt length
LINE_Y_M = 2.10           # counting line, in rectified metres from the near edge

# Fixed, slightly off-angle camera.  Order: near-left, near-right, far-right, far-left.
BELT_CORNERS_PX = [(135, 500), (835, 480), (690, 62), (270, 80)]

# Colours in BGR.  Bright objects on a dark belt: a colour/contrast detector can win.
PALETTE = [
    (58, 72, 196),    # red-ish box
    (72, 176, 82),    # green box
    (232, 168, 60),   # blue bottle crate
    (70, 200, 235),   # yellow pack
    (190, 120, 220),  # magenta tray
    (240, 240, 235),  # white carton
    (60, 120, 240),   # orange sachet
]


def belt_speed_at(t: float) -> float:
    """True belt speed (m/s) at time t.  Slowdown, full stop, then ramp up."""
    if t < 3.0:
        return 0.40
    if t < 5.0:                                  # 3-5 s: ramp down to a stop
        return 0.40 * (1.0 - (t - 3.0) / 2.0)
    if t < 7.0:                                  # 5-7 s: stopped
        return 0.0
    if t < 8.6:                                  # 7-8.6 s: ramp up
        return 0.50 * (t - 7.0) / 1.6
    return 0.50


# --------------------------------------------------------------------------------------
@dataclass
class SynthObject:
    s: float            # world y at t=0 (metres). Negative = still before the belt.
    x: float            # world x centre across the belt (metres)
    w: float            # across the belt
    h: float            # along the belt
    colour: tuple
    slip: float = 1.0   # 1.0 = locked to the belt, <1 = slipping on it
    obj_id: int = 0


def build_objects(rng: np.random.Generator) -> list[SynthObject]:
    """Lay objects out along the belt with uneven gaps and a few touching pairs."""
    # Gap in metres ahead of each object.  0.0 means the next object touches it.
    gaps = [0.95, 0.0, 0.0, 1.35, 0.22, 0.0, 1.10, 0.0, 0.65, 1.55, 0.0, 0.40]
    objs: list[SynthObject] = []
    s = 3.35                       # start near the far edge, then walk backwards
    k = 0
    while s > -7.0:
        w = float(rng.uniform(0.11, 0.22))
        h = float(rng.uniform(0.11, 0.26))
        colour = PALETTE[k % len(PALETTE)]
        # Objects are spread across the belt, not stacked on one edge.  Keep them
        # inside the belt with a small margin.
        x = float(rng.uniform(0.05 + w / 2, BELT_W_M - 0.05 - w / 2))
        objs.append(SynthObject(s=s, x=x, w=w, h=h, colour=colour, obj_id=k + 1))
        gap = gaps[k % len(gaps)]
        s -= (h / 2.0 + gap + 0.13)   # next object centre, walking towards the near edge
        k += 1
    # One object slips on purpose so the relative-speed flag has something to find.
    if len(objs) > 6:
        objs[6].slip = 0.88
    objs.reverse()
    for i, o in enumerate(objs):
        o.obj_id = i + 1
    return objs


# --------------------------------------------------------------------------------------
# Belt texture
# --------------------------------------------------------------------------------------
def make_belt_texture(rng: np.random.Generator) -> np.ndarray:
    """A tile that scrolls with the belt.  Texture is what phase correlation needs."""
    w = int(BELT_W_M * PX_PER_M)
    h = int(BELT_L_M * PX_PER_M * 4)
    base = np.full((h, w, 3), 78, dtype=np.float32)
    base += rng.normal(0, 5.0, (h, w, 3)).astype(np.float32)          # rubber grain
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    base += (xx * 12.0)                                               # light from the left
    tex = np.clip(base, 0, 255).astype(np.uint8)

    # Cross seams every 0.30 m: strong, periodic, vertical-ish features.
    step = int(0.30 * PX_PER_M)
    for y in range(0, h, step):
        cv2.line(tex, (0, y), (w, y), (38, 38, 38), 3)
        cv2.line(tex, (0, y + 3), (w, y + 3), (84, 84, 84), 2)
    # Longitudinal ridges (run along the belt direction).
    for x in range(int(0.03 * PX_PER_M), w, max(1, int(0.075 * PX_PER_M))):
        cv2.line(tex, (x, 0), (x, h), (70, 70, 70), 2)
        cv2.line(tex, (x + 1, 0), (x + 1, h), (52, 52, 52), 1)
    # Dirt blobs, fixed to the belt.
    for _ in range(90):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(tex, (cx, cy), int(rng.integers(1, 4)), (48, 50, 52), -1)
    return tex


def sample_belt(tex: np.ndarray, travel_m: float) -> np.ndarray:
    """Cut the visible window from the scrolling texture.  travel_m = belt distance."""
    h, w = tex.shape[:2]
    H = int(BELT_L_M * PX_PER_M)
    # The belt surface moves towards +y, so the sampled window moves towards -y.
    start = int(round(-travel_m * PX_PER_M)) % h
    idx = (start + np.arange(H)) % h
    return tex[idx]


# --------------------------------------------------------------------------------------
# Objects and scene
# --------------------------------------------------------------------------------------
def draw_object(img: np.ndarray, obj: SynthObject, y_m: float, rng: np.random.Generator) -> None:
    """Draw one object in the top-down plane.  y_m is the object centre."""
    ppm = PX_PER_M
    cx = int(obj.x * ppm)                             # across-belt centre, in metres
    cy = int(y_m * ppm)
    hw, hh = int(obj.w * ppm / 2), int(obj.h * ppm / 2)
    if cy + hh < 0 or cy - hh > img.shape[0]:
        return

    # Soft shadow, offset to the right: gives the classical detector a real edge.
    # The blend is done on a small region only -- never on the whole belt.
    pad = 14
    rx1, ry1 = max(0, cx - hw - pad), max(0, cy - hh - pad)
    rx2, ry2 = min(img.shape[1], cx + hw + pad), min(img.shape[0], cy + hh + pad)
    if rx2 > rx1 and ry2 > ry1:
        roi = img[ry1:ry2, rx1:rx2]
        shadow = roi.copy()
        cv2.ellipse(shadow, (cx + 6 - rx1, cy + 8 - ry1), (hw + 3, hh + 3), 0, 0, 360, (18, 18, 18), -1)
        roi[:] = cv2.addWeighted(shadow, 0.40, roi, 0.60, 0)

    x1, y1 = max(cx - hw, 0), max(cy - hh, 0)
    x2, y2 = min(cx + hw, img.shape[1] - 1), min(cy + hh, img.shape[0] - 1)
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(img, (x1, y1), (x2, y2), obj.colour, -1)
    # Top-left highlight and darker border: not flat colour, so it looks physical.
    cv2.rectangle(img, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), tuple(int(c * 1.18) % 256 for c in obj.colour), 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), tuple(int(c * 0.55) for c in obj.colour), 2)
    if obj.h > 0.16:
        yy = int((y1 + y2) / 2)
        cv2.line(img, (x1 + 4, yy), (x2 - 4, yy), tuple(int(c * 0.8) for c in obj.colour), 2)
        # A barcode-ish patch: texture that survives compression.
        for k in range(4):
            bx = x1 + 5 + k * 4
            cv2.line(img, (bx, yy + 4), (bx, min(yy + 12, y2 - 2)), (35, 35, 35), 1)


def make_background(rng: np.random.Generator) -> np.ndarray:
    """Static factory floor.  Fixed camera, so this never changes."""
    bg = np.zeros((CAM_H, CAM_W, 3), np.uint8)
    for y in range(CAM_H):
        v = 46 + int(22 * (y / CAM_H))
        bg[y, :] = (v, v + 2, v + 5)
    bg = np.clip(bg + rng.normal(0, 3, bg.shape), 0, 255).astype(np.uint8)

    # Side rails along the belt, drawn in camera space.
    quad = np.array(BELT_CORNERS_PX, np.int32)
    left = np.array([quad[0], quad[3]], np.int32)
    right = np.array([quad[1], quad[2]], np.int32)
    cv2.polylines(bg, [left], False, (120, 125, 130), 9, cv2.LINE_AA)
    cv2.polylines(bg, [right], False, (120, 125, 130), 9, cv2.LINE_AA)
    cv2.polylines(bg, [left], False, (78, 82, 88), 3, cv2.LINE_AA)
    cv2.polylines(bg, [right], False, (78, 82, 88), 3, cv2.LINE_AA)

    # Static clutter in the corners: cameras, hoses, a pallet.  Objects for the
    # pipeline to ignore, outside the belt area.
    cv2.rectangle(bg, (10, 40), (95, 150), (70, 78, 88), -1)
    cv2.rectangle(bg, (18, 55), (88, 145), (55, 60, 70), 2)
    cv2.circle(bg, (900, 450), 34, (60, 65, 72), -1)
    cv2.circle(bg, (900, 450), 34, (95, 100, 108), 3)
    return bg


# --------------------------------------------------------------------------------------
# Camera transform
# --------------------------------------------------------------------------------------
def world_to_camera_matrix() -> np.ndarray:
    """Homography: top-down belt image in *pixels* -> camera pixels.

    The rendered plane is at PX_PER_M, so its corners are (0,0)..(w_px,h_px).  Using
    metres here would silently scale the plane by 1/300 and destroy the texture.
    """
    w_px = BELT_W_M * PX_PER_M
    h_px = BELT_L_M * PX_PER_M
    src = np.array([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]], dtype=np.float32)
    dst = np.array(BELT_CORNERS_PX, dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def render_frame(
    t: float,
    travel_m: float,
    objs: list[SynthObject],
    tex: np.ndarray,
    bg: np.ndarray,
    H: np.ndarray,
    rng: np.random.Generator,
    travel_per_object=None,
) -> np.ndarray:
    """Render one camera frame at real time t and belt travel `travel_m`."""
    plane = sample_belt(tex, travel_m).copy()

    for o in objs:
        dist = travel_m if travel_per_object is None else travel_per_object(o, travel_m)
        y = o.s + dist
        if -0.4 < y < BELT_L_M + 0.4:
            draw_object(plane, o, y, rng)

    # Slight blur: a real lens is never perfectly sharp.
    plane = cv2.GaussianBlur(plane, (3, 3), 0.6)

    warped = cv2.warpPerspective(plane, H, (CAM_W, CAM_H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(
        np.full(plane.shape[:2], 255, np.uint8), H, (CAM_W, CAM_H), flags=cv2.INTER_NEAREST
    )
    mask = cv2.GaussianBlur(mask, (5, 5), 1.0).astype(np.float32) / 255.0
    frame = bg.astype(np.float32) * (1 - mask[..., None]) + warped.astype(np.float32) * mask[..., None]

    # Lighting: slow drift (clouds / lamps warming) plus fast flicker.
    gain = 1.0 + 0.10 * np.sin(2 * np.pi * t / 9.0) + float(rng.normal(0, 0.02))
    frame *= gain
    frame += rng.normal(0, 2.2, frame.shape)                 # sensor noise
    frame = np.clip(frame, 0, 255).astype(np.uint8)

    # Cheap vignette, as on most CCTV lenses.
    yy, xx = np.mgrid[0:CAM_H, 0:CAM_W].astype(np.float32)
    r = np.sqrt(((xx - CAM_W / 2) / (CAM_W / 2)) ** 2 + ((yy - CAM_H / 2) / (CAM_H / 2)) ** 2)
    vign = np.clip(1.0 - 0.25 * r ** 2, 0.7, 1.0)[..., None]
    return np.clip(frame.astype(np.float32) * vign, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def build_travel_table(duration: float, dt: float = 0.002):
    """Integrate the true speed profile so object positions are exact."""
    n = int(duration / dt) + 2
    ts = np.arange(n) * dt
    speeds = np.array([belt_speed_at(t) for t in ts], dtype=np.float64)
    travel = np.concatenate([[0.0], np.cumsum(speeds[:-1]) * dt])
    return ts, speeds, travel


def generate(
    out_dir: str = "data/synthetic",
    duration: float = 20.0,
    fps: float = 25.0,
    seed: int = 3,
    drop_rate: float = 0.04,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    objs = build_objects(rng)
    tex = make_belt_texture(rng)
    bg = make_background(rng)
    H = world_to_camera_matrix()
    ts_tab, spd_tab, trav_tab = build_travel_table(duration + 2.0)

    # --- real capture times: mostly 1/fps, sometimes a gap (dropped frames) --------
    times: list[float] = []
    t = 0.0
    while t < duration:
        times.append(t)
        step = 1.0 / fps
        if rng.random() < drop_rate:
            step *= float(rng.uniform(2.0, 4.0))        # 1-3 frames lost
        if rng.random() < 0.01:
            step += 0.18                                # a burst outage
        t += min(step, 0.25)
    times_arr = np.array(times)

    def travel_at(time_s: float) -> float:
        return float(np.interp(time_s, ts_tab, trav_tab))

    video_path = os.path.join(out_dir, "clip.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (CAM_W, CAM_H))
    if not writer.isOpened():
        raise RuntimeError("Could not open the video writer (mp4v).")

    frame_records = []
    for i, time_s in enumerate(times_arr):
        d = travel_at(time_s)
        # Slipping objects travel a fraction of the belt distance.
        frame = render_frame(
            float(time_s), d, objs, tex, bg, H, rng,
            travel_per_object=lambda o, dd: dd * o.slip,
        )
        writer.write(frame)
        frame_records.append(
            {"index": i, "t": round(float(time_s), 6), "belt_speed": round(belt_speed_at(float(time_s)), 6)}
        )
    writer.release()

    # --- timestamps sidecar: this is what "real timestamps" means -------------------
    ts_path = os.path.join(out_dir, "timestamps.txt")
    with open(ts_path, "w", encoding="utf-8") as f:
        for time_s in times_arr:
            f.write(f"{time_s:.6f}\n")

    # --- ground truth: crossings and per-object speed -------------------------------
    inv_travel = trav_tab
    object_gt = []
    count_gt = 0
    for o in objs:
        # Solve s + slip*D(t) = LINE_Y_M
        need = (LINE_Y_M - o.s) / o.slip
        west = np.flatnonzero(inv_travel >= need)
        cross_t = float(ts_tab[west[0]]) if len(west) and need >= 0 else None
        crossed_in_clip = cross_t is not None and cross_t <= duration
        count_gt += int(crossed_in_clip)
        object_gt.append(
            {
                "id": o.obj_id,
                "spawn_s": round(o.s, 4),
                "x_m": round(o.x, 3),
                "width_m": round(o.w, 3),
                "length_m": round(o.h, 3),
                "slip": o.slip,
                "true_speed_mps": round(float(np.interp(cross_t if cross_t else 0.0, ts_tab, spd_tab)) * o.slip, 4),
                "crossing_t": None if cross_t is None else round(cross_t, 4),
                "counted": bool(crossed_in_clip),
            }
        )

    gt = {
        "source": "synthetic",
        "video": video_path.replace("\\", "/"),
        "timestamps": ts_path.replace("\\", "/"),
        "fps_nominal": fps,
        "duration_s": round(duration, 3),
        "camera": {"width": CAM_W, "height": CAM_H},
        "belt": {
            "width_m": BELT_W_M,
            "length_m": BELT_L_M,
            "count_line_y_m": LINE_Y_M,
            "direction": 1,
            "corners_image": BELT_CORNERS_PX,
            "px_per_m": PX_PER_M,
        },
        "frames": frame_records,
        "objects": object_gt,
        "count_gt": int(count_gt),
        "notes": "Timestamps have gaps (dropped frames); the video has a constant fps.",
    }
    gt_path = os.path.join(out_dir, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2)

    # --- a config the pipeline can use directly for this clip -----------------------
    cfg = {
        "source": video_path.replace("\\", "/"),
        "timestamps": ts_path.replace("\\", "/"),
        "calibration": {
            "image_points": BELT_CORNERS_PX,
            "belt_width_m": BELT_W_M,
            "belt_length_m": BELT_L_M,
            "px_per_m": PX_PER_M,
        },
        "belt_speed": {
            "strip_y_m": [0.05, BELT_L_M - 0.05],
            "band_len_m": 0.32,
            "max_mps": 2.0,
            "tau_s": 0.10,
            "deadband_mps": 0.006,
        },
        "detector": {
            "mode": "auto",
            "model_path": "models/yolov8n.onnx",
            "input_size": [640, 360],
            "run_every": 1,
            "conf_threshold": 0.35,
            "iou_threshold": 0.5,
            "class_filter": [],
            "min_area_m2": 0.0015,
            "hsv_saturation_min": 70,
            "hsv_value_delta": 28,
            "split_touching": True,
        },
        "tracker": {
            "high_conf": 0.5,
            "low_conf": 0.12,
            "match_iou": 0.25,
            "gate_m": 0.12,
            "min_hits": 3,
            "max_age_s": 0.4,
            "speed_window_s": 0.4,
        },
        "counting": {
            "line_y_m": LINE_Y_M,
            "direction": 1,
            "band_m": 0.035,
            "min_hits": 6,
            "min_age_s": 0.25,
        },
        "overlay": {"show": True, "rect_panel": True, "write_video": True},
    }
    cfg_path = os.path.join(out_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"video      : {video_path}  ({len(times_arr)} frames, {duration:.1f} s)")
    print(f"ground truth: {gt_path}  (count_gt = {count_gt})")
    print(f"config     : {cfg_path}")
    return gt


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a synthetic conveyor clip with ground truth.")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    generate(args.out, args.duration, args.fps, args.seed)


if __name__ == "__main__":
    main()

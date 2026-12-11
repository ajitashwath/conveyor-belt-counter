"""Real-time conveyor monitor: objects, their speed, and the belt speed.

Pipeline per frame
------------------
    frame -> rectify (H) -> belt speed (phase correlation on a strip)
                          -> detector (every N frames) -> tracker (Kalman + Hungarian)
                          -> line counter (with hysteresis) -> overlay + video

Timing rules that matter:
  * Everything is driven by real capture time, never by frame index.  A dropped frame
    becomes a larger dt for the belt estimate and a longer Kalman prediction, not a
    wrong speed.
  * Belt speed is measured on every frame, even when the detector is skipped.
  * The detector sees the accumulated belt shift since its last run, because its
    frame-difference stage needs to know how far the texture moved in between.

Run:
    python main.py --config data/synthetic/config.json
    python main.py --config config.json --source clip.mp4 --show
    python main.py --config config.json --source rtsp://10.0.0.5/stream1 --no-video
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

from belt_speed import BeltSpeedEstimator
from calibrate import Rectifier
from detector import build_detector
from tracker import LineCounter, Tracker


# --------------------------------------------------------------------------------------
# Config and input helpers
# --------------------------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_timestamps(path: str | None) -> list[float] | None:
    """Read the real capture times, one per line, in seconds.

    A sidecar file is the reliable way to carry true timestamps: container metadata is
    often missing or rounded, and after dropped frames the frame rate is not constant.
    """
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return [float(line) for line in f if line.strip()]


def open_source(source: str):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


# --------------------------------------------------------------------------------------
# Overlay
# --------------------------------------------------------------------------------------
PANEL_W, PANEL_H = 760, 152


def _text(img, text, org, scale=0.5, colour=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    rect: Rectifier,
    tracks,
    counter: LineCounter,
    belt_speed: float,
    fps: float,
    latency_ms: float,
    cfg: dict,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # ---- belt outline and counting line, back-projected to the camera view ----
    quad = np.array([rect.to_image(x, y) for x, y in
                     [(0, 0), (rect.width_m, 0), (rect.width_m, rect.length_m), (0, rect.length_m)]],
                    np.int32)
    cv2.polylines(out, [quad], True, (90, 200, 90), 1, cv2.LINE_AA)
    line_y = counter.line_y
    p1 = rect.to_image(0.0, line_y)
    p2 = rect.to_image(rect.width_m, line_y)
    cv2.line(out, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)
    _text(out, "COUNT LINE", (p1[0], p1[1] - 6), 0.42, (0, 215, 255))

    # ---- tracks ----
    for tr in tracks:
        if tr.hits < 2:
            continue
        poly = rect.box_to_image(tr.box)
        done = tr.track_id in counter.counted_ids
        colour = (120, 255, 120) if done else (60, 200, 255)
        cv2.polylines(out, [poly], True, colour, 2, cv2.LINE_AA)
        cx, cy = tr.centre
        px, py = rect.to_image(cx, cy)
        rel = tr.speed - belt_speed
        label = f"#{tr.track_id} {tr.speed:.2f} m/s"
        _text(out, label, (px - 20, py - 8), 0.42, colour)
        if abs(rel) > 0.04:  # slipping relative to the belt: worth flagging
            _text(out, f"slip {rel:+.2f}", (px - 20, py + 12), 0.38, (80, 80, 255))

    # ---- HUD ----
    hud = out.copy()
    cv2.rectangle(hud, (8, 8), (300, 132), (25, 25, 25), -1)
    out = cv2.addWeighted(hud, 0.62, out, 0.38, 0)
    _text(out, f"COUNT   {counter.count}", (20, 36), 0.72, (120, 255, 120), 2)
    _text(out, f"BELT    {belt_speed:5.2f} m/s", (20, 64), 0.62, (0, 215, 255), 2)
    _text(out, f"OBJECTS {len([t for t in tracks if t.hits >= 3])}", (20, 90), 0.52)
    _text(out, f"FPS {fps:5.1f}   LAT {latency_ms:5.1f} ms", (20, 116), 0.52)

    # ---- rectified inset: the belt laid out horizontally ----
    if cfg.get("overlay", {}).get("rect_panel", True):
        rect_img = rect.warp(frame)
        panel = np.transpose(rect_img, (1, 0, 2))          # belt length along x
        panel = cv2.resize(panel, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        sx = PANEL_W / rect_img.shape[0]
        sy = PANEL_H / rect_img.shape[1]

        for tr in tracks:
            if tr.hits < 2:
                continue
            x1 = int(tr.box[1] * rect.px_per_m * sx)
            x2 = int(tr.box[3] * rect.px_per_m * sx)
            y1 = int(tr.box[0] * rect.px_per_m * sy)
            y2 = int(tr.box[2] * rect.px_per_m * sy)
            done = tr.track_id in counter.counted_ids
            cv2.rectangle(panel, (x1, y1), (x2, y2), (120, 255, 120) if done else (60, 200, 255), 1)
        xl = int(line_y * rect.px_per_m * sx)
        cv2.line(panel, (xl, 0), (xl, PANEL_H), (0, 215, 255), 2)
        cv2.rectangle(panel, (0, 0), (PANEL_W - 1, PANEL_H - 1), (70, 70, 70), 1)

        y0 = h - PANEL_H - 8
        x0 = 8
        if y0 > 140:
            out[y0:y0 + PANEL_H, x0:x0 + PANEL_W] = panel
            _text(out, "RECTIFIED BELT", (x0 + 6, y0 + 16), 0.42, (200, 200, 200))
    return out


# --------------------------------------------------------------------------------------
# Main loop (also the benchmark entry point)
# --------------------------------------------------------------------------------------
def run_pipeline(
    cfg: dict,
    source: str | None = None,
    timestamps: list[float] | None = None,
    out_video: str | None = None,
    out_csv: str | None = None,
    max_frames: int | None = None,
    show: bool = False,
    quiet: bool = False,
) -> dict:
    source = source or cfg.get("source")
    if not source:
        raise ValueError("No source: pass --source or set 'source' in the config.")
    if timestamps is None:
        timestamps = load_timestamps(cfg.get("timestamps"))

    rect = Rectifier(cfg["calibration"])
    bcfg = cfg.get("belt_speed", {})
    ppm = rect.px_per_m
    # Strip = the belt length minus a margin at each end, full width.  Measuring along
    # the belt is the only direction that moves, so a long band is what we need.
    sy = bcfg.get("strip_y_m", [0.05, max(0.06, rect.length_m - 0.05)])
    band_m = float(bcfg.get("band_len_m", 0.32))
    estimator = BeltSpeedEstimator(
        px_per_m=ppm,
        strip_rows=(int(sy[0] * ppm), int(sy[1] * ppm)),
        band_len_px=int(round(band_m * ppm)),
        max_shift_mps=bcfg.get("max_mps", 2.0),
        tau_s=bcfg.get("tau_s", 0.10),
        deadband_mps=bcfg.get("deadband_mps", 0.006),
        direction=cfg.get("counting", {}).get("direction", 1),
    )
    detector = build_detector(cfg, rect)
    tcfg = cfg.get("tracker", {})
    tracker = Tracker(
        high_conf=tcfg.get("high_conf", 0.5),
        low_conf=tcfg.get("low_conf", 0.12),
        match_iou=tcfg.get("match_iou", 0.25),
        gate_m=tcfg.get("gate_m", 0.12),
        min_hits=tcfg.get("min_hits", 3),
        max_age_s=tcfg.get("max_age_s", 0.4),
        speed_window_s=tcfg.get("speed_window_s", 0.4),
    )
    ccfg = cfg.get("counting", {})
    counter = LineCounter(
        line_y=ccfg["line_y_m"],
        direction=ccfg.get("direction", 1),
        band_m=ccfg.get("band_m", 0.035),
        min_hits=ccfg.get("min_hits", 3),
        min_age_s=ccfg.get("min_age_s", 0.25),
    )

    cap = open_source(source)
    fps_nominal = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps_nominal <= 1 or fps_nominal > 240:
        fps_nominal = 25.0
    write_video = out_video and cfg.get("overlay", {}).get("write_video", True)
    writer = None
    run_every = max(1, int(cfg.get("detector", {}).get("run_every", 1)))

    records: list[dict] = []
    latencies: list[float] = []
    events_csv = []
    pending_shift_m = 0.0
    wall_start = time.perf_counter()
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # ---- real time for this frame -------------------------------------------------
        if timestamps is not None and idx < len(timestamps):
            t = float(timestamps[idx])
        else:
            # Fallbacks, worst case last: container timestamp, then wall clock.  Both
            # are worse than a sidecar file, and the benchmark uses one.
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = (ms / 1000.0) if ms and ms > 0 else (time.perf_counter() - wall_start)

        t0 = time.perf_counter()
        rect_img = rect.warp(frame)

        # ---- belt speed: every frame, independent of detection ------------------------
        est = estimator.update(rect_img, t)

        # ---- detection: maybe skipped, tracker still predicts -------------------------
        # The detector's internal "previous frame" is the last frame it actually saw,
        # so it needs the belt shift accumulated since then -- this frame included.
        pending_shift_m += est.shift_m if est.valid else 0.0
        dets = []
        if idx % run_every == 0:
            dets = detector.detect(frame, shift_m=pending_shift_m)
            pending_shift_m = 0.0

        if dets:
            boxes = np.array([d.box for d in dets], dtype=np.float64)
            scores = np.array([d.score for d in dets], dtype=np.float64)
        else:
            boxes = np.zeros((0, 4))
            scores = np.zeros((0,))
        tracks = tracker.update(boxes, scores, t)
        counter.update(tracks, t)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        records.append(
            {
                "t": round(t, 5),
                "belt": round(est.speed_mps, 5),
                "count": counter.count,
                "tracks": [
                    {
                        "id": tr.track_id,
                        "speed": round(tr.speed, 5),
                        "rel": round(tr.speed - est.speed_mps, 5),
                        "y": round(tr.centre[1], 4),
                        "hits": tr.hits,
                    }
                    for tr in tracks
                    if tr.hits >= 2
                ],
            }
        )

        # ---- output ------------------------------------------------------------------
        if not quiet or write_video:
            fps_now = (idx + 1) / max(time.perf_counter() - wall_start, 1e-6)
            vis = draw_overlay(frame, rect, tracks, counter, est.speed_mps, fps_now, latency_ms, cfg)
            if writer is None and write_video:
                os.makedirs(os.path.dirname(out_video) or ".", exist_ok=True)
                writer = cv2.VideoWriter(
                    out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_nominal,
                    (vis.shape[1], vis.shape[0]),
                )
            if writer is not None:
                writer.write(vis)
            if show:
                cv2.imshow("conveyor", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        idx += 1
        if max_frames and idx >= max_frames:
            break
        if not quiet and idx % 50 == 0:
            print(f"  frame {idx:4d}  t={t:6.2f}s  belt={est.speed_mps:5.2f} m/s  "
                  f"count={counter.count:3d}  lat={latency_ms:5.1f} ms")

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - wall_start
    fps = idx / elapsed if elapsed > 0 else 0.0

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write("t_seconds,track_id\n")
            for (te, tid) in counter.events:
                f.write(f"{te:.4f},{tid}\n")

    summary = {
        "source": source,
        "frames": idx,
        "count": counter.count,
        "events": [(round(te, 4), int(tid)) for te, tid in counter.events],
        "belt_speed_mps": round(estimator.speed, 4),
        "fps": round(fps, 3),
        "elapsed_s": round(elapsed, 3),
        "latency_ms_mean": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 3),
        "latency_ms_max": round(float(np.max(latencies)) if latencies else 0.0, 3),
        "records": records,
    }
    return summary


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Conveyor object count and speed monitor.")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--source", default=None, help="video file or RTSP URL")
    ap.add_argument("--timestamps", default=None, help="sidecar file with real capture times")
    ap.add_argument("--out-video", default="out/annotated.mp4")
    ap.add_argument("--out-csv", default=None, help="write crossing events to CSV")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--show", action="store_true", help="open a preview window")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.timestamps:
        cfg["timestamps"] = args.timestamps
    summary = run_pipeline(
        cfg,
        source=args.source,
        out_video=None if args.no_video else args.out_video,
        out_csv=args.out_csv,
        max_frames=args.max_frames,
        show=args.show,
    )
    print()
    print(f"objects passed : {summary['count']}")
    print(f"belt speed     : {summary['belt_speed_mps']:.2f} m/s")
    print(f"processed      : {summary['frames']} frames in {summary['elapsed_s']:.2f} s "
          f"-> {summary['fps']:.1f} FPS")
    print(f"latency        : mean {summary['latency_ms_mean']:.1f} ms, "
          f"p95 {summary['latency_ms_p95']:.1f} ms, max {summary['latency_ms_max']:.1f} ms")
    if not args.no_video:
        print(f"annotated video: {args.out_video}")


if __name__ == "__main__":
    main()

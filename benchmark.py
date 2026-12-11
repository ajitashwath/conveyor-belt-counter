"""
Accuracy + speed benchmark against the synthetic ground truth.

What it reports
  * FPS and per-frame latency (mean / p95 / max) of the full pipeline, measured on this
    machine, including rectification, belt speed and detection.
  * Count accuracy: how many objects the pipeline counted, against the truth.
  * Belt speed error: MAE / RMSE over all frames, error while the belt is stopped, and
    error while it moves.  A good pipeline is near zero on every one of them.
  * Per-object speed error: the pipeline's speed for a track, against the true speed of
    the object it counted (matched by crossing time).
  * Slip flag check: the clip has one object that travels 12 % slower than the belt; the
    report says whether the pipeline flagged it.

Usage:
    python benchmark.py                                   # uses data/synthetic/*
    python benchmark.py --generate                        # rebuild the clip first
    python benchmark.py --config my.json --gt my_gt.json
    python benchmark.py --save results.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from main import load_config, load_timestamps, run_pipeline


def match_events_to_objects(events, gt_objects, tol_s: float = 0.25):
    """Pair counted events with true crossings by time.  Each object is used once."""
    used: set[int] = set()
    matched = []
    for (t, track_id) in events:
        best, best_dt = None, tol_s
        for i, o in enumerate(gt_objects):
            if i in used or not o.get("counted") or o.get("crossing_t") is None:
                continue
            d = abs(o["crossing_t"] - t)
            if d < best_dt:
                best, best_dt = i, d
        if best is not None:
            used.add(best)
            matched.append((track_id, gt_objects[best]))
    return matched


def benchmark(cfg: dict, gt: dict, save_video: str | None = None) -> dict:
    ts = load_timestamps(gt.get("timestamps"))
    summary = run_pipeline(
        cfg,
        source=gt.get("video"),
        timestamps=ts,
        out_video=save_video,
        max_frames=None,
        quiet=True,
    )

    records = summary["records"]
    frames = summary["frames"]
    latency = [summary["latency_ms_mean"], summary["latency_ms_p95"], summary["latency_ms_max"]]
    count_pred = summary["count"]
    count_gt = int(gt["count_gt"])
    pairs = match_events_to_objects(summary["events"], gt["objects"])
    # Precision/recall style: how many real objects were counted, and how many counts
    # had no real object behind them.  A pure |pred - gt| would hide a miss next to a
    # double count.
    n_true_counted = len(pairs)
    n_spurious = count_pred - n_true_counted
    recall = n_true_counted / max(count_gt, 1)
    precision = n_true_counted / max(count_pred, 1)
    count_err = count_pred - count_gt

    gt_t = np.array([f["t"] for f in gt["frames"]], dtype=np.float64)
    gt_v = np.array([f["belt_speed"] for f in gt["frames"]], dtype=np.float64)
    rows = [(r["t"], r["belt"]) for r in records]
    if not rows:
        raise RuntimeError("No frames processed.")
    t_pred = np.array([r[0] for r in rows])
    v_pred = np.array([r[1] for r in rows])
    v_true = np.interp(t_pred, gt_t, gt_v)
    err = v_pred - v_true

    # Skip the first second: the EMA needs a moment to settle.
    warm = t_pred > 1.0
    stopped = warm & (gt_v[np.clip(np.searchsorted(gt_t, t_pred), 0, len(gt_t) - 1)] < 0.01)
    moving = warm & ~stopped

    belt_mae = float(np.mean(np.abs(err[warm]))) if np.any(warm) else float("nan")
    belt_rmse = float(np.sqrt(np.mean(err[warm] ** 2))) if np.any(warm) else float("nan")
    stop_mae = float(np.mean(np.abs(err[stopped]))) if np.any(stopped) else float("nan")
    move_mae = float(np.mean(np.abs(err[moving]))) if np.any(moving) else float("nan")

    track_samples: dict[int, list[float]] = {}
    for r in records:
        for tr in r["tracks"]:
            track_samples.setdefault(tr["id"], []).append(tr["speed"])
    track_speed = {tid: float(np.median(v)) for tid, v in track_samples.items() if len(v) >= 5}

    # Compare each track frame by frame with the true speed of the object it follows.
    # The object's true speed is belt speed at that instant, times its slip factor.
    slip_of_track: dict[int, float] = {tid: float(o.get("slip", 1.0)) for tid, o in pairs}
    obj_errors = []
    for r in records:
        true_v = float(np.interp(r["t"], gt_t, gt_v))
        for tr in r["tracks"]:
            if tr["id"] in slip_of_track and tr["hits"] >= 3:
                obj_errors.append(tr["speed"] - true_v * slip_of_track[tr["id"]])
    obj_mae = float(np.mean(np.abs(obj_errors))) if obj_errors else float("nan")

    slip_objs = [o for o in gt["objects"] if o.get("counted") and float(o.get("slip", 1.0)) < 0.99]
    slip_found = 0
    for track_id, obj in pairs:
        if float(obj.get("slip", 1.0)) < 0.99 and track_id in track_samples:
            # The pipeline flags slip when the object is slower than the belt by > 4 cm/s.
            # Slip only means something while the belt moves; on a stopped belt every
            # object is still, and those frames would dilute the median.
            rel = []
            for r in records:
                if r["belt"] < 0.15:
                    continue
                for tr in r["tracks"]:
                    if tr["id"] == track_id:
                        rel.append(tr["rel"])
            if rel and float(np.median(rel)) < -0.03:
                slip_found += 1

    gaps = np.diff(t_pred)
    nominal = 1.0 / float(gt.get("fps_nominal", 25.0))
    n_gaps = int(np.sum(gaps > nominal * 1.5))

    result = {
        "config": cfg.get("source"),
        "frames": frames,
        "duration_s": float(t_pred[-1] - t_pred[0]) if len(t_pred) > 1 else 0.0,
        "fps": summary["fps"],
        "latency_ms": {"mean": latency[0], "p95": latency[1], "max": latency[2]},
        "count": {
            "pred": count_pred,
            "gt": count_gt,
            "error": count_err,
            "true_objects_counted": n_true_counted,
            "spurious_counts": n_spurious,
            "recall": recall,
            "precision": precision,
            "accuracy": 1.0 - abs(count_err) / max(count_gt, 1),
        },
        "belt_speed": {
            "mae": belt_mae,
            "rmse": belt_rmse,
            "mae_stopped": stop_mae,
            "mae_moving": move_mae,
            "n_frames_stopped": int(np.sum(stopped)),
        },
        "object_speed": {
            "n_matched": len(pairs),
            "n_samples": len(obj_errors),
            "mae": obj_mae,
        },
        "slip": {"n_gt": len(slip_objs), "n_flagged": slip_found},
        "dropped_frames": {"gaps_detected": n_gaps, "nominal_dt_s": nominal},
    }
    return result


def print_report(r: dict) -> None:
    print()
    print(" CONVEYOR BENCHMARK")
    print(f" frames                 : {r['frames']}  ({r['duration_s']:.1f} s of video)")
    print(f" throughput             : {r['fps']:.1f} FPS")
    print(f" latency / frame        : mean {r['latency_ms']['mean']:.1f} ms, "
          f"p95 {r['latency_ms']['p95']:.1f} ms, max {r['latency_ms']['max']:.1f} ms")
    c = r["count"]
    print(f" count                  : {c['pred']} / {c['gt']} true  "
          f"(error {c['error']:+d}, accuracy {c['accuracy'] * 100:.1f} %)")
    print(f"   recall / precision   : {c['recall'] * 100:.1f} % / {c['precision'] * 100:.1f} %  "
          f"({c['true_objects_counted']} true objects, {c['spurious_counts']} spurious)")
    b = r["belt_speed"]
    print(f" belt speed MAE         : {b['mae']:.3f} m/s   (RMSE {b['rmse']:.3f})")
    print(f"   while belt stopped   : {b['mae_stopped']:.3f} m/s "
          f"({b['n_frames_stopped']} frames)")
    print(f"   while belt moves     : {b['mae_moving']:.3f} m/s")
    o = r["object_speed"]
    print(f" per-object speed MAE   : {o['mae']:.3f} m/s  ({o['n_matched']} matched tracks, "
          f"{o['n_samples']} samples)")
    s = r["slip"]
    print(f" slip objects flagged   : {s['n_flagged']} / {s['n_gt']}")
    print(f" dropped-frame gaps     : {r['dropped_frames']['gaps_detected']} "
          f"(nominal dt {r['dropped_frames']['nominal_dt_s'] * 1000:.0f} ms)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark the conveyor pipeline on synthetic ground truth.")
    ap.add_argument("--config", default="data/synthetic/config.json")
    ap.add_argument("--gt", default="data/synthetic/ground_truth.json")
    ap.add_argument("--generate", action="store_true", help="rebuild the synthetic clip first")
    ap.add_argument("--video", default=None, help="also write the annotated video here")
    ap.add_argument("--save", default=None, help="write the metrics as JSON")
    args = ap.parse_args()

    if args.generate or not os.path.exists(args.gt):
        from synthetic import generate

        out_dir = os.path.dirname(args.gt) or "data/synthetic"
        generate(out_dir)

    cfg = load_config(args.config)
    with open(args.gt, "r", encoding="utf-8") as f:
        gt = json.load(f)

    result = benchmark(cfg, gt, save_video=args.video)
    print_report(result)

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()

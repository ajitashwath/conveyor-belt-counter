# Conveyor belt monitor

Three live numbers from a fixed CCTV camera looking at a conveyor belt:

1. **How many objects have passed** (counted at a virtual line, once per object).
2. **The speed of each object** in m/s, plus its speed relative to the belt.
3. **The speed of the belt itself** in m/s, measured without relying on the objects.

Built for CPU / edge hardware: OpenCV + numpy, small ONNX detector, ~10-15 ms per frame
at 960x540 on a laptop CPU. No GPU, no framework beyond that.

```
python -m venv .venv
source .venv/Scripts/activate     # Windows Git Bash;  .venv\Scripts\activate.bat in cmd
                                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python synthetic.py              # make the test clip + ground truth (20 s)
python main.py                   # run on it, write out/annotated.mp4
python benchmark.py              # numeric accuracy + speed report
```

The numpy pin matters: `opencv-python` wheels are built against numpy 1.x, so numpy 2
breaks `import cv2` with `_ARRAY_API not found`.

## What is in the box

| File | Role |
| --- | --- |
| `calibrate.py` | One-time click-4-points calibration, homography to a metric top-down view, writes `config.json`. Also holds the `Rectifier`. |
| `belt_speed.py` | Belt speed from phase correlation on a rectified strip. Works when the belt is empty and reads 0 when it stops. |
| `detector.py` | Two back-ends: YOLOv8n ONNX (fp32/fp16/int8) and a classical colour/contrast detector. Both return boxes in belt metres. |
| `tracker.py` | Kalman + Hungarian tracker (ByteTrack-lite), the counting line, and per-object speed. | 
| `main.py` | The real-time loop: rectify, belt speed, detect, track, count, overlay, write video. |
| `benchmark.py` | Runs the pipeline against the synthetic ground truth: FPS, latency, count accuracy, speed error. |
| `synthetic.py` | Synthetic conveyor generator with exact ground truth (speed profile, crossings, slip, dropped frames). |
| `config.json` | Calibration + thresholds for the included clip. |
| `data/synthetic/` | Generated clip, `timestamps.txt`, `ground_truth.json`. |

## Measured results

`python benchmark.py` on the included clip (960x540, 20 s, 453 frames, Intel i7-1355U,
12 threads, CPU only):

```
frames                 : 453  (19.9 s of video)
throughput             : 65-85 FPS
latency / frame        : mean 12-14 ms, p95 16-21 ms, max 25-36 ms
count                  : 10 / 11 true  (error -1, accuracy 90.9 %)
  recall / precision   : 90.9 % / 100.0 %  (10 true objects, 0 spurious)
belt speed MAE         : 0.007 m/s   (RMSE 0.013)
  while belt stopped   : 0.001 m/s (52 frames)
  while belt moves     : 0.008 m/s
per-object speed MAE   : 0.044 m/s  (10 matched tracks, 1553 samples)
slip objects flagged   : 1 / 1
dropped-frame gaps     : 20 (nominal dt 40 ms)
```

The one missed object is one of a pair that enters frame touching and never separates.
Counting has no false positives, which is the property that matters: a wrong count is
worse than a missed one on a production line.

The clip is deliberately hard: objects touch, gaps are uneven, the belt ramps down,
stops for 2 s, ramps up again, lighting drifts and flickers, one object slips 12 %
slower than the belt, and 20 real-time gaps simulate dropped frames.

## Quick start with the synthetic clip

```
python synthetic.py --out data/synthetic --duration 20 --fps 25 --seed 3
```

It writes:

* `clip.mp4` - the camera view (perspective, belt seams, shadows, noise, flicker),
* `timestamps.txt` - **the real capture time of each frame**. The video has a constant
  frame rate and these timestamps have gaps, so any pipeline that divides by frame
  counts instead of time will be visibly wrong,
* `ground_truth.json` - belt speed per frame, the crossing time of every object, its
  true speed (slip included) and the true count,
* `config.json` - a calibration for this clip, so the pipeline's rectification is exact.

## Calibration on a real camera

```
python calibrate.py --source data/synthetic/clip.mp4
python calibrate.py --source rtsp://10.0.0.5/stream1 --config config.json
```

Click the belt corners in this order: **near-left, near-right, far-right, far-left**,
where "near" is the edge closest to the camera. Then type the belt width in cm (the near
edge) and, if you know it, the visible belt length in cm. Press Enter to skip the length
and the script estimates it from the pixel lengths of the two long edges.

* The width gives the metric scale: `metres per rectified pixel`.
* The homography removes the perspective, so a rectangle on the belt becomes a
  rectangle in the rectified view and 1 px is the same size everywhere.
* If you skip the length, the arithmetic assumes the pixel scale is roughly the same
  along the belt as across it. That holds for the slightly-off-angle fixed cameras this
  tool targets. A wrong length only scales object boxes; the speed readout uses the
  along-belt scale consistently, so it stays correct.
* For a server without a GUI: `--points x1,y1,x2,y2,x3,y3,x4,y4 --width-cm 60`.

Always look at the rectified frame once (`--out-video out/rect.png`): the belt must be
straight and vertical, and objects must not look stretched.

## How each part works

### 1. Rectification (`calibrate.py`)

`Rectifier` holds the homography `H` from camera pixels to belt metres and its inverse.
Everything downstream - tracking, counting, speed - happens in **rectified metres**. That
is why one clever trick carries the whole design: in that space an object that moves
0.10 m on the belt moves 0.10 m in the tracker, at the near end and at the far end.

### 2. Belt speed (`belt_speed.py`)

The belt surface carries texture: seams, dirt, ridges. In the rectified view that texture
slides along +y at the belt speed. Each frame:

1. take a strip of the belt (full width, minus a small margin at each end),
2. high-pass it (`grey - blur(grey)`) to remove slow lighting changes and keep texture
   edges - this alone cut the speed error from 0.042 to 0.012 m/s,
3. cut it into ~96 px long bands and phase-correlate each band with the previous frame,
4. keep the bands whose peak response is close to the strongest one and take the
   **median** shift,
5. speed = `shift_metres / dt_seconds`, where `dt` is the real time between frames,
6. smooth with an EMA whose time constant is in **seconds**, so it behaves the same at
   15 or 30 fps,
7. apply a deadband: below 6 mm/s the answer is exactly `0.0`, so a stopped belt reads
   zero and not noise.

Bands must be long: a 5 px shift inside a 32 px window has too little signal and reads
near zero. 96 px bands measure it correctly; 9 of them let the median ignore a band full
of objects. When a dropped frame makes the shift large, the estimator correlates the
whole strip instead, which has ~9x the range.

### 3. Detection (`detector.py`)

* **ONNX path** (`detector.mode: "auto"` uses it when the model file exists): letterbox
  to 640x360, CLAHE on the luminance only (lighting robustness, colours unchanged),
  one forward pass, NMS, then project box corners through `H` into belt metres.
  Export an int8 model with:
  ```
  pip install ultralytics
  yolo export model=yolov8n.pt format=onnx int8=True data=coco.yaml imgsz=640
  ```
  and put it at `models/yolov8n.onnx`.
* **Classical path** (no model needed, used by the synthetic clip): appearance-based
  segmentation in the rectified view. An object on a belt moves *with* the belt, so a
  frame difference cancels it - the useful question is "what looks different from the
  belt surface around it". So the mask is: saturated **or** clearly brighter than a
  large local background blur. Because the background is local, uneven lighting and a
  lamp dimming do not move the threshold.
* **Touching objects**: three cheap splits, in order - hue split (two colours that touch
  with no gap), distance-transform watershed (two peaks with a valley between them), and
  a row-profile valley along the belt. A split is accepted only if it separates the
  parts along the belt axis, so a two-tone single object is not cut in half. A final
  de-duplication step removes boxes that overlap.
* A thin horizontal seam residue is removed with a vertical opening, and objects thinner
  than 2 cm are rejected. Without that, one seam touching an object produced a belt-wide
  box and false counts.

### 4. Tracking (`tracker.py`)

ByteTrack-lite, in belt metres:

* one 4-state constant-velocity Kalman filter per track (`x, y, vx, vy`), predicted with
  the **real** `dt`, so a 0.2 s gap is predicted correctly,
* association: Hungarian on `1 - IoU` (own solver, ~40 lines, verified against brute
  force) with a centre-distance gate for small or slow objects,
* two stages: confident boxes first, then low-score boxes, which keep a real object
  alive instead of spawning a new ID - this is the main defence against double counting,
* lifecycle in seconds: confirmed after N hits, removed after 0.4 s without a match.

### 5. Counting

A virtual line across the belt. A track must be **seen before the line** (armed) and its
centre must be **`band_m` past the line** to count. The band is a no-count zone that
absorbs jitter and a belt that stops exactly on the line. `counted_ids` guarantees an ID
counts at most once, and a minimum track age rejects fragment IDs.

Arming uses "before the line", not "a band before the line": when the detector runs every
2nd frame an object moves ~4 cm per update and would step over a 3.5 cm arming zone
without ever being counted.

### 6. Per-object speed

Median of the per-step speeds over the last 0.4 s, using the **Kalman-filtered** position
(not the raw box centre, which jitters). Dividing by real time means a dropped frame does
not change the answer. The overlay also shows `speed - belt speed` and flags a slip when
the difference is above 4 cm/s.

### 7. Overlay (`main.py`)

Boxes projected back onto the camera view with ID and speed, the counting line, a HUD with
count / belt speed / FPS / latency, and a rectified belt panel along the bottom with the
same boxes and the line. Writes `out/annotated.mp4` and optional crossing events to CSV.

## Config

| Key | Meaning |
| --- | --- |
| `source`, `timestamps` | video/RTSP path and the optional sidecar with real capture times |
| `calibration.image_points` | the 4 belt corners in camera pixels (order: near-L, near-R, far-R, far-L) |
| `calibration.belt_width_m`, `belt_length_m`, `px_per_m` | metric scale and rectified resolution |
| `belt_speed.strip_y_m` | the strip used for correlation, in metres from the near edge |
| `belt_speed.band_len_m` | band length for phase correlation (0.32 m = 96 px at 300 px/m) |
| `belt_speed.tau_s`, `deadband_mps`, `max_mps` | EMA time constant, zero deadband, sanity limit |
| `detector.mode` | `auto` / `onnx` / `classical` |
| `detector.run_every` | 1 = every frame, 2 = every second frame (belt speed still runs on all) |
| `detector.min_area_m2`, `hsv_saturation_min`, `hsv_value_delta` | classical detector thresholds |
| `tracker.*` | confidences, gate, min hits, track age, speed window |
| `counting.line_y_m`, `direction`, `band_m`, `min_hits`, `min_age_s` | the virtual line |

Config is in belt metres, so after a camera move you only re-run `calibrate.py`; the
tracker and counter need no changes.

## Real footage

Good free sources for a fixed, wide, static shot:

* Pexels / Pixabay / Mixkit - search "conveyor belt factory", "production line",
  "packaging line". Free to use, but many clips are cinematic and moving.
* YouTube - "conveyor belt CCTV", "bottling line", "sorting line". Prefer Creative
  Commons, download with `yt-dlp`, and credit the source here.
* Roboflow Universe and Kaggle - search "conveyor" for datasets with video or sequences.
* A friend at a factory with permission is the most realistic option.

Look for: fixed camera, belt visible 10-20 s, several objects, some touching or unevenly
spaced, ideally one slowdown or stop.

Then:

```
python calibrate.py --source my_clip.mp4 --config config.json
python main.py --config config.json --source my_clip.mp4 --show
```

RTSP works the same way: `--source rtsp://user:pass@ip/stream`. Without a sidecar
timestamp file the pipeline uses the container timestamp (`CAP_PROP_POS_MSEC`), and only
falls back to the clock if that is missing.

## Limits, and what I would do next

* Two same-colour objects pressed flush together are counted once. A waist, a hue
  difference, or a trained detector separates them; nothing else does.
* The classical detector sees bright or saturated objects on a darker belt. A dark object
  on a dark belt needs the trained detector.
* One camera, one belt, one plane. A second belt needs a second calibration.
* `run_every: 2` halves the latency but loses the smaller objects with the classical
  detector; use it with the ONNX detector.
* Next steps: a small fine-tuned YOLOv8n (nano, int8) on plant images, a proper
  re-identification cue for objects that leave and re-enter, and a drift check that
  re-estimates the homography if the camera moves.

## Credits

The synthetic clip is generated by `synthetic.py` in this repository - no third-party
footage. If you add a downloaded clip, add the source and its licence here.

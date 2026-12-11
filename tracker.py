"""Tracking, line counting and per-object speed -- all in rectified belt metres.

Why this file works in "rectified metres":
  Detection is noisy and the camera is skewed.  After the homography the belt is a
  top-down rectangle, so one pixel is a known size everywhere, and an object that
  moves 0.10 m on the belt moves 0.10 m in the tracker.  Speed, distance and the
  counting line then need no per-pixel correction.

The tracker is a small ByteTrack-style design:
  1. A constant-velocity Kalman filter per track.  Time is real time (seconds), so a
     gap of 0.2 s after a dropped frame is predicted correctly.
  2. Two-stage association: confident boxes first, then low-score boxes.  Low-score
     boxes keep a real object alive instead of spawning a new ID (this is the main
     fix for double counting).
  3. Hungarian assignment on (1 - IoU), with a distance gate for small/slow objects
     whose boxes do not overlap between frames.
  4. Lifecycle in seconds: a track is confirmed after N hits and removed after
     `max_age_s` without a match.  No frame counts, so dropped frames are harmless.

Nothing here needs scipy: the Hungarian solver is ~40 lines at the top.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------------------
# Hungarian assignment (Jonker-Volgenant style, O(n^2 m)).  scipy is not a dependency.
# --------------------------------------------------------------------------------------
def linear_sum_assignment(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """Minimum-cost assignment for a rectangular matrix (rows <= cols).

    Returns (row_indices, col_indices).  Taken from the classic shortest augmenting
    path formulation; each row gets exactly one column.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return [], []
    transposed = False
    if cost.shape[0] > cost.shape[1]:  # the algorithm needs rows <= cols
        cost = cost.T
        transposed = True
    n, m = cost.shape

    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)   # p[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    rows = [p[j] - 1 for j in range(1, m + 1) if p[j] > 0]
    cols = [j - 1 for j in range(1, m + 1) if p[j] > 0]
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)  # keep output in row order, like scipy
    return [rows[i] for i in order], [cols[i] for i in order]


# --------------------------------------------------------------------------------------
# Geometry helpers.  Boxes are (x1, y1, x2, y2) in metres.
# --------------------------------------------------------------------------------------
def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU for every pair of boxes.  a: (N,4), b: (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, 1e-9)).astype(np.float32)


def _box_centre(box: np.ndarray) -> tuple[float, float]:
    return float((box[0] + box[2]) * 0.5), float((box[1] + box[3]) * 0.5)


# --------------------------------------------------------------------------------------
# Constant-velocity Kalman filter: state = [x, y, vx, vy]
# --------------------------------------------------------------------------------------
class KalmanXY:
    """Tiny 4-state Kalman filter.  One per track; no matrices from a library."""

    def __init__(self, x: float, y: float, meas_var: float = 0.01, accel_noise: float = 4.0):
        self.x = np.array([x, y, 0.0, 0.0], dtype=np.float64)
        # Start with a large velocity variance: we do not know the direction yet.
        self.P = np.diag([meas_var, meas_var, 4.0, 4.0])
        self.meas_var = meas_var        # metres^2, roughly a detection centre error
        self.accel_noise = accel_noise  # metres^2/s^3: how much speed may change

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        # Discrete white-noise acceleration model (standard constant-velocity form).
        q = self.accel_noise
        dt2 = dt * dt
        Q = np.array(
            [[dt2 * dt / 3, 0, dt2 / 2, 0],
             [0, dt2 * dt / 3, 0, dt2 / 2],
             [dt2 / 2, 0, dt, 0],
             [0, dt2 / 2, 0, dt]],
            dtype=np.float64,
        ) * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, x: float, y: float) -> None:
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.eye(2) * self.meas_var
        z = np.array([x, y])
        y_res = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        # Joseph form keeps P symmetric positive-definite over thousands of frames.
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T


# --------------------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------------------
def median_speed(history: deque, window_s: float, max_speed: float = 4.0) -> tuple[float, int]:
    """Median per-step speed over the last `window_s` seconds.

    A median of per-step speeds is used (not first-to-last displacement) because a
    single bad detection or an occlusion would otherwise bias the whole estimate.
    Steps are dropped when the time gap is too large to trust (e.g. a long stall).
    """
    pts = list(history)
    if len(pts) < 2:
        return 0.0, 0
    t_last = pts[-1][0]
    speeds = []
    for (t0, x0, y0), (t1, x1, y1) in zip(pts[:-1], pts[1:]):
        if t_last - t1 > window_s:
            continue
        dt = t1 - t0
        if dt <= 1e-4:
            continue
        s = float(np.hypot(x1 - x0, y1 - y0) / dt)
        if s <= max_speed:  # a jump bigger than any real belt is a bad association
            speeds.append(s)
    if not speeds:
        return 0.0, 0
    return float(np.median(speeds)), len(speeds)


@dataclass
class Track:
    box: np.ndarray          # (4,) x1, y1, x2, y2 in metres
    t: float                 # creation time
    track_id: int
    kf: KalmanXY
    hits: int = 1
    misses: float = 0.0      # seconds since the last match
    last_t: float = 0.0
    created_t: float = 0.0   # birth time, so a fragment track can be rejected
    speed: float = 0.0       # m/s, smoothed median
    n_speed_samples: int = 0
    history: deque | None = None

    def __post_init__(self) -> None:
        cx, cy = _box_centre(self.box)
        self.history = deque(maxlen=120)
        self.history.append((self.t, cx, cy))
        self.last_t = self.t
        self.created_t = self.t

    # ---- convenience -----------------------------------------------------------------
    @property
    def centre(self) -> tuple[float, float]:
        cx, cy = _box_centre(self.box)
        return cx, cy

    @property
    def size(self) -> tuple[float, float]:
        return float(self.box[2] - self.box[0]), float(self.box[3] - self.box[1])

    def predict(self, dt: float) -> None:
        self.kf.predict(dt)
        px, py = self.kf.x[0], self.kf.x[1]
        w, h = self.size
        self.box = np.array([px - w / 2, py - h / 2, px + w / 2, py + h / 2])
        self.misses += dt

    def update(self, box: np.ndarray, t: float, window_s: float = 0.4, max_speed: float = 4.0) -> None:
        cx, cy = _box_centre(box)
        self.kf.update(cx, cy)
        self.box = np.array(box, dtype=np.float64)
        self.hits += 1
        self.misses = 0.0
        self.last_t = t
        # Speed uses the *filtered* centre, not the raw box centre.  A detection box
        # jumps by a few pixels now and then; the Kalman estimate does not, so the
        # per-object speed is not polluted by detection jitter.
        self.history.append((t, float(self.kf.x[0]), float(self.kf.x[1])))
        self.speed, self.n_speed_samples = median_speed(self.history, window_s, max_speed)


# --------------------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------------------
class Tracker:
    """ByteTrack-lite tracker on rectified metres."""

    def __init__(
        self,
        high_conf: float = 0.5,
        low_conf: float = 0.12,
        match_iou: float = 0.25,
        gate_m: float = 0.12,
        min_hits: int = 3,
        max_age_s: float = 0.4,
        speed_window_s: float = 0.4,
    ):
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.match_iou = match_iou
        # Distance gate: 0.12 m is ~2 cm per frame at 6 fps of belt motion.
        # It lets a barely-overlapping box still match its own track.
        self.gate_m = gate_m
        self.min_hits = min_hits
        self.max_age_s = max_age_s
        self.speed_window_s = speed_window_s
        # 4 m/s is far above any real conveyor here; anything faster is a mis-match.
        self.max_speed = 4.0
        self.tracks: list[Track] = []
        self._next_id = 1

    # ---- one frame ---------------------------------------------------------------------
    def update(self, boxes: np.ndarray, scores: np.ndarray, t: float) -> list[Track]:
        """Feed detections in metres at time `t` (seconds).  Returns live tracks."""
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)

        # 1. Predict every track to the current time.
        for tr in self.tracks:
            tr.predict(max(t - tr.last_t, 0.0))

        # 2. Split detections, ByteTrack style.
        high = scores >= self.high_conf
        low = (scores >= self.low_conf) & ~high
        high_idx = np.flatnonzero(high)
        low_idx = np.flatnonzero(low)

        assigned: set[int] = set()  # detection indices already used

        # 3. Stage one: confident detections vs all tracks.
        track_boxes = np.array([tr.box for tr in self.tracks]) if self.tracks else np.zeros((0, 4))
        m, u = self._associate(track_boxes, boxes[high_idx] if len(high_idx) else np.zeros((0, 4)))
        for ti, di in zip(m, u):
            self.tracks[ti].update(boxes[high_idx[di]], t, self.speed_window_s)
        assigned.update(high_idx[u].tolist())
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in set(m)]

        # 4. Stage two: low-score detections must not create tracks, but they may keep
        #    one alive.  This is what prevents an ID switch on a partly hidden object.
        if low_idx.size and unmatched_tracks:
            sub_boxes = np.array([self.tracks[i].box for i in unmatched_tracks])
            m2, u2 = self._associate(sub_boxes, boxes[low_idx], use_low_cost=True)
            for ti, di in zip(m2, u2):
                self.tracks[unmatched_tracks[ti]].update(
                    boxes[low_idx[di]], t, self.speed_window_s
                )
            assigned.update(low_idx[u2].tolist())

        # 5. New tracks from high-score detections only.
        for i in high_idx:
            if int(i) in assigned:
                continue
            b = boxes[i]
            cx, cy = _box_centre(b)
            self.tracks.append(
                Track(box=np.array(b), t=t, track_id=self._next_id, kf=KalmanXY(cx, cy))
            )
            self._next_id += 1

        # 6. Retire stale tracks (in seconds, not frames).
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_age_s]
        return self.tracks

    # ---- association -------------------------------------------------------------------
    def _associate(self, track_boxes: np.ndarray, det_boxes: np.ndarray, use_low_cost: bool = False):
        """Hungarian on (1 - IoU) with an extra centre-distance gate.  Returns index pairs."""
        if len(track_boxes) == 0 or len(det_boxes) == 0:
            return [], []

        iou = box_iou_matrix(track_boxes, det_boxes)
        cost = 1.0 - iou

        # Distance gate: for small boxes IoU dies quickly, so also allow a match when
        # the centres are close compared with the box size.
        tc = np.stack(
            [(track_boxes[:, 0] + track_boxes[:, 2]) / 2, (track_boxes[:, 1] + track_boxes[:, 3]) / 2], axis=1
        )
        dc = np.stack(
            [(det_boxes[:, 0] + det_boxes[:, 2]) / 2, (det_boxes[:, 1] + det_boxes[:, 3]) / 2], axis=1
        )
        dist = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=2)
        size = np.maximum(
            (track_boxes[:, 2] - track_boxes[:, 0] + track_boxes[:, 3] - track_boxes[:, 1]) / 2, 0.02
        )
        allowed = (iou > 0.02) | (dist < np.minimum(self.gate_m, size[:, None] * 1.2))
        if use_low_cost:
            allowed &= iou > 0.0  # low-score boxes need real overlap, they are not trusted

        big = 1e6
        cost = np.where(allowed, cost, big)
        rows, cols = linear_sum_assignment(cost)
        keep = [
            (r, c) for r, c in zip(rows, cols) if cost[r, c] < big
        ]
        return [r for r, _ in keep], [c for _, c in keep]


# --------------------------------------------------------------------------------------
# Counting: one virtual line across the belt, with hysteresis
# --------------------------------------------------------------------------------------
class LineCounter:
    """Count a track once when its centre crosses a horizontal line in rectified space.

    Rectified y grows from the near edge (0) to the far edge (belt_length_m).  A belt
    that moves away from the camera therefore has direction +1.

    Hysteresis: a track must be armed (seen on the near side of the line) before it can
    count, and it only counts once its centre is `band_m` past the line.  The band is a
    no-count zone around the line that absorbs jitter and a belt that stops exactly on
    it.  `counted_ids` is the hard guarantee: an ID is counted at most once per run.
    A minimum age also keeps short-lived fragment IDs from adding a count.

    Arming uses "before the line" rather than "a band before the line": when the
    detector runs every 2nd frame, an object moves ~4 cm per update and would step
    straight over a 3.5 cm arming zone and never be counted.
    """

    def __init__(self, line_y: float, direction: int = 1, band_m: float = 0.035,
                 min_hits: int = 3, min_speed: float = 0.0, min_age_s: float = 0.25):
        self.line_y = float(line_y)
        self.direction = 1 if direction >= 0 else -1
        self.band_m = float(band_m)
        self.min_hits = int(min_hits)
        self.min_speed = float(min_speed)
        # A track younger than this cannot be a real object crossing the belt: it is a
        # fragment (a split blob, a reflection) that lives for a few frames.
        self.min_age_s = float(min_age_s)
        self.counted_ids: set[int] = set()
        self.armed: dict[int, bool] = {}
        self.events: list[tuple[float, int]] = []  # (time, track_id), for logging/benchmark

    def update(self, tracks: list[Track], t: float) -> int:
        for tr in tracks:
            if tr.hits < self.min_hits or (t - tr.created_t) < self.min_age_s:
                continue
            _, cy = tr.centre
            tid = tr.track_id
            # Signed distance from the line, in the direction of travel.
            d = (cy - self.line_y) * self.direction
            if tid in self.counted_ids:
                continue
            if d < 0.0:
                self.armed[tid] = True          # seen before the line
            elif d > self.band_m and self.armed.get(tid, False):
                if self.min_speed <= 0 or tr.speed >= self.min_speed:
                    self.counted_ids.add(tid)
                    self.events.append((t, tid))
                    self.armed.pop(tid, None)
        return len(self.counted_ids)

    @property
    def count(self) -> int:
        return len(self.counted_ids)

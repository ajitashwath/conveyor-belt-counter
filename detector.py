"""Object detection.  Two back-ends, one interface, all boxes in rectified metres.

1. YoloONNXDetector -- a small ONNX model (YOLOv8n at 640x360, fp32/fp16/int8).  This is
   the real-plant path: boxes come out in camera pixels, are projected through the
   calibration homography and become metres on the belt.  If no model file exists the
   factory falls back instead of crashing, so the demo always runs.

2. ClassicalDetector -- colour/contrast segmentation on the rectified belt, for simple
   objects (cartons, crates) and for the synthetic clip.  It does motion-compensated
   frame differencing: the previous frame is shifted by the measured belt motion and
   then subtracted, so belt texture does not fire.  A colour gate adds objects that are
   standing still (belt stopped) and would otherwise produce no difference at all.
   Touching blobs are split by a valley search on the row profile.

Why detect in the rectified view for the classical path?  There, one pixel is a fixed
size, so an area threshold in m^2 works at the near and the far end of the belt.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------------------
@dataclass
class Detection:
    """One detection, in rectified belt metres: x1, y1, x2, y2, score, class_id."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0

    @property
    def box(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float64)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def apply_clahe(grey: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """Local contrast normalisation.  Keeps a shadowed belt usable.

    CLAHE (contrast limited adaptive histogram equalisation) is applied on the
    luminance only, so colours do not shift.  It is cheap (~1 ms at this size) and it
    is what makes the detector survive a lamp switching off.
    """
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(grey)


# --------------------------------------------------------------------------------------
# Classical detector
# --------------------------------------------------------------------------------------
class ClassicalDetector:
    def __init__(
        self,
        rectifier,
        min_area_m2: float = 0.0015,
        max_area_m2: float = 0.30,
        diff_threshold: int = 18,
        sat_min: int = 70,
        value_delta: int = 28,
        split_touching: bool = True,
        use_motion: bool = False,
    ):
        self.rect = rectifier
        self.min_area_m2 = float(min_area_m2)
        self.max_area_m2 = float(max_area_m2)
        self.diff_threshold = int(diff_threshold)
        self.sat_min = int(sat_min)
        self.value_delta = int(value_delta)
        self.split_touching = bool(split_touching)
        # Motion differencing is off by default: an object on a belt moves WITH the belt,
        # so it cancels itself out.  Turn it on for scenes where objects move relative to
        # the belt (sliding, rotating, a person walking beside it).
        self.use_motion = bool(use_motion)

        self.prev_grey: np.ndarray | None = None
        self._len_estimate = 0.20  # metres, running median of un-split blob lengths

    # ---- main entry -------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray, shift_m: float = 0.0) -> list[Detection]:
        rect = self.rect.warp(frame_bgr)
        grey = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(grey, (3, 3), 0)

        if self.prev_grey is None or self.prev_grey.shape != grey.shape:
            self.prev_grey = grey
            return []

        # 1. Appearance gate.  On a conveyor the belt-locked object never moves relative
        #    to the belt surface, so "what changed between frames" is the wrong question.
        #    The right question is "what looks different from the belt surface around
        #    it": saturated (coloured), clearly brighter, or clearly darker than the
        #    local belt background.  The background is a large box blur, so uneven
        #    lighting across the belt does not matter (a global threshold would fire on
        #    the bright far end of the belt).
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val_i = hsv[:, :, 2].astype(np.int16)
        local_bg = cv2.blur(hsv[:, :, 2], (61, 61)).astype(np.int16)
        brighter = (val_i - local_bg) > self.value_delta
        colour = ((sat > self.sat_min) | brighter).astype(np.uint8) * 255

        # Lighting robustness for this path comes from the local background above: the
        # test is relative to the belt around the object, so a lamp dimming or a shadow
        # crossing the belt does not move the threshold.  (A dark object on a dark belt
        # is a job for the trained detector, not for colour segmentation.)

        mask = colour
        if self.use_motion:
            # Optional: motion-compensated difference, aligned by the measured belt
            # shift.  Catches objects that move relative to the belt surface.
            shift_px = shift_m * self.rect.px_per_m
            aligned = cv2.warpAffine(
                self.prev_grey,
                np.float32([[1, 0, 0], [0, 1, shift_px]]),
                (grey.shape[1], grey.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            diff = cv2.absdiff(grey, aligned)
            motion = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.bitwise_or(colour, motion)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        self.prev_grey = grey

        # 3. Contours -> metric boxes.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ppm = self.rect.px_per_m
        raw_boxes: list[tuple[int, int, int, int]] = []
        for c in contours:
            area_m2 = cv2.contourArea(c) / (ppm * ppm)
            if area_m2 < self.min_area_m2 or area_m2 > self.max_area_m2:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # Reject slivers: an object on this belt is never thinner than 2 cm.
            if min(w, h) / ppm < 0.02:
                continue
            raw_boxes.append((x, y, x + w, y + h))

        # 4. Split boxes that hold several touching objects.
        boxes: list[tuple[int, int, int, int]] = []
        for b in raw_boxes:
            if self.split_touching:
                parts = self._split(mask, hsv, b)
                if len(parts) > 1:
                    boxes.extend(parts)
                    continue
            boxes.append(b)
            length_m = (b[3] - b[1]) / ppm
            if 0.06 < length_m < 0.30:   # do not let merged blobs inflate the estimate
                self._len_estimate = 0.9 * self._len_estimate + 0.1 * length_m

        # 4b. Drop duplicates.  A split that was too eager leaves two boxes on one
        #     object; two tracks would then cross the line and count twice.  Boxes are
        #     kept largest first, and a box that overlaps an accepted one, or whose
        #     centre falls inside it, is dropped.
        boxes = _dedupe_boxes(boxes)

        # 5. Score: a blob that also has colour support is trusted more than one that
        #    only shows up in the difference image.  The tracker's two-stage association
        #    uses this score, so it must mean something.
        dets: list[Detection] = []
        for (x1, y1, x2, y2) in boxes:
            roi_colour = colour[y1:y2, x1:x2]
            roi_mask = mask[y1:y2, x1:x2]
            if roi_mask.size == 0:
                continue
            support = float(roi_colour.mean()) / 255.0
            dets.append(
                Detection(
                    x1=x1 / ppm,
                    y1=y1 / ppm,
                    x2=x2 / ppm,
                    y2=y2 / ppm,
                    score=float(np.clip(0.45 + 0.5 * support, 0.1, 0.95)),
                )
            )
        return dets

    # ---- touching objects --------------------------------------------------------------
    def _split_hue(self, hsv_roi: np.ndarray, sub: np.ndarray, ox: int, oy: int) -> list[tuple[int, int, int, int]]:
        """Separate two touching objects that have different hues.

        Otsu on the hue of the saturated pixels inside the blob finds the split when the
        two colours are far apart.  The result is accepted only if both sides hold at
        least 20 % of the pixels and the two mean hues differ by more than 20 degrees,
        so a single object with a highlight or a printed label is not cut in two.
        """
        hue, sat = hsv_roi[:, :, 0], hsv_roi[:, :, 1]
        sel = (sub > 0) & (sat > self.sat_min)
        ys, xs = np.where(sel)
        if len(xs) < 150:
            return []

        hv = hue[ys, xs].astype(np.int16)
        # Otsu needs 8-bit single channel; hue is 0..179, so uint8 is lossless here.
        thr, _ = cv2.threshold(hv.astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        side_a = hv < thr
        frac_a = float(side_a.mean())
        if not (0.2 <= frac_a <= 0.8):
            return []
        mean_a, mean_b = float(hv[side_a].mean()), float(hv[~side_a].mean())
        sep = abs(mean_a - mean_b)
        sep = min(sep, 180 - sep)          # hue is circular in OpenCV (0..179)
        if sep < 20:
            return []

        # Same rule as the watershed: a real two-object split separates them along the
        # belt axis.  If the two colours sit side by side across the belt, this is one
        # object with a label or a two-tone face, not two objects.
        ca = (float(xs[side_a].mean()), float(ys[side_a].mean()))
        cb = (float(xs[~side_a].mean()), float(ys[~side_a].mean()))
        if abs(ca[1] - cb[1]) < abs(ca[0] - cb[0]):
            return []

        boxes = []
        for mask_side in (side_a, ~side_a):
            bx, by = xs[mask_side], ys[mask_side]
            boxes.append(
                (ox + int(bx.min()), oy + int(by.min()), ox + int(bx.max()) + 1, oy + int(by.max()) + 1)
            )
        return boxes

    def _split_watershed(self, sub: np.ndarray, x1: int, y1: int) -> list[tuple[int, int, int, int]]:
        return _watershed_parts(sub, x1, y1)

    def _split(self, mask: np.ndarray, hsv: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
        """Split a blob that holds two touching objects.

        Three methods, cheapest first:
          1. Hue split.  Two objects of different colours that touch produce one
             saturated blob; hue separates them even with no geometric waist.
          2. Distance-transform watershed.  Two peaks with a valley between them.
          3. Row-profile valley along the belt axis, as a last resort.
        All are heuristics: two same-colour objects pressed flush together cannot be
        separated by shape or colour, and a pile needs a trained detector.
        """
        x1, y1, x2, y2 = box
        h = y2 - y1
        if h / self.rect.px_per_m < 0.09:      # 9 cm: too short to hold two objects
            return [box]
        sub = mask[y1:y2, x1:x2]
        if sub.size == 0:
            return [box]

        parts = self._split_hue(hsv[y1:y2, x1:x2], sub, x1, y1)
        if len(parts) > 1:
            return parts

        parts = self._split_watershed(sub, x1, y1)
        if len(parts) > 1:
            return parts
        prof = sub.sum(axis=1) / 255.0
        med = float(np.median(prof[prof > 0])) if np.any(prof > 0) else 0.0
        if med <= 0:
            return [box]
        thin = prof < 0.45 * med

        cuts = []
        run = 0
        for i, t in enumerate(thin):
            if t:
                run += 1
            else:
                if run >= 2:
                    cuts.append(i - run // 2)
                run = 0
        if run >= 2:
            cuts.append(len(thin) - run // 2)

        # Keep cuts away from the ends (an object's own rounded corners are not a split).
        margin = int(0.12 * h)
        cuts = [c for c in cuts if margin < c < h - margin]
        if not cuts:
            return [box]

        edges = [0] + cuts + [h]
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 6:
                continue
            out.append((x1, y1 + a, x2, y1 + b))
        return out if len(out) > 1 else [box]


# --------------------------------------------------------------------------------------
# YOLOv8 ONNX detector
# --------------------------------------------------------------------------------------
class YoloONNXDetector:
    """Minimal YOLOv8 ONNX runner: letterbox in, NMS, metric boxes out.

    Accepts an fp32, fp16 or int8 quantised model -- the weights are just bytes here.
    Export with:
        pip install ultralytics
        yolo export model=yolov8n.pt format=onnx imgsz=640,360 simplify=True
        yolo export model=yolov8n.pt format=onnx int8=True data=coco.yaml imgsz=640
    """

    def __init__(
        self,
        model_path: str,
        rectifier,
        input_size: tuple[int, int] = (640, 360),
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        class_filter: list[int] | None = None,
    ):
        import onnxruntime as ort  # imported here so the classical path needs no ORT

        self.rect = rectifier
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.conf = float(conf_threshold)
        self.iou = float(iou_threshold)
        self.class_filter = set(class_filter or [])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, (onnxruntime_cpu_count() or 4)))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # ---- preprocessing ------------------------------------------------------------------
    def _letterbox(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        s = min(self.input_w / w, self.input_h / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)
        dx, dy = (self.input_w - nw) // 2, (self.input_h - nh) // 2
        # Lighting robustness before the network: CLAHE on the luminance only, so a dim
        # or back-lit belt still presents clean edges to the model.  Colours are kept.
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = apply_clahe(lab[:, :, 0])
        resized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0           # BGR -> RGB
        blob = np.transpose(blob, (2, 0, 1))[None]                      # NCHW
        return np.ascontiguousarray(blob), s, dx, dy

    # ---- main entry ---------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray, shift_m: float = 0.0) -> list[Detection]:
        blob, s, dx, dy = self._letterbox(frame_bgr)
        out = self.session.run(None, {self.input_name: blob})[0]
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:      # (84, N) -> (N, 84)
            out = out.T
        if out.shape[0] == 0:
            return []

        boxes_xywh = out[:, :4]
        cls_scores = out[:, 4:]
        class_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(class_ids)), class_ids]

        keep = scores >= self.conf
        if self.class_filter:
            keep &= np.isin(class_ids, list(self.class_filter))
        if not np.any(keep):
            return []
        boxes_xywh, scores, class_ids = boxes_xywh[keep], scores[keep], class_ids[keep]

        # cx, cy, w, h (letterboxed pixels) -> x, y, w, h (camera pixels)
        cx = (boxes_xywh[:, 0] - dx) / s
        cy = (boxes_xywh[:, 1] - dy) / s
        bw = boxes_xywh[:, 2] / s
        bh = boxes_xywh[:, 3] / s
        x = cx - bw / 2
        y = cy - bh / 2

        nms_boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x, y, bw, bh)]
        idx = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf, self.iou)
        if len(idx) == 0:
            return []
        idx = np.array(idx).reshape(-1)

        dets: list[Detection] = []
        for i in idx:
            px1, py1 = float(x[i]), float(y[i])
            px2, py2 = px1 + float(bw[i]), py1 + float(bh[i])
            # Project the box corners into belt metres.  A perspective box is not a
            # rectangle, so take the axis-aligned bound in the rectified plane.
            mx1, my1 = self.rect.to_rect(px1, py1)
            mx2, my2 = self.rect.to_rect(px2, py2)
            bx1, bx2 = min(mx1, mx2), max(mx1, mx2)
            by1, by2 = min(my1, my2), max(my1, my2)
            if bx2 <= bx1 or by2 <= by1:
                continue
            dets.append(
                Detection(x1=bx1, y1=by1, x2=bx2, y2=by2, score=float(scores[i]), class_id=int(class_ids[i]))
            )
        return dets


def _dedupe_boxes(boxes, iou_max: float = 0.45):
    """Remove boxes that describe the same object twice (largest box wins)."""
    if len(boxes) < 2:
        return boxes
    order = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept: list[tuple[int, int, int, int]] = []
    for b in order:
        bx1, by1, bx2, by2 = b
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        duplicate = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k
            inter = max(0, min(bx2, kx2) - max(bx1, kx1)) * max(0, min(by2, ky2) - max(by1, ky1))
            union = (bx2 - bx1) * (by2 - by1) + (kx2 - kx1) * (ky2 - ky1) - inter
            iou = inter / max(union, 1)
            inside = kx1 <= cx <= kx2 and ky1 <= cy <= ky2
            if iou > iou_max or inside:
                duplicate = True
                break
        if not duplicate:
            kept.append(b)
    return kept


def _watershed_parts(sub: np.ndarray, ox: int, oy: int):
    """Distance-transform watershed: split one mask blob into its round parts.

    Returns a list of (x1, y1, x2, y2) in the parent image, or [] when the blob is a
    single object.  A part that is a tiny splinter of the blob is rejected: it is a
    noise bump, not an object.
    """
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 4.0:
        return []

    # Seeds = local maxima of the distance transform, not a fixed fraction of the
    # global maximum.  A fixed fraction misses the smaller object of a pair, because
    # its peak is lower than the big object's peak.
    peaks = cv2.dilate(dist, np.ones((5, 5), np.uint8))
    seeds = ((dist >= peaks - 1e-3) & (dist >= 0.35 * dmax)).astype(np.uint8)
    n, labels = cv2.connectedComponents(seeds)
    if n - 1 < 2:            # one seed: one object
        return []

    # A real pair of touching objects has a waist: the distance transform along the line
    # between the two peaks must dip well below both peaks.  One object with a groove
    # (a carton flap, a printed band) gives two peaks but no waist, and must not be
    # split -- that would create a fragment ID and an extra count.
    seed_info = []
    for label in range(1, n):
        ys, xs = np.where(labels == label)
        seed_info.append((len(xs), float(xs.mean()), float(ys.mean()), float(dist[ys, xs].max())))
    seed_info.sort(key=lambda s: -s[0])
    _, ax, ay, apk = seed_info[0]
    _, bx, by, bpk = seed_info[1]
    samples = 24
    line = [(ax + (bx - ax) * k / samples, ay + (by - ay) * k / samples) for k in range(1, samples)]
    valley = min(float(dist[int(round(y)), int(round(x))]) for x, y in line)
    if valley > 0.9 * min(apk, bpk):
        return []

    markers = labels.astype(np.int32) + 1
    unknown = (sub > 0) & (seeds == 0)
    markers[unknown] = 0
    image = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(image, markers)

    total = float(np.count_nonzero(sub))
    parts = []
    centroids = []
    for label in range(2, n + 1):
        ys, xs = np.where(markers == label)
        if len(xs) < max(10, 0.15 * total):
            return []          # unbalanced split: keep the blob whole
        parts.append((ox + int(xs.min()), oy + int(ys.min()), ox + int(xs.max()) + 1, oy + int(ys.max()) + 1))
        centroids.append((float(xs.mean()), float(ys.mean()), len(xs)))
    if len(parts) < 2:
        return []

    # Objects queue along the belt: a real split separates them mainly along y.  If the
    # two biggest parts sit side by side across the belt, this is one odd-shaped object
    # (a notch, a handle) and splitting it would double count.
    centroids.sort(key=lambda c: -c[2])
    (x1c, y1c, _), (x2c, y2c, _) = centroids[0], centroids[1]
    if abs(y1c - y2c) < abs(x1c - x2c):
        return []
    return parts


def onnxruntime_cpu_count() -> int:
    try:
        import os

        return os.cpu_count() or 4
    except Exception:  # pragma: no cover
        return 4


# --------------------------------------------------------------------------------------
def build_detector(config: dict, rectifier):
    """Pick a back-end from config.  mode: auto | onnx | classical."""
    import os

    dcfg = dict(config.get("detector", {}))
    mode = str(dcfg.get("mode", "auto")).lower()
    model_path = dcfg.get("model_path", "models/yolov8n.onnx")

    use_onnx = mode == "onnx" or (mode == "auto" and model_path and os.path.exists(model_path))
    if use_onnx:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"detector.mode is 'onnx' but {model_path} is missing. "
                "Export yolov8n (see detector.py) or set mode to 'classical'."
            )
        try:
            det = YoloONNXDetector(
                model_path,
                rectifier,
                input_size=tuple(dcfg.get("input_size", [640, 360])),
                conf_threshold=dcfg.get("conf_threshold", 0.35),
                iou_threshold=dcfg.get("iou_threshold", 0.5),
                class_filter=dcfg.get("class_filter", []),
            )
            print(f"[detector] ONNX model: {model_path}")
            return det
        except Exception as exc:  # noqa: BLE001 - a demo must still start
            if mode == "onnx":
                raise
            print(f"[detector] ONNX unavailable ({exc}); using the classical detector.")
    else:
        print("[detector] classical colour/motion detector (no ONNX model found)")

    return ClassicalDetector(
        rectifier,
        min_area_m2=dcfg.get("min_area_m2", 0.0015),
        max_area_m2=dcfg.get("max_area_m2", 0.3),
        diff_threshold=dcfg.get("diff_threshold", 18),
        sat_min=dcfg.get("hsv_saturation_min", 70),
        value_delta=dcfg.get("hsv_value_delta", 28),
        split_touching=dcfg.get("split_touching", True),
        use_motion=dcfg.get("use_motion", False),
    )

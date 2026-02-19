"""
YOLOv5n-based person detection with lightweight centroid tracking.

Detects people in camera frames using a compact YOLO model loaded via
torch.hub and assigns stable IDs across frames using Euclidean centroid
matching (no deep re-ID features needed for the expected 1-5 person range).
"""

import math
import numpy as np
import torch
from dataclasses import dataclass


@dataclass
class PersonDetection:
    """Single detected person in the current frame."""
    id: int
    x: int              # Centre x (image pixels)
    y: int              # Centre y (image pixels)
    w: int              # Bounding-box width
    h: int              # Bounding-box height
    score: float = 0.0  # Detection confidence 0-1
    depth: float = 0.0  # Normalised depth (0=far, 1=close)


class _CentroidTracker:
    """Greedy nearest-centroid tracker for stable person IDs."""

    def __init__(self, max_disappeared: int = 15, max_distance: float = 120.0):
        self._next_id = 1
        self._objects: dict[int, np.ndarray] = {}
        self._disappeared: dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: list[tuple[int, int]]) -> dict[int, tuple[int, int]]:
        """
        Accept a list of (cx, cy) centroids for the current frame.
        Returns {person_id: (cx, cy)} with stable IDs.
        """
        if not detections:
            for oid in list(self._disappeared):
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self.max_disappeared:
                    del self._objects[oid]
                    del self._disappeared[oid]
            return {}

        input_centroids = np.array(detections, dtype=np.float32)

        if not self._objects:
            for cent in input_centroids:
                self._register(cent)
        else:
            object_ids = list(self._objects.keys())
            object_centroids = np.array(
                [self._objects[oid] for oid in object_ids], dtype=np.float32
            )

            dists = np.linalg.norm(
                object_centroids[:, None, :] - input_centroids[None, :, :],
                axis=2,
            )

            rows = dists.min(axis=1).argsort()
            cols = dists.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if dists[row, col] > self.max_distance:
                    continue
                oid = object_ids[row]
                self._objects[oid] = input_centroids[col]
                self._disappeared[oid] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(len(object_ids))) - used_rows
            unused_cols = set(range(len(input_centroids))) - used_cols

            for row in unused_rows:
                oid = object_ids[row]
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self.max_disappeared:
                    del self._objects[oid]
                    del self._disappeared[oid]

            for col in unused_cols:
                self._register(input_centroids[col])

        return {
            oid: (int(c[0]), int(c[1]))
            for oid, c in self._objects.items()
            if self._disappeared.get(oid, 0) == 0
        }

    def _register(self, centroid: np.ndarray):
        self._objects[self._next_id] = centroid
        self._disappeared[self._next_id] = 0
        self._next_id += 1

    def reset(self):
        self._objects.clear()
        self._disappeared.clear()
        self._next_id = 1


class PersonDetector:
    """
    Detects and tracks people using YOLOv5n via torch.hub.

    The model is loaded once and runs inference per frame (or every N frames
    in advanced pipeline mode).  Only the COCO ``person`` class (id 0) is
    kept; all other classes are suppressed at the model level.
    """

    COCO_PERSON_CLASS = 0

    def __init__(
        self,
        model_type: str = "yolov5n",
        device: str = "cpu",
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45,
        max_detections: int = 10,
        input_size: int = 384,
    ):
        self.model_type = model_type
        self.device = device
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.max_detections = max_detections
        self.input_size = input_size
        self.model = None
        self._loaded = False
        self._tracker = _CentroidTracker(max_disappeared=20, max_distance=150.0)

    def load_model(self):
        """Download / cache and load the YOLO model.

        NOTE: Recent yolov5 hub support depends on the `ultralytics` package.
        If it is not installed, person detection will be disabled but the rest
        of the app will continue to run.
        """
        print(f"[Person] Loading {self.model_type} model on {self.device} ...")
        try:
            self.model = torch.hub.load(
                "ultralytics/yolov5",
                self.model_type,
                pretrained=True,
                trust_repo=True,
            )
        except ModuleNotFoundError as e:
            if "ultralytics" in str(e):
                print(
                    "[Person][WARN] Missing 'ultralytics' package required for "
                    "YOLOv5 hub model. Person detection will be disabled.\n"
                    "Install it with: pip install ultralytics"
                )
                self._loaded = False
                self.model = None
                return
            raise

        self.model.classes = [self.COCO_PERSON_CLASS]
        self.model.conf = self.conf_thresh
        self.model.iou = self.iou_thresh
        self.model.max_det = self.max_detections

        if self.device != "cpu":
            self.model.to(self.device)

        self._loaded = True
        print("[Person] Model loaded successfully.")

    def detect(self, frame, depth_map=None) -> list[PersonDetection]:
        """
        Run person detection on a BGR frame.

        If *depth_map* (float32, same H/W as frame, 0-1 normalised) is
        provided, each detection gets its centre-region depth attached.
        """
        if not self._loaded:
            return []

        h_orig, w_orig = frame.shape[:2]

        results = self.model(frame, size=self.input_size)
        preds = results.xyxy[0].cpu().numpy()

        centroids = []
        raw_boxes = []

        for det in preds:
            x1, y1, x2, y2, conf, cls = det[:6]
            if int(cls) != self.COCO_PERSON_CLASS:
                continue
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            bw = x2 - x1
            bh = y2 - y1
            centroids.append((cx, cy))
            raw_boxes.append((cx, cy, bw, bh, float(conf)))

        tracked = self._tracker.update(centroids)

        id_map: dict[tuple[int, int], int] = {}
        for pid, (tcx, tcy) in tracked.items():
            id_map[(tcx, tcy)] = pid

        persons: list[PersonDetection] = []
        for cx, cy, bw, bh, conf in raw_boxes:
            best_pid = None
            best_dist = float("inf")
            for (tcx, tcy), pid in id_map.items():
                d = math.hypot(cx - tcx, cy - tcy)
                if d < best_dist:
                    best_dist = d
                    best_pid = pid
            if best_pid is None:
                continue

            depth_val = 0.0
            if depth_map is not None:
                region_h = max(1, bh // 4)
                region_w = max(1, bw // 4)
                ry1 = max(0, cy - region_h)
                ry2 = min(h_orig, cy + region_h)
                rx1 = max(0, cx - region_w)
                rx2 = min(w_orig, cx + region_w)
                if ry2 > ry1 and rx2 > rx1:
                    depth_val = float(np.mean(depth_map[ry1:ry2, rx1:rx2]))

            persons.append(PersonDetection(
                id=best_pid,
                x=cx, y=cy, w=bw, h=bh,
                score=conf,
                depth=depth_val,
            ))

        return persons

    def is_loaded(self):
        return self._loaded

    def reset_tracker(self):
        self._tracker.reset()

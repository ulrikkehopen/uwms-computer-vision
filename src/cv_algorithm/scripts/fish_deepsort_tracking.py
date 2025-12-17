import argparse
import collections
import time
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

"""
fish_deepsort_tracking.py

Lightweight DeepSORT-like tracker optimized for embedded boards (Khadas VIM4).
- Uses lightweight color-histogram appearance descriptors (no deep model).
- Simple constant-velocity smoothing (not full Kalman) to keep implementation small and dependency-light.
- Uses Hungarian assignment if scipy available, otherwise greedy matching.
- Includes a demo detector based on background subtraction for testing on video/camera.

Usage:
    python fish_deepsort_tracking.py --video path/to/video.mp4
    python fish_deepsort_tracking.py --camera 0

This file is intended as a starting point. Replace the detector with a stronger model (YOLO/SSD/TFLite) on your device for production use.
"""


try:
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Config
MAX_AGE = 30           # frames to keep "lost" tracks
N_INIT = 3             # frames before track is confirmed
MAX_COSINE_DISTANCE = 0.4
MIN_DET_CONF = 0.3
MIN_AREA = 200         # minimal detector area to consider
FEATURE_BINS = (8, 8)  # histogram bins (H, V) channels of HSV
ALPHA_SMOOTH = 0.8     # bbox exponential smoothing factor


# Utility functions
def iou(bbox1, bbox2):
    # bbox: [x1,y1,x2,y2]
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    w = max(0., x2 - x1)
    h = max(0., y2 - y1)
    inter = w * h
    area1 = (bbox1[2]-bbox1[0]) * (bbox1[3]-bbox1[1])
    area2 = (bbox2[2]-bbox2[0]) * (bbox2[3]-bbox2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def l2_normalize(x, eps=1e-6):
    norm = np.linalg.norm(x)
    if norm < eps:
        return x
    return x / norm

def cosine_distance(a, b):
    # a: (M, d), b: (N, d) -> (M, N)
    if a.ndim == 1:
        a = a[np.newaxis, :]
    if b.ndim == 1:
        b = b[np.newaxis, :]
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
    return 1.0 - np.dot(a, b.T)


# Feature extractor: color histogram in HSV of the bbox region (fast and tiny)
class ColorHistogram:
    def __init__(self, bins=FEATURE_BINS):
        self.bins = bins

    def extract(self, frame, bbox):
        x1, y1, x2, y2 = [int(max(0, v)) for v in bbox]
        h, w = frame.shape[:2]
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros(self.bins[0] * self.bins[1], dtype=np.float32)
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # use H and V channels for robustness underwater
        hist = cv2.calcHist([hsv], [0, 2], None, self.bins, [0, 180, 0, 256])
        hist = hist.flatten()
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        return hist


# Track object
class Track:
    _next_id = 1

    def __init__(self, bbox, feature):
        self.id = Track._next_id
        Track._next_id += 1

        self.bbox = np.array(bbox, dtype=np.float32)  # x1,y1,x2,y2
        self.smooth_bbox = self.bbox.copy()
        self.feature = l2_normalize(feature.astype(np.float32))
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = False
        self.history = []

    def predict(self):
        # we do a simple prediction by continuing velocity computed from history
        if len(self.history) >= 1:
            prev = self.history[-1]
            vel = self.smooth_bbox - prev
            self.smooth_bbox = self.smooth_bbox + vel
        self.age += 1
        self.time_since_update += 1
        self.history.append(self.smooth_bbox.copy())
        if len(self.history) > 5:
            self.history.pop(0)

    def update(self, bbox, feature):
        # update bbox via exponential smoothing and update appearance
        bbox = np.array(bbox, dtype=np.float32)
        self.smooth_bbox = ALPHA_SMOOTH * self.smooth_bbox + (1.0 - ALPHA_SMOOTH) * bbox
        self.bbox = bbox
        self.feature = 0.9 * self.feature + 0.1 * l2_normalize(feature.astype(np.float32))
        self.feature = l2_normalize(self.feature)
        self.hits += 1
        self.time_since_update = 0
        if not self.confirmed and self.hits >= N_INIT:
            self.confirmed = True


# DeepSort-like manager
class DeepSort:
    def __init__(self, max_age=MAX_AGE, max_dist=MAX_COSINE_DISTANCE):
        self.tracks = []
        self.max_age = max_age
        self.max_dist = max_dist
        self.extractor = ColorHistogram()

    def predict(self):
        for t in self.tracks:
            t.predict()

    def update(self, frame, detections):
        """
        detections: list of [x1,y1,x2,y2,conf,class_id] or [x1,y1,x2,y2]
        Returns: list of confirmed tracks with bbox and id
        """
        # prepare detections
        det_bboxes = []
        det_feats = []
        for d in detections:
            if len(d) >= 5 and d[4] < MIN_DET_CONF:
                continue
            x1, y1, x2, y2 = d[0], d[1], d[2], d[3]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < MIN_AREA:
                continue
            det_bboxes.append([x1, y1, x2, y2])
            feat = self.extractor.extract(frame, (x1, y1, x2, y2))
            det_feats.append(feat)
        if len(det_bboxes) == 0:
            # no detections: increase age and remove old tracks
            for t in self.tracks:
                t.time_since_update += 1
            self._remove_dead_tracks()
            return self._get_confirmed_tracks()

        det_bboxes = np.array(det_bboxes, dtype=np.float32)
        det_feats = np.array(det_feats, dtype=np.float32)

        # Predict existing tracks first
        for t in self.tracks:
            t.predict()

        # Build cost matrix (cosine distance)
        track_feats = np.array([t.feature for t in self.tracks], dtype=np.float32) if self.tracks else np.zeros((0, det_feats.shape[1]), dtype=np.float32)
        if len(track_feats) > 0:
            cost = cosine_distance(track_feats, det_feats)  # (T, D)
        else:
            cost = np.zeros((0, det_feats.shape[0]), dtype=np.float32)

        # Solve assignment
        if _HAS_SCIPY and cost.size > 0:
            row_ind, col_ind = linear_sum_assignment(cost)
            matched, unmatched_tracks, unmatched_dets = [], [], []
            matched = []
            assigned_tracks = set()
            assigned_dets = set()
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= self.max_dist:
                    matched.append((r, c))
                    assigned_tracks.add(r)
                    assigned_dets.add(c)
            unmatched_tracks = [i for i in range(len(self.tracks)) if i not in assigned_tracks]
            unmatched_dets = [j for j in range(det_bboxes.shape[0]) if j not in assigned_dets]
        else:
            # greedy matching fallback
            matched = []
            unmatched_tracks = list(range(len(self.tracks)))
            unmatched_dets = list(range(det_bboxes.shape[0]))
            if cost.size > 0:
                # iterate smallest cost
                cost_copy = cost.copy()
                while cost_copy.size:
                    idx = np.unravel_index(np.argmin(cost_copy, axis=None), cost_copy.shape)
                    r, c = idx
                    if cost_copy[r, c] > self.max_dist:
                        break
                    matched.append((r, c))
                    # mark row/col as used by setting to large
                    cost_copy[r, :] = 1e6
                    cost_copy[:, c] = 1e6
                assigned_tracks = {m[0] for m in matched}
                assigned_dets = {m[1] for m in matched}
                unmatched_tracks = [i for i in range(len(self.tracks)) if i not in assigned_tracks]
                unmatched_dets = [j for j in range(det_bboxes.shape[0]) if j not in assigned_dets]

        # Update matched
        for t_idx, d_idx in matched:
            self.tracks[t_idx].update(det_bboxes[d_idx], det_feats[d_idx])

        # Create new tracks for unmatched detections
        for j in unmatched_dets:
            self.tracks.append(Track(det_bboxes[j], det_feats[j]))

        # Remove old tracks
        self._remove_dead_tracks()

        return self._get_confirmed_tracks()

    def _get_confirmed_tracks(self):
        out = []
        for t in self.tracks:
            if t.confirmed and t.time_since_update == 0:
                bbox = t.smooth_bbox.astype(int).tolist()
                out.append({"id": t.id, "bbox": bbox})
        return out

    def _remove_dead_tracks(self):
        new_tracks = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                new_tracks.append(t)
        self.tracks = new_tracks


# Simple motion detector for demo: background subtractor -> contours
class SimpleMotionDetector:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    def detect(self, frame):
        fg = self.bg.apply(frame)
        _, th = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        # morphology to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < MIN_AREA:
                continue
            dets.append([x, y, x + w, y + h, 1.0])
        return dets


# Visualization helpers
def draw_tracks(frame, tracks):
    for t in tracks:
        x1, y1, x2, y2 = t["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 50), 2)
        cv2.putText(frame, f'ID {t["id"]}', (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 50), 2)
    return frame


# Demo main
def main(args):
    cap = cv2.VideoCapture(args.video if args.video is not None else args.camera)
    if not cap.isOpened():
        print("Cannot open video/camera")
        return
    detector = SimpleMotionDetector()
    tracker = DeepSort()
    fps_avg = 0.0
    last_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame)
        tracker.predict()
        tracks = tracker.update(frame, detections)

        frame = draw_tracks(frame, tracks)

        # simple FPS
        now = time.time()
        dt = now - last_time
        last_time = now
        fps = 1.0 / dt if dt > 0 else 0.0
        fps_avg = fps_avg * 0.9 + fps * 0.1
        cv2.putText(frame, f'FPS {fps_avg:.1f}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("DeepSort Demo (color-hist features)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lightweight DeepSORT demo for Khadas VIM4")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default 0)")
    args = parser.parse_args()
    main(args)
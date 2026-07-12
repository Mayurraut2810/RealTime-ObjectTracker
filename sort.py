"""
sort.py
--------
A compact implementation of SORT (Simple Online and Realtime Tracking).

Each tracked object is modeled with a constant-velocity Kalman filter over
its bounding box [x, y, s, r] (center-x, center-y, scale/area, aspect-ratio).
Frame-to-frame association between detections and existing tracks is solved
with the Hungarian algorithm (via scipy.optimize.linear_sum_assignment) using
IoU (Intersection-over-Union) as the cost metric.

Reference: Bewley et al., "Simple Online and Realtime Tracking" (2016).
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    """
    Computes IoU between two sets of bounding boxes in [x1, y1, x2, y2] form.
    Returns an (len(bb_test) x len(bb_gt)) IoU matrix.
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - intersection
    return intersection / np.maximum(union, 1e-6)


def bbox_to_z(bbox):
    """Convert [x1, y1, x2, y2] -> [cx, cy, scale(area), aspect_ratio]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-6)
    return np.array([cx, cy, s, r]).reshape((4, 1))


def x_to_bbox(x, score=None):
    """Convert Kalman state [cx, cy, s, r, ...] -> [x1, y1, x2, y2]."""
    w = np.sqrt(max(x[2] * x[3], 0))
    h = x[2] / w if w != 0 else 0
    x1 = x[0] - w / 2.0
    y1 = x[1] - h / 2.0
    x2 = x[0] + w / 2.0
    y2 = x[1] + h / 2.0
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


class KalmanBoxTracker:
    """Represents the internal state of an individual tracked object."""

    count = 0

    def __init__(self, bbox, class_id=None, class_name=None):
        # Constant velocity model: state = [cx, cy, s, r, vcx, vcy, vs]
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0  # high uncertainty for initial velocities
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = bbox_to_z(bbox)

        self.time_since_update = 0
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.class_id = class_id
        self.class_name = class_name

    def update(self, bbox, class_id=None, class_name=None):
        """Update state with an observed bounding box."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(bbox_to_z(bbox))
        if class_id is not None:
            self.class_id = class_id
            self.class_name = class_name

    def predict(self):
        """Advance the state vector and return the predicted bounding box."""
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(x_to_bbox(self.kf.x)[0])
        return self.history[-1]

    def get_state(self):
        """Return the current bounding box estimate."""
        return x_to_bbox(self.kf.x)[0]


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assigns detections to tracked objects using IoU + Hungarian algorithm.
    Returns: matches, unmatched_detections, unmatched_trackers
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    iou_matrix = iou_batch(detections, trackers)

    if min(iou_matrix.shape) > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_indices = np.array(list(zip(row_ind, col_ind)))
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort:
    """
    SORT: manages the full set of KalmanBoxTracker objects across frames.
    """

    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        """
        max_age: frames a track survives without a matching detection
        min_hits: consecutive hits required before a track is reported
        iou_threshold: minimum IoU to accept a detection-track match
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        """
        detections: list of dicts, each with keys:
            'bbox' -> [x1, y1, x2, y2], 'score' -> float,
            'class_id' -> int, 'class_name' -> str
        Returns a list of dicts: [{'id', 'bbox', 'class_id', 'class_name'}, ...]
        for tracks currently considered confirmed.
        """
        self.frame_count += 1

        dets = np.array([d['bbox'] for d in detections]) if len(detections) > 0 else np.empty((0, 4))

        # Predict new locations for existing trackers
        predicted = np.zeros((len(self.trackers), 4))
        to_delete = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            predicted[t] = pos
            if np.any(np.isnan(pos)):
                to_delete.append(t)

        predicted = np.ma.compress_rows(np.ma.masked_invalid(predicted))
        for t in reversed(to_delete):
            self.trackers.pop(t)

        matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, predicted, self.iou_threshold
        )

        # Update matched trackers with assigned detections
        for m in matches:
            det_idx, trk_idx = int(m[0]), int(m[1])
            self.trackers[trk_idx].update(
                dets[det_idx],
                class_id=detections[det_idx].get('class_id'),
                class_name=detections[det_idx].get('class_name'),
            )

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            i = int(i)
            trk = KalmanBoxTracker(
                dets[i],
                class_id=detections[i].get('class_id'),
                class_name=detections[i].get('class_name'),
            )
            self.trackers.append(trk)

        # Build output and remove dead tracks
        results = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                results.append({
                    'id': trk.id,
                    'bbox': trk.get_state().tolist(),
                    'class_id': trk.class_id,
                    'class_name': trk.class_name,
                })
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return results

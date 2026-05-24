"""YOLO 手部关键点跨帧跟踪与 EMA 平滑"""

import numpy as np

from hand_landmarks import NUM_HAND_KEYPOINTS


class HandKeypointSmoother:
    """
    跨帧匹配同一只手，并对 21 个关键点做 EMA 平滑。
    匹配依据：手腕 (index 0) 的像素距离。
    """

    def __init__(self, alpha=0.45, max_match_dist=100, max_missing_frames=8):
        """
        alpha: 新帧权重，越大越灵敏，越小越平滑（推荐 0.35~0.55）
        max_match_dist: 手腕匹配最大像素距离
        max_missing_frames: 连续多少帧未匹配则删除轨迹
        """
        self.alpha = alpha
        self.max_match_dist = max_match_dist
        self.max_missing_frames = max_missing_frames
        self._tracks = {}
        self._next_id = 0

    def reset(self):
        self._tracks.clear()
        self._next_id = 0

    def apply(self, result):
        """对 ultralytics Results 的关键点做跟踪平滑，原地更新 keypoints.data"""
        import torch

        if result.keypoints is None:
            self._age_unmatched(set())
            return result

        device = result.keypoints.data.device
        dtype = result.keypoints.data.dtype

        if result.keypoints.data.shape[0] == 0:
            self._age_unmatched(set())
            self._remove_stale()
            return result

        detections = []
        for kpts in result.keypoints.data:
            arr = kpts.cpu().numpy()
            if arr.shape[0] >= NUM_HAND_KEYPOINTS:
                detections.append(arr[:NUM_HAND_KEYPOINTS].astype(np.float32))

        smoothed = self._update(detections)
        if smoothed:
            result.keypoints.data = torch.tensor(
                np.stack(smoothed), device=device, dtype=dtype,
            )
        else:
            result.keypoints.data = torch.zeros(
                (0, NUM_HAND_KEYPOINTS, 3), device=device, dtype=dtype,
            )
        return result

    def _update(self, detections):
        if not detections and not self._tracks:
            return []

        matches, matched_det, matched_trk = self._match_detections(detections)
        self._age_unmatched(matched_trk)

        for det_idx, track_id in matches.items():
            self._tracks[track_id]['keypoints'] = self._ema(
                self._tracks[track_id]['keypoints'], detections[det_idx],
            )
            self._tracks[track_id]['missing'] = 0

        for det_idx, det in enumerate(detections):
            if det_idx not in matched_det:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = {
                    'keypoints': det.copy(),
                    'missing': 0,
                }

        self._remove_stale()

        active = [
            (tid, trk['keypoints'])
            for tid, trk in sorted(self._tracks.items())
            if trk['missing'] == 0
        ]
        return [kpts for _, kpts in active]

    def _match_detections(self, detections):
        matches = {}
        matched_det = set()
        matched_trk = set()
        if not self._tracks or not detections:
            return matches, matched_det, matched_trk

        candidates = []
        for det_idx, det in enumerate(detections):
            if det[0, 2] < 0.01:
                continue
            for track_id, track in self._tracks.items():
                prev = track['keypoints']
                if prev[0, 2] < 0.01:
                    continue
                dist = float(np.hypot(det[0, 0] - prev[0, 0], det[0, 1] - prev[0, 1]))
                if dist <= self.max_match_dist:
                    candidates.append((dist, det_idx, track_id))

        candidates.sort(key=lambda x: x[0])
        for _, det_idx, track_id in candidates:
            if det_idx in matched_det or track_id in matched_trk:
                continue
            matches[det_idx] = track_id
            matched_det.add(det_idx)
            matched_trk.add(track_id)

        return matches, matched_det, matched_trk

    def _age_unmatched(self, matched_trk):
        for track_id in self._tracks:
            if track_id not in matched_trk:
                self._tracks[track_id]['missing'] += 1

    def _remove_stale(self):
        stale = [
            tid for tid, trk in self._tracks.items()
            if trk['missing'] > self.max_missing_frames
        ]
        for tid in stale:
            del self._tracks[tid]

    def _ema(self, prev, raw):
        out = prev.copy()
        alpha = self.alpha
        for i in range(NUM_HAND_KEYPOINTS):
            if raw[i, 2] < 0.01:
                out[i, 2] = prev[i, 2] * 0.9
                continue
            if prev[i, 2] < 0.01:
                out[i] = raw[i]
            else:
                out[i, 0] = alpha * raw[i, 0] + (1 - alpha) * prev[i, 0]
                out[i, 1] = alpha * raw[i, 1] + (1 - alpha) * prev[i, 1]
                out[i, 2] = alpha * raw[i, 2] + (1 - alpha) * prev[i, 2]
        return out

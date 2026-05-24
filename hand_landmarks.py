"""手部 21 关键点定义（与 MediaPipe Hand 一致）"""

import numpy as np

NUM_HAND_KEYPOINTS = 21
KEYPOINT_MIN_CONF = 0.3
MAX_HAND_MATCH_DIST_PX = 120

# 与 MediaPipe HandLandmarksConnections.HAND_CONNECTIONS 完全一致
# 注意：不是 wrist→每根手指直连，拇指链为 0-1-2-3-4，掌骨为 1-5, 5-9, 9-13, 13-17 等
HAND_CONNECTIONS = [
    (0, 1), (1, 5), (9, 13), (13, 17), (5, 9), (0, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
]

LINE_COLOR = (0, 255, 0)    # 绿色连线 (BGR)
POINT_COLOR = (255, 0, 0)   # 红色关键点 (BGR)


def _extract_mp_hands(mp_result, img_w, img_h):
    hands = []
    if not mp_result or not mp_result.hand_landmarks:
        return hands
    for hand_landmarks, handedness in zip(mp_result.hand_landmarks, mp_result.handedness):
        points = [(lm.x * img_w, lm.y * img_h) for lm in hand_landmarks]
        hands.append({
            'side': handedness[0].category_name,
            'wrist': points[0],
            'landmarks': points,
            'conf': float(handedness[0].score),
        })
    return hands


def _extract_yolo_hands(yolo_result):
    hands = []
    if yolo_result.keypoints is None or yolo_result.keypoints.data.shape[0] == 0:
        return hands

    for hand_kpts in yolo_result.keypoints.data:
        kpts = hand_kpts.cpu().numpy()
        if kpts.shape[0] < NUM_HAND_KEYPOINTS:
            continue
        if kpts[0, 2] < KEYPOINT_MIN_CONF:
            continue
        hands.append({
            'wrist': (float(kpts[0, 0]), float(kpts[0, 1])),
            'landmarks': [(float(kpts[i, 0]), float(kpts[i, 1])) for i in range(NUM_HAND_KEYPOINTS)],
            'confs': [float(kpts[i, 2]) for i in range(NUM_HAND_KEYPOINTS)],
            'conf': float(kpts[:, 2].mean()),
        })
    return hands


def compare_hands_accuracy(mp_result, yolo_result, img_w, img_h):
    """
    匹配同一只手后，对比 21 个关键点的平均像素误差。
    按手腕距离匹配 MediaPipe 手与 YOLO 手检测结果。
    """
    mp_hands = _extract_mp_hands(mp_result, img_w, img_h)
    yolo_hands = _extract_yolo_hands(yolo_result)
    pairs = []
    used_yolo = set()

    for mp_hand in mp_hands:
        best_idx = None
        best_dist = float('inf')
        for idx, yolo_hand in enumerate(yolo_hands):
            if idx in used_yolo:
                continue
            dist = float(np.hypot(
                mp_hand['wrist'][0] - yolo_hand['wrist'][0],
                mp_hand['wrist'][1] - yolo_hand['wrist'][1],
            ))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx is None or best_dist > MAX_HAND_MATCH_DIST_PX:
            continue

        used_yolo.add(best_idx)
        yolo_hand = yolo_hands[best_idx]
        point_dists = []
        for i in range(NUM_HAND_KEYPOINTS):
            if yolo_hand['confs'][i] < KEYPOINT_MIN_CONF:
                continue
            mp_x, mp_y = mp_hand['landmarks'][i]
            yolo_x, yolo_y = yolo_hand['landmarks'][i]
            point_dists.append(float(np.hypot(mp_x - yolo_x, mp_y - yolo_y)))

        if not point_dists:
            continue

        pairs.append({
            'side': mp_hand['side'],
            'wrist_dist_px': best_dist,
            'mean_dist_px': sum(point_dists) / len(point_dists),
            'matched_points': len(point_dists),
            'mp_conf': mp_hand['conf'],
            'yolo_conf': yolo_hand['conf'],
        })
    return pairs


# 兼容旧接口名
compare_wrist_accuracy = compare_hands_accuracy

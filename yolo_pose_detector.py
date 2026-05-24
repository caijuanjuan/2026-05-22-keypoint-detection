"""YOLO 手部 21 关键点检测（GPU 推理，与 MediaPipe Hand 同格式）"""

import os
import urllib.request

import cv2

from hand_landmarks import (
    HAND_CONNECTIONS,
    KEYPOINT_MIN_CONF,
    LINE_COLOR,
    NUM_HAND_KEYPOINTS,
    POINT_COLOR,
)
from yolo_hand_tracker import HandKeypointSmoother

DEFAULT_MODEL_PATH = 'models/yolo26_hand_pose.pt'
DEFAULT_MODEL_URL = (
    'https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/'
    'resolve/main/checkpoints/yolo26_hand_pose.pt'
)


def download_hand_pose_model_if_needed(model_path=DEFAULT_MODEL_PATH, model_url=DEFAULT_MODEL_URL):
    """首次运行自动下载手部 21 关键点 YOLO 模型"""
    if os.path.exists(model_path):
        return True

    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    print(f"正在下载 YOLO 手部关键点模型: {model_path}")
    print(f"来源: {model_url}")
    try:
        urllib.request.urlretrieve(model_url, model_path)
        print("YOLO 手部模型下载完成")
        return True
    except Exception as e:
        print(f"错误：无法下载 YOLO 手部模型: {e}")
        print("也可手动下载后放到 models/yolo26_hand_pose.pt")
        return False


class YoloHandPoseDetector:
    """Ultralytics YOLO 手部 21 关键点检测，默认在 NVIDIA GPU 上推理"""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        device=0,
        model_url=DEFAULT_MODEL_URL,
        infer_size=640,
        enable_smoothing=True,
        smooth_alpha=0.45,
        track_max_dist=100,
        max_missing_frames=8,
    ):
        from ultralytics import YOLO
        import torch

        if not download_hand_pose_model_if_needed(model_path, model_url):
            raise FileNotFoundError(f"找不到 YOLO 手部模型: {model_path}")

        if torch.cuda.is_available():
            self.device = device
            device_name = torch.cuda.get_device_name(device)
        else:
            self.device = 'cpu'
            device_name = 'CPU'

        self.model = YOLO(model_path)
        self.infer_size = infer_size
        self.smoother = HandKeypointSmoother(
            alpha=smooth_alpha,
            max_match_dist=track_max_dist,
            max_missing_frames=max_missing_frames,
        ) if enable_smoothing else None

        infer_info = f"推理尺寸: {infer_size}px" if infer_size else "推理尺寸: 原图"
        print(f"YOLO Hand-Pose 模型: {model_path} | 推理设备: {device_name} | 关键点: 21 | {infer_info}")
        if self.smoother:
            print(f"  跟踪平滑: 开启 | alpha={smooth_alpha} | 匹配距离={track_max_dist}px")

    def reset_tracking(self):
        """新视频/摄像头会话前重置轨迹"""
        if self.smoother:
            self.smoother.reset()

    def detect(self, frame):
        """推理单帧，返回平滑后的 ultralytics Results 对象"""
        kwargs = {'device': self.device, 'verbose': False}
        if self.infer_size:
            kwargs['imgsz'] = self.infer_size
        result = self.model.predict(frame, **kwargs)[0]
        if self.smoother:
            result = self.smoother.apply(result)
        return result

    def draw(self, frame, result):
        """在图像上绘制手部 21 关键点（不绘制人体其他部位）"""
        annotated = frame.copy()
        if result.keypoints is None or result.keypoints.data.shape[0] == 0:
            cv2.putText(annotated, 'YOLO Hand: no hand', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, POINT_COLOR, 2)
            return annotated

        for hand_idx, hand_kpts in enumerate(result.keypoints.data):
            kpts = hand_kpts.cpu().numpy()
            if kpts.shape[0] < NUM_HAND_KEYPOINTS:
                continue
            self._draw_hand(annotated, kpts, hand_idx)

        num_hands = result.keypoints.data.shape[0]
        cv2.putText(annotated, f'Hands: {num_hands}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, POINT_COLOR, 2)
        return annotated

    def _draw_hand(self, image, keypoints, hand_idx):
        for i, j in HAND_CONNECTIONS:
            if keypoints[i, 2] < KEYPOINT_MIN_CONF or keypoints[j, 2] < KEYPOINT_MIN_CONF:
                continue
            pt1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            pt2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))
            cv2.line(image, pt1, pt2, LINE_COLOR, 2)

        for idx, (x, y, conf) in enumerate(keypoints[:NUM_HAND_KEYPOINTS]):
            if conf < KEYPOINT_MIN_CONF:
                continue
            cv2.circle(image, (int(x), int(y)), 4, POINT_COLOR, -1)

        if keypoints[0, 2] >= KEYPOINT_MIN_CONF:
            cv2.putText(image, f'Hand {hand_idx + 1}', (10, 60 + hand_idx * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, POINT_COLOR, 2)

    def get_hand_count(self, result):
        if result.keypoints is None:
            return 0
        return int(result.keypoints.data.shape[0])

    def get_avg_keypoint_confidence(self, result):
        if result.keypoints is None or result.keypoints.data.shape[0] == 0:
            return 0.0
        confs = result.keypoints.data[:, :NUM_HAND_KEYPOINTS, 2]
        valid = confs[confs > 0]
        return float(valid.mean()) if len(valid) > 0 else 0.0


# 兼容旧类名
YoloPoseDetector = YoloHandPoseDetector


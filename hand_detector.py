"""MediaPipe Hand Landmarker 检测与绘制"""

import os
import sys
import urllib.request

import cv2
import mediapipe as mp
from mediapipe import tasks

from hand_landmarks import HAND_CONNECTIONS, LINE_COLOR, POINT_COLOR

vision = tasks.vision

OVERLAY_X = 10
OVERLAY_START_Y = 28
OVERLAY_LINE_HEIGHT = 28
OVERLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
OVERLAY_FONT_SCALE = 0.75
OVERLAY_FONT_THICK = 2

MODEL_PATH = 'hand_landmarker.task'
MODEL_URLS = [
    'https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task',
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/latest/hand_landmarker.task',
    'https://download.tensorflow.org/models/mediapipe/hand_landmarker.task',
]


def download_model_if_needed(model_path=MODEL_PATH, model_urls=None):
    """如果模型文件不存在，则下载"""
    model_urls = model_urls or MODEL_URLS
    if not os.path.exists(model_path):
        print(f"正在下载模型文件: {model_path}")
        for url in model_urls:
            try:
                print(f"尝试从: {url}")
                urllib.request.urlretrieve(url, model_path)
                print("模型文件下载完成")
                return True
            except Exception as e:
                print(f"  失败: {e}")
                continue
        print("错误：无法从任何源下载模型文件")
        return False
    return True


def create_hand_landmarker(running_mode, num_hands, inference_width, use_gpu,
                           model_path=MODEL_PATH):
    """创建手部检测器"""
    if not download_model_if_needed(model_path):
        return None

    try:
        delegate = tasks.BaseOptions.Delegate.GPU if use_gpu else None
        base_options = tasks.BaseOptions(
            model_asset_path=model_path,
            delegate=delegate,
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=num_hands,
            running_mode=running_mode,
        )
        detector = vision.HandLandmarker.create_from_options(options)
        device = "GPU" if use_gpu else "CPU (XNNPACK)"
        infer_info = f"宽度 {inference_width}px" if inference_width else "原图尺寸"
        print(f"推理设备: {device} | 运行模式: {running_mode.name} | "
              f"检测手数: {num_hands} | 推理分辨率: {infer_info}")
        if sys.platform == 'win32' and use_gpu:
            print("提示: MediaPipe Python 在 Windows 上不支持 GPU，已回退到 CPU")
        return detector
    except NotImplementedError:
        if use_gpu:
            print("GPU 不可用，回退到 CPU 推理...")
            return _create_hand_landmarker_cpu(running_mode, num_hands, inference_width, model_path)
        print("错误：无法创建手部检测器")
        return None
    except Exception as e:
        print(f"错误：无法创建手部检测器: {e}")
        return None


def _create_hand_landmarker_cpu(running_mode, num_hands, inference_width, model_path):
    """GPU 失败时使用 CPU 创建检测器"""
    base_options = tasks.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=num_hands,
        running_mode=running_mode,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    infer_info = f"宽度 {inference_width}px" if inference_width else "原图尺寸"
    print(f"推理设备: CPU (XNNPACK) | 运行模式: {running_mode.name} | "
          f"检测手数: {num_hands} | 推理分辨率: {infer_info}")
    return detector


def get_running_mode(mode):
    """根据输入模式选择 MediaPipe 运行模式"""
    if mode == 'image':
        return vision.RunningMode.IMAGE
    return vision.RunningMode.VIDEO


def prepare_inference_image(rgb_frame, inference_width):
    """按需缩小图像以加速推理（关键点坐标为归一化值，可在原图画）"""
    if not inference_width:
        return rgb_frame
    h, w = rgb_frame.shape[:2]
    if w <= inference_width:
        return rgb_frame
    scale = inference_width / w
    new_h = int(h * scale)
    return cv2.resize(rgb_frame, (inference_width, new_h), interpolation=cv2.INTER_LINEAR)


def draw_landmarks_on_image(rgb_image, detection_result):
    """在图像上绘制检测到的关键点"""
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = rgb_image.copy()

    h, w, _ = annotated_image.shape
    line_y = OVERLAY_START_Y

    for idx, (hand_landmarks, handedness) in enumerate(zip(hand_landmarks_list, handedness_list)):
        for start_idx, end_idx in HAND_CONNECTIONS:
            start_point = hand_landmarks[start_idx]
            end_point = hand_landmarks[end_idx]
            cv2.line(
                annotated_image,
                (int(start_point.x * w), int(start_point.y * h)),
                (int(end_point.x * w), int(end_point.y * h)),
                LINE_COLOR, 2,
            )

        for landmark in hand_landmarks:
            cv2.circle(
                annotated_image,
                (int(landmark.x * w), int(landmark.y * h)),
                4, POINT_COLOR, -1,
            )

        hand_label = handedness[0].category_name
        hand_confidence = handedness[0].score
        cv2.putText(
            annotated_image, f"{hand_label} ({hand_confidence:.2f})",
            (OVERLAY_X, line_y), OVERLAY_FONT, OVERLAY_FONT_SCALE, POINT_COLOR, OVERLAY_FONT_THICK,
        )
        line_y += OVERLAY_LINE_HEIGHT

    num_hands = len(hand_landmarks_list)
    cv2.putText(
        annotated_image, f"Hands detected: {num_hands}",
        (OVERLAY_X, line_y),
        OVERLAY_FONT, OVERLAY_FONT_SCALE, POINT_COLOR, OVERLAY_FONT_THICK,
    )
    return annotated_image


def detect_hands(frame, detector, inference_width, timestamp_ms=None):
    """检测手部关键点，返回 (标注图BGR, detection_result)"""
    if detector is None:
        return frame, None

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inference_rgb = prepare_inference_image(rgb_frame, inference_width)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=inference_rgb)

    if timestamp_ms is not None:
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)
    else:
        detection_result = detector.detect(mp_image)

    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result)
    return cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR), detection_result


def process_frame(frame, detector, inference_width, timestamp_ms=None):
    """处理单帧图像，检测手部关键点并绘制"""
    annotated, _ = detect_hands(frame, detector, inference_width, timestamp_ms)
    return annotated

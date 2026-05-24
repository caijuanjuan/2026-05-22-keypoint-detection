import argparse
import os
import sys

from utils import release_detector

# ================ 运行配置 ================
# MODEL: 'mediapipe' 或 'yolo'
MODEL = 'mediapipe'
# MODE: 'camera', 'image', 'video'
MODE = 'video'
IMAGE_PATH = '2.jpg'
VIDEO_PATH = 'data\\video\\2.mp4'

# MediaPipe Hand（Windows 上仅 CPU）
NUM_HANDS = 2
INFERENCE_WIDTH = 640
USE_GPU = False

# YOLO Hand（NVIDIA GPU）
YOLO_POSE_MODEL = 'models/yolo26_hand_pose.pt'
YOLO_DEVICE = 0
YOLO_INFER_SIZE = 640
YOLO_ENABLE_SMOOTHING = True
YOLO_SMOOTH_ALPHA = 0.45
YOLO_TRACK_MAX_DIST = 100
YOLO_MAX_MISSING_FRAMES = 8
# ==========================================


def resolve_model(model):
    """规范化 MODEL 配置，避免大小写/空格导致选错模型"""
    name = str(model).strip().lower()
    if name in ('mediapipe', 'mp', 'media'):
        return 'mediapipe'
    if name in ('yolo', 'yolohand', 'yolo_hand'):
        return 'yolo'
    return name


def run_mediapipe():
    from hand_detector import create_hand_landmarker, get_running_mode
    from hand_pipeline import process_camera as mp_process_camera
    from hand_pipeline import process_image as mp_process_image
    from hand_pipeline import process_video as mp_process_video

    print(">>> 启动 MediaPipe Hand 流水线 <<<")
    detector = create_hand_landmarker(
        running_mode=get_running_mode(MODE),
        num_hands=NUM_HANDS,
        inference_width=INFERENCE_WIDTH,
        use_gpu=USE_GPU,
    )
    if detector is None:
        print("错误：无法初始化 MediaPipe Hand 检测器")
        return

    print("MediaPipe Hand 检测器就绪 (CPU)")
    try:
        if MODE == 'camera':
            mp_process_camera(detector, INFERENCE_WIDTH)
        elif MODE == 'image':
            mp_process_image(IMAGE_PATH, detector, INFERENCE_WIDTH)
        elif MODE == 'video':
            mp_process_video(VIDEO_PATH, detector, INFERENCE_WIDTH)
        else:
            print(f"错误：无效的 MODE: {MODE}")
    finally:
        release_detector(detector)


def run_yolo():
    from yolo_pipeline import process_camera as yolo_process_camera
    from yolo_pipeline import process_image as yolo_process_image
    from yolo_pipeline import process_video as yolo_process_video
    from yolo_pose_detector import YoloHandPoseDetector

    print(">>> 启动 YOLO Hand 流水线 <<<")
    try:
        detector = YoloHandPoseDetector(
            YOLO_POSE_MODEL,
            device=YOLO_DEVICE,
            infer_size=YOLO_INFER_SIZE,
            enable_smoothing=YOLO_ENABLE_SMOOTHING,
            smooth_alpha=YOLO_SMOOTH_ALPHA,
            track_max_dist=YOLO_TRACK_MAX_DIST,
            max_missing_frames=YOLO_MAX_MISSING_FRAMES,
        )
    except Exception as e:
        print(f"错误：无法初始化 YOLO Hand: {e}")
        print("请运行: pip install ultralytics")
        return

    print("YOLO Hand 检测器就绪 (GPU)")
    if MODE == 'camera':
        yolo_process_camera(detector)
    elif MODE == 'image':
        yolo_process_image(IMAGE_PATH, detector)
    elif MODE == 'video':
        yolo_process_video(VIDEO_PATH, detector)
    else:
        print(f"错误：无效的 MODE: {MODE}")


def resolve_runtime_model(config_model, cli_model=None, env_model=None):
    """确定实际使用的模型：命令行 > 环境变量 > main.py 配置"""
    for source, value in (
        ('命令行 --model', cli_model),
        ('环境变量 HAND_MODEL', env_model),
        ('main.py MODEL', config_model),
    ):
        if value is None or str(value).strip() == '':
            continue
        model = resolve_model(value)
        print(f"模型来源: {source} -> {model!r}")
        return model
    return resolve_model(config_model)


def parse_args():
    parser = argparse.ArgumentParser(description='手部 21 关键点检测')
    parser.add_argument(
        '--model', choices=['mediapipe', 'mp', 'yolo'],
        help="覆盖 main.py 中的 MODEL（mediapipe / yolo）",
    )
    return parser.parse_args()


def main():
    """主程序"""
    args = parse_args()
    model = resolve_runtime_model(MODEL, args.model, os.environ.get('HAND_MODEL'))
    print("手部关键点检测系统 - 初始化中...")
    print(f"当前模型: {model} | 输入模式: {MODE}")
    print(f"运行文件: {os.path.abspath(__file__)}")
    print(f"Python: {sys.executable}")

    if model == 'mediapipe':
        run_mediapipe()
    elif model == 'yolo':
        run_yolo()
    else:
        print(f"错误：无效的 MODEL: {MODEL!r}，请使用 'mediapipe' 或 'yolo'")

    print("程序已退出", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        os._exit(0)

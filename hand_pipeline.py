"""MediaPipe Hand 单模型处理流程：图片 / 视频 / 摄像头"""

import time

import cv2
import numpy as np

from hand_detector import process_frame as mp_process_frame
from metrics import IntervalFpsCounter
from utils import (
    check_pending_quit,
    check_terminal_quit,
    draw_model_badge,
    open_camera,
    should_quit,
)

MODEL_LABEL = 'MediaPipe Hand | CPU'


def _annotate_result(result_frame):
    """在右上角标注当前模型，避免与检测结果文字重叠"""
    labeled = result_frame.copy()
    draw_model_badge(labeled, MODEL_LABEL)
    return labeled


def process_image(image_path, detector, inference_width):
    """处理单张图片"""
    print(f"\n[MediaPipe Hand] 处理图片: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        print("错误：无法读取图片")
        return

    try:
        start = time.perf_counter()
        result_image = _annotate_result(mp_process_frame(image, detector, inference_width))
        elapsed = time.perf_counter() - start
        print(f"单张图片处理耗时: {elapsed * 1000:.2f} ms "
              f"(等效 {1 / max(elapsed, 1e-9):.2f} FPS)")

        base = image_path.rsplit('.', 1)[0]
        output_path = f"{base}_mp_res.jpg"
        cv2.imwrite(output_path, result_image)
        print(f"✓ 结果已保存到: {output_path}")
    except Exception as e:
        print(f"处理图片时出错: {e}")
        import traceback
        traceback.print_exc()
        return

    print("✓ 程序完成")


def process_video(video_path, detector, inference_width):
    """处理视频文件"""
    print(f"\n[MediaPipe Hand] 处理视频: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("错误：无法打开视频文件")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    base = video_path.rsplit('.', 1)[0]
    output_path = f"{base}_mp_res.mp4"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("视频已打开，按 'q' 退出...")
    print(f"结果将保存到: {output_path}")
    frame_count = 0
    fps_counter = IntervalFpsCounter(interval=2.0)
    video_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"视频处理完成，共处理 {frame_count} 帧")
                break

            frame_count += 1
            timestamp_ms = int(frame_count * 1000 / max(fps, 1))
            result_frame = _annotate_result(
                mp_process_frame(frame, detector, inference_width, timestamp_ms))
            fps_counter.tick()
            reported_fps = fps_counter.maybe_report()
            if reported_fps is not None:
                print(f"处理 FPS: {reported_fps:.2f}", flush=True)
            out.write(result_frame)
    finally:
        cap.release()
        out.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        total_elapsed = time.perf_counter() - video_start
        if frame_count > 0 and total_elapsed > 0:
            print(f"平均处理 FPS: {frame_count / total_elapsed:.2f} "
                  f"(共 {frame_count} 帧, 耗时 {total_elapsed:.2f} s)")
        print(f"✓ 结果已保存到: {output_path}")


def process_camera(detector, inference_width):
    """使用摄像头进行实时处理"""
    print("\n[MediaPipe Hand] 打开摄像头...")

    cap = open_camera(0)
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头分辨率: {width} x {height}")

    window_name = 'MediaPipe Hand - Input | Output'
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    print("摄像头已打开，按 'q'/Esc 或关闭窗口退出（按键需在视频窗口或终端中）...")

    fps_counter = IntervalFpsCounter(interval=2.0)
    stream_start = time.perf_counter()

    try:
        while True:
            if check_pending_quit():
                break

            ret, frame = cap.read()
            if not ret:
                print("错误：无法读取视频帧")
                break

            timestamp_ms = int((time.perf_counter() - stream_start) * 1000)
            result_frame = _annotate_result(
                mp_process_frame(frame, detector, inference_width, timestamp_ms))
            fps_counter.tick()
            reported_fps = fps_counter.maybe_report()
            if reported_fps is not None:
                print(f"处理 FPS: {reported_fps:.2f}", flush=True)

            combined = np.hstack((frame, result_frame))
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(30) & 0xFF
            if should_quit(key) or check_terminal_quit():
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass
        cap.release()
        print("摄像头已关闭", flush=True)

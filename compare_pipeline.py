"""MediaPipe Hand 与 YOLO-Pose 双模型对比流程"""

import os
import time

import cv2
import numpy as np

from hand_detector import detect_hands
from metrics import CompareMetrics, print_compare_summary
from utils import (
    check_pending_quit,
    check_terminal_quit,
    open_camera,
    should_quit,
)
from hand_landmarks import compare_hands_accuracy


def run_compare_frame(frame, hand_detector, yolo_detector, inference_width, timestamp_ms=None):
    """对单帧运行双模型对比"""
    t0 = time.perf_counter()
    mp_frame, mp_result = detect_hands(frame, hand_detector, inference_width, timestamp_ms)
    mp_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    yolo_result = yolo_detector.detect(frame)
    yolo_frame = yolo_detector.draw(frame, yolo_result)
    yolo_time = time.perf_counter() - t0

    return mp_frame, yolo_frame, mp_result, yolo_result, mp_time, yolo_time


def make_compare_display(original, mp_frame, yolo_frame):
    """三列并排: 原图 | MediaPipe | YOLO-Pose"""
    def add_title(img, title):
        out = img.copy()
        cv2.putText(out, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return out

    return np.hstack([
        add_title(original, 'Input'),
        add_title(mp_frame, 'MediaPipe Hand (CPU)'),
        add_title(yolo_frame, 'YOLO Hand-Pose (GPU)'),
    ])


def process_compare_image(image_path, hand_detector, yolo_detector, inference_width):
    """对比模式：单张图片"""
    yolo_detector.reset_tracking()
    print(f"\n[对比模式] 处理图片: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("错误：无法读取图片")
        return

    mp_frame, yolo_frame, mp_result, yolo_result, mp_time, yolo_time = run_compare_frame(
        image, hand_detector, yolo_detector, inference_width)

    h, w = image.shape[:2]
    metrics = CompareMetrics()
    metrics.update(mp_result, yolo_result, w, h)

    print(f"\nMediaPipe Hand 耗时: {mp_time * 1000:.2f} ms ({1 / max(mp_time, 1e-9):.2f} FPS)")
    print(f"YOLO Hand-Pose  耗时: {yolo_time * 1000:.2f} ms ({1 / max(yolo_time, 1e-9):.2f} FPS)")

    pairs = compare_hands_accuracy(mp_result, yolo_result, w, h)
    if pairs:
        for p in pairs:
            print(f"  {p['side']} 手 21点平均误差: {p['mean_dist_px']:.1f} px "
                  f"({p['matched_points']}/21 点, MP={p['mp_conf']:.2f}, YOLO={p['yolo_conf']:.2f})")
    else:
        print("  21点对比: 无匹配样本")

    combined = make_compare_display(image, mp_frame, yolo_frame)
    base, _ = os.path.splitext(image_path)
    output_path = f"{base}_compare.jpg"
    cv2.imwrite(output_path, combined)
    print(f"✓ 对比结果已保存: {output_path}")


def process_compare_video(video_path, hand_detector, yolo_detector, inference_width):
    """对比模式：视频文件"""
    yolo_detector.reset_tracking()
    print(f"\n[对比模式] 处理视频: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("错误：无法打开视频")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = video_path.rsplit('.', 1)[0] + '_compare.mp4'

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 3, height))

    metrics = CompareMetrics(interval=2.0)
    mp_total_time = 0.0
    yolo_total_time = 0.0
    frame_count = 0
    process_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            timestamp_ms = int(frame_count * 1000 / fps)
            mp_frame, yolo_frame, mp_result, yolo_result, mp_time, yolo_time = run_compare_frame(
                frame, hand_detector, yolo_detector, inference_width, timestamp_ms)

            mp_total_time += mp_time
            yolo_total_time += yolo_time
            metrics.update(mp_result, yolo_result, width, height, mp_time, yolo_time)
            metrics.maybe_report()
            out.write(make_compare_display(frame, mp_frame, yolo_frame))
    finally:
        pipeline_total_time = time.perf_counter() - process_start
        cap.release()
        out.release()
        print_compare_summary(
            metrics, mp_total_time, yolo_total_time, pipeline_total_time, label='视频',
        )
        print(f"✓ 对比视频已保存: {output_path}")


def process_compare_camera(hand_detector, yolo_detector, inference_width):
    """对比模式：摄像头实时对比"""
    yolo_detector.reset_tracking()
    print("\n[对比模式] 打开摄像头...")
    cap = open_camera(0)
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头分辨率: {width} x {height}")
    print("按 'q'/Esc 或关闭窗口退出...")

    window_name = 'Compare: Input | MediaPipe | YOLO Hand'
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    metrics = CompareMetrics(interval=2.0)
    mp_total_time = 0.0
    yolo_total_time = 0.0
    process_start = time.perf_counter()

    try:
        while True:
            if check_pending_quit():
                break

            ret, frame = cap.read()
            if not ret:
                break

            timestamp_ms = int((time.perf_counter() - process_start) * 1000)
            mp_frame, yolo_frame, mp_result, yolo_result, mp_time, yolo_time = run_compare_frame(
                frame, hand_detector, yolo_detector, inference_width, timestamp_ms)

            mp_total_time += mp_time
            yolo_total_time += yolo_time
            metrics.update(mp_result, yolo_result, width, height, mp_time, yolo_time)
            metrics.maybe_report()

            cv2.imshow(window_name, make_compare_display(frame, mp_frame, yolo_frame))

            key = cv2.waitKey(30) & 0xFF
            if should_quit(key) or check_terminal_quit():
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pipeline_total_time = time.perf_counter() - process_start
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass
        cap.release()
        print_compare_summary(
            metrics, mp_total_time, yolo_total_time, pipeline_total_time, label='摄像头',
        )
        print("摄像头已关闭", flush=True)

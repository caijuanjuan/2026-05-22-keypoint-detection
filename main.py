import cv2
import numpy as np
import os
import sys
import time
import threading
import mediapipe as mp
from mediapipe import tasks
import urllib.request

vision = tasks.vision

# ================ 配置变量 ================
# MODE 选项: 'camera'(摄像头), 'image'(图片), 'video'(视频)
MODE = 'video'
IMAGE_PATH = '1.jpg'  # 图片路径 (MODE='image' 时使用)
VIDEO_PATH = 'data\\video\\1.mp4'  # 视频路径 (MODE='video' 时使用)

# 性能相关（MediaPipe Python 在 Windows 上仅支持 CPU 推理）
NUM_HANDS = 2           # 检测手的数量，越少越快
INFERENCE_WIDTH = 640   # 推理时缩放到此宽度，None 表示用原图尺寸
USE_GPU = False         # Windows 不支持，仅 Linux 可尝试设为 True

# ==========================================
MODEL_PATH = 'hand_landmarker.task'
# 尝试多个可能的模型URL
MODEL_URLS = [
    'https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task',
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/latest/hand_landmarker.task',
    'https://download.tensorflow.org/models/mediapipe/hand_landmarker.task',
]

def download_model_if_needed():
    """如果模型文件不存在，则下载"""
    if not os.path.exists(MODEL_PATH):
        print(f"正在下载模型文件: {MODEL_PATH}")
        for url in MODEL_URLS:
            try:
                print(f"尝试从: {url}")
                urllib.request.urlretrieve(url, MODEL_PATH)
                print("模型文件下载完成")
                return True
            except Exception as e:
                print(f"  失败: {e}")
                continue
        print("错误：无法从任何源下载模型文件")
        return False
    return True

def create_hand_landmarker(running_mode):
    """创建手部检测器"""
    if not download_model_if_needed():
        return None
    
    try:
        delegate = None
        if USE_GPU:
            delegate = tasks.BaseOptions.Delegate.GPU
        base_options = tasks.BaseOptions(
            model_asset_path=MODEL_PATH,
            delegate=delegate,
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=NUM_HANDS,
            running_mode=running_mode,
        )
        detector = vision.HandLandmarker.create_from_options(options)
        device = "GPU" if USE_GPU else "CPU (XNNPACK)"
        mode_name = running_mode.name
        infer_info = f"宽度 {INFERENCE_WIDTH}px" if INFERENCE_WIDTH else "原图尺寸"
        print(f"推理设备: {device} | 运行模式: {mode_name} | "
              f"检测手数: {NUM_HANDS} | 推理分辨率: {infer_info}")
        if sys.platform == 'win32' and USE_GPU:
            print("提示: MediaPipe Python 在 Windows 上不支持 GPU，已回退到 CPU")
        return detector
    except NotImplementedError:
        if USE_GPU:
            print("GPU 不可用，回退到 CPU 推理...")
            return create_hand_landmarker_cpu(running_mode)
        print(f"错误：无法创建手部检测器")
        return None
    except Exception as e:
        print(f"错误：无法创建手部检测器: {e}")
        return None

def create_hand_landmarker_cpu(running_mode):
    """GPU 失败时使用 CPU 创建检测器"""
    base_options = tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=NUM_HANDS,
        running_mode=running_mode,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    infer_info = f"宽度 {INFERENCE_WIDTH}px" if INFERENCE_WIDTH else "原图尺寸"
    print(f"推理设备: CPU (XNNPACK) | 运行模式: {running_mode.name} | "
          f"检测手数: {NUM_HANDS} | 推理分辨率: {infer_info}")
    return detector

def get_running_mode():
    """根据 MODE 选择 MediaPipe 运行模式"""
    if MODE == 'image':
        return vision.RunningMode.IMAGE
    return vision.RunningMode.VIDEO

def prepare_inference_image(rgb_frame):
    """按需缩小图像以加速推理（关键点坐标为归一化值，可在原图画）"""
    if not INFERENCE_WIDTH:
        return rgb_frame
    h, w = rgb_frame.shape[:2]
    if w <= INFERENCE_WIDTH:
        return rgb_frame
    scale = INFERENCE_WIDTH / w
    new_h = int(h * scale)
    return cv2.resize(rgb_frame, (INFERENCE_WIDTH, new_h), interpolation=cv2.INTER_LINEAR)

def should_quit(key):
    """判断是否应退出（q / Q / Esc）"""
    return key in (ord('q'), ord('Q'), 27)

def check_terminal_quit():
    """检测终端按键（Windows 下在终端按 q 也能退出）"""
    if sys.platform != 'win32':
        return False
    import msvcrt
    while msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b'q', b'Q', b'\x1b'):
            return True
    return False

def check_pending_quit():
    """检测 OpenCV 窗口中已按下但未处理的按键"""
    if check_terminal_quit():
        return True
    if hasattr(cv2, 'pollKey'):
        key = cv2.pollKey() & 0xFF
        if should_quit(key):
            return True
    return False

def release_detector(detector, timeout=2.0):
    """释放检测器；Windows 下 close() 可能阻塞，超时后放弃等待"""
    if detector is None:
        return

    def _close():
        try:
            detector.close()
        except Exception:
            pass

    t = threading.Thread(target=_close, daemon=True)
    t.start()
    t.join(timeout=timeout)

class IntervalFpsCounter:
    """按固定时间间隔统计并报告 FPS"""

    def __init__(self, interval=2.0):
        self.interval = interval
        self._count = 0
        self._interval_start = time.perf_counter()

    def tick(self):
        self._count += 1

    def maybe_report(self):
        now = time.perf_counter()
        elapsed = now - self._interval_start
        if elapsed < self.interval:
            return None
        fps = self._count / elapsed
        self._count = 0
        self._interval_start = now
        return fps

def draw_landmarks_on_image(rgb_image, detection_result):
    """在图像上绘制检测到的关键点"""
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)
    
    h, w, c = annotated_image.shape
    
    # 遍历每只检测到的手
    for idx, (hand_landmarks, handedness) in enumerate(zip(hand_landmarks_list, handedness_list)):
        # 手动绘制关键点和连接线
        # 1. 绘制连接线（绿色）
        connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
        for connection in connections:
            start_idx = connection.start
            end_idx = connection.end
            
            start_point = hand_landmarks[start_idx]
            end_point = hand_landmarks[end_idx]
            
            start_x = int(start_point.x * w)
            start_y = int(start_point.y * h)
            end_x = int(end_point.x * w)
            end_y = int(end_point.y * h)
            
            # 绿色线条
            cv2.line(annotated_image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        
        # 2. 绘制关键点（红色）
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            # 红色圆点
            cv2.circle(annotated_image, (x, y), 4, (255, 0, 0), -1)
        
        # 获取手的标签和置信度
        hand_label = handedness[0].category_name
        hand_confidence = handedness[0].score
        
        # 在图像上显示标签和置信度
        text = f"{hand_label} ({hand_confidence:.2f})"
        cv2.putText(annotated_image, text, (10, 30 + idx * 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    # 显示检测到的手数
    num_hands = len(hand_landmarks_list)
    cv2.putText(annotated_image, f"Hands detected: {num_hands}",
               (10, 60 + len(hand_landmarks_list) * 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    return annotated_image

def process_frame(frame, detector, timestamp_ms=None):
    """处理单帧图像，检测手部关键点并绘制"""
    if detector is None:
        return frame
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inference_rgb = prepare_inference_image(rgb_frame)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=inference_rgb)
    
    if timestamp_ms is not None:
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)
    else:
        detection_result = detector.detect(mp_image)
    
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result)
    return cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

def process_image(image_path, detector):
    """处理单张图片"""
    print(f"\n正在处理图片: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        print("错误：无法读取图片")
        return
    
    # 处理图像
    try:
        start = time.perf_counter()
        result_image = process_frame(image, detector)
        elapsed = time.perf_counter() - start
        print(f"单张图片处理耗时: {elapsed * 1000:.2f} ms "
              f"(等效 {1 / max(elapsed, 1e-9):.2f} FPS)")
        
        # 保存结果
        output_path = image_path.split('.')[0] + '_res.jpg'
        cv2.imwrite(output_path, result_image)
        print(f"✓ 结果已保存到: {output_path}")
    except Exception as e:
        print(f"处理图片时出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("✓ 程序完成")

def process_video(video_path, detector):
    """处理视频文件"""
    print(f"\n正在处理视频: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("错误：无法打开视频文件")
        return
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 生成输出路径
    output_path = video_path.split('.')[0] + '_res.mp4'
    
    # 创建视频写入器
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
            result_frame = process_frame(frame, detector, timestamp_ms=timestamp_ms)
            fps_counter.tick()
            fps = fps_counter.maybe_report()
            if fps is not None:
                print(f"处理 FPS: {fps:.2f}", flush=True)
            
            # 保存帧到输出视频
            out.write(result_frame)
    finally:
        cap.release()
        out.release()
        try:
            cv2.destroyAllWindows()
        except:
            pass
        total_elapsed = time.perf_counter() - video_start
        if frame_count > 0 and total_elapsed > 0:
            print(f"平均处理 FPS: {frame_count / total_elapsed:.2f} "
                  f"(共 {frame_count} 帧, 耗时 {total_elapsed:.2f} s)")
        print(f"✓ 结果已保存到: {output_path}")

def open_camera(camera_index=0):
    """打开摄像头，Windows 下使用 DirectShow 避免释放时卡死"""
    if sys.platform == 'win32':
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def process_camera(detector):
    """使用摄像头进行实时处理"""
    print("\n正在打开摄像头...")
    
    cap = open_camera(0)
    
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return
    
    window_name = 'Hand Detection - Input | Output'
    # AUTOSIZE 按图像原始比例显示，避免首次弹出时拉伸变形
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
            result_frame = process_frame(frame, detector, timestamp_ms=timestamp_ms)
            fps_counter.tick()
            fps = fps_counter.maybe_report()
            if fps is not None:
                print(f"处理 FPS: {fps:.2f}", flush=True)
            
            # 左右并排显示：原图 | 检测结果
            combined = np.hstack((frame, result_frame))
            cv2.imshow(window_name, combined)
            
            key = cv2.waitKey(30) & 0xFF
            if should_quit(key):
                break
            if check_terminal_quit():
                break
            # 用户点击窗口关闭按钮时退出，避免 imshow 反复弹出新窗口
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass
        cap.release()
        print("摄像头已关闭", flush=True)

def main():
    """主程序"""
    print("手部关键点检测系统 - 初始化中...")
    
    detector = create_hand_landmarker(get_running_mode())
    if detector is None:
        print("错误：无法初始化检测器，请检查网络连接和模型文件")
        return
    
    print("检测器初始化成功！")
    
    try:
        if MODE == 'camera':
            process_camera(detector)
        elif MODE == 'image':
            process_image(IMAGE_PATH, detector)
        elif MODE == 'video':
            process_video(VIDEO_PATH, detector)
        else:
            print(f"错误：无效的MODE选择: {MODE}")
    finally:
        release_detector(detector)
        print("程序已退出", flush=True)

if __name__ == "__main__":
    try:
        main()
    finally:
        # MediaPipe 后台线程在 Windows 上可能阻止进程正常退出
        os._exit(0)
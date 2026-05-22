import cv2
import numpy as np
import os
import mediapipe as mp
from mediapipe import tasks
import urllib.request

vision = tasks.vision

# ================ 配置变量 ================
# MODE 选项: 'camera'(摄像头), 'image'(图片), 'video'(视频)
MODE = 'video'

# 图片路径 (MODE='image' 时使用)
IMAGE_PATH = '1.jpg'

# 视频路径 (MODE='video' 时使用)
VIDEO_PATH = 'test4.mp4'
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

def create_hand_landmarker():
    """创建手部检测器"""
    if not download_model_if_needed():
        return None
    
    try:
        base_options = tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=3,
            running_mode=vision.RunningMode.IMAGE
        )
        detector = vision.HandLandmarker.create_from_options(options)
        return detector
    except Exception as e:
        print(f"错误：无法创建手部检测器: {e}")
        return None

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

def process_frame(frame, detector):
    """处理单帧图像，检测手部关键点并绘制"""
    if detector is None:
        return frame
    
    # 转换为RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 创建MediaPipe Image对象
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # 检测手部关键点
    detection_result = detector.detect(mp_image)
    
    # 在图像上绘制结果
    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result)
    
    # 转换回BGR格式用于显示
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
        result_image = process_frame(image, detector)
        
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
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_path = f"{base_name}_res.mp4"
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("视频已打开，按 'q' 退出...")
    print(f"结果将保存到: {output_path}")
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print(f"视频处理完成，共处理 {frame_count} 帧")
                break
            
            frame_count += 1
            
            # 处理帧
            result_frame = process_frame(frame, detector)
            
            # 保存帧到输出视频
            out.write(result_frame)
            
            # 仅处理，不显示
            if frame_count % 30 == 0:
                print(f"已处理 {frame_count} 帧")
    finally:
        cap.release()
        out.release()
        try:
            cv2.destroyAllWindows()
        except:
            pass
        print(f"✓ 结果已保存到: {output_path}")

def process_camera(detector):
    """使用摄像头进行实时处理"""
    print("\n正在打开摄像头...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return
    
    print("摄像头已打开，按 'q' 退出...")
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("错误：无法读取视频帧")
                break
            
            frame_count += 1
            
            # 处理帧
            result_frame = process_frame(frame, detector)
            
            # 仅处理，不显示
            if frame_count % 30 == 0:
                print(f"已处理 {frame_count} 帧")
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except:
            pass
        print("摄像头已关闭")

def main():
    """主程序"""
    print("手部关键点检测系统 - 初始化中...")
    
    detector = create_hand_landmarker()
    if detector is None:
        print("错误：无法初始化检测器，请检查网络连接和模型文件")
        return
    
    print("检测器初始化成功！")
    
    if MODE == 'camera':
        process_camera(detector)
    elif MODE == 'image':
        process_image(IMAGE_PATH, detector)
    elif MODE == 'video':
        process_video(VIDEO_PATH, detector)
    else:
        print(f"错误：无效的MODE选择: {MODE}")

if __name__ == "__main__":
    main()
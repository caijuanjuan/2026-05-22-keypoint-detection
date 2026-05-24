"""通用工具：摄像头、键盘退出、检测器释放"""

import sys
import threading

import cv2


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


def open_camera(camera_index=0):
    """打开摄像头，Windows 下使用 DirectShow 避免释放时卡死"""
    if sys.platform == 'win32':
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_model_badge(image, label, color=(0, 255, 255)):
    """在右上角绘制模型标识，避免与左上角检测文字重叠"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.65, 2
    h, w = image.shape[:2]
    (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)
    x = max(w - text_w - 10, 10)
    y = text_h + 10
    cv2.putText(image, label, (x, y), font, scale, color, thickness)
    return image

"""FPS 统计与双模型对比指标"""

import time

from hand_landmarks import compare_hands_accuracy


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


class CompareMetrics:
    """双模型对比指标统计（21 手部关键点）"""

    def __init__(self, interval=2.0):
        self.interval = interval
        self.pipeline_fps = IntervalFpsCounter(interval)
        self.total_frames = 0
        self.mp_detect_frames = 0
        self.yolo_detect_frames = 0
        self.keypoint_distances = []
        self.mp_confidences = []
        self.yolo_confidences = []
        self._interval_mp_time = 0.0
        self._interval_yolo_time = 0.0
        self._interval_frames = 0

    def update(self, mp_result, yolo_result, img_w, img_h, mp_time=0.0, yolo_time=0.0):
        self.total_frames += 1
        self.pipeline_fps.tick()
        self._interval_frames += 1
        self._interval_mp_time += mp_time
        self._interval_yolo_time += yolo_time

        if mp_result.hand_landmarks:
            self.mp_detect_frames += 1
            for handedness in mp_result.handedness:
                self.mp_confidences.append(handedness[0].score)

        if yolo_result.keypoints is not None and yolo_result.keypoints.data.shape[0] > 0:
            self.yolo_detect_frames += 1
            confs = yolo_result.keypoints.data[:, :21, 2]
            valid = confs[confs > 0]
            if len(valid) > 0:
                self.yolo_confidences.append(float(valid.mean()))

        for pair in compare_hands_accuracy(mp_result, yolo_result, img_w, img_h):
            self.keypoint_distances.append(pair['mean_dist_px'])

    def summary(self):
        mp_rate = self.mp_detect_frames / max(self.total_frames, 1) * 100
        yolo_rate = self.yolo_detect_frames / max(self.total_frames, 1) * 100
        kp_avg = (sum(self.keypoint_distances) / len(self.keypoint_distances)
                  if self.keypoint_distances else None)
        mp_conf = (sum(self.mp_confidences) / len(self.mp_confidences)
                   if self.mp_confidences else 0.0)
        yolo_conf = (sum(self.yolo_confidences) / len(self.yolo_confidences)
                     if self.yolo_confidences else 0.0)
        return {
            'frames': self.total_frames,
            'mp_detect_rate': mp_rate,
            'yolo_detect_rate': yolo_rate,
            'keypoint_avg_px': kp_avg,
            'matched_hands': len(self.keypoint_distances),
            'mp_conf': mp_conf,
            'yolo_conf': yolo_conf,
        }

    def maybe_report(self):
        pipeline_fps = self.pipeline_fps.maybe_report()
        if pipeline_fps is None:
            return

        interval_frames = self._interval_frames
        mp_infer_fps = (interval_frames / self._interval_mp_time
                        if self._interval_mp_time > 0 else 0.0)
        yolo_infer_fps = (interval_frames / self._interval_yolo_time
                          if self._interval_yolo_time > 0 else 0.0)
        self._interval_frames = 0
        self._interval_mp_time = 0.0
        self._interval_yolo_time = 0.0

        s = self.summary()
        kp_info = (f"{s['keypoint_avg_px']:.1f} px ({s['matched_hands']} 只手)"
                   if s['keypoint_avg_px'] is not None else "无匹配样本")
        print(f"\n--- 对比报告 (近 {self.interval:.0f}s) ---", flush=True)
        print(f"  流水线 FPS: {pipeline_fps:.2f}  (采集+双模型+显示)", flush=True)
        print(f"  MediaPipe Hand | 推理 FPS: {mp_infer_fps:6.2f} | 检测率: {s['mp_detect_rate']:5.1f}% "
              f"| 置信度: {s['mp_conf']:.3f}", flush=True)
        print(f"  YOLO Hand-Pose | 推理 FPS: {yolo_infer_fps:6.2f} | 检测率: {s['yolo_detect_rate']:5.1f}% "
              f"| 置信度: {s['yolo_conf']:.3f}", flush=True)
        print(f"  21点平均对齐误差: {kp_info}", flush=True)


def print_compare_summary(metrics, mp_total_time, yolo_total_time, pipeline_total_time, label=''):
    s = metrics.summary()
    pipeline_fps = metrics.total_frames / max(pipeline_total_time, 1e-9)
    mp_infer_fps = metrics.total_frames / max(mp_total_time, 1e-9)
    yolo_infer_fps = metrics.total_frames / max(yolo_total_time, 1e-9)
    mp_avg_ms = mp_total_time / max(metrics.total_frames, 1) * 1000
    yolo_avg_ms = yolo_total_time / max(metrics.total_frames, 1) * 1000

    prefix = f"\n=== {label}对比总结 ===" if label else "\n=== 对比总结 ==="
    print(prefix)
    print(f"  总帧数: {s['frames']} | 总耗时: {pipeline_total_time:.2f} s")
    print(f"  流水线 FPS: {pipeline_fps:.2f}  (实际吞吐，含采集+双模型+显示)")
    print(f"  MediaPipe Hand | 推理 FPS: {mp_infer_fps:.2f} | 平均耗时: {mp_avg_ms:.1f} ms "
          f"| 检测率: {s['mp_detect_rate']:.1f}% | 置信度: {s['mp_conf']:.3f}")
    print(f"  YOLO Hand-Pose | 推理 FPS: {yolo_infer_fps:.2f} | 平均耗时: {yolo_avg_ms:.1f} ms "
          f"| 检测率: {s['yolo_detect_rate']:.1f}% | 置信度: {s['yolo_conf']:.3f}")
    if s['keypoint_avg_px'] is not None:
        print(f"  21点平均对齐误差: {s['keypoint_avg_px']:.1f} px ({s['matched_hands']} 只手匹配样本)")
    else:
        print("  21点对齐: 无匹配样本（需两模型均检测到手且手腕距离足够近）")

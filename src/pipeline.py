"""
检测管线模块：从原 detect.py 抽出的纯业务逻辑。
整合预处理 → 推理 → 时序 → 报警全流程，不依赖 GUI。

关键设计（规格书 3.3）：
- 分层 ROI 推理默认开启：Model A 全图（960）每帧 → face/person ROI → Model B 仅在 ROI（640）
- Model B 节流：model_b_interval_frames 默认 1（与 Model A 同频，每帧运行）
- 行为计数按时间戳（temporal_engine 已处理）
- pipeline 不 import PySide6，通过回调（on_frame/on_state_change/on_alarm）向 GUI 推数据
"""

from __future__ import annotations

import contextlib
import time
from functools import partial
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from src.alarm import AlarmEngine, AlarmLevel
from src.baseline import BaselineCalibrator, PersonalBaselineFuser
from src.cross_modal_attention import CrossModalAttention, AttentionConfig
from src.detector import DualModelDetector, DetectionResult
from src.fps_meter import FPSMeter
from src.geometry_verifier import (
    GeometryConfig,
    GeometryVerifier,
    MouthGeometryConfig,
    MouthGeometryVerifier,
)
from src.logging_setup import get_logger
from src.physical_io import PhysicalIOController, PhysLevel
from src.platform_utils import get_camera_backend
from src.preprocess import SceneAdaptPreprocessor
from src.temporal_engine import (
    DriverState,
    TemporalConfig,
    TemporalReasoningEngine,
)

logger = get_logger(__name__)

# 状态到报警等级映射
_STATE_TO_ALARM: Dict[DriverState, AlarmLevel] = {
    DriverState.NORMAL: AlarmLevel.NONE,
    DriverState.WARNING: AlarmLevel.WARNING,
    DriverState.DANGER: AlarmLevel.DANGER,
    DriverState.CRITICAL: AlarmLevel.CRITICAL,
}

_STATE_TO_PHYS: Dict[DriverState, PhysLevel] = {
    DriverState.NORMAL: PhysLevel.NONE,
    DriverState.WARNING: PhysLevel.WARNING,
    DriverState.DANGER: PhysLevel.DANGER,
    DriverState.CRITICAL: PhysLevel.CRITICAL,
}


class _CameraPump(threading.Thread):
    """摄像头帧泵：后台线程持续取最新帧，消费侧零等待（2026-09-30）。

    背景：GUI 每拍走 `_grab_latest_camera_frame()`，read-drain 语义决定每轮
    都要**阻塞等一帧新帧**（≈帧间隔 33ms）再推理（≈60ms），串行链 93ms ≈
    10fps——瓶颈在等帧而非推理。本线程把「取帧」搬进后台持续泵送：

    - 循环调用**既有的** `_grab_latest_camera_frame()`（排空/偶发失败容忍/
      连续失败释放句柄的逻辑与测试全部原样复用，只是换了执行线程）；
    - 成功 → 更新槽位 `_latest`；失败/容忍期内 → 清空槽位（消费方拿到
      None 走既有的 hold-over 渲染，不重复消费旧帧）；
    - `_cap` 为 None（无源/已拔）时空转小睡，由主线程的实时扫描重新接入
      后自动恢复泵送——扫描/接入流程零改动；
    - **线程安全不变量**：摄像头句柄的所有操作（本线程的 read、主线程的
      attach/hot_swap/释放）都在 `cap_lock` 内两两互斥——维持「同一时刻
      只有一个线程碰 cv2.VideoCapture」的 DSHOW 防死锁纪律（2026-09-18
      实测过跨线程双开卡死）。
    """

    def __init__(self, pipeline: "DetectionPipeline"):
        super().__init__(daemon=True, name="camera-pump")
        self._p = pipeline
        self._stop_evt = threading.Event()
        # RLock（可重入）：泵持锁调用的 _grab_latest_camera_frame 在
        # auto_scan 关闭路径里会进入 _try_reconnect → 再取本锁——普通 Lock
        # 会同线程自死锁。跨线程互斥语义不变。
        self.cap_lock = threading.RLock()
        self._latest: Optional[np.ndarray] = None

    def run(self) -> None:
        while not self._stop_evt.is_set():
            if self._p._cap is None or self._p._is_video_file:
                time.sleep(0.05)
                continue
            with self.cap_lock:
                frame = self._p._grab_latest_camera_frame()
            if frame is not None:
                self._latest = frame
            else:
                # 无新帧（偶发失败容忍期/已断开）：清槽位，消费方 hold-over
                self._latest = None
                time.sleep(0.02)

    def latest(self) -> Optional[np.ndarray]:
        """最新帧（无新帧时 None）。引用赋值原子，无需加锁。"""
        return self._latest

    def shutdown(self, timeout: float = 1.0) -> None:
        self._stop_evt.set()
        self.join(timeout=timeout)


class DetectionPipeline:
    """主检测管线。

    职责：
    - 摄像头/视频帧获取
    - 帧预处理
    - 双模型推理（分层 ROI + Model B 节流）
    - 时序推理（PERCLOS + 行为持续）
    - 协同注意力增强
    - 个性化基线融合
    - 报警决策
    - FPS 控制

    回调接口将结果推送给 UI 层：
        on_frame(frame, detections, state, metrics)
        on_state_change(old_state, new_state)
        on_alarm(level)
    """

    def __init__(self, config: dict, video_source: Optional[str] = None):
        self.config = config
        self.video_source = video_source

        # Model B 节流配置
        hier = config["models"].get("hierarchical_inference", {})
        self._model_b_interval: int = hier.get("model_b_interval_frames", 1)
        self._hierarchical_enabled: bool = hier.get("enabled", True)

        # 摄像头配置
        self._camera_device_id: int = config["camera"]["device_id"]
        self._camera_width: int = config["camera"]["width"]
        self._camera_height: int = config["camera"]["height"]
        self._camera_fps: int = config["camera"]["fps"]

        # 初始化各模块
        self.preprocessor = SceneAdaptPreprocessor(config)
        self.detector = DualModelDetector(config)
        self.temporal = TemporalReasoningEngine(TemporalConfig.from_config(config))
        self.attention = CrossModalAttention(AttentionConfig.from_config(config))
        self.baseline = PersonalBaselineFuser(config)
        self.calibrator = BaselineCalibrator(config)
        self.alarm = AlarmEngine(config)
        self.phys_io = PhysicalIOController(config)
        self.fps_meter = FPSMeter()
        self.geometry = GeometryVerifier(GeometryConfig.from_config(config))
        # INNO-3 扩展（2026-10-07）：哈欠几何验证——禁用时 verify 恒 True 透传
        self.mouth_geometry = MouthGeometryVerifier(
            MouthGeometryConfig.from_config(config))

        # 回调
        self.on_frame: Optional[Callable] = None
        self.on_state_change: Optional[Callable] = None
        self.on_alarm: Optional[Callable] = None

        # 管线状态
        self._cap: Optional[cv2.VideoCapture] = None
        # 摄像头帧泵（2026-09-30）：后台线程持续 read-drain 最新帧，GUI 每拍
        # 零等待取用——把「等新帧 ~33ms + 推理 ~60ms」的串行链拆成流水线，
        # 实时模式 ~10fps → ~15fps（推理时长决定的新上限）。config 开关
        # camera.capture_thread 可回退直读老路径。视频文件/CLI run() 不经泵。
        self._capture_thread_enabled: bool = bool(
            config["camera"].get("capture_thread", True))
        self._pump: Optional["_CameraPump"] = None
        self._running: bool = False
        self._paused: bool = False
        self._detection_enabled: bool = False
        self._frame_id: int = 0
        self._last_time: float = 0.0
        self._current_state: DriverState = DriverState.NORMAL
        self._is_video_file: bool = False

        # 摄像头断连恢复
        self._reconnect_attempts: int = 0
        self._max_reconnect_attempts: int = 10
        self._reconnect_delay_base: float = 0.5

        # 评审模式：强制 Model B 运行
        self._force_model_b: bool = False

        # 动作模糊拒帧状态（motion_blur 配置段）
        mb = config.get("motion_blur", {})
        self._blur_enabled: bool = bool(mb.get("enabled", False))
        self._max_blur_skip: int = int(mb.get("max_consecutive_skip", 5))
        self._blur_skip_count: int = 0
        self._last_result: Optional[DetectionResult] = None  # 模糊帧 hold-over 缓存
        self._frames_since_verify: int = 0  # 距上次几何验证的帧数（位移归一化用）

        # R3 闭眼去抖：连续双眼闭帧计数 + 去抖时长（秒，帧率换算）
        self._eye_closed_run: int = 0
        self._r3_debounce_sec: float = float(
            config.get("temporal", {}).get("eye_closed_debounce_sec", 0.065)
        )

        # 摄像头实时扫描（2026-09-18 新增）：无摄像头时后台周期性探测，
        # 插上后自动接入，无需手动点「切换摄像头」
        self._cam_scan_enabled: bool = bool(config["camera"].get("auto_scan", True))
        self._cam_scan_interval: float = float(
            config["camera"].get("auto_scan_interval_sec", 2.0))
        self._cam_scan_max: int = int(config["camera"].get("max_scan_devices", 4))
        self._cam_scan_last: float = 0.0
        self._cam_scan_announced: bool = False  # 无源提示只打一次日志

        # 偶发取帧失败容忍（2026-09-28）：USB 摄像头单帧 read 失败并不罕见
        # （瞬时抖动/带宽争抢），原实现首次失败即释放句柄转无源——演示中一次
        # 抖动就是 2 秒+黑屏。改为连续 N 次（默认 3，约 0.2s）失败才判定真拔出；
        # 期间的帧返回 None，由上层 hold-over 渲染兜底。仅作用于 auto_scan 路径
        # （关闭 auto_scan 的传统重连路径行为不变）。
        self._cam_read_fail_tolerance: int = max(
            1, int(config["camera"].get("read_fail_tolerance", 3)))
        self._cam_read_fail_streak: int = 0

        # 模型后台加载（2026-09-18）：load_models + warmup 实测约 9s（2.0s/4.0s 加载 +
        # 5.2s 首次推理的 CUDA/cuDNN 一次性初始化）。若同步放在 start() 里会冻住
        # GUI 主线程——窗口出现后数秒无响应、期间点击「开始检测」被排队，用户观感
        # 就是"点了要等一阵才开始"。改为：start() 只做快速部分（开源 + 进入运行态），
        # 重型初始化放后台线程，就绪后置位 _models_ready。
        self._models_ready = threading.Event()
        # 模型任务并发保护（2026-09-28）：加载/热切换任务的串行锁 + 任务代数，
        # 详见 _run_model_task 的说明——防止「界面显示 A、实际跑 B」。
        self._load_lock = threading.Lock()
        self._load_generation: int = 0
        self._startup_error: Optional[str] = None
        self._loader_thread: Optional[threading.Thread] = None

        # INNO-1 报警升级迟滞（评审 P1-6）：+1 升级量在 pipeline 层施加，
        # 不参与状态机降级计时——升级条件消失后逐帧回落会让 on_state_change
        # 抖动；迟滞时长对齐状态机降级常量（temporal_engine._update_state 的 2s）
        self._esc_linger_sec: float = 2.0
        self._esc_linger_until: float = 0.0

    # ================================================================
    # 疲劳判定辅助
    # ================================================================

    @staticmethod
    def _split_eye_closed_sides(result: DetectionResult) -> Optional[list]:
        """R1 双眼一致性：判断是否双眼各有一个 eye_closed 框。

        以 face_roi 中线为界，eye_closed 框中心落在左侧和右侧各至少一个
        → 返回两侧的最高置信度 [left_conf, right_conf]；否则 None。

        无 face_roi 时退化为"≥2 个 eye_closed 框"的宽松判断（主脸
        过滤已保证框属于主驾驶员）。
        """
        boxes = result.boxes_of("eye_closed")
        if len(boxes) < 2:
            return None

        def _conf_of(target) -> float:
            """boxes_of 不返回索引，按左上角坐标回查检出置信度。"""
            best = 0.0
            for i, b in enumerate(result.boxes):
                if abs(b[0] - target[0]) < 1 and abs(b[1] - target[1]) < 1:
                    best = max(best, float(result.scores[i]))
            return best

        face = result.face_roi
        if face is not None:
            face_cx = (face[0] + face[2]) / 2.0
            left = [b for b in boxes if (b[0] + b[2]) / 2.0 < face_cx]
            right = [b for b in boxes if (b[0] + b[2]) / 2.0 >= face_cx]
            if not left or not right:
                return None
            return [max(_conf_of(b) for b in left),
                    max(_conf_of(b) for b in right)]
        # 无 face：框数 ≥2 即认为双眼闭（宽松兜底）
        return [_conf_of(b) for b in boxes[:2]]

    @staticmethod
    def _r3_required_frames(fps: float, debounce_sec: float) -> int:
        """R3 去抖所需连续帧数：时长按帧率换算 + 2 帧下限。

        30fps 下 round(0.065×30)=2，与原"连续 2 帧"帧数制完全一致；
        高帧率自动加帧（60fps→4 帧），低帧率由 2 帧下限兜底——
        防帧率提升（暗光修复）后去抖时间尺度同比缩水。
        """
        fps_eff = fps if fps and fps > 0 else 30.0
        return max(2, round(debounce_sec * fps_eff))

    @staticmethod
    def _best_behavior_box(result: DetectionResult, name: str) -> Optional[tuple]:
        """指定类别的最高置信度框（float xyxy 元组），无检出返回 None。

        供 mouth 几何验证的香烟联动入参（与验证器"单槽最高置信"同哲学）。
        """
        best: Optional[tuple] = None
        best_conf = -1.0
        for i in range(len(result.boxes)):
            cid = int(result.class_ids[i])
            if 0 <= cid < len(result.class_names) and result.class_names[cid] == name:
                if result.scores[i] > best_conf:
                    best_conf = float(result.scores[i])
                    best = tuple(float(v) for v in result.boxes[i])
        return best

    # ================================================================
    # 主循环
    # ================================================================

    def run(self) -> None:
        """启动检测主循环（阻塞式）。

        GUI 模式下由 MonitoringWindow 通过 start/stop 驱动；
        命令行直接调用时在此阻塞。
        """
        if not self._open_source():
            logger.error("无法打开视频源")
            return

        if not self.detector.load_models():
            logger.error("模型加载失败")
            return

        self.phys_io.connect()
        self.detector.warmup(3)

        self._running = True
        self._last_time = time.time()
        logger.info("检测管线启动")

        try:
            while self._running:
                if self._paused:
                    time.sleep(0.05)
                    continue

                # 获取帧
                frame = self._grab_frame()
                if frame is None:
                    continue

                # 处理帧
                self._process_frame(frame)

                # FPS 统计
                self.fps_meter.tick()
                self._frame_id += 1

        except KeyboardInterrupt:
            logger.info("用户中断")
        finally:
            self._cleanup()

    def _camera_mutex(self):
        """摄像头句柄操作互斥锁（帧泵存在时返回其锁，否则空上下文）。

        主线程一切 attach/hot_swap/释放操作须在此锁内进行，与泵的 read
        互斥——维持单线程碰句柄的 DSHOW 防死锁纪律。
        """
        if self._pump is not None and self._pump.is_alive():
            return self._pump.cap_lock
        return contextlib.nullcontext()

    def _grab_frame(self) -> Optional[np.ndarray]:
        """从视频源获取一帧，摄像头模式取最新帧（防缓冲积压），含断连恢复。

        摄像头模式优先走帧泵槽位（零等待，2026-09-30）：泵在后台持续排空
        取新帧，本方法直接取用——串行链的「等新帧 ~33ms」消失，实时模式
        ~10fps → ~15fps。泵未运行（功能关闭/CLI run() 路径）时退回直读。
        """
        if self._cap is None:
            return None

        if not self._is_video_file:
            if self._pump is not None and self._pump.is_alive():
                return self._pump.latest()
            return self._grab_latest_camera_frame()

        ret, frame = self._cap.read()
        if not ret:
            # 视频文件：循环回放
            logger.info("视频播放完毕，循环回放")
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
            if not ret:
                logger.error("视频回放失败")
                self._running = False
                return None
        return frame

    def _grab_latest_camera_frame(self) -> Optional[np.ndarray]:
        """摄像头模式取最新帧：read-drain 丢弃缓冲积压的旧帧。

        摄像头内部缓冲有 2-3 帧队列——当处理耗时超过采集周期时队列积压，
        read() 会先返回旧帧。实测（DSHOW+MJPG，720p）：缓冲有货时 read
        亚毫秒返回，需等新帧时 read 阻塞（≈帧间隔）。因此连续 read，
        耗时突增（>15ms）说明上一帧已是队列中最旧的实时帧，取它。
        注：不能用 grab() 做 drain——该组合下 grab 恒 0ms 恒成功（实测），
        无法区分积压帧与实时帧，会退化成无限解码烧 CPU。
        """
        cap = self._cap
        frame = None
        for _ in range(5):  # 上限保护：最多丢弃 4 帧
            t0 = time.perf_counter()
            ret, f = cap.read()
            dt = time.perf_counter() - t0
            if not ret or f is None:
                break
            frame = f
            if dt > 0.015:
                # 本次 read 需等待新帧：上一帧已是队列中最新的
                self._cam_read_fail_streak = 0
                return frame
        if frame is not None:
            self._cam_read_fail_streak = 0
            return frame
        # 全部 read 失败 = 设备可能已不可用。
        # 偶发失败容忍（2026-09-28）：USB 摄像头单帧 read 失败并不罕见，原实现
        # 首次失败即释放句柄转无源——演示中一次瞬时抖动就是 2 秒+黑屏。改为连续
        # N 次（camera.read_fail_tolerance，默认 3）失败才判定真拔出，期间返回
        # None 由上层 hold-over 渲染兜底。日志区分"偶发"与"真拔出"，现场可排查。
        self._cam_read_fail_streak += 1
        if self._cam_scan_enabled:
            if self._cam_read_fail_streak < self._cam_read_fail_tolerance:
                logger.info(
                    "摄像头偶发取帧失败（连续 %d/%d 次，未判拔出）",
                    self._cam_read_fail_streak, self._cam_read_fail_tolerance)
                return None
            # 连续多次失败 → 判定设备真断开，释放句柄交由扫描接入
            # （原 _try_reconnect 在 GUI 线程里指数退避 sleep，最长约 55 秒界面
            #  卡死；扫描间隔默认 2s，插回后更快恢复且不冻结界面）
            logger.warning(
                "摄像头连续 %d 次取帧失败，判定已断开，转为无源模式"
                "（实时扫描将在插回后自动接入）", self._cam_read_fail_streak)
            self._cam_read_fail_streak = 0
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            return None
        # read 失败：走断连恢复（auto_scan 关闭时的传统路径，行为不变）
        logger.warning("摄像头断连，尝试恢复...")
        if not self._try_reconnect():
            logger.warning("摄像头恢复失败，转为无源模式")
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            return None
        ret, f = self._cap.read()
        return f if ret else None

    # ================================================================
    # 单帧处理
    # ================================================================

    def _process_frame(self, frame: np.ndarray) -> None:
        """处理单帧：预处理 → 推理 → 时序 → 报警 → 回调。

        分层 ROI 推理（默认开启）：
        1. Model A 全图（960）每帧推理
        2. 从 Model A 结果提取 face ROI
        3. Model B 仅在 ROI 区域推理（640），节流运行
        """
        now = time.time()

        # ---- 预处理 ----
        processed = self.preprocessor.preprocess(frame)

        # ---- 动作模糊检测（Laplacian 方差，原始帧评估）----
        # 模糊帧不喂推理：省算力 + 避免检测器在糊帧上给出错误框。
        # 连续模糊超上限时降级强制推理一帧（宁要糊帧，不可"失明"）。
        blur_score = self.preprocessor.blur_score(frame)
        frame_blurred = False
        if self._blur_enabled and self.preprocessor.is_blurred(blur_score):
            if self._blur_skip_count >= self._max_blur_skip:
                # 已达连续拒帧上限：降级强制推理一帧并重置计数（宁要糊帧，不可"失明"）
                self._blur_skip_count = 0
                frame_blurred = False
            else:
                self._blur_skip_count += 1
                frame_blurred = True
        else:
            self._blur_skip_count = 0

        # ---- Model B 节流判定 ----
        run_model_b = self._should_run_model_b()

        if frame_blurred:
            # 模糊旁路：跳过推理与特征提取，时序按"无检出"推进
            result = None
        else:
            # ---- 双模型推理（分层 ROI）----
            result = self.detector.detect_frame(processed, run_model_b=run_model_b)

            # ---- 推理结果 → 特征（detect_frame 仅在模糊旁路返回 None，
            #      该情况已在上面 frame_blurred 分支处理，此处 result 必非 None）----
            # ---- INNO-3 几何验证：Model B 检出的 phone/cigarette 是否真的在使用 ----
            # frame_step：距上次清晰推理的帧数，位移按帧间隔归一化（模糊间隙不放大位移）
            geo_flags = self.geometry.verify(
                result, frame.shape, frame_step=max(1, self._frames_since_verify),
                fps=self.fps_meter.fps,
            )
            self._frames_since_verify = 0
            phone_verified = geo_flags.get("phone", False)
            cigarette_verified = geo_flags.get("cigarette", False)

            # ---- 解析检出置信度 ----
            confs = result.get_scores()
            eye_closed_conf = confs.get("eye_closed", 0.0)
            mouth_open_conf = confs.get("mouth_open", 0.0)
            phone_conf = confs.get("phone", 0.0)
            cigarette_conf = confs.get("cigarette", 0.0)
            face_conf = confs.get("face", 0.0)

            # R1 双眼一致性：需两只眼各有 eye_closed 框（中心分别落在主脸
            # 左/右半区）才计有效闭眼——睁一只眼闭一只眼不报警。
            # 单眼遮挡/侧脸只检出一只眼时，按"未见双眼同时闭"保守不报。
            eye_closed_boxes = self._split_eye_closed_sides(result)

            # R3 闭眼去抖：连续双眼闭且持续 ≥eye_closed_debounce_sec 才计有效
            # （帧率换算：30fps 下 = 2 帧 ≈66ms，与原帧数制行为一致；
            #   挡单帧误检/眨眼噪声，帧率提升后强度不缩水）
            eyes_both_closed = eye_closed_boxes is not None
            if eyes_both_closed:
                self._eye_closed_run += 1
            else:
                self._eye_closed_run = 0
            eye_closed_confirmed = eyes_both_closed and self._eye_closed_run >= (
                self._r3_required_frames(self.fps_meter.fps, self._r3_debounce_sec)
            )
            # 有效闭眼帧的置信度取双眼最高（供 INNO-1 规则与调试显示）
            if eye_closed_confirmed:
                eye_closed_conf = max(eye_closed_boxes)

            # ---- 协同注意力（传实际帧率，规则2 时长按 fps 换算）----
            adaptive = self.attention.compute_adaptive_thresholds(
                face_conf=face_conf,
                eye_closed_conf=eye_closed_conf,
                mouth_open_conf=mouth_open_conf,
                phone_conf=phone_conf,
                cigarette_conf=cigarette_conf,
                fps=self.fps_meter.fps,
            )

            # INNO-3 × INNO-1 联动：几何未验证的检出不参与跨模态规则，防误报升级
            if phone_conf > self.temporal.config.behavior_confidence_threshold and not phone_verified:
                adaptive["alarm_escalation"] = 0          # 规则3：手机+闭眼 → 报警升级（需验证）
                adaptive["eye_closed_threshold_adjust"] = 0.0  # 规则1：手机高置信 → 降闭眼敏感（需验证）
            if cigarette_conf > self.temporal.config.behavior_confidence_threshold and not cigarette_verified:
                adaptive["mouth_open_frame_modifier"] = 1.0  # 规则4：香烟+张嘴 → 收紧判定（需验证）

            # ---- 布尔化（供时序引擎）—— INNO-3 联动：行为检出还需几何验证通过才算使用 ----
            # INNO-1 规则2 灵敏度反馈（批次二接线，2026-09-16）：boost 生效时
            # 判定比较阈值临时下调（有下限）——更低置信度的手机检出也计入
            # is_phone。注：抬 NMS IoU 阈值改不了 get_scores() 的同类 max
            # （评审勘误2），该阈值才是有效旋钮
            phone_threshold = self.temporal.config.behavior_confidence_threshold
            phone_boost = adaptive.get("phone_sensitivity_boost", 0.0)
            if phone_boost > 0:
                phone_threshold = max(
                    phone_threshold - phone_boost,
                    self.attention.config.phone_boost_threshold_floor,
                )
            is_phone = phone_conf > phone_threshold and phone_verified
            # 香烟"出现即报"模式（temporal.cigarette_duration_sec == 0）：
            # 2026-09-28 (a) 方案收紧为**即报但贴脸才报**——即报保留（无持续
            # 时长要求），但要求香烟框贴近面部（IoU/中心距判据，几何层新信号
            # cigarette_near_face）。动机实测：① 04 素材 32s 后烟拿在手里低位
            # 不抽，几何已判 REJ(0.84) 但旧实现无视判定持续报警；② 细长物
            # （笔/遥控器）≥0.35 误检即触发。真抽烟发生在脸边，叼上即报、
            # 响应不变。恢复完整几何锁存模式将 config 改回 5.0。
            cig_instant = self.temporal.config.cigarette_duration_sec == 0.0
            cig_near_face = geo_flags.get("cigarette_near_face", False)
            is_cigarette = (
                cigarette_conf > self.temporal.config.behavior_confidence_threshold
                and (cigarette_verified or (cig_instant and cig_near_face))
            )

            # ---- INNO-3 扩展：哈欠几何验证（mouth_open，2026-10-07）----
            # 位置在 is_cigarette 之后：香烟联动入参与 is_cigarette 同口径
            # （本帧报警层认定的「使用中」）——避免「DANGER 抽烟报警响着、
            # 时序窗同时在攒哈欠比」的双计。
            mouth_flags = self.mouth_geometry.verify(
                result, now, self.fps_meter.fps,
                cigarette_smoking=is_cigarette,
                cigarette_box=self._best_behavior_box(result, "cigarette"),
            )
            mouth_verified = mouth_flags.get("mouth_open", False)

            # ---- INNO-1 规则 1/4/5 接线：自适应阈值参与眼/嘴布尔化判定 ----
            # 规则5：人脸低置信 → 阈值 ×overall_modifier（图像质量差时更难触发，防误报）
            overall = adaptive.get("overall_modifier", 1.0)
            # 规则1：手机使用（已验证）→ 闭眼阈值 +adjust（低头看手机场景降低闭眼敏感度，
            #        防止向下视线/半眯眼被误判为闭眼疲劳）
            eye_threshold = (
                self.temporal.config.fast_confidence_threshold
                + adaptive.get("eye_closed_threshold_adjust", 0.0)
            ) * overall
            # R1+R3：双眼都闭 + 连续 2 帧确认才算有效闭眼
            is_eye_closed = eye_closed_confirmed and eye_closed_conf > eye_threshold
            # 规则4：香烟使用（已验证）+ 张嘴 → 张嘴阈值 ÷modifier（收紧判定，
            #        防止抽烟动作被误判为打哈欠）
            mouth_modifier = max(adaptive.get("mouth_open_frame_modifier", 1.0), 0.5)
            mouth_threshold = (
                self.temporal.config.fast_confidence_threshold / mouth_modifier
            ) * overall
            # INNO-3 扩展：哈欠几何验证门（功能禁用时 mouth_verified 恒 True
            # = 透传现行为，与无门等价）
            is_mouth_open = mouth_open_conf > mouth_threshold and mouth_verified

            # 反馈：phone_sensitivity_boost → 调整 detector 的 IOU 阈值
            # （1-3：基准值改引用 config 的 model_b.iou_threshold——原硬编码
            #   0.45 与配置 0.50 不一致；生效值 0.55 → 0.60，NMS 更宽松。
            #   该旋钮不改 get_scores 的同类 max，规则2 的有效灵敏度反馈
            #   在上方 is_phone 判定阈值处接线，2026-09-16 批次二）
            if adaptive.get("phone_sensitivity_boost", 0) > 0:
                self.detector.set_detection_params(
                    phone_iou_threshold=self.detector.iou_b + self.attention.config.iou_modifier
                )
            else:
                self.detector.set_detection_params(phone_iou_threshold=None)

            # ---- 个性化基线异常分数 ----
            face_roi = result.face_roi
            anomaly_score = 0.0
            if self.calibrator.is_calibrated and face_roi is not None:
                anomaly_score = self.calibrator.compute_anomaly_score(frame, face_roi)

            self._last_result = result  # 缓存供模糊帧 hold-over

        if frame_blurred:
            # 模糊帧：无检出、无几何验证、无协同注意力（时序按"无检出"推进）
            phone_verified = False
            cigarette_verified = False
            mouth_verified = False
            eye_closed_conf = mouth_open_conf = phone_conf = cigarette_conf = face_conf = 0.0
            is_eye_closed = is_mouth_open = is_phone = is_cigarette = False
            adaptive = {
                "eye_closed_threshold_adjust": 0.0,
                "phone_sensitivity_boost": 0.0,
                "mouth_open_frame_modifier": 1.0,
                "alarm_escalation": 0,
                "overall_modifier": 1.0,
            }
            face_roi = None
            anomaly_score = 0.0

        self._frames_since_verify += 1

        # ---- 时序推理 ----
        new_state = self.temporal.update(
            is_eye_closed=is_eye_closed,
            is_mouth_open=is_mouth_open,
            is_phone=is_phone,
            is_cigarette=is_cigarette,
            timestamp=now,
            fps=self.fps_meter.fps,
            frame_blurred=frame_blurred,
        )

        # 应用协同注意力报警升级（2s 迟滞，对齐状态机降级常量——
        # 升级条件消失后逐帧回落会让 on_state_change 在两级间抖动，评审 P1-6）
        effective_escalation = 0
        if adaptive.get("alarm_escalation", 0) > 0:
            self._esc_linger_until = now + self._esc_linger_sec
            effective_escalation = 1
        elif now < self._esc_linger_until:
            effective_escalation = 1
        if effective_escalation > 0:
            escalated = DriverState(min(new_state.value + 1, DriverState.CRITICAL.value))
            if escalated != new_state:
                new_state = escalated

        # ---- 基线融合判定（辅助） ----
        if anomaly_score > 0 and self.calibrator.is_calibrated:
            _, fusion_level = self.baseline.fuse(
                anomaly_score,
                min(self.temporal.perclos / 0.50, 1.0),
                attention_escalation=effective_escalation,
            )
            # 融合等级与规则等级取高者
            fusion_state_map = {
                "NORMAL": DriverState.NORMAL,
                "WARNING": DriverState.WARNING,
                "DANGER": DriverState.DANGER,
                "CRITICAL": DriverState.CRITICAL,
            }
            fusion_state = fusion_state_map.get(fusion_level, DriverState.NORMAL)
            if fusion_state.value > new_state.value:
                new_state = fusion_state

        # ---- 状态变化回调 ----
        if new_state != self._current_state:
            old = self._current_state
            self._current_state = new_state
            if self.on_state_change:
                self.on_state_change(old, new_state)

        # ---- 报警 ----
        alarm_level = _STATE_TO_ALARM[new_state]
        self.alarm.trigger(alarm_level)
        if self.on_alarm and alarm_level != AlarmLevel.NONE:
            self.on_alarm(alarm_level)

        # ---- 物理 IO ----
        self.phys_io.set_level(_STATE_TO_PHYS[new_state])

        # ---- 帧回调（GUI 渲染） ----
        if self.on_frame:
            # 模糊帧渲染上一帧结果（hold-over），避免框闪断；清晰帧挂最新几何判定
            display_result = result if result is not None else self._last_result
            if result is not None:
                # 行为框（phone/cigarette）+ 嘴框（mouth_open）判定合并透传 GUI。
                # 索引同源不冲突：A 类（嘴）索引 <len_a，B 类（行为）≥len_a；
                # GUI 紫框自动获得 VER/PEN/REJ 着色，gui.py 零改动
                result.box_verdicts = {
                    **self.geometry.last_verdicts,
                    **self.mouth_geometry.last_verdicts,
                }
            metrics = {
                "perclos": self.temporal.perclos,
                "blink_rate": self.temporal.blink_rate,
                "blink_rate_valid": self.temporal.blink_rate_valid,
                "state": new_state.name,
                "fps": self.fps_meter.fps,
                "anomaly_score": anomaly_score,
                "model_b_skipped": result.model_b_skipped if result is not None else True,
                "attention_active": self.attention.attention_active,
                "inference_ms": result.inference_time_ms if result is not None else 0.0,
                "phone_verified": phone_verified,
                "cigarette_verified": cigarette_verified,
                "mouth_verified": mouth_verified,
                "mouth_geo_features": dict(self.mouth_geometry.last_features),
                "geo_features": self.geometry.last_features,
                "blurred": frame_blurred,
                "blur_score": round(blur_score, 1),
            }
            self.on_frame(frame, display_result, new_state, metrics)

    # ================================================================
    # Model B 节流
    # ================================================================

    def _should_run_model_b(self) -> bool:
        """判定本帧是否需要运行 Model B。

        规则：
        - Model B 不存在 → False
        - 强制运行（评审模式）→ True
        - 帧号 % interval == 0 → True
        - 否则 → False
        """
        if not self.detector.has_model_b:
            return False
        if self._force_model_b:
            return True
        return (self._frame_id % self._model_b_interval) == 0

    def force_model_b_next_frame(self) -> None:
        """强制下一帧运行 Model B（评审截图前调用）。"""
        self._force_model_b = True

    # ================================================================
    # 摄像头管理
    # ================================================================

    def _open_source(self) -> bool:
        """打开视频源（摄像头或文件）。"""
        if self.video_source:
            path = Path(self.video_source)
            if not path.exists():
                logger.error("视频文件不存在: %s", self.video_source)
                return False
            self._cap = cv2.VideoCapture(str(path))
            self._is_video_file = True
        else:
            backend = get_camera_backend()
            cap = cv2.VideoCapture(self._camera_device_id, backend)
            self._configure_camera(cap)
            self._cap = cap
            self._is_video_file = False

        if not self._cap.isOpened():
            logger.error("无法打开视频源")
            return False

        logger.info(
            "视频源已打开: %s",
            self.video_source or f"摄像头 #{self._camera_device_id}",
        )
        return True

    def _configure_camera(self, cap: cv2.VideoCapture) -> None:
        """摄像头参数：MJPG 编码（1080p 下 YUY2 受 USB 带宽限制仅 ~11fps，
        MJPG 可跑满 30fps）+ 4 帧缓冲 + 分辨率帧率。

        缓冲 1→4（2026-09-26 WSL 实测）：usbip 透传下每次 read 有可观的
        往返延迟，单缓冲使 V4L2 无法流水线采集，720p 实测仅 9.9fps；
        4 帧缓冲实测 19.9fps。旧帧积压由 _grab_latest_camera_frame 的
        read-drain 每轮排空，不引入回放延迟。
        """
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._camera_height)
        cap.set(cv2.CAP_PROP_FPS, self._camera_fps)

    def _try_reconnect(self) -> bool:
        """尝试重新连接摄像头（指数退避）。"""
        if self._is_video_file:
            return False

        while self._reconnect_attempts < self._max_reconnect_attempts:
            delay = self._reconnect_delay_base * (2 ** self._reconnect_attempts)
            delay = min(delay, 10.0)  # 上限 10 秒
            self._reconnect_attempts += 1
            logger.info(
                "重连尝试 %d/%d（等待 %.1fs）...",
                self._reconnect_attempts,
                self._max_reconnect_attempts,
                delay,
            )
            time.sleep(delay)

            backend = get_camera_backend()
            with self._camera_mutex():
                cap = cv2.VideoCapture(self._camera_device_id, backend)
                if cap.isOpened():
                    self._configure_camera(cap)
                    if self._cap:
                        self._cap.release()
                    self._cap = cap
                    self._reconnect_attempts = 0
                    logger.info("摄像头重连成功")
                    return True
            cap.release()

        logger.error("摄像头重连失败（已达最大尝试次数）")
        return False

    # ---- 摄像头实时扫描：无摄像头时插上即可用（2026-09-18 新增） ----

    def poll_camera_scan(self) -> Optional[int]:
        """无摄像头时的实时扫描（供 GUI 主循环周期调用）。

        实现说明（重要）：探测与接入必须在同一线程一次完成——早期版本用
        后台线程"探测"（打开设备确认可用后释放）、主线程再"接入"（重新打开），
        结果 DSHOW 下两个线程对同一设备双开互斥，双双卡死（实测日志停在
        `VideoCapture::open` 后无响应）。现在改为顺序尝试：打开成功即持有，
        失败即释放，无并发、无重复打开。

        - 已有源（摄像头/视频文件）或功能关闭时直接返回；
        - 扫描间隔由 config.camera.auto_scan_interval_sec 节流。

        Returns:
            本次新接入的设备号；无变化返回 None。
        """
        if self.camera_available or self.video_source or not self._cam_scan_enabled:
            return None
        now = time.time()
        if (now - self._cam_scan_last) < self._cam_scan_interval:
            return None
        self._cam_scan_last = now

        for dev in self._scan_candidates():
            if self._attach_camera(dev):
                self._cam_scan_announced = False
                return dev

        if not self._cam_scan_announced:
            logger.info("未检测到摄像头，持续扫描中（插入后自动接入）")
            self._cam_scan_announced = True
        return None

    def _scan_candidates(self) -> list:
        """扫描顺序：config 指定设备优先，其后 0..max_scan_devices-1（去重）。"""
        candidates = [self._camera_device_id]
        for i in range(min(self._cam_scan_max, 8)):
            if i not in candidates:
                candidates.append(i)
        return candidates

    def _attach_camera(self, device_id: int) -> bool:
        """打开并接入指定摄像头（成功则取代原句柄并成为当前设备）。

        全程持 cap_lock——与帧泵的 read 互斥（2026-09-30 泵化改造）。
        """
        with self._camera_mutex():
            backend = get_camera_backend()
            cap = cv2.VideoCapture(device_id, backend)
            if not cap.isOpened():
                cap.release()
                logger.warning("扫描到设备 #%d 但打开失败", device_id)
                return False
            self._configure_camera(cap)
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._camera_device_id = device_id
            self._is_video_file = False
            self._reconnect_attempts = 0
            self._cam_read_fail_streak = 0  # 新设备重新起算偶发失败计数
            self.fps_meter = FPSMeter()  # 重置 FPS：扫描间隙的旧统计无意义
        logger.info("摄像头已接入: #%d（可直接点「开始检测」）", device_id)
        return True

    def hot_swap_camera(self, device_id: int) -> bool:
        """热切换到另一个摄像头（全程持 cap_lock，与帧泵互斥）。

        Args:
            device_id: 新的摄像头设备 ID。

        Returns:
            True 如果切换成功。
        """
        logger.info("热切换摄像头: %d → %d", self._camera_device_id, device_id)
        with self._camera_mutex():
            if self._cap:
                self._cap.release()

            backend = get_camera_backend()
            cap = cv2.VideoCapture(device_id, backend)
            if not cap.isOpened():
                logger.error("摄像头 %d 打开失败", device_id)
                # 回退到原摄像头
                cap = cv2.VideoCapture(self._camera_device_id, backend)
                if cap.isOpened():
                    self._cap = cap
                return False

            self._configure_camera(cap)
            self._cap = cap
            self._camera_device_id = device_id
            self._is_video_file = False
        return True

    # ================================================================
    # 控制接口
    # ================================================================

    def start(self) -> None:
        """启动管线（供 GUI 非阻塞驱动）。

        GUI 模式下，外层通过 QTimer → _tick() 逐帧驱动；
        本方法负责打开源 + 启动模型后台加载。

        无摄像头/摄像头被占用时不再抛错：管线以"无源"模式运行
        （tick 恒返回 None，界面照常打开），接入摄像头后可经实时扫描
        自动接入（见 poll_camera_scan）。

        模型加载与预热实测约 9 秒，放后台线程：本方法立即返回，UI 先出
        预览画面；就绪后 models_ready 置位，期间 enable_detection() 返回
        False（调用方据此提示"模型预热中"）。
        """
        if not self._open_source():
            if self.video_source:
                raise RuntimeError("无法打开视频源")
            if self._cap is not None:      # 打开失败的空句柄，释放干净
                self._cap.release()
                self._cap = None
            logger.warning("未检测到可用摄像头，管线以无源模式启动（实时扫描已开启）")
        # 帧泵（仅摄像头路径；视频文件按帧序回放不经泵）。无源时也启动，
        # 空转等待扫描接入后自动恢复泵送。**仅 auto_scan 开启时启用**：
        # 关闭 auto_scan 的传统路径里 _grab_latest_camera_frame 会走
        # _try_reconnect（GUI 线程指数退避阻塞重连），那套语义保持原地不动。
        if (self._capture_thread_enabled and not self._is_video_file
                and self._cam_scan_enabled):
            self._pump = _CameraPump(self)
            self._pump.start()
        self.phys_io.connect()
        self._running = True
        self._last_time = time.time()
        self._start_model_loading()
        logger.info("检测管线已启动（模型后台加载预热中）")

    def _start_model_loading(self) -> None:
        """启动后台模型加载线程（首次加载或热切换共用）。"""
        self._models_ready.clear()
        self._startup_error = None
        self._load_generation += 1
        gen = self._load_generation
        self._loader_thread = threading.Thread(
            target=self._run_model_task, daemon=True, name="model-load",
            args=(gen, self.detector.load_models, "模型加载"))
        self._loader_thread.start()

    def _run_model_task(self, gen: int, task, task_name: str) -> None:
        """串行执行模型加载/热切换任务（首次加载与热切换的唯一执行体）。

        并发保护（2026-09-28，此前为零保护）：start() 的后台加载与
        hot_swap_models 各自起线程直接改 detector session——启动预热中切换
        模型时两条线程竞争；若首次加载后完成，它会盖掉用户切换的模型并置位
        ready，出现「界面显示 A、实际跑 B」（答辩演示不可接受）。

        规则：
        - **串行锁**：同一时刻只有一个任务触碰 detector（加载/切换互斥）；
        - **任务代数（generation）**：每次新请求使代数 +1；任务在**进入锁时**
          与**碰 detector 之后**各校验一次，任一时刻发现自己已过时即跳过
          （过时任务既不 warmup、不置位 ready，也不写 startup_error——
          新请求的状态不被旧任务污染）；
        - 因此最终 detector 里的必然是**最新请求**的模型。
        """
        with self._load_lock:
            if gen != self._load_generation:
                logger.info("%s任务已被更新的请求取代，跳过（gen=%d）",
                            task_name, gen)
                return
            try:
                if not task():
                    if gen == self._load_generation:
                        self._startup_error = f"{task_name}失败"
                    logger.error("%s失败（详见上文日志）", task_name)
                    return
            except Exception as e:
                if gen == self._load_generation:
                    self._startup_error = f"{task_name}异常: {e}"
                logger.error("%s异常: %s", task_name, e)
                return
            if gen != self._load_generation:
                logger.info("%s完成，但已被更新的请求取代，跳过就绪置位（gen=%d）",
                            task_name, gen)
                return
            self.detector.warmup(3)
            self._models_ready.set()
            logger.info("%s就绪（加载 + 预热完成），可开始检测", task_name)

    @property
    def models_ready(self) -> bool:
        """模型是否已加载并预热完成（未完成时不可进入检测模式）。"""
        return self._models_ready.is_set()

    @property
    def startup_error(self) -> Optional[str]:
        """启动期错误信息（模型加载失败等），无则为 None。"""
        return self._startup_error

    def wait_models_ready(self, timeout: float = 60.0) -> bool:
        """阻塞等待模型就绪（供无 GUI 的脚本/测试使用）。"""
        return self._models_ready.wait(timeout)

    def tick(self) -> Optional[Tuple[np.ndarray, DriverState, dict]]:
        """单帧步进（供 GUI 定时器调用）。

        未启用检测（预览模式）时只出帧不推理，通过 on_frame 推空结果，
        GUI 显示原帧（方便调整拍摄角度）。

        Returns:
            (frame, state, metrics) 或 None（无帧/暂停）；
            实际检测结果通过 on_frame 回调推送。
        """
        if not self._running or self._paused:
            return None

        frame = self._grab_frame()
        if frame is None:
            return None

        if self._detection_enabled:
            self._process_frame(frame)
        else:
            # 预览模式：不推理，推空检测结果（GUI 不画框）
            if self.on_frame:
                self.on_frame(
                    frame, None, self._current_state,
                    {
                        "perclos": 0.0,
                        "blink_rate": 0.0,
                        "blink_rate_valid": self.temporal.blink_rate_valid,
                        "state": self._current_state.name,
                        "fps": self.fps_meter.fps,
                        "anomaly_score": 0.0,
                        "model_b_skipped": True,
                        "attention_active": False,
                        "inference_ms": 0.0,
                    },
                )
        self.fps_meter.tick()
        self._frame_id += 1

        # 清除强制 Model B 标志（单帧生效）
        self._force_model_b = False

        return (
            frame,
            self._current_state,
            {
                "perclos": self.temporal.perclos,
                "blink_rate": self.temporal.blink_rate,
                "fps": self.fps_meter.fps,
            },
        )

    def stop(self) -> None:
        """停止检测管线。"""
        self._running = False
        self._cleanup()

    def pause(self) -> None:
        """暂停管线。"""
        self._paused = True

    def resume(self) -> None:
        """恢复管线。"""
        self._paused = False

    def get_current_frame(self) -> Optional[np.ndarray]:
        """获取当前帧（供评审截图使用）。

        Returns:
            最近一次推理的帧，或 None。

        2026-09-30：帧泵运行时直接取泵的槽位（禁止主线程绕过互斥锁直读
        句柄）；泵未运行时保留原直读路径。
        """
        if self._pump is not None and self._pump.is_alive():
            return self._pump.latest()
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def enable_detection(self) -> bool:
        """启用实时检测（预览模式 → 检测模式）。

        Returns:
            True 表示已启用；模型尚未就绪（后台加载/预热中）或启动失败时
            返回 False——调用方应提示"模型预热中"或错误信息，并在就绪后
            重试（见 run.py 的待启动意图）。
        """
        if not self._models_ready.is_set():
            return False
        self._detection_enabled = True
        return True

    def disable_detection(self) -> None:
        """停用实时检测（检测模式 → 预览模式），并复位状态机。

        供模型热切换等场景使用：切换后必须重新走「开始检测」流程。
        """
        self._detection_enabled = False
        self._force_model_b = False
        self._current_state = DriverState.NORMAL
        self._esc_linger_until = 0.0
        try:
            self.temporal.reset()
        except Exception:
            pass

    def hot_swap_models(self, model_a_path: Optional[str],
                        model_b_path: Optional[str]) -> bool:
        """运行中热替换模型（None = 不启用该模型）。

        异步执行（换模型同样要加载 + 预热数秒，不能冻住 UI）：本方法立即
        返回 True 表示已受理，完成后 models_ready 置位；期间
        enable_detection() 返回 False。调用方需先 disable_detection()。

        Returns:
            True 表示切换任务已受理（加载结果见 models_ready / startup_error）。
        """
        logger.info("开始模型热替换: A=%s, B=%s",
                    model_a_path or "（不启用）", model_b_path or "（不启用）")
        self._models_ready.clear()
        self._startup_error = None
        self._load_generation += 1
        gen = self._load_generation
        task = partial(self.detector.swap_models, model_a_path, model_b_path)
        self._loader_thread = threading.Thread(
            target=self._run_model_task, daemon=True, name="model-swap",
            args=(gen, task, "模型热替换"))
        self._loader_thread.start()
        return True

    @property
    def detection_enabled(self) -> bool:
        return self._detection_enabled

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def camera_available(self) -> bool:
        """当前视频源是否可用（无摄像头启动时为 False，热接入后变 True）。"""
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def current_state(self) -> DriverState:
        return self._current_state

    @property
    def frame_id(self) -> int:
        return self._frame_id

    # ================================================================
    # 资源管理
    # ================================================================

    def _cleanup(self) -> None:
        """释放资源。"""
        self._running = False
        # 先停帧泵再碰句柄（泵可能正持锁 read，join 最多等一帧间隔）
        if self._pump is not None:
            self._pump.shutdown()
            self._pump = None
        if self._cap:
            self._cap.release()
            self._cap = None
        self.phys_io.disconnect()
        logger.info("管线资源已释放")

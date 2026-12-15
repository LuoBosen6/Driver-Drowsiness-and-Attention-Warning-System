import argparse
import os
import sys
import time
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="驾驶员疲劳驾驶检测系统"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径（默认 config.yaml）",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="视频文件路径（回放模式）",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="仅运行基线校准模式（已有基线时跳过）",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="强制重新采集个性化基线（覆盖已有基线；换驾驶员/换模型后使用）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="干运行：配置校验 + 模型加载测试，不启动 GUI",
    )
    return parser.parse_args()

class GuiBridge:

    def __init__(self, pipeline, gui, recalibrate: bool = False):
        self.pipeline = pipeline
        self.gui = gui
        self._latest = None  # (frame, detection_result, state, metrics)
        self._capturing_baseline = False  # 基线采集中
        self._recalibrate_on_start = recalibrate
        # 模型后台加载/预热期间用户已点过「开始检测」→ 就绪后自动开始
        self._pending_start = False
        self._ready_announced = False

        # 订阅管线回调
        pipeline.on_frame = self._on_frame
        pipeline.on_state_change = self._on_state_change
        pipeline.on_alarm = self._on_alarm

    # ---- 管线回调 ----

    def _on_frame(self, frame, result, state, metrics):
        self._latest = (frame, result, state, metrics)

    def _on_state_change(self, old_state, new_state):
        pass  # 旧版 GUI 在 update_display 中自绘状态

    def _on_alarm(self, level):
        pass  # 旧版 GUI 通过 update_display 展示状态，声音由 AlarmEngine 播放

    # ---- GUI 主循环（QTimer 驱动） ----

    def run(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication(sys.argv)
        self.gui.show()
        self.pipeline.start()
        # 模型在后台加载预热（实测约 9s）：界面立即可用并出预览画面，
        # 就绪后再提示可开始检测——不再冻住窗口数秒
        self.gui.update_status_bar("正在加载模型并预热（约 5-10 秒）…")
        if self._recalibrate_on_start:
            self.pipeline.calibrator.prepare_recalibration()
            self._recalibrate_on_start = False

        def _tick():
            if not self.pipeline.is_running:
                return

            # 模型就绪：更新空闲提示（只提示一次）
            if self.pipeline.models_ready and not self._ready_announced:
                self._ready_announced = True
                if not self._pending_start:
                    self._set_idle_status()

            # 就绪前用户已点过「开始检测」→ 就绪后自动开始
            if self._pending_start and self.pipeline.models_ready:
                self._pending_start = False
                self._handle_start_detection()

            # 模型切换请求：停止检测/基线采集 → 热替换 → 等待重新「开始检测」
            # （置于暂停处理之前：暂停中切换模型也要能生效）
            if self.gui.requested_models is not None:
                a_path, b_path = self.gui.requested_models
                self.gui.requested_models = None
                self._handle_model_switch(a_path, b_path)

            # 重新校准请求：「重新校准」按钮 → 复位基线状态，等待重新「开始检测」
            if self.gui.requested_recalibration:
                self.gui.requested_recalibration = False
                self._handle_recalibration()

            # 无摄像头：实时扫描，插上即自动接入（2026-09-18 新增）
            # 有源时不进入（poll_camera_scan 内部已短路），故每帧调用无开销
            if not self.pipeline.camera_available:
                attached = self.pipeline.poll_camera_scan()
                if attached is not None:
                    self.gui.update_status_bar(
                        f"摄像头已接入 #{attached}，点击「开始检测」")

            # 暂停状态同步：用户手动暂停（P 键/按钮）或位于专家评审界面/打分阶段
            # → 自动暂停实时检测；全部退出后自动恢复。
            # （此前 _toggle_pause 只改 GUI 自身状态，从未通知 pipeline，导致暂停失效）
            should_pause = (
                self.gui.is_paused
                or self.gui.is_review_view
                or self.gui.is_review_scoring
            )
            if should_pause != self.pipeline.is_paused:
                if should_pause:
                    self.pipeline.pause()
                else:
                    self.pipeline.resume()

            # 暂停中（含评审界面/打分）：不推帧，仅保留事件循环
            if should_pause:
                QTimer.singleShot(100, _tick)
                return

            # 开始检测请求（基线采集 + 实时检测）
            if self.gui.start_requested:
                self.gui.start_requested = False
                self._handle_start_detection()

            # 摄像头切换请求
            if self.gui.requested_camera_id is not None:
                new_id = self.gui.requested_camera_id
                self.gui.requested_camera_id = None
                ok = self.pipeline.hot_swap_camera(new_id)
                self.gui.update_status_bar(
                    "已切换摄像头" if ok else f"摄像头 {new_id} 打开失败")

            # 单帧推理
            result = self.pipeline.tick()
            if result is None:
                QTimer.singleShot(50, _tick)
                return

            # 用最新回调数据刷新 GUI
            if self._latest is not None:
                frame, det_result, state, metrics = self._latest
                behavior_str = self._build_behavior_str(det_result)
                self.gui.update_display(
                    frame, det_result, state,
                    perclos=metrics.get("perclos", 0.0),
                    blink_rate=metrics.get("blink_rate", 0.0),
                    blink_rate_valid=metrics.get("blink_rate_valid", False),
                    anomaly_score=metrics.get("anomaly_score", 0.0),
                    behavior_str=behavior_str,
                    attention_active=metrics.get("attention_active", False),
                    baseline_calibrated=True,
                    inference_ms=metrics.get("inference_ms", 0.0),
                    scene_type="normal",
                    device_type=self.pipeline.detector.device_type,
                )
                self.gui.set_fps(metrics.get("fps", 0.0))

                # 手动截帧
                if getattr(self.gui, "_pending_manual_capture", False):
                    self.gui._pending_manual_capture = False
                    display = self.gui.render_detections(frame, det_result, state)
                    self.gui._do_capture_frame(display)

                # 自动截帧
                if self.gui.get_review_mode_type() == "auto":
                    now = time.time()
                    if self.gui.should_capture_auto(now):
                        display = self.gui.render_detections(frame, det_result, state)
                        self.gui._do_capture_frame(display)
                        self.gui.mark_captured()

            # 基线采集驱动：逐帧喂入，采满自动训练完成并开启检测
            if self._capturing_baseline and self._latest is not None:
                self._drive_baseline_capture()

            # 静音同步
            if self.gui.muted != self.pipeline.alarm.muted:
                self.pipeline.alarm.set_muted(self.gui.muted)

            # 调度间隔（2026-09-30 泵化改造的关键收尾）：singleShot 间隔是
            # **叠加在本次处理时长之上**的——固定 33ms 时实测仅 ~8fps（33ms
            # 间隔 + ~70ms 推理渲染串行）。摄像头帧泵已消除「等新帧」的阻塞，
            # 检测态改 1ms 紧凑调度（周期=纯处理时长，~57ms 推理 + 渲染 →
            # 实测 12~15fps）；预览态保持 33ms（~30fps 足够，防事件循环空转）。
            interval = 1 if self.pipeline.detection_enabled else 33
            QTimer.singleShot(interval, _tick)

        QTimer.singleShot(50, _tick)
        self.gui.destroyed.connect(app.quit)
        app.exec()
        self.pipeline.stop()

    # ---- 开始检测（基线采集 + 实时检测） ----

    def _handle_recalibration(self):
        """重新采集基线：停用检测 → 复位采集状态 → 等待重新「开始检测」。

        2026-09-18 修复：此前没有这个入口，且两条采集路径都被
        is_calibrated 短路，导致换驾驶员/换模型后无法重新校准。
        """
        self._capturing_baseline = False
        self.gui.set_detection_running(False)
        self.pipeline.disable_detection()
        self.pipeline.calibrator.prepare_recalibration()
        self.gui.update_status_bar(
            f"已复位基线（需采 {self.pipeline.calibrator.target_frames} 帧）："
            f"点「开始检测」重新采集")

    def _handle_model_switch(self, a_path, b_path):
        """切换模型：停掉当前检测/基线采集，后台热替换后等待重新「开始检测」。"""
        self._capturing_baseline = False
        self._pending_start = False
        self._ready_announced = False
        self.gui.set_detection_running(False)
        self.pipeline.disable_detection()
        self.pipeline.hot_swap_models(a_path, b_path)   # 异步：立即返回
        a_name = os.path.basename(a_path) if a_path else "未启用"
        b_name = os.path.basename(b_path) if b_path else "未启用"
        self.gui.set_active_models(a_path, b_path)
        self.gui.update_status_bar(
            f"模型切换中 A={a_name} B={b_name}…（就绪后点「开始检测」）")

    def _models_pending_msg(self) -> str:
        """模型未就绪时的提示文案（区分加载中与失败）。"""
        err = self.pipeline.startup_error
        if err:
            return f"模型未就绪：{err}（详见 logs/detection.log）"
        return "模型加载/预热中…（就绪后自动开始检测）"

    def _set_idle_status(self) -> None:
        """空闲态状态提示（按模型/摄像头/基线状态选择文案）。"""
        if self.pipeline.startup_error:
            self.gui.update_status_bar(f"模型未就绪：{self.pipeline.startup_error}")
        elif not self.pipeline.camera_available:
            self.gui.update_status_bar("未检测到摄像头：正在实时扫描，插入后自动接入")
        elif not self.pipeline.calibrator.is_calibrated:
            self.gui.update_status_bar("已复位基线：调整拍摄角度后点「开始检测」重新采集")
        else:
            self.gui.update_status_bar("调整拍摄角度，点击「开始检测」")

    def _handle_start_detection(self):
        """点击「开始检测」：模型未就绪则等就绪后自动开始；否则按基线状态走。"""
        if self.pipeline.detection_enabled:
            return
        if not self.pipeline.models_ready:
            # 后台加载/预热中：记住用户意图，就绪后由 _tick 自动开始
            self._pending_start = True
            self.gui.update_status_bar(self._models_pending_msg())
            return
        if self.pipeline.calibrator.is_calibrated:
            self._begin_detection()
            return

        # 人脸定位复用 Model A（见 _drive_baseline_capture）：
        # OpenCV 5.x 已移除 Haar 级联，且 Model A 的 face 检测质量优于 Haar
        self._capturing_baseline = True
        self.gui.set_start_button("基线采集中...", enabled=False)
        self.gui.update_status_bar("基线采集中，请保持人脸在画面内")

    def _drive_baseline_capture(self):
        """每帧驱动基线采集（复用 pipeline 预览帧，Model A 定位人脸后喂入）。"""
        frame = self._latest[0]
        # Model A 人脸定位（GPU 下约 20ms/帧）；异常时按无人脸推进（超时自动跳过）
        try:
            bbox = self.pipeline.detector.detect_a(frame).face_roi
        except Exception:
            bbox = None

        done = self.pipeline.calibrator.collect_baseline_frame(frame, bbox)
        if done:
            self._capturing_baseline = False
            self.pipeline.alarm.play_cue("baseline_done")  # 采集完成提示音（无音频设备时静默）
            self._begin_detection()
        else:
            n = self.pipeline.calibrator.collected_frames
            total = self.pipeline.calibrator.target_frames
            self.gui.set_start_button(f"基线采集中 {n}/{total}", enabled=False)

    def _begin_detection(self):
        """开启实时检测。"""
        if not self.pipeline.enable_detection():
            # 模型就绪状态在点击后发生变化（如正在热切换）：转为待启动
            self._pending_start = True
            self.gui.update_status_bar(self._models_pending_msg())
            return
        self.gui.set_detection_running(True)
        self.gui.update_status_bar("实时检测中")

    @staticmethod
    def _build_behavior_str(result) -> str:
        """从检测结果生成行为描述（手机/香烟/哈欠）。"""
        if result is None or len(result) == 0:
            return "正常"
        behaviors = []
        for det in result.detections:
            if det.class_name == "phone" and det.confidence >= 0.2:
                behaviors.append("手机")
            elif det.class_name == "cigarette" and det.confidence >= 0.2:
                behaviors.append("香烟")
            elif (det.class_name == "mouth_open" and det.confidence >= 0.3
                  and det.verdict in ("", "VERIFIED")):
                # INNO-3 扩展（2026-10-07）：几何判定未通过的嘴框不再配「哈欠」
                # 文案——灰框 REJ/橙框 PEN + 文案写哈欠是演示事故。功能禁用时
                # verdict 为空串，照旧显示（透传现行为）
                behaviors.append("哈欠")
        return ", ".join(behaviors) if behaviors else "正常"


def main() -> int:
    args = parse_args()

    # Windows 控制台编码加固（2026-09-27 实测触发）：stdout 被管道/重定向时，
    # Windows Python 默认按 GBK 编码输出，print 含 "✓" 等字符直接抛
    # UnicodeEncodeError 使程序崩溃（dry-run 实测复现）。统一重配为 UTF-8 +
    # errors="replace"，交互控制台本就正常，重定向场景不再崩。
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")

    # 确保工作目录为项目根目录（入口胶水代码，src/ 内部使用 pathlib）
    os.chdir(PROJECT_ROOT)

    # 双通道日志（控制台 + logs/detection.log 轮转）。
    # 2026-09-18：此前全项目无任何生产入口调用 setup_logging，日志文件从未生成，
    # 出问题（如基线采集）时没有可查的证据链，故在入口统一启用。
    from src.logging_setup import setup_logging
    setup_logging(log_dir=PROJECT_ROOT / "logs")

    # 配置加载与校验
    from src.config import load_config, validate_config
    config = load_config(args.config)
    validate_config(config)

    if args.dry_run:
        print("[DRY-RUN] 配置校验通过")
        from src.detector import DualModelDetector
        from src.platform_utils import detect_backend
        backend = detect_backend()
        print(f"[DRY-RUN] 推理后端: {backend}")
        detector = DualModelDetector(config)
        if detector.load_models():
            print("[DRY-RUN] 模型加载成功，干运行通过 ✓")
        else:
            print("[DRY-RUN] 模型加载失败 ✗")
            return 1
        return 0

    if args.calibrate_only:
        print("[CALIBRATE] 基线校准模式启动...")
        from src.baseline import BaselineCalibrator
        calibrator = BaselineCalibrator(config)
        return 0 if calibrator.run(force=args.recalibrate) else 1

    # 正常检测模式：新版 pipeline + 旧版 GUI
    from PySide6.QtWidgets import QApplication
    from src.pipeline import DetectionPipeline
    from src.gui import MonitoringWindow

    # QWidget 构造必须先有 QApplication（MonitoringWindow 在 bridge.run() 之前构造）
    app = QApplication.instance() or QApplication(sys.argv)

    pipeline = DetectionPipeline(config, video_source=args.video)
    gui = MonitoringWindow(config)
    bridge = GuiBridge(pipeline, gui, recalibrate=args.recalibrate)
    bridge.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

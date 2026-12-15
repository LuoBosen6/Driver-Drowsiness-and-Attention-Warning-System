"""摄像头实时扫描与自动接入测试（2026-09-18 新增功能）。

需求：启动时没有摄像头，软件继续实时扫描；插上摄像头后自动接入，
无需重启或手动点「切换摄像头」。

覆盖 src/pipeline.py 的 poll_camera_scan / _scan_candidates / _attach_camera：
- 已有源（摄像头/视频文件）时不扫描
- auto_scan=False 时不扫描
- 顺序尝试候选设备，打开成功即接入（不留"探测后再打开"的双开窗口）
- 接入后 camera_available 为 True、设备号更新、FPS 统计重置
- 扫描顺序：配置设备号优先，其后 0..N-1 去重

不加载真实 ONNX 模型（mock detector.detect_frame 无关；本文件只碰摄像头路径）。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import DetectionPipeline

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_config(**camera_overrides):
    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config.setdefault("motion_blur", {})
    config["camera"].update(camera_overrides)
    return config


class _FakeCap:
    """可控制 isOpened() 的假摄像头句柄。"""

    def __init__(self, opened: bool):
        self._opened = opened
        self.released = False
        self.settings = []

    def isOpened(self):
        return self._opened

    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def set(self, prop, value):
        self.settings.append((prop, value))
        return True

    def release(self):
        self.released = True
        self._opened = False


def _make_pipeline(monkeypatch, camera_overrides=None, **kwargs):
    """构造 pipeline，并把 cv2.VideoCapture 换成只认指定设备的假实现。"""
    import src.pipeline as pl

    config = _load_config(**(camera_overrides or {}))
    pipeline = DetectionPipeline(config)
    for attr, val in kwargs.items():
        setattr(pipeline, attr, val)
    return pipeline


def _patch_capture(monkeypatch, available_devices):
    """让 cv2.VideoCapture 只对 available_devices 中的设备号返回已打开句柄。"""
    import src.pipeline as pl
    opened = []

    def _fake(device_id, *args, **kwargs):
        opened.append(device_id)
        return _FakeCap(opened=(device_id in available_devices))

    monkeypatch.setattr(pl.cv2, "VideoCapture", _fake)
    return opened


class TestScanGuards:
    """扫描的短路条件。"""

    def test_no_scan_when_camera_available(self, monkeypatch):
        """已有摄像头：不扫描（避免抢占用中的设备）。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p._cap = _FakeCap(opened=True)
        assert p.camera_available is True
        assert p.poll_camera_scan() is None

    def test_no_scan_for_video_file(self, monkeypatch):
        """视频文件回放模式：不扫描摄像头。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p.video_source = "some/clip.mp4"
        p._cap = None
        assert p.poll_camera_scan() is None

    def test_no_scan_when_disabled(self, monkeypatch):
        """auto_scan=False：完全关闭该功能。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0, "auto_scan": False})
        p._cap = None
        _patch_capture(monkeypatch, available_devices={0})
        opened = _patch_capture(monkeypatch, available_devices={0})
        assert p.poll_camera_scan() is None
        assert opened == [], "关闭时不应尝试打开任何设备"


class TestScanAndAttach:
    """扫描 → 接入的完整链路（同步顺序尝试）。"""

    def test_scan_candidates_order(self, monkeypatch):
        """扫描顺序：配置设备号优先，其后 0..N-1 去重。"""
        p = _make_pipeline(monkeypatch, {"device_id": 3, "max_scan_devices": 4})
        p._camera_device_id = 3
        assert p._scan_candidates() == [3, 0, 1, 2]

    def test_poll_attaches_available_device(self, monkeypatch):
        """存在可用设备时，poll 打开并接入，返回设备号。"""
        p = _make_pipeline(monkeypatch, {
            "device_id": 0, "auto_scan_interval_sec": 0.0})
        p._cap = None
        _patch_capture(monkeypatch, available_devices={0})
        dev = p.poll_camera_scan()
        assert dev == 0
        assert p.camera_available is True, "接入后应立即可用"
        assert p._camera_device_id == 0
        assert p._is_video_file is False

    def test_poll_falls_back_to_other_index(self, monkeypatch):
        """配置设备号不可用时，继续尝试 0..N-1（USB 重插编号漂移场景）。"""
        p = _make_pipeline(monkeypatch, {
            "device_id": 7, "max_scan_devices": 4,
            "auto_scan_interval_sec": 0.0})
        p._cap = None
        p._camera_device_id = 7
        opened = _patch_capture(monkeypatch, available_devices={1})
        dev = p.poll_camera_scan()
        assert dev == 1, "应回落到真实存在的 1 号设备"
        assert opened[0] == 7, "配置设备号应最先尝试"

    def test_poll_returns_none_when_no_device(self, monkeypatch):
        """无任何可用设备：返回 None，且候选设备都被试过。"""
        p = _make_pipeline(monkeypatch, {
            "device_id": 0, "max_scan_devices": 3,
            "auto_scan_interval_sec": 0.0})
        p._cap = None
        opened = _patch_capture(monkeypatch, available_devices=set())
        assert p.poll_camera_scan() is None
        assert sorted(opened) == [0, 1, 2], f"应尝试全部候选，实得 {opened}"
        assert p.camera_available is False

    def test_poll_is_throttled(self, monkeypatch):
        """未到扫描间隔：直接返回，不尝试打开任何设备。"""
        p = _make_pipeline(monkeypatch, {
            "device_id": 0, "auto_scan_interval_sec": 60.0})
        p._cap = None
        p._cam_scan_last = time.time()      # 刚扫过
        opened = _patch_capture(monkeypatch, available_devices={0})
        assert p.poll_camera_scan() is None
        assert opened == [], "节流窗内不应尝试打开设备"

    def test_attach_resets_fps_meter(self, monkeypatch):
        """接入后重置 FPS 统计（扫描间隙的旧统计无意义）。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p._cap = None
        _patch_capture(monkeypatch, available_devices={0})
        old_meter = p.fps_meter
        assert p._attach_camera(0) is True
        assert p.fps_meter is not old_meter

    def test_attach_failure_reports_false(self, monkeypatch):
        """设备打不开（被占用等）：返回 False 且不改变源状态。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p._cap = None
        _patch_capture(monkeypatch, available_devices=set())
        assert p._attach_camera(0) is False
        assert p.camera_available is False

    def test_attach_replaces_stale_handle(self, monkeypatch):
        """接入新摄像头时释放旧句柄（不泄漏）。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        stale = _FakeCap(opened=True)
        p._cap = stale
        _patch_capture(monkeypatch, available_devices={1})
        assert p._attach_camera(1) is True
        assert stale.released is True


class TestDisconnectRecovery:
    """拔掉摄像头后的恢复：交由实时扫描，不阻塞界面。

    2026-09-28 起增加偶发失败容忍（camera.read_fail_tolerance，默认 3）：
    连续 N 次取帧失败才判定真拔出并释放句柄；期间的帧返回 None、句柄保留，
    由上层 hold-over 渲染兜底——USB 单帧抖动不再触发 2 秒+黑屏。
    """

    @staticmethod
    def _broken_cap():
        class _BrokenCap:
            def read(self):
                return False, None
            def release(self):
                pass
            def isOpened(self):
                return True
        return _BrokenCap()

    def test_transient_read_failure_keeps_handle(self, monkeypatch):
        """偶发失败（未达容忍阈值）：返回 None 但**保留句柄**，不转无源。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0, "read_fail_tolerance": 3})
        p._cap = self._broken_cap()
        monkeypatch.setattr(p, "_try_reconnect", lambda: True)
        for i in range(2):  # 2 < 3：均未达阈值
            assert p._grab_latest_camera_frame() is None, "失败帧应返回 None"
            assert p._cap is not None, (
                f"第 {i + 1} 次偶发失败不应释放句柄（原实现首败即弃，"
                f"演示中一次 USB 抖动即 2 秒+黑屏）"
            )

    def test_consecutive_failures_release_after_tolerance(self, monkeypatch):
        """连续失败达阈值：释放句柄转无源，且**不走阻塞式重连**。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0, "read_fail_tolerance": 3})
        p._cap = self._broken_cap()
        called = {"reconnect": False}
        monkeypatch.setattr(
            p, "_try_reconnect",
            lambda: called.__setitem__("reconnect", True) or True)
        for _ in range(3):
            assert p._grab_latest_camera_frame() is None
        assert called["reconnect"] is False, (
            "开启 auto_scan 时不应走阻塞式重连（原实现最长约 55s 卡死界面）"
        )
        assert p._cap is None, "连续失败达阈值后应释放句柄，交由扫描重新接入"

    def test_streak_resets_on_success(self, monkeypatch):
        """成功取帧后计数清零：失败-成功交替永不误判拔出。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0, "read_fail_tolerance": 3})

        class _FlakyCap:
            """read 交替失败/成功——模拟瞬时抖动。"""
            def __init__(self):
                self.n = 0
            def read(self):
                self.n += 1
                if self.n % 2:
                    return False, None
                import numpy as np
                return True, np.zeros((480, 640, 3), dtype=np.uint8)
            def release(self):
                pass
            def isOpened(self):
                return True

        p._cap = _FlakyCap()
        for _ in range(10):  # 10 轮远超阈值 3：若有累计 bug 早已误判
            p._grab_latest_camera_frame()
        assert p._cap is not None, "失败-成功交替不应判拔出"

    def test_read_failure_uses_reconnect_when_scan_disabled(self, monkeypatch):
        """auto_scan 关闭时保留传统重连路径（行为不回退，首败即重连）。"""
        p = _make_pipeline(monkeypatch,
                           {"device_id": 0, "auto_scan": False})

        class _BrokenCap:
            def read(self):
                return False, None
            def release(self):
                pass
            def isOpened(self):
                return True

        p._cap = _BrokenCap()
        called = {"n": 0}

        def _fake_reconnect():
            called["n"] += 1
            return False

        monkeypatch.setattr(p, "_try_reconnect", _fake_reconnect)
        assert p._grab_latest_camera_frame() is None
        assert called["n"] == 1, "auto_scan 关闭时应调用 _try_reconnect"
        assert p._cap is None


# ═══════════════════════════════════════════════════════════════
# 摄像头帧泵（2026-09-30）：后台取帧 + GUI 零等待取用
# ═══════════════════════════════════════════════════════════════

class TestCapturePump:
    """帧泵契约：泵送最新帧 / 失败清槽位 / 停止干净 / 扫描接入后自动恢复。

    泵复用既有的 _grab_latest_camera_frame（排空+失败容忍+释放），只是
    换了执行线程——本组测试锁定「换线程后行为等价 + 线程安全不变量」。
    """

    @staticmethod
    def _wait_frame(pipeline, timeout=3.0):
        import time as _t
        deadline = _t.time() + timeout
        while _t.time() < deadline:
            f = pipeline._grab_frame()
            if f is not None:
                return f
            _t.sleep(0.02)
        return None

    def test_pump_delivers_frames(self, monkeypatch):
        """泵启动后 _grab_frame 零等待拿到帧（不阻塞在 read-drain）。"""
        from src.pipeline import _CameraPump
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p._cap = _FakeCap(opened=True)
        pump = _CameraPump(p)
        pump.start()
        try:
            frame = self._wait_frame(p)
            assert frame is not None, "泵应持续供给最新帧"
            assert frame.shape == (480, 640, 3)
        finally:
            pump.shutdown()
        assert not pump.is_alive(), "shutdown 后线程应结束"

    def test_pump_failure_releases_and_clears_slot(self, monkeypatch):
        """坏摄像头：泵走容忍路径释放句柄、槽位清空（_grab_frame 得 None）。"""
        from src.pipeline import _CameraPump

        class _BrokenCap:
            def read(self):
                return False, None
            def release(self):
                pass
            def isOpened(self):
                return True

        p = _make_pipeline(monkeypatch, {"device_id": 0, "read_fail_tolerance": 2})
        p._cap = _BrokenCap()
        pump = _CameraPump(p)
        pump.start()
        try:
            import time as _t
            deadline = _t.time() + 3.0
            while _t.time() < deadline and p._cap is not None:
                _t.sleep(0.02)
            assert p._cap is None, "连续失败达容忍值后泵应释放句柄"
            assert p._grab_frame() is None, "无源/失败期 _grab_frame 应为 None"
        finally:
            pump.shutdown()

    def test_pump_resumes_after_scan_attach(self, monkeypatch):
        """无源启动 → 扫描接入 → 泵自动恢复供给（扫描与泵经互斥锁协作）。"""
        from src.pipeline import _CameraPump
        p = _make_pipeline(monkeypatch, {"device_id": 0})
        p._cap = None
        pump = _CameraPump(p)
        pump.start()
        _patch_capture(monkeypatch, available_devices={0})
        try:
            assert p.poll_camera_scan() == 0, "扫描应接入 #0（泵存活时经互斥锁）"
            frame = self._wait_frame(p)
            assert frame is not None, "接入后泵应自动恢复供给"
        finally:
            pump.shutdown()

    def test_capture_thread_config_gate(self, monkeypatch):
        """config 开关：capture_thread=false 时不再启用泵路径。"""
        p = _make_pipeline(monkeypatch, {"device_id": 0, "capture_thread": False})
        assert p._capture_thread_enabled is False, "配置应关闭帧泵"
        p2 = _make_pipeline(monkeypatch, {"device_id": 0})
        assert p2._capture_thread_enabled is True, "默认开启"

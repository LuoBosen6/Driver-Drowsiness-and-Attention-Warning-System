"""异步模型加载/热切换的并发保护测试（2026-09-28 新增）。

背景（本次修的缺陷）：start() 的后台加载与 hot_swap_models 各自起线程
直接改 detector session，无锁、无版本校验——启动预热中点「选择模型」切换，
两条线程竞争 detector；若首次加载后完成，它会**盖掉用户切换的模型**并置位
ready，出现「界面显示 A、实际跑 B」（答辩演示不可接受）。

修法：任务代数（generation）+ 串行锁（详见 pipeline._run_model_task 的
说明）。本文件锁定的契约：

1. enable_detection 受 models_ready 门控，未就绪拒绝进入检测模式；
2. 预热中发起热切换 → 过时的首次加载**不得** warmup / 置位 ready /
   污染 startup_error；最终 detector 里是**热切换**的模型；
3. 连续多次切换，最终生效的必是**最后一次**请求；
4. 切换失败 → 不置位 ready、startup_error 有值、检测不可启用；
5. wait_models_ready 阻塞等待语义正确（救活此前无人调用的死 API）。

不加载真实 ONNX 模型——detector 的 load/swap/warmup 全部 mock。
线程交错用**事件门控**确定性构造，不依赖 sleep 竞态。
"""
import sys
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import DetectionPipeline

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _make_pipeline() -> DetectionPipeline:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return DetectionPipeline(config)


class _Recorder:
    """记录 detector 调用序列；可选在指定调用处阻塞（构造并发交错）。"""

    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def record(self, name, *args):
        with self._lock:
            self.calls.append((name, *args))

    def names(self):
        with self._lock:
            return [c[0] for c in self.calls]


class TestEnableDetectionGate:
    """enable_detection 的 models_ready 门控。"""

    def test_blocked_before_ready(self):
        p = _make_pipeline()
        p._models_ready.clear()
        assert p.enable_detection() is False, "模型未就绪时不得进入检测模式"

    def test_allowed_after_ready(self):
        p = _make_pipeline()
        p._models_ready.set()
        assert p.enable_detection() is True


class TestWaitModelsReady:
    """wait_models_ready 阻塞语义（此前是无调用者的死 API，此处启用）。"""

    def test_returns_true_once_set(self):
        p = _make_pipeline()
        threading.Timer(0.05, p._models_ready.set).start()
        assert p.wait_models_ready(timeout=2.0) is True

    def test_timeout_returns_false(self):
        p = _make_pipeline()
        assert p.wait_models_ready(timeout=0.05) is False


class TestLoadSupersededBySwap:
    """⭐ 核心并发场景：启动预热未完成时用户切换模型。

    契约：首次加载任务虽已开始，但**不得**覆盖用户切换——最终 detector 收到
    的是 swap_models 调用，warmup 只随 swap 执行一次，ready 由 swap 任务置位。
    （修复前：首次加载后完成会盖掉切换的模型并置位 → 界面与实际不一致。）
    """

    def test_stale_initial_load_never_wins(self, monkeypatch):
        p = _make_pipeline()
        rec = _Recorder()
        entered = threading.Event()   # 首次加载已进入 load_models（已持有锁）
        release = threading.Event()   # 放行首次加载的完成

        def _slow_load():
            entered.set()
            release.wait(2.0)
            rec.record("load")
            return True

        def _swap(a, b):
            rec.record("swap", a, b)
            return True

        def _warmup(n):
            rec.record("warmup")

        monkeypatch.setattr(p.detector, "load_models", _slow_load)
        monkeypatch.setattr(p.detector, "swap_models", _swap)
        monkeypatch.setattr(p.detector, "warmup", _warmup)

        p._start_model_loading()
        assert entered.wait(2.0), "首次加载线程未启动"
        p.hot_swap_models("user_a.onnx", "user_b.onnx")  # 预热中切换
        release.set()                                     # 放行过时的加载

        assert p.wait_models_ready(timeout=5.0), "ready 应由热切换任务置位"
        time.sleep(0.05)  # 等过时加载线程收尾
        assert rec.names() == ["load", "swap", "warmup"], (
            f"调用序列应为 load→swap→warmup（过时的 load 不得再 warmup），"
            f"实得 {rec.calls}"
        )
        assert rec.calls[1][1:] == ("user_a.onnx", "user_b.onnx")
        assert p.startup_error is None

    def test_stale_error_does_not_pollute_new_request(self, monkeypatch):
        """过时任务失败时不得写 startup_error（新请求的状态不被污染）。"""
        p = _make_pipeline()
        entered = threading.Event()
        release = threading.Event()

        def _failing_slow_load():
            entered.set()
            release.wait(2.0)
            return False  # 过时且失败

        monkeypatch.setattr(p.detector, "load_models", _failing_slow_load)
        monkeypatch.setattr(p.detector, "swap_models", lambda a, b: True)
        monkeypatch.setattr(p.detector, "warmup", lambda n: None)

        p._start_model_loading()
        assert entered.wait(2.0)
        p.hot_swap_models("a.onnx", None)
        release.set()
        assert p.wait_models_ready(timeout=5.0)
        time.sleep(0.05)
        assert p.startup_error is None, (
            "过时加载的失败不得污染新请求的 startup_error"
        )


class TestSwapLifecycle:
    """热切换的成功/失败路径。"""

    def test_swap_failure_blocks_detection(self, monkeypatch):
        p = _make_pipeline()
        monkeypatch.setattr(p.detector, "swap_models", lambda a, b: False)

        assert p.hot_swap_models("bad.onnx", None) is True, "请求应被受理"
        deadline = time.time() + 5.0
        while time.time() < deadline and p.startup_error is None:
            time.sleep(0.02)
        assert p.startup_error, "失败应写入 startup_error"
        assert not p.models_ready, "失败不得置位 ready"
        assert p.enable_detection() is False

    def test_rapid_double_swap_latest_wins(self, monkeypatch):
        """连续两次切换：无论线程调度如何，最终生效的必是最后一次。"""
        p = _make_pipeline()
        rec = _Recorder()
        monkeypatch.setattr(
            p.detector, "swap_models",
            lambda a, b: rec.record("swap", a, b) or True)
        monkeypatch.setattr(p.detector, "warmup", lambda n: None)

        p.hot_swap_models("first.onnx", None)
        p.hot_swap_models("second.onnx", None)
        assert p.wait_models_ready(timeout=5.0)
        time.sleep(0.05)
        swaps = [c for c in rec.calls]
        assert swaps[-1][1:] == ("second.onnx", None), (
            f"最终生效的必须是最后一次请求，实得 {swaps}"
        )

"""日志传播回归测试（2026-09-18 修复：handler 挂根 logger）。

健康度报告 2026-08-04 §1.8：handler 原挂在命名 logger "fatigue_detection" 上，
pipeline/gui 的 get_logger(__name__)（"src.pipeline"/"src.gui"）不是其子级，
记录传播到根后无 handler 可用——关键流程日志丢失。修复后 handler 挂根，
任意项目 logger 经传播统一落盘。
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.logging_setup import setup_logging, get_logger


class TestLogPropagation:
    """handler 在根 logger 上；src.* 的记录能落盘。"""

    @staticmethod
    def _cleanup(before: list) -> None:
        """移除本测试添加的根 handler，避免污染其他测试的日志捕获。"""
        root = logging.getLogger()
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)

    def test_handlers_attached_to_root(self, tmp_path):
        """setup_logging 后根 logger 持有 handler（而非命名 logger）。"""
        root = logging.getLogger()
        before = list(root.handlers)
        setup_logging(log_dir=tmp_path, console=False)
        try:
            assert len(root.handlers) > len(before), (
                "handler 应挂在根 logger 上（修复前根上没有任何 handler）"
            )
        finally:
            self._cleanup(before)

    def test_pipeline_logger_records_reach_file(self, tmp_path):
        """get_logger("src.pipeline") 的记录经传播写入 detection.log。"""
        root = logging.getLogger()
        before = list(root.handlers)
        setup_logging(log_dir=tmp_path, console=False)
        try:
            get_logger("src.pipeline").info("PROPAGATION_PROBE_20260918")
            for h in root.handlers:
                h.flush()
            content = (tmp_path / "detection.log").read_text(encoding="utf-8")
            assert "PROPAGATION_PROBE_20260918" in content, (
                "src.pipeline 的日志应经根 handler 落盘（修复前该记录丢失）"
            )
        finally:
            self._cleanup(before)

    def test_no_duplicate_handlers_on_repeated_setup(self, tmp_path):
        """重复调用 setup_logging 不重复添加 handler。"""
        root = logging.getLogger()
        before = list(root.handlers)
        setup_logging(log_dir=tmp_path, console=False)
        try:
            n = len(root.handlers)
            setup_logging(log_dir=tmp_path, console=False)
            assert len(root.handlers) == n, "重复配置不应叠加 handler"
        finally:
            self._cleanup(before)

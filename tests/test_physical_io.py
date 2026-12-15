"""物理 IO 单元测试：active_low 低电平反转 + 等级命令映射（2026-09-18）。

不依赖真实串口/继电器（FakeSerial 记录写入字节）；
实际接线为低电平触发时还需 scripts/hardware_check.py 实机复验。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.physical_io import PhysLevel, PhysicalIOController


class FakeSerial:
    """记录写入字节的假串口。"""

    def __init__(self):
        self.is_open = True
        self.written = []

    def write(self, data):
        self.written.append(bytes(data))

    def close(self):
        self.is_open = False


def _make_controller(active_low: bool):
    controller = PhysicalIOController({
        "physical_io": {
            "enabled": True, "port": "COM_TEST", "baudrate": 9600,
            "active_low": active_low,
            "led_mapping": {"WARNING": "yellow", "DANGER": "yellow_red",
                            "CRITICAL": "red_flash"},
        }
    })
    controller._serial = FakeSerial()
    return controller


class TestActiveLowInversion:
    """active_low=True 时命令字节按 3 通道掩码 0x07 按位反转。"""

    def test_high_level_commands_unmodified(self):
        """active_low=False（默认）：命令原样发送，行为与历史版本一致。"""
        c = _make_controller(active_low=False)
        c.set_level(PhysLevel.WARNING)
        assert c._serial.written[-1] == b"\x01"

    def test_low_level_commands_inverted(self):
        """active_low=True：WARNING 0x01 → 0x06（~0x01 & 0x07）。"""
        c = _make_controller(active_low=True)
        c.set_level(PhysLevel.WARNING)
        assert c._serial.written[-1] == b"\x06"

    def test_all_levels_inverted(self):
        """三等级 + 复位全部反转：00→07 / 01→06 / 03→04 / 06→01。"""
        c = _make_controller(active_low=True)
        expected = {
            PhysLevel.WARNING: b"\x06",
            PhysLevel.DANGER: b"\x04",
            PhysLevel.CRITICAL: b"\x01",
            PhysLevel.NONE: b"\x07",
        }
        for level, want in expected.items():
            c.set_level(level)
            assert c._serial.written[-1] == want, (
                f"{level}: 期望 {want.hex()}，实得 {c._serial.written[-1].hex()}"
            )

    def test_same_level_not_resent(self):
        """等级不变不重复发送（去抖）。"""
        c = _make_controller(active_low=False)
        c.set_level(PhysLevel.WARNING)
        n = len(c._serial.written)
        c.set_level(PhysLevel.WARNING)
        assert len(c._serial.written) == n

    def test_disabled_sends_nothing(self):
        """enabled=False：不发送任何字节。"""
        c = PhysicalIOController({"physical_io": {"enabled": False}})
        c._serial = FakeSerial()
        c.set_level(PhysLevel.CRITICAL)
        assert c._serial.written == []

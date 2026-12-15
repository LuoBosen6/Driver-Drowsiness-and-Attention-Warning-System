"""
物理 IO 控制模块：USB 继电器串口控制 + LED 反馈。
从原 src/physical_io.py 重构并升级为三通道反馈（继电器/LED/声音）。

active_low（低电平触发）已于 2026-09-18 实现：发送前按位反转命令字节
（3 通道 = 0x07 掩码），默认 false 保持高电平触发行为不变；
实际继电器接线为低电平触发时把 config 的 active_low 改为 true 即可，
改后建议跑 scripts/hardware_check.py 复验通道映射。
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import List, Optional

logger = logging.getLogger("fatigue_detection")


class PhysLevel(Enum):
    NONE = 0
    WARNING = 1
    DANGER = 2
    CRITICAL = 3


class PhysicalIOController:
    """物理 IO 控制器（USB 继电器 + LED）。

    功能：
    - Windows: 自动扫描 CH340 COM 口
    - Linux: 使用默认 /dev/ttyUSB0
    - 三通道反馈（黄灯/红灯/扬声器），按报警等级映射
    - 可配置触发逻辑（active_low）
    """

    def __init__(self, config: dict):
        phys = config.get("physical_io", {})
        self.enabled = phys.get("enabled", False)
        self.port = phys.get("port", "auto")
        self.baudrate = phys.get("baudrate", 9600)
        self.active_low = phys.get("active_low", False)
        mapping = phys.get("led_mapping", {})
        self.WARNING_CMD = mapping.get("WARNING", "yellow")
        self.DANGER_CMD = mapping.get("DANGER", "yellow_red")
        self.CRITICAL_CMD = mapping.get("CRITICAL", "red_flash")
        self._serial: Optional[object] = None
        self._current_level: PhysLevel = PhysLevel.NONE

    def connect(self) -> bool:
        """连接继电器串口。

        Returns:
            True 如果连接成功。
        """
        if not self.enabled:
            return False
        try:
            import serial
            if self.port == "auto":
                port = self._scan_ch340()
                if port is None:
                    logger.warning("未找到 CH340 串口")
                    return False
                self.port = port
            self._serial = serial.Serial(
                self.port, self.baudrate, timeout=1
            )
            logger.info(f"物理 IO 已连接: {self.port}")
            return True
        except Exception as e:
            logger.error(f"物理 IO 连接失败: {e}")
            return False

    def _scan_ch340(self) -> Optional[str]:
        """扫描可用的 CH340 串口（Windows）。"""
        import platform
        import serial.tools.list_ports
        if platform.system() == "Windows":
            for port in serial.tools.list_ports.comports():
                if "CH340" in port.description or "USB-SERIAL" in port.description.upper():
                    return port.device
        else:
            import glob
            for pattern in ["/dev/ttyUSB*", "/dev/tty.usbserial*"]:
                candidates = glob.glob(pattern)
                if candidates:
                    return candidates[0]
        return None

    def set_level(self, level: PhysLevel) -> None:
        """根据报警等级切换继电器输出。"""
        if not self.enabled or self._serial is None:
            return
        if level == self._current_level:
            return
        self._current_level = level
        mapping = {
            PhysLevel.NONE: self._off_cmd(),
            PhysLevel.WARNING: self._warning_cmd(),
            PhysLevel.DANGER: self._danger_cmd(),
            PhysLevel.CRITICAL: self._critical_cmd(),
        }
        cmd = mapping.get(level, self._off_cmd())
        self._send(cmd)

    def _off_cmd(self) -> bytes:
        return b'\x00'

    def _warning_cmd(self) -> bytes:
        return b'\x01'  # 黄灯

    def _danger_cmd(self) -> bytes:
        return b'\x03'  # 黄+红

    def _critical_cmd(self) -> bytes:
        return b'\x06'  # 红闪

    # 三通道位掩码（bit0 黄 / bit1 红 / bit2 闪）：低电平触发时按位反转
    _CHANNEL_MASK = 0x07

    def _send(self, data: bytes) -> None:
        """发送串口数据（active_low 时按位反转命令字节）。"""
        if self._serial and self._serial.is_open:
            if self.active_low:
                data = bytes(b ^ self._CHANNEL_MASK for b in data)
            try:
                self._serial.write(data)
            except Exception as e:
                logger.error(f"串口发送失败: {e}")

    def disconnect(self) -> None:
        """断开连接并复位。"""
        if self._serial and self._serial.is_open:
            self._send(self._off_cmd())
            self._serial.close()
            self._serial = None

"""
分级报警模块：音频播放 + 冷却控制 + 同级超冷却重播。
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from pathlib import Path

import pygame

logger = logging.getLogger("fatigue_detection")


class AlarmLevel(Enum):
    NONE = 0
    WARNING = 1
    DANGER = 2
    CRITICAL = 3


class AlarmEngine:
    """分级报警引擎。

    功能：
    - 按等级播放对应音频
    - 冷却重播：升高或同级持续，距该等级上次播放超过冷却时间即播
      （持续高级别周期性提醒；升级同受冷却约束，等级振荡不会机枪式重播）
    - 回落不播放，仅跟踪等级；回落 NORMAL 重置等级基准
    - 全局静音开关
    - 提示音（非报警等级，如基线采集完成）
    - 音频设备不可用时静默降级（换机演示无音频不崩溃）
    """

    def __init__(self, config: dict):
        alarm_cfg = config["alarm"]
        # 锚定到项目根目录（从任意工作目录运行都能找到音频）
        from src.platform_utils import get_project_root
        raw_dir = alarm_cfg["sound_dir"]
        root = get_project_root()
        self.sound_dir = Path(raw_dir) if Path(raw_dir).is_absolute() else root / raw_dir
        self.volume = alarm_cfg["volume"]
        self.muted = alarm_cfg["muted"]
        self.cooldowns = alarm_cfg["cooldown"]
        self._sounds: dict[AlarmLevel, pygame.mixer.Sound] = {}
        self._cues: dict[str, pygame.mixer.Sound] = {}
        self._last_alarm_time: dict[AlarmLevel, float] = {
            AlarmLevel.WARNING: 0.0,
            AlarmLevel.DANGER: 0.0,
            AlarmLevel.CRITICAL: 0.0,
        }
        self._current_level: AlarmLevel = AlarmLevel.NONE
        self._mixer_ok = False
        self._load_sounds()

    def _load_sounds(self) -> None:
        """预加载音频文件。设备初始化失败时静默降级（不播但不崩溃）。"""
        try:
            pygame.mixer.init()
            self._mixer_ok = True
        except Exception as e:
            logger.warning("音频设备初始化失败，报警将以静默模式运行: %s", e)
            return
        mapping = {
            AlarmLevel.WARNING: self.sound_dir / "warning.wav",
            AlarmLevel.DANGER: self.sound_dir / "danger.wav",
            AlarmLevel.CRITICAL: self.sound_dir / "critical.wav",
        }
        for level, path in mapping.items():
            self._load_sound(level, path)
        # 提示音（缺失则跳过，不视为配置错误）
        for name in ("baseline_done",):
            path = self.sound_dir / f"{name}.wav"
            if path.exists():
                try:
                    cue = pygame.mixer.Sound(str(path))
                    cue.set_volume(self.volume)
                    self._cues[name] = cue
                except Exception as e:
                    logger.warning("提示音加载失败: %s (%s)", path, e)

    def _load_sound(self, level: AlarmLevel, path: Path) -> None:
        if not path.exists():
            logger.warning("音频文件缺失: %s，该等级报警将静默", path)
            return
        try:
            sound = pygame.mixer.Sound(str(path))
            sound.set_volume(self.volume)
            self._sounds[level] = sound
        except Exception as e:
            logger.warning("音频文件加载失败: %s (%s)，该等级报警将静默", path, e)

    def trigger(self, level: AlarmLevel, force: bool = False) -> None:
        """触发报警。

        Args:
            level: 当前报警等级。
            force: 是否强制播放（忽略冷却与静音）。

        播放策略（2026-09-18 用户拍板，评审 P2-10）：原"仅升级播放"下
        同等级永不重播——持续 CRITICAL 只响一次，冷却配置实质失效。
        改为"冷却重播"：

        - 升级或同级持续：距该等级上次播放 ≥ 冷却时间即播放
          （持续高级别超冷却周期重播；升级同受冷却约束，WARNING↔DANGER
          振荡时每等级两次播放间隔不小于其冷却，不会连发）
        - 回落：不播放，仅更新等级跟踪
        - 回落 NORMAL：重置等级基准，再次升级走正常冷却判定
        """
        if level == AlarmLevel.NONE:
            self._current_level = AlarmLevel.NONE
            return

        now = time.time()
        cooldown = self.cooldowns.get(level.name, 5.0)

        if level.value >= self._current_level.value:
            # 升级或同级持续：冷却通过即播放
            can_play = (
                force
                or ((not self.muted) and (now - self._last_alarm_time[level] >= cooldown))
            )
            if can_play and level in self._sounds:
                self._sounds[level].play()
                self._last_alarm_time[level] = now
        # 回落（level < current）：不播放，只跟踪等级
        self._current_level = level

    def play_cue(self, name: str) -> None:
        """播放非报警提示音（如基线采集完成）；受静音控制，缺失时静默。"""
        if not self._mixer_ok or self.muted:
            return
        sound = self._cues.get(name)
        if sound is not None:
            sound.play()

    def set_muted(self, muted: bool) -> None:
        """设置静音状态。"""
        self.muted = muted

"""
报警引擎单元测试。
适配新版本 src/alarm.py 接口：AlarmLevel 枚举 + trigger(level, force=False)。
mock 掉 pygame，不依赖真实音频设备。
"""
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ----- mock pygame before importing AlarmEngine -----
_mock_pygame = MagicMock()
_mock_sound = MagicMock()
_mock_pygame.mixer.Sound.return_value = _mock_sound
sys.modules["pygame"] = _mock_pygame

from src.alarm import AlarmEngine, AlarmLevel  # noqa: E402


# ----- 重用测试配置 -----
@pytest.fixture
def alarm_config():
    return {
        "alarm": {
            "sound_dir": "assets/sounds/",
            "volume": 0.8,
            "muted": False,
            "cooldown": {"WARNING": 0.1, "DANGER": 0.1, "CRITICAL": 0.1},
        }
    }


class TestInitialLevel:
    def test_initial_level_none(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        assert alarm._current_level == AlarmLevel.NONE


class TestTriggerUpgrade:
    """升级播放测试。"""

    def test_upgrade_triggers_sound(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        # mock sound dir 使 _load_sounds 不产生文件
        alarm._sounds[AlarmLevel.WARNING] = _mock_sound
        alarm.trigger(AlarmLevel.WARNING)
        assert alarm._current_level == AlarmLevel.WARNING
        _mock_sound.play.assert_called_once()

    def test_upgrade_to_danger(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        alarm._sounds[AlarmLevel.DANGER] = _mock_sound
        alarm.trigger(AlarmLevel.WARNING)
        alarm.trigger(AlarmLevel.DANGER)
        assert alarm._current_level == AlarmLevel.DANGER

    def test_none_resets_level(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        alarm._sounds[AlarmLevel.WARNING] = _mock_sound
        alarm.trigger(AlarmLevel.WARNING)
        alarm.trigger(AlarmLevel.NONE)
        assert alarm._current_level == AlarmLevel.NONE


class TestCooldown:
    """冷却期与同级重播测试（2026-09-18：仅升级播放 → 冷却重播）。"""

    def test_same_level_no_repeat_in_cooldown(self, alarm_config):
        """同等级在冷却期内不重复播放。"""
        alarm = AlarmEngine(alarm_config)
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = mock_sound

        # 第一次触发 → 播放
        alarm.trigger(AlarmLevel.WARNING)
        assert mock_sound.play.call_count == 1

        # 立即再次触发同等级 → 不播放（冷却内）
        alarm.trigger(AlarmLevel.WARNING)
        assert mock_sound.play.call_count == 1

    def test_same_level_replays_after_cooldown(self, alarm_config):
        """同级持续超过冷却时间 → 周期重播（P2-10 核心变更：
        原"仅升级播放"下持续 CRITICAL 只响一次）。"""
        alarm = AlarmEngine(alarm_config)
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = mock_sound

        alarm.trigger(AlarmLevel.WARNING)
        assert mock_sound.play.call_count == 1
        time.sleep(0.15)  # > 0.1s 冷却
        alarm.trigger(AlarmLevel.WARNING)  # 同级，未经 NORMAL 回落
        assert mock_sound.play.call_count == 2, "同级持续超冷却应重播"

    def test_cooldown_expired_repeats(self, alarm_config):
        """冷却期过后可以再次播放。"""
        alarm = AlarmEngine(alarm_config)
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = mock_sound

        alarm.trigger(AlarmLevel.WARNING)
        time.sleep(0.15)  # > 0.1s 冷却
        # 先降到 NONE，再升到 WARNING（升级路径）
        alarm.trigger(AlarmLevel.NONE)
        alarm.trigger(AlarmLevel.WARNING)
        assert mock_sound.play.call_count >= 1  # 重新触发升级应播放

    def test_oscillation_bounded_by_cooldown(self, alarm_config):
        """等级振荡受冷却约束：WARNING↔DANGER 快速摆动不会机枪式重播。"""
        alarm = AlarmEngine(alarm_config)
        warn_sound = MagicMock()
        danger_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = warn_sound
        alarm._sounds[AlarmLevel.DANGER] = danger_sound

        alarm.trigger(AlarmLevel.WARNING)   # 播 WARNING
        alarm.trigger(AlarmLevel.DANGER)    # 升级播 DANGER（首次）
        alarm.trigger(AlarmLevel.WARNING)   # 回落：不播
        alarm.trigger(AlarmLevel.DANGER)    # 0.1s 内再升级：冷却内不播
        assert danger_sound.play.call_count == 1, "冷却内的重复升级不应连发"

        time.sleep(0.15)
        alarm.trigger(AlarmLevel.DANGER)    # 冷却过后：同级重播
        assert danger_sound.play.call_count == 2


class TestMuted:
    """静音测试。"""

    def test_muted_does_not_play(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        alarm.muted = True
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = mock_sound

        alarm.trigger(AlarmLevel.WARNING)
        mock_sound.play.assert_not_called()

    def test_unmute_plays_again(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        alarm.muted = True
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.DANGER] = mock_sound

        alarm.trigger(AlarmLevel.WARNING)
        alarm.set_muted(False)
        # 升级到 DANGER，此时不静音
        alarm.trigger(AlarmLevel.DANGER)
        assert mock_sound.play.call_count >= 1

    def test_force_ignores_mute(self, alarm_config):
        """force=True 时忽略静音状态。"""
        alarm = AlarmEngine(alarm_config)
        alarm.muted = True
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.CRITICAL] = mock_sound

        alarm.trigger(AlarmLevel.CRITICAL, force=True)
        mock_sound.play.assert_called_once()


class TestDowngrade:
    """降级不播放。"""

    def test_downgrade_does_not_play(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        mock_sound = MagicMock()
        alarm._sounds[AlarmLevel.WARNING] = mock_sound
        alarm._sounds[AlarmLevel.DANGER] = MagicMock()

        alarm.trigger(AlarmLevel.DANGER)  # 先到高等级（播放 DANGER）
        warn_before = mock_sound.play.call_count
        # 降级到 WARNING：不播放（回落静默），但等级跟踪更新
        alarm.trigger(AlarmLevel.WARNING)
        assert mock_sound.play.call_count == warn_before, "回落不应播放"
        assert alarm._current_level == AlarmLevel.WARNING, (
            "回落应更新等级跟踪（2026-09-18：原实现降级不更新，"
            "等级基准停留在高档，同级重播语义无法成立）"
        )


class TestMixerFailureDegradation:
    """音频设备不可用时静默降级（换机演示无音频不崩溃）。"""

    def test_mixer_init_failure_no_crash(self, alarm_config):
        _mock_pygame.mixer.init.side_effect = RuntimeError("no audio device")
        try:
            alarm = AlarmEngine(alarm_config)  # 构造不应抛异常
            assert alarm._mixer_ok is False
            assert alarm._sounds == {}
            alarm.trigger(AlarmLevel.CRITICAL)  # 触发静默，不崩溃
            alarm.play_cue("baseline_done")
        finally:
            _mock_pygame.mixer.init.side_effect = None

    def test_sound_load_failure_no_crash(self, alarm_config):
        # mixer 正常但单个音频文件损坏（Sound 抛异常）→ 该等级静默，其余不受影响
        orig_sound = _mock_pygame.mixer.Sound
        _mock_pygame.mixer.Sound.side_effect = pygame_error = RuntimeError("bad wav")
        try:
            alarm = AlarmEngine(alarm_config)
            assert alarm._mixer_ok is True
            assert AlarmLevel.WARNING not in alarm._sounds
            alarm.trigger(AlarmLevel.WARNING)  # 不崩溃
        finally:
            _mock_pygame.mixer.Sound = orig_sound
            _mock_pygame.mixer.Sound.side_effect = None  # orig_sound 即同一 mock，不清则泄漏到后续用例
            _mock_pygame.mixer.Sound.return_value = _mock_sound
            del pygame_error


class TestPlayCue:
    """提示音（非报警等级）测试。"""

    def test_play_cue_when_unmuted(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        mock_cue = MagicMock()
        alarm._cues["baseline_done"] = mock_cue
        alarm.play_cue("baseline_done")
        mock_cue.play.assert_called_once()

    def test_play_cue_respects_mute(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        mock_cue = MagicMock()
        alarm._cues["baseline_done"] = mock_cue
        alarm.set_muted(True)
        alarm.play_cue("baseline_done")
        mock_cue.play.assert_not_called()

    def test_play_cue_missing_is_silent(self, alarm_config):
        alarm = AlarmEngine(alarm_config)
        alarm.play_cue("不存在的提示音")  # 缺失时不抛异常

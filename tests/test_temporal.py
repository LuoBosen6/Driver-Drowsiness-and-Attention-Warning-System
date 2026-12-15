"""
时序推理引擎单元测试。
适配新版本 src/temporal_engine.py 接口：
  update(is_eye_closed, is_mouth_open, is_phone, is_cigarette, timestamp, fps) → DriverState
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.temporal_engine import (
    DriverState,
    TemporalConfig,
    TemporalReasoningEngine,
)


def _make_config() -> TemporalConfig:
    """生成测试用 TemporalConfig。"""
    return TemporalConfig(
        fast_window_frames=30,
        mid_window_frames=300,
        slow_window_frames=150,
        fast_confidence_threshold=0.35,
        behavior_confidence_threshold=0.35,
        perclos_min_consecutive_frames=15,
        perclos_warn_threshold=0.25,
        perclos_danger_threshold=0.35,
        perclos_critical_threshold=0.50,
        blink_rate_low_threshold=8.0,
        behavior_duration_sec=5.0,
    )


class TestInitialState:
    """初始状态测试。"""

    def test_initial_state_normal(self):
        engine = TemporalReasoningEngine(_make_config())
        assert engine.state == DriverState.NORMAL
        assert engine.perclos == 0.0
        assert engine.blink_rate == 0.0

    def test_initial_consecutive_closed_zero(self):
        engine = TemporalReasoningEngine(_make_config())
        assert engine.consecutive_closed == 0


class TestNormalDriving:
    """正常驾驶不触发报警。"""

    def test_all_open_eyes_stay_normal(self):
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        for i in range(200):
            state = engine.update(
                is_eye_closed=False,
                is_mouth_open=False,
                is_phone=False,
                is_cigarette=False,
                timestamp=t0 + i * 0.033,
                fps=30.0,
            )
        assert state == DriverState.NORMAL

    def test_perclos_zero_with_open_eyes(self):
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        for i in range(150):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        assert engine.perclos == 0.0


class TestPerclosWarning:
    """PERCLOS 超 warn 阈值 → WARNING。"""

    def test_perclos_exceeds_warn_threshold(self):
        """足够多连续闭眼帧使 PERCLOS > 0.25。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        # 前 130 帧睁眼，后 20 帧连续闭眼（大于 min_consecutive=15）
        for i in range(150):
            is_closed = i >= 130
            engine.update(
                is_eye_closed=is_closed, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        # 20/150 ≈ 0.133，还不够。再喂 30 帧闭眼
        for i in range(30):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + (150 + i) * 0.033, fps=30.0,
            )
        # 现在约 (20+30)/150 = 0.333 > 0.25
        assert engine.perclos > 0.25, f"PERCLOS={engine.perclos:.3f}"


class TestConsecutiveClosedFrames:
    """连续闭眼帧计数。"""

    def test_consecutive_closed_increments(self):
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        assert engine.consecutive_closed == 0
        # 连续喂 5 帧闭眼
        for i in range(5):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        assert engine.consecutive_closed == 5

    def test_consecutive_resets_on_open(self):
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        for i in range(5):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        # 喂一帧睁眼
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.2, fps=30.0,
        )
        assert engine.consecutive_closed == 0

    def test_perclos_positive_after_many_closed(self):
        """连续闭眼超过 min_consecutive_frames → PERCLOS > 0。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        for i in range(20):  # 20 > min_consecutive_frames=15
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        assert engine.perclos > 0, f"PERCLOS={engine.perclos:.3f}"


class TestBehaviorDuration:
    """行为持续时间 → DANGER。"""

    def test_phone_over_duration_triggers_danger(self):
        """is_phone=True 超过 behavior_duration_sec=5s → DANGER。"""
        config = TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=150,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=15,
            perclos_warn_threshold=0.25, perclos_danger_threshold=0.35,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=5.0,
        )
        engine = TemporalReasoningEngine(config)
        t0 = time.time()
        for i in range(200):  # 200 * 0.033 ≈ 6.6s > 5s
            state = engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=True, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        assert state == DriverState.DANGER, f"Expected DANGER, got {state}"

    def test_cigarette_over_duration_triggers_danger(self):
        """is_cigarette=True 超过 5s → DANGER。"""
        config = TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=150,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=15,
            perclos_warn_threshold=0.25, perclos_danger_threshold=0.35,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=3.0,  # 缩短以加速测试
        )
        engine = TemporalReasoningEngine(config)
        t0 = time.time()
        for i in range(120):  # 120 * 0.033 ≈ 4s > 3s
            state = engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=True,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        assert state == DriverState.DANGER, f"Expected DANGER, got {state}"


class TestBlinkRate:
    """眨眼率测试（满窗密度估计，2026-09-18 重做）。"""

    @staticmethod
    def _blink(engine, t, closed_frames=3):
        """在时刻 t 触发一次眨眼（闭 3 帧 + 睁 1 帧）。"""
        for j in range(closed_frames):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t + j * 0.033, fps=30.0,
            )
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t + closed_frames * 0.033, fps=30.0,
        )

    def test_blink_rate_positive_after_blinks(self):
        """满窗（60s）内的眨眼被计数，blink_rate > 0。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 每 5 秒眨一次（12 次/分钟），覆盖 65 秒 > 60s 满窗
        for k in range(13):
            self._blink(engine, t0 + k * 5.0)
        # 最后一眨在 t0+60，窗口 [t0+5, t0+65] 内 12 次事件 → 12 次/分钟
        assert engine.blink_rate == pytest.approx(12.0, abs=0.5), (
            f"满窗密度应 ≈12 次/分钟，实得 {engine.blink_rate:.1f}"
        )

    def test_rate_not_published_before_full_window(self):
        """未满 60s：blink_rate 保持 0.0（无证据），低眨眼率规则不参与判定。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 正常眨眼（每 4s 一次）但仅观测 45s < 60s 窗口
        for k in range(12):
            self._blink(engine, t0 + k * 4.0)
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 45.0, fps=30.0,
        )
        assert engine.blink_rate == 0.0, "未满窗不应发布眨眼率"
        assert engine.state == DriverState.NORMAL, (
            "证据不足时'低眨眼率'WARNING 不应触发（旧实现可从两个相隔 8s 的"
            "事件算出 7.5 次/分钟并误报）"
        )

    def test_low_rate_alone_does_not_warn(self):
        """低眨眼率单独不报警（2026-09-18 用户实测修复）。

        屏幕作业时正常眨眼率即 5~7 次/分钟（低于阈值 8.0 属常态），
        单靠阈值必然误报；需与闭眼证据同向（见下一条用例）。
        """
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 65 秒内眨 6 次（≈6 次/分钟，屏幕作业常态），PERCLOS 保持 0
        for k in range(7):
            self._blink(engine, t0 + k * 10.0)
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 66.0, fps=30.0,
        )
        assert engine._blink_rate_valid, "66s 观测应已满窗"
        assert engine.blink_rate < 8.0
        assert state == DriverState.NORMAL, (
            f"低眨眼率单独不应报警（实得 {state}，rate={engine.blink_rate:.1f}）"
        )

    def test_low_rate_with_eye_closure_warns(self):
        """低眨眼率 + PERCLOS 已有闭眼苗头（≥ 半数门槛）→ WARNING。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 先眨 3 次（低眨眼率证据），再注入一段 0.6s 闭眼（≥15 帧 → 计入 PERCLOS）
        for k in range(3):
            self._blink(engine, t0 + k * 12.0)
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 40.0, fps=30.0,
        )
        # 注入闭眼段：20 帧连续闭眼（≥ eff(15)=15 帧 → 有效闭合段）
        for i in range(20):
            state = engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 40.0 + i / 30.0, fps=30.0,
            )
        assert engine.perclos >= 0.125, f"应有闭眼苗头，实得 perclos={engine.perclos:.3f}"
        # 满窗（>60s）后判定
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 70.0, fps=30.0,
        )
        assert engine._blink_rate_valid
        assert state in (DriverState.WARNING, DriverState.DANGER,
                         DriverState.CRITICAL), (
            f"低眨眼率 + 闭眼苗头应触发预警，实得 {state}"
        )

    def test_normal_rate_no_warning_after_full_window(self):
        """满窗后正常眨眼率（12 次/分钟 ≥ 8）→ 不触发低眨眼率 WARNING。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        for k in range(13):
            self._blink(engine, t0 + k * 5.0)
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 65.0, fps=30.0,
        )
        assert engine.blink_rate >= 8.0
        assert state == DriverState.NORMAL, (
            f"正常眨眼率不应触发 WARNING，实得 {state}（rate={engine.blink_rate:.1f}）"
        )

    def test_zero_detected_blinks_does_not_warn(self):
        """满窗但 0 个眨眼事件 → 不报警（无法区分"没眨眼"与"没检出"）。

        2026-09-18 用户实测修复：重做时误删了旧的 `0 < blink_rate` 守卫，
        使"持续睁眼 180s"（或眨眼未被 R1/R3 检出）被判低眨眼率并永久 WARNING。
        """
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        state = DriverState.NORMAL
        for i in range(70):
            state = engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 1.0, fps=30.0,
            )
        assert engine._blink_rate_valid and engine.blink_rate == 0.0
        assert state == DriverState.NORMAL, (
            "0 个眨眼事件属「证据不足」，不得判低眨眼率"
        )

    def test_long_gap_restarts_observation(self):
        """长间隙（>窗口，如暂停后恢复）重置观测：不拿暂停前的旧证据报警。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 正常眨眼满窗
        for k in range(13):
            self._blink(engine, t0 + k * 5.0)
        assert engine._blink_rate_valid
        # 暂停 120s 后恢复（时间戳跳变 > 60s 窗口）
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 185.0, fps=30.0,
        )
        assert not engine._blink_rate_valid, "长间隙后应重新开始观测"
        assert engine.blink_rate == 0.0
        assert state == DriverState.NORMAL, (
            "恢复瞬间不应以被暂停时间稀释的密度触发低眨眼率 WARNING"
        )


class TestStateTransition:
    """状态迁移测试。"""

    def test_upgrade_is_immediate(self):
        """升级应立即生效：NORMAL → WARNING 一帧完成。"""
        config = TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=30,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=3,
            perclos_warn_threshold=0.15, perclos_danger_threshold=0.35,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=0.5,  # 缩短以加速
        )
        engine = TemporalReasoningEngine(config)
        t0 = time.time()
        # 喂 14 帧睁眼 + 6 帧连续闭眼，PERCLOS ≈ 6/20 = 0.30 > warn(0.15) 且 < danger(0.35)
        for i in range(14):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        for i in range(6):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + (14 + i) * 0.033, fps=30.0,
            )
        # MANUAL: 注入 _state_duration 模拟已持续 NORMAL 状态，但升级应立即生效
        engine._state_duration = 2.5
        state = engine.update(
            is_eye_closed=True, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 3.0, fps=30.0,
        )
        assert state == DriverState.WARNING, f"Expected WARNING, got {state}"

    def test_downgrade_needs_delay(self):
        """降级需持续 2 秒 NORMAL 条件。"""
        config = TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=30,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=3,
            perclos_warn_threshold=0.15, perclos_danger_threshold=0.35,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=5.0,
        )
        engine = TemporalReasoningEngine(config)
        # 先让状态进 WARNING：14 帧睁眼 + 6 帧连续闭眼，PERCLOS ≈ 0.30 > warn(0.15)
        t0 = time.time()
        for i in range(14):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        for i in range(6):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + (14 + i) * 0.033, fps=30.0,
            )
        engine._state_duration = 2.5
        engine.update(
            is_eye_closed=True, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 3.0, fps=30.0,
        )
        assert engine.state == DriverState.WARNING, f"Expected WARNING, got {engine.state}"

        # 现在让 perclos 降下来，但不满足 2s → 不降级
        # （时间戳须单调递增——生产管线用 time.time()；原测试回灌 t0+1.0
        #   依赖"旧条目跨 2.4s 时间沟仍留在帧数制窗口里"，正是 1-4 修复的缺陷）
        engine._perclos_history.clear()
        for i in range(30):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 3.1 + i * 0.033, fps=30.0,
            )
        # 降级计时自 t0+3.0（首个 NORMAL 条件帧）起算，至 t0+4.07 约 1.1s < 2s
        assert engine.state == DriverState.WARNING, f"Expected WARNING, got {engine.state}"

        # 等待足够时间（>= 2s）
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 5.2, fps=30.0,
        )
        assert engine.state == DriverState.NORMAL, f"Expected NORMAL, got {engine.state}"


class TestReset:
    """reset() 测试。"""

    def test_reset_clears_all_state(self):
        engine = TemporalReasoningEngine(_make_config())
        t0 = time.time()
        for i in range(50):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0,
            )
        engine.reset()
        assert engine.perclos == 0.0
        assert engine.blink_rate == 0.0
        assert engine.state == DriverState.NORMAL
        assert engine.consecutive_closed == 0


class TestLowFpsTimeSemantics:
    """低帧率时间语义（帧数阈值按 fps/30 换算，2026-08-20 实测 4-5fps 暴露）。

    设计目标："连续闭眼 60 帧"语义是 2 秒——30fps 下 60 帧，5fps 下应
    只需 10 帧（2s × 5fps），而非 60 帧（12 秒）。
    """

    def test_consecutive_closed_2s_at_low_fps(self):
        """5fps 下连续闭眼 2 秒（10 帧）触发最高级报警。

        纯闭眼场景下窗口 PERCLOS=1.0 > critical(0.50) → CRITICAL
        （连续闭眼 60 帧规则是混合场景的兜底，纯闭眼下被 PERCLOS 抢先）。
        关键验证点：2 秒即触发（旧帧数制下需要 60 帧 = 12 秒）。
        """
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        state = DriverState.NORMAL
        for i in range(10):  # 10 帧 × 0.2s = 2.0s
            state = engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.2, fps=5.0,
            )
        assert state in (DriverState.DANGER, DriverState.CRITICAL), \
            f"5fps 下闭眼 2 秒应触发 DANGER/CRITICAL，实得 {state}"
        assert engine.consecutive_closed == 10

    def test_consecutive_closed_below_2s_at_low_fps(self):
        """5fps 下闭眼 1.6 秒（8 帧）不触发闭眼 DANGER 规则（换算边界）。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 先睁眼填满 5 秒窗口（25 帧），PERCLOS 基线为 0
        for i in range(25):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.2, fps=5.0,
            )
        state = DriverState.NORMAL
        for i in range(8):  # 8 帧 × 0.2s = 1.6s < 2.0s
            state = engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 5.0 + i * 0.2, fps=5.0,
            )
        # PERCLOS = 8/25 = 0.32 → WARNING；连续闭眼 8 < eff(60)=10 不触发闭眼 DANGER
        assert state == DriverState.WARNING, \
            f"5fps 下闭眼 1.6 秒应为 WARNING，实得 {state}"

    def test_perclos_window_scales_with_fps(self):
        """5fps 下 PERCLOS 窗口为 5 秒（25 帧）：更早的闭眼段应滑出窗口。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 0-2s：闭眼 10 帧（0.5s 段 ×4，min_consecutive 换算为 3 帧@5fps=0.6s？
        # min_consecutive 15帧@30fps=0.5s → 5fps 下 eff=round(15*5/30)=3 帧=0.6s）
        # 构造连续 5 帧（1.0s）闭眼段，满足段过滤
        for i in range(5):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.2, fps=5.0,
            )
        assert engine.perclos > 0, "闭眼段应计入 PERCLOS"
        # 2-12s：睁眼 50 帧，闭眼段滑出 5 秒窗口 → PERCLOS 归零
        for i in range(50):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 1.0 + i * 0.2, fps=5.0,
            )
        assert engine.perclos == 0.0, \
            f"闭眼段应滑出 5 秒窗口，PERCLOS 应为 0，实得 {engine.perclos:.3f}"

    def test_behavior_gap_tolerance_scales(self):
        """5fps 下行为间隙容忍 1 帧（0.2s），间隙 2 帧重置计时。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        # 行为 3 帧（0.6s）
        for i in range(3):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=True, is_cigarette=False,
                timestamp=t0 + i * 0.2, fps=5.0,
            )
        assert engine._phone_start is not None, "行为计时应启动"
        # 1 帧间隙（容忍内，不重置）
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.6 + 0.2, fps=5.0,
        )
        assert engine._phone_start is not None, "1 帧间隙应在容忍内"
        # 再 1 帧间隙（连续 2 帧 = 超容忍，重置）
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.6 + 0.4, fps=5.0,
        )
        assert engine._phone_start is None, "连续 2 帧间隙应重置行为计时"


class TestCigaretteInstantAlarm:
    """香烟"出现即报"模式（cigarette_duration_sec=0，2026-08-26 需求）。

    phone 保持 5 秒持续判定不变；cigarette 检出即触发 DANGER。
    """

    @staticmethod
    def _make_instant_config() -> TemporalConfig:
        return TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=150,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=15,
            perclos_warn_threshold=0.25, perclos_danger_threshold=0.35,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=5.0,
            cigarette_duration_sec=0.0,   # 出现即报
        )

    def test_cigarette_instant_triggers_danger(self):
        """cigarette 出现 1 帧即 DANGER（不等 5 秒）。"""
        engine = TemporalReasoningEngine(self._make_instant_config())
        t0 = 1000.0
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=True,
            timestamp=t0, fps=30.0,
        )
        assert state == DriverState.DANGER, \
            f"出现即报模式下香烟 1 帧应立即 DANGER，实得 {state}"

    def test_phone_still_needs_duration(self):
        """phone 仍需持续 5 秒：1 帧不触发。"""
        engine = TemporalReasoningEngine(self._make_instant_config())
        t0 = 1000.0
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=True, is_cigarette=False,
            timestamp=t0, fps=30.0,
        )
        assert state == DriverState.NORMAL, \
            f"phone 1 帧不应触发（需持续 5 秒），实得 {state}"
        # 持续满 5 秒后触发
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=True, is_cigarette=False,
            timestamp=t0 + 5.1, fps=30.0,
        )
        assert state == DriverState.DANGER

    def test_default_config_cigarette_needs_duration(self):
        """默认（cigarette_duration_sec=None）：cigarette 与 phone 一样需 5 秒。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 1000.0
        state = engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=True,
            timestamp=t0, fps=30.0,
        )
        assert state == DriverState.NORMAL, \
            f"默认模式下香烟 1 帧不应触发，实得 {state}"


class TestIntermediateDegradation:
    """P0-2 回归：中间降级（如 CRITICAL→DANGER / DANGER→WARNING）需 2 秒延迟。"""

    @staticmethod
    def _make_fast_config(behavior_duration_sec: float = 5.0) -> TemporalConfig:
        """生成快速窗口的配置（便于加速测试）。"""
        return TemporalConfig(
            fast_window_frames=30, mid_window_frames=300, slow_window_frames=30,
            fast_confidence_threshold=0.35, behavior_confidence_threshold=0.35,
            perclos_min_consecutive_frames=3,
            perclos_warn_threshold=0.15, perclos_danger_threshold=0.30,
            perclos_critical_threshold=0.50, blink_rate_low_threshold=8.0,
            behavior_duration_sec=behavior_duration_sec,
        )

    def test_critical_to_danger_needs_two_seconds(self):
        """CRITICAL→DANGER 降级需持续 2 秒 DANGER 条件。"""
        config = self._make_fast_config()
        engine = TemporalReasoningEngine(config)
        t0 = 1000.0

        # 1) 手动设为 CRITICAL（模拟已在 CRITICAL 状态）
        engine._current_state = DriverState.CRITICAL
        engine._state_start_time = t0
        engine._state_duration = 3.0

        # 2) 预填充慢窗口：20 帧睁眼 + 10 帧连续闭眼
        #    perclos = 10/30 ≈ 0.333 (DANGER 区间: 0.30~0.50)
        engine._perclos_history.clear()
        for _ in range(20):
            engine._perclos_history.append((1000.0, False))
        for _ in range(10):
            engine._perclos_history.append((1000.0, True))
        # 手动计算 perclos 初始值，让后续 update 维持
        engine._perclos_value = 10.0 / 30.0

        # 3) 第一次 update → 应启动 DANGER 降级跟踪
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.5, fps=30.0,
        )
        assert engine._degrade_target == DriverState.DANGER, (
            f"降级目标应为 DANGER，实得 {engine._degrade_target}"
        )

        # 4) 未满 2 秒 → 状态不变
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 1.5, fps=30.0,
        )
        assert engine.state == DriverState.CRITICAL, (
            f"未满 2s 应保持 CRITICAL，实得 {engine.state}"
        )

        # 5) 超过 2 秒 → 降级为 DANGER
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 3.0, fps=30.0,
        )
        assert engine.state == DriverState.DANGER, (
            f"超过 2s 应降级为 DANGER，实得 {engine.state}"
        )

    def test_danger_to_warning_needs_two_seconds(self):
        """DANGER→WARNING 降级也需 2 秒延迟。"""
        config = self._make_fast_config()
        engine = TemporalReasoningEngine(config)
        t0 = 1000.0

        # 1) 手动设为 DANGER
        engine._current_state = DriverState.DANGER
        engine._state_start_time = t0
        engine._state_duration = 4.0

        # 2) 预填充慢窗口：25 帧睁眼 + 5 帧连续闭眼
        #    perclos = 5/30 ≈ 0.167 > warn(0.15) 且 < danger(0.30) → WARNING 区间
        engine._perclos_history.clear()
        for _ in range(25):
            engine._perclos_history.append((1000.0, False))
        for _ in range(5):
            engine._perclos_history.append((1000.0, True))
        engine._perclos_value = 5.0 / 30.0

        # 3) 第一次 update → 应启动 WARNING 降级跟踪
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.5, fps=30.0,
        )
        assert engine._degrade_target == DriverState.WARNING, (
            f"降级目标应为 WARNING，实得 {engine._degrade_target}"
        )

        # 4) 未满 2 秒 → 状态不变
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 1.5, fps=30.0,
        )
        assert engine.state == DriverState.DANGER, (
            f"未满 2s 应保持 DANGER，实得 {engine.state}"
        )

        # 5) 超过 2 秒 → 降级为 WARNING
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 3.0, fps=30.0,
        )
        assert engine.state == DriverState.WARNING, (
            f"超过 2s 应降级为 WARNING，实得 {engine.state}"
        )

    def test_upgrade_cancels_pending_degradation(self):
        """条件回升（升级）时，挂起的降级应被取消。"""
        config = self._make_fast_config()
        engine = TemporalReasoningEngine(config)
        t0 = 1000.0

        # 1) 手动设为 CRITICAL
        engine._current_state = DriverState.CRITICAL
        engine._state_start_time = t0
        engine._state_duration = 3.0

        # 2) 预填充慢窗口获得 DANGER 条件 (perclos ≈ 0.333)
        engine._perclos_history.clear()
        for _ in range(20):
            engine._perclos_history.append((1000.0, False))
        for _ in range(10):
            engine._perclos_history.append((1000.0, True))
        engine._perclos_value = 10.0 / 30.0

        # 启动 DANGER 降级跟踪
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.5, fps=30.0,
        )
        assert engine._degrade_target == DriverState.DANGER

        # 3) 条件回升到 CRITICAL → 降级跟踪应被清除
        # 清空 deque 并全部填入闭眼帧 → perclos ≈ 30/30 = 1.0 > critical(0.50)
        engine._perclos_history.clear()
        for _ in range(30):
            engine._perclos_history.append((1000.0, True))
        engine._perclos_value = 1.0

        engine.update(
            is_eye_closed=True, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 1.0, fps=30.0,
        )
        # 升级应立即回到 CRITICAL（已在 CRITICAL，所以不变）
        assert engine.state == DriverState.CRITICAL, (
            f"条件回升应保持 CRITICAL，实得 {engine.state}"
        )
        # 降级跟踪应已清除
        assert engine._degrade_target is None, "升级后 degrade_target 应为 None"
        assert engine._degrade_start is None, "升级后 degrade_start 应为 None"

    def test_degradation_holds_through_condition_fluctuation(self):
        """降级过程中条件在更低等级间波动不中断降级计时。

        正确语义：降级目标锚定 current-1，只要 new_state < current_state，
        降级计时就不应被重置。
        """
        config = self._make_fast_config()
        engine = TemporalReasoningEngine(config)
        t0 = 1000.0

        # 1) 手动设为 DANGER
        engine._current_state = DriverState.DANGER
        engine._state_start_time = t0
        engine._state_duration = 4.0

        # 2) 预填充慢窗口使 PERCLOS 落在 WARNING 区间 (0.15~0.30)
        engine._perclos_history.clear()
        for _ in range(25):
            engine._perclos_history.append((1000.0, False))
        for _ in range(5):
            engine._perclos_history.append((1000.0, True))
        engine._perclos_value = 5.0 / 30.0

        # 启动 WARNING 降级跟踪
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.5, fps=30.0,
        )
        assert engine._degrade_target == DriverState.WARNING

        # 3) 条件波动到 NORMAL（全睁眼，perclos=0 < warn=0.15）
        #    NORMAL < DANGER，target 仍是 WARNING（current-1），计时继续
        engine._perclos_history.clear()
        for _ in range(30):
            engine._perclos_history.append((1000.0, False))
        engine._perclos_value = 0.0
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 0.8, fps=30.0,
        )
        assert engine.state == DriverState.DANGER
        assert engine._degrade_target == DriverState.WARNING, (
            "降级目标应锚定 DANGER-1=WARNING，不受 new_state=NORMAL 影响"
        )

        # 4) 切回 WARNING 区间 → 降级目标不变，计时从原始 degrade_start 累积
        engine._perclos_history.clear()
        for _ in range(25):
            engine._perclos_history.append((1000.0, False))
        for _ in range(5):
            engine._perclos_history.append((1000.0, True))
        engine._perclos_value = 5.0 / 30.0
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 1.0, fps=30.0,
        )
        # elapsed from degrade_start: 1.0 - 0.5 = 0.5s < 2s → 不变
        assert engine.state == DriverState.DANGER

        # 5) 继续满足 WARNING 条件超过 2 秒 → 降级
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 3.0, fps=30.0,
        )
        assert engine.state == DriverState.WARNING, (
            f"超过 2s 应降级为 WARNING，实得 {engine.state}"
        )


class TestHighFpsWindowSemantics:
    """高帧率（视频回放）下时间制窗口：PERCLOS 窗口恒为 5 秒（评审 1-4）。

    旧实现固定 maxlen=150：60fps 回放时 _eff(150)=300 超出容量，窗口被
    静默截短为 2.5s（150 帧）——PERCLOS 时间语义随帧率漂移；
    时间制裁剪（(时间戳, 布尔) 元组）后窗口时长与帧率无关。
    """

    def test_perclos_window_5s_at_60fps(self):
        """60fps：闭眼段需满 5 秒（而非截短窗口的 2.5 秒）才滑出。"""
        engine = TemporalReasoningEngine(_make_config())  # slow=150 → 5s 窗口
        t0 = 2000.0
        dt = 1.0 / 60.0

        # 0~3s：连续闭眼 180 帧（≥ eff(15)=30 → 整段计入）
        for i in range(180):
            engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * dt, fps=60.0,
            )
        assert engine.perclos == 1.0

        # 3~5.5s：睁眼 150 帧（2.5s）。旧实现（maxlen=150）此刻窗口已只剩
        # 睁眼帧 → perclos=0；时间制下闭眼段（结束于 3.0s）仍在 5s 窗口内
        for i in range(150):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 3.0 + i * dt, fps=60.0,
            )
        assert engine.perclos > 0.0, (
            f"2.5s < 5s：闭眼段不应滑出窗口，实得 perclos={engine.perclos:.3f}"
        )

        # 持续睁眼至闭眼段完全滑出（>3.0+5.0s）→ perclos 归零
        for i in range(160):
            engine.update(
                is_eye_closed=False, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + 5.5 + i * dt, fps=60.0,
            )
        assert engine.perclos == 0.0, (
            f"闭眼段滑出 5s 窗口后 perclos 应为 0，实得 {engine.perclos:.3f}"
        )

    def test_mouth_window_pruned_by_time(self):
        """张嘴历史同样按时间裁剪：窗口外条目即时出队。"""
        engine = TemporalReasoningEngine(_make_config())
        t0 = 3000.0
        engine.update(
            is_eye_closed=False, is_mouth_open=True,
            is_phone=False, is_cigarette=False,
            timestamp=t0, fps=30.0,
        )
        assert len(engine._mouth_open_history) == 1
        # 6 秒后：早于 5s 窗口的张嘴条目应被裁掉
        engine.update(
            is_eye_closed=False, is_mouth_open=False,
            is_phone=False, is_cigarette=False,
            timestamp=t0 + 6.0, fps=30.0,
        )
        assert len(engine._mouth_open_history) == 1, "窗口外条目应被时间裁剪"

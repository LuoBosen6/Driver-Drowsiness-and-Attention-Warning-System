"""
时序推理引擎：PERCLOS、眨眼率、行为持续性 + 四级状态机。
从原 src/temporal_engine.py 重构。
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("fatigue_detection")


class DriverState(Enum):
    NORMAL = 0
    WARNING = 1
    DANGER = 2
    CRITICAL = 3


@dataclass
class TemporalConfig:
    """时序推理配置（从 config.yaml 加载）。"""
    fast_window_frames: int = 30
    mid_window_frames: int = 300
    slow_window_frames: int = 150
    fast_confidence_threshold: float = 0.35
    behavior_confidence_threshold: float = 0.35
    perclos_min_consecutive_frames: int = 15
    perclos_warn_threshold: float = 0.25
    perclos_danger_threshold: float = 0.35
    perclos_critical_threshold: float = 0.50
    blink_rate_low_threshold: float = 8.0
    blink_rate_window_sec: float = 60.0  # 眨眼率统计窗口：满窗密度估计，未满窗不发布不报警
    blink_rate_min_perclos_ratio: float = 0.5  # 低眨眼率需同向的闭眼证据比例（× perclos_warn）
    behavior_duration_sec: float = 5.0  # 行为持续判定改用时间（秒）
    cigarette_duration_sec: Optional[float] = None  # 香烟独立持续时长；None=沿用 behavior_duration_sec；0=出现即报

    @classmethod
    def from_config(cls, config: dict) -> "TemporalConfig":
        t = config["temporal"]
        return cls(
            fast_window_frames=t["fast_window_frames"],
            mid_window_frames=t["mid_window_frames"],
            slow_window_frames=t["slow_window_frames"],
            fast_confidence_threshold=t["fast_confidence_threshold"],
            behavior_confidence_threshold=t["behavior_confidence_threshold"],
            perclos_min_consecutive_frames=t["perclos_min_consecutive_frames"],
            perclos_warn_threshold=t["perclos_warn_threshold"],
            perclos_danger_threshold=t["perclos_danger_threshold"],
            perclos_critical_threshold=t["perclos_critical_threshold"],
            blink_rate_low_threshold=t["blink_rate_low_threshold"],
            blink_rate_window_sec=float(t.get("blink_rate_window_sec", 60.0)),
            blink_rate_min_perclos_ratio=float(
                t.get("blink_rate_min_perclos_ratio", 0.5)),
            behavior_duration_sec=t.get("behavior_duration_sec", 5.0),
            cigarette_duration_sec=t.get("cigarette_duration_sec"),
        )


class TemporalReasoningEngine:
    """时序推理引擎。

    功能：
    - PERCLOS 计算（连续闭合段过滤）
    - 眨眼率统计（睁眼→闭眼跳变计数，满窗密度估计/分钟）
    - 行为持续时间计数（基于时间戳）
    - 四级状态机转换（参考备份 _evaluate_traditional_rules）

    状态机规则：
    - CRITICAL: perclos>critical 或 (闭眼比例>0.5 且张嘴)
    - DANGER:   perclos>danger 或 连续闭眼≥60帧(~2s) 或 行为持续≥5s
    - WARNING:  perclos>warn 或 眨眼率过低（需满窗证据）
    - 升级立即生效，降级需持续 2 秒 NORMAL 条件
    """

    def __init__(self, config: TemporalConfig):
        self.config = config
        # PERCLOS / 张嘴历史：(时间戳, 布尔) 时间制窗口——固定 maxlen 在
        # fps>30（视频回放）时会把 5 秒窗口静默截短（评审 1-4：60fps 下
        # 实为 2.5s），按时间戳裁剪保证窗口时长恒等于 slow_window_frames/30
        self._perclos_history: deque[Tuple[float, bool]] = deque()
        # 眨眼事件时间戳
        self._blink_events: deque[float] = deque(maxlen=config.mid_window_frames)
        self._mouth_open_history: deque[Tuple[float, bool]] = deque()
        # 行为历史（phone 与 cigarette 独立计时，支持不同的持续判定时长）。
        # 仅消费末尾 n=max(2, _eff(2)) ≤ 数帧——帧数制语义正确（检出抖动
        # 容忍本就是帧性质），固定 maxlen 不影响被消费的尾部，无需时间制
        self._phone_history: deque[bool] = deque(maxlen=config.slow_window_frames)
        self._cig_history: deque[bool] = deque(maxlen=config.slow_window_frames)

        # 时间窗口时长（秒）：slow_window_frames 按 30fps 基准换算
        self._window_sec = config.slow_window_frames / 30.0

        # 连续闭眼帧数
        self._consecutive_closed: int = 0
        # 行为开始时间戳（phone / cigarette 各自独立）
        self._phone_start: Optional[float] = None
        self._cig_start: Optional[float] = None
        # 上一帧是否闭眼（用于眨眼跳变检测）
        self._was_eye_closed: bool = False

        # 眨眼率证据状态：观测起点（满窗判定）与"满窗有效"标志。
        # 未满窗时 blink_rate 保持 0.0（无证据）——"低眨眼率"WARNING 不参与判定
        self._blink_obs_start: Optional[float] = None
        self._blink_rate_valid: bool = False
        # 上一帧时间戳：长间隙（暂停/热切换后恢复）视为重新开始眨眼观测
        self._last_ts: Optional[float] = None

        # 当前状态
        self._current_state: DriverState = DriverState.NORMAL
        self._state_duration: float = 0.0
        self._state_start_time: Optional[float] = None

        # 降级跟踪：中间降级（如 CRITICAL→DANGER）需持续 2s 才执行
        self._degrade_target: Optional[DriverState] = None
        self._degrade_start: Optional[float] = None

        # 当前指标值
        self._perclos_value: float = 0.0
        self._blink_rate: float = 0.0
        self._fps: float = 30.0

    # ---- 公共属性 ----

    @property
    def perclos(self) -> float:
        return self._perclos_value

    @property
    def blink_rate(self) -> float:
        return self._blink_rate

    @property
    def blink_rate_valid(self) -> bool:
        """眨眼率是否已满窗可发布（未满窗时 blink_rate 恒 0，不参与判定）。

        供 GUI 区分"测量中"与真实的低眨眼率——否则演示时前 60 秒显示
        0.0 会被误读为"驾驶员不眨眼"。
        """
        return self._blink_rate_valid

    @property
    def state(self) -> DriverState:
        return self._current_state

    @property
    def consecutive_closed(self) -> int:
        return self._consecutive_closed

    # ---- 主接口 ----

    def update(
        self,
        is_eye_closed: bool,
        is_mouth_open: bool,
        is_phone: bool,
        is_cigarette: bool,
        timestamp: float,
        fps: float = 30.0,
        frame_blurred: bool = False,
    ) -> DriverState:
        """输入一帧的检测结果，更新时序状态并返回新状态。

        Args:
            is_eye_closed: 当前帧是否检出闭眼。
            is_mouth_open: 当前帧是否检出张嘴（打哈欠）。
            is_phone: 当前帧是否检出玩手机。
            is_cigarette: 当前帧是否检出抽烟。
            timestamp: 当前帧时间戳（秒）。
            fps: 当前帧率。
            frame_blurred: 模糊帧标记。为 True 时跳过 PERCLOS/张嘴/眨眼/
                行为计数更新（不写入任何数据），保证连续闭眼段与行为计时
                不被模糊间隙截断——疲劳闭眼+路面颠簸时不至于 PERCLOS 归零。
                状态机仍按时间戳推进（降级计时不受影响）。

        Returns:
            更新后的驾驶员状态。
        """
        self._fps = fps
        # 长间隙（暂停/热切换后恢复）重新开始眨眼观测：满窗密度的时间窗
        # 不能包含无检测的时间段，否则密度被稀释 → 恢复后假"低眨眼率"WARNING
        if (self._last_ts is not None
                and timestamp - self._last_ts > self.config.blink_rate_window_sec):
            self._blink_obs_start = None
            self._blink_events.clear()
            self._blink_rate_valid = False
            self._blink_rate = 0.0
        self._last_ts = timestamp
        if not frame_blurred:
            self._update_perclos(is_eye_closed, timestamp)
            self._update_mouth_open(is_mouth_open, timestamp)
            self._update_blink_rate(is_eye_closed, timestamp)
            self._update_behavior(is_phone, is_cigarette, timestamp)
        self._update_state(timestamp)
        return self._current_state

    # ---- 内部方法 ----

    def _eff(self, frames_30fps: int) -> int:
        """帧数阈值按实际帧率换算（配置值均为 30fps 基准）。

        帧数制阈值在低帧率下时间语义被拉长：如"连续闭眼 60 帧"设计为
        2 秒，5fps 下变成 12 秒才触发。以 30fps 为基准等比换算保证时长
        语义恒定；30fps 下换算值与原帧数一致，行为完全不变。
        """
        fps = self._fps if self._fps and self._fps > 0 else 30.0
        return max(1, round(frames_30fps * fps / 30.0))

    def _prune_window(self, history: deque, timestamp: float) -> None:
        """裁剪时间制窗口：移除早于 window_sec 前的条目（时间单调递增前提）。"""
        cutoff = timestamp - self._window_sec
        while history and history[0][0] < cutoff:
            history.popleft()

    def _update_perclos(self, is_eye_closed: bool, timestamp: float) -> None:
        """更新 PERCLOS：基于慢窗口的连续闭合段过滤。

        只统计连续闭合时长 ≥ perclos_min_consecutive 的闭合段，
        过滤短时眨眼噪声（正常眨眼 5-10 帧 ≈ 0.2-0.3s）。
        """
        self._perclos_history.append((timestamp, is_eye_closed))
        self._prune_window(self._perclos_history, timestamp)
        if is_eye_closed:
            self._consecutive_closed += 1
        else:
            self._consecutive_closed = 0

        recent = [closed for _, closed in self._perclos_history]

        # 遍历窗口，提取所有有效闭合段
        threshold = self._eff(self.config.perclos_min_consecutive_frames)
        seg = 0
        eye_closed_frames = 0
        for closed in recent:
            if closed:
                seg += 1
            else:
                if seg >= threshold:
                    eye_closed_frames += seg
                seg = 0
        if seg >= threshold:
            eye_closed_frames += seg

        total = max(len(recent), 1)
        self._perclos_value = eye_closed_frames / total

    def _update_mouth_open(self, is_mouth_open: bool, timestamp: float) -> None:
        """更新张嘴历史（时间制窗口，与 PERCLOS 同窗口时长）。"""
        self._mouth_open_history.append((timestamp, is_mouth_open))
        self._prune_window(self._mouth_open_history, timestamp)

    def _update_blink_rate(self, is_eye_closed: bool, timestamp: float) -> None:
        """更新眨眼率：满窗滑动时间窗密度估计。

        正常成年人眨眼 10-20 次/分钟，上限约束 60 次/分钟。

        2026-09-18 重做（评审 P2-9 + 用户实测反馈"3 分钟内测试不准确"）：
        旧实现 (n-1)/(首尾事件间隔) 在 10s 窗内只有 2-3 个事件，统计上不成立——
        - 分母忽略首事件前的观测时间 → 系统性高估；
        - 正常眨眼间隔 4-6s，任意相邻两事件相隔 >7.5s 即算出 <8 次/分钟
          （泊松近似下正常驾驶员约 15% 的窗口落入）→"低眨眼率"假 WARNING；
        - R1+R3 门控丢快眨眼 → 事件少计 → 又把估计压低。
        改为密度估计（窗口内事件数 / 窗口时长），且观测覆盖满窗前不发布
        （blink_rate=0.0、_blink_rate_valid=False，低眨眼率规则不参与判定）
        ——证据不足不报警。窗口时长 blink_rate_window_sec 默认 60s（文献
        标准"次/分钟"口径；演示 session 常仅数分钟，10s 级窗口纯属噪声）。
        """
        if self._blink_obs_start is None:
            self._blink_obs_start = timestamp

        # 跳变检测：睁眼→闭眼记录为一次眨眼事件
        if is_eye_closed and not self._was_eye_closed:
            self._blink_events.append(timestamp)
        self._was_eye_closed = is_eye_closed

        window = self.config.blink_rate_window_sec
        # 裁剪窗口外事件（时间单调递增前提，_update 已保证）
        cutoff = timestamp - window
        while self._blink_events and self._blink_events[0] < cutoff:
            self._blink_events.popleft()

        covered = timestamp - self._blink_obs_start
        if covered >= window:
            self._blink_rate_valid = True
            rate = len(self._blink_events) / window * 60.0
            self._blink_rate = min(rate, 60.0)
        # 未满窗：保持 0.0（无证据），_blink_rate_valid=False

    def _update_behavior(self, is_phone: bool, is_cigarette: bool,
                         timestamp: float) -> None:
        """基于时间戳更新 phone / cigarette 各自的持续状态。

        行为需持续满各自时长（phone: behavior_duration_sec；
        cigarette: cigarette_duration_sec，None 沿用前者，0 为出现即报）
        才触发报警。允许短暂间隙（至少容忍 1 帧检出抖动，
        2 帧 @30fps ≈ 0.07s 基准按帧率换算）。
        """
        n = max(2, self._eff(2))
        for flag, history, start_attr in (
            (is_phone, self._phone_history, "_phone_start"),
            (is_cigarette, self._cig_history, "_cig_start"),
        ):
            history.append(flag)
            if flag:
                if getattr(self, start_attr) is None:
                    setattr(self, start_attr, timestamp)
            else:
                if len(history) >= n:
                    recent = list(history)[-n:]
                    if not any(recent):
                        setattr(self, start_attr, None)

    def _behavior_active(self, timestamp: float) -> bool:
        """任一行为（phone/cigarette）持续满各自时长即激活。"""
        if self._phone_start is not None:
            if (timestamp - self._phone_start) >= self.config.behavior_duration_sec:
                return True
        if self._cig_start is not None:
            cig_dur = (self.config.cigarette_duration_sec
                       if self.config.cigarette_duration_sec is not None
                       else self.config.behavior_duration_sec)
            if (timestamp - self._cig_start) >= cig_dur:
                return True
        return False

    def _update_state(self, timestamp: float) -> None:
        """四级状态机更新。

        参考备份 _evaluate_traditional_rules：
        - CRITICAL: perclos > critical 或 (闭眼比例 > 0.5 且张嘴帧 > 0)
        - DANGER:   perclos > danger 或 连续闭眼 ≥ 60 帧(≈2s) 或 行为持续 ≥ 5s
        - WARNING:  perclos > warn 或 眨眼率 < low_threshold
        - NORMAL:   以上均不满足

        升级立即生效，降级需持续 2 秒 NORMAL 条件。
        """
        perclos = self._perclos_value
        blink_rate = self._blink_rate

        # 行为持续时间判定（基于时间戳，phone/cigarette 独立时长）
        behavior_active = self._behavior_active(timestamp)

        # 张嘴比例（时间制窗口：slow_window_frames/30 秒，时长恒定）
        mouth_recent = [m for _, m in self._mouth_open_history]
        mouth_open_ratio = sum(mouth_recent) / max(len(mouth_recent), 1)
        eff_window = self._eff(self.config.slow_window_frames)
        eye_closed_ratio = self._consecutive_closed / max(eff_window, 1)

        # ---- 规则判定 ----
        new_state = DriverState.NORMAL
        reason = "无规则触发"

        # CRITICAL
        if perclos > self.config.perclos_critical_threshold:
            new_state = DriverState.CRITICAL
            reason = f"PERCLOS {perclos:.3f} > 临界 {self.config.perclos_critical_threshold}"
        elif eye_closed_ratio > 0.5 and mouth_open_ratio >= 0.15:
            # R2：张嘴需持续（窗口 15% ≈ 0.75s @30fps / 5fps 下同样 0.75s）——
            # 单帧哈欠误检不再触发 CRITICAL
            new_state = DriverState.CRITICAL
            reason = f"闭眼比例 {eye_closed_ratio:.2f}>0.5 且张嘴比例 {mouth_open_ratio:.2f}≥0.15"

        # DANGER
        elif perclos > self.config.perclos_danger_threshold:
            new_state = DriverState.DANGER
            reason = f"PERCLOS {perclos:.3f} > 危险 {self.config.perclos_danger_threshold}"
        elif self._consecutive_closed >= self._eff(60):  # 连续闭眼 ~2 秒（帧率换算）
            new_state = DriverState.DANGER
            reason = f"连续闭眼 {self._consecutive_closed} 帧 ≥ {self._eff(60)}"
        elif behavior_active:
            new_state = DriverState.DANGER
            reason = "行为持续（phone/cigarette）达标"

        # WARNING
        elif perclos > self.config.perclos_warn_threshold:
            new_state = DriverState.WARNING
            reason = f"PERCLOS {perclos:.3f} > 预警 {self.config.perclos_warn_threshold}"
        # 低眨眼率：仅作"辅助证据"，不单独构成预警（2026-09-18 用户实测修复）。
        # 三个必要条件缺一不可：
        #   1) blink_rate > 0——0 事件无法区分"驾驶员没眨眼"与"眨眼没被检出"
        #      （R1 双眼一致性 + R3 去抖会漏计眨眼），视为无证据不判（原实现的
        #      `0 <` 守卫，重做时被误删，导致持续睁眼也判低眨眼率）；
        #   2) rate < 阈值——注意屏幕作业时正常眨眼率即 5~7 次/分钟（低于阈值
        #      8.0 属常态），故单靠此条必然误报，必须 (3) 同向；
        #   3) perclos 已有闭眼苗头（≥ warn 门槛 × blink_rate_min_perclos_ratio）
        #      ——"眨眼变少 + 已出现闭眼"两个弱信号同向才预警。
        elif (self._blink_rate_valid
              and 0 < blink_rate < self.config.blink_rate_low_threshold
              and perclos >= self.config.perclos_warn_threshold
                                  * self.config.blink_rate_min_perclos_ratio):
            new_state = DriverState.WARNING
            reason = (f"低眨眼率 {blink_rate:.1f} < {self.config.blink_rate_low_threshold}"
                      f" 且 PERCLOS {perclos:.3f} 已达半数门槛")

        # ---- 状态转移 ----
        if self._state_start_time is None:
            self._state_start_time = timestamp

        prev_state = self._current_state
        if new_state.value > self._current_state.value:
            # 升级：立即生效，清除降级跟踪
            self._current_state = new_state
            self._state_duration = 0.0
            self._state_start_time = timestamp
            self._degrade_target = None
            self._degrade_start = None
        elif new_state.value < self._current_state.value:
            # 降级：锚定"比当前状态低一级"，逐级下探
            # 降级目标固定为 current-1，不受 new_state 波动影响
            target = DriverState(self._current_state.value - 1)
            if self._degrade_target != target:
                self._degrade_target = target
                self._degrade_start = timestamp
            elapsed = timestamp - (self._degrade_start or timestamp)
            if elapsed >= 2.0:
                self._current_state = target
                self._state_duration = 0.0
                self._state_start_time = timestamp
                self._degrade_target = None
                self._degrade_start = None
            else:
                self._state_duration = timestamp - (self._state_start_time or timestamp)
        else:
            # 同等级：累积持续时间，清除降级跟踪（条件回到当前等级）
            self._state_duration = timestamp - (self._state_start_time or timestamp)
            self._degrade_target = None
            self._degrade_start = None

        # ---- 状态诊断日志（2026-09-18 新增）----
        # 只在实际切换时记录一行完整指标：误报排查时可直接看出是哪条规则
        # 把状态推上去的（此前日志没有任何帧级指标，误报无法定位）
        if self._current_state != prev_state:
            logger.info(
                "状态切换 %s → %s | 触发=%s | PERCLOS=%.3f 眨眼=%.1f/min(%s) "
                "连续闭眼=%d 张嘴比=%.2f 行为=%s",
                prev_state.name, self._current_state.name, reason,
                perclos, blink_rate,
                "满窗" if self._blink_rate_valid else "未满窗",
                self._consecutive_closed, mouth_open_ratio,
                "有" if behavior_active else "无",
            )

    def reset(self) -> None:
        """重置所有时序状态。"""
        self._perclos_history.clear()
        self._blink_events.clear()
        self._mouth_open_history.clear()
        self._phone_history.clear()
        self._cig_history.clear()
        self._consecutive_closed = 0
        self._phone_start = None
        self._cig_start = None
        self._was_eye_closed = False
        self._blink_obs_start = None
        self._blink_rate_valid = False
        self._last_ts = None
        self._current_state = DriverState.NORMAL
        self._state_duration = 0.0
        self._state_start_time = None
        self._degrade_target = None
        self._degrade_start = None
        self._perclos_value = 0.0
        self._blink_rate = 0.0

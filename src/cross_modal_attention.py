"""
INNO-1 协同注意力模块：5×5 注意力矩阵 + 5 条规则。
从原 src/cross_modal_attention.py 重构。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class AttentionConfig:
    """协同注意力配置。"""
    enabled: bool = True
    phone_threshold: float = 0.60
    eye_threshold: float = 0.70
    cig_threshold: float = 0.50
    eye_closed_modifier: float = 0.18
    phone_roi_expand: float = 0.20
    iou_modifier: float = 0.10
    alarm_escalation_enabled: bool = True
    face_quality_threshold: float = 0.40
    # 规则2 灵敏度反馈下限（批次二接线，2026-09-16）：boost 生效时
    # is_phone 判定比较阈值临时下调（behavior_confidence_threshold - boost），
    # 但不得低于此下限——防止灵敏度反馈把判定阈值打到近乎无门槛
    phone_boost_threshold_floor: float = 0.30
    attention_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict) -> "AttentionConfig":
        ca = config["cross_modal_attention"]
        return cls(
            enabled=ca["enabled"],
            phone_threshold=ca["phone_threshold"],
            eye_threshold=ca["eye_threshold"],
            cig_threshold=ca["cig_threshold"],
            eye_closed_modifier=ca["eye_closed_modifier"],
            phone_roi_expand=ca["phone_roi_expand"],
            iou_modifier=ca["iou_modifier"],
            alarm_escalation_enabled=ca["alarm_escalation_enabled"],
            face_quality_threshold=ca["face_quality_threshold"],
            phone_boost_threshold_floor=float(ca.get("phone_boost_threshold_floor", 0.30)),
            attention_weights=dict(ca["attention_weights"]),
        )


class CrossModalAttention:
    """双模态协同注意力引擎。

    输入：Model A（疲劳）和 Model B（行为）的检测置信度。
    输出：修正后的检测参数与报警升级量。

    5 条规则（与备份一致）：
    1. phone_conf 高 → 降低闭眼敏感度（eye_closed_threshold_adjust）
    2. eye_closed 持续高 → 提升手机搜索灵敏度（phone_sensitivity_boost）
    3. 手机 + 闭眼同时出现 → 报警升级（alarm_escalation）
    4. 香烟 + 张嘴 → 减少张嘴判定帧数（mouth_open_frame_modifier）
    5. 人脸置信度低 → 整体阈值提升（overall_modifier）

    5×5 注意力矩阵驱动跨模态加权修正。
    """

    _KEY_ORDER = ["face", "eye_closed", "mouth_open", "phone", "cigarette"]

    def __init__(self, config: AttentionConfig):
        self.config = config
        self._eye_high_consecutive: int = 0
        self._eye_high_required: int = 60  # 约 2 秒（30fps）
        self._attention_active_this_frame: bool = False

        # 构建 5×5 注意力矩阵
        raw_weights = config.attention_weights
        self._attn_matrix: Dict[str, Dict[str, float]] = {}
        for src in self._KEY_ORDER:
            row: Dict[str, float] = {}
            src_w = raw_weights.get(src, {})
            for dst in self._KEY_ORDER:
                if src == dst:
                    row[dst] = 0.0
                else:
                    row[dst] = float(src_w.get(dst, 0.0))
            self._attn_matrix[src] = row

    # ---- 主接口：计算自适应阈值 ----

    def compute_adaptive_thresholds(
        self,
        face_conf: float,
        eye_closed_conf: float,
        mouth_open_conf: float,
        phone_conf: float,
        cigarette_conf: float,
        fps: float = 30.0,
    ) -> Dict[str, float]:
        """计算 5 条规则 + 5×5 注意力矩阵的自适应阈值调整。

        Args:
            face_conf: 人脸检测置信度 [0, 1]。
            eye_closed_conf: 闭眼检测置信度 [0, 1]。
            mouth_open_conf: 张嘴检测置信度 [0, 1]。
            phone_conf: 手机检测置信度 [0, 1]。
            cigarette_conf: 抽烟检测置信度 [0, 1]。
            fps: 当前实际帧率（规则 2 的"连续 60 帧 ≈ 2 秒"按帧率换算，
                默认 30.0 与旧帧数行为一致）。

        Returns:
            {
                eye_closed_threshold_adjust: float,   # 闭眼阈值调整量
                phone_sensitivity_boost: float,        # 手机灵敏度提升量
                mouth_open_frame_modifier: float,      # 张嘴帧数修正因子
                alarm_escalation: int,                 # 报警升级量 [0, 1]
                overall_modifier: float,               # 整体阈值修正因子
            }
        """
        if not self.config.enabled:
            return self._default_params()

        confs = {
            "face": face_conf,
            "eye_closed": eye_closed_conf,
            "mouth_open": mouth_open_conf,
            "phone": phone_conf,
            "cigarette": cigarette_conf,
        }

        eye_closed_threshold_adjust = 0.0
        phone_sensitivity_boost = 0.0
        mouth_open_frame_modifier = 1.0
        alarm_escalation = 0
        overall_modifier = 1.0

        # ---- 规则1：phone_conf 高 → 降低闭眼敏感度 ----
        if phone_conf > self.config.phone_threshold:
            eye_closed_threshold_adjust += self.config.eye_closed_modifier

        # ---- 规则2：eye_closed 持续高 → 提升手机搜索灵敏度 ----
        # 连续时长阈值按帧率换算（60 帧 @30fps = 2 秒）
        effective_fps = fps if fps and fps > 0 else 30.0
        eye_high_required = max(1, round(60 * effective_fps / 30.0))
        if eye_closed_conf > self.config.eye_threshold:
            self._eye_high_consecutive += 1
        else:
            self._eye_high_consecutive = 0

        if self._eye_high_consecutive >= eye_high_required:
            phone_sensitivity_boost += self.config.phone_roi_expand

        # ---- 规则3：手机+闭眼同时出现 → 报警升级 ----
        if self.config.alarm_escalation_enabled:
            if phone_conf > self.config.phone_threshold and eye_closed_conf > 0.35:
                alarm_escalation = 1

        # ---- 规则4：香烟+张嘴 → 减少张嘴判定帧数 ----
        if cigarette_conf > self.config.cig_threshold and mouth_open_conf > 0.35:
            mouth_open_frame_modifier = 0.70

        # ---- 规则5：人脸置信度低 → 整体阈值提升 ----
        if face_conf < self.config.face_quality_threshold:
            overall_modifier = 1.10

        # ---- 5×5 注意力矩阵驱动：跨模态加权修正 ----
        eye_attn = self._compute_attention_influence("eye_closed", confs)
        eye_closed_threshold_adjust += eye_attn * 0.12

        phone_attn = self._compute_attention_influence("phone", confs)
        phone_sensitivity_boost += phone_attn * 0.10

        mouth_attn = self._compute_attention_influence("mouth_open", confs)
        if mouth_attn > 0:
            mouth_open_frame_modifier = max(
                mouth_open_frame_modifier * (1.0 - mouth_attn * 0.15), 0.5
            )

        # 判断本帧是否实际产生了反馈
        self._attention_active_this_frame = (
            alarm_escalation > 0
            or eye_closed_threshold_adjust > 0
            or phone_sensitivity_boost > 0
            or mouth_open_frame_modifier != 1.0
            or overall_modifier != 1.0
        )

        return {
            "eye_closed_threshold_adjust": eye_closed_threshold_adjust,
            "phone_sensitivity_boost": phone_sensitivity_boost,
            "mouth_open_frame_modifier": max(mouth_open_frame_modifier, 0.5),
            "alarm_escalation": alarm_escalation,
            "overall_modifier": overall_modifier,
        }

    def apply_to_temporal_engine(
        self, temporal_state: dict, adaptive_params: dict
    ) -> dict:
        """将协同注意力反馈应用到时序状态。

        规则2：phone_sensitivity_boost > 0 → 调整 phone_iou_threshold。
        """
        if adaptive_params.get("phone_sensitivity_boost", 0) > 0:
            temporal_state["phone_iou_threshold"] = (
                temporal_state.get("phone_iou_threshold", 0.45)
                + self.config.iou_modifier
            )
        return temporal_state

    # ---- 兼容旧接口：双模型检出结果修正 ----

    def apply(
        self,
        fatigue_detections: List[Tuple[str, float, np.ndarray]],   # (class, conf, bbox)
        behavior_detections: List[Tuple[str, float, np.ndarray]],  # (class, conf, bbox)
    ) -> Dict[str, float]:
        """应用协同注意力修正（兼容旧接口）。

        Args:
            fatigue_detections: Model A 的检出结果。
            behavior_detections: Model B 的检出结果。

        Returns:
            修正后的各类别增强/抑制系数。
        """
        if not self.config.enabled:
            return {}

        modifiers: Dict[str, float] = {}
        fatigue_map = {cls_: conf for cls_, conf, _ in fatigue_detections}
        behavior_map = {cls_: conf for cls_, conf, _ in behavior_detections}

        all_classes = set(fatigue_map.keys()) | set(behavior_map.keys())

        for cls_a in all_classes:
            for cls_b in all_classes:
                weight = (
                    self._attn_matrix.get(cls_a, {}).get(cls_b, 0.0)
                    + self._attn_matrix.get(cls_b, {}).get(cls_a, 0.0)
                )
                if weight > 0:
                    conf_a = fatigue_map.get(cls_a, 0.0)
                    conf_b = behavior_map.get(cls_b, 0.0)
                    modifier = weight * min(conf_a, conf_b)
                    modifiers[f"{cls_a}_{cls_b}"] = modifier

        return modifiers

    # ---- 内部方法 ----

    def _compute_attention_influence(
        self, target_class: str, confs: Dict[str, float]
    ) -> float:
        """计算所有其他类别对目标类别的注意力加权影响量。

        公式: Σ(source_conf × weight[source][target]) / num_sources
        结果归一化到 [0, 1]。
        """
        total = 0.0
        n = 0
        for src in self._KEY_ORDER:
            if src == target_class:
                continue
            weight = self._attn_matrix.get(src, {}).get(target_class, 0.0)
            if weight > 0:
                total += confs.get(src, 0.0) * weight
                n += 1
        if n == 0:
            return 0.0
        return min(total / n, 1.0)

    @staticmethod
    def _default_params() -> Dict[str, float]:
        return {
            "eye_closed_threshold_adjust": 0.0,
            "phone_sensitivity_boost": 0.0,
            "mouth_open_frame_modifier": 1.0,
            "alarm_escalation": 0,
            "overall_modifier": 1.0,
        }

    @property
    def attention_active(self) -> bool:
        """协同注意力是否在上帧实际产生了反馈调整。"""
        return self._attention_active_this_frame

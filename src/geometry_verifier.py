"""
INNO-3 几何感知分神判定模块（国赛 W2 交付）。

用检测框几何关系验证 Model B 的行为检出（phone/cigarette）是否真的处于使用中，
消解"手机/香烟在画面角落或远处静止却被误报为玩手机"的误报。

几何特征（对照作战计划 INNO-3 详细设计）：
1. 行为框与人脸 ROI 的 IoU            —— 贴近面部
2. 行为框中心到人脸中心的归一化距离  —— 以人脸高度为尺度（自适应摄像头距离）
3. 手部活跃区判定                    —— person 框上半身核心区域 / face 下方扩展兜底
4. 跨帧相对运动矢量                  —— 绝对位移 + 相对人脸位移（静止远处 vs 贴近使用），
   位移阈值按人脸高度比例归一化（stationary_face_ratio），与 dist_ratio 同尺度，
   换相机/改分辨率不失效；跨帧跟踪每类只取最高置信度框，多框不互相覆盖

判定规则（优先级从高到低）：
- VERIFIED（贴近使用）：IoU 超阈值 或 中心距离足够近 或 中心落在手部活跃区
- REJECTED（远处静止）：远离人脸 且 跨帧位移极小（放置状态，如支架/桌面/腿上）
- PENDING（观察中）：其余情况——短窗口平滑中为中性态（不清零不累计），
  单帧抖动不再打断已累积的连续验证（2026-09-16 PENDING 中性化修复）

输出：几何验证后的 {phone, cigarette} 布尔信号 + 每框判定明细
（供 GUI 可视化与答辩演示：验证通过画绿框、忽略画灰框）。

与 INNO-1 联动：未通过几何验证的检出不参与"手机+闭眼报警升级"等跨模态规则。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


class BoxVerdict(Enum):
    """单框几何判定结果。"""

    VERIFIED = "verified"  # 贴近面部 / 手持：确认使用中
    REJECTED = "rejected"  # 远处静止：忽略
    PENDING = "pending"    # 观察中（等待短窗口平滑）


@dataclass
class GeometryConfig:
    """INNO-3 几何验证配置（config.yaml -> geometry_verification）。"""

    enabled: bool = True
    iou_near_face_threshold: float = 0.05  # 行为框与人脸 IoU 超过此值 → 贴近面部
    center_dist_face_ratio: float = 1.2    # 中心距离 / 人脸高度 < 此值 → 贴近
    far_dist_face_ratio: float = 2.5       # 中心距离 / 人脸高度 > 此值 → 远处
    stationary_face_ratio: float = 0.04    # 跨帧位移 / 人脸高度 < 此值 → 静止（尺度无关）
    min_verified_frames: int = 3           # 连续 N 帧 VERIFIED 才输出 True（帧数下限）
    min_verified_sec: float = 0.10         # 连续 VERIFIED 时长下限（秒，按帧率换算）
    pending_hold_frames: int = 15          # PENDING 桥接上限（帧）：锁存建立后持续
                                           # PENDING 超过此帧数即衰减清零。0 = 旧行为
                                           # （无限桥接）。2026-10-28 新增——PENDING
                                           # 中性桥接原为吸收单帧抖动，实测被侧举手机
                                           # 的成片 PENDING（透视门拒绝 VER）撑住，
                                           # 行为持续时钟照样攒满（灰框报警复盘）
    hand_zone_body_top: float = 0.15       # 手部活跃区：person 框纵向起点比例
    hand_zone_body_bottom: float = 0.60    # 手部活跃区：person 框纵向终点比例
    hand_zone_x_inset: float = 0.10        # 手部活跃区：person 框横向内缩比例
    perspective_width_ratio: float = 1.4   # 透视门（2026-10-19）：行为框宽 > 人脸框宽
                                           # × 此值 → 判定伸向镜头，拒绝 VERIFIED

    @classmethod
    def from_config(cls, config: dict) -> "GeometryConfig":
        g = config.get("geometry_verification", {})
        return cls(
            enabled=bool(g.get("enabled", True)),
            iou_near_face_threshold=float(g.get("iou_near_face_threshold", 0.05)),
            center_dist_face_ratio=float(g.get("center_dist_face_ratio", 1.2)),
            far_dist_face_ratio=float(g.get("far_dist_face_ratio", 2.5)),
            stationary_face_ratio=float(g.get("stationary_face_ratio", 0.04)),
            min_verified_frames=int(g.get("min_verified_frames", 3)),
            min_verified_sec=float(g.get("min_verified_sec", 0.10)),
            pending_hold_frames=int(g.get("pending_hold_frames", 15)),
            hand_zone_body_top=float(g.get("hand_zone_body_top", 0.15)),
            hand_zone_body_bottom=float(g.get("hand_zone_body_bottom", 0.60)),
            hand_zone_x_inset=float(g.get("hand_zone_x_inset", 0.10)),
            perspective_width_ratio=float(g.get("perspective_width_ratio", 1.4)),
        )


class GeometryVerifier:
    """INNO-3 几何感知分神判定器。

    无状态几何计算 + 跨帧运动跟踪（绝对/相对位移）+ 短窗口平滑。
    """

    _BEHAVIOR_CLASSES = ("phone", "cigarette")

    def __init__(self, config: GeometryConfig):
        self.config = config
        self.reset()

    # ------------------------------------------------------------
    # 状态管理
    # ------------------------------------------------------------

    def reset(self) -> None:
        """清空跨帧状态（切换视频源 / 重新校准时调用）。"""
        self._prev_centers: Dict[str, Tuple[float, float]] = {}
        self._prev_face_center: Optional[Tuple[float, float]] = None
        self._verified_run: Dict[str, int] = {}
        self._pending_run: Dict[str, int] = {}
        self._last_features: Dict[str, dict] = {}
        self._last_verdicts: Dict[int, str] = {}

    # ------------------------------------------------------------
    # 主接口
    # ------------------------------------------------------------

    def verify(
        self, result, frame_shape: Tuple[int, ...], frame_step: int = 1,
        fps: float = 30.0,
    ) -> Dict[str, bool]:
        """验证一帧的所有行为框。

        Args:
            result: 合并后的 DetectionResult（含 face_roi、person/phone/cigarette 框）。
            frame_shape: 原帧形状 (H, W, C)。
            frame_step: 距上次验证的帧间隔数（≥1）。模糊间隙后位移按帧数
                归一化，避免静止目标被误判为运动。
            fps: 当前实际帧率。latch 帧数按帧率换算（时长语义恒定）：
                30fps 下 = min_verified_frames 帧（行为不变），高帧率自动
                加帧，低帧率由帧数下限兜底——防帧率提升后去抖强度缩水。

        Returns:
            {"phone": bool, "cigarette": bool} —— 几何验证后的使用信号。
        """
        flags = {"phone": False, "cigarette": False}

        # 功能关闭：退化为原始逻辑（Model B 检出即视为使用）
        if not self.config.enabled:
            for cls_ in self._BEHAVIOR_CLASSES:
                flags[cls_] = len(result.boxes_of(cls_)) > 0
            self._last_verdicts = {}
            return flags

        face = result.face_roi
        person_boxes = result.boxes_of("person")
        person = person_boxes[0] if person_boxes else None

        self._last_verdicts = {}
        self._last_features = {}

        # 无人脸参照：几何验证无法成立，一律忽略（宁可不报，不误报）
        if face is None:
            for cls_ in self._BEHAVIOR_CLASSES:
                self._verified_run[cls_] = 0
            return flags

        face_center = ((face[0] + face[2]) / 2.0, (face[1] + face[3]) / 2.0)
        face_h = max(float(face[3] - face[1]), 1.0)
        hand_zone = self._compute_hand_zone(person, face, frame_shape)

        # 每类只取最高置信度框参与跨帧跟踪（评审 P1-3）：单槽 per-class 存储
        # 下同类多框每帧被最后一个框覆盖，下一帧位移大幅跳变、跟踪失真
        best_idx: Dict[str, int] = {}
        for i in range(len(result.boxes)):
            cid = int(result.class_ids[i])
            name = result.class_names[cid] if 0 <= cid < len(result.class_names) else None
            if name in self._BEHAVIOR_CLASSES and (
                name not in best_idx or result.scores[i] > result.scores[best_idx[name]]
            ):
                best_idx[name] = i

        # 位移基准取本帧判定前快照：框的处理顺序不影响读到的"上一帧中心"
        prev_centers_snapshot = dict(self._prev_centers)

        # 逐框判定
        any_verified = {cls_: False for cls_ in self._BEHAVIOR_CLASSES}
        any_rejected = {cls_: False for cls_ in self._BEHAVIOR_CLASSES}
        any_present = {cls_: False for cls_ in self._BEHAVIOR_CLASSES}
        # 贴脸子判据（2026-09-28 (a) 方案）：IoU 超阈或中心距 < center_dist 二者
        # 其一成立即贴脸——注意**不含手部活跃区**（手持胸前/腿上 ≠ 贴脸）。
        # 供 pipeline 香烟"出现即报"模式收紧为「即报但贴脸才报」：
        # 手里拿着不抽的烟（VER 判 REJ/PEN）与细长物误检（笔/遥控器）不再触发，
        # 叼到嘴边立即报——响应速度不变。与 VERIFIED 判定中的同名子判据同源。
        any_near_face = {cls_: False for cls_ in self._BEHAVIOR_CLASSES}
        for i in range(len(result.boxes)):
            cid = int(result.class_ids[i])
            name = result.class_names[cid] if 0 <= cid < len(result.class_names) else None
            if name not in self._BEHAVIOR_CLASSES:
                continue
            verdict, feat = self._judge_box(
                name, tuple(result.boxes[i]), face, face_center, face_h, hand_zone,
                frame_step=max(1, int(frame_step)),
                prev_centers=prev_centers_snapshot,
            )
            self._last_verdicts[i] = verdict.name
            if name not in self._last_features:
                self._last_features[name] = feat
            any_present[name] = True
            if verdict == BoxVerdict.VERIFIED:
                any_verified[name] = True
            elif verdict == BoxVerdict.REJECTED:
                any_rejected[name] = True
            if (feat["iou_face"] > self.config.iou_near_face_threshold
                    or feat["dist_ratio"] < self.config.center_dist_face_ratio):
                any_near_face[name] = True

        # 更新跨帧跟踪中心（仅每类最高置信度框）与人脸中心（供下一帧相对位移）
        for name, i in best_idx.items():
            b = result.boxes[i]
            self._prev_centers[name] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        self._prev_face_center = face_center

        # 短窗口平滑：连续 VERIFIED 满足帧数/时长双下限才输出 True。
        # 帧数按实际帧率换算（与 temporal_engine._eff 同哲学）：
        # 30fps 下 = min_verified_frames 帧，行为与原帧数制一致。
        # PENDING 为中性态（不清零不累计）——单帧抖动不打断已累积的连续验证；
        # REJECTED 或检出消失才清零（评审 P0-2：原实现 PENDING 与 REJECTED
        # 同等清零，抖动一次即归零，min_verified_frames 几乎永不满足）。
        effective_fps = fps if fps and fps > 0 else 30.0
        required = max(
            self.config.min_verified_frames,
            round(self.config.min_verified_sec * effective_fps),
        )
        for cls_ in self._BEHAVIOR_CLASSES:
            if any_verified[cls_]:
                self._verified_run[cls_] = self._verified_run.get(cls_, 0) + 1
                self._pending_run[cls_] = 0
            elif any_rejected[cls_] or not any_present[cls_]:
                self._verified_run[cls_] = 0
                self._pending_run[cls_] = 0
            else:
                # 框存在但全 PENDING：中性桥接（不清零不累计），但**限时**——
                # 持续 PENDING 超过 pending_hold_frames 帧后锁存衰减清零。
                # 桥接原为吸收单帧抖动（P0-2：无桥接则 min_verified_frames
                # 几乎永不满足），不限时则被成片 PENDING 撑住（2026-10-28
                # 灰框报警复盘：侧举手机 290 帧连续 PENDING 桥接 10 秒）。
                # ⚠️ 必须用 .get 读：某类**首次登场即全 PENDING** 时
                # _verified_run 里还没有该键——裸读 KeyError（2026-09-28
                # 复拍素材回放实测崩溃）。无历史 = 计数 0，语义不变。
                if self.config.pending_hold_frames > 0:
                    self._pending_run[cls_] = self._pending_run.get(cls_, 0) + 1
                    if self._pending_run[cls_] > self.config.pending_hold_frames:
                        self._verified_run[cls_] = 0
            flags[cls_] = self._verified_run.get(cls_, 0) >= required
            # 贴脸信号（无锁存，逐帧即时）：无 face 参照时本函数早退不产生该键，
            # 消费方用 .get(..., False) 取默认
            flags[f"{cls_}_near_face"] = any_near_face[cls_]

        return flags

    # ------------------------------------------------------------
    # 几何判定
    # ------------------------------------------------------------

    def _judge_box(
        self,
        cls_: str,
        box: Tuple[float, float, float, float],
        face_box: tuple,
        face_center: Tuple[float, float],
        face_h: float,
        hand_zone: Optional[tuple],
        frame_step: int = 1,
        prev_centers: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Tuple[BoxVerdict, dict]:
        """单框几何判定。返回 (verdict, features)。

        frame_step: 距上次同框跟踪的帧间隔数；位移按帧数归一化，
            避免模糊间隙（中间帧无验证）把静止目标误判为运动。
        prev_centers: 上一帧各类跟踪中心快照（本函数只读不写——
            写入由 verify() 在全部框判定完成后统一执行）。
        """
        bx1, by1, bx2, by2 = box
        bcenter = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)

        # 特征1：行为框与人脸 ROI 的 IoU
        iou_face = self._iou(box, face_box)

        # 特征2：中心到人脸中心的归一化距离（以人脸高度为尺度）
        dist = math.hypot(bcenter[0] - face_center[0], bcenter[1] - face_center[1])
        dist_ratio = dist / max(face_h, 1e-6)

        # 特征3：中心是否落在手部活跃区
        in_hand = (
            hand_zone is not None
            and hand_zone[0] <= bcenter[0] <= hand_zone[2]
            and hand_zone[1] <= bcenter[1] <= hand_zone[3]
        )

        # 特征4：跨帧运动矢量（绝对位移 + 相对人脸位移，按帧间隔归一化）。
        # 静止阈值按人脸高度比例（stationary_face_ratio）——与 dist_ratio 同尺度，
        # 换相机/改采集分辨率后物理语义不变（原绝对像素阈值与 1080p 绑定）
        step = max(1, int(frame_step))
        prev = (prev_centers or {}).get(cls_)
        prev_face = self._prev_face_center
        if prev is not None:
            abs_shift = math.hypot(bcenter[0] - prev[0], bcenter[1] - prev[1]) / step
        else:
            abs_shift = 0.0
        if prev is not None and prev_face is not None:
            rel_shift = math.hypot(
                (bcenter[0] - face_center[0]) - (prev[0] - prev_face[0]),
                (bcenter[1] - face_center[1]) - (prev[1] - prev_face[1]),
            ) / step
        else:
            rel_shift = 0.0

        # 判定（VERIFIED 优先于 REJECTED：贴脸且静止仍是使用中）
        cfg = self.config
        stationary_shift = cfg.stationary_face_ratio * face_h

        # 透视门（2026-10-19 实测反馈）：行为框宽 / 人脸框宽超限 → 判定伸向
        # 镜头，拒绝 VERIFIED（同时覆盖 IoU/中心距/in_hand 三条路径）。2D 投影
        # 歧义：伸向摄像头的目标投影放大且与脸框重叠，IoU/中心距被「伪装」
        # 满足；物理约束——正常使用时行为框与脸框同量级，投影放大后必然
        # 显著超脸宽。注意不采用「静止无重叠门」：它与贴耳打电话（紧邻不
        # 重叠）、胸前持握（无效重叠）两个真实场景 2D 特征不可分
        face_w = max(face_box[2] - face_box[0], 1e-6)
        perspective = (bx2 - bx1) > face_w * cfg.perspective_width_ratio

        if (
            not perspective
            and (
                iou_face > cfg.iou_near_face_threshold
                or dist_ratio < cfg.center_dist_face_ratio
                or in_hand
            )
        ):
            verdict = BoxVerdict.VERIFIED
        elif dist_ratio > cfg.far_dist_face_ratio and abs_shift < stationary_shift:
            verdict = BoxVerdict.REJECTED
        else:
            verdict = BoxVerdict.PENDING

        feat = {
            "class": cls_,
            "iou_face": round(iou_face, 4),
            "dist_ratio": round(dist_ratio, 3),
            "in_hand_zone": in_hand,
            "abs_shift": round(abs_shift, 1),
            "rel_shift": round(rel_shift, 1),
            "verdict": verdict.name,
        }
        return verdict, feat

    @staticmethod
    def _iou(box: tuple, other: tuple) -> float:
        """两个 bbox（xyxy）的 IoU。"""
        x1 = max(box[0], other[0])
        y1 = max(box[1], other[1])
        x2 = min(box[2], other[2])
        y2 = min(box[3], other[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = (box[2] - box[0]) * (box[3] - box[1])
        area_b = (other[2] - other[0]) * (other[3] - other[1])
        union = area_a + area_b - inter
        return inter / max(union, 1e-6)

    def _compute_hand_zone(
        self,
        person_box: Optional[tuple],
        face_box: tuple,
        frame_shape: Tuple[int, ...],
    ) -> Optional[tuple]:
        """计算手部活跃区：person 框上半身核心区域，face 下方扩展兜底。

        与 Model B 的推理 ROI（头肩胸大范围）刻意不同——
        这里是判定"手在方向盘/胸前活动"的核心小区域，
        避免"检出即落入 ROI"的循环论证。
        """
        h, w = frame_shape[:2]
        cfg = self.config

        if person_box is not None:
            px1, py1, px2, py2 = person_box
            pw = max(px2 - px1, 1.0)
            ph = max(py2 - py1, 1.0)
            inset = pw * cfg.hand_zone_x_inset
            x1 = max(0, px1 + inset)
            x2 = min(w, px2 - inset)
            y1 = py1 + ph * cfg.hand_zone_body_top
            y2 = py1 + ph * cfg.hand_zone_body_bottom
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)

        # 兜底：face 下方扩展区域
        fx1, fy1, fx2, fy2 = face_box
        fw = max(fx2 - fx1, 1.0)
        fh = max(fy2 - fy1, 1.0)
        x1 = max(0, fx1 - 0.5 * fw)
        x2 = min(w, fx2 + 0.5 * fw)
        y1 = min(h, fy2)
        y2 = min(h, fy2 + 1.5 * fh)
        if x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2)

        return None

    # ------------------------------------------------------------
    # 只读属性（供 pipeline metrics / GUI 可视化）
    # ------------------------------------------------------------

    @property
    def last_features(self) -> Dict[str, dict]:
        """本帧每类行为的几何特征明细。"""
        return dict(self._last_features)

    @property
    def last_verdicts(self) -> Dict[int, str]:
        """本帧行为框索引 → 判定（VERIFIED/REJECTED/PENDING）。"""
        return dict(self._last_verdicts)


# ============================================================
# INNO-3 扩展（2026-10-07）：Model A 哈欠几何验证（mouth_open）
# ------------------------------------------------------------
# 目标：区分「哈欠的大张嘴」与「说话/低语的宽扁张嘴」——置信度维度上
# 二者同分布，只有几何形状能分开。设计与标定协议见本段注释，
# 阈值依据见 config.yaml mouth_open 注释（原标定素材与文档已清理）
#
# 与上方 GeometryVerifier 的关键语义差异（勿混用）：
# - 行为框的 PENDING 是「几何看不准」→ 中性（不清零不累计）；
# - 嘴框的「有框但形状不符」是**主动负证据**（检测器宣称张嘴、几何说
#   不是哈欠）→ 清零。若照抄中性，连续说话时形状帧全中性，只要张嘴
#   瞬间 2 帧 VERIFIED 即锁存整段说话——压制目标落空。
# - 反向补偿：新 Model A mouth_open recall 仅 0.42（真哈欠约六成帧无框），
#   「无检出」按中性桥接（absent_reset_sec 内不清零），否则真哈欠被切碎。
# ============================================================

class MouthVerdict(Enum):
    """单帧嘴框判定结果。"""

    VERIFIED = "verified"        # 哈欠形状达标（正证据）
    SHAPE_FAIL = "shape_fail"    # 有框但形状不符——说话型/开合过渡（负证据）
    REJECTED = "rejected"        # 位置门 / 香烟联动否决（强负证据）


#: GUI 展示映射：SHAPE_FAIL 显示为 PENDING（橙色「观察中」——检出但未确认为
#: 哈欠）。render_detections 只认 VERIFIED/REJECTED/PENDING 三种字符串。
_MOUTH_DISPLAY: Dict[MouthVerdict, str] = {
    MouthVerdict.VERIFIED: "VERIFIED",
    MouthVerdict.SHAPE_FAIL: "PENDING",
    MouthVerdict.REJECTED: "REJECTED",
}


@dataclass
class MouthGeometryConfig:
    """哈欠几何验证配置（config.yaml -> geometry_verification.mouth_open）。

    enabled 缺省 False：config 缺整个子段时 = 不启用（安全默认，新部署
    不漂移）；config.yaml 中显式置 true 才生效。
    """

    enabled: bool = False
    # 形状阈值（2026-10-07 标定视频实测分布 + 用户拍板微调，依据见 config.yaml mouth_open 注释）：
    # 非哈欠段（低语/略张嘴）h_ratio 全部 ≤0.24、MAR p90 ≤1.12（最大 1.15）；
    # 哈欠段 h_ratio 中位 0.59~0.66、MAR 中位 1.24~1.81。
    # 分布间隙冻结 0.25/1.15 后，按用户要求微调收紧至 0.26/1.20（负样本
    # 最大值原贴着阈值走，收紧留裕量；三段验证视频复测确认召回无实质损失）。
    # 注意：初版常识值 0.45/0.12 被标定否决——本模型嘴框天然含下颌、偏高。
    mar_threshold: float = 1.20            # 嘴框高/宽门槛
    height_face_ratio: float = 0.26        # 嘴框高/脸高门槛（与上条 OR，主判据）
    center_xy_tolerance: float = 0.10      # 位置门 x 容差（占脸宽，FP16 抖动兜底）
    cig_mouth_iou_threshold: float = 0.10  # 香烟框与嘴框 IoU 超此值 → 抽烟动作，驳回
    min_verified_frames: int = 2           # 确认帧数下限（防单帧形状尖峰）
    min_verified_sec: float = 0.20         # 确认时长下限（时间制，帧率自适应）
    absent_reset_sec: float = 0.5          # 连续无检出超过此值才清零（短漏检桥接）

    @classmethod
    def from_config(cls, config: dict) -> "MouthGeometryConfig":
        g = config.get("geometry_verification", {}).get("mouth_open", {})
        return cls(
            enabled=bool(g.get("enabled", False)),
            mar_threshold=float(g.get("mar_threshold", 1.15)),
            height_face_ratio=float(g.get("height_face_ratio", 0.25)),
            center_xy_tolerance=float(g.get("center_xy_tolerance", 0.10)),
            cig_mouth_iou_threshold=float(g.get("cig_mouth_iou_threshold", 0.10)),
            min_verified_frames=int(g.get("min_verified_frames", 2)),
            min_verified_sec=float(g.get("min_verified_sec", 0.20)),
            absent_reset_sec=float(g.get("absent_reset_sec", 0.5)),
        )


class MouthGeometryVerifier:
    """哈欠几何验证器（每清晰帧取最高置信度 mouth_open 框，纯 bbox 运算）。

    判据（优先级从高到低，详见对照版计划书 §2.1）：
    ① 位置门：嘴框中心在脸框内（x ±容差，y 在脸框 y 带内）——粗粒度合理性
       检查（防下颌以下/画面别处的gross误检）→ REJECTED。
       ⚠️ 原设计的「下半区 45% 线」已于 2026-10-07 标定撤销：深哈欠时头后仰、
       脸框退化（实测 312px → 171px，上脸丢失、eyes=None），45% 线反而压到
       嘴中心上方，把哈欠最深的帧全部否决。防眼区误检的职责由形状门承担
       （本模型实测眼睛框 h/face≈0.08、h/w≈0.58，离 0.25/1.15 门槛差 3 倍）
    ② 香烟联动：报警层已认定香烟使用中（与 pipeline 的 is_cigarette 同口径，
       由调用方传入）且烟框与嘴框 IoU 达标 → 抽烟动作非哈欠 → REJECTED
    ③ 形状判据：MAR = 嘴高/嘴宽 ≥ mar_threshold 或 嘴高/脸高 ≥
       height_face_ratio（OR——两种尺度任一达标即哈欠形状）→ VERIFIED
    ④ 其余（宽扁 = 说话型/开合过渡）→ SHAPE_FAIL

    连续确认语义（与 GeometryVerifier 刻意不同，见模块头注释）：
    - VERIFIED → 计数 +1；SHAPE_FAIL / REJECTED → 清零（负证据）；
    - 无检出（ABSENT）→ 中性桥接，连续超过 absent_reset_sec 才清零
      （mouth_open recall 0.42，无桥接会把真哈欠切碎）；
    - 确认 = 计数 ≥ max(min_verified_frames, round(min_verified_sec×fps))。
    """

    def __init__(self, config: MouthGeometryConfig):
        self.config = config
        self.reset()

    # ------------------------------------------------------------
    # 状态管理
    # ------------------------------------------------------------

    def reset(self) -> None:
        """清空跨帧状态（切换视频源 / 重新校准时调用）。"""
        self._run: int = 0
        self._absent_since: Optional[float] = None
        self._last_verdicts: Dict[int, str] = {}
        self._last_features: Dict[str, dict] = {}

    # ------------------------------------------------------------
    # 主接口
    # ------------------------------------------------------------

    def verify(
        self, result, now: float, fps: float = 30.0,
        cigarette_smoking: bool = False,
        cigarette_box: Optional[tuple] = None,
    ) -> Dict[str, bool]:
        """验证一帧的嘴框。

        Args:
            result: 合并后的 DetectionResult（face_roi + mouth_open 框）。
            now: 当前帧时间戳（秒）——无检出（ABSENT）桥接计时用，只消费相对
                差值：管线传 time.time()（与 temporal 引擎同基），诊断脚本
                可传视频时间轴。
                注：face 丢失分支不走桥接（硬 fail-closed）。2026-10-07 标定
                视频实测「有嘴框但无脸」0/1436 帧——脸丢失时嘴检出总是同时
                消失，真实数据下脸丢失帧全部落入 ABSENT 桥接，本分支为理论
                路径（outputs/face_loss_stats.py 可复测）。
            fps: 当前实际帧率（确认时长下限按帧率换算；0/None 回退 30）。
            cigarette_smoking: 本帧香烟是否处于「使用中」（与 pipeline 的
                is_cigarette 同口径——几何 VERIFIED 或 即报模式贴脸）。
            cigarette_box: 最高置信度香烟框 xyxy；无检出传 None。

        Returns:
            {"mouth_open": bool} —— 几何验证后的哈欠信号。
        """
        # 功能关闭：透传现行为（置信度过阈即哈欠），不做逐框判定
        if not self.config.enabled:
            self._last_verdicts = {}
            self._last_features = {}
            return {"mouth_open": True}

        self._last_verdicts = {}
        self._last_features = {}

        # 每帧只判最高置信度嘴框（与行为验证器单槽跟踪同哲学）
        best_idx: Optional[int] = None
        best_box: Optional[tuple] = None
        best_conf = -1.0
        for i in range(len(result.boxes)):
            cid = int(result.class_ids[i])
            name = (result.class_names[cid]
                    if 0 <= cid < len(result.class_names) else None)
            if name == "mouth_open" and result.scores[i] > best_conf:
                best_conf = float(result.scores[i])
                best_idx = i
                best_box = tuple(float(v) for v in result.boxes[i])

        if best_box is None:
            # ABSENT：无证据（含漏检）→ 中性桥接；连续超时才清零
            if self._absent_since is None:
                self._absent_since = now
            elif now - self._absent_since > self.config.absent_reset_sec:
                self._run = 0
            return {"mouth_open": self._confirmed(fps)}

        self._absent_since = None  # 有检出，重置无检出计时

        face = result.face_roi
        if face is None:
            # fail-closed：有框但无参照，不验证不确认（宁可不报，不误报）。
            # 标定视频实测 0/1436 帧触发（脸丢失帧均无嘴检出，落 ABSENT 桥接）
            self._run = 0
            self._last_verdicts[best_idx] = _MOUTH_DISPLAY[MouthVerdict.REJECTED]
            return {"mouth_open": False}

        verdict, feat = self._judge_box(
            best_box, face, cigarette_smoking, cigarette_box)
        self._last_verdicts[best_idx] = _MOUTH_DISPLAY[verdict]
        self._last_features["mouth_open"] = feat

        if verdict is MouthVerdict.VERIFIED:
            self._run += 1
        else:
            # SHAPE_FAIL（说话型负证据）与 REJECTED（位置/烟联动）均清零
            self._run = 0
        return {"mouth_open": self._confirmed(fps)}

    # ------------------------------------------------------------
    # 几何判定
    # ------------------------------------------------------------

    def _judge_box(
        self,
        box: tuple,
        face_box: tuple,
        cigarette_smoking: bool,
        cigarette_box: Optional[tuple],
    ) -> Tuple[MouthVerdict, dict]:
        """单框判定。返回 (verdict, features)。"""
        bx1, by1, bx2, by2 = (float(v) for v in box)
        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        fx1, fy1, fx2, fy2 = (float(v) for v in face_box)
        fw = max(fx2 - fx1, 1.0)
        fh = max(fy2 - fy1, 1.0)
        tol_x = fw * self.config.center_xy_tolerance

        # ① 位置门：中心 x 在脸框 ±容差内，y 在脸框 y 带内（无比例线）。
        #    2026-10-07 标定撤销原「下半区 45% 线」：深哈欠时头后仰、脸框
        #    退化（实测高 312→171px，上脸丢失），任何固定比例的 y 线都会压到
        #    嘴中心上方误杀最强证据帧（标定视频 148 个 REJECTED 全在哈欠段）。
        #    眼区误检由形状门拦（实测眼睛框 h/face≈0.08 << 0.25 门槛）。
        position_ok = (
            (fx1 - tol_x) <= bcx <= (fx2 + tol_x)
            and fy1 <= bcy <= fy2
        )

        # ② 香烟联动：报警层认定使用中 且 烟框与嘴框重叠 → 抽烟动作非哈欠
        iou_cig = (self._iou(box, cigarette_box)
                   if cigarette_box is not None else 0.0)
        cig_link = (cigarette_smoking
                    and iou_cig >= self.config.cig_mouth_iou_threshold)

        mouth_w = max(bx2 - bx1, 1.0)
        mouth_h = max(by2 - by1, 1.0)
        mar = mouth_h / mouth_w
        h_ratio = mouth_h / fh

        if not position_ok or cig_link:
            verdict = MouthVerdict.REJECTED
        elif (mar >= self.config.mar_threshold
                or h_ratio >= self.config.height_face_ratio):
            verdict = MouthVerdict.VERIFIED
        else:
            verdict = MouthVerdict.SHAPE_FAIL

        feat = {
            "mar": round(mar, 3),
            "height_face_ratio": round(h_ratio, 3),
            "iou_cigarette": round(iou_cig, 4),
            "position_ok": position_ok,
            "cig_link": cig_link,
            "verdict": _MOUTH_DISPLAY[verdict],
        }
        return verdict, feat

    def _confirmed(self, fps: float) -> bool:
        """连续 VERIFIED 计数是否达到帧数/时长双下限（帧率换算）。"""
        eff = fps if fps and fps > 0 else 30.0
        required = max(self.config.min_verified_frames,
                       round(self.config.min_verified_sec * eff))
        return self._run >= required

    @staticmethod
    def _iou(box: tuple, other: tuple) -> float:
        """两个 bbox（xyxy）的 IoU。"""
        x1 = max(box[0], other[0])
        y1 = max(box[1], other[1])
        x2 = min(box[2], other[2])
        y2 = min(box[3], other[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = (box[2] - box[0]) * (box[3] - box[1])
        area_b = (other[2] - other[0]) * (other[3] - other[1])
        union = area_a + area_b - inter
        return inter / max(union, 1e-6)

    # ------------------------------------------------------------
    # 只读属性（供 pipeline metrics / diag 脚本 / GUI 可视化）
    # ------------------------------------------------------------

    @property
    def last_features(self) -> Dict[str, dict]:
        """本帧嘴框几何特征明细。"""
        return dict(self._last_features)

    @property
    def last_verdicts(self) -> Dict[int, str]:
        """本帧嘴框索引 → 展示判定（VERIFIED/PENDING/REJECTED）。"""
        return dict(self._last_verdicts)

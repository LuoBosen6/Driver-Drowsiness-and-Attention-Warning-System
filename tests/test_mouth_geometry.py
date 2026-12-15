"""
INNO-3 扩展：哈欠几何验证（mouth_open）—— 单元与接线测试。

覆盖 src/geometry_verifier.py 新增的 MouthGeometryVerifier 与 pipeline 接线：
- 位置门：额/眼部、下颌以下高置信嘴框 → REJECTED
- 形状判据 OR 语义：MAR 达标或 嘴高/脸高 达标 → VERIFIED
- 说话型宽扁嘴框 → SHAPE_FAIL（显示为 PENDING），且**清零计数**（负证据）
- ABSENT（无检出）中性桥接（mouth_open recall 0.42 的漏检容错），
  连续 absent > absent_reset_sec 才清零
- 香烟联动：smoking + 烟嘴重叠 → REJECTED；不重叠 / 未在使用 → 不误伤
- 无 face_roi → fail-closed；enabled=False / config 缺子段 → 透传
- 确认平滑：帧数/时长双下限（帧率换算）、单帧尖峰不确认
- 管线接线：说话型高置信张嘴不计入 temporal 历史（红→绿门）、
  香烟即报联动、box_verdicts 合并、metrics 键
- 行为文案：几何未通过的嘴框不再配「哈欠」（run.py _build_behavior_str）

不加载 ONNX 模型（管线测试 mock detector.detect_frame）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult
from src.geometry_verifier import (
    MouthGeometryConfig,
    MouthGeometryVerifier,
)
from src.pipeline import DetectionPipeline

MERGED_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open",
                  "person", "phone", "cigarette"]
# 类别索引（与 MERGED_CLASSES 一致）
FACE, EYE_CLOSED, MOUTH_OPEN, EYE_OPEN, PERSON, PHONE, CIGARETTE = range(7)

# 固定坐标系（帧 640×480，与 test_geometry_verifier 同款脸框）
FRAME_SHAPE = (480, 640, 3)
FACE_ROI = (270, 150, 370, 280)   # 宽 100 高 130，中心 (320, 215)
# 手算参照（fh=130, fw=100, tol=0.10）：
#   位置门 y 下限 = 150 + 0.45×130 = 208.5；y 上限 = 280 + 13 = 293
#   位置门 x 范围 = 270−13 .. 370+13 = [257, 383]
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# ---- 各形状的嘴框（判据均可手算复核；阈值 = 2026-10-07 标定+用户微调 1.20/0.26）----
YAWN_BOX = (300.0, 215.0, 340.0, 275.0)
#   中心 (320,245)✓ | MAR = 60/40 = 1.5 ≥1.20 ✓ | 嘴高/脸高 = 60/130 ≈ 0.46 ≥0.26 ✓
MAR_ONLY_BOX = (310.0, 215.0, 330.0, 241.0)
#   中心 (320,228)✓ | MAR = 26/20 = 1.30 ≥1.20 ✓ | 比例 = 26/130 = 0.20 <0.26（仅 MAR 达标）
RATIO_ONLY_BOX = (295.0, 210.0, 345.0, 246.0)
#   中心 (320,228)✓ | MAR = 36/50 = 0.72 <1.20 | 比例 = 36/130 ≈ 0.277 ≥0.26 ✓（仅比例达标）
SPEECH_BOX = (295.0, 215.0, 365.0, 230.0)
#   中心 (330,222.5)✓ | MAR = 15/70 ≈ 0.214 <1.20 | 比例 = 15/130 ≈ 0.115 <0.26 → SHAPE_FAIL
EYE_REGION_BOX = (310.0, 175.0, 328.0, 185.0)
#   眼区误检框（按本模型实测眼睛几何构造：h/face = 10/130 ≈ 0.077、h/w ≈ 0.56，
#   见 config.yaml mouth_open 段注释）——位置门放行（y 带内），形状门 SHAPE_FAIL
BELOW_CHIN_BOX = (300.0, 290.0, 340.0, 320.0)
#   中心 (320,305) > 脸框下缘 280 → 位置门 REJECTED（y 带兜 gross 误检）
CIG_OVERLAP = (295.0, 220.0, 345.0, 270.0)
#   与 YAWN_BOX 交集 40×50=2000，并集 2500+2400−2000=2900 → IoU ≈ 0.69 ≥ 0.10
CIG_FAR = (400.0, 300.0, 440.0, 340.0)
#   与嘴框无重叠，IoU = 0


def _make_verifier(**overrides) -> MouthGeometryVerifier:
    """构造启用状态的 MouthGeometryVerifier，可覆盖默认配置。"""
    cfg_dict = {
        "enabled": True,
        "mar_threshold": 1.20,
        "height_face_ratio": 0.26,
        "center_xy_tolerance": 0.10,
        "cig_mouth_iou_threshold": 0.10,
        "min_verified_frames": 2,
        "min_verified_sec": 0.20,
        "absent_reset_sec": 0.5,
    }
    cfg_dict.update(overrides)
    return MouthGeometryVerifier(MouthGeometryConfig(**cfg_dict))


def _result(boxes, scores, cls_ids, face_roi=FACE_ROI):
    """构造合并后的 DetectionResult（默认带主脸参照）。"""
    return DetectionResult(
        boxes=np.array(boxes, dtype=np.float64),
        scores=np.array(scores, dtype=np.float64),
        class_ids=np.array(cls_ids, dtype=np.int32),
        class_names=MERGED_CLASSES,
        face_roi=face_roi,
    )


def _mouth_result(box, conf=0.9, face_roi=FACE_ROI):
    """单嘴框结果。"""
    return _result([list(box)], [conf], [MOUTH_OPEN], face_roi=face_roi)


def _empty_mouth_result(face_roi=FACE_ROI):
    """无 mouth_open 检出（ABSENT 帧）。"""
    return _result([], [], [], face_roi=face_roi)


# ═══════════════════════════════════════════════════════════════
# 判据①：位置门
# ═══════════════════════════════════════════════════════════════

class TestPositionGate:
    """位置门 = x ±容差 + y 在脸框 y 带内（无比例线）。

    2026-10-07 标定撤销原「下半区 45% 线」：深哈欠头后仰、脸框退化
    （实测 312→171px、上脸丢失），固定比例 y 线会压到嘴中心上方误杀
    最强证据帧；防眼区误检由形状门承担（实测眼睛框 h/face≈0.08）。
    """

    def test_eye_region_misdetect_stopped_by_shape(self):
        """眼区「嘴框」按实测眼睛几何（h/face≈0.08）→ 形状门 SHAPE_FAIL。

        位置门放行（y 带内），拦截面移交形状门——45% 线撤销后的新契约。
        """
        v = _make_verifier()
        for i in range(5):
            flags = v.verify(_mouth_result(EYE_REGION_BOX, 0.95),
                             now=i * 0.1, fps=10.0)
            assert not flags["mouth_open"], f"第 {i} 帧眼部误检不应确认"
        assert v.last_features["mouth_open"]["position_ok"] is True
        assert v.last_features["mouth_open"]["verdict"] == "PENDING"

    def test_below_chin_rejected_by_y_band(self):
        """下颌以下的 gross 误检（中心超脸框下缘）→ 位置门 REJECTED。"""
        v = _make_verifier()
        flags = v.verify(_mouth_result(BELOW_CHIN_BOX, 0.9),
                         now=0.0, fps=10.0)
        assert not flags["mouth_open"]
        assert v.last_features["mouth_open"]["position_ok"] is False
        assert "REJECTED" in v.last_verdicts.values()

    def test_deep_yawn_degenerate_face_still_verified(self):
        """回归（标定主修复）：深哈欠 + 退化脸框（上脸丢失）不被 y 线误杀。

        按标定实测构造：脸框 312→171px（上脸丢失、眼睛框消失），嘴框
        几乎顶到脸框上缘——45% 线曾把这类最强证据帧全部否决。
        """
        v = _make_verifier()
        degenerate_face = (628.0, 470.0, 818.0, 641.0)   # 实测 t=12.5s
        deep_mouth = (679.0, 473.0, 760.0, 578.0)        # 实测同帧嘴框
        r = _result([list(degenerate_face), list(deep_mouth)],
                    [0.9, 0.9], [FACE, MOUTH_OPEN],
                    face_roi=degenerate_face)
        f1 = v.verify(r, now=0.0, fps=10.0)
        f2 = v.verify(r, now=0.1, fps=10.0)
        assert v.last_features["mouth_open"]["position_ok"] is True
        assert v.last_features["mouth_open"]["verdict"] == "VERIFIED"
        assert f2["mouth_open"], "深哈欠（退化脸框）第 2 帧应确认"


# ═══════════════════════════════════════════════════════════════
# 判据③：形状 OR 语义
# ═══════════════════════════════════════════════════════════════

class TestYawnShape:
    """哈欠形状（竖长大张嘴）→ VERIFIED，两种尺度任一达标即可。"""

    def test_tall_mouth_verified_and_confirmed(self):
        """哈欠框：fps=10（确认需 2 帧），第 2 帧输出 True。"""
        v = _make_verifier()
        f1 = v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0)
        assert not f1["mouth_open"], "第 1 帧未满确认下限"
        f2 = v.verify(_mouth_result(YAWN_BOX), now=0.1, fps=10.0)
        assert f2["mouth_open"], "第 2 帧 VERIFIED 应确认"
        assert v.last_features["mouth_open"]["mar"] == pytest.approx(1.5, abs=0.01)

    def test_mar_only_semantics(self):
        """MAR 达标但嘴高/脸高不足 → VERIFIED（OR 语义）。"""
        v = _make_verifier()
        v.verify(_mouth_result(MAR_ONLY_BOX), now=0.0, fps=10.0)
        flags = v.verify(_mouth_result(MAR_ONLY_BOX), now=0.1, fps=10.0)
        assert flags["mouth_open"], "仅 MAR 达标应 VERIFIED"
        assert v.last_features["mouth_open"]["height_face_ratio"] < 0.26

    def test_ratio_only_semantics(self):
        """嘴高/脸高达标但 MAR 不足 → VERIFIED（OR 语义）。"""
        v = _make_verifier()
        v.verify(_mouth_result(RATIO_ONLY_BOX), now=0.0, fps=10.0)
        flags = v.verify(_mouth_result(RATIO_ONLY_BOX), now=0.1, fps=10.0)
        assert flags["mouth_open"], "仅比例达标应 VERIFIED"
        assert v.last_features["mouth_open"]["mar"] < 1.20


# ═══════════════════════════════════════════════════════════════
# 判据④：说话型 SHAPE_FAIL（负证据，清零）
# ═══════════════════════════════════════════════════════════════

class TestSpeechShape:
    """宽扁嘴框（说话型）→ SHAPE_FAIL（显示 PENDING），持续不确认。"""

    def test_wide_flat_never_confirmed(self):
        """说话型连续 6 帧（约一段语句）不确认。"""
        v = _make_verifier()
        for i in range(6):
            flags = v.verify(_mouth_result(SPEECH_BOX, 0.9),
                             now=i * 0.1, fps=10.0)
            assert not flags["mouth_open"], f"说话型第 {i} 帧不应确认"
        assert "PENDING" in v.last_verdicts.values(), (
            f"SHAPE_FAIL 应显示为 PENDING，实际 {v.last_verdicts}")

    def test_shape_fail_resets_run(self):
        """VER,VER(确认) → SHAPE_FAIL 清零 → 单帧 VER 不足再确认。

        与行为验证器 PENDING 中性的关键差异：形状不符是负证据。
        """
        v = _make_verifier()
        assert not v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0)["mouth_open"]
        assert v.verify(_mouth_result(YAWN_BOX), now=0.1, fps=10.0)["mouth_open"]
        # SHAPE_FAIL 清零
        assert not v.verify(_mouth_result(SPEECH_BOX), now=0.2, fps=10.0)["mouth_open"]
        # 单帧 VERIFIED 不再确认（旧中性语义此处 run=2 会立即再确认）
        assert not v.verify(_mouth_result(YAWN_BOX), now=0.3, fps=10.0)["mouth_open"]

    def test_speech_bout_duty_zero(self):
        """模拟说话段（偶发张大瞬间的序列）：整个语段 0 确认。"""
        v = _make_verifier()
        seq = [YAWN_BOX, SPEECH_BOX, SPEECH_BOX, YAWN_BOX, SPEECH_BOX,
               SPEECH_BOX, SPEECH_BOX, YAWN_BOX, SPEECH_BOX]
        confirmed = 0
        for i, box in enumerate(seq):
            flags = v.verify(_mouth_result(box, 0.9), now=i * 0.1, fps=10.0)
            confirmed += bool(flags["mouth_open"])
        assert confirmed == 0, f"说话段确认帧应≈0，实得 {confirmed}"


# ═══════════════════════════════════════════════════════════════
# 无 face_roi —— fail-closed
# ═══════════════════════════════════════════════════════════════

class TestNoFace:
    """无脸参照不验证不确认（宁可不报，不误报）。"""

    def test_no_face_fail_closed(self):
        v = _make_verifier()
        for i in range(5):
            flags = v.verify(_mouth_result(YAWN_BOX, 0.95, face_roi=None),
                             now=i * 0.1, fps=10.0)
            assert not flags["mouth_open"]
        assert "REJECTED" in v.last_verdicts.values()


# ═══════════════════════════════════════════════════════════════
# 禁用 / 缺省 —— 透传现行为
# ═══════════════════════════════════════════════════════════════

class TestDisabledPassthrough:
    """enabled=False 时恒 True（回归保护：等价现行为）。"""

    def test_disabled_passthrough_true(self):
        v = _make_verifier(enabled=False)
        # 说话型 + 眼部误检：关掉验证后一律透传 True
        for box in (SPEECH_BOX, EYE_REGION_BOX):
            flags = v.verify(_mouth_result(box), now=0.0, fps=10.0)
            assert flags["mouth_open"], "禁用时应透传 True"
        assert v.last_verdicts == {}, "禁用时不应有逐框判定"

    def test_missing_config_section_defaults_off(self):
        """config 无 mouth_open 子段 → enabled 缺省 False（新部署不漂移）。"""
        cfg = MouthGeometryConfig.from_config({})
        assert cfg.enabled is False
        cfg2 = MouthGeometryConfig.from_config({"geometry_verification": {}})
        assert cfg2.enabled is False
        v = MouthGeometryVerifier(cfg)
        flags = v.verify(_mouth_result(SPEECH_BOX), now=0.0, fps=10.0)
        assert flags["mouth_open"], "缺省关闭应透传 True"


# ═══════════════════════════════════════════════════════════════
# 判据②：香烟联动（与 pipeline is_cigarette 同口径入参）
# ═══════════════════════════════════════════════════════════════

class TestCigaretteLinkage:
    """香烟使用中且烟框与嘴框重叠 → 抽烟动作非哈欠 → REJECTED。"""

    def test_smoking_overlap_rejected(self):
        v = _make_verifier()
        for i in range(5):
            flags = v.verify(_mouth_result(YAWN_BOX),
                             now=i * 0.1, fps=10.0,
                             cigarette_smoking=True,
                             cigarette_box=CIG_OVERLAP)
            assert not flags["mouth_open"], "烟嘴重叠时哈欠应被驳回"
        assert "REJECTED" in v.last_verdicts.values()

    def test_smoking_no_overlap_not_rejected(self):
        """香烟在手（远离嘴）不误伤正常哈欠判定。"""
        v = _make_verifier()
        v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0,
                 cigarette_smoking=True, cigarette_box=CIG_FAR)
        flags = v.verify(_mouth_result(YAWN_BOX), now=0.1, fps=10.0,
                         cigarette_smoking=True, cigarette_box=CIG_FAR)
        assert flags["mouth_open"], "烟不重叠不应驳回哈欠"

    def test_not_smoking_overlap_ok(self):
        """烟框重叠但本帧未判定为使用中 → 不联动（口径同 is_cigarette）。"""
        v = _make_verifier()
        v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0,
                 cigarette_smoking=False, cigarette_box=CIG_OVERLAP)
        flags = v.verify(_mouth_result(YAWN_BOX), now=0.1, fps=10.0,
                         cigarette_smoking=False, cigarette_box=CIG_OVERLAP)
        assert flags["mouth_open"]


# ═══════════════════════════════════════════════════════════════
# 确认平滑：帧数/时长双下限 + ABSENT 桥接
# ═══════════════════════════════════════════════════════════════

class TestSmoothing:
    """确认平滑与漏检桥接（mouth_open recall 0.42 的容错核心）。"""

    def test_single_spike_not_confirmed(self):
        """单帧 VERIFIED 尖峰（中间隔 ABSENT 与 SHAPE_FAIL）→ 不确认。"""
        v = _make_verifier()
        assert not v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0)["mouth_open"]
        assert not v.verify(_empty_mouth_result(), now=0.1, fps=10.0)["mouth_open"]
        assert not v.verify(_mouth_result(SPEECH_BOX), now=0.2, fps=10.0)["mouth_open"]
        assert not v.verify(_mouth_result(YAWN_BOX), now=0.3, fps=10.0)["mouth_open"]

    def test_absent_bridging_keeps_run(self):
        """哈欠中漏检 1 帧（<absent_reset_sec）：ABSENT 中性桥接不清零。

        契约来源：新 Model A mouth_open recall 仅 0.42，真哈欠约六成帧无框；
        无桥接会把真哈欠切碎（对照版计划书 §2.3）。
        """
        v = _make_verifier()
        f1 = v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0)
        assert not f1["mouth_open"], "第 1 帧 run=1 未满下限"
        f2 = v.verify(_empty_mouth_result(), now=0.1, fps=10.0)
        assert not f2["mouth_open"], "ABSENT 桥接帧 run 保持 1"
        f3 = v.verify(_mouth_result(YAWN_BOX), now=0.2, fps=10.0)
        assert f3["mouth_open"], "桥接后第 2 个 VERIFIED 帧（run=2）应确认"

    def test_absent_timeout_resets(self):
        """连续无检出超 absent_reset_sec（0.5s）→ 清零（嘴确实闭上了）。"""
        v = _make_verifier()
        v.verify(_mouth_result(YAWN_BOX), now=0.0, fps=10.0)
        assert v.verify(_mouth_result(YAWN_BOX), now=0.1, fps=10.0)["mouth_open"]
        # ABSENT 从 t=0.2 起：0.2~0.7 桥接内（<0.5s）保持已确认状态
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            flags = v.verify(_empty_mouth_result(), now=t, fps=10.0)
            assert flags["mouth_open"], f"t={t}：桥接期内应保持确认"
        # t=0.8：0.8−0.2=0.6 > 0.5 → 清零
        flags = v.verify(_empty_mouth_result(), now=0.8, fps=10.0)
        assert not flags["mouth_open"], "超时后应清零"
        # 重新累积：单帧 VERIFIED 不足再确认
        flags = v.verify(_mouth_result(YAWN_BOX), now=0.9, fps=10.0)
        assert not flags["mouth_open"], "清零后单帧不应确认"

    def test_time_based_required_fps30(self):
        """30fps：时长下限 0.20s → 需 6 帧（防高帧率去抖缩水）。"""
        v = _make_verifier()
        for i in range(5):
            assert not v.verify(_mouth_result(YAWN_BOX),
                                now=i / 30.0, fps=30.0)["mouth_open"]
        assert v.verify(_mouth_result(YAWN_BOX), now=5 / 30.0, fps=30.0)["mouth_open"]

    def test_fps_zero_falls_back_to_30(self):
        """fps=0（启动初期 FPSMeter 未就绪）按 30fps 处理，不崩溃。"""
        v = _make_verifier()
        for i in range(5):
            assert not v.verify(_mouth_result(YAWN_BOX),
                                now=i * 0.1, fps=0.0)["mouth_open"]
        assert v.verify(_mouth_result(YAWN_BOX), now=0.5, fps=0.0)["mouth_open"]


# ═══════════════════════════════════════════════════════════════
# FP16 ±1px 边界容差
# ═══════════════════════════════════════════════════════════════

class TestBoundaryTolerance:
    """小嘴框坐标 ±1px 抖动不翻转判定（FP16 量化 ±0.5px + 检测抖动）。"""

    def test_mar_only_box_jitter_stable(self):
        """基准框 20×28（MAR=1.40，仅 MAR 达标）：各轴 ±2px 仍 VERIFIED。

        手算：高 26~30 / 宽 18~22 → MAR 1.27~1.56 全 ≥1.20；
        嘴高/脸高 = 26~30/130 = 0.20~0.231 全 <0.26（不会经 OR 侧翻成达标）。
        """
        v = _make_verifier()
        base = [310.0, 215.0, 330.0, 243.0]
        variants = [
            base,
            [310.0, 215.0, 330.0, 245.0],   # 高 +2
            [310.0, 215.0, 330.0, 241.0],   # 高 −2
            [310.0, 215.0, 332.0, 243.0],   # 宽 +2
            [310.0, 215.0, 328.0, 243.0],   # 宽 −2
            [309.0, 215.0, 329.0, 243.0],   # 中心 x −1
            [311.0, 215.0, 331.0, 243.0],   # 中心 x +1
        ]
        for i, box in enumerate(variants):
            v.verify(_mouth_result(box), now=i * 0.1, fps=10.0)
            assert v.last_features["mouth_open"]["verdict"] == "VERIFIED", (
                f"抖动用例 {i}（box={box}）应保持 VERIFIED，"
                f"实际 {v.last_features['mouth_open']}")


# ═══════════════════════════════════════════════════════════════
# 多框：只判最高置信度
# ═══════════════════════════════════════════════════════════════

class TestMultiBoxHighestConf:
    """同帧两个 mouth_open 框只判最高置信者（单槽，与行为验证器一致）。"""

    def test_highest_conf_judged(self):
        """高置信说话框（0.9）+ 低置信哈欠框（0.5）→ 按说话框判定。"""
        v = _make_verifier()
        r = _result([list(YAWN_BOX), list(SPEECH_BOX)],
                    [0.5, 0.9], [MOUTH_OPEN, MOUTH_OPEN])
        for i in range(4):
            flags = v.verify(r, now=i * 0.1, fps=10.0)
            assert not flags["mouth_open"], "应按高置信说话框判定"
        assert len(v.last_verdicts) == 1, "只应有最高置信框的判定记录"
        assert v.last_features["mouth_open"]["mar"] == pytest.approx(0.214, abs=0.01)

    def test_order_irrelevant(self):
        """框顺序对调不改变判定对象。"""
        v = _make_verifier()
        r = _result([list(SPEECH_BOX), list(YAWN_BOX)],
                    [0.9, 0.5], [MOUTH_OPEN, MOUTH_OPEN])
        v.verify(r, now=0.0, fps=10.0)
        assert v.last_features["mouth_open"]["verdict"] == "PENDING"


# ═══════════════════════════════════════════════════════════════
# 真实 config.yaml 解析
# ═══════════════════════════════════════════════════════════════

class TestConfigParsing:
    """接线用例：真实 config.yaml 的 mouth_open 子段正确解析。"""

    def test_from_real_config(self):
        import yaml
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = MouthGeometryConfig.from_config(config)
        assert cfg.enabled is True
        assert cfg.mar_threshold == pytest.approx(1.20)
        assert cfg.height_face_ratio == pytest.approx(0.26)
        assert cfg.center_xy_tolerance == pytest.approx(0.10)
        assert cfg.cig_mouth_iou_threshold == pytest.approx(0.10)
        assert cfg.min_verified_frames == 2
        assert cfg.min_verified_sec == pytest.approx(0.20)
        assert cfg.absent_reset_sec == pytest.approx(0.5)


# ═══════════════════════════════════════════════════════════════
# 管线级接线（mock detect_frame，读真实 config.yaml）
# ═══════════════════════════════════════════════════════════════

def _load_config():
    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    # 噪声帧 Laplacian 方差极高本就判清晰，显式关掉模糊拒帧消掉变量
    config.setdefault("motion_blur", {})
    config["motion_blur"]["enabled"] = False
    return config


def _make_pipeline(monkeypatch, detect_result, config=None):
    pipeline = DetectionPipeline(config or _load_config())

    def fake_detect(frame, run_model_b=True):
        return detect_result

    monkeypatch.setattr(pipeline.detector, "detect_frame", fake_detect)
    return pipeline


def _clear_frame():
    """随机噪声帧。"""
    rng = np.random.default_rng(11)
    return rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)


class TestPipelineWiring:
    """哈欠几何门在 _process_frame 中的实际效果。

    注意：管线测试中 fps_meter 未 tick（fps=0 → 回退 30fps），
    确认下限 = max(2, round(0.20×30)) = 6 帧。
    """

    def test_speech_mouth_never_counted(self, monkeypatch):
        """红→绿门：说话型高置信张嘴不计入 temporal 张嘴历史。

        红（撤掉 575 行 `and mouth_verified`）：0.9 置信全计入 → sum==8；
        绿（本门生效）：SHAPE_FAIL 每帧清零 → sum==0。
        """
        result = _result(
            [list(FACE_ROI), list(SPEECH_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result)
        for _ in range(8):
            pipeline._process_frame(_clear_frame())
        total = sum(m for _, m in pipeline.temporal._mouth_open_history)
        assert total == 0, f"说话型张嘴不应计入历史，实得 {total} 帧"

    def test_yawn_mouth_counted_after_confirm(self, monkeypatch):
        """哈欠框：前 5 帧确认中不计，第 6 帧起计入（30fps 确认下限）。"""
        result = _result(
            [list(FACE_ROI), list(YAWN_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result)
        for _ in range(8):
            pipeline._process_frame(_clear_frame())
        total = sum(m for _, m in pipeline.temporal._mouth_open_history)
        assert total == 3, f"第 6~8 帧确认应计入 3 帧，实得 {total}"

    def test_cigarette_instant_linkage_rejects_mouth(self, monkeypatch):
        """香烟即报模式（贴脸）+ 烟嘴重叠 → 哈欠被联动驳回。

        与 is_cigarette 同口径：cigarette_duration_sec=0（config 现值），
        贴脸信号当帧生效 → is_cigarette=True → smoking 入参 True。
        """
        result = _result(
            [list(FACE_ROI), list(YAWN_BOX), list(CIG_OVERLAP)],
            [0.9, 0.9, 0.75], [FACE, MOUTH_OPEN, CIGARETTE])
        pipeline = _make_pipeline(monkeypatch, result)
        for _ in range(8):
            pipeline._process_frame(_clear_frame())
        total = sum(m for _, m in pipeline.temporal._mouth_open_history)
        assert total == 0, f"抽烟动作不应计入哈欠历史，实得 {total}"

    def test_without_cigarette_same_yawn_counts(self, monkeypatch):
        """对照组：同一哈欠框无香烟 → 正常确认计数（联动不误伤）。"""
        result = _result(
            [list(FACE_ROI), list(YAWN_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result)
        for _ in range(8):
            pipeline._process_frame(_clear_frame())
        total = sum(m for _, m in pipeline.temporal._mouth_open_history)
        assert total == 3

    def test_disabled_pipeline_passthrough(self, monkeypatch):
        """config 关闭 mouth_open → 管线行为与无门完全一致（回归保护）。"""
        config = _load_config()
        config["geometry_verification"]["mouth_open"]["enabled"] = False
        result = _result(
            [list(FACE_ROI), list(SPEECH_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result, config=config)
        for _ in range(8):
            pipeline._process_frame(_clear_frame())
        total = sum(m for _, m in pipeline.temporal._mouth_open_history)
        assert total == 8, "禁用时应透传现行为（纯置信度）"

    def test_metrics_contain_mouth_keys(self, monkeypatch):
        """metrics 新增 mouth_verified / mouth_geo_features（诊断口径）。"""
        result = _result(
            [list(FACE_ROI), list(YAWN_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result)
        seen = []
        pipeline.on_frame = lambda frame, res, state, metrics: seen.append(metrics)
        for _ in range(2):
            pipeline._process_frame(_clear_frame())
        assert len(seen) == 2
        assert "mouth_verified" in seen[0]
        assert "mouth_geo_features" in seen[0]
        assert isinstance(seen[0]["mouth_geo_features"], dict)

    def test_box_verdicts_merged(self, monkeypatch):
        """box_verdicts 合并行为框与嘴框判定：嘴框索引获得 PENDING 展示值。

        赋值发生在 on_frame 推送时（与既有 geometry.last_verdicts 同位置，
        GUI 模式下每帧执行），故需先挂回调。
        """
        result = _result(
            [list(FACE_ROI), list(SPEECH_BOX)], [0.9, 0.9], [FACE, MOUTH_OPEN])
        pipeline = _make_pipeline(monkeypatch, result)
        pipeline.on_frame = lambda frame, res, state, metrics: None
        pipeline._process_frame(_clear_frame())
        assert result.box_verdicts.get(1) == "PENDING", (
            f"嘴框（索引1）应获得 PENDING 展示判定，实际 {result.box_verdicts}")


# ═══════════════════════════════════════════════════════════════
# 行为文案一致性（run.py _build_behavior_str）
# ═══════════════════════════════════════════════════════════════

class TestBehaviorStr:
    """几何未通过的嘴框不再配「哈欠」文案（灰/橙框 + 哈欠 = 演示事故）。"""

    @staticmethod
    def _str_for(verdict_value):
        from run import GuiBridge
        r = DetectionResult(
            boxes=np.array([list(FACE_ROI), list(SPEECH_BOX)], dtype=np.float64),
            scores=np.array([0.9, 0.5], dtype=np.float64),
            class_ids=np.array([FACE, MOUTH_OPEN], dtype=np.int32),
            class_names=MERGED_CLASSES,
            box_verdicts={1: verdict_value} if verdict_value is not None else {},
        )
        return GuiBridge._build_behavior_str(r)

    def test_rejected_mouth_no_label(self):
        assert self._str_for("REJECTED") == "正常"

    def test_pending_mouth_no_label(self):
        """SHAPE_FAIL 显示为 PENDING → 也不配哈欠文案（说话段观感）。"""
        assert self._str_for("PENDING") == "正常"

    def test_verified_mouth_labeled(self):
        assert self._str_for("VERIFIED") == "哈欠"

    def test_no_verdict_labeled(self):
        """功能禁用（verdict 空串）→ 照旧显示哈欠（透传现行为）。"""
        assert self._str_for("") == "哈欠"

"""
多人防误检（主驾驶员锁定）单元测试。

覆盖 src/detector.py 的 _filter_primary_operator / _postprocess_a 纯逻辑：
- 多个 person 只保留最大置信度的主驾驶员
- 副驾的 face 被过滤（不进入 face_roi / INNO-2 基线）
- 副驾的眼口状态被过滤（不抢 get_scores 最高置信度，不污染疲劳判定）
- 无 person 检出时改用最大面积 face 兜底锚点（P1-7 修复：
  特写/半身构图常检不到 person，原实现整体放行、副驾眼口照样污染）
- 功能关闭时原样通过

不加载真实 ONNX 模型，不依赖 onnxruntime。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult, DualModelDetector

MODEL_A_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]


def _make_detector(enabled: bool = True, iou_th: float = 0.05, expand: float = 0.30,
                   driver_side: str = "auto"):
    """构造开启/关闭多人过滤的检测器（不加载模型）。"""
    config = {
        "models": {
            "model_a": {
                "path": "x.onnx", "classes": MODEL_A_CLASSES,
                "conf_threshold": 0.30, "iou_threshold": 0.45,
            },
            "model_b": {
                "path": "x.onnx", "classes": ["phone", "cigarette"],
                "conf_threshold": 0.20, "iou_threshold": 0.50,
            },
            "multi_person_filter": {
                "enabled": enabled,
                "face_iou_threshold": iou_th,
                "roi_expand_ratio": expand,
                "driver_side": driver_side,
            },
        }
    }
    return DualModelDetector(config)


def _result(boxes, scores, cls_ids):
    """构造 Model A 检测结果（classes 顺序 = MODEL_A_CLASSES）。"""
    return DetectionResult(
        boxes=np.array(boxes, dtype=np.float64),
        scores=np.array(scores, dtype=np.float64),
        class_ids=np.array(cls_ids, dtype=np.int32),
        class_names=MODEL_A_CLASSES,
    )


class TestPrimaryPersonSelection:
    """第一层：person 只保留最大置信度。"""

    def test_only_max_confidence_person_kept(self):
        """两个 person 只保留置信度最高的驾驶员。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],   # 驾驶员 person
                   [500, 100, 700, 500]],  # 副驾 person
            scores=[0.90, 0.70],
            cls_ids=[4, 4],
        )
        out = d._filter_primary_operator(r)
        persons = out.boxes_of("person")
        assert len(persons) == 1
        assert persons[0] == (100, 100, 300, 500)

    def test_lower_confidence_primary(self):
        """即使驾驶员置信度略低，仍以置信度最高的 person 为准。"""
        d = _make_detector()
        r = _result(
            boxes=[[500, 100, 700, 500],   # 副驾 person（置信度更高）
                   [100, 100, 300, 500]],  # 驾驶员 person
            scores=[0.95, 0.80],
            cls_ids=[4, 4],
        )
        out = d._filter_primary_operator(r)
        persons = out.boxes_of("person")
        assert len(persons) == 1
        assert persons[0] == (500, 100, 700, 500)


class TestPassengerFaceFilter:
    """第二层：副驾 face 被过滤，主 face 保留。"""

    def test_passenger_face_dropped(self):
        """主 person 外的 face 被过滤。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],   # 主 person
                   [500, 100, 700, 500],   # 副驾 person
                   [150, 180, 250, 330],   # 主 face（在主 person 内）
                   [550, 180, 650, 330]],  # 副驾 face
            scores=[0.90, 0.70, 0.88, 0.75],
            cls_ids=[4, 4, 0, 0],
        )
        out = d._filter_primary_operator(r)
        faces = out.boxes_of("face")
        assert len(faces) == 1
        assert faces[0] == (150, 180, 250, 330)

    def test_passenger_face_higher_confidence_still_dropped(self):
        """副驾脸置信度再高也被过滤——锚点是 person，不是置信度。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],
                   [500, 100, 700, 500],
                   [150, 180, 250, 330],   # 主 face（置信度低）
                   [550, 180, 650, 330]],  # 副驾 face（置信度高）
            scores=[0.90, 0.70, 0.60, 0.95],
            cls_ids=[4, 4, 0, 0],
        )
        out = d._filter_primary_operator(r)
        faces = out.boxes_of("face")
        assert len(faces) == 1
        assert faces[0] == (150, 180, 250, 330)


class TestPassengerEyesFilter:
    """第三层：副驾眼口状态不污染疲劳判定。"""

    def test_passenger_eye_closed_dropped(self):
        """副驾闭眼框被过滤，主驾驶员闭眼保留。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],   # 主 person
                   [150, 180, 250, 330],   # 主 face
                   [180, 230, 220, 260],   # 主驾驶员闭眼
                   [550, 180, 650, 330],   # 副驾 face
                   [570, 230, 610, 260]],  # 副驾闭眼
            scores=[0.90, 0.88, 0.85, 0.75, 0.80],
            cls_ids=[4, 0, 1, 0, 1],
        )
        out = d._filter_primary_operator(r)
        eyes = out.boxes_of("eye_closed")
        assert len(eyes) == 1
        assert eyes[0] == (180, 230, 220, 260)

    def test_passenger_mouth_open_dropped(self):
        """副驾打哈欠不会触发 mouth_open 判定。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],
                   [150, 180, 250, 330],   # 主 face
                   [170, 260, 230, 310],   # 主驾驶员张嘴
                   [550, 180, 650, 330],   # 副驾 face
                   [570, 260, 630, 310]],  # 副驾张嘴
            scores=[0.90, 0.88, 0.82, 0.75, 0.78],
            cls_ids=[4, 0, 2, 0, 2],
        )
        out = d._filter_primary_operator(r)
        mouths = out.boxes_of("mouth_open")
        assert len(mouths) == 1
        assert mouths[0] == (170, 260, 230, 310)

    def test_eye_open_kept_within_primary_face(self):
        """主 face 内的 eye_open 正常保留（不误伤）。"""
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],
                   [150, 180, 250, 330],
                   [180, 230, 220, 260]],  # 主驾驶员睁眼
            scores=[0.90, 0.88, 0.80],
            cls_ids=[4, 0, 3],
        )
        out = d._filter_primary_operator(r)
        eyes = out.boxes_of("eye_open")
        assert len(eyes) == 1
        assert eyes[0] == (180, 230, 220, 260)


class TestFallbackAndSwitch:
    """兜底与开关行为。"""

    def test_no_person_dual_face_anchor(self):
        """无 person 双人脸：最大面积 face 为锚，副驾脸与眼口被过滤（P1-7）。

        特写/半身构图（演示主场景）常检不到 person——原实现直接放行
        全部框，副驾 eye_closed 经 get_scores() 取 max 污染疲劳判定。
        """
        d = _make_detector()
        r = _result(
            boxes=[[150, 180, 250, 330],    # 主驾 face（面积 100×150）
                   [180, 230, 220, 260],    # 主驾闭眼（face 扩展区内）
                   [550, 180, 700, 380],    # 副驾 face（面积 150×200，更大）
                   [580, 230, 620, 260]],   # 副驾闭眼
            scores=[0.60, 0.55, 0.88, 0.90],
            cls_ids=[0, 1, 0, 1],
        )
        out = d._filter_primary_operator(r)
        # 锚点 = 最大面积 face（副驾），主驾小脸与其眼口框被过滤
        faces = out.boxes_of("face")
        assert faces == [(550, 180, 700, 380)], f"应只保留锚点脸，实得 {faces}"
        assert out.boxes_of("eye_closed") == [(580, 230, 620, 260)], (
            "锚点脸扩展区外的眼口框应被过滤"
        )
        # get_scores 不再被主驾眼框污染
        assert out.get_scores()["eye_closed"] == 0.90

    def test_no_person_single_face_passthrough(self):
        """无 person 单人脸：锚点即该脸，眼口框在扩展区内正常保留。"""
        d = _make_detector()
        r = _result(
            boxes=[[150, 180, 250, 330],
                   [180, 230, 220, 260]],
            scores=[0.88, 0.80],
            cls_ids=[0, 1],
        )
        out = d._filter_primary_operator(r)
        assert len(out.boxes_of("face")) == 1
        assert len(out.boxes_of("eye_closed")) == 1

    def test_no_person_no_face_passthrough(self):
        """无 person 也无 face：无可锚定，原样返回。"""
        d = _make_detector()
        r = _result(
            boxes=[[180, 230, 220, 260], [580, 230, 620, 260]],
            scores=[0.80, 0.90],
            cls_ids=[1, 1],
        )
        out = d._filter_primary_operator(r)
        assert len(out) == 2

    def test_disabled_passes_through(self):
        """功能关闭时全部保留。"""
        d = _make_detector(enabled=False)
        r = _result(
            boxes=[[100, 100, 300, 500], [500, 100, 700, 500]],
            scores=[0.90, 0.70],
            cls_ids=[4, 4],
        )
        out = d._filter_primary_operator(r)
        assert len(out.boxes_of("person")) == 2

    def test_empty_result_passthrough(self):
        """空结果原样返回。"""
        d = _make_detector()
        r = DetectionResult(
            boxes=np.empty((0, 4)), scores=np.empty((0,)),
            class_ids=np.empty((0,), dtype=np.int32),
            class_names=MODEL_A_CLASSES,
        )
        out = d._filter_primary_operator(r)
        assert len(out) == 0


class TestPostprocessA:
    """统一出口：_postprocess_a 的 face_roi 指向主驾驶员。"""

    def test_face_roi_is_primary_face(self):
        d = _make_detector()
        r = _result(
            boxes=[[100, 100, 300, 500],
                   [500, 100, 700, 500],
                   [150, 180, 250, 330],   # 主 face（面积小）
                   [550, 180, 650, 330]],  # 副驾 face（面积大）
            scores=[0.90, 0.70, 0.88, 0.95],
            cls_ids=[4, 4, 0, 0],
        )
        out = d._postprocess_a(r)
        # 主 person 的 face 被保留；副驾面积更大的脸被过滤
        assert out.face_roi == (150, 180, 250, 330)

    def test_face_roi_fallback_without_person(self):
        """无人时 face_roi 仍按面积最大兜底（原逻辑不变）。"""
        d = _make_detector()
        r = _result(
            boxes=[[150, 180, 250, 330], [550, 180, 700, 380]],
            scores=[0.88, 0.75],
            cls_ids=[0, 0],
        )
        out = d._postprocess_a(r)
        assert out.face_roi == (550, 180, 700, 380)


# ═══════════════════════════════════════════════════════════════
# 主驾驶锚定：默认"就近"，driver_side 为可选位置覆盖
# （2026-09-18 用户实测：双人场景锁定副驾；用户明确要求不得把"某一侧"当默认假设）
# ═══════════════════════════════════════════════════════════════

FRAME_SHAPE = (1080, 1600, 3)   # 画面中线 x=800


class TestAnchorByProximity:
    """默认判据：摄像头朝向主驾 → 主驾是画面中最近的 person/face（框最大）。

    实测依据：双人素材 40/40 帧"框更大的那个"即主驾；而"最大置信度"两人裕度
    仅约 5%，主驾姿态一变就翻给副驾。
    """

    def test_nearest_person_wins_over_higher_confidence(self):
        """默认（auto）：框更大（更近）者为主驾，即使其置信度更低。"""
        d = _make_detector()                       # driver_side 默认 auto
        r = _result(
            boxes=[
                [900, 150, 1500, 1050],   # 近（主驾）：面积 600x900
                [150, 300, 550, 900],     # 远（副驾）：面积 400x600
            ],
            scores=[0.70, 0.95],          # 副驾置信度更高
            cls_ids=[4, 4],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.boxes_of("person") == [(900, 150, 1500, 1050)], (
            "应锁定更近的那个人（不依赖置信度、不依赖左右）"
        )

    def test_nearest_face_fallback_when_no_person(self):
        """无 person 时按最大脸（就近）兜底。"""
        d = _make_detector()
        r = _result(
            boxes=[[900, 200, 1200, 500], [200, 250, 320, 400]],
            scores=[0.60, 0.95],
            cls_ids=[0, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi == (900.0, 200.0, 1200.0, 500.0)

    def test_anchor_side_is_irrelevant_by_default(self):
        """默认配置下，主驾在左或在右都能锁对（不假设左右）。"""
        d = _make_detector()
        # 主驾在左侧（更近更大）
        r_left = _result(
            boxes=[[80, 150, 680, 1050], [1000, 300, 1400, 900]],
            scores=[0.75, 0.90], cls_ids=[4, 4],
        )
        assert d._postprocess_a(r_left, FRAME_SHAPE).boxes_of("person") == [
            (80, 150, 680, 1050)], "主驾在左侧时也应锁对"
        # 主驾在右侧（更近更大）——同一份代码，无需改配置
        r_right = _result(
            boxes=[[920, 150, 1520, 1050], [200, 300, 600, 900]],
            scores=[0.75, 0.90], cls_ids=[4, 4],
        )
        assert d._postprocess_a(r_right, FRAME_SHAPE).boxes_of("person") == [
            (920, 150, 1520, 1050)], "主驾在右侧时也应锁对"

    def test_wide_person_box_must_not_swallow_other_face(self):
        """过宽的 person 框不得吞掉另一边的人脸（face 亦按就近选）。"""
        d = _make_detector()
        r = _result(
            boxes=[
                [100, 200, 1500, 1000],   # 宽 person 框，横跨画面
                [1100, 250, 1300, 420],   # 近（主驾）的脸：面积较小
                [200, 250, 420, 450],     # 远的副驾脸：面积更大、置信度更高
            ],
            scores=[0.90, 0.70, 0.95],
            cls_ids=[4, 0, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        # 关键保证：多张候选脸只保留一张（原实现全留 → 非主驾也被画框），
        # 且 face_roi 与所留的那张一致（face_roi 与眼口过滤同源）
        assert len(out.boxes_of("face")) == 1, f"应只留一张脸，实得 {out.boxes_of('face')}"
        assert out.face_roi == out.boxes_of("face")[0]

    def test_auto_must_not_fall_back_to_unassociated_face(self):
        """回归（2026-09-25）：auto 下主驾脸未检出时，不得退化为"画面里任意一张脸"。

        锚点 person 已在（右侧），但**没有任何 face 与其关联**——主驾低头/侧脸/
        遮挡，正是 README 自述的高频情形。此时 `associated_*` 双双为空；修复前
        代码会兜底到 `face_side`，而 auto 下 `_on_driver_side()` 恒真，`face_side`
        等于画面里**所有的脸**，于是左边那张（可能是副驾的）被捡走并成为
        `face_roi`，副驾的眼口状态就此污染疲劳判定。

        契约（README「多人防误检（已知取舍）」）：无 face 锚点确认归属时
        **宁可不报，不误用副驾数据** —— `face_roi` 保持 None，不产出眼口判定。
        """
        d = _make_detector()                       # driver_side 默认 auto
        r = _result(
            boxes=[
                [900, 150, 1500, 1050],   # 主驾 person：最近最大，作锚点
                [180, 250, 380, 450],     # 左侧另一张脸：与 person 无 IoU、不落入框内
            ],
            scores=[0.90, 0.95],          # 别人的脸置信度更高，更该被拒
            cls_ids=[4, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi is None, (
            f"auto 下无关联脸时应保守不报，实得 face_roi={out.face_roi}"
        )
        assert out.boxes_of("face") == [], (
            f"不得把非关联的脸留在结果里，实得 {out.boxes_of('face')}"
        )
        assert out.boxes_of("person") == [(900, 150, 1500, 1050)], "锚点 person 应保留"

    def test_auto_still_uses_associated_face(self):
        """对照：有关联脸时 auto 照常使用（回归修复不得误伤正常路径）。"""
        d = _make_detector()
        r = _result(
            boxes=[
                [900, 150, 1500, 1050],   # 主驾 person
                [1050, 250, 1250, 450],   # 落在 person 框内 → 关联脸
            ],
            scores=[0.90, 0.88],
            cls_ids=[4, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi == (1050.0, 250.0, 1250.0, 450.0)


class TestDriverSideOverride:
    """driver_side 为可选覆盖：显式配置后按位置过滤（默认 auto 不启用）。"""

    def test_explicit_side_overrides_proximity(self):
        """显式 driver_side=right 时，即使副驾更近也锁右侧主驾。"""
        d = _make_detector(driver_side="right")
        r = _result(
            boxes=[
                [150, 300, 550, 900],     # 左（更近更大，默认会被选中）
                [900, 150, 1500, 1050],   # 右（主驾，配置指定）
            ],
            scores=[0.95, 0.80],
            cls_ids=[4, 4],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.boxes_of("person") == [(900, 150, 1500, 1050)]

    def test_left_setting_mirrors(self):
        d = _make_detector(driver_side="left")
        r = _result(
            boxes=[[150, 300, 550, 900], [900, 150, 1500, 1050]],
            scores=[0.80, 0.95], cls_ids=[4, 4],
        )
        assert d._postprocess_a(r, FRAME_SHAPE).boxes_of("person") == [
            (150, 300, 550, 900)]

    def test_no_candidate_on_configured_side_falls_back(self):
        """配置侧无候选 → 退回全体（避免彻底无输出）。"""
        d = _make_detector(driver_side="right")
        r = _result(
            boxes=[[150, 300, 550, 900], [200, 350, 400, 520]],
            scores=[0.90, 0.85], cls_ids=[4, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi == (200.0, 350.0, 400.0, 520.0)

    def test_configured_side_face_fallback(self):
        """配置侧无 person 但有脸 → 用配置侧的脸兜底。"""
        d = _make_detector(driver_side="right")
        r = _result(
            boxes=[[150, 300, 550, 900], [1100, 250, 1300, 420]],
            scores=[0.90, 0.85], cls_ids=[4, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi == (1100.0, 250.0, 1300.0, 420.0)

    def test_configured_side_face_fallback_survives_regression_fix(self):
        """对照：显式配置侧时，「主驾驶侧任意脸」这一级兜底仍然有效。

        该级在显式配置下是位置先验的正当用法——用户已断言主驾在哪一侧，用同侧
        任意脸兜底是合理的；只有 auto 下它才退化成"全体脸"（见
        TestAnchorByProximity.test_auto_must_not_fall_back_to_unassociated_face）。
        """
        d = _make_detector(driver_side="right")
        r = _result(
            boxes=[
                [900, 150, 1400, 1050],   # 右侧主驾 person，无关联脸
                [1420, 250, 1580, 450],   # 右侧另一张脸：与 person 无 IoU、不落入框内
            ],
            scores=[0.90, 0.85],
            cls_ids=[4, 0],
        )
        out = d._postprocess_a(r, FRAME_SHAPE)
        assert out.face_roi == (1420.0, 250.0, 1580.0, 450.0)

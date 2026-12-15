"""
检测器纯逻辑单元测试。
适配新版本 src/detector.py 接口：
  DetectionResult(get_scores, boxes_of)
  DualModelDetector._letterbox(static)
  DualModelDetector._simple_nms(static)
  DualModelDetector._iou(static)
不加载真实 ONNX 模型，不依赖 onnxruntime。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult, DualModelDetector


class TestDetectionResultGetScores:
    """get_scores 测试。"""

    def test_missing_class_returns_zero(self):
        """未检测到的类别返回 0.0。"""
        result = DetectionResult(
            boxes=np.array([[10, 10, 100, 100]]),
            scores=np.array([0.95]),
            class_ids=np.array([0]),
            class_names=["face", "eye_closed", "mouth_open"],
        )
        scores = result.get_scores()
        assert scores["face"] == 0.95
        assert scores["eye_closed"] == 0.0
        assert scores["mouth_open"] == 0.0

    def test_multiple_detections_max_confidence(self):
        """同一类别多次检出取最高置信度。"""
        result = DetectionResult(
            boxes=np.array([[10, 10, 100, 100], [200, 200, 300, 300]]),
            scores=np.array([0.80, 0.95]),
            class_ids=np.array([1, 1]),
            class_names=["face", "eye_closed", "mouth_open"],
        )
        scores = result.get_scores()
        assert scores["eye_closed"] == 0.95

    def test_all_classes_present(self):
        """所有类别都出现在返回值中。"""
        class_names = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
        result = DetectionResult(
            boxes=np.zeros((0, 4)),
            scores=np.zeros((0,)),
            class_ids=np.zeros((0,), dtype=np.int32),
            class_names=class_names,
        )
        scores = result.get_scores()
        assert set(scores.keys()) == set(class_names)
        assert all(v == 0.0 for v in scores.values())


class TestBoxesOf:
    """boxes_of 测试。"""

    def test_filter_by_class_name(self):
        result = DetectionResult(
            boxes=np.array([
                [10, 10, 100, 150],
                [200, 200, 400, 500],
                [50, 50, 80, 80],
            ]),
            scores=np.array([0.95, 0.80, 0.70]),
            class_ids=np.array([0, 1, 0]),
            class_names=["face", "eye_closed", "mouth_open"],
        )
        faces = result.boxes_of("face")
        assert len(faces) == 2
        eye_boxes = result.boxes_of("eye_closed")
        assert len(eye_boxes) == 1
        assert eye_boxes[0] == (200, 200, 400, 500)

    def test_nonexistent_class_empty_list(self):
        result = DetectionResult(
            boxes=np.array([[10, 10, 100, 100]]),
            scores=np.array([0.5]),
            class_ids=np.array([0]),
            class_names=["face", "eye_closed"],
        )
        phones = result.boxes_of("phone")
        assert phones == []


class TestLetterbox:
    """_letterbox 静态方法测试。"""

    def test_output_correct_size(self):
        """输出尺寸 = target_size × target_size。"""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result, scale, pad = DualModelDetector._letterbox(frame, 640)
        assert result.shape == (640, 640, 3), f"shape={result.shape}"

    def test_preserves_aspect_ratio(self):
        """宽高比不变（非正方形输入）。"""
        frame = np.random.randint(0, 255, (200, 400, 3), dtype=np.uint8)
        result, scale, (pad_left, pad_top) = DualModelDetector._letterbox(frame, 640)
        # scale = min(640/400, 640/200) = min(1.6, 3.2) = 1.6
        # nw = 400*1.6 = 640, nh = 200*1.6 = 320
        # pad_left = 0, pad_top = (640-320)//2 = 160
        assert scale == 1.6
        assert pad_left == 0
        assert pad_top == 160

    def test_larger_than_target(self):
        """输入尺寸大于 target_size 时缩小。"""
        frame = np.random.randint(0, 255, (2000, 3000, 3), dtype=np.uint8)
        result, scale, pad = DualModelDetector._letterbox(frame, 960)
        assert result.shape == (960, 960, 3)
        assert scale < 1.0

    def test_different_target_sizes(self):
        """不同 target_size 输出正确。"""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for size in (320, 640, 960):
            result, _, _ = DualModelDetector._letterbox(frame, size)
            assert result.shape == (size, size, 3)


class TestSimpleNms:
    """_simple_nms 测试。"""

    def test_same_class_overlapping_suppressed(self):
        """同类别重叠框被抑制。"""
        boxes = np.array([
            [10, 10, 100, 100],
            [15, 15, 95, 95],     # 高度重叠
            [300, 300, 400, 400],  # 不重叠
        ], dtype=np.float64)
        scores = np.array([0.95, 0.80, 0.70])
        cls_ids = np.array([0, 0, 0], dtype=np.int32)
        out_boxes, out_scores, out_cls = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5
        )
        # 前两个框 IoU 很高 → 应只保留置信度最高的
        assert len(out_boxes) <= 2, f"Expected ≤2 boxes, got {len(out_boxes)}"
        # 置信度 0.95 的框应被保留
        assert np.any(np.abs(out_scores - 0.95) < 0.001)

    def test_different_classes_not_suppressed(self):
        """不同类别框互不抑制。"""
        boxes = np.array([
            [10, 10, 100, 100],
            [15, 15, 95, 95],
        ], dtype=np.float64)
        scores = np.array([0.95, 0.80])
        cls_ids = np.array([0, 1], dtype=np.int32)
        out_boxes, out_scores, out_cls = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5
        )
        assert len(out_boxes) == 2, "不同类别不应被 NMS 互删"

    def test_single_box_unchanged(self):
        """单框 NMS 不变。"""
        boxes = np.array([[10, 10, 100, 100]], dtype=np.float64)
        scores = np.array([0.9])
        cls_ids = np.array([0], dtype=np.int32)
        out_boxes, out_scores, out_cls = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5
        )
        assert len(out_boxes) == 1

    def test_eye_classes_not_suppressed(self):
        """眼睛类别（eye_closed/eye_open，按类别名判断）不做 NMS 互删。"""
        boxes = np.array([
            [10, 10, 50, 50],
            [12, 12, 48, 48],
        ], dtype=np.float64)
        scores = np.array([0.9, 0.8])
        cls_ids = np.array([1, 1], dtype=np.int32)  # eye_closed
        out_boxes, _, _ = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5,
            class_names=["face", "eye_closed", "mouth_open", "eye_open", "person"],
        )
        # eye 类别不参与 NMS：两个框都保留
        assert len(out_boxes) == 2

    def test_cigarette_nms_not_skipped(self):
        """跨模型 skip 泄漏回归（评审 P1-4）：Model B 的 cls 1=cigarette
        曾精确命中 Model A 的 {1,3} 硬编码 skip 位 → 香烟重复框全部存活。
        按类别名判断后，cigarette 重叠框正常做 NMS。"""
        boxes = np.array([
            [100, 100, 160, 200],
            [105, 105, 158, 198],   # 高度重叠的重复香烟框
        ], dtype=np.float64)
        scores = np.array([0.9, 0.7])
        cls_ids = np.array([1, 1], dtype=np.int32)  # Model B 本地 id：cigarette
        out_boxes, out_scores, _ = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5,
            class_names=["phone", "cigarette"],
        )
        assert len(out_boxes) == 1, "cigarette 重复框应被 NMS 抑制"
        assert abs(out_scores[0] - 0.9) < 0.001, "应保留置信度最高的框"

    def test_phone_nms_not_skipped(self):
        """Model B 的 phone（cls 0）重叠框同样正常 NMS。"""
        boxes = np.array([
            [100, 100, 160, 200],
            [102, 102, 162, 202],
        ], dtype=np.float64)
        scores = np.array([0.88, 0.8])
        cls_ids = np.array([0, 0], dtype=np.int32)
        out_boxes, _, _ = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5,
            class_names=["phone", "cigarette"],
        )
        assert len(out_boxes) == 1

    def test_no_class_names_no_skip(self):
        """未提供 class_names 时不做任何 skip（保守：无从判断类别名）。"""
        boxes = np.array([
            [10, 10, 50, 50],
            [12, 12, 48, 48],
        ], dtype=np.float64)
        scores = np.array([0.9, 0.8])
        cls_ids = np.array([1, 1], dtype=np.int32)
        out_boxes, _, _ = DualModelDetector._simple_nms(
            boxes, scores, cls_ids, 0.5,
        )
        assert len(out_boxes) == 1, "无类别名时按普通 NMS 处理"


class TestIou:
    """_iou 计算测试。"""

    def test_perfect_overlap(self):
        """完全重叠 → IoU = 1.0。"""
        box = np.array([0, 0, 10, 10], dtype=np.float64)
        boxes = np.array([[0, 0, 10, 10]], dtype=np.float64)
        iou = DualModelDetector._iou(box, boxes)
        assert abs(iou[0] - 1.0) < 0.001

    def test_no_overlap(self):
        """无重叠 → IoU = 0.0。"""
        box = np.array([0, 0, 10, 10], dtype=np.float64)
        boxes = np.array([[20, 20, 30, 30]], dtype=np.float64)
        iou = DualModelDetector._iou(box, boxes)
        assert abs(iou[0] - 0.0) < 0.001

    def test_partial_overlap(self):
        """50% 重叠 → IoU ≈ 0.5。"""
        box = np.array([0, 0, 10, 10], dtype=np.float64)
        boxes = np.array([[5, 0, 15, 10]], dtype=np.float64)
        iou = DualModelDetector._iou(box, boxes)
        # inter = 5*10 = 50, area1 = 100, area2 = 100, union = 200-50 = 150, iou = 1/3
        assert abs(iou[0] - 1.0 / 3.0) < 0.01

    def test_multiple_boxes(self):
        """同时计算多个框的 IoU。"""
        box = np.array([0, 0, 10, 10], dtype=np.float64)
        boxes = np.array([
            [0, 0, 10, 10],
            [20, 20, 30, 30],
        ], dtype=np.float64)
        iou = DualModelDetector._iou(box, boxes)
        assert len(iou) == 2
        assert abs(iou[0] - 1.0) < 0.001  # 完全重叠
        assert abs(iou[1] - 0.0) < 0.001  # 无重叠


class TestModelBClassIdOffset:
    """P0-1 回归：Model B class_id 合并时必须加偏移，防止 phone/cigarette 误映射。"""

    MODEL_A_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
    MODEL_B_CLASSES = ["phone", "cigarette"]

    def test_model_b_class_ids_are_offset_in_merged_result(self):
        """合并 A+B 时 Model B 的 class_id 应偏移 len(model_a_classes)。"""
        # 模拟合并逻辑（与 src/detector.py:417-425 一致）
        result_a = DetectionResult(
            boxes=np.array([[10, 10, 100, 100], [200, 200, 300, 300]]),
            scores=np.array([0.95, 0.80]),
            class_ids=np.array([0, 1]),  # face, eye_closed
            class_names=self.MODEL_A_CLASSES,
        )
        result_b = DetectionResult(
            boxes=np.array([[400, 400, 500, 500], [600, 600, 700, 700]]),
            scores=np.array([0.90, 0.85]),
            class_ids=np.array([0, 1]),  # phone, cigarette (raw, 需偏移)
            class_names=self.MODEL_B_CLASSES,
        )
        merged_names = self.MODEL_A_CLASSES + self.MODEL_B_CLASSES
        # P0-1 修复：对 Model B 的 class_ids 加偏移
        offset = len(self.MODEL_A_CLASSES)
        merged = DetectionResult(
            boxes=np.concatenate([result_a.boxes, result_b.boxes], axis=0),
            scores=np.concatenate([result_a.scores, result_b.scores], axis=0),
            class_ids=np.concatenate([result_a.class_ids, result_b.class_ids + offset], axis=0),
            class_names=merged_names,
        )

        # phone (class_id 5 = 0+5) 应出现在 class_names[5]="phone"
        phone_idx = merged_names.index("phone")
        phone_boxes = merged.boxes_of("phone")
        assert len(phone_boxes) == 1, f"phone 应检出 1 个框，实得 {len(phone_boxes)}"

        # cigarette (class_id 6 = 1+5) 应出现在 class_names[6]="cigarette"
        cigarette_boxes = merged.boxes_of("cigarette")
        assert len(cigarette_boxes) == 1, f"cigarette 应检出 1 个框，实得 {len(cigarette_boxes)}"

        # get_scores 应正确映射
        scores = merged.get_scores()
        assert scores["phone"] == 0.90, f"phone 置信度应为 0.90，实得 {scores['phone']}"
        assert scores["cigarette"] == 0.85, f"cigarette 置信度应为 0.85，实得 {scores['cigarette']}"

    def test_without_offset_model_b_class_ids_misalign(self):
        """无偏移时 Model B class_id 错误映射到 Model A 类别（验证 bug 存在）。"""
        result_a = DetectionResult(
            boxes=np.array([[10, 10, 100, 100]]),
            scores=np.array([0.95]),
            class_ids=np.array([0]),  # face
            class_names=self.MODEL_A_CLASSES,
        )
        result_b = DetectionResult(
            boxes=np.array([[400, 400, 500, 500]]),
            scores=np.array([0.90]),
            class_ids=np.array([0]),  # phone — 无偏移时被当 face
            class_names=self.MODEL_B_CLASSES,
        )
        merged_names = self.MODEL_A_CLASSES + self.MODEL_B_CLASSES
        # 无偏移（bug 版本）
        merged_bug = DetectionResult(
            boxes=np.concatenate([result_a.boxes, result_b.boxes], axis=0),
            scores=np.concatenate([result_a.scores, result_b.scores], axis=0),
            class_ids=np.concatenate([result_a.class_ids, result_b.class_ids], axis=0),
            class_names=merged_names,
        )
        # bug: class_id=0 的 phone 被映射为 face（class_names[0]=face）
        scores = merged_bug.get_scores()
        assert scores["face"] == 0.95, f"face 最高置信度应为 0.95（取 max），实得 {scores['face']}"
        # phone/cigarette 不会被正确检出
        assert scores["phone"] == 0.0, "无偏移时 phone 无法被正确索引"
        assert scores["cigarette"] == 0.0, "无偏移时 cigarette 无法被正确索引"


# ═══════════════════════════════════════════════════════════════
# 2026-09-25 回归：FP16 模型输出的 dtype 必须在下游算术前升到 float32
# ═══════════════════════════════════════════════════════════════

FP16_A_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]


def _bare_detector():
    """构造不加载模型的检测器（只调纯解析/后处理逻辑），并把 letterbox 参数
    设成恒等映射，使解析输出等于原始坐标，便于断言。"""
    d = DualModelDetector({
        "models": {
            "model_a": {"path": "x.onnx", "classes": FP16_A_CLASSES,
                        "conf_threshold": 0.30, "iou_threshold": 0.45},
            "model_b": {"path": "x.onnx", "classes": ["phone", "cigarette"],
                        "conf_threshold": 0.20, "iou_threshold": 0.50},
            "multi_person_filter": {"enabled": True, "face_iou_threshold": 0.05,
                                    "roi_expand_ratio": 0.30, "driver_side": "auto"},
        }
    })
    for attr in ("_lb_scale_a", "_lb_scale_b"):
        setattr(d, attr, 1.0)
    for attr in ("_lb_pad_a", "_lb_pad_b"):
        setattr(d, attr, (0.0, 0.0))      # 生产里是 (pad_x, pad_y) 二元组
    return d


def _fp16_raw_output(xywh, class_ids, confs, n_classes=5):
    """构造 (1, 4+nc, N) 的 **float16** 原始输出，模拟 FP16 ONNX 导出。"""
    n = len(xywh)
    out = np.zeros((1, 4 + n_classes, n), dtype=np.float16)
    out[0, :4, :] = np.array(xywh, dtype=np.float16).T
    for j, (c, p) in enumerate(zip(class_ids, confs)):
        out[0, 4 + int(c), j] = np.float16(p)
    return out


class TestFP16Precision:
    """FP16 模型输出必须在解析边界升到 float32。

    缺陷背景（2026-09-25 实测取证）：现役两个模型都是 `*_fp16.onnx`，ORT 直接吐
    **float16** 张量。float16 上界仅 **65504**，而框的两轴跨度相乘极易超过它
    （1080p 下边长 >256px 即爆；实测 2098×1354 帧上 (1355−95)²≈1.6e6）。

    后果不是"精度略差"而是**静默失效**——`inf + inf - inf = nan`，而 NaN 参与
    比较恒为 False：

    1. `_simple_nms` 的 `np.max(iou) > threshold` 恒 False → **NMS 形同虚设**；
    2. `_nearest` 的面积键全为 inf → 全部平局 → max 退回比置信度 →
       **「就近」判据退化成它本要取代的「最大置信度」** → 副驾被锁成主驾。

    这些测试**必须显式用 float16 构造数据**：既有夹具一律用 float64，
    所以这条路径以前从未被覆盖——这正是它能潜伏至今的原因。
    """

    def test_parse_promotes_fp16_boxes_to_float32(self):
        """解析出口的 boxes 必须是 float32，即便模型吐的是 float16。"""
        d = _bare_detector()
        raw = _fp16_raw_output(
            xywh=[[1000, 600, 1200, 800]],     # cx, cy, w, h（跨度大，float16 下必溢出）
            class_ids=[4], confs=[0.9],
        )
        assert raw.dtype == np.float16
        out = d._parse_yolov8_output([raw], FP16_A_CLASSES, 0.30, 0.45, (1354, 2098, 3))
        assert out.boxes.dtype == np.float32, (
            f"boxes 应为 float32（下游算术防溢出），实得 {out.boxes.dtype}"
        )
        assert np.all(np.isfinite(out.boxes)), "坐标不应出现 inf/nan"

    def test_simple_nms_keeps_partially_overlapping_large_boxes(self):
        """部分重叠的大框必须**都保留**（这条才真正区分修复前后）。

        选用例的依据：`_simple_nms` 有两条抑制规则——IoU>阈值，以及 IoMin≥0.5
        （大框套小框）。要构造"两条都判该留"的用例才能暴露溢出：

        - 两框部分重叠，IoU = 0.118 < 0.45 → 该留
        - IoMin = 0.40 < 0.5  → 该留

        修复前：inter(2×10⁵) 在 float16 下溢出成 inf → union = inf+inf−inf = nan
        → IoU 与 IoMin **双双变成 nan**，而 `nan > 0.45`、`nan < 0.5` 恒为 False
        → 两处判定都落到"抑制"分支 → **合法框被误删**。

        反面说明：先前写过一个"重叠大框应被抑制"的用例，它**不具判别力**——
        修复前靠 IoMin 分支的 NaN 意外得到同样的"抑制"结果而通过。
        能同时走通两条规则、且结论与错误路径相反的用例才有意义。
        """
        d = _bare_detector()
        raw = _fp16_raw_output(
            xywh=[[1000, 600, 1400, 1000],     # A: x∈[300,1700], y∈[100,1100]
                  [1750, 600, 500, 1000]],     # B: x∈[1500,2000], 部分重叠
            class_ids=[4, 4], confs=[0.9, 0.5],
        )
        out = d._parse_yolov8_output([raw], FP16_A_CLASSES, 0.30, 0.45, (1354, 2098, 3))
        assert len(out.boxes) == 2, (
            f"两个只部分重叠的 person 框都应保留，实得 {len(out.boxes)} 个"
            f"（修复前 float16 面积溢出 → IoU/IoMin 双 NaN → 合法框被误删）"
        )

    def test_nearest_distinguishes_boxes_beyond_float16_range(self):
        """「就近」判据：面积超 float16 上界时仍须能区分大小（否则退化成比置信度）。

        这是 09-18「主驾驶锁定」修复的实际有效性证明——用真实 FP16 数据复现时，
        主驾 600×900 与副驾 400×600 的面积**同为 inf**，最终选中了置信度更高
        的副驾（即锁错人）。
        """
        boxes = np.array([[900, 150, 1500, 1050],   # 主驾：600×900，更近更大
                          [150, 300, 550, 900]],     # 副驾：400×600，更远更小
                         dtype=np.float32)
        r = DetectionResult(
            boxes=boxes,
            scores=np.array([0.70, 0.95], dtype=np.float32),  # 副驾置信度更高
            class_ids=np.array([4, 4], dtype=np.int32),
            class_names=FP16_A_CLASSES,
        )
        assert DualModelDetector._nearest(r, [0, 1]) == 0, (
            "应选面积最大的主驾（索引 0）；若返回 1 说明判据退化成了比置信度"
        )

    def test_float16_areas_really_overflow(self):
        """反向取证：确认 float16 下面积确实溢出 —— 这条测试是在守证据本身。

        若哪天有人把上面的 float32 夹具改回 float16，会得到 inf 并锁错人；
        本测试把"float16 不够用"这个事实固定下来。
        """
        b = np.array([900, 150, 1500, 1050], dtype=np.float16)
        with np.errstate(over="ignore"):
            area = (b[2] - b[0]) * (b[3] - b[1])
        assert not np.isfinite(area), (
            f"float16 下 600×900 的面积应溢出为 inf（上界 65504），实得 {area}"
        )


class TestPreprocessPassFusion:
    """2026-09-30 融合版 _preprocess 与原三步链的数值等价（py-spy 实测原链
    占 GUI 主线程 ~32% 后做的性能改造：cvtColor→astype→/=255 三次全图遍历
    融合为一次 ufunc，BGR→RGB 改零拷贝视图）。容差 2e-3：fp16 舍入差量级。
    """

    def test_fused_equals_legacy_chain(self):
        import cv2
        d = _bare_detector()
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        for model, size in (("a", 960), ("b", 640)):
            out = d._preprocess(frame, model)
            # 手工复算原实现（fp32：无 session 时 _input_dtype 返回 float32）
            img, scale, pad = d._letterbox(frame, size)
            legacy = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            legacy /= 255.0
            legacy = np.transpose(legacy, (2, 0, 1))[np.newaxis, ...]
            assert out.shape == legacy.shape == (1, 3, size, size)
            assert out.dtype == legacy.dtype
            assert np.allclose(out, legacy, atol=2e-3), (
                f"模型 {model} 融合版与原链数值不等价"
            )

    def test_letterbox_bookkeeping_intact(self):
        """letterbox 的 scale/pad 记账（坐标反变换用）不受改造影响。"""
        d = _bare_detector()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        d._preprocess(frame, "a")
        # 1280x720 → 960：scale=0.75（宽撑满），nh=540，pad_top=(960-540)//2=210
        assert d._lb_scale_a == 0.75 and d._lb_pad_a == (0, 210)
        d._preprocess(frame, "b")
        assert d._lb_scale_b > 0


# ═══════════════════════════════════════════════════════════════
# 2026-10-26 眼部同帧去重（2026-10-28 加宽限帧）：帧内同时存在 eye_open 时
# 丢弃 eye_closed，但**连续共帧前 grace_frames 帧放行**——眨眼是 1~3 帧瞬态
# （眨眼帧上眼框剧变，模型几乎必然同帧吐出低置信 eye_open 重复框），首版
# 帧级去重把真眨眼一并吃掉：实机去重后眨眼率 21~37/min → 0.0/min(满窗)，
# PERCLOS 恒 0（回归，2026-10-28 录屏复盘实锤）。低头伪闭眼是持续数秒的
# 稳定共帧，宽限帧后照常抑制。
# ═══════════════════════════════════════════════════════════════

def _eye_result(boxes, cls_names, confs):
    """按类名构造 DetectionResult（FP16_A_CLASSES 顺序定 class_id）。"""
    ids = [FP16_A_CLASSES.index(n) for n in cls_names]
    return DetectionResult(
        boxes=np.asarray(boxes, dtype=np.float32),
        scores=np.asarray(confs, dtype=np.float32),
        class_ids=np.asarray(ids, dtype=np.int64),
        class_names=FP16_A_CLASSES,
    )


# 录屏实测坐标：eye_open 在左眼，eye_closed 在右眼（异眼共帧、零重叠）
_OPEN_BOX = [751, 465, 783, 487]
_CLOSED_BOX = [814, 477, 840, 497]


def _cofire_result():
    return _eye_result(
        [_OPEN_BOX, _CLOSED_BOX], ["eye_open", "eye_closed"], [0.5, 0.4])


class TestEyeClosedDedup:
    """同帧去重 + 眨眼宽限：瞬态共帧（眨眼）放行，持续共帧（低头伪闭眼）抑制。"""

    def test_blink_transient_passes(self):
        """连续 2 帧共帧（眨眼瞬态）：eye_closed 保留。"""
        d = _bare_detector()
        for _ in range(2):
            out = d._dedup_eye_closed(_cofire_result())
            names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
            assert "eye_closed" in names, "眨眼瞬态帧（前 grace 帧）不应被去重"

    def test_sustained_cofire_suppressed(self):
        """连续 5 帧共帧（低头伪闭眼）：前 3 帧放行，第 4 帧起抑制。"""
        d = _bare_detector()
        kept = []
        for i in range(5):
            out = d._dedup_eye_closed(_cofire_result())
            names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
            kept.append("eye_closed" in names)
        assert kept == [True, True, True, False, False], f"宽限语义错：{kept}"

    def test_closed_only_kept(self):
        """无 eye_open 共帧（真闭眼）不去重，且不打断共帧计数以外的状态。"""
        d = _bare_detector()
        r = _eye_result(
            [[751, 465, 783, 487], [814, 477, 840, 497]],
            ["eye_closed", "eye_closed"], [0.8, 0.7])
        out = d._dedup_eye_closed(r)
        assert len(out.boxes) == 2

    def test_cofire_run_resets(self):
        """共帧 3 帧 → 非共帧帧打断 → 新共帧首帧仍放行（计数重置）。"""
        d = _bare_detector()
        for _ in range(3):
            d._dedup_eye_closed(_cofire_result())
        out = d._dedup_eye_closed(_eye_result(
            [[751, 465, 783, 487]], ["eye_closed"], [0.8]))
        assert len(out.boxes) == 1  # 非共帧，原样
        out = d._dedup_eye_closed(_cofire_result())
        names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
        assert "eye_closed" in names, "计数应已重置，新瞬态首帧放行"

    def test_config_disable(self):
        """enabled=False 关闭去重（持续共帧也不抑制）。"""
        d = _bare_detector()
        d.eye_dedup_enabled = False
        for _ in range(6):
            out = d._dedup_eye_closed(_cofire_result())
        assert len(out.boxes) == 2

    def test_grace_zero_recovers_old_behavior(self):
        """grace_frames=0 = 首版帧级语义（首帧即抑制）。"""
        d = _bare_detector()
        d.eye_dedup_grace_frames = 0
        out = d._dedup_eye_closed(_cofire_result())
        names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
        assert "eye_closed" not in names

    def test_non_eye_classes_untouched(self):
        """face/person 等其他类别不受去重影响（持续共帧下）。"""
        d = _bare_detector()
        r = _eye_result(
            [[0, 0, 400, 400], [600, 600, 700, 700], _OPEN_BOX, _CLOSED_BOX],
            ["face", "person", "eye_open", "eye_closed"],
            [0.9, 0.8, 0.5, 0.4])
        for i in range(5):
            out = d._dedup_eye_closed(r)
        names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
        assert "eye_closed" not in names
        assert "face" in names and "person" in names

    def test_postprocess_a_wiring(self):
        """_postprocess_a 统一出口接线：持续共帧下去重生效。"""
        d = _bare_detector()
        r = _eye_result(
            [[0, 0, 400, 400], _OPEN_BOX, _CLOSED_BOX],
            ["face", "eye_open", "eye_closed"],
            [0.9, 0.5, 0.4])
        flags = None
        for _ in range(5):
            out = d._postprocess_a(r)
        names = [FP16_A_CLASSES[int(c)] for c in out.class_ids]
        assert "eye_closed" not in names, f"持续共帧应在统一出口被去重，实得 {names}"

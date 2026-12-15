"""
INNO-3 几何感知分神判定 —— 单元测试。

覆盖 src/geometry_verifier.py 的 GeometryVerifier.verify() 纯逻辑：
- 贴近面部（IoU 高）→ VERIFIED，连续 3 帧 → True
- 中心距离近 → VERIFIED
- 手部活跃区 → VERIFIED
- 远处静止 → REJECTED
- 远处但移动 → PENDING
- 无 face_roi → 一律 False
- 短窗口平滑：前 2 帧不报、第 3 帧报；PENDING 中性（不清零不累计），
  REJECTED 或检出消失才重置（2026-09-16 PENDING 中性化）
- cigarette 独立验证
- enabled=False → 透传（检出即 True）
- 多框混合：副驾远（REJECTED）+ 主驾贴脸（VERIFIED）→ phone=True
- 跨帧跟踪每类只取最高置信度框（多框不互相覆盖）
- 静止阈值按人脸高度比例（stationary_face_ratio，分辨率无关）

不加载 ONNX 模型，不依赖 onnxruntime。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult
from src.geometry_verifier import BoxVerdict, GeometryConfig, GeometryVerifier

# 合并后的类别名（Model A + Model B）
MERGED_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person", "phone", "cigarette"]

# 固定坐标系（帧 640×480，与任务简报一致）
FRAME_SHAPE = (480, 640, 3)
FACE_ROI = (270, 150, 370, 280)       # 中心 (320, 215)，高度 130
FACE_CENTER = (320.0, 215.0)
FACE_H = 130.0
PERSON_BOX = (220, 80, 420, 470)      # 主驾驶员 person 框


def _make_verifier(**overrides) -> GeometryVerifier:
    """构造 GeometryVerifier，可覆盖默认配置。"""
    cfg_dict = {
        "enabled": True,
        "iou_near_face_threshold": 0.05,
        "center_dist_face_ratio": 1.2,
        "far_dist_face_ratio": 2.5,
        "stationary_face_ratio": 0.04,   # ×脸高130 = 5.2px（原 8px 语义的归一化版）
        "min_verified_frames": 3,
        "hand_zone_body_top": 0.15,
        "hand_zone_body_bottom": 0.60,
        "hand_zone_x_inset": 0.10,
    }
    cfg_dict.update(overrides)
    return GeometryVerifier(GeometryConfig(**cfg_dict))


def _result(boxes, scores, cls_ids, face_roi=None, class_names=None):
    """构造合并后的 DetectionResult（使用合并 class_names）。"""
    return DetectionResult(
        boxes=np.array(boxes, dtype=np.float64),
        scores=np.array(scores, dtype=np.float64),
        class_ids=np.array(cls_ids, dtype=np.int32),
        class_names=class_names or MERGED_CLASSES,
        face_roi=face_roi,
    )


# ═══════════════════════════════════════════════════════════════
# 场景 1：贴近面部 —— IoU 高 → VERIFIED
# ═══════════════════════════════════════════════════════════════

class TestNearFaceIoU:
    """phone 框与人脸 IoU 高 → VERIFIED，连续 3 帧 → phone=True。"""

    def test_iou_high_triggers_verified(self):
        """phone 与人脸大面积重叠，3 帧后输出 True。"""
        v = _make_verifier()
        # phone=(260,140,380,290) 与 face=(270,150,370,280) 大量重叠
        # IoU ≈ 13000/(13000+18000-13000) ≈ 0.722 > 0.05
        phone_box = (260.0, 140.0, 380.0, 290.0)
        r = _result(
            boxes=[phone_box],
            scores=[0.85],
            cls_ids=[5],  # phone
            face_roi=FACE_ROI,
        )

        # 连续 3 帧 VERIFIED
        for _ in range(2):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"], "前 2 帧不应触发"

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "第 3 帧 VERIFIED 应输出 True"
        assert not flags["cigarette"]

    def test_normal_size_overlap_untouched_by_perspective_guard(self):
        """回归：正常尺寸（宽 ≤ 脸宽×1.4）的重叠框不受透视门影响。"""
        v = _make_verifier()
        phone_box = (260.0, 140.0, 380.0, 290.0)  # 宽 120 ≤ 100×1.4
        r = _result(boxes=[phone_box], scores=[0.85], cls_ids=[5], face_roi=FACE_ROI)
        flags = v.verify(r, FRAME_SHAPE)
        flags = v.verify(r, FRAME_SHAPE)
        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "正常贴脸使用不应被透视门误伤"


# ═══════════════════════════════════════════════════════════════
# 场景 1b：透视门 —— 行为框异常放大（伸向摄像头）→ 拒绝 VERIFIED
# ═══════════════════════════════════════════════════════════════

class TestPerspectiveGuard:
    """2D 投影歧义防护（2026-10-19 实测反馈）。

    手机伸向摄像头时投影急剧放大且在 2D 上与脸框重叠，IoU/中心距
    判据被「伪装」满足（用户实测：人机距离不变、无打电话动作，
    灰框随靠近镜头变绿）。物理约束：正常使用时行为框与脸框同量级，
    投影放大后宽度必然显著超脸宽 → perspective_width_ratio 拒绝。
    """

    def test_giant_box_near_lens_not_verified(self):
        """框宽超脸宽 1.4 倍、与脸重叠、移动中 → 永不 VERIFIED。"""
        v = _make_verifier()
        for t in range(6):
            x = 60.0 + t * 10  # 逐帧移动（手持伸向镜头的动作）
            # 宽 520 > 脸宽 100×1.4=140；与 face ROI 大量重叠（旧逻辑 IoU≈0.06）
            phone_box = (x, 40.0, x + 520.0, 440.0)
            r = _result(
                boxes=[phone_box],
                scores=[0.85],
                cls_ids=[5],
                face_roi=FACE_ROI,
            )
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"], f"t={t} 透视放大框不得 VERIFIED"

    def test_giant_box_in_hand_zone_also_blocked(self):
        """投影放大框即使中心落在手部活跃区也不 VER（门优先于 in_hand）。"""
        v = _make_verifier()
        # 中心 (320,240) 落在 hand zone (240,138.5,400,314) 内
        phone_box = (100.0, 60.0, 620.0, 420.0)  # 宽 520
        r = _result(boxes=[phone_box], scores=[0.85], cls_ids=[5], face_roi=FACE_ROI)
        for _ in range(5):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"], "透视门应同时覆盖 in_hand 路径"


# ═══════════════════════════════════════════════════════════════
# 场景 2：中心距离近 —— 不重叠但距离近 → VERIFIED
# ═══════════════════════════════════════════════════════════════

class TestNearFaceCenterDist:
    """phone 中心距脸中心 < 1.2× 脸高（不重叠）→ VERIFIED。"""

    def test_close_center_distance_triggers_verified(self):
        """phone 在脸右侧紧邻（不重叠），dist_ratio ≈ 0.5 < 1.2。"""
        v = _make_verifier()
        # phone=(375,205,395,225)，中心 (385,215)，在 face 右侧 15px，IoU=0
        phone_box = (375.0, 205.0, 395.0, 225.0)
        r = _result(
            boxes=[phone_box],
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        for _ in range(2):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"]

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "距离近应触发 VERIFIED → phone=True"


# ═══════════════════════════════════════════════════════════════
# 场景 3：手部活跃区 —— person 框上半身区域 → VERIFIED
# ═══════════════════════════════════════════════════════════════

class TestHandZone:
    """有 person 框，phone 中心落在上半身手部活跃区 → VERIFIED。"""

    def test_hand_zone_triggers_verified(self):
        """phone 中心落在 person 手部活跃区内。"""
        v = _make_verifier()
        # person=(220,80,420,470)，face=(270,150,370,280)
        # hand_zone ≈ (240, 138.5, 400, 314)
        # phone=(360,270,380,290)，中心 (370,280) 在 hand_zone 内
        r = _result(
            boxes=[
                list(PERSON_BOX),  # person (id=4)
                [360.0, 270.0, 380.0, 290.0],  # phone (id=5)
            ],
            scores=[0.90, 0.80],
            cls_ids=[4, 5],
            face_roi=FACE_ROI,
        )

        for _ in range(2):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"]

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "手部活跃区内应触发 VERIFIED"


# ═══════════════════════════════════════════════════════════════
# 场景 4：远处静止 —— 远离人脸 + 多帧位移为 0 → REJECTED
# ═══════════════════════════════════════════════════════════════

class TestFarStationary:
    """phone 在画面角落、远离人脸、多帧位移为 0 → REJECTED。"""

    def test_far_stationary_rejected(self):
        """远处静止手机被拒绝，即使每帧都检到 phone 也不报 True。"""
        v = _make_verifier()
        # phone=(10,10,30,30)，中心 (20,20)，距脸中心 ≈ 358 > 2.5×130=325
        phone_box = (10.0, 10.0, 30.0, 30.0)
        r = _result(
            boxes=[phone_box],
            scores=[0.75],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        # 多帧远处静止：始终 REJECTED，计数器不累加
        for _ in range(5):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"], "远处静止应始终 False"

        # 验证判定为 REJECTED
        assert "REJECTED" in v.last_verdicts.values(), (
            f"预期 REJECTED，实际 {v.last_verdicts}"
        )


# ═══════════════════════════════════════════════════════════════
# 场景 5：远处但移动 —— 位移 > 静止阈值（人脸高度比例）→ PENDING
# ═══════════════════════════════════════════════════════════════

class TestFarMoving:
    """phone 远处但跨帧位移 > 静止阈值 → PENDING，不报 True。"""

    def test_far_moving_pending(self):
        """远处移动中的手机不触发也不拒绝，保持在 PENDING 状态。"""
        v = _make_verifier()
        # 帧1：phone=(10,10,30,30)，中心 (20,20)
        r1 = _result(
            boxes=[(10.0, 10.0, 30.0, 30.0)],
            scores=[0.60],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )
        # 帧2：phone 向右移动了 15px
        r2 = _result(
            boxes=[(25.0, 10.0, 45.0, 30.0)],
            scores=[0.60],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        # 帧1：第一帧无历史位移，abs_shift=0 → dist_ratio>2.5 且 stationary → REJECTED
        v.verify(r1, FRAME_SHAPE)
        # 帧2：abs_shift=15 > 8 → 不满足 REJECTED（不静止），也不满足 VERIFIED → PENDING
        flags = v.verify(r2, FRAME_SHAPE)
        assert not flags["phone"], "远处移动应保持 PENDING，不报 phone=True"

        # 验证判定为 PENDING
        assert "PENDING" in v.last_verdicts.values(), (
            f"预期 PENDING，实际 {v.last_verdicts}"
        )


# ═══════════════════════════════════════════════════════════════
# 场景 6：无 face_roi —— 一律 False
# ═══════════════════════════════════════════════════════════════

class TestNoFaceRoi:
    """无 face_roi 时几何验证不成立，一律返回 False（宁可不报）。"""

    def test_no_face_roi_always_false(self):
        """face_roi=None 时 phone/cigarette 始终 False。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],  # 叠加位置（如有脸会 VERIFIED）
            scores=[0.90],
            cls_ids=[5],
            face_roi=None,
        )

        for _ in range(5):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"]

    def test_no_face_roi_cigarette_false(self):
        """无 face_roi 时 cigarette 也始终 False。"""
        v = _make_verifier()
        r = _result(
            boxes=[(270.0, 150.0, 370.0, 280.0)],
            scores=[0.80],
            cls_ids=[6],  # cigarette
            face_roi=None,
        )

        for _ in range(3):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["cigarette"]


# ═══════════════════════════════════════════════════════════════
# 场景 7：短窗口平滑 —— 前 2 帧不报，第 3 帧报，中断则重置
# ═══════════════════════════════════════════════════════════════

class TestShortWindowSmoothing:
    """连续 min_verified_frames 帧 VERIFIED 才输出 True。"""

    def test_three_frame_window(self):
        """前 2 帧 VERIFIED 不报，第 3 帧报。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],  # IoU 高 → VERIFIED
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        f1 = v.verify(r, FRAME_SHAPE)
        assert not f1["phone"], "第 1 帧不应报"

        f2 = v.verify(r, FRAME_SHAPE)
        assert not f2["phone"], "第 2 帧不应报"

        f3 = v.verify(r, FRAME_SHAPE)
        assert f3["phone"], "第 3 帧应报"

    def test_interrupted_run_resets(self):
        """中间一帧非 VERIFIED → 计数重置，需重新累积 3 帧。"""
        v = _make_verifier()
        r_verified = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )
        # 一帧无 phone 检出（不产生任何 VERIFIED 框）
        r_none = _result(
            boxes=[],
            scores=[],
            cls_ids=[],
            face_roi=FACE_ROI,
        )

        # 2 帧 VERIFIED
        v.verify(r_verified, FRAME_SHAPE)
        v.verify(r_verified, FRAME_SHAPE)

        # 中断：无 phone 检出 → any_verified=False → 计数归零
        f_int = v.verify(r_none, FRAME_SHAPE)
        assert not f_int["phone"]

        # 重新累积：需再 3 帧
        v.verify(r_verified, FRAME_SHAPE)
        v.verify(r_verified, FRAME_SHAPE)
        f3 = v.verify(r_verified, FRAME_SHAPE)
        assert f3["phone"], "重新累积 3 帧后应报"


# ═══════════════════════════════════════════════════════════════
# 场景 8：cigarette 独立 —— 与 phone 互不影响
# ═══════════════════════════════════════════════════════════════

class TestCigaretteIndependent:
    """cigarette 验证与 phone 各自独立。"""

    def test_cigarette_verified_independent(self):
        """只检到 cigarette（贴脸），phone 不受影响。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],  # 与脸重叠 → VERIFIED
            scores=[0.85],
            cls_ids=[6],  # cigarette
            face_roi=FACE_ROI,
        )

        for _ in range(2):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["cigarette"]
            assert not flags["phone"]

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["cigarette"], "cigarette 应触发"
        assert not flags["phone"], "phone 不应受影响"

    def test_phone_verified_cigarette_unaffected(self):
        """只检到 phone（贴脸），cigarette 不受影响。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],
            scores=[0.85],
            cls_ids=[5],  # phone
            face_roi=FACE_ROI,
        )

        for _ in range(3):
            flags = v.verify(r, FRAME_SHAPE)

        assert flags["phone"]
        assert not flags["cigarette"]

    def test_both_verified_independently(self):
        """同帧 phone 和 cigarette 各自独立验证。"""
        v = _make_verifier()
        r = _result(
            boxes=[
                (260.0, 140.0, 380.0, 290.0),  # phone（贴脸）
                (265.0, 145.0, 375.0, 285.0),  # cigarette（贴脸）
            ],
            scores=[0.85, 0.80],
            cls_ids=[5, 6],
            face_roi=FACE_ROI,
        )

        for _ in range(3):
            flags = v.verify(r, FRAME_SHAPE)

        assert flags["phone"]
        assert flags["cigarette"]


# ═══════════════════════════════════════════════════════════════
# 场景 9：enabled=False —— 退化为检出即 True（透传）
# ═══════════════════════════════════════════════════════════════

class TestDisabledPassthrough:
    """enabled=False 时几何验证关闭，检出即视为使用中。"""

    def test_disabled_passthrough_phone(self):
        """关闭验证后，phone 检出即 True。"""
        v = _make_verifier(enabled=False)
        r = _result(
            boxes=[(10.0, 10.0, 30.0, 30.0)],  # 远处（本应 REJECTED）
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "enabled=False 时检出即 True"

    def test_disabled_no_detection_false(self):
        """关闭验证但无检出时仍为 False。"""
        v = _make_verifier(enabled=False)
        r = _result(
            boxes=[],
            scores=[],
            cls_ids=[],
            face_roi=FACE_ROI,
        )

        flags = v.verify(r, FRAME_SHAPE)
        assert not flags["phone"]
        assert not flags["cigarette"]

    def test_disabled_last_verdicts_empty(self):
        """enabled=False 时 last_verdicts 为空（不做逐框判定）。"""
        v = _make_verifier(enabled=False)
        r = _result(
            boxes=[(100.0, 100.0, 150.0, 150.0)],
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        v.verify(r, FRAME_SHAPE)
        assert v.last_verdicts == {}, "enabled=False 不应有逐框判定"


# ═══════════════════════════════════════════════════════════════
# 场景 10：多框混合 —— 同帧不同位置框的判定互不干扰
# ═══════════════════════════════════════════════════════════════

class TestMultiBoxMixed:
    """同帧远手机（REJECTED）+ 贴身手机（VERIFIED）→ phone=True。"""

    def test_mixed_verdicts_same_frame(self):
        """副驾远方静止手机（REJECTED）+ 主驾贴脸手机（VERIFIED）→ phone=True。

        跨帧跟踪每类只取最高置信度框（批次二修复）：远处手机的位移
        以贴脸手机（最高置信）的上一帧中心为基准 → 位移偏大 → PENDING
        而非 REJECTED。该测试重点验证：只要同帧有 VERIFIED 框，phone
        最终即为 True，且 last_verdicts 包含两个框的判定记录。
        """
        v = _make_verifier()
        r = _result(
            boxes=[
                (10.0, 10.0, 30.0, 30.0),     # 副驾区域：远处静止 → 首帧 REJECTED
                (260.0, 140.0, 380.0, 290.0),  # 主驾区域：贴脸 → VERIFIED
            ],
            scores=[0.60, 0.85],
            cls_ids=[5, 5],  # 两个 phone
            face_roi=FACE_ROI,
        )

        for _ in range(2):
            v.verify(r, FRAME_SHAPE)

        flags = v.verify(r, FRAME_SHAPE)
        assert flags["phone"], "只要有一个 VERIFIED 框就应报 phone=True"

        # last_verdicts 中两个框判定记录正确
        verdicts = v.last_verdicts
        assert len(verdicts) == 2, f"应有 2 个判定，实际 {len(verdicts)}"
        verdict_values = list(verdicts.values())
        # 第 3 帧时会有一个 VERIFIED（贴脸手机）+ 一个 PENDING
        # （远处手机因 per-class 中心覆盖导致 abs_shift 偏大，不再满足 REJECTED）
        assert "VERIFIED" in verdict_values, (
            f"应有 VERIFIED，实际 {verdict_values}"
        )

    def test_two_rejected_no_phone(self):
        """两个都是远处静止 → phone=False。"""
        v = _make_verifier()
        r = _result(
            boxes=[
                (10.0, 10.0, 30.0, 30.0),
                (600.0, 10.0, 620.0, 30.0),
            ],
            scores=[0.60, 0.55],
            cls_ids=[5, 5],
            face_roi=FACE_ROI,
        )

        for _ in range(5):
            flags = v.verify(r, FRAME_SHAPE)
            assert not flags["phone"]


# ═══════════════════════════════════════════════════════════════
# 附加：reset 与 last_features 属性
# ═══════════════════════════════════════════════════════════════

class TestResetAndFeatures:
    """reset() 清空跨帧状态；last_features 记录几何特征。"""

    def test_reset_clears_state(self):
        """reset 后计数归零。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        # 积累 2 帧
        v.verify(r, FRAME_SHAPE)
        v.verify(r, FRAME_SHAPE)

        # reset
        v.reset()
        flags = v.verify(r, FRAME_SHAPE)
        assert not flags["phone"], "reset 后计数应归零"

    def test_last_features_populated(self):
        """last_features 包含几何特征明细。"""
        v = _make_verifier()
        r = _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

        v.verify(r, FRAME_SHAPE)
        feat = v.last_features
        assert "phone" in feat, "last_features 应包含 phone"
        assert "iou_face" in feat["phone"]
        assert "dist_ratio" in feat["phone"]
        assert "in_hand_zone" in feat["phone"]
        assert "abs_shift" in feat["phone"]
        assert "rel_shift" in feat["phone"]
        assert "verdict" in feat["phone"]


# ═══════════════════════════════════════════════════════════════
# 场景 11：模糊间隙位移归一化（frame_step）
# ═══════════════════════════════════════════════════════════════

class TestFrameStepNormalization:
    """模糊间隙后的位移按帧间隔归一化，避免静止目标被误判为运动。"""

    def test_frame_step_normalizes_shift(self):
        """远处手机隔 5 帧移动 20px：归一化 4px/帧 < 8 → 仍 REJECTED。"""
        v = _make_verifier()
        r1 = _result(
            boxes=[(20.0, 420.0, 60.0, 460.0)],  # 远处角落
            scores=[0.6], cls_ids=[5], face_roi=FACE_ROI,
        )
        v.verify(r1, FRAME_SHAPE)  # 第1帧：建立 prev 中心

        r2 = _result(
            boxes=[(40.0, 420.0, 80.0, 460.0)],  # 20px 位移（隔 5 帧）
            scores=[0.6], cls_ids=[5], face_roi=FACE_ROI,
        )
        v.verify(r2, FRAME_SHAPE, frame_step=5)
        feat = v.last_features["phone"]
        assert feat["abs_shift"] <= 5, f"位移应归一化到 <=5px/帧，实际 {feat['abs_shift']}"
        assert feat["verdict"] == "REJECTED", "归一化后静止远处手机应保持忽略"

    def test_without_normalization_misjudges(self):
        """对照组：frame_step=1（不归一化）时 20px 位移 → PENDING。"""
        v = _make_verifier()
        r1 = _result(
            boxes=[(20.0, 420.0, 60.0, 460.0)],
            scores=[0.6], cls_ids=[5], face_roi=FACE_ROI,
        )
        v.verify(r1, FRAME_SHAPE)

        r2 = _result(
            boxes=[(40.0, 420.0, 80.0, 460.0)],
            scores=[0.6], cls_ids=[5], face_roi=FACE_ROI,
        )
        v.verify(r2, FRAME_SHAPE, frame_step=1)
        feat = v.last_features["phone"]
        assert feat["abs_shift"] > 8, f"未归一化位移应 > 8px，实际 {feat['abs_shift']}"
        assert feat["verdict"] == "PENDING"


# ═══════════════════════════════════════════════════════════════
# 场景 12：时间制双下限（1-0）—— latch 帧数按帧率换算
# ═══════════════════════════════════════════════════════════════

class TestTimeBasedLatch:
    """min_verified_sec 时间下限 + min_verified_frames 帧数下限（帧率换算）。

    30fps（默认）下 required = max(3, round(0.10×30)) = 3，与原帧数制一致；
    60fps 下 required = 6（防高帧率去抖缩水）；4.5fps 下 required = 3（帧数下限兜底）。
    """

    def _verified_result(self):
        return _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],  # IoU 高 → VERIFIED
            scores=[0.85],
            cls_ids=[5],
            face_roi=FACE_ROI,
        )

    def test_30fps_behavior_unchanged(self):
        """默认 30fps：3 帧 VERIFIED 即 True（与原帧数制一致）。"""
        v = _make_verifier()
        r = self._verified_result()
        for _ in range(2):
            assert not v.verify(r, FRAME_SHAPE)["phone"]
        assert v.verify(r, FRAME_SHAPE)["phone"]

    def test_60fps_requires_time_floor(self):
        """60fps：3 帧仅 50ms < 100ms 下限 → 不报；第 6 帧才报。"""
        v = _make_verifier()
        r = self._verified_result()
        for _ in range(5):
            assert not v.verify(r, FRAME_SHAPE, fps=60.0)["phone"]
        assert v.verify(r, FRAME_SHAPE, fps=60.0)["phone"]

    def test_low_fps_floor_keeps_frames(self):
        """4.5fps：时长换算不足 1 帧，帧数下限 3 帧兜底（与原行为一致）。"""
        v = _make_verifier()
        r = self._verified_result()
        for _ in range(2):
            assert not v.verify(r, FRAME_SHAPE, fps=4.5)["phone"]
        assert v.verify(r, FRAME_SHAPE, fps=4.5)["phone"]

    def test_zero_fps_falls_back_to_30(self):
        """fps=0（启动初期 FPSMeter 未就绪）：按 30fps 处理，不崩溃。"""
        v = _make_verifier()
        r = self._verified_result()
        for _ in range(2):
            assert not v.verify(r, FRAME_SHAPE, fps=0.0)["phone"]
        assert v.verify(r, FRAME_SHAPE, fps=0.0)["phone"]


# ═══════════════════════════════════════════════════════════════
# 场景 13：PENDING 中性化（批次二）—— 抖动一次不打断已累积的验证
# ═══════════════════════════════════════════════════════════════

class TestPendingNeutral:
    """PENDING 为中性态：不清零不累计；REJECTED / 检出消失才清零。"""

    @staticmethod
    def _verified_result():
        return _result(
            boxes=[(260.0, 140.0, 380.0, 290.0)],  # IoU 高 → VERIFIED
            scores=[0.85], cls_ids=[5], face_roi=FACE_ROI,
        )

    @staticmethod
    def _pending_result():
        """远处移动手机（dist_ratio>2.5 且位移大）→ PENDING。"""
        return _result(
            boxes=[(25.0, 10.0, 45.0, 30.0)],
            scores=[0.60], cls_ids=[5], face_roi=FACE_ROI,
        )

    def test_pending_does_not_reset_run(self):
        """2 帧 VERIFIED → 1 帧 PENDING → 再 1 帧 VERIFIED 即达 3 帧输出 True。"""
        v = _make_verifier()
        v.verify(self._verified_result(), FRAME_SHAPE)
        v.verify(self._verified_result(), FRAME_SHAPE)
        # PENDING 帧：不累计也不清零
        flags = v.verify(self._pending_result(), FRAME_SHAPE)
        assert not flags["phone"]
        assert "PENDING" in v.last_verdicts.values()
        # 第 3 帧 VERIFIED：计数 2 → 3 → True（旧实现此处被清零后仅 1）
        flags = v.verify(self._verified_result(), FRAME_SHAPE)
        assert flags["phone"], "PENDING 不应打断连续验证计数"

    def test_rejected_resets_run(self):
        """REJECTED（远处静止）帧清零计数。"""
        v = _make_verifier()
        v.verify(self._verified_result(), FRAME_SHAPE)
        v.verify(self._verified_result(), FRAME_SHAPE)
        r_far = _result(
            boxes=[(10.0, 10.0, 30.0, 30.0)],  # 远处静止
            scores=[0.60], cls_ids=[5], face_roi=FACE_ROI,
        )
        # 从贴脸跳到远处的第一帧：相对上一帧（贴脸中心）位移大 → PENDING
        v.verify(r_far, FRAME_SHAPE)
        # 第二帧起位置稳定 → REJECTED → 计数清零
        flags = v.verify(r_far, FRAME_SHAPE)
        assert not flags["phone"]
        assert "REJECTED" in v.last_verdicts.values()
        # 需重新累积 3 帧 VERIFIED
        v.verify(self._verified_result(), FRAME_SHAPE)
        flags = v.verify(self._verified_result(), FRAME_SHAPE)
        assert not flags["phone"], "REJECTED 清零后 2 帧不应报"
        assert v.verify(self._verified_result(), FRAME_SHAPE)["phone"]

    def test_detection_disappearance_resets_run(self):
        """phone 检出整帧消失 → 清零（防止信号永久保持）。"""
        v = _make_verifier()
        for _ in range(3):
            v.verify(self._verified_result(), FRAME_SHAPE)
        assert v.verify(self._verified_result(), FRAME_SHAPE)["phone"]
        # 整帧无 phone 检出
        r_none = _result(boxes=[], scores=[], cls_ids=[], face_roi=FACE_ROI)
        for _ in range(3):
            flags = v.verify(r_none, FRAME_SHAPE)
            assert not flags["phone"], "检出消失后信号应清除"

    def test_first_ever_pending_does_not_crash(self, monkeypatch):
        """回归（2026-09-28）：某类**首次登场即全 PENDING**，不得 KeyError。

        PENDING 分支不写 `_verified_run` 键——若该类从未经历过 VERIFIED /
        REJECTED / 检出消失（键从未被写入），旧实现在
        `flags[cls_] = self._verified_run[cls_] >= required` 裸读直接崩
        （2026-09-28 复拍素材回放实测触发；此前实机/旧素材未炸，纯属该类
        首帧判定恰为 VERIFIED/REJECTED 的运气——现场是抽奖式崩溃）。
        用 monkeypatch 强制 PENDING 判定，确定性复现该分支（真实几何里
        新验证器首帧远处框是 REJECTED，凑不出这条路径）。
        契约：无历史 = 计数 0 → flag False。
        """
        v = _make_verifier()
        # feat 需含 verify() 消费的键（iou_face/dist_ratio，2026-09-28 贴脸
        # 信号读取）；dist_ratio 给大值确保不判贴脸，只测 PENDING 路径本身
        monkeypatch.setattr(
            v, "_judge_box",
            lambda *a, **k: (BoxVerdict.PENDING,
                             {"iou_face": 0.0, "dist_ratio": 9.9}))
        r = _result(
            boxes=[(25.0, 10.0, 45.0, 30.0)],
            scores=[0.60], cls_ids=[5], face_roi=FACE_ROI)
        flags = v.verify(r, FRAME_SHAPE)   # 旧实现：此处 KeyError('phone')
        assert not flags["phone"], "无历史的 PENDING 应输出 False"
        assert v._verified_run.get("phone", 0) == 0, "PENDING 不应写计数"


# ═══════════════════════════════════════════════════════════════
# 贴脸信号（2026-09-28 (a) 方案）：香烟"即报但贴脸才报"的几何依据
# ═══════════════════════════════════════════════════════════════

class TestNearFaceFlag:
    """flags 新增 {cls}_near_face：IoU 超阈或中心距 < center_dist 之一成立。

    背景（04 素材实测）：烟拿在手里低位不抽，几何判 REJ(0.84) 但旧"出现即报"
    无视判定持续报警；细长物（笔/遥控器）误检 ≥0.35 也立即触发。
    贴脸信号让即报收紧为「叼到嘴边才报」。注意**不含手部活跃区**——
    手持（胸前/腿上）≠ 贴脸，这正是与 VERIFIED 判定的关键差异。
    """

    def test_cigarette_at_mouth_is_near_face(self):
        """嘴边香烟（与人脸框重叠）→ cigarette_near_face=True。"""
        v = _make_verifier()
        r = _result(
            boxes=[FACE_ROI, (300.0, 240.0, 345.0, 278.0)],  # face + 嘴边烟
            scores=[0.95, 0.80], cls_ids=[0, 6], face_roi=FACE_ROI,
        )
        flags = v.verify(r, FRAME_SHAPE)
        assert flags["cigarette_near_face"] is True

    def test_cigarette_held_low_is_not_near_face(self):
        """手里低位拿着（远离脸、静止→REJ）→ near_face=False。"""
        v = _make_verifier()
        far = (25.0, 10.0, 45.0, 30.0)
        r = _result(
            boxes=[FACE_ROI, far], scores=[0.95, 0.84], cls_ids=[0, 6],
            face_roi=FACE_ROI,
        )
        v.verify(r, FRAME_SHAPE)          # 第一帧：建立跟踪基准
        flags = v.verify(r, FRAME_SHAPE)  # 第二帧：静止 → REJ
        assert not flags["cigarette_near_face"], "低位持烟不应判贴脸"

    def test_hand_zone_without_near_face(self):
        """手区内但远离脸：VER 判 VERIFIED（手区路径）但 near_face=False。

        这是与 VERIFIED 的关键差异用例：宽 person 框 + 偏左脸 + 右侧手区
        内的烟——手持成立（VER）、贴脸不成立。旧"出现即报"会因检出+VER
        报警；(a) 方案下 near_face=False 不报。
        """
        v = _make_verifier()
        wide_person = (100.0, 80.0, 620.0, 470.0)
        left_face = (120.0, 150.0, 220.0, 280.0)   # 中心 (170, 215)
        # 手区：x 140~580, y 138~314（person 15%~60% 带）
        cig_in_zone_far_from_face = (480.0, 230.0, 520.0, 270.0)  # 中心 (500,250)
        r = _result(
            boxes=[wide_person, left_face, cig_in_zone_far_from_face],
            scores=[0.95, 0.90, 0.84], cls_ids=[4, 0, 6],
            face_roi=left_face,
        )
        # VER 锁存需 3 帧（min_verified_frames）；near_face 无锁存逐帧即时——
        # 首帧即可断言 near_face，第 3 帧起断言 VERIFIED
        assert not v.verify(r, FRAME_SHAPE)["cigarette_near_face"]
        v.verify(r, FRAME_SHAPE)
        flags = v.verify(r, FRAME_SHAPE)
        assert flags["cigarette"], "手区内应 VERIFIED（既有行为不变）"
        assert not flags["cigarette_near_face"], (
            "手区手持 ≠ 贴脸——中心距 face 约 2.5×脸高，不应判贴脸"
        )

    def test_no_face_leaves_near_face_absent(self):
        """无人脸参照早退路径：无 near_face 键（消费方 .get 默认 False）。"""
        v = _make_verifier()
        r = _result(
            boxes=[(300.0, 240.0, 345.0, 278.0)], scores=[0.8],
            cls_ids=[6], face_roi=None,
        )
        flags = v.verify(r, FRAME_SHAPE)
        assert flags.get("cigarette_near_face", False) is False


# ═══════════════════════════════════════════════════════════════
# 场景 14：同类最高置信度框跟踪（批次二）—— 多框不互相覆盖
# ═══════════════════════════════════════════════════════════════

class TestHighestConfidenceTracking:
    """跨帧跟踪中心只跟随同类最高置信度框。"""

    def test_primary_box_center_tracked(self):
        """静止的贴脸手机 + 移动的远处手机：跟踪锚定高置信贴脸框。

        若仍按"逐框覆盖"实现，远处手机每帧最后写入会把贴脸手机的
        上一帧中心顶掉，导致下一帧贴脸手机位移计算失真。
        """
        v = _make_verifier()
        near = (260.0, 140.0, 380.0, 290.0)   # 贴脸，置信高（跟踪目标）
        r = _result(
            boxes=[near, (10.0, 10.0, 30.0, 30.0)],  # 远处手机在前
            scores=[0.85, 0.60],
            cls_ids=[5, 5],
            face_roi=FACE_ROI,
        )
        v.verify(r, FRAME_SHAPE)
        # 跟踪中心应是贴脸手机中心 (320, 215)，而非远框中心 (20, 20)
        assert v._prev_centers["phone"] == (320.0, 215.0), (
            f"跟踪中心应取最高置信框，实得 {v._prev_centers['phone']}"
        )

    def test_frame_order_irrelevant(self):
        """最高置信框排在后面时，前面的低置信框不污染位移基准。"""
        v = _make_verifier()
        near = (260.0, 140.0, 380.0, 290.0)
        r = _result(
            boxes=[near, (10.0, 10.0, 30.0, 30.0)],
            scores=[0.85, 0.60],
            cls_ids=[5, 5],
            face_roi=FACE_ROI,
        )
        r_reversed = _result(
            boxes=[(10.0, 10.0, 30.0, 30.0), near],  # 顺序对调
            scores=[0.60, 0.85],
            cls_ids=[5, 5],
            face_roi=FACE_ROI,
        )
        v.verify(r, FRAME_SHAPE)
        v.verify(r_reversed, FRAME_SHAPE)
        assert v._prev_centers["phone"] == (320.0, 215.0)


# ═══════════════════════════════════════════════════════════════
# 场景 15：静止阈值人脸高度归一化（批次二）—— 分辨率无关
# ═══════════════════════════════════════════════════════════════

class TestStationaryRatioScale:
    """stationary_face_ratio：同样物理位移在小脸（远距/低分辨率）下更"动"，
    在大脸（近距/高分辨率）下更"静"——阈值随脸高等比缩放。"""

    def test_same_shift_small_face_is_moving(self):
        """脸高 65（阈值 0.04×65=2.6px）：位移 4px > 阈值 → 远处移动 → PENDING。"""
        v = _make_verifier()
        small_face = (300.0, 180.0, 340.0, 245.0)  # 高 65，中心 (320, 212.5)
        r1 = _result(boxes=[(10.0, 10.0, 30.0, 30.0)], scores=[0.6],
                     cls_ids=[5], face_roi=small_face)
        r2 = _result(boxes=[(14.0, 10.0, 34.0, 30.0)], scores=[0.6],   # 位移 4px
                     cls_ids=[5], face_roi=small_face)
        v.verify(r1, FRAME_SHAPE)
        v.verify(r2, FRAME_SHAPE)
        assert v.last_features["phone"]["verdict"] == "PENDING"

    def test_same_shift_large_face_is_stationary(self):
        """脸高 130（阈值 5.2px）：同样 4px 位移 < 阈值 → 远处静止 → REJECTED。"""
        v = _make_verifier()
        r1 = _result(boxes=[(10.0, 10.0, 30.0, 30.0)], scores=[0.6],
                     cls_ids=[5], face_roi=FACE_ROI)
        r2 = _result(boxes=[(14.0, 10.0, 34.0, 30.0)], scores=[0.6],
                     cls_ids=[5], face_roi=FACE_ROI)
        v.verify(r1, FRAME_SHAPE)
        v.verify(r2, FRAME_SHAPE)
        assert v.last_features["phone"]["verdict"] == "REJECTED"


# ═══════════════════════════════════════════════════════════════
# 2026-10-28 PENDING 锁存限时：持续 PENDING 超过 pending_hold_frames 帧后
# 锁存衰减清零。背景（灰框报警复盘）：PENDING 中性桥接原为吸收单帧抖动，
# 但手机侧举时大量帧被透视门判 PENDING（显示灰 REJ），锁存被无桥接时长
# 撑住，行为持续 5s 时钟照样攒满 → DANGER——「灰框数十秒仍供弹使用信号」。
# 短桥接（眨眼级抖动）不受影响。0 = 旧行为（不限时）。
# ═══════════════════════════════════════════════════════════════

_PHONE_VER_BOX = [280, 160, 340, 240]   # 与脸 IoU≈0.37 → VERIFIED
_PHONE_PEN_BOX = [300, 429, 340, 469]   # dist_ratio≈1.8、区外 → PENDING


class TestPendingHold:

    def _feed(self, verifier, box, n):
        # 带上 person 框：无 person 时 verify 走 face 兜底区带（y 覆盖脸下
        # 全域），PENDING 测试框会被兜底区带误判 VER——测试语义失真
        res = _result([PERSON_BOX, box], [0.9, 0.9],
                      [MERGED_CLASSES.index("person"), MERGED_CLASSES.index("phone")],
                      face_roi=FACE_ROI)
        flags = None
        for _ in range(n):
            flags = verifier.verify(res, FRAME_SHAPE)
        return flags

    def test_lock_established(self):
        """连续 VERIFIED 3 帧 → 锁存建立。"""
        v = _make_verifier()
        assert self._feed(v, _PHONE_VER_BOX, 4)["phone"] is True

    def test_short_pending_bridges(self):
        """锁存后 10 帧 PENDING（< hold 15）：桥接保持（眨眼级抖动语义不变）。"""
        v = _make_verifier()
        self._feed(v, _PHONE_VER_BOX, 4)
        flags = self._feed(v, _PHONE_PEN_BOX, 10)
        assert flags["phone"] is True

    def test_long_pending_decays(self):
        """锁存后 30 帧 PENDING（> hold 15）：锁存衰减，使用信号断开。"""
        v = _make_verifier()
        self._feed(v, _PHONE_VER_BOX, 4)
        flags = self._feed(v, _PHONE_PEN_BOX, 30)
        assert flags["phone"] is False, "持续 PENDING 超限后锁存应衰减"

    def test_hold_zero_recovers_old_behavior(self):
        """pending_hold_frames=0 = 旧行为（PENDING 无限桥接）。"""
        v = _make_verifier(pending_hold_frames=0)
        self._feed(v, _PHONE_VER_BOX, 4)
        flags = self._feed(v, _PHONE_PEN_BOX, 40)
        assert flags["phone"] is True

    def test_verified_rebuilds_after_decay(self):
        """衰减后重新 VERIFIED：计数重建，短桥接窗口重置。"""
        v = _make_verifier()
        self._feed(v, _PHONE_VER_BOX, 4)
        self._feed(v, _PHONE_PEN_BOX, 30)      # 衰减
        flags = self._feed(v, _PHONE_VER_BOX, 4)
        assert flags["phone"] is True           # 重新建立

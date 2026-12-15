"""
个性化基线模块单元测试 (INNO-2)。
适配新版本 src/baseline.py 的 PersonalBaselineFuser 接口。
不依赖 torch/onnxruntime——纯 NumPy 逻辑。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline import PersonalBaselineFuser


@pytest.fixture
def fusion_config():
    return {
        "personal_baseline": {
            "fusion": {
                "ae_weight": 0.6,
                "perclos_weight": 0.4,
                "warn_threshold": 0.65,
                "danger_threshold": 0.75,
                "critical_threshold": 0.85,
            }
        }
    }


@pytest.fixture
def fuser(fusion_config):
    return PersonalBaselineFuser(fusion_config)


class TestFuseWeighted:
    """融合加权测试。"""

    def test_fuse_normal(self, fuser):
        """正常状态：低异常分 + 低 PERCLOS → NORMAL。"""
        score, level = fuser.fuse(0.2, 0.1)
        assert level == "NORMAL"
        expected = 0.6 * 0.2 + 0.4 * 0.1  # = 0.16
        assert abs(score - expected) < 0.001, f"score={score}, expected={expected}"

    def test_fuse_warning(self, fuser):
        """WARNING：中等分数。"""
        score, level = fuser.fuse(0.7, 0.6)
        expected = 0.6 * 0.7 + 0.4 * 0.6  # = 0.66
        assert abs(score - expected) < 0.001
        assert level in ("WARNING", "NORMAL")

    def test_fuse_danger(self, fuser):
        """DANGER：分数 > danger_threshold。"""
        score, level = fuser.fuse(0.8, 0.7)
        expected = 0.6 * 0.8 + 0.4 * 0.7  # = 0.76
        assert abs(score - expected) < 0.001
        assert level == "DANGER"

    def test_fuse_critical(self, fuser):
        """CRITICAL：高异常分 + 高 PERCLOS。"""
        score, level = fuser.fuse(0.9, 0.9)
        expected = 0.6 * 0.9 + 0.4 * 0.9  # = 0.90
        assert abs(score - expected) < 0.001
        assert level == "CRITICAL"


class TestWeightsSum:
    """权重验证。"""

    def test_weights_from_config(self, fusion_config):
        fuser = PersonalBaselineFuser(fusion_config)
        assert abs(fuser.ae_weight + fuser.perclos_weight - 1.0) < 0.001, \
            f"权重和不为1: {fuser.ae_weight} + {fuser.perclos_weight}"


class TestThresholdClassification:
    """阈值分级测试。"""

    def test_warn_threshold_boundary(self, fuser):
        """刚好到达 warn 阈值。"""
        # 0.6 * x + 0.4 * x = x = 0.65 → x = 0.65
        score, level = fuser.fuse(0.65, 0.65)
        assert level in ("WARNING", "DANGER", "CRITICAL")
        assert level != "NORMAL"

    def test_danger_threshold_boundary(self, fuser):
        """刚好到达 danger 阈值。"""
        score, level = fuser.fuse(0.75, 0.75)
        assert level in ("DANGER", "CRITICAL")

    def test_critical_threshold_boundary(self, fuser):
        """刚好到达 critical 阈值。"""
        score, level = fuser.fuse(0.85, 0.85)
        assert level == "CRITICAL"


class TestAttentionEscalation:
    """协同注意力升级测试。"""

    def test_escalation_0_no_change(self, fuser):
        score, level = fuser.fuse(0.5, 0.5, attention_escalation=0)
        # 分数 = 0.6*0.5 + 0.4*0.5 = 0.5，等级 = NORMAL
        assert level == "NORMAL"

    def test_escalation_1_upgrades(self, fuser):
        score_no_esc, level_no_esc = fuser.fuse(0.5, 0.5, attention_escalation=0)
        score_esc, level_esc = fuser.fuse(0.5, 0.5, attention_escalation=1)
        # escalation 不改变分数，但提升等级
        assert score_esc == score_no_esc
        assert level_esc != "NORMAL"

    def test_escalation_capped_at_critical(self, fuser):
        """escalation 不能超过 CRITICAL（max=3）。"""
        score, level = fuser.fuse(0.9, 0.9, attention_escalation=2)
        assert level == "CRITICAL"


# ═══════════════════════════════════════════════════════════════
# 1-2 重标定（2026-09-13）：PERCLOS 支持约束 + 归一化以 mean 为中心
# ═══════════════════════════════════════════════════════════════

class TestPerclosSupportConstraint:
    """支持约束：异常分再高，无 PERCLOS 证据不得经融合层抬级。"""

    def test_high_anomaly_low_perclos_stays_normal(self, fuser):
        """异常分封顶 + PERCLOS 低于支持下限 → NORMAL（原 P0-1 误报路径）。"""
        score, level = fuser.fuse(1.0, 0.1)
        assert level == "NORMAL"
        assert abs(score - 0.64) < 0.001  # 0.6×1.0 + 0.4×0.1，分数照常计算（供显示/记录）

    def test_boundary_just_below_floor(self, fuser):
        """0.249 < 0.25 支持下限 → 仍 NORMAL。"""
        _, level = fuser.fuse(1.0, 0.249)
        assert level == "NORMAL"

    def test_boundary_at_floor(self, fuser):
        """恰好达到支持下限：融合恢复抬级能力。"""
        score, level = fuser.fuse(1.0, 0.25)
        # 0.6×1.0 + 0.4×0.25 = 0.70 ≥ 0.65 → WARNING
        assert level == "WARNING"

    def test_normal_frame_score_below_02(self, fuser):
        """验收项：正常帧（异常分≈0 + PERCLOS≈0）融合分 ≤ 0.2。"""
        score, level = fuser.fuse(0.0, 0.0)
        assert score <= 0.2
        assert level == "NORMAL"

    def test_same_direction_with_rules(self, fuser):
        """同向性：perclos_norm=0.7（实际 0.35，规则已 DANGER）时融合
        等级不落在规则之下——放大器只放大，不拖后腿。"""
        score, level = fuser.fuse(0.8, 0.7)
        # 0.6×0.8 + 0.4×0.7 = 0.76 → DANGER（与规则同向）
        assert level in ("DANGER", "CRITICAL")


class TestAnomalyRecentring:
    """归一化以 mean 为中心：正常帧 → 0（原实现为 0.609，评审 P0-1）。"""

    # 真实基线统计量（models/baseline/stats.npy，2026-08-28）
    MEAN, STD = 4.413463e-4, 9.446030e-5

    def test_mse_at_mean_gives_zero(self):
        from src.baseline import BaselineCalibrator
        assert BaselineCalibrator._anomaly_from_mse(
            self.MEAN, self.MEAN, self.STD, 3.0) == 0.0

    def test_mse_at_old_threshold_gives_one(self):
        from src.baseline import BaselineCalibrator
        # 浮点消元使 (mean+3σ)-mean 与 3σ 有 ~1e-15 相对误差，用 approx
        assert BaselineCalibrator._anomaly_from_mse(
            self.MEAN + 3 * self.STD, self.MEAN, self.STD, 3.0) == pytest.approx(1.0)

    def test_mse_midway_half(self):
        from src.baseline import BaselineCalibrator
        v = BaselineCalibrator._anomaly_from_mse(
            self.MEAN + 1.5 * self.STD, self.MEAN, self.STD, 3.0)
        assert abs(v - 0.5) < 1e-9

    def test_below_mean_clamped_zero(self):
        from src.baseline import BaselineCalibrator
        assert BaselineCalibrator._anomaly_from_mse(
            1e-5, self.MEAN, self.STD, 3.0) == 0.0

    def test_above_threshold_clamped_one(self):
        from src.baseline import BaselineCalibrator
        assert BaselineCalibrator._anomaly_from_mse(
            self.MEAN + 10 * self.STD, self.MEAN, self.STD, 3.0) == 1.0

    def test_zero_std_degenerate(self):
        """σ=0 退化：按与 mean 的大小关系二值。"""
        from src.baseline import BaselineCalibrator
        assert BaselineCalibrator._anomaly_from_mse(5.0, 4.0, 0.0, 3.0) == 1.0
        assert BaselineCalibrator._anomaly_from_mse(3.5, 4.0, 0.0, 3.0) == 0.0


# ═══════════════════════════════════════════════════════════════
# 重新采集入口（2026-09-18 修复）：基线已存在时两条入口原被短路
# ═══════════════════════════════════════════════════════════════

class TestRecalibrationEntry:
    """基线存在时「重新校准」必须可用。

    缺陷背景：基线文件一旦存在，构造时 _try_load_baseline() 即置
    is_calibrated=True，而 run() 与 collect_baseline_frame() 都以该标志
    提前返回——换驾驶员/换模型后无法重采，且界面无入口。
    """

    @staticmethod
    def _calibrator_config():
        return {
            "camera": {"device_id": 0, "width": 1920, "height": 1080, "fps": 30},
            "personal_baseline": {
                "enabled": True,
                "camera_adjust_sec": 0,
                "collection_duration_sec": 30.0,
                "collection_timeout_sec": 60.0,
                "sample_interval_ms": 200,
                "roi_size": [128, 128],
                # 2026-09-25：原 autoencoder_epochs / lr 已随自编码器移除
                "pca_variance_target": 0.95,
                "pca_max_components": 48,
                "anomaly_std_multiplier": 3.0,
                "ema_alpha": 0.01,
                "fusion": {
                    "ae_weight": 0.6, "perclos_weight": 0.4,
                    "warn_threshold": 0.65, "danger_threshold": 0.75,
                    "critical_threshold": 0.85,
                },
            },
        }

    def test_existing_baseline_blocks_online_capture(self):
        """缺陷复现：已校准状态下 collect_baseline_frame 直接返回 True、不采集。"""
        from src.baseline import BaselineCalibrator
        c = BaselineCalibrator(self._calibrator_config())
        c.is_calibrated = True  # 模拟 models/baseline/ 下已有基线
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert c.collect_baseline_frame(frame, (10, 10, 100, 100)) is True
        assert c.collected_frames == 0

    def test_prepare_recalibration_reopens_capture(self):
        """复位后在线采集重新生效（返回 False 表示继续采集）。"""
        from src.baseline import BaselineCalibrator
        c = BaselineCalibrator(self._calibrator_config())
        c.is_calibrated = True
        c.prepare_recalibration()
        assert c.is_calibrated is False
        assert c.collected_frames == 0
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert c.collect_baseline_frame(frame, (10, 10, 100, 100)) is False
        assert c.collected_frames == 1, "复位后应真正开始累积基线帧"

    def test_run_force_bypasses_skip(self, monkeypatch):
        """run(force=True) 不再因已有基线而跳过（相机不可用时如实返回 False）。"""
        import src.baseline as bl
        monkeypatch.setattr(bl.time, "sleep", lambda *_: None)

        class _DeadCap:
            def isOpened(self):
                return False
            def release(self):
                pass

        monkeypatch.setattr(bl.cv2, "VideoCapture", lambda *a, **k: _DeadCap())

        c = bl.BaselineCalibrator(self._calibrator_config())
        c.is_calibrated = True
        assert c.run() is True, "不带 force：已有基线应跳过"
        assert c.run(force=True) is False, (
            "带 force：应真正尝试采集（此处相机不可用 → False），"
            "而不是被 is_calibrated 短路成 True"
        )

    def test_open_camera_uses_configured_device_id(self, monkeypatch):
        """run() 打开摄像头须用 config.camera.device_id（原实现写死 0）。"""
        import src.baseline as bl
        seen = {}

        class _DeadCap:
            def isOpened(self):
                return False
            def release(self):
                pass

        def _fake_capture(device_id, *args):
            seen["device_id"] = device_id
            return _DeadCap()

        monkeypatch.setattr(bl.cv2, "VideoCapture", _fake_capture)
        cfg = self._calibrator_config()
        cfg["camera"]["device_id"] = 2           # 模拟 USB 重插后编号漂移
        c = bl.BaselineCalibrator(cfg)
        c._open_camera()
        assert seen["device_id"] == 2, (
            f"应使用配置的设备号，实际用了 {seen.get('device_id')}"
        )


# ═══════════════════════════════════════════════════════════════
# 2026-09-25 INNO-2 改造：统计人脸基线（纯 NumPy，替代卷积自编码器）
# ═══════════════════════════════════════════════════════════════

_SYN_H = _SYN_W = 32          # 合成 ROI 用小尺寸加速；类本身不关心分辨率


def _synth_faces(n: int, seed: int = 0, noise: float = 0.03,
                 base_shift: float = 0.0) -> np.ndarray:
    """合成 n 帧「同一个人的脸」：固定基准图 + 高斯噪声 (+ 可选整体偏移)。

    Returns:
        (n, _SYN_H, _SYN_W, 1) float32，值域 [0,1] —— 与生产 ROI 契约一致
        （生产是 128×128×1，见 config: personal_baseline.roi_size）。
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:_SYN_H, 0:_SYN_W]
    base = ((np.sin(xx / 4.0) * np.cos(yy / 5.0) + 1.0) / 2.0).astype(np.float32)
    base = base + np.float32(base_shift)
    frames = [np.clip(base + rng.normal(0, noise, base.shape), 0, 1)
              for _ in range(n)]
    return np.stack(frames).astype(np.float32)[..., np.newaxis]


def _detached_calibrator(config: dict, tmp_path):
    """构造一个**不带已加载基线**的校准器。

    ⚠️ `tmp_path` 是**必填**参数，这不是啰嗦——2026-09-25 踩过：助手函数若允许
    省略，测试里的 `_fit_baseline()` 会把基线写进**生产模型目录**
    （`models/baseline/face_baseline.npz`），污染真实基线，并让随后所有加载
    基线的管线测试拿到这份垃圾（维度不符而崩）。把临时路径设为必填，
    "忘记传" 这个错误在类型层面就不可能发生。
    """
    from src.baseline import BaselineCalibrator
    c = BaselineCalibrator(config)
    c._model = None
    c.is_calibrated = False
    c._model_path = Path(tmp_path) / "face_baseline.npz"
    return c


class TestStatisticalFaceBaseline:
    """纯 NumPy 统计人脸基线（PCA）的行为契约。"""

    def test_normal_frames_reconstruct_well(self):
        """同一人的正常脸应被主成分子空间很好地重建。"""
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(variance_target=0.9, max_components=8)
        k = m.fit(_synth_faces(120, seed=1))
        assert 1 <= k <= 8, f"主成分数应在 1..8，实得 {k}"
        mses = m.reconstruction_mse_batch(_synth_faces(30, seed=2))
        assert float(np.mean(mses)) < 0.01, (
            f"正常脸重建误差应很小，实得均值 {float(np.mean(mses)):.6f}"
        )

    def test_abnormal_frame_scores_higher_than_normal(self):
        """判别力：明显偏离的脸，重建误差必须显著更大（否则检测器无意义）。"""
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(variance_target=0.9, max_components=8)
        m.fit(_synth_faces(120, seed=1))
        normal = float(m.reconstruction_mse(_synth_faces(1, seed=2)[0]))
        abnormal = float(m.reconstruction_mse(
            _synth_faces(1, seed=3, base_shift=0.45)[0]))
        assert abnormal > normal * 5, (
            f"异常脸误差应远大于正常脸，normal={normal:.6f} abnormal={abnormal:.6f}"
        )

    def test_max_components_caps_k(self):
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(variance_target=0.999, max_components=4)
        assert m.fit(_synth_faces(80, seed=4)) == 4

    def test_k_cannot_exceed_sample_count(self):
        """k 受 N−1 约束（Gram 矩阵的秩上限）。"""
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(variance_target=0.999, max_components=64)
        assert m.fit(_synth_faces(5, seed=5)) <= 4

    def test_too_few_frames_raises(self):
        from src.baseline import StatisticalFaceBaseline
        with pytest.raises(ValueError):
            StatisticalFaceBaseline().fit(_synth_faces(1, seed=6))

    def test_unfitted_raises(self):
        from src.baseline import StatisticalFaceBaseline
        with pytest.raises(RuntimeError):
            StatisticalFaceBaseline().reconstruction_mse(_synth_faces(1, seed=7)[0])

    def test_dim_mismatch_raises_clear_error(self):
        """维度防护：换分辨率时应清晰报错，而非 numpy 广播出诡异结果。"""
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(max_components=4)
        m.fit(_synth_faces(30, seed=13))
        with pytest.raises(ValueError, match="维度"):
            m.reconstruction_mse(np.zeros((16, 16, 1), dtype=np.float32))

    def test_save_load_roundtrip(self, tmp_path):
        """持久化往返：重建误差必须一致，尺度统计量必须带回。"""
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(variance_target=0.9, max_components=8)
        m.fit(_synth_faces(60, seed=8))
        before = m.reconstruction_mse_batch(_synth_faces(10, seed=9))
        p = tmp_path / "b.npz"
        m.save(p, scale={"mean": 0.01, "std": 0.002})

        m2 = StatisticalFaceBaseline()
        scale = m2.load(p)
        after = m2.reconstruction_mse_batch(_synth_faces(10, seed=9))
        assert scale == {"mean": 0.01, "std": 0.002}
        assert np.allclose(before, after, rtol=1e-3), "载入后重建误差应一致"

    def test_load_without_scale_returns_empty(self, tmp_path):
        from src.baseline import StatisticalFaceBaseline
        m = StatisticalFaceBaseline(max_components=4)
        m.fit(_synth_faces(30, seed=10))
        p = tmp_path / "b.npz"
        m.save(p)
        assert StatisticalFaceBaseline().load(p) == {}


class TestHoldoutScaleCalibration:
    """⭐ 本次改造的核心回归：异常分尺度必须按**留出集**校准。

    缺陷背景（2026-09-25 实测取证）：原实现用**拟合帧自身**的重建误差当
    mean/std，量到的是「拟合误差」（≈0）而非「泛化误差」——实测
    `mean=0.000598 / std=0.0001235`，归一化跨度仅 0.00037，使约 **2 个灰度级**
    的正常漂移就被打到 **0.64 分**（6 次基线实测均值 0.6393~0.6509）。
    融合层 `0.6×异常分 + 0.4×PERCLOS_norm ≥ 0.65` 因此常驻高分，把报警门槛
    从「不可触发」系统性拉低到「原始 PERCLOS ≥ 0.33」。

    本测试锁死的契约：**没参与拟合的正常帧，异常分必须接近 0**。
    """

    @staticmethod
    def _config():
        cfg = TestRecalibrationEntry._calibrator_config()
        # 必须与合成 ROI 尺寸一致：BaselineCalibrator 在加载期会校验
        # 基线维度 == roi_size[0]*roi_size[1]，不一致就拒绝加载（2026-09-25）
        cfg["personal_baseline"]["roi_size"] = [_SYN_H, _SYN_W]
        return cfg

    def test_unseen_normal_frames_score_near_zero(self, tmp_path):
        """留出集校准后，同分布的新帧平均异常分必须接近 0（远低于 0.64）。"""
        c = _detached_calibrator(self._config(), tmp_path)
        c._baseline_frames.extend(list(_synth_faces(150, seed=11)))
        c._fit_baseline()
        assert c.is_calibrated, "拟合后应置为已校准"
        assert c._stats is not None and c._stats["std"] > 0, "尺度统计量应有效"

        scores = [
            c._anomaly_from_mse(
                c._model.reconstruction_mse(f),
                c._stats["mean"], c._stats["std"], c.anomaly_std_multiplier,
            )
            for f in _synth_faces(40, seed=12)      # 全新的、没见过的帧
        ]
        mean_score = float(np.mean(scores))
        assert mean_score < 0.25, (
            f"留出集校准后，没见过的正常帧平均异常分应接近 0，"
            f"实得 {mean_score:.3f}（改造前实测 0.64）"
        )

    def test_stats_come_from_holdout_not_fit_set(self, tmp_path):
        """尺度的 mean 必须反映**泛化**误差，不能是被拟合帧"记住"后的拟合误差。"""
        c = _detached_calibrator(self._config(), tmp_path)
        c._baseline_frames.extend(list(_synth_faces(150, seed=14)))
        c._fit_baseline()
        # 拿一批**全新**帧算真实重建误差，应与校准用的 mean 同量级——
        # 若 mean 来自拟合集，它会远小于这个真实值（那正是 0.64 的成因）
        fresh = c._model.reconstruction_mse_batch(_synth_faces(40, seed=15))
        assert c._stats["mean"] > 0.0
        ratio = float(np.mean(fresh)) / c._stats["mean"]
        assert 0.2 < ratio < 5.0, (
            f"校准 mean 应与未见帧的真实误差同量级，实得比值 {ratio:.3f}"
            f"（校准 mean={c._stats['mean']:.6f}, 未见帧均值={float(np.mean(fresh)):.6f}）"
        )

    def test_fit_saves_single_npz(self, tmp_path):
        """持久化收敛为单文件（原为 autoencoder.pth + stats.npy 两件套）。"""
        c = _detached_calibrator(self._config(), tmp_path)
        c._baseline_frames.extend(list(_synth_faces(120, seed=16)))
        c._fit_baseline()
        assert c._model_path.exists(), "应产出单个 .npz"
        assert list(tmp_path.iterdir()) == [c._model_path], (
            "不应再产出第二个文件（原 stats.npy 已并入同一 npz）"
        )
        # 重新构造时应能从这个文件载回（含尺度统计量）
        c2 = _detached_calibrator(self._config(), tmp_path)
        c2._try_load_baseline()
        assert c2.is_calibrated, "应能从 .npz 载回基线"
        assert abs(c2._stats["mean"] - c._stats["mean"]) < 1e-9
        assert c2._model.n_components == c._model.n_components

"""
INNO-2 个性化基线模块：统计人脸基线异常检测 + 多模态融合。

核心组件：
- StatisticalFaceBaseline: 纯 NumPy 统计人脸基线（PCA 人脸重建误差，**无训练**）
- BaselineCalibrator: 基线采集、拟合、重建误差异常检测
- PersonalBaselineFuser: 异常分 + PERCLOS 多模态融合（纯 NumPy，始终可用）

2026-09-25 改造（原「轻量级卷积自编码器」→ 统计基线）：

1. **输入输出契约完全不变** —— 仍是 128×128×1 灰度人脸 ROI、值域 [0,1]；
   异常度仍是「重建 MSE」；`_anomaly_from_mse` 的归一化语义不变。
2. **PCA 有闭式解，不需要训练** —— 用 Gram 技巧在 N×N（N≈基线帧数）上做特征分解，
   复杂度 O(N²·D) 而非 O(D³)（D=16384）。标定从「等 15 个 epoch」变成秒级完成，
   且不再需要在本机训练模型。
3. **尺度改按留出集校准（关键修复）** —— 旧实现用标定期内的 mean/std 做归一化，
   实测 std 极小（0.0001235），导致约 **2 个灰度级**的正常漂移就被打到 **0.64 分**；
   融合层因此常驻高分，把报警门槛从「不可触发」系统性拉低到「原始 PERCLOS ≥ 0.33」。
   现改为在**留出帧**上统计重建误差——mean/std 反映**泛化误差**而非拟合误差，
   正常帧的分数因此回到契约值 ≈ 0。
4. 连带收益：**src/ 对 PyTorch 的硬依赖归零**（torch ~1.5GB 不再是必需依赖）。

答辩叙事不变：「系统在开始检测前学习驾驶员的个人正常状态，偏离即视为异常」。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from collections import deque

# 项目根目录锚定（保证从任意工作目录运行都能找到模型/输出）
from src.platform_utils import get_project_root

_PROJECT_ROOT = get_project_root()

# 2026-09-25：原 PyTorch 可用性探测（`_TORCH_AVAILABLE` / `_pick_device`）已随
# 自编码器一并移除——本模块现在**零 PyTorch 依赖**。原先「无 torch 则降级」的
# 分支不再需要，因为不再有任何东西会因缺 torch 而不可用。


# ============================================================
# 多模态疲劳融合（始终可用，无外部依赖）
# ============================================================


class PersonalBaselineFuser:
    """个性化基线融合器。

    在线推理时融合：
    - 自编码器重建误差（异常分数）
    - PERCLOS 分数
    加权融合得出最终驾驶状态评估。
    """

    def __init__(self, config: dict):
        fusion_cfg = config["personal_baseline"]["fusion"]
        self.ae_weight = fusion_cfg["ae_weight"]
        self.perclos_weight = fusion_cfg["perclos_weight"]
        self.warn_threshold = fusion_cfg["warn_threshold"]
        self.danger_threshold = fusion_cfg["danger_threshold"]
        self.critical_threshold = fusion_cfg["critical_threshold"]
        # PERCLOS 支持约束（1-2，2026-09-13）：默认 0.25（perclos_norm 口径，
        # 对应实际 PERCLOS ≥ 0.125）
        self.perclos_support_floor = float(
            fusion_cfg.get("perclos_support_floor", 0.25))

    def fuse(
        self, ae_anomaly_score: float, perclos: float, attention_escalation: int = 0
    ) -> Tuple[float, str]:
        """融合自编码器异常分数与 PERCLOS。

        Args:
            ae_anomaly_score: 自编码器重建误差归一化分数 [0, 1]。
            perclos: PERCLOS 归一化值 [0, 1]（perclos/0.50，由管线传入）。
            attention_escalation: 协同注意力报警升级量 [0, 1]。

        Returns:
            (融合分数, 等级标签)。

        1-2 重标定（2026-09-13）：自编码器定位为"有 PERCLOS 支持时的加权
        放大器"，不是独立报警源——PERCLOS 低于支持下限时融合层不抬级，
        消除"正常画面基线分 + 姿态波动 → 无疲劳证据也推高等级"的误报路径
        （评审 P0-1：原归一化下正常帧异常分 = mean/(mean+3σ) ≈ 0.609）。
        """
        score = (
            self.ae_weight * ae_anomaly_score
            + self.perclos_weight * perclos
        )
        if score >= self.critical_threshold:
            level_idx = 3
        elif score >= self.danger_threshold:
            level_idx = 2
        elif score >= self.warn_threshold:
            level_idx = 1
        else:
            level_idx = 0

        # PERCLOS 支持约束：单一模态（自编码器）无论多异常，无 PERCLOS
        # 证据不允许经融合层抬级；分数照常返回（供 GUI 显示与日志记录）
        if perclos < self.perclos_support_floor:
            level_idx = 0

        level_idx = min(level_idx + attention_escalation, 3)
        levels = ["NORMAL", "WARNING", "DANGER", "CRITICAL"]
        return score, levels[level_idx]


# ============================================================
# 轻量级卷积自编码器（需 PyTorch）
# ============================================================

# ============================================================
# 统计人脸基线（纯 NumPy，无训练）—— 原「轻量级卷积自编码器」的替代
# ============================================================


class StatisticalFaceBaseline:
    """纯 NumPy 统计人脸基线：PCA 人脸重建误差。

    这是「自编码器」的**闭式解**版本——线性自编码器在 MSE 损失下的最优解就是
    PCA 子空间投影（Eckart–Young–Mirsky 定理）。因此**异常语义完全等价**：
    重建 MSE = 「这张脸偏离驾驶员个人正常脸的程度」。
    但不需要梯度下降、不需要 PyTorch、不需要 GPU，也没有 epoch 这一说。

    输入契约与原自编码器**完全一致**：128×128×1 灰度 ROI、值域 [0,1]
    （内部展平为 D=16384 维向量）。

    **Gram 技巧**：D 维协方差矩阵无法直接特征分解（O(D³)≈4×10¹²），
    但对 N 帧（N≈150~900）先算 N×N 的 Gram 矩阵再分解（O(N²·D)），
    由其特征向量反推主方向。因 N ≪ D，这一步秒级完成。
    """

    #: 主成分数量上限（防止 N 很大时维度爆炸，也让「压缩率」有界）
    MAX_COMPONENTS = 96

    def __init__(self, variance_target: float = 0.95, max_components: int = 48):
        self.variance_target = float(variance_target)
        self.max_components = int(max_components)
        self._mean: Optional[np.ndarray] = None        # (D,)
        self._components: Optional[np.ndarray] = None  # (k, D) 正交基
        self.n_components: int = 0
        self._fitted = False

    # ---- 拟合 ----

    def fit(self, frames: np.ndarray) -> int:
        """用基线帧拟合「个人正常脸」子空间。

        Args:
            frames: (N, H, W, 1) 灰度面部 ROI，值域 [0,1]。

        Returns:
            实际采用的主成分数量 k。
        """
        X = np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)
        n = len(X)
        if n < 2:
            raise ValueError(f"拟合统计基线至少需要 2 帧，实得 {n}")

        mean = X.mean(axis=0)
        Xc = X - mean

        # Gram 矩阵（N×N 而非 D×D）——这是本类能秒级完成的关键
        gram = (Xc @ Xc.T) / max(n - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(gram)          # 升序
        order = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[order], 0.0, None)
        eigvecs = eigvecs[:, order]

        k = self._choose_k(eigvals)
        eigvals = eigvals[:k]
        eigvecs = eigvecs[:, :k]

        # 由 Gram 特征向量反推 D 维主方向：P = XcᵀV / sqrt(λ(N−1))
        denom = np.sqrt(np.maximum(eigvals * max(n - 1, 1), 1e-12))
        components = (Xc.T @ eigvecs) / denom            # (D, k)

        # eigh 已给出正交基，这里再做一次 QR 只是数值保险（Gram 条件数大时
        # 反推方向可能轻微失去正交性，会污染重建）
        components, _ = np.linalg.qr(components)

        self._mean = mean.astype(np.float32)
        self._components = components.T.astype(np.float32)   # (k, D)
        self.n_components = k
        self._fitted = True
        return k

    def _choose_k(self, eigvals: np.ndarray) -> int:
        """按累计方差贡献率选主成分数，并受 max_components 与样本数约束。"""
        total = float(eigvals.sum())
        cap = int(min(self.max_components, self.MAX_COMPONENTS, len(eigvals)))
        if total <= 0.0:
            return max(1, cap)
        cum = np.cumsum(eigvals) / total
        k = int(np.searchsorted(cum, self.variance_target) + 1)
        return max(1, min(k, cap))

    # ---- 推理 ----

    def reconstruction_mse(self, frame: np.ndarray) -> float:
        """单帧重建 MSE（异常度的原始量，越小越接近「个人正常脸」）。

        Args:
            frame: (H, W, 1) 灰度 ROI，值域 [0,1]。

        Returns:
            重建均方误差。
        """
        if not self._fitted or self._components is None or self._mean is None:
            raise RuntimeError("统计基线尚未拟合")
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        self._check_dim(x.size)
        centered = x - self._mean
        coeffs = self._components @ centered                 # (k,)
        recon = self._mean + self._components.T @ coeffs
        diff = x - recon
        return float(np.mean(diff * diff))

    def reconstruction_mse_batch(self, frames: np.ndarray) -> np.ndarray:
        """批量重建 MSE（拟合后统计用，避免逐帧 Python 循环）。"""
        if not self._fitted or self._components is None or self._mean is None:
            raise RuntimeError("统计基线尚未拟合")
        X = np.asarray(frames, dtype=np.float32).reshape(len(frames), -1)
        self._check_dim(X.shape[1])
        centered = X - self._mean
        recon = self._mean + (centered @ self._components.T) @ self._components
        diff = X - recon
        return np.mean(diff * diff, axis=1)

    def _check_dim(self, size: int) -> None:
        """维度防护：ROI 尺寸若与拟合时不一致，给出清晰报错而非 numpy 广播错误。

        场景：config 改了 roi_size、或载入了别人/别的分辨率下的基线文件。
        """
        if self._mean is None or size != self._mean.size:
            raise ValueError(
                f"输入维度 {size} 与基线维度 "
                f"{None if self._mean is None else self._mean.size} 不符——"
                f"ROI 尺寸必须与拟合时一致（config: personal_baseline.roi_size）"
            )

    # ---- 持久化 ----

    def save(self, path: Path, scale: Optional[Dict[str, float]] = None) -> None:
        """保存到单个 .npz（替代原来的 autoencoder.pth + stats.npy 两件套）。

        Args:
            path: 目标 .npz 路径。
            scale: 可选的异常分尺度统计量 ``{"mean","std"}``。由
                ``BaselineCalibrator`` 传入——**子空间与它的校准尺度是同一个
                基线的两半**，放同一个文件里才不会失配。
        """
        if not self._fitted or self._components is None or self._mean is None:
            raise RuntimeError("统计基线尚未拟合，无法保存")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "mean": self._mean,
            "components": self._components,
        }
        if scale is not None:
            arrays["scale_mean"] = np.float64(scale.get("mean", 0.0))
            arrays["scale_std"] = np.float64(scale.get("std", 0.0))
        np.savez_compressed(str(path), **arrays)

    def load(self, path: Path) -> Dict[str, float]:
        """从 .npz 载入。

        Returns:
            随文件保存的尺度统计量；文件里没有则返回空 dict。
        """
        with np.load(str(path)) as data:
            self._mean = np.asarray(data["mean"], dtype=np.float32)
            self._components = np.asarray(data["components"], dtype=np.float32)
            scale: Dict[str, float] = {}
            if "scale_mean" in data:
                scale = {
                    "mean": float(data["scale_mean"]),
                    "std": float(data["scale_std"]),
                }
        self.n_components = int(self._components.shape[0])
        self._fitted = True
        return scale

    @property
    def param_count(self) -> int:
        """等价「参数量」（均值 + 主成分基），供日志与旧实现对比。"""
        if not self._fitted or self._components is None or self._mean is None:
            return 0
        return int(self._mean.size + self._components.size)


# ============================================================
# 基线校准器
# ============================================================


class BaselineCalibrator:
    """基线采集器。

    采集驾驶员正常状态下的面部特征，训练自编码器作为正常行为模型。
    若 PyTorch 不可用，优雅降级——融合器仍可基于 PERCLOS 工作。
    """

    def __init__(self, config: dict):
        self._config = config  # 供 run() 构造 Model A 检测器定位人脸
        pb = config["personal_baseline"]
        self.enabled = pb["enabled"]
        self.camera_adjust_sec = pb["camera_adjust_sec"]
        self.collection_duration_sec = pb["collection_duration_sec"]
        self.collection_timeout_sec = pb["collection_timeout_sec"]
        self.sample_interval_ms = pb["sample_interval_ms"]
        self.roi_size: Tuple[int, int] = tuple(pb["roi_size"])
        # 2026-09-25 INNO-2 改造：原 autoencoder_epochs / autoencoder_lr 已随
        # 训练流程一并失效（PCA 无 epoch 与学习率），换为子空间规模控制
        self.pca_variance_target = float(pb.get("pca_variance_target", 0.95))
        self.pca_max_components = int(pb.get("pca_max_components", 48))
        self.anomaly_std_multiplier = pb["anomaly_std_multiplier"]
        self.ema_alpha = pb["ema_alpha"]
        self.fusion_cfg = pb["fusion"]
        # 单文件持久化（原为 autoencoder.pth + stats.npy 两件套）
        self._model_path = _PROJECT_ROOT / "models" / "baseline" / "face_baseline.npz"

        # 摄像头参数（run() 用，2026-09-18：原实现写死 cv2.VideoCapture(0)，
        # 忽略 config.camera.device_id——USB 重插后编号会漂移，见 AGENTS.md）
        cam = config.get("camera", {})
        self._camera_device_id: int = int(cam.get("device_id", 0))
        self._camera_width: int = int(cam.get("width", 1920))
        self._camera_height: int = int(cam.get("height", 1080))
        self._camera_fps: int = int(cam.get("fps", 30))

        # 统计人脸基线（2026-09-25：原为卷积自编码器）
        self._model: Any = None
        self._stats: Optional[Dict[str, float]] = None
        self._baseline_mse_var: float = 0.0
        self.is_calibrated: bool = False

        # 采集状态
        self._baseline_frames: deque = deque(maxlen=200)
        self._collection_start_time: Optional[float] = None
        self._calibrating: bool = False
        self._target_frames = int(
            self.collection_duration_sec * 1000 / self.sample_interval_ms
        )

        # 在线 MSE 历史
        self.mse_history: deque = deque(maxlen=1000)

        # 尝试加载已有基线
        self._try_load_baseline()

    # ---- 只读进度属性（供 GUI/桥接层显示采集进度） ----

    @property
    def collected_frames(self) -> int:
        return len(self._baseline_frames)

    @property
    def target_frames(self) -> int:
        return self._target_frames

    # ---- 重新采集（2026-09-18 修复） ----

    def prepare_recalibration(self) -> None:
        """进入重新采集状态：清空采集缓冲与完成标志，使两条采集入口重新生效。

        修复背景：基线文件一旦存在（models/baseline/ 下两个文件），构造时
        `_try_load_baseline()` 即置 `is_calibrated=True`，而 `run()` 与
        `collect_baseline_frame()` 都以该标志提前返回——两条入口同时失效，
        界面上也没有重新校准入口，用户无法重采（换驾驶员、模型换代后都需要）。

        已在内存中的旧 `_model`/`_stats` 刻意保留：若新采集失败（无人脸/超时/
        相机不可用），磁盘上的旧基线文件未被触碰，下次启动仍会加载作兜底。
        """
        self._baseline_frames.clear()
        self._calibrating = False
        self._collection_start_time = None
        self.is_calibrated = False

    def _open_camera(self):
        """按 config.camera 打开摄像头（设备号 + 平台后端 + MJPG/分辨率/帧率）。"""
        from src.platform_utils import get_camera_backend
        cap = cv2.VideoCapture(self._camera_device_id, get_camera_backend())
        if cap.isOpened():
            self._configure_camera(cap)
        return cap

    def _configure_camera(self, cap) -> None:
        """MJPG 编码（1080p 下 YUY2 受 USB 带宽限制仅 ~11fps）+ 4 帧缓冲 + 分辨率帧率。

        缓冲 1→4 与 pipeline._configure_camera 同步（2026-09-26 WSL/usbip 实测：
        单缓冲 9.9fps → 4 帧缓冲 19.9fps）。"""
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._camera_height)
        cap.set(cv2.CAP_PROP_FPS, self._camera_fps)

    # ---- 基线采集 ----

    def run(self, force: bool = False) -> bool:
        """执行基线校准流程（阻塞式，供 --calibrate-only / --recalibrate 使用）。

        Args:
            force: True 时无视已存在的基线强制重新采集。

        Returns:
            True 如果校准完成（或已有基线/已跳过）。

        2026-09-18 修复：原实现只要 models/baseline/ 下有文件就直接跳过，
        而构造时 _try_load_baseline() 已把 is_calibrated 置 True——于是
        "换驾驶员/换模型后重新校准"这条被写入演示流程的操作实际什么都不做。
        """
        if self.is_calibrated and not force:
            print("[BASELINE] 基线已存在，跳过采集（重新采集请用 --recalibrate）")
            return True

        if not self.enabled:
            print("[BASELINE] 基线采集已禁用")
            self.is_calibrated = True
            return True

        if force:
            self.prepare_recalibration()
            print("[BASELINE] 强制重新采集：已复位采集状态（旧基线在新采集成功前仍保留在磁盘）")

        print(f"[BASELINE] 摄像头预热 {self.camera_adjust_sec}s...")
        time.sleep(self.camera_adjust_sec)

        print(
            f"[BASELINE] 开始采集基线（目标 {self._target_frames} 帧，"
            f"{self.collection_duration_sec} 秒）..."
        )

        # 打开摄像头（沿用 config.camera 的设备号/分辨率/帧率与平台后端——
        # 原实现写死 cv2.VideoCapture(0)，忽略 device_id（USB 重插会漂移）、
        # 不走 DSHOW/MJPG，1080p 下 YUY2 仅 ~11fps 且可能打开错的设备）
        cap = self._open_camera()
        if not cap.isOpened():
            print(f"[BASELINE] 无法打开摄像头 #{self._camera_device_id}（"
                  f"先跑 scripts/diag_devices.py 确认编号）")
            self.is_calibrated = True
            return False

        # 人脸定位用 Model A：OpenCV 5.x 已移除 Haar 级联
        # （cv2.CascadeClassifier），且 Model A 的 face 检测质量优于 Haar
        # （暗光/侧脸更稳），采集与检测同源更一致
        from src.detector import DualModelDetector
        detector = DualModelDetector(self._config)
        if not detector.load_models():
            print("[BASELINE] Model A 加载失败，跳过基线采集（无个性化基线）")
            cap.release()
            self.is_calibrated = True
            return False

        self._calibrating = True
        self._collection_start_time = time.time()

        try:
            while len(self._baseline_frames) < self._target_frames:
                elapsed = time.time() - self._collection_start_time
                if elapsed > self.collection_timeout_sec:
                    print(f"[BASELINE] 采集超时 ({self.collection_timeout_sec}s)")
                    break

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                try:
                    face_roi = detector.detect_a(frame).face_roi
                except Exception:
                    face_roi = None
                if face_roi is not None:
                    roi = self._safe_crop_face(frame, face_roi)
                    if roi is not None:
                        roi = roi.astype(np.float32) / 255.0
                        roi = roi.reshape(*self.roi_size, 1)
                        self._baseline_frames.append(roi)

                # 帧间隔控制
                time.sleep(self.sample_interval_ms / 1000.0)
        finally:
            cap.release()

        if len(self._baseline_frames) < 10:
            print("[BASELINE] 采集帧数不足，跳过训练")
            self.is_calibrated = True
            return False

        # 拟合（2026-09-25：原为「训练」，PCA 无需迭代，秒级完成）
        self._fit_baseline()
        self._calibrating = False
        return self.is_calibrated

    def collect_baseline_frame(
        self, frame: np.ndarray, face_bbox: Optional[tuple]
    ) -> bool:
        """在线采集单帧基线（供管线调用）。

        Args:
            frame: BGR 图像。
            face_bbox: 人脸框 (x1, y1, x2, y2) 或 None。

        Returns:
            True 如果基线已就绪（已校准或跳过）。
        """
        if self.is_calibrated:
            return True
        if not self.enabled:
            self.is_calibrated = True
            return True
        if not self._calibrating:
            self._calibrating = True
            self._collection_start_time = time.time()
            print(
                f"[BASELINE] 开始基线采集（目标 {self._target_frames} 帧，"
                f"{self.collection_duration_sec} 秒）..."
            )

        if face_bbox is None:
            elapsed = time.time() - (self._collection_start_time or time.time())
            if elapsed > self.collection_timeout_sec:
                self.is_calibrated = True
                print(f"[BASELINE] 采集超时 ({self.collection_timeout_sec}s)，跳过校准")
            return False

        try:
            face_roi = self._safe_crop_face(frame, face_bbox)
            if face_roi is None:
                return False
        except (ValueError, cv2.error):
            return False

        face_roi = face_roi.astype(np.float32) / 255.0
        face_roi = face_roi.reshape(*self.roi_size, 1)
        self._baseline_frames.append(face_roi)

        if len(self._baseline_frames) >= self._target_frames:
            self._fit_baseline()
            return True
        return False

    # ---- 归一化（1-2 重标定） ----

    @staticmethod
    def _anomaly_from_mse(mse: float, mean: float, std: float,
                          std_multiplier: float) -> float:
        """以 mean 为中心归一化异常分：mse=mean → 0，mean+multiplier×σ → 1。

        原实现 mse/threshold 使正常帧（mse≈mean）基线分 = mean/(mean+3σ)
        ≈ 0.609（本机 stats.npy 实测），是评审 P0-1 指出的融合误报根源。
        """
        span = std_multiplier * std
        if span <= 0:
            return 0.0 if mse <= mean else 1.0
        return float(min(max((mse - mean) / span, 0.0), 1.0))

    def compute_anomaly_score(
        self, frame: np.ndarray, face_bbox: Optional[tuple]
    ) -> float:
        """计算当前帧的自编码器重建异常分数。

        Args:
            frame: BGR 图像。
            face_bbox: 人脸框 (x1, y1, x2, y2) 或 None。

        Returns:
            归一化异常分数 [0, 1]，0.0 表示正常/不可用。
        """
        if not self.is_calibrated or not self.enabled or self._model is None:
            return 0.0
        if face_bbox is None:
            return 0.0

        try:
            face_roi = self._safe_crop_face(frame, face_bbox)
            if face_roi is None:
                return 0.0
        except (ValueError, cv2.error):
            return 0.0

        face_roi = face_roi.astype(np.float32) / 255.0
        # 2026-09-25：原 torch forward + MSE → 纯 NumPy PCA 重建误差
        mse = self._model.reconstruction_mse(face_roi)

        # 1-2 重标定：以 mean 为中心的归一化（正常帧 → 0，详见 _anomaly_from_mse）
        anomaly_score = self._anomaly_from_mse(
            mse, self._stats.get("mean", 0.0), self._stats.get("std", 0.0),
            self.anomaly_std_multiplier)

        # 在线自适应：对正常帧更新统计量（EMA）
        if mse < self._stats.get("mean", 0.0) + 1.5 * self._stats.get("std", 1.0):
            old_mean = self._stats.get("mean", 0.0)
            new_mean = self.ema_alpha * mse + (1 - self.ema_alpha) * old_mean
            delta_sq = (mse - old_mean) ** 2
            self._baseline_mse_var = (
                self.ema_alpha * delta_sq
                + (1 - self.ema_alpha) * self._baseline_mse_var
            )
            self._stats["mean"] = new_mean
            self._stats["std"] = float(np.sqrt(max(self._baseline_mse_var, 1e-10)))

        self.mse_history.append(mse)
        return anomaly_score

    # ---- 内部方法 ----

    def _safe_crop_face(
        self, frame: np.ndarray, bbox: tuple
    ) -> Optional[np.ndarray]:
        """安全裁剪面部 ROI，clamp 越界坐标并 resize 到目标尺寸。

        Args:
            frame: 原始帧 (H, W, C)。
            bbox: (x1, y1, x2, y2)。

        Returns:
            灰度 ROI (target_h, target_w)，或 None（无效 bbox）。
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(x1 + 1, min(int(x2), w))
        y2 = max(y1 + 1, min(int(y2), h))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, self.roi_size)
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return crop

    def _fit_baseline(self) -> None:
        """拟合统计人脸基线并保存（2026-09-25：原 `_train_baseline`）。

        与原训练流程的对应关系：
        - 「异常帧过滤（剔除 top 5%）」**保留**，但改为按**到全均值的欧氏距离**
          预筛——此时还没有模型可以算重建误差（鸡生蛋问题）。
        - 「两轮训练（热身 → 过滤 → 精训）」**取消**：PCA 是闭式解，没有迭代。
        - **新增留出集校准（本次最关键的一处）**：mean/std 改在**未参与拟合**的
          留出帧上统计。原实现用拟合帧的误差当基准，量到的是「拟合误差」（≈0）
          而非「泛化误差」——实测 std 仅 0.0001235，使约 2 个灰度级的正常漂移
          就被打到 0.64 分，融合层因此常驻高分。
        """
        if len(self._baseline_frames) < 10:
            print("[BASELINE] 采集帧数不足 10，跳过拟合")
            self.is_calibrated = True
            return

        print(f"[BASELINE] 采集完成 ({len(self._baseline_frames)} 帧)，开始拟合统计基线...")
        t0 = time.time()
        frames = np.array(list(self._baseline_frames), dtype=np.float32)

        # 1) 粗筛：剔除到全均值欧氏距离最大的 5%。眨眼/大幅转头/明显侧脸的帧
        #    不该进入「个人正常脸」基线，否则异常会被当成正常学进去。
        flat = frames.reshape(len(frames), -1)
        dist = np.linalg.norm(flat - flat.mean(axis=0), axis=1)
        keep = dist <= np.percentile(dist, 95)
        filtered = frames[keep]
        print(
            f"[BASELINE] 异常帧粗筛: {len(frames)} → {len(filtered)} "
            f"(剔除 {len(frames) - len(filtered)} 帧)"
        )

        # 2) 留出集划分：按**下标等间隔**抽取，避免用整段切分。
        #    相邻视频帧几乎相同，整段切分会把「见过的画面」当留出集，高估泛化性能。
        n = len(filtered)
        holdout_mask = np.zeros(n, dtype=bool)
        holdout_mask[::5] = True                      # 每 5 帧取 1 帧（约 20%）
        fit_frames = filtered[~holdout_mask]
        holdout_frames = filtered[holdout_mask]
        if len(fit_frames) < 10 or len(holdout_frames) < 3:
            fit_frames, holdout_frames = filtered, filtered
            print("[BASELINE] ⚠️ 样本偏少，跳过留出集划分——"
                  "尺度将偏乐观，异常分可能偏高")

        # 3) 拟合：在**增强后**的拟合集上做 PCA（亮度/小角度旋转/水平翻转都算
        #    「正常」范围内的变化，把它们纳入子空间可降低无关波动引起的异常分）
        augmented = self._augment_frames(fit_frames)
        self._model = StatisticalFaceBaseline(
            variance_target=self.pca_variance_target,
            max_components=self.pca_max_components,
        )
        k = self._model.fit(augmented)
        print(
            f"[BASELINE] 统计基线: {k} 个主成分（拟合 {len(augmented)} 帧），"
            f"等效参数量 {self._model.param_count:,}"
        )

        # 4) 尺度校准：在**留出的、未增强的**帧上统计重建误差
        mse_list = self._model.reconstruction_mse_batch(holdout_frames)
        self._stats = {
            "mean": float(np.mean(mse_list)),
            "std": float(np.std(mse_list)),
        }
        self._baseline_mse_var = self._stats["std"] ** 2

        # 5) 保存（单文件 .npz：人脸均值 + 主成分基 + 尺度统计量）
        self._model.save(self._model_path, scale=self._stats)

        self.is_calibrated = True
        elapsed = time.time() - t0
        print(
            f"[BASELINE] 拟合完成！耗时 {elapsed:.1f}s, "
            f"重建 MSE mean={self._stats['mean']:.6f}, std={self._stats['std']:.6f}"
        )

    def _augment_frames(self, frames: np.ndarray) -> np.ndarray:
        """数据增强：亮度抖动 + 小角度旋转 + 水平翻转。

        Args:
            frames: (N, H, W, 1) 数组。

        Returns:
            增强后的 (M, H, W, 1) 数组。
        """
        augmented = [frames]

        # 亮度抖动
        bright_up = np.clip(frames * 1.10, 0, 1)
        bright_down = np.clip(frames * 0.90, 0, 1)
        augmented.extend([bright_up, bright_down])

        # 小角度旋转（±5°）
        h, w = frames.shape[1], frames.shape[2]
        center = (w // 2, h // 2)
        rot_mat_pos = cv2.getRotationMatrix2D(center, 5, 1.0)
        rot_mat_neg = cv2.getRotationMatrix2D(center, -5, 1.0)

        rotated_pos = []
        rotated_neg = []
        for f in frames:
            rp = cv2.warpAffine(f, rot_mat_pos, (w, h))
            if rp.ndim == 2:
                rp = rp[:, :, np.newaxis]
            rotated_pos.append(rp)
            rn = cv2.warpAffine(f, rot_mat_neg, (w, h))
            if rn.ndim == 2:
                rn = rn[:, :, np.newaxis]
            rotated_neg.append(rn)
        augmented.append(np.stack(rotated_pos))
        augmented.append(np.stack(rotated_neg))

        # 水平翻转
        flipped = np.flip(frames, axis=2)
        augmented.append(flipped)

        return np.concatenate(augmented, axis=0)

    # ---- 加载已有基线 ----

    def _try_load_baseline(self) -> None:
        """尝试加载已有统计基线（子空间 + 尺度统计量，同一个 .npz）。"""
        if not self._model_path.exists():
            return
        try:
            self._model = StatisticalFaceBaseline(
                variance_target=self.pca_variance_target,
                max_components=self.pca_max_components,
            )
            scale = self._model.load(self._model_path)

            # 加载期维度校验（2026-09-25）：基线文件的 ROI 尺寸必须与当前 config
            # 一致。不一致时**拒绝加载并保持未校准**，让管线走正常采集流程——
            # 这比等到推理时 assert 崩溃要好：改了 roi_size、或误拿了别的分辨率
            # 下拟合的基线文件，系统应当自动重新校准而不是中断演示。
            expected = int(self.roi_size[0]) * int(self.roi_size[1])
            if self._model._mean is None or self._model._mean.size != expected:
                got = None if self._model._mean is None else self._model._mean.size
                print(
                    f"[BASELINE] 基线维度 {got} 与 config roi_size={self.roi_size}"
                    f"（应为 {expected}）不符，已忽略该基线——请重新校准"
                )
                self._model = None
                return

            self._stats = {
                "mean": float(scale.get("mean", 0.0)),
                "std": float(scale.get("std", 0.0)),
            }
            self._baseline_mse_var = self._stats["std"] ** 2
            self.is_calibrated = True
            print(
                f"[BASELINE] 加载已有基线: {self._model_path} "
                f"({self._model.n_components} 个主成分, "
                f"尺度 mean={self._stats['mean']:.6f})"
            )
        except Exception as e:
            print(f"[BASELINE] 加载基线失败: {e}")
            self._model = None

    def load_baseline(self) -> bool:
        """加载已有基线模型（显式调用）。"""
        self._try_load_baseline()
        return self.is_calibrated


# 2026-09-25 INNO-2 改造后，本模块**全部组件始终可用**，没有任何可选依赖：
# - StatisticalFaceBaseline: 纯 NumPy（PCA）
# - BaselineCalibrator:      纯 NumPy（采集 + 拟合）
# - PersonalBaselineFuser:   纯 NumPy（融合）
# 因此原先「PyTorch 不可用则降级」的分支与桩类都不再需要。
# 旧实现（卷积自编码器）保留在 git 历史中，如需对照可 `git show` 取回。

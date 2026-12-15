"""
图像预处理模块：场景自适应预处理（4 级亮度 + 暗光 CLAHE + 降噪）。
重构变更：bright/normal 场景返回原帧，仅 dark/extreme_dark 启用 CLAHE 增强，
确保训练-推理一致性。
"""

from __future__ import annotations

import cv2
import numpy as np


class SceneAdaptPreprocessor:
    """场景自适应预处理器。

    根据图像亮度自动选择处理策略：
    - 明亮（>brightness_threshold_high）: 返回原帧（无增强）
    - 正常（brightness_low ~ brightness_high）: 返回原帧（无增强）
    - 暗光（brightness_dark ~ brightness_low）: CLAHE + 轻降噪
    - 极暗（<brightness_threshold_dark）: 强 CLAHE + 强降噪

    重构变更：bright/normal 场景不再应用 CLAHE，确保训练-推理一致性。
    """

    def __init__(self, config: dict):
        pp = config["preprocessing"]
        self.brightness_high = pp["brightness_threshold_high"]
        self.brightness_low = pp["brightness_threshold_low"]
        self.brightness_dark = pp["brightness_threshold_dark"]
        self.clahe_clip_dark = pp["clahe_clip_dark"]
        self.clahe_clip_extreme_dark = pp["clahe_clip_extreme_dark"]

        # 暗光链路参数（1-1，2026-09-13）：bilateral 替代 NLM + 工作分辨率 960。
        # NLM 即使 640 宽也需 220ms+/帧（帧率上限 ≈4fps，bench_algo_timings.py
        # 与 outputs/baseline_runs/ 实测）；bilateral d=5~7 实测 2~9ms@640，
        # 保边降噪对 CLAHE 前的噪声抑制效果相近。
        self.dark_work_width = int(pp.get("dark_work_width", 960))
        self.bilateral_d_dark = int(pp.get("bilateral_d_dark", 5))
        self.bilateral_sigma_dark = float(pp.get("bilateral_sigma_dark", 30.0))
        self.bilateral_d_extreme = int(pp.get("bilateral_d_extreme_dark", 7))
        self.bilateral_sigma_extreme = float(pp.get("bilateral_sigma_extreme_dark", 50.0))

        # 动作模糊检测（motion_blur 配置段，缺失时默认关闭）
        mb = config.get("motion_blur", {})
        self.blur_enabled = bool(mb.get("enabled", False))
        self.blur_threshold = float(mb.get("laplacian_threshold", 60.0))

    def blur_score(self, frame: np.ndarray) -> float:
        """动作模糊评分：灰度图 Laplacian 方差，越小越模糊。

        注意 1：必须用原始帧评估——预处理帧（CLAHE/降噪）会平滑边缘，
        导致暗光场景被误判为模糊。
        注意 2：先等比缩放到 640 宽再计算——Laplacian 方差随分辨率变化
        （1080p 下方差天然偏低，同一阈值跨分辨率不可比；实测 1080p 正常
        帧 21-56，低于按低分辨率标定的阈值会被 100% 误拒）。缩放后量级
        与分辨率无关，阈值只需校准一次。
        """
        if not self.blur_enabled:
            return float("inf")
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640.0 / w
            frame = cv2.resize(frame, (640, max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())

    def is_blurred(self, blur_score: float) -> bool:
        """模糊帧判定：Laplacian 方差低于阈值即模糊。"""
        return blur_score < self.blur_threshold

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """对输入帧执行自适应预处理。

        Args:
            frame: BGR 图像 (H, W, 3)。

        Returns:
            预处理后的 BGR 图像（尺寸与输入一致）。
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))

        if mean_brightness > self.brightness_low:
            # 明亮/正常场景：返回原帧，不做 CLAHE
            return frame

        # 暗光/极暗场景：bilateral 保边降噪 + CLAHE。
        # 工作分辨率 960：与 Model A letterbox 输入同宽——暗光下模型吃到的
        # 不再是"640 上采样图"；处理后放大回原尺寸返回，坐标约定零改动
        # （下游几何验证/GUI 画框均按原帧坐标消费）。
        h, w = frame.shape[:2]
        work_w = self.dark_work_width
        if w > work_w:
            scale = work_w / w
            small = cv2.resize(frame, (work_w, max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame

        if mean_brightness < self.brightness_dark:
            # 极暗场景：更强 bilateral + 强 CLAHE
            denoised = cv2.bilateralFilter(
                small, self.bilateral_d_extreme,
                self.bilateral_sigma_extreme, self.bilateral_sigma_extreme)
            processed = self._apply_clahe(denoised, self.clahe_clip_extreme_dark)
        else:
            # 暗光场景：轻 bilateral + CLAHE
            denoised = cv2.bilateralFilter(
                small, self.bilateral_d_dark,
                self.bilateral_sigma_dark, self.bilateral_sigma_dark)
            processed = self._apply_clahe(denoised, self.clahe_clip_dark)

        if w > work_w:
            processed = cv2.resize(processed, (w, h), interpolation=cv2.INTER_LINEAR)
        return processed

    def _apply_clahe(self, frame: np.ndarray, clip_limit: float) -> np.ndarray:
        """在 LAB 色彩空间的 L 通道上应用 CLAHE。"""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_eq = clahe.apply(l)
        lab_eq = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

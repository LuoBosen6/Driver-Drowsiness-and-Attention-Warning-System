"""
预处理模块单元测试。
适配新版本 src/preprocess.py 的 SceneAdaptPreprocessor 接口。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import SceneAdaptPreprocessor


# 共享的测试配置
@pytest.fixture
def preprocessor_config():
    """返回与 config.yaml 一致的预处理配置。"""
    return {
        "preprocessing": {
            "brightness_threshold_high": 120,
            "brightness_threshold_low": 60,
            "brightness_threshold_dark": 30,
            "clahe_clip_bright": 1.5,
            "clahe_clip_normal": 2.0,
            "clahe_clip_dark": 3.0,
            "clahe_clip_extreme_dark": 4.0,
            "denoise_strength": 5,
        }
    }


@pytest.fixture
def preprocessor(preprocessor_config):
    return SceneAdaptPreprocessor(preprocessor_config)


class TestBrightnessComputation:
    """亮度计算测试。"""

    def test_black_image_brightness(self, preprocessor):
        """全黑图像亮度应接近 0。"""
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        gray = cv2.cvtColor(black, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        assert brightness < 5.0, f"全黑图像亮度应接近 0, 实际 {brightness}"

    def test_white_image_brightness(self, preprocessor):
        """全白图像亮度应 > 200。"""
        white = np.ones((480, 640, 3), dtype=np.uint8) * 255
        gray = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        assert brightness > 200, f"全白图像亮度应 > 200, 实际 {brightness}"

    def test_gray_mid_brightness(self, preprocessor):
        """灰度 128 图像亮度约 128。"""
        mid = np.ones((480, 640, 3), dtype=np.uint8) * 128
        gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        assert 120 < brightness < 136, f"灰度 128 图像亮度应在 128 附近, 实际 {brightness}"


class TestSceneClassification:
    """四级场景分类测试。"""

    def test_bright_scene(self, preprocessor):
        """明亮场景（>120）：应返回原帧（不应用 CLAHE）。"""
        bright = np.ones((480, 640, 3), dtype=np.uint8) * 200
        result = preprocessor.preprocess(bright)
        # bright 场景应返回原帧（不做 CLAHE）
        np.testing.assert_array_equal(result, bright)

    def test_normal_scene(self, preprocessor):
        """正常场景（60~120）：应返回原帧（不应用 CLAHE）。"""
        normal = np.ones((480, 640, 3), dtype=np.uint8) * 100
        result = preprocessor.preprocess(normal)
        np.testing.assert_array_equal(result, normal)

    def test_bright_upper_boundary(self, preprocessor):
        """bright 阈值边界：mean=61 属于 normal（>60），应返回原帧。"""
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 61
        result = preprocessor.preprocess(frame)
        np.testing.assert_array_equal(result, frame)

    def test_normal_lower_boundary(self, preprocessor):
        """normal 下边界：mean=61 返回原帧。"""
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 61
        result = preprocessor.preprocess(frame)
        np.testing.assert_array_equal(result, frame)

    def test_dark_scene_applies_clahe(self, preprocessor):
        """暗光场景（30~60）：应应用 CLAHE，输出形状不变。"""
        dark = np.ones((480, 640, 3), dtype=np.uint8) * 45
        result = preprocessor.preprocess(dark)
        assert result.shape == dark.shape
        # dark 场景应被增强，不应与原帧完全相同
        assert not np.array_equal(result, dark)

    def test_extreme_dark_scene_applies_clahe(self, preprocessor):
        """极暗场景（<30）：应应用强 CLAHE，输出形状不变。"""
        extreme = np.ones((480, 640, 3), dtype=np.uint8) * 15
        result = preprocessor.preprocess(extreme)
        assert result.shape == extreme.shape
        assert not np.array_equal(result, extreme)

    def test_dark_lower_boundary(self, preprocessor):
        """dark 下边界：mean=29 属于 extreme_dark（<30），应应用 CLAHE。"""
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 29
        result = preprocessor.preprocess(frame)
        assert result.shape == frame.shape
        # extreme_dark 应被增强
        assert not np.array_equal(result, frame)


class TestOutputInvariants:
    """输出不变量测试。"""

    def test_output_same_shape(self, preprocessor):
        """所有场景下输出与输入同尺寸。"""
        shapes = [(480, 640, 3), (720, 1280, 3), (1080, 1920, 3)]
        for shape in shapes:
            frame = np.random.randint(0, 255, shape, dtype=np.uint8)
            result = preprocessor.preprocess(frame)
            assert result.shape == frame.shape, f"shape {shape} → {result.shape}"

    def test_output_same_channels(self, preprocessor):
        """输出保持 3 通道 BGR。"""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = preprocessor.preprocess(frame)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_output_dtype(self, preprocessor):
        """输出 dtype 为 uint8。"""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = preprocessor.preprocess(frame)
        assert result.dtype == np.uint8

    def test_bright_unchanged_content(self, preprocessor):
        """bright 场景像素值完全不变（训练-推理一致性）。"""
        frame = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)
        result = preprocessor.preprocess(frame)
        np.testing.assert_array_equal(result, frame)

    def test_normal_unchanged_content(self, preprocessor):
        """normal 场景像素值完全不变（训练-推理一致性）。"""
        frame = np.random.randint(70, 110, (480, 640, 3), dtype=np.uint8)
        result = preprocessor.preprocess(frame)
        np.testing.assert_array_equal(result, frame)

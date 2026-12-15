"""
配置加载与校验单元测试。
适配新版本 src/config.py 接口。
"""
import sys
from pathlib import Path

import pytest

# 确保项目根在 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, validate_config


class TestLoadConfig:
    """配置加载测试。"""

    def test_load_valid_config(self, tmp_path):
        """加载有效的 YAML 配置。"""
        yaml_content = """
camera:
  device_id: 0
  width: 1920
  height: 1080
  fps: 30
models:
  model_a:
    path: "models/yolov8m_fatigue.onnx"
    classes: [face, eye_closed, mouth_open, eye_open, person]
    conf_threshold: 0.30
    iou_threshold: 0.45
  model_b:
    path: "models/yolov8m_behavior_p2.onnx"
    classes: [phone, cigarette]
    conf_threshold: 0.20
    iou_threshold: 0.50
  hierarchical_inference:
    enabled: true
    hand_expand_w: 0.3
    hand_expand_h: 1.5
preprocessing:
  brightness_threshold_high: 120
  brightness_threshold_low: 60
  brightness_threshold_dark: 30
  clahe_clip_bright: 1.5
  clahe_clip_normal: 2.0
  clahe_clip_dark: 3.0
  clahe_clip_extreme_dark: 4.0
  denoise_strength: 5
temporal:
  fast_window_frames: 30
  mid_window_frames: 300
  fast_confidence_threshold: 0.35
  behavior_confidence_threshold: 0.35
  slow_window_frames: 150
  perclos_min_consecutive_frames: 15
  perclos_warn_threshold: 0.25
  perclos_danger_threshold: 0.35
  perclos_critical_threshold: 0.50
  blink_rate_low_threshold: 8.0
  behavior_alarm_threshold: 0.35
  behavior_duration_sec: 5.0
alarm:
  sensitivity: "normal"
  sound_dir: "assets/sounds/"
  volume: 0.8
  muted: false
  cooldown:
    WARNING: 8.0
    DANGER: 7.0
    CRITICAL: 3.0
gui:
  theme: "dark"
  overlay_alpha: 0.4
  show_fps: true
review:
  capture_count: 20
  auto_interval_sec: 3.0
  min_runtime_sec: 10
  per_image_score: 1.75
  max_score: 35.0
  output_dir: "outputs/review"
  result_json: "outputs/review_result.json"
  report_txt: "outputs/review_report.txt"
  thumbnail_size: [240, 180]
  grid_columns: 4
cross_modal_attention:
  enabled: true
  phone_threshold: 0.60
  eye_threshold: 0.70
  cig_threshold: 0.50
  eye_closed_modifier: 0.18
  phone_roi_expand: 0.20
  iou_modifier: 0.10
  alarm_escalation_enabled: true
  face_quality_threshold: 0.40
  attention_weights:
    face: {eye_closed: 0.15, mouth_open: 0.10, phone: 0.10, cigarette: 0.05}
    eye_closed: {face: 0.20, mouth_open: 0.25, phone: 0.15, cigarette: 0.10}
    mouth_open: {face: 0.10, eye_closed: 0.20, phone: 0.05, cigarette: 0.20}
    phone: {face: 0.05, eye_closed: 0.15, mouth_open: 0.05, cigarette: 0.05}
    cigarette: {face: 0.05, eye_closed: 0.05, mouth_open: 0.10, phone: 0.05}
personal_baseline:
  enabled: true
  camera_adjust_sec: 5
  collection_duration_sec: 30.0
  collection_timeout_sec: 60.0
  sample_interval_ms: 200
  roi_size: [128, 128]
  autoencoder_epochs: 15
  autoencoder_lr: 0.001
  anomaly_std_multiplier: 3.0
  ema_alpha: 0.01
  reconstruction_error: "mse"
  augmentation:
    brightness_range: [0.90, 1.10]
    rotation_degrees: 5
    horizontal_flip: true
  fusion:
    ae_weight: 0.6
    perclos_weight: 0.4
    warn_threshold: 0.65
    danger_threshold: 0.75
    critical_threshold: 0.85
"""
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(yaml_content, encoding="utf-8")

        # 创建假的模型文件使校验通过
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            config = load_config(str(config_path))
            validate_config(config)
            assert config["camera"]["device_id"] == 0
            assert config["temporal"]["perclos_warn_threshold"] == 0.25
        finally:
            os.chdir(orig_cwd)

    def test_load_nonexistent_file(self):
        """加载不存在的配置文件应抛 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError, match="配置文件不存在"):
            load_config("nonexistent_config_xyz.yaml")

    def test_load_empty_file(self, tmp_path):
        """加载空 YAML 文件应抛 ValueError。"""
        config_path = tmp_path / "empty.yaml"
        config_path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="配置文件为空"):
            load_config(str(config_path))


class TestValidateConfig:
    """配置校验测试。"""

    def _make_minimal_valid_config(self):
        """构建最简有效配置模板（不含模型文件校验）。"""
        return {
            "camera": {"device_id": 0, "width": 1920, "height": 1080, "fps": 30},
            "models": {
                "model_a": {
                    "path": "models/yolov8m_fatigue.onnx",
                    "classes": ["face", "eye_closed", "mouth_open", "eye_open", "person"],
                    "conf_threshold": 0.30,
                    "iou_threshold": 0.45,
                },
                "model_b": {
                    "path": "models/yolov8m_behavior_p2.onnx",
                    "classes": ["phone", "cigarette"],
                    "conf_threshold": 0.20,
                    "iou_threshold": 0.50,
                },
                "hierarchical_inference": {"enabled": True, "hand_expand_w": 0.3, "hand_expand_h": 1.5},
            },
            "preprocessing": {
                "brightness_threshold_high": 120,
                "brightness_threshold_low": 60,
                "brightness_threshold_dark": 30,
                "clahe_clip_dark": 3.0,
                "clahe_clip_extreme_dark": 4.0,
                "denoise_strength": 5,
            },
            "temporal": {
                "fast_window_frames": 30,
                "mid_window_frames": 300,
                "fast_confidence_threshold": 0.35,
                "behavior_confidence_threshold": 0.35,
                "slow_window_frames": 150,
                "perclos_min_consecutive_frames": 15,
                "perclos_warn_threshold": 0.25,
                "perclos_danger_threshold": 0.35,
                "perclos_critical_threshold": 0.50,
                "blink_rate_low_threshold": 8.0,
                "behavior_duration_sec": 5.0,
            },
            "alarm": {
                "sound_dir": "assets/sounds/",
                "volume": 0.8,
                "muted": False,
                "cooldown": {"WARNING": 8.0, "DANGER": 7.0, "CRITICAL": 3.0},
            },
            "review": {
                "capture_count": 20,
                "auto_interval_sec": 3.0,
                "min_runtime_sec": 10,
                "per_image_score": 1.75,
                "max_score": 35.0,
                "output_dir": "outputs/review",
                "result_json": "outputs/review_result.json",
                "report_txt": "outputs/review_report.txt",
                "thumbnail_size": [240, 180],
                "grid_columns": 4,
            },
            "cross_modal_attention": {
                "enabled": True,
                "phone_threshold": 0.60,
                "eye_threshold": 0.70,
                "cig_threshold": 0.50,
                "eye_closed_modifier": 0.18,
                "phone_roi_expand": 0.20,
                "iou_modifier": 0.10,
                "alarm_escalation_enabled": True,
                "face_quality_threshold": 0.40,
                "attention_weights": {
                    "face": {"eye_closed": 0.15, "mouth_open": 0.10, "phone": 0.10, "cigarette": 0.05},
                    "eye_closed": {"face": 0.20, "mouth_open": 0.25, "phone": 0.15, "cigarette": 0.10},
                    "mouth_open": {"face": 0.10, "eye_closed": 0.20, "phone": 0.05, "cigarette": 0.20},
                    "phone": {"face": 0.05, "eye_closed": 0.15, "mouth_open": 0.05, "cigarette": 0.05},
                    "cigarette": {"face": 0.05, "eye_closed": 0.05, "mouth_open": 0.10, "phone": 0.05},
                },
            },
            "personal_baseline": {
                "enabled": True,
                "camera_adjust_sec": 5,
                "collection_duration_sec": 30.0,
                "collection_timeout_sec": 60.0,
                "sample_interval_ms": 200,
                "roi_size": [128, 128],
                "autoencoder_epochs": 15,
                "autoencoder_lr": 0.001,
                "anomaly_std_multiplier": 3.0,
                "ema_alpha": 0.01,
                "fusion": {
                    "ae_weight": 0.6,
                    "perclos_weight": 0.4,
                    "warn_threshold": 0.65,
                    "danger_threshold": 0.75,
                    "critical_threshold": 0.85,
                },
            },
        }

    def test_missing_required_keys(self, tmp_path):
        """缺少必要键应抛 ValueError。"""
        config = {"camera": {"device_id": 0}}
        # 创建假的模型文件以通过模型存在校验
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="缺少必要键"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

    def test_perclos_thresholds_non_increasing(self, tmp_path):
        """PERCLOS 阈值非递增应抛 ValueError。"""
        config = self._make_minimal_valid_config()
        # 设为非递增：warn >= danger
        config["temporal"]["perclos_warn_threshold"] = 0.40
        config["temporal"]["perclos_danger_threshold"] = 0.30
        config["temporal"]["perclos_critical_threshold"] = 0.50

        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="PERCLOS"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

    def test_perclos_thresholds_below_zero(self, tmp_path):
        """PERCLOS warn 阈值 ≤ 0 应抛 ValueError（0 < warn 约束）。"""
        config = self._make_minimal_valid_config()
        config["temporal"]["perclos_warn_threshold"] = 0.0

        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="PERCLOS"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

    def test_cooldown_order_invalid(self, tmp_path):
        """冷却时间顺序错误应抛 ValueError。"""
        config = self._make_minimal_valid_config()
        # CRITICAL > DANGER 违反 CRITICAL <= DANGER <= WARNING 约束
        config["alarm"]["cooldown"] = {"WARNING": 1.0, "DANGER": 5.0, "CRITICAL": 10.0}

        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="冷却时间"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

    def test_behavior_duration_sec_too_small(self, tmp_path):
        """behavior_duration_sec < 1.0 应抛 ValueError。"""
        config = self._make_minimal_valid_config()
        config["temporal"]["behavior_duration_sec"] = 0.5

        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="behavior_duration_sec"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

    def test_behavior_duration_sec_too_large(self, tmp_path):
        """behavior_duration_sec > 30.0 应抛 ValueError。"""
        config = self._make_minimal_valid_config()
        config["temporal"]["behavior_duration_sec"] = 60.0

        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "yolov8m_fatigue.onnx").write_text("dummy")
        (tmp_path / "models" / "yolov8m_behavior_p2.onnx").write_text("dummy")

        import os
        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(ValueError, match="behavior_duration_sec"):
                validate_config(config)
        finally:
            os.chdir(orig_cwd)

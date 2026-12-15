"""
配置加载与校验模块（重构版）。
替代原 config_validator.py，使用 dataclass + 显式校验函数。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """加载 YAML 配置文件，返回字典。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config is None:
        raise ValueError(f"配置文件为空: {path}")
    return config


def validate_config(config: Dict[str, Any]) -> None:
    """校验配置完整性与逻辑约束。

    检查项：
    - 必要顶层键存在
    - 模型路径可访问
    - 阈值范围合理
    - 逻辑约束（如 perclos 阈值递增）

    Raises:
        ValueError: 配置不合法时抛出。
    """
    required_keys = [
        "camera", "models", "preprocessing", "temporal",
        "alarm", "review", "cross_modal_attention",
        "personal_baseline",
    ]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"配置文件缺少必要键: {missing}")

    # 模型路径校验（Model A 必需；Model B 可选——缺失时 detector 退化为纯疲劳检测，
    # 不打日志：GUI 状态卡的「模型B: 未启用」已是明确提示）
    model_a_path = Path(config["models"]["model_a"]["path"])
    model_b_path = Path(config["models"]["model_b"]["path"])
    if not model_a_path.exists():
        raise FileNotFoundError(f"Model A 不存在: {model_a_path}")

    # PERCLOS 阈值递增校验
    t = config["temporal"]
    p_warn = t["perclos_warn_threshold"]
    p_danger = t["perclos_danger_threshold"]
    p_critical = t["perclos_critical_threshold"]
    if not (0 < p_warn < p_danger < p_critical < 1.0):
        raise ValueError(
            f"PERCLOS 阈值必须 0 < WARN({p_warn}) < DANGER({p_danger})"
            f" < CRITICAL({p_critical}) < 1.0"
        )

    # 报警冷却时间合理性
    cd = config["alarm"]["cooldown"]
    if not (cd["CRITICAL"] <= cd["DANGER"] <= cd["WARNING"]):
        raise ValueError(
            f"冷却时间应为 CRITICAL({cd['CRITICAL']})"
            f" <= DANGER({cd['DANGER']}) <= WARNING({cd['WARNING']})"
        )

    # 行为持续时间合理性
    behavior_dur = t.get("behavior_duration_sec", 5.0)
    if not (1.0 <= behavior_dur <= 30.0):
        raise ValueError(f"behavior_duration_sec 应在 1-30 秒之间，当前: {behavior_dur}")

    # 物理 IO 配置检查（如果启用）
    phys = config.get("physical_io", {})
    if phys.get("enabled", False):
        port = phys.get("port", "auto")
        if port != "auto" and not port.startswith(("COM", "/dev/")):
            raise ValueError(f"physical_io.port 无效: {port}")

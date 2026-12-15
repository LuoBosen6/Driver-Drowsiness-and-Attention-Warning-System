"""
双通道日志模块：控制台输出 + 文件轮转。

handler 挂在根 logger 上（2026-09-18 修复）：此前挂在命名 logger
"fatigue_detection" 上，而 pipeline/gui 用 get_logger(__name__) 得到
"src.pipeline"/"src.gui"——它们不是 "fatigue_detection" 的子级、记录
传播到根后无 handler 可用，关键流程日志丢失（健康度报告 2026-08-04 §1.8）。
挂根后所有项目 logger（fatigue_detection / src.*）经传播统一落盘。
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path


def setup_logging(
    log_dir: str | Path = "logs",
    log_level: int = logging.INFO,
    console: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """配置双通道日志系统。

    Args:
        log_dir: 日志文件目录。
        log_level: 日志级别。
        console: 是否输出到控制台。
        max_bytes: 单个日志文件最大字节数。
        backup_count: 保留的历史日志文件数。

    Returns:
        根 logger。
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(log_level)

    # 去重守卫按"本项目文件 handler 是否已存在"判断——不能按"根上是否有
    # 任何 handler"判断：测试框架/第三方库可能先在根上挂了自己的捕获
    # handler，那不代表本项目日志已配置（误判会导致我们的 handler 永不挂载）
    log_file = (log_path / "detection.log").resolve()
    already = any(
        isinstance(h, logging.handlers.RotatingFileHandler)
        and Path(h.baseFilename) == log_file
        for h in logger.handlers
    )
    if already:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 文件 handler（轮转）
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 控制台 handler（与文件 handler 同受上方守卫去重）
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str = "fatigue_detection") -> logging.Logger:
    """获取已配置的 logger。"""
    return logging.getLogger(name)

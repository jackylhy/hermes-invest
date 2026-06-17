#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logger Utility - File Handling + Rotation
正股 + 期權雙策略日誌管理

Usage:
    from utils.logger import setup_logger
    logger = setup_logger("my_app", level="INFO")
    logger.info("System started")
"""

import logging
import os
from logging.handlers import RotatingFileHandler


def setup_logger(name: str, level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    """設置日誌記錄器（正股 + 期權雙策略）

    Args:
        name: Logger 名稱
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Log 文件目錄

    Returns:
        logging.Logger instance
    """
    # Create log directory
    os.makedirs(log_dir, exist_ok=True)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Prevent duplicate handlers
    if logger.handlers:
        return logger

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    # File handler with rotation
    log_file = os.path.join(log_dir, f"{name}.log")
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger

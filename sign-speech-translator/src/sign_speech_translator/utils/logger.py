"""Centralized logging configuration for the package."""

import logging
import os
from logging.handlers import RotatingFileHandler


def get_logger(name: str, log_file: str = "logs/app.log", level: str = "INFO") -> logging.Logger:
    """Create (or retrieve) a configured logger.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        log_file: Path to the log file. Directory is created if missing.
        level: Logging level name (e.g. "DEBUG", "INFO", "WARNING").

    Returns:
        A configured ``logging.Logger`` instance with both console and
        rotating file handlers attached exactly once.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Logger already configured; avoid attaching duplicate handlers.
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

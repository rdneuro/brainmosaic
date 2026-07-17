"""Logging configuration for brainmosaic (rich-aware, falls back to stdlib)."""
from __future__ import annotations
import logging
from typing import Optional


def get_logger(name: str = "brainmosaic", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger, using rich formatting when available."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    try:
        from rich.logging import RichHandler
        handler: logging.Handler = RichHandler(rich_tracebacks=True, show_path=False)
        fmt = "%(message)s"
    except Exception:  # pragma: no cover - rich always installed in deps
        handler = logging.StreamHandler()
        fmt = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    handler.setFormatter(logging.Formatter(fmt, datefmt="[%X]"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_verbosity(level: int, name: str = "brainmosaic") -> None:
    """Set the logging level for the brainmosaic logger tree."""
    logging.getLogger(name).setLevel(level)

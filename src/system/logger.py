import logging
import sys
from typing import Optional


def configure_logger(level: int = logging.INFO, name: Optional[str] = None) -> logging.Logger:
    """
    Configure and return an application-wide logger.
    Ensures consistent formatting and avoids duplicate handlers.
    """
    logger_name = name or "delta_cookie_packaging"
    logger = logging.getLogger(logger_name)

    if logger.handlers:
        logger.setLevel(level)
        return logger

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger

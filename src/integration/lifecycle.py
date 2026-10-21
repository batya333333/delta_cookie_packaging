import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional


_LOGGER_NAME = "lifecycle"
_LOG_FILE = Path("lifecycle.log")


def _get_logger() -> logging.Logger:
    """
    Возвращает логгер для событий жизненного цикла печенья.
    Пишет JSON-строки в файл lifecycle.log и в общую систему логов.
    """

    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        # Отдельный файл с "чистыми" JSON-записями
        handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        # Прокидываем сообщения выше (в общий конфиг логов), если он есть
        logger.propagate = True
    return logger


def log_event(event: str, cookie_id: Optional[int] = None, **fields: Any) -> None:
    """
    Логирует одно событие жизненного цикла в виде JSON-строки.

    Примеры:
        log_event("detected", cookie_id=7, source="demo")
        log_event("invalid", cookie_id=7, reason="out_of_workspace")
        log_event("queued", cookie_id=7, cmd_kind="move", queue_len=3)
    """

    from time import time

    record: Dict[str, Any] = {
        "ts_ms": int(time() * 1000),
        "event": event,
    }
    if cookie_id is not None:
        record["cookie_id"] = cookie_id
    record.update(fields)

    logger = _get_logger()
    logger.info(json.dumps(record, ensure_ascii=False))


import logging
import time
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class RobotCommand:
    """
    Минимальная логическая команда для робота.

    Здесь нет привязки к формату Serial и пневме — это решается выше.
    Очереди важно только знать id, тип, таймаут и статус.
    """

    id: int
    kind: str  # "move" | "pick" | "place" | "home" | "stop"
    timeout_ms: int = 1000
    status: str = "pending"  # pending | sent | ack | failed | timeout
    error: Optional[str] = None
    created_ms: int = 0
    sent_ms: Optional[int] = None


class CommandQueue:
    """
    Простая очередь команд на робота.

    Правила:
    - одновременно выполняется только одна команда (первая в списке);
    - при переполнении очереди дропается самая старая команда;
    - внешнему коду нужно периодически вызывать `tick()` и `on_ack(...)`.
    """

    def __init__(self, sender: Callable[[RobotCommand], None], max_size: int = 50):
        self.log = logging.getLogger(__name__)
        self.sender = sender
        self.max_size = max_size
        self._queue: List[RobotCommand] = []

    def enqueue(self, cmd: RobotCommand) -> None:
        """
        Поставить команду в очередь.
        При переполнении самая старая команда помечается failed и выкидывается.
        """

        cmd.created_ms = int(time.time() * 1000)
        if len(self._queue) >= self.max_size:
            dropped = self._queue.pop(0)
            dropped.status = "failed"
            dropped.error = "queue_full"
            self.log.warning("Dropped command %s: queue_full", dropped.id)
        self._queue.append(cmd)
        self.log.debug("Enqueued command %s (%s)", cmd.id, cmd.kind)

    def tick(self) -> None:
        """
        Один шаг обработки очереди:
        - отправка первой pending-команды;
        - проверка таймаута текущей sent-команды.
        """

        now = int(time.time() * 1000)
        if not self._queue:
            return

        current = self._queue[0]

        # таймаут активной команды
        if current.status == "sent" and current.sent_ms is not None:
            if now - current.sent_ms > current.timeout_ms:
                current.status = "timeout"
                current.error = "timeout"
                self.log.warning("Command %s timed out", current.id)
                self._queue.pop(0)
                return

        # отправка pending-команды
        if current.status == "pending":
            try:
                self.sender(current)
                current.status = "sent"
                current.sent_ms = now
                self.log.info("Sent command %s (%s)", current.id, current.kind)
            except Exception as exc:  # pragma: no cover
                current.status = "failed"
                current.error = f"send_error:{exc}"
                self.log.exception("Failed to send command %s", current.id)
                self._queue.pop(0)

    def on_ack(self, command_id: int, ok: bool, error: Optional[str] = None) -> None:
        """
        Отметить результат выполнения текущей команды.
        Предполагаем, что ответы приходят по порядку для головы очереди.
        """

        if not self._queue:
            return

        current = self._queue[0]
        if current.id != command_id:
            # простая версия: игнорируем неподходящий id
            self.log.warning(
                "Received ack for id=%s, but head has id=%s",
                command_id,
                current.id,
            )
            return

        current.status = "ack" if ok else "failed"
        current.error = None if ok else (error or "nack")
        self.log.info(
            "Command %s finished with status=%s",
            current.id,
            current.status,
        )
        self._queue.pop(0)



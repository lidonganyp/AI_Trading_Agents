from __future__ import annotations

from dataclasses import dataclass, field


class Notifier:
    """Minimal notifier interface for paper trading automation."""

    def info(self, message: str) -> None:
        raise NotImplementedError

    def success(self, message: str) -> None:
        raise NotImplementedError

    def error(self, message: str) -> None:
        raise NotImplementedError


class ConsoleNotifier(Notifier):
    def info(self, message: str) -> None:
        print(f"[INFO] {message}")

    def success(self, message: str) -> None:
        print(f"[SUCCESS] {message}")

    def error(self, message: str) -> None:
        print(f"[ERROR] {message}")


@dataclass
class MemoryNotifier(Notifier):
    messages: list[tuple[str, str]] = field(default_factory=list)

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def success(self, message: str) -> None:
        self.messages.append(("success", message))

    def error(self, message: str) -> None:
        self.messages.append(("error", message))

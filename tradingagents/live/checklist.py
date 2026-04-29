from __future__ import annotations

from dataclasses import dataclass, field
import json


@dataclass
class ChecklistItem:
    key: str
    description: str
    completed: bool = False
    notes: str = ""


@dataclass
class LiveTradingChecklist:
    items: list[ChecklistItem] = field(default_factory=list)

    @classmethod
    def default(cls) -> "LiveTradingChecklist":
        return cls(
            items=[
                ChecklistItem("risk_limits", "Risk limits are configured and reviewed."),
                ChecklistItem("kill_switch", "Emergency shutdown path is tested."),
                ChecklistItem("paper_validation", "Paper trading results are reviewed."),
                ChecklistItem("shadow_validation", "Shadow-live drift is within tolerance."),
                ChecklistItem("capital_limit", "Initial live capital cap is approved."),
                ChecklistItem("manual_approval", "Manual approval mode is enabled."),
            ]
        )

    def is_ready(self) -> bool:
        return all(item.completed for item in self.items)

    def mark(self, key: str, *, completed: bool, notes: str = "") -> None:
        for item in self.items:
            if item.key == key:
                item.completed = completed
                if notes:
                    item.notes = notes
                return
        raise KeyError(f"Checklist item not found: {key}")

    def to_markdown(self) -> str:
        lines = ["# Live Trading Checklist", ""]
        for item in self.items:
            status = "x" if item.completed else " "
            lines.append(f"- [{status}] {item.key}: {item.description}")
            if item.notes:
                lines.append(f"  Notes: {item.notes}")
        lines.append("")
        lines.append(f"Ready for live trading: {'YES' if self.is_ready() else 'NO'}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {
            "items": [
                {
                    "key": item.key,
                    "description": item.description,
                    "completed": item.completed,
                    "notes": item.notes,
                }
                for item in self.items
            ]
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LiveTradingChecklist":
        return cls(
            items=[
                ChecklistItem(
                    key=item["key"],
                    description=item["description"],
                    completed=bool(item.get("completed", False)),
                    notes=str(item.get("notes", "")),
                )
                for item in payload.get("items", [])
            ]
        )

    def write_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def read_json(cls, path: str) -> "LiveTradingChecklist":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

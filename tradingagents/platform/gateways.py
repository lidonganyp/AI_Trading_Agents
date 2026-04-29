from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class GatewaySpec:
    kind: str
    name: str
    transport: str
    capabilities: tuple[str, ...] = ()
    implementation: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "name": self.name,
            "transport": self.transport,
            "capabilities": list(self.capabilities),
            "implementation": self.implementation,
            "notes": self.notes,
        }


class GatewayCapabilityRegistry:
    def __init__(self, gateways: Iterable[GatewaySpec] | None = None) -> None:
        self._gateways: list[GatewaySpec] = list(gateways or [])

    @property
    def gateways(self) -> tuple[GatewaySpec, ...]:
        return tuple(self._gateways)

    def register(self, gateway: GatewaySpec) -> GatewaySpec:
        self._gateways.append(gateway)
        return gateway

    def extend(self, gateways: Iterable[GatewaySpec]) -> None:
        for gateway in gateways:
            self.register(gateway)

    def to_dict(self) -> dict[str, object]:
        capability_counts = Counter()
        kind_summary: dict[str, dict[str, object]] = {}
        for gateway in self._gateways:
            capability_counts.update(gateway.capabilities)
            summary = kind_summary.setdefault(
                gateway.kind,
                {
                    "count": 0,
                    "names": [],
                    "transport_modes": [],
                },
            )
            summary["count"] += 1
            summary["names"] = sorted({*summary["names"], gateway.name})
            summary["transport_modes"] = sorted(
                {*summary["transport_modes"], gateway.transport}
            )

        return {
            "gateway_count": len(self._gateways),
            "kinds": sorted(kind_summary),
            "capability_counts": dict(sorted(capability_counts.items())),
            "kind_summary": kind_summary,
            "gateways": [gateway.to_dict() for gateway in self._gateways],
        }


def summarize_gateway_registries(
    registries: Iterable[dict[str, object] | None],
) -> dict[str, object]:
    registry_count = 0
    unique_gateways: set[str] = set()
    capability_counts = Counter()
    kind_summary: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "occurrences": 0,
            "names": set(),
            "transport_modes": set(),
        }
    )

    for registry in registries:
        if not isinstance(registry, dict):
            continue
        registry_count += 1
        for item in list(registry.get("gateways", []) or []):
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "unknown") or "unknown")
            name = str(item.get("name", "unknown") or "unknown")
            transport = str(item.get("transport", "unknown") or "unknown")
            unique_gateways.add(f"{kind}:{name}:{transport}")
            kind_summary[kind]["occurrences"] += 1
            kind_summary[kind]["names"].add(name)
            kind_summary[kind]["transport_modes"].add(transport)
            capability_counts.update(
                str(capability).strip()
                for capability in list(item.get("capabilities", []) or [])
                if str(capability).strip()
            )

    normalized_kind_summary = {
        kind: {
            "occurrences": int(payload["occurrences"]),
            "names": sorted(payload["names"]),
            "transport_modes": sorted(payload["transport_modes"]),
        }
        for kind, payload in sorted(kind_summary.items())
    }
    return {
        "registry_count": registry_count,
        "unique_gateway_count": len(unique_gateways),
        "capability_counts": dict(sorted(capability_counts.items())),
        "kind_summary": normalized_kind_summary,
    }

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import pandas as pd


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str
    test_start: str
    test_end: str


def generate_walk_forward_windows(
    dates: Sequence[str] | Sequence[pd.Timestamp],
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    step_size: int = 1,
    train_validation_gap: int = 0,
    validation_test_gap: int = 0,
) -> list[WalkForwardWindow]:
    if (
        train_size <= 0
        or validation_size <= 0
        or test_size <= 0
        or step_size <= 0
        or train_validation_gap < 0
        or validation_test_gap < 0
    ):
        raise ValueError(
            "train_size, validation_size, test_size, and step_size must be positive; gaps must be non-negative."
        )

    normalized = pd.to_datetime(list(dates))
    total_required = (
        train_size
        + train_validation_gap
        + validation_size
        + validation_test_gap
        + test_size
    )
    if len(normalized) < total_required:
        return []

    windows: list[WalkForwardWindow] = []
    start_index = 0
    while start_index + total_required <= len(normalized):
        train_slice = normalized[start_index : start_index + train_size]
        validation_start = start_index + train_size + train_validation_gap
        validation_slice = normalized[
            validation_start : validation_start + validation_size
        ]
        test_start = validation_start + validation_size + validation_test_gap
        test_slice = normalized[
            test_start : test_start + test_size
        ]
        windows.append(
            WalkForwardWindow(
                train_start=train_slice[0].strftime("%Y-%m-%d"),
                train_end=train_slice[-1].strftime("%Y-%m-%d"),
                validation_start=validation_slice[0].strftime("%Y-%m-%d"),
                validation_end=validation_slice[-1].strftime("%Y-%m-%d"),
                test_start=test_slice[0].strftime("%Y-%m-%d"),
                test_end=test_slice[-1].strftime("%Y-%m-%d"),
            )
        )
        start_index += step_size

    return windows

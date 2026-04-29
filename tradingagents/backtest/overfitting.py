from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import pandas as pd


@dataclass(frozen=True)
class ParameterSweepResult:
    params: dict[str, Any]
    train_score: float
    validation_score: float
    test_score: float | None = None


@dataclass(frozen=True)
class OverfittingDiagnostics:
    candidate_count: int
    best_train_score: float
    best_validation_score: float
    best_test_score: float | None
    train_validation_gap: float
    train_test_gap: float | None
    spearman_train_validation: float | None
    spearman_train_test: float | None
    top_quartile_validation_hit_rate: float
    best_train_params: dict[str, Any]
    best_validation_params: dict[str, Any]


def compute_overfitting_diagnostics(
    results: Iterable[ParameterSweepResult],
) -> OverfittingDiagnostics:
    frame = _results_frame(results)
    if frame.empty:
        raise ValueError("At least one parameter sweep result is required.")

    best_train_row = frame.sort_values("train_score", ascending=False).iloc[0]
    best_validation_row = frame.sort_values("validation_score", ascending=False).iloc[0]

    spearman_train_validation = _spearman(frame["train_score"], frame["validation_score"])
    has_test = frame["test_score"].notna().any()
    spearman_train_test = (
        _spearman(frame["train_score"], frame["test_score"]) if has_test else None
    )

    top_quartile_count = max(int(len(frame) * 0.25), 1)
    top_train = frame.sort_values("train_score", ascending=False).head(top_quartile_count)
    validation_median = frame["validation_score"].median()
    top_quartile_validation_hit_rate = float(
        (top_train["validation_score"] >= validation_median).mean()
    )

    best_test_score = None
    train_test_gap = None
    if has_test:
        best_test_score = float(best_train_row["test_score"])
        train_test_gap = float(best_train_row["train_score"] - best_train_row["test_score"])

    return OverfittingDiagnostics(
        candidate_count=len(frame),
        best_train_score=float(best_train_row["train_score"]),
        best_validation_score=float(best_validation_row["validation_score"]),
        best_test_score=best_test_score,
        train_validation_gap=float(
            best_train_row["train_score"] - best_train_row["validation_score"]
        ),
        train_test_gap=train_test_gap,
        spearman_train_validation=spearman_train_validation,
        spearman_train_test=spearman_train_test,
        top_quartile_validation_hit_rate=top_quartile_validation_hit_rate,
        best_train_params=dict(best_train_row["params"]),
        best_validation_params=dict(best_validation_row["params"]),
    )


def rank_parameter_sweeps(
    results: Iterable[ParameterSweepResult],
    *,
    sort_by: str = "validation_score",
    ascending: bool = False,
) -> list[ParameterSweepResult]:
    if sort_by not in {"train_score", "validation_score", "test_score"}:
        raise ValueError("sort_by must be one of: train_score, validation_score, test_score")
    return sorted(
        results,
        key=lambda item: getattr(item, sort_by) if getattr(item, sort_by) is not None else float("-inf"),
        reverse=not ascending,
    )


def _results_frame(results: Iterable[ParameterSweepResult]) -> pd.DataFrame:
    rows = [
        {
            "params": result.params,
            "train_score": float(result.train_score),
            "validation_score": float(result.validation_score),
            "test_score": None if result.test_score is None else float(result.test_score),
        }
        for result in results
    ]
    return pd.DataFrame(rows)


def _spearman(left: pd.Series, right: pd.Series) -> float | None:
    aligned = pd.concat([left, right], axis=1).dropna()
    if len(aligned) < 2:
        return None
    return float(aligned.iloc[:, 0].rank().corr(aligned.iloc[:, 1].rank()))

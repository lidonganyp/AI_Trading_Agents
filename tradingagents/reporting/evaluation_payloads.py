from __future__ import annotations

from dataclasses import asdict
from pathlib import Path


def build_learning_bootstrap_batches_summary(
    *,
    batch_days: int,
    start_date: str,
    end_date: str,
    batch_results: list[dict[str, object]],
    final_learning_status: dict[str, object],
) -> dict[str, object]:
    return {
        "status": "ok" if batch_results else "empty",
        "batch_days": batch_days,
        "requested_date_range": {
            "start_date": start_date,
            "end_date": end_date,
        },
        "batch_count": len(batch_results),
        "completed_batches": sum(1 for item in batch_results if item["status"] == "ok"),
        "errored_batches": sum(1 for item in batch_results if item["status"] != "ok"),
        "results": batch_results,
        "learning_status": final_learning_status,
    }


def build_learning_comparison_report_payload(
    *,
    status: str,
    start_date: str,
    end_date: str,
    tickers: list[str],
    comparison: dict[str, object],
    left_key: str,
    left_payload: dict[str, object],
    right_key: str,
    right_payload: dict[str, object],
    extra_sections: dict[str, object] | None = None,
) -> dict[str, object]:
    payload = {
        "status": status,
        "date_range": {
            "start_date": start_date,
            "end_date": end_date,
        },
        "tickers": list(tickers),
        left_key: left_payload,
        right_key: right_payload,
        "comparison": comparison,
    }
    if extra_sections:
        payload.update(dict(extra_sections))
    return payload


def build_learning_promotion_gate_window_result(
    *,
    window: dict[str, object],
    status: str,
    comparison: dict[str, object] | None = None,
    baseline_summary: dict[str, object] | None = None,
    candidate_summary: dict[str, object] | None = None,
    market_regime: dict[str, object] | None = None,
    report_path: str | None = None,
    output_dir: str | None = None,
    error: str | None = None,
) -> dict[str, object]:
    payload = {
        "window_index": int(window["window_index"]),
        "start_date": str(window["start_date"]),
        "end_date": str(window["end_date"]),
        "status": status,
        "comparison": None if comparison is None else dict(comparison),
        "report_path": report_path,
        "output_dir": output_dir,
    }
    if baseline_summary is not None:
        payload["baseline_summary"] = dict(baseline_summary)
    if candidate_summary is not None:
        payload["candidate_summary"] = dict(candidate_summary)
    if market_regime is not None:
        payload["market_regime"] = dict(market_regime)
    if error is not None:
        payload["error"] = error
    return payload


def build_learning_promotion_gate_result(
    *,
    enabled: bool,
    enforced: bool,
    status: str,
    passed,
    blockers: list[str],
    comparison: dict[str, object] | None,
    summary: dict[str, object],
    window_results: list[dict[str, object]],
    report_path: Path,
    output_dir: Path,
    config_payload: dict[str, object],
) -> dict[str, object]:
    return {
        "enabled": enabled,
        "enforced": enforced,
        "status": status,
        "passed": passed,
        "blockers": list(blockers),
        "comparison": None if comparison is None else dict(comparison),
        "summary": dict(summary),
        "window_results": list(window_results),
        "report_path": str(report_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "config": dict(config_payload),
    }


def build_optimizer_window_payload(
    *,
    window_index: int,
    window,
    train_result: dict[str, object],
    validation_result: dict[str, object],
    test_result: dict[str, object],
    train_metrics: dict[str, object],
    validation_metrics: dict[str, object],
    test_metrics: dict[str, object],
    train_score: float,
    validation_score: float,
    test_score: float,
) -> dict[str, object]:
    return {
        "window_index": window_index,
        "window": {
            "train_start": window.train_start,
            "train_end": window.train_end,
            "validation_start": window.validation_start,
            "validation_end": window.validation_end,
            "test_start": window.test_start,
            "test_end": window.test_end,
        },
        "train": {
            "summary_path": train_result["summary_path"],
            "metrics": train_metrics,
            "score": train_score,
        },
        "validation": {
            "summary_path": validation_result["summary_path"],
            "metrics": validation_metrics,
            "score": validation_score,
        },
        "test": {
            "summary_path": test_result["summary_path"],
            "metrics": test_metrics,
            "score": test_score,
        },
    }


def build_auto_optimizer_report_payload(
    *,
    start_date: str,
    end_date: str,
    tickers: list[str],
    trade_dates: list[str],
    windows,
    candidate_count: int,
    candidate_catalog_path: str | None,
    ranking: list[str],
    diagnostics,
    champion,
    champion_profile_path: str | None,
    promoted_profile_path: str | None,
    promotion_performed: bool,
    promoted_profile_payload: dict[str, object] | None,
    candidate_payloads: list[dict[str, object]],
    champion_mainline_readiness: dict[str, object] | None,
    champion_selection: dict[str, object],
) -> dict[str, object]:
    mainline_ready_candidate_names = sorted(
        {
            str((item.get("profile") or {}).get("name", "") or "").strip()
            for item in candidate_payloads
            if bool(((item.get("mainline_readiness") or {}).get("ready_for_mainline_promotion")))
            and str((item.get("profile") or {}).get("name", "") or "").strip()
        }
    )
    mainline_ready_candidate_count = len(mainline_ready_candidate_names)
    return {
        "status": "ok",
        "date_range": {
            "start_date": start_date,
            "end_date": end_date,
        },
        "tickers": tickers,
        "trade_date_count": len(trade_dates),
        "window_count": len(windows),
        "candidate_count": candidate_count,
        "candidate_catalog_path": candidate_catalog_path,
        "ranking": ranking,
        "overfitting_diagnostics": asdict(diagnostics),
        "champion": None if champion is None else champion.to_dict(),
        "champion_selection": dict(champion_selection),
        "champion_mainline_readiness": champion_mainline_readiness,
        "mainline_ready_candidate_names": mainline_ready_candidate_names,
        "mainline_ready_candidate_count": mainline_ready_candidate_count,
        "champion_strategy_profile_path": champion_profile_path,
        "promoted_strategy_profile_path": promoted_profile_path,
        "promotion_performed": promotion_performed,
        "promoted_strategy_profile": promoted_profile_payload,
        "candidates": candidate_payloads,
    }

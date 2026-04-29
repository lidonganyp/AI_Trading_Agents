import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import (
    _build_fallback_only_shadow_batch,
    run_shadow_capture,
    run_shadow_cycle,
    run_shadow_measure,
    run_shadow_summary,
)
from tradingagents.live.shadow import DriftRecord, ShadowOrderProposal
from tradingagents.signals import EntryTiming, OrderSide, Signal, SignalRating
from tradingagents.storage import ShadowStore


class _FakeCaptureRuntime:
    def __init__(self, store, notifier):
        self._store = store
        self._notifier = notifier

    @property
    def batch(self):
        class _Batch:
            signals = [Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8, metadata={"source": "primary_graph"})]
            errors = {}
        return _Batch()

    @property
    def intents(self):
        from tradingagents.signals import OrderIntent

        return [
            OrderIntent(
                ticker="NVDA",
                side=OrderSide.BUY,
                target_weight=0.1,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8),
                quantity_hint=1.0,
            )
        ]

    @property
    def shadow_service(self):
        class _Service:
            def capture_proposals(self_inner, *, intents, tickers, generated_at):
                proposals = [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at=generated_at,
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
                self._store.write_proposals(proposals)
                return (
                    type("_Result", (), {"generated_at": generated_at, "proposal_count": 1, "drift_count": 0})(),
                    proposals,
                )

        return _Service()

    @property
    def notifier(self):
        return self._notifier

    @property
    def risk_runtime(self):
        return {"final_intent_count": 1}


class ShadowOpsTests(unittest.TestCase):
    def test_build_fallback_only_shadow_batch_marks_signals_as_fallback(self):
        class _HistoricalProvider:
            pass

        class _FallbackProvider:
            def __init__(self, *args, **kwargs):
                pass

            def signal_for_date(self, ticker, trade_date):
                return Signal(
                    ticker=ticker,
                    rating=SignalRating.BUY,
                    confidence=0.7,
                    metadata={"source": "fallback_rule"},
                )

        with patch("tradingagents.signals.fallback.RuleBasedSignalProvider", _FallbackProvider):
            batch = _build_fallback_only_shadow_batch(
                tickers=["NVDA", "MSFT"],
                trade_date="2026-03-29",
                historical_provider=_HistoricalProvider(),
            )

        self.assertEqual(batch.primary_signal_count, 0)
        self.assertEqual(batch.fallback_signal_count, 2)
        self.assertEqual(sorted(signal.ticker for signal in batch.signals), ["MSFT", "NVDA"])
        self.assertEqual(batch.snapshot_prefetch_summary["reason"], "fallback_only_mode")

    def test_run_shadow_capture_writes_artifact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            store = ShadowStore(str(output_dir / "shadow.db"))
            notifier = type("_Notifier", (), {"messages": []})()

            with patch(
                "cli.paper_ops._build_shadow_runtime",
                return_value={
                    "shadow_store": store,
                    "shadow_service": _FakeCaptureRuntime(store, notifier).shadow_service,
                    "batch": _FakeCaptureRuntime(store, notifier).batch,
                    "intents": _FakeCaptureRuntime(store, notifier).intents,
                    "notifier": notifier,
                    "risk_runtime": {"final_intent_count": 1},
                },
            ):
                result = run_shadow_capture(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    generated_at="2026-03-29T09:00:00Z",
                )
                self.assertTrue(Path(result["result_path"]).exists())

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["runtime_contract"]["mode"]["name"], "shadow")
        self.assertIn("gateway_registry", result["runtime_contract"])
        self.assertIn("signal_runtime", result)

    def test_run_shadow_capture_uses_proposal_tickers_from_runtime(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            output_dir.mkdir(parents=True, exist_ok=True)
            captured = {}

            class _Service:
                def capture_proposals(self_inner, *, intents, tickers, generated_at):
                    captured["tickers"] = list(tickers)
                    return (
                        type("_Result", (), {"generated_at": generated_at, "proposal_count": 0, "drift_count": 0})(),
                        [],
                    )

            with patch(
                "cli.paper_ops._build_shadow_runtime",
                return_value={
                    "shadow_service": _Service(),
                    "batch": type("_Batch", (), {"signals": [], "errors": {}})(),
                    "effective_signals": [],
                    "intents": [],
                    "proposal_tickers": ["NVDA", "SH"],
                    "notifier": type("_Notifier", (), {"messages": []})(),
                    "strategy_runtime": {
                        "profile": None,
                        "profile_path": None,
                        "graph_mode": "compressed",
                        "selected_analysts": ["market"],
                    },
                    "signal_mode": "fallback_only",
                    "learning_provider": None,
                    "learning_runtime": {},
                    "risk_runtime": {},
                },
            ):
                result = run_shadow_capture(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_mode="fallback_only",
                )

        self.assertEqual(captured["tickers"], ["NVDA", "SH"])
        self.assertEqual(result["signal_mode"], "fallback_only")
        self.assertEqual(result["runtime_contract"]["mode"]["name"], "shadow")
        self.assertIn("signal_runtime", result)

    def test_run_shadow_measure_infers_tickers_from_saved_proposals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            store = ShadowStore(str(output_dir / "shadow.db"))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-03-29T09:00:00Z",
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
            )

            class _Feed:
                def get_quotes(self, tickers):
                    return {ticker: {"price": 101.0, "open": 100.0} for ticker in tickers}

            with patch("cli.paper_ops._build_shadow_market_data_feed_strict", return_value=_Feed()):
                result = run_shadow_measure(
                    output_dir=output_dir,
                    generated_at="2026-03-29T09:00:00Z",
                    measured_at="2026-03-29T09:31:00Z",
                    tickers=None,
                )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["ticker_count"], 1)
        self.assertEqual(result["drift_count"], 1)

    def test_run_shadow_measure_allows_empty_capture_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "shadow_capture_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "generated_at": "2026-03-29T09:00:00Z",
                        "proposal_count": 0,
                    }
                ),
                encoding="utf-8",
            )

            class _Feed:
                def get_quotes(self, tickers):
                    return {}

            with patch("cli.paper_ops._build_shadow_market_data_feed_strict", return_value=_Feed()):
                result = run_shadow_measure(
                    output_dir=output_dir,
                    generated_at="2026-03-29T09:00:00Z",
                    measured_at="2026-03-29T09:31:00Z",
                    tickers=None,
                    allow_latest_generated_at_fallback=False,
                )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["no_proposal_batch"])
        self.assertEqual(result["proposal_count"], 0)
        self.assertEqual(result["drift_count"], 0)

    def test_run_shadow_summary_aggregates_store(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "shadow.db"
            store = ShadowStore(str(db_path))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-03-29T09:00:00Z",
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
            )
            store.write_drifts(
                [
                    DriftRecord(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        measured_at="2026-03-29T09:31:00Z",
                        expected_price=100.0,
                        observed_price=100.1,
                        raw_drift_bps=10.0,
                        adverse_drift_bps=10.0,
                    )
                ]
            )
            output_path = Path(temp_dir) / "summary.json"
            result = run_shadow_summary(
                shadow_db_path=db_path,
                output_path=output_path,
            )
            self.assertTrue(output_path.exists())

        self.assertEqual(result["proposal_count"], 1)
        self.assertEqual(result["drift_count"], 1)

    def test_run_shadow_summary_can_filter_recent_days(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "shadow.db"
            store = ShadowStore(str(db_path))
            store.write_drifts(
                [
                    DriftRecord(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        measured_at="2026-03-01T09:31:00Z",
                        expected_price=100.0,
                        observed_price=100.1,
                        raw_drift_bps=10.0,
                        adverse_drift_bps=10.0,
                        generated_at="2026-03-01T09:00:00Z",
                    ),
                    DriftRecord(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        measured_at="2026-03-29T09:31:00Z",
                        expected_price=100.0,
                        observed_price=100.2,
                        raw_drift_bps=20.0,
                        adverse_drift_bps=20.0,
                        generated_at="2026-03-29T09:00:00Z",
                    ),
                ]
            )

            result = run_shadow_summary(
                shadow_db_path=db_path,
                recent_days=7,
                output_path=None,
                reference_time_utc=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
            )

        self.assertEqual(result["drift_count"], 1)

    def test_run_shadow_summary_excludes_cross_trade_date_drift_remeasurements(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "shadow.db"
            store = ShadowStore(str(db_path))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="SH",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-04-02T09:00:00Z",
                        expected_price=37.7,
                        signal_metadata={},
                    )
                ]
            )
            store.write_drifts(
                [
                    DriftRecord(
                        ticker="SH",
                        side=OrderSide.BUY,
                        measured_at="2026-04-02T10:00:00Z",
                        expected_price=37.7,
                        observed_price=37.7,
                        raw_drift_bps=0.0,
                        adverse_drift_bps=0.0,
                        generated_at="2026-04-02T09:00:00Z",
                    ),
                    DriftRecord(
                        ticker="SH",
                        side=OrderSide.BUY,
                        measured_at="2026-04-04T02:01:33Z",
                        expected_price=37.7,
                        observed_price=38.16,
                        raw_drift_bps=122.015915,
                        adverse_drift_bps=122.015915,
                        generated_at="2026-04-02T09:00:00Z",
                    ),
                ]
            )

            result = run_shadow_summary(
                shadow_db_path=db_path,
                output_path=None,
                recent_days=30,
                reference_time_utc=datetime(2026, 4, 4, 3, 0, 0, tzinfo=timezone.utc),
            )

        self.assertEqual(result["drift_count"], 1)
        self.assertEqual(result["drift_summary"]["mean_adverse_drift_bps"], 0.0)

    def test_run_shadow_measure_falls_back_to_latest_generated_at_when_requested_batch_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            store = ShadowStore(str(output_dir / "shadow.db"))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-03-29T09:00:00Z",
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
            )

            class _Feed:
                def get_quotes(self, tickers):
                    return {ticker: {"price": 101.0, "open": 100.0} for ticker in tickers}

            with patch("cli.paper_ops._build_shadow_market_data_feed_strict", return_value=_Feed()):
                result = run_shadow_measure(
                    output_dir=output_dir,
                    generated_at="2026-03-30T01:00:00Z",
                    measured_at="2026-03-29T09:31:00Z",
                    tickers=None,
                )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["requested_generated_at"], "2026-03-30T01:00:00Z")
        self.assertEqual(result["generated_at"], "2026-03-29T09:00:00Z")
        self.assertEqual(result["drift_count"], 1)

    def test_run_shadow_measure_strict_generated_at_raises_when_requested_batch_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            store = ShadowStore(str(output_dir / "shadow.db"))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-03-29T09:00:00Z",
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
            )

            class _Feed:
                def get_quotes(self, tickers):
                    return {ticker: {"price": 101.0, "open": 100.0} for ticker in tickers}

            with patch("cli.paper_ops._build_shadow_market_data_feed_strict", return_value=_Feed()):
                with self.assertRaises(RuntimeError):
                    run_shadow_measure(
                        output_dir=output_dir,
                        generated_at="2026-03-30T01:00:00Z",
                        measured_at="2026-03-29T09:31:00Z",
                        tickers=None,
                        allow_latest_generated_at_fallback=False,
                    )

    def test_run_shadow_measure_fails_closed_when_alpaca_feed_is_unavailable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            store = ShadowStore(str(output_dir / "shadow.db"))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-03-29T09:00:00Z",
                        expected_price=100.0,
                        signal_metadata={},
                    )
                ]
            )

            with patch(
                "cli.paper_ops._build_shadow_market_data_feed_strict",
                side_effect=RuntimeError("alpaca unavailable"),
            ):
                with self.assertRaises(RuntimeError):
                    run_shadow_measure(
                        output_dir=output_dir,
                        generated_at="2026-03-29T09:00:00Z",
                        measured_at="2026-03-29T09:31:00Z",
                        tickers=None,
                    )

    def test_run_shadow_cycle_capture_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            with patch(
                "cli.paper_ops.run_shadow_capture",
                return_value={"status": "ok", "generated_at": "2026-03-29T09:00:00Z", "signal_mode": "fallback_only"},
            ):
                result = run_shadow_cycle(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_mode="fallback_only",
                )
                self.assertTrue(Path(result["result_path"]).exists())
                self.assertTrue((output_dir / "shadow_cycle_journal.jsonl").exists())

        self.assertEqual(result["mode"], "capture")
        self.assertEqual(result["signal_mode"], "fallback_only")

    def test_run_shadow_cycle_measure_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "shadow"
            with patch(
                "cli.paper_ops.run_shadow_measure",
                return_value={"status": "ok", "drift_count": 2},
            ):
                result = run_shadow_cycle(
                    tickers=[],
                    trade_date="2026-03-29",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    generated_at="2026-03-29T09:00:00Z",
                    measured_at="2026-03-29T09:31:00Z",
                )
                self.assertTrue(Path(result["result_path"]).exists())
                self.assertTrue((output_dir / "shadow_cycle_journal.jsonl").exists())

        self.assertEqual(result["mode"], "measure")


if __name__ == "__main__":
    unittest.main()

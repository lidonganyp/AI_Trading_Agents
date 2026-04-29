import unittest

from tradingagents.signals import HybridWatchlistSignalProvider, Signal, SignalBatchResult, SignalRating, WatchlistGraphSignalProvider
from tradingagents.signals.fallback import RuleBasedSignalProvider


class _PrimaryProvider:
    def __init__(self):
        self.tickers = ["NVDA", "MSFT"]

    def signals_for_date(self, trade_date: str) -> SignalBatchResult:
        return SignalBatchResult(
            trade_date=trade_date,
            signals=[
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8),
            ],
            errors={"MSFT": "primary_timeout"},
        )

    def signal_for_ticker(self, ticker: str, trade_date: str) -> Signal:
        if ticker == "MSFT":
            return Signal(
                ticker=ticker,
                rating=SignalRating.HOLD,
                confidence=0.61,
                metadata={"source": "portfolio_manager"},
            )
        raise RuntimeError("unexpected ticker")


class _FallbackProvider:
    def signal_for_date(self, ticker: str, trade_date: str) -> Signal:
        return Signal(
            ticker=ticker,
            rating=SignalRating.HOLD,
            confidence=0.6,
            metadata={"source": "fallback_rule"},
        )


class HybridSignalProviderTests(unittest.TestCase):
    def test_hybrid_provider_retries_missing_primary_signal_before_fallback(self):
        provider = HybridWatchlistSignalProvider(
            primary_provider=_PrimaryProvider(),
            fallback_provider=_FallbackProvider(),
        )

        batch = provider.signals_for_date("2026-03-27")

        self.assertEqual(len(batch.signals), 2)
        signal_map = {signal.ticker: signal for signal in batch.signals}
        self.assertEqual(signal_map["MSFT"].metadata["source"], "portfolio_manager")
        self.assertTrue(signal_map["MSFT"].metadata["primary_retry_context"]["recovered"])
        self.assertNotIn("MSFT", batch.errors)

    def test_hybrid_provider_fills_missing_signals_with_fallback(self):
        class _AlwaysFailPrimary(_PrimaryProvider):
            def signal_for_ticker(self, ticker: str, trade_date: str) -> Signal:
                raise RuntimeError("retry_timeout")

        provider = HybridWatchlistSignalProvider(
            primary_provider=_AlwaysFailPrimary(),
            fallback_provider=_FallbackProvider(),
        )

        batch = provider.signals_for_date("2026-03-27")

        self.assertEqual(len(batch.signals), 2)
        signal_map = {signal.ticker: signal for signal in batch.signals}
        self.assertEqual(signal_map["NVDA"].rating.value, "BUY")
        self.assertEqual(signal_map["MSFT"].metadata["source"], "fallback_rule")
        self.assertIn(
            "primary_timeout",
            signal_map["MSFT"].metadata["fallback_context"]["primary_error"],
        )
        self.assertIn(
            "retry_1_failed",
            signal_map["MSFT"].metadata["fallback_context"]["primary_error"],
        )
        self.assertIn("MSFT", batch.errors)


if __name__ == "__main__":
    unittest.main()

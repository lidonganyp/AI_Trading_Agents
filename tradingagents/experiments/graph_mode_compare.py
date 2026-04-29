from __future__ import annotations

from dataclasses import asdict, dataclass
import signal
import time
from typing import Callable, Iterable

from tradingagents.signals import Signal, SignalRating


@dataclass(frozen=True)
class ModeSignalResult:
    trade_date: str
    ticker: str
    mode: str
    signal: Signal | None
    duration_seconds: float
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "trade_date": self.trade_date,
            "ticker": self.ticker,
            "mode": self.mode,
            "signal": None if self.signal is None else self.signal.to_dict(),
            "duration_seconds": self.duration_seconds,
            "error": self.error,
        }


@dataclass(frozen=True)
class GraphModeComparisonSummary:
    total_cases: int
    comparable_cases: int
    exact_rating_agreement_rate: float
    direction_agreement_rate: float
    full_errors: int
    fast_errors: int
    full_timeouts: int
    fast_timeouts: int
    avg_full_duration_seconds: float
    avg_fast_duration_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GraphModeComparison:
    fast_mode_name: str
    full_results: list[ModeSignalResult]
    fast_results: list[ModeSignalResult]
    summary: GraphModeComparisonSummary

    def to_dict(self) -> dict:
        return {
            "fast_mode_name": self.fast_mode_name,
            "full_results": [result.to_dict() for result in self.full_results],
            "fast_results": [result.to_dict() for result in self.fast_results],
            "summary": self.summary.to_dict(),
        }


class GraphModeComparator:
    """Compare TradingAgentsGraph outputs between full and fast modes."""

    def __init__(
        self,
        *,
        full_graph_factory: Callable[[], object],
        fast_graph_factory: Callable[[], object],
        fast_mode_name: str = "fast",
        full_timeout_seconds: int | None = None,
        fast_timeout_seconds: int | None = None,
        preflight_check: Callable[[], None] | None = None,
        transient_error_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        self.full_graph_factory = full_graph_factory
        self.fast_graph_factory = fast_graph_factory
        self.fast_mode_name = fast_mode_name
        self.full_timeout_seconds = full_timeout_seconds
        self.fast_timeout_seconds = fast_timeout_seconds
        self.preflight_check = preflight_check
        self.transient_error_retries = max(0, int(transient_error_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._preflight_checked = False
        self._preflight_error: str | None = None

    def compare(
        self,
        *,
        tickers: list[str],
        trade_dates: Iterable[str],
    ) -> GraphModeComparison:
        full_results: list[ModeSignalResult] = []
        fast_results: list[ModeSignalResult] = []
        full_graph, full_graph_error = self._build_graph_once(self.full_graph_factory)
        fast_graph, fast_graph_error = self._build_graph_once(self.fast_graph_factory)

        for trade_date in trade_dates:
            for ticker in tickers:
                full_results.append(
                    self._run_mode(
                        mode="full",
                        graph=full_graph,
                        graph_error=full_graph_error,
                        ticker=ticker,
                        trade_date=trade_date,
                        timeout_seconds=self.full_timeout_seconds,
                    )
                )
                fast_results.append(
                    self._run_mode(
                        mode="fast",
                        graph=fast_graph,
                        graph_error=fast_graph_error,
                        ticker=ticker,
                        trade_date=trade_date,
                        timeout_seconds=self.fast_timeout_seconds,
                    )
                )

        summary = self._summarize(full_results, fast_results)
        return GraphModeComparison(
            fast_mode_name=self.fast_mode_name,
            full_results=full_results,
            fast_results=fast_results,
            summary=summary,
        )

    def _run_mode(
        self,
        *,
        mode: str,
        graph: object,
        graph_error: Exception | None,
        ticker: str,
        trade_date: str,
        timeout_seconds: int | None,
    ) -> ModeSignalResult:
        start = time.time()

        def _invoke():
            self._run_preflight()
            if graph_error is not None:
                raise graph_error
            if graph is None:
                raise RuntimeError(f"{mode} graph did not initialize.")
            _state, signal = graph.propagate_with_signal(ticker, trade_date)
            return signal

        attempt = 0
        while True:
            try:
                signal_result = self._run_with_timeout(_invoke, timeout_seconds=timeout_seconds)
                return ModeSignalResult(
                    trade_date=trade_date,
                    ticker=ticker,
                    mode=mode,
                    signal=signal_result,
                    duration_seconds=time.time() - start,
                    error=None,
                )
            except Exception as exc:
                normalized_error = self._normalize_error(exc)
                if attempt < self.transient_error_retries and self._is_retryable_error(normalized_error):
                    attempt += 1
                    if self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * attempt)
                    continue
                return ModeSignalResult(
                    trade_date=trade_date,
                    ticker=ticker,
                    mode=mode,
                    signal=None,
                    duration_seconds=time.time() - start,
                    error=normalized_error,
                )

    @staticmethod
    def _build_graph_once(graph_factory: Callable[[], object]) -> tuple[object | None, Exception | None]:
        try:
            return graph_factory(), None
        except Exception as exc:
            return None, exc

    def _run_preflight(self) -> None:
        if self.preflight_check is None:
            return
        if self._preflight_checked:
            if self._preflight_error is not None:
                raise RuntimeError(self._preflight_error)
            return

        self._preflight_checked = True
        try:
            self.preflight_check()
        except Exception as exc:
            self._preflight_error = self._normalize_error(exc)
            raise RuntimeError(self._preflight_error) from exc

    @staticmethod
    def _run_with_timeout(func, *, timeout_seconds: int | None):
        if not timeout_seconds or timeout_seconds <= 0:
            return func()

        if not hasattr(signal, "SIGALRM"):
            return func()

        previous_handler = signal.getsignal(signal.SIGALRM)

        def _timeout_handler(_signum, _frame):
            raise TimeoutError(f"Mode comparison exceeded {timeout_seconds} seconds.")

        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
        try:
            return func()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)

    def _summarize(
        self,
        full_results: list[ModeSignalResult],
        fast_results: list[ModeSignalResult],
    ) -> GraphModeComparisonSummary:
        by_key_fast = {(result.trade_date, result.ticker): result for result in fast_results}
        comparable = 0
        exact_match = 0
        direction_match = 0

        for full_result in full_results:
            pair = by_key_fast[(full_result.trade_date, full_result.ticker)]
            if full_result.signal is None or pair.signal is None:
                continue
            comparable += 1
            if full_result.signal.rating == pair.signal.rating:
                exact_match += 1
            if self._direction(full_result.signal.rating) == self._direction(pair.signal.rating):
                direction_match += 1

        return GraphModeComparisonSummary(
            total_cases=len(full_results),
            comparable_cases=comparable,
            exact_rating_agreement_rate=0.0 if comparable == 0 else exact_match / comparable,
            direction_agreement_rate=0.0 if comparable == 0 else direction_match / comparable,
            full_errors=sum(1 for result in full_results if result.error is not None),
            fast_errors=sum(1 for result in fast_results if result.error is not None),
            full_timeouts=sum(1 for result in full_results if self._is_timeout_error(result.error)),
            fast_timeouts=sum(1 for result in fast_results if self._is_timeout_error(result.error)),
            avg_full_duration_seconds=0.0 if not full_results else sum(r.duration_seconds for r in full_results) / len(full_results),
            avg_fast_duration_seconds=0.0 if not fast_results else sum(r.duration_seconds for r in fast_results) / len(fast_results),
        )

    @staticmethod
    def _direction(rating: SignalRating) -> str:
        if rating in (SignalRating.BUY, SignalRating.OVERWEIGHT):
            return "long"
        if rating in (SignalRating.SELL, SignalRating.UNDERWEIGHT):
            return "short"
        return "flat"

    @staticmethod
    def _is_timeout_error(error: str | None) -> bool:
        if not error:
            return False
        lowered = error.lower()
        return "timed out" in lowered or "timeout" in lowered or "exceeded" in lowered

    @staticmethod
    def _is_retryable_error(error: str | None) -> bool:
        if not error:
            return False
        lowered = str(error).lower()
        retryable_markers = (
            "没有可用token",
            "no available token",
            "rate limit",
            "temporarily unavailable",
            "service unavailable",
            "server overloaded",
            "try again later",
        )
        return any(marker in lowered for marker in retryable_markers)

    @staticmethod
    def _normalize_error(exc: Exception) -> str:
        message = str(exc)
        lowered = message.lower()
        if "token_invalidated" in lowered or "authentication token has been invalidated" in lowered:
            return (
                "Gateway authentication failed (token_invalidated). "
                "Refresh OPENAI_API_KEY or the configured gateway credentials."
            )
        return message

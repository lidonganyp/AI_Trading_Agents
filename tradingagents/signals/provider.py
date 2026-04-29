from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import multiprocessing
import os
import pickle
import queue as queue_module
import signal
import time
import threading
from typing import Callable
import warnings

from .fallback import RuleBasedSignalProvider
from .schema import Signal
from tradingagents.dataflows.utils import is_current_or_future_market_date


def _invoke_graph_in_subprocess(
    graph_factory: Callable[[], object],
    ticker: str,
    trade_date: str,
    state_overrides: dict | None,
    result_queue,
) -> None:
    try:
        _state, signal_payload = _propagate_with_optional_state_overrides(
            graph_factory(),
            ticker,
            trade_date,
            state_overrides,
        )
        result_queue.put(
            {
                "status": "ok",
                "signal": signal_payload.to_dict(),
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "status": "error",
                "error": str(exc),
            }
        )


def _propagate_with_optional_state_overrides(
    graph: object,
    ticker: str,
    trade_date: str,
    state_overrides: dict | None,
):
    if state_overrides:
        return graph.propagate_with_signal(
            ticker,
            trade_date,
            state_overrides=state_overrides,
        )
    return graph.propagate_with_signal(ticker, trade_date)


@dataclass(frozen=True)
class SignalBatchResult:
    trade_date: str
    signals: list[Signal]
    errors: dict[str, str] = field(default_factory=dict)
    signal_generation_duration_seconds: float = 0.0
    primary_signal_count: int = 0
    fallback_signal_count: int = 0
    snapshot_cache_status_counts: dict[str, int] = field(default_factory=dict)
    signal_metadata_by_ticker: dict[str, dict] = field(default_factory=dict)
    snapshot_prefetch_summary: dict[str, object] = field(default_factory=dict)


class WatchlistGraphSignalProvider:
    """Convert TradingAgentsGraph into a reusable watchlist signal provider."""

    def __init__(
        self,
        *,
        graph_factory: Callable[[], object],
        tickers: list[str],
        continue_on_error: bool = True,
        per_ticker_timeout_seconds: int | None = None,
        max_concurrency: int | None = None,
        allow_concurrency_with_timeouts: bool = True,
        snapshot_prefetch_analysts: list[str] | None = None,
        enable_snapshot_prefetch: bool = True,
        snapshot_prefetch_max_workers: int = 8,
        ticker_state_overrides_provider: Callable[[str, str], dict] | None = None,
    ) -> None:
        self.graph_factory = graph_factory
        self.tickers = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
        self.continue_on_error = continue_on_error
        self.per_ticker_timeout_seconds = per_ticker_timeout_seconds
        self.max_concurrency = max_concurrency
        self.allow_concurrency_with_timeouts = allow_concurrency_with_timeouts
        self.snapshot_prefetch_analysts = [item.strip().lower() for item in (snapshot_prefetch_analysts or []) if str(item).strip()]
        self.enable_snapshot_prefetch = enable_snapshot_prefetch
        self.snapshot_prefetch_max_workers = max(1, int(snapshot_prefetch_max_workers))
        self.ticker_state_overrides_provider = ticker_state_overrides_provider
        self._executor_lock = threading.Lock()
        self._shared_executor: ThreadPoolExecutor | None = None
        self._shared_executor_workers: int | None = None

    def signals_for_date(self, trade_date: str) -> SignalBatchResult:
        started = time.perf_counter()
        signals: list[Signal] = []
        errors: dict[str, str] = {}
        prefetch_summary = self._maybe_prefetch_snapshots(trade_date)

        effective_concurrency = self._effective_max_concurrency()
        if effective_concurrency > 1:
            if self.per_ticker_timeout_seconds and self.per_ticker_timeout_seconds > 0:
                signals, concurrency_errors = self._collect_concurrent_results_via_processes(
                    trade_date=trade_date,
                    max_workers=effective_concurrency,
                )
            else:
                executor = self._get_shared_executor(effective_concurrency)
                futures = {
                    executor.submit(
                        self._invoke_graph,
                        ticker,
                        trade_date,
                        self._state_overrides_for_ticker(ticker, trade_date),
                    ): ticker
                    for ticker in self.tickers
                }
                submitted_at = {future: time.perf_counter() for future in futures}
                concurrency_errors = self._collect_concurrent_results(
                    futures,
                    submitted_at=submitted_at,
                    signals=signals,
                )
            errors.update(concurrency_errors)
            if concurrency_errors and any("exceeded" in message.lower() for message in concurrency_errors.values()):
                self.close()
            if concurrency_errors and not self.continue_on_error:
                first_error = next(iter(concurrency_errors.values()))
                raise RuntimeError(first_error)
            return SignalBatchResult(
                trade_date=trade_date,
                signals=signals,
                errors=errors,
                signal_generation_duration_seconds=round(time.perf_counter() - started, 6),
                primary_signal_count=len(signals),
                fallback_signal_count=0,
                snapshot_cache_status_counts=_summarize_snapshot_cache_status(signals),
                signal_metadata_by_ticker={signal.ticker: dict(signal.metadata) for signal in signals},
                snapshot_prefetch_summary=prefetch_summary,
            )

        for ticker in self.tickers:
            try:
                _state, signal = self._generate_signal_for_ticker(ticker, trade_date)
                signals.append(signal)
            except Exception as exc:
                errors[ticker] = str(exc)
                if not self.continue_on_error:
                    raise

        return SignalBatchResult(
            trade_date=trade_date,
            signals=signals,
            errors=errors,
            signal_generation_duration_seconds=round(time.perf_counter() - started, 6),
            primary_signal_count=len(signals),
            fallback_signal_count=0,
            snapshot_cache_status_counts=_summarize_snapshot_cache_status(signals),
            signal_metadata_by_ticker={signal.ticker: dict(signal.metadata) for signal in signals},
            snapshot_prefetch_summary=prefetch_summary,
        )

    def _maybe_prefetch_snapshots(self, trade_date: str) -> dict[str, object]:
        if not self.enable_snapshot_prefetch or not self.snapshot_prefetch_analysts:
            return {
                "enabled": False,
                "reason": "disabled",
                "task_count": 0,
                "completed_count": 0,
                "error_count": 0,
                "errors": {},
                "duration_seconds": 0.0,
            }
        if not _is_current_or_future_trade_date(trade_date):
            return {
                "enabled": False,
                "reason": "historical_trade_date",
                "task_count": 0,
                "completed_count": 0,
                "error_count": 0,
                "errors": {},
                "duration_seconds": 0.0,
            }
        from tradingagents.agents.utils.snapshot_tools import prefetch_snapshot_dependencies

        return prefetch_snapshot_dependencies(
            tickers=self.tickers,
            curr_date=trade_date,
            analysts=self.snapshot_prefetch_analysts,
            max_workers=self.snapshot_prefetch_max_workers,
        )

    def _effective_max_concurrency(self) -> int:
        if self.per_ticker_timeout_seconds and self.per_ticker_timeout_seconds > 0 and not self.allow_concurrency_with_timeouts:
            return 1
        if self.max_concurrency is not None:
            return max(1, int(self.max_concurrency))
        return max(1, min(4, len(self.tickers)))

    def _get_shared_executor(self, max_workers: int) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._shared_executor is None or self._shared_executor_workers != max_workers:
                if self._shared_executor is not None:
                    self._shared_executor.shutdown(wait=False, cancel_futures=True)
                self._shared_executor = ThreadPoolExecutor(max_workers=max_workers)
                self._shared_executor_workers = max_workers
            return self._shared_executor

    def close(self) -> None:
        with self._executor_lock:
            if self._shared_executor is not None:
                self._shared_executor.shutdown(wait=False, cancel_futures=True)
                self._shared_executor = None
                self._shared_executor_workers = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _generate_signal_for_ticker(self, ticker: str, trade_date: str):
        state_overrides = self._state_overrides_for_ticker(ticker, trade_date)
        if (
            self.per_ticker_timeout_seconds
            and self.per_ticker_timeout_seconds > 0
            and threading.current_thread() is not threading.main_thread()
        ):
            subprocess_context = self._subprocess_context()
            if subprocess_context is not None:
                return self._run_ticker_in_subprocess_with_timeout(
                    ticker=ticker,
                    trade_date=trade_date,
                    state_overrides=state_overrides,
                    ctx=subprocess_context,
                )
        return self._run_with_optional_timeout(
            lambda: self._invoke_graph(ticker, trade_date, state_overrides)
        )

    def signal_for_ticker(self, ticker: str, trade_date: str) -> Signal:
        _state, signal = self._generate_signal_for_ticker(ticker, trade_date)
        return signal

    def _state_overrides_for_ticker(self, ticker: str, trade_date: str) -> dict:
        if self.ticker_state_overrides_provider is None:
            return {}
        payload = self.ticker_state_overrides_provider(ticker, trade_date)
        return dict(payload or {})

    def _invoke_graph(self, ticker: str, trade_date: str, state_overrides: dict | None = None):
        return _propagate_with_optional_state_overrides(
            self.graph_factory(),
            ticker,
            trade_date,
            state_overrides,
        )

    def _collect_concurrent_results_via_processes(
        self,
        *,
        trade_date: str,
        max_workers: int,
    ) -> tuple[list[Signal], dict[str, str]]:
        ctx = self._subprocess_context()
        if ctx is None:
            return self._collect_concurrent_results_via_sequential_timeout(trade_date=trade_date)
        signals_by_ticker: dict[str, Signal] = {}
        errors: dict[str, str] = {}
        pending_tickers = iter(self.tickers)
        active: list[dict[str, object]] = []
        timeout_seconds = float(self.per_ticker_timeout_seconds or 0)

        def _launch_next() -> None:
            while len(active) < max_workers:
                try:
                    ticker = next(pending_tickers)
                except StopIteration:
                    return
                result_queue = ctx.Queue()
                process = ctx.Process(
                    target=_invoke_graph_in_subprocess,
                    args=(
                        self.graph_factory,
                        ticker,
                        trade_date,
                        self._state_overrides_for_ticker(ticker, trade_date),
                        result_queue,
                    ),
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=DeprecationWarning,
                        message=".*use of fork\\(\\) may lead to deadlocks in the child.*",
                    )
                    process.start()
                active.append(
                    {
                        "ticker": ticker,
                        "process": process,
                        "queue": result_queue,
                        "started_at": time.perf_counter(),
                    }
                )

        _launch_next()
        while active:
            progressed = False
            now = time.perf_counter()
            for task in list(active):
                ticker = str(task["ticker"])
                process = task["process"]
                result_queue = task["queue"]
                started_at = float(task["started_at"])
                if process.is_alive() and timeout_seconds > 0 and (now - started_at) >= timeout_seconds:
                    process.terminate()
                    process.join(timeout=1)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=1)
                    errors[ticker] = f"Signal generation exceeded {self.per_ticker_timeout_seconds} seconds."
                    result_queue.close()
                    result_queue.join_thread()
                    active.remove(task)
                    _launch_next()
                    progressed = True
                    continue

                if process.is_alive():
                    continue

                process.join(timeout=0)
                try:
                    payload = result_queue.get_nowait()
                except queue_module.Empty:
                    errors[ticker] = (
                        f"Signal worker exited with code {process.exitcode}."
                        if process.exitcode not in (0, None)
                        else "Signal worker exited without returning a payload."
                    )
                else:
                    if payload.get("status") == "ok":
                        signals_by_ticker[ticker] = Signal.from_dict(payload["signal"])
                    else:
                        errors[ticker] = str(payload.get("error", "Signal worker failed."))
                result_queue.close()
                result_queue.join_thread()
                active.remove(task)
                _launch_next()
                progressed = True

            if not progressed:
                time.sleep(0.05)

        signals = [signals_by_ticker[ticker] for ticker in self.tickers if ticker in signals_by_ticker]
        return signals, errors

    def _subprocess_context(self):
        methods = multiprocessing.get_all_start_methods()
        main_module = __import__("__main__")
        main_path = getattr(main_module, "__file__", "") or ""
        spawn_safe_main = bool(main_path) and main_path != "<stdin>" and os.path.exists(main_path)
        if self._graph_factory_is_picklable() and spawn_safe_main:
            if "forkserver" in methods:
                return multiprocessing.get_context("forkserver")
            if "spawn" in methods:
                return multiprocessing.get_context("spawn")
        if "fork" in methods:
            return multiprocessing.get_context("fork")
        return None

    def _graph_factory_is_picklable(self) -> bool:
        try:
            pickle.dumps(self.graph_factory)
            return True
        except Exception:
            return False

    def _collect_concurrent_results_via_sequential_timeout(
        self,
        *,
        trade_date: str,
    ) -> tuple[list[Signal], dict[str, str]]:
        signals: list[Signal] = []
        errors: dict[str, str] = {}
        for ticker in self.tickers:
            try:
                _state, signal_payload = self._generate_signal_for_ticker(ticker, trade_date)
                signals.append(signal_payload)
            except Exception as exc:
                errors[ticker] = str(exc)
                if not self.continue_on_error:
                    raise
        return signals, errors

    def _run_ticker_in_subprocess_with_timeout(
        self,
        *,
        ticker: str,
        trade_date: str,
        state_overrides: dict | None,
        ctx,
    ):
        result_queue = ctx.Queue()
        process = ctx.Process(
            target=_invoke_graph_in_subprocess,
            args=(self.graph_factory, ticker, trade_date, state_overrides, result_queue),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                message=".*use of fork\\(\\) may lead to deadlocks in the child.*",
            )
            process.start()

        timeout_seconds = float(self.per_ticker_timeout_seconds or 0)
        try:
            process.join(timeout=timeout_seconds)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1)
                raise TimeoutError(
                    f"Signal generation exceeded {self.per_ticker_timeout_seconds} seconds."
                )

            try:
                payload = result_queue.get_nowait()
            except queue_module.Empty:
                if process.exitcode not in (0, None):
                    raise RuntimeError(
                        f"Signal worker exited with code {process.exitcode}."
                    )
                raise RuntimeError("Signal worker exited without returning a payload.")

            if payload.get("status") == "ok":
                return {}, Signal.from_dict(payload["signal"])
            raise RuntimeError(str(payload.get("error", "Signal worker failed.")))
        finally:
            result_queue.close()
            result_queue.join_thread()

    def _collect_concurrent_results(
        self,
        futures: dict,
        *,
        submitted_at: dict,
        signals: list[Signal],
    ) -> dict[str, str]:
        errors: dict[str, str] = {}
        pending = set(futures.keys())
        timeout_seconds = self.per_ticker_timeout_seconds

        while pending:
            if timeout_seconds and timeout_seconds > 0:
                now = time.perf_counter()
                timed_out = {
                    future
                    for future in pending
                    if (now - submitted_at[future]) >= timeout_seconds
                }
                for future in list(timed_out):
                    ticker = futures[future]
                    errors[ticker] = f"Signal generation exceeded {timeout_seconds} seconds."
                    future.cancel()
                    pending.discard(future)
                if not pending:
                    break
                next_deadline = min(
                    max(timeout_seconds - (now - submitted_at[future]), 0.0)
                    for future in pending
                )
                wait_timeout = min(0.1, next_deadline) if next_deadline > 0 else 0.0
            else:
                wait_timeout = None

            done, _not_done = wait(
                pending,
                timeout=wait_timeout,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                pending.discard(future)
                ticker = futures[future]
                try:
                    _state, signal_payload = future.result()
                    signals.append(signal_payload)
                except Exception as exc:
                    errors[ticker] = str(exc)
        return errors

    def _run_with_optional_timeout(self, func):
        if not self.per_ticker_timeout_seconds or self.per_ticker_timeout_seconds <= 0:
            return func()

        if (
            hasattr(signal, "SIGALRM")
            and threading.current_thread() is threading.main_thread()
            and self._effective_max_concurrency() == 1
        ):
            previous_handler = signal.getsignal(signal.SIGALRM)

            def _timeout_handler(_signum, _frame):
                raise TimeoutError(
                    f"Signal generation exceeded {self.per_ticker_timeout_seconds} seconds."
                )

            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(self.per_ticker_timeout_seconds)
            try:
                return func()
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_handler)

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(func)
        try:
            return future.result(timeout=self.per_ticker_timeout_seconds)
        except Exception as exc:
            if type(exc).__name__ == "TimeoutError":
                raise TimeoutError(
                    f"Signal generation exceeded {self.per_ticker_timeout_seconds} seconds."
                ) from exc
            raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if not hasattr(signal, "SIGALRM"):
            return func()


class HybridWatchlistSignalProvider:
    """Use graph signals first and fall back to deterministic signals on failure."""

    def __init__(
        self,
        *,
        primary_provider: WatchlistGraphSignalProvider,
        fallback_provider: RuleBasedSignalProvider,
        primary_retry_attempts: int = 1,
    ) -> None:
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.primary_retry_attempts = max(0, int(primary_retry_attempts))

    def signals_for_date(self, trade_date: str) -> SignalBatchResult:
        started = time.perf_counter()
        primary = self.primary_provider.signals_for_date(trade_date)
        signals = list(primary.signals)
        errors = dict(primary.errors)
        existing = {signal.ticker for signal in signals}
        fallback_count = 0

        for ticker in self.primary_provider.tickers:
            if ticker in existing:
                continue
            recovered_signal = None
            if self.primary_retry_attempts > 0:
                for attempt in range(1, self.primary_retry_attempts + 1):
                    try:
                        recovered_signal = self.primary_provider.signal_for_ticker(ticker, trade_date)
                        recovered_metadata = dict(recovered_signal.metadata or {})
                        recovered_metadata["primary_retry_context"] = {
                            "recovered": True,
                            "attempt": attempt,
                            "initial_error": errors.get(ticker, "primary_failed"),
                        }
                        recovered_signal = Signal(
                            ticker=recovered_signal.ticker,
                            rating=recovered_signal.rating,
                            confidence=recovered_signal.confidence,
                            entry_timing=recovered_signal.entry_timing,
                            target_weight_hint=recovered_signal.target_weight_hint,
                            holding_horizon_days=recovered_signal.holding_horizon_days,
                            stop_loss_pct=recovered_signal.stop_loss_pct,
                            take_profit_pct=recovered_signal.take_profit_pct,
                            thesis=recovered_signal.thesis,
                            metadata=recovered_metadata,
                        )
                        signals.append(recovered_signal)
                        errors.pop(ticker, None)
                        existing.add(ticker)
                        break
                    except Exception as exc:
                        errors[ticker] = (
                            f"{errors.get(ticker, 'primary_failed')} -> retry_{attempt}_failed: {exc}"
                        )
            if recovered_signal is not None:
                continue
            try:
                fallback_signal = self.fallback_provider.signal_for_date(ticker, trade_date)
                fallback_metadata = dict(fallback_signal.metadata or {})
                fallback_metadata["fallback_context"] = {
                    "activated": True,
                    "primary_error": errors.get(ticker, "primary_failed"),
                    "fallback_provider": "fallback_rule",
                }
                fallback_signal = Signal(
                    ticker=fallback_signal.ticker,
                    rating=fallback_signal.rating,
                    confidence=fallback_signal.confidence,
                    entry_timing=fallback_signal.entry_timing,
                    target_weight_hint=fallback_signal.target_weight_hint,
                    holding_horizon_days=fallback_signal.holding_horizon_days,
                    stop_loss_pct=fallback_signal.stop_loss_pct,
                    take_profit_pct=fallback_signal.take_profit_pct,
                    thesis=fallback_signal.thesis,
                    metadata=fallback_metadata,
                )
                signals.append(fallback_signal)
                errors[ticker] = f"{errors.get(ticker, 'primary_failed')} -> fallback_rule"
                fallback_count += 1
            except Exception as exc:
                errors[ticker] = f"{errors.get(ticker, 'primary_failed')} -> fallback_failed: {exc}"

        return SignalBatchResult(
            trade_date=trade_date,
            signals=signals,
            errors=errors,
            signal_generation_duration_seconds=round(time.perf_counter() - started, 6),
            primary_signal_count=primary.primary_signal_count,
            fallback_signal_count=fallback_count,
            snapshot_cache_status_counts=_summarize_snapshot_cache_status(signals),
            signal_metadata_by_ticker={signal.ticker: dict(signal.metadata) for signal in signals},
            snapshot_prefetch_summary=dict(primary.snapshot_prefetch_summary),
        )

    def close(self) -> None:
        close = getattr(self.primary_provider, "close", None)
        if callable(close):
            close()


def _summarize_snapshot_cache_status(signals: list[Signal]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for signal in signals:
        snapshot_meta = signal.metadata.get("snapshot_meta") or {}
        if not isinstance(snapshot_meta, dict):
            continue
        for meta in snapshot_meta.values():
            if not isinstance(meta, dict):
                continue
            cache_status = meta.get("cache_status", "unknown")
            counts[cache_status] = counts.get(cache_status, 0) + 1
    return counts


def _is_current_or_future_trade_date(trade_date: str) -> bool:
    return is_current_or_future_market_date(trade_date)

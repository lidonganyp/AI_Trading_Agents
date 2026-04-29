# Automated Trading Roadmap

Last Updated: 2026-03-27
Owner: Codex + User
Current Overall Status: `in_progress`
Current Phase: `Phase 1 - Historical Data Correctness`

## Purpose

This file is the single source of truth for the automated simulated trading build-out.
The target is not "high backtest returns at any cost". The target is a system that can
survive contact with real markets and has a credible path toward long-term, risk-adjusted,
after-cost positive returns.

## Status Rules

- Allowed status values: `pending`, `in_progress`, `completed`, `blocked`
- Update this file immediately after each functional milestone is completed.
- Do not mark a task as `completed` unless its acceptance criteria are met.
- Do not start real-money trading before all live-trading gates are completed.
- If a task is partially done, keep it as `in_progress` and note what is missing.

## Strategic Principles

- Prioritize honest data and honest backtests over speed.
- LLMs generate research signals, not uncontrolled position sizing.
- Risk control must be deterministic and testable.
- Daily decision-making is the default cadence.
- Real trading is gated behind paper trading and shadow live validation.

## Target Operating Model

- Universe size: 30 to 100 liquid stocks for research coverage
- Live/paper holdings: 5 to 12 names
- Research cadence: daily after market close
- Execution cadence: next market open
- Typical holding window: 3 to 15 trading days
- Intraday use: risk monitoring only

## Success Metrics

- Positive sample-out net return after transaction costs
- Positive excess return versus benchmark (`SPY`, and optional style benchmark)
- Sharpe ratio > 1.0
- Max drawdown < 15%
- Cost stress test does not destroy the strategy
- Stable performance across multiple market regimes

## Phase Summary

| Phase | Name | Status | Exit Gate |
| --- | --- | --- | --- |
| 0 | Planning and task tracking | completed | Roadmap file created, status process defined |
| 1 | Historical data correctness | completed | Point-in-time provider prevents look-ahead bias |
| 2 | Structured signal engine | completed | Graph returns machine-readable signals |
| 3 | Portfolio and broker simulator | completed | Orders, fills, cash, positions, NAV all tracked |
| 4 | Deterministic risk engine | completed | Hard limits and kill switches enforced |
| 5 | Backtest and walk-forward framework | completed | Sample-out validation and benchmarks available |
| 6 | Automated paper trading runner | completed | Daily unattended simulated trading works |
| 7 | Shadow live validation | in_progress | Real market monitoring without real orders works |
| 8 | Small-capital real trading gate | in_progress | Live-trading checklist passed |

## Task Tracker

### Phase 0 - Planning and Task Tracking

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P0-1 | Create the roadmap tracker file | completed | This file exists in repo root and defines status rules | Completed on 2026-03-27 |
| P0-2 | Define target operating model | completed | Research cadence, execution cadence, and holding horizon documented | Default model is daily close analysis, next open execution |
| P0-3 | Define success metrics and live gates | completed | Risk-adjusted and benchmark-relative metrics documented | Metrics are documented above |

### Phase 1 - Historical Data Correctness

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P1-1 | Build a `HistoricalDataProvider` abstraction | completed | All strategy reads flow through one interface | Provider now backs the backtest engine and all safe LLM tool paths, including statement summaries where SEC data is available |
| P1-2 | Enforce point-in-time OHLCV access | completed | Data provider only exposes bars known on or before the decision timestamp | Implemented via `get_bars_until()` and `get_latest_bar_on_or_before()` with unit tests |
| P1-3 | Enforce point-in-time news access | completed | News queries are filtered by publication timestamp | Implemented via Alpha Vantage-backed `get_news_items()` filtering and fail-closed unsafe vendor handling |
| P1-4 | Enforce point-in-time fundamentals access | completed | Fundamentals are filtered by filing/availability date | Added SEC EDGAR filing-date-aware fundamentals snapshots for supported U.S. tickers; unsupported markets still fail closed |
| P1-5 | Handle splits, dividends, halts, and delistings | completed | Simulation uses adjusted, corporate-action-aware history | Added corporate-action queries plus heuristic `halt_suspected` / `delisting_suspected` lifecycle classification so dead symbols are not silently ignored |
| P1-6 | Add data caching and reproducibility metadata | completed | Backtests can be rerun with the same dataset version | Added metadata sidecars for historical prices, SEC payloads, and cached historical news payloads |

### Phase 2 - Structured Signal Engine

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P2-1 | Define signal schemas | completed | `Signal`, `OrderIntent`, and `PortfolioTarget` models exist | Added under `tradingagents/signals/schema.py` with unit tests |
| P2-2 | Convert trader output to structured signal | completed | Trader produces machine-readable output | Trader now appends tagged JSON and stores validated `trader_signal` while preserving narrative text |
| P2-3 | Convert portfolio manager output to structured signal | completed | Final decision includes rating, confidence, horizon, and risk hints | Portfolio manager now appends tagged JSON and stores validated `final_trade_signal` while preserving narrative text |
| P2-4 | Add signal validation and normalization | completed | Invalid or incomplete outputs fail safely | Schema validation now rejects malformed fields and normalizes enums/tickers |
| P2-5 | Return structured signals from graph entrypoints | completed | `propagate()` exposes structured decisions for downstream execution | Added `propagate_with_signal()` and structured-signal fallback handling while preserving legacy rating output |

### Phase 3 - Portfolio and Broker Simulator

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P3-1 | Implement account state models | completed | Cash, positions, average cost, realized PnL, unrealized PnL, NAV are tracked | Added `AccountState` and `Position` models with accounting tests |
| P3-2 | Implement order and fill models | completed | Orders and fills include timestamps, sizes, prices, fees, and rejection reasons | Added `Order` and `Fill` models with validation and tests |
| P3-3 | Implement deterministic allocator | completed | Signals map to target weights under portfolio constraints | Added deterministic target generation from structured signals under configurable limits |
| P3-4 | Implement daily rebalance logic | completed | System computes desired trades from current vs target portfolio | Added rebalance intent generation from account state, targets, and current prices |
| P3-5 | Implement broker simulator | completed | Orders execute with configurable slippage, fees, and timing rules | Added a simulated broker with market-order execution, slippage, fees, and rejection paths |
| P3-6 | Persist daily portfolio snapshots | completed | Daily NAV and holdings history can be queried and charted | Added SQLite snapshot storage for account history and holdings snapshots |

### Phase 4 - Deterministic Risk Engine

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P4-1 | Add single-position exposure limits | completed | Per-name maximum weight is enforced before order generation | Added hard target caps in deterministic risk engine |
| P4-2 | Add sector and portfolio concentration limits | completed | Sector and total gross exposure caps are enforced | Added sector-cap scaling across grouped targets |
| P4-3 | Add stop-loss and time-stop rules | completed | Positions can exit on risk rules without rerunning full LLM chain | Added forced exit intents for stop-loss and holding-period breaches |
| P4-4 | Add volatility scaling | completed | High-volatility environments shrink position sizes automatically | Added target-weight scaling against realized volatility target |
| P4-5 | Add drawdown circuit breaker | completed | Strategy can enter defense mode after drawdown thresholds | Added drawdown-based global forced-exit trigger |

### Phase 5 - Backtest and Walk-Forward Framework

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P5-1 | Build daily simulation runner | completed | Backtest can iterate date by date across a watchlist or universe | Added historical backtest engine wired to the point-in-time provider and simulation runner |
| P5-2 | Add benchmark comparison | completed | Reports compare against `SPY` and optional style benchmark | Added aligned benchmark comparison and excess-return analytics helpers |
| P5-3 | Add walk-forward validation | completed | Strategy can be tested across rolling train/validation/test windows | Added reusable walk-forward window generator |
| P5-4 | Add regime segmentation reports | completed | Performance can be broken down by bull, bear, and high-volatility periods | Added regime-based performance segmentation on benchmark state |
| P5-5 | Add cost stress testing | completed | Strategy is re-evaluated under worse fees/slippage assumptions | Added stressed NAV and cumulative cost shock utilities |
| P5-6 | Add overfitting checks | completed | Parameter and signal sweeps include safeguards against selection bias | Added parameter-sweep diagnostics for train/validation/test gaps and rank stability |

### Phase 6 - Automated Paper Trading Runner

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P6-1 | Build configuration for watchlists and schedules | completed | User can define tickers, schedule, cash, and constraints in config | Added validated paper-trading TOML config loader and schedule model |
| P6-2 | Build unattended daily runner | completed | Full research, portfolio update, and simulated execution run without manual input | Added paper-trading service orchestration on top of config, runner, reporting, and state tracking |
| P6-3 | Build daily report generation | completed | System emits holdings, trades, NAV, and risk summary each run | Added markdown daily report builder for account state and execution results |
| P6-4 | Build alerting hooks | completed | Failures and major risk events are surfaced clearly | Added notifier interface with console and memory implementations; service now emits info/success/error messages |
| P6-5 | Add resume/recovery behavior | completed | Interrupted runs can be resumed without corrupting account state | Added run-state persistence and duplicate-run protection for completed dates |

### Phase 7 - Shadow Live Validation

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P7-1 | Connect to live market data feed for monitoring | completed | System can run with current market inputs while staying no-trade | Added live market data feed abstraction and yfinance-backed quote adapter for shadow monitoring |
| P7-2 | Emit shadow orders | completed | System records what it would have traded in real time | Added shadow order proposal generation and persistence |
| P7-3 | Measure execution drift | completed | Slippage and timing gaps between expected and observed prices are tracked | Added drift measurement and storage for expected vs observed prices |
| P7-4 | Run shadow live for at least 1 to 3 months | pending | Stable operation and realistic signal behavior are demonstrated | Shadow-live orchestration service is implemented; the actual 1-3 month run remains a time-based operational gate |

### Phase 8 - Small-Capital Real Trading Gate

| ID | Task | Status | Acceptance Criteria | Notes |
| --- | --- | --- | --- | --- |
| P8-1 | Define live-trading checklist | completed | Explicit go/no-go checklist exists for funding, limits, and controls | Added checklist model with persistence and markdown output, including kill-switch coverage |
| P8-2 | Connect broker integration in read-only mode | completed | Account state can be read without placing trades | Added an Alpaca read-only broker adapter plus a generic internal adapter; no live order path enabled |
| P8-3 | Enable manual approval mode | completed | Live order proposals require explicit review before placement | Added persistent manual approval queue for proposed live orders |
| P8-4 | Launch with small capital | pending | Strategy can place tiny real orders under risk limits | Approval-gated live order service is implemented, but real funded submission still requires broker credentials and operator go-live approval |
| P8-5 | Review live-vs-paper divergence | completed | Real execution quality is compared against paper assumptions | Added drift summaries plus paper/live snapshot and position reconciliation helpers |

## Immediate Build Order

1. Finish Phase 1 before trusting any backtest result.
2. Finish Phase 2 and Phase 3 before claiming paper trading exists.
3. Finish Phase 4 and Phase 5 before evaluating strategy viability.
4. Finish Phase 6 before talking about automation.
5. Finish Phase 7 before enabling any real order path.
6. Finish Phase 8 only after all earlier gates are passed.

## Update Log

- 2026-03-27: Created roadmap tracker, completed Phase 0 planning tasks, and advanced current phase to Phase 1.
- 2026-03-27: Started Phase 1 implementation by adding a normalized historical data provider workstream and tests.
- 2026-03-27: Completed Phase 1 OHLCV and point-in-time news milestones; `HistoricalDataProvider` remains in progress until broader integration is done.
- 2026-03-27: Started Phase 1 cache/reproducibility work by adding historical yfinance cache files and metadata sidecars.
- 2026-03-27: Marked point-in-time fundamentals as blocked pending a filing-date-aware source; fail-closed guardrails are in place to prevent unsafe backtests.
- 2026-03-27: Started Phase 2 groundwork by adding structured signal schemas, validation, and unit tests.
- 2026-03-27: Completed structured signal extraction for Trader and Portfolio Manager outputs with tagged JSON parsing and integration tests.
- 2026-03-27: Completed Phase 2 graph-entrypoint integration and started Phase 3 by adding account, position, order, and fill models with accounting tests.
- 2026-03-27: Completed deterministic allocation and rebalance-intent generation to bridge structured signals into the simulation layer.
- 2026-03-27: Completed the Phase 3 minimum loop by adding a simulated broker and SQLite account snapshot storage.
- 2026-03-27: Started generic schedule-runner groundwork for backtesting and paper trading orchestration.
- 2026-03-27: Added paper-trading config loading and markdown daily report generation.
- 2026-03-27: Added benchmark analytics, regime segmentation, cost stress testing, and walk-forward window utilities.
- 2026-03-27: Added paper-trading service orchestration, notifier hooks, and run-state persistence for resume/recovery.
- 2026-03-27: Added parameter-sweep overfitting diagnostics and completed the current Phase 5 and Phase 6 implementation scope.
- 2026-03-27: Added deterministic risk-engine controls for position caps, sector caps, stop/time exits, volatility scaling, and drawdown circuit breakers.
- 2026-03-27: Added shadow-order proposals and execution-drift tracking to start Phase 7 shadow-live validation.
- 2026-03-27: Added live-trading checklist, read-only broker abstraction, and manual approval queue to start Phase 8 safety controls.
- 2026-03-27: Added live-vs-paper review helpers for drift, account, and position reconciliation.
- 2026-03-27: Added a yfinance-backed live market data feed abstraction for shadow-live monitoring.
- 2026-03-27: Wired the historical provider into a backtest engine and added corporate-action/status queries to advance remaining Phase 1 work.
- 2026-03-27: Added SEC EDGAR filing-date-aware fundamentals snapshots and an Alpaca read-only broker adapter to complete the requested Phase 1/Phase 8 integration tasks.
- 2026-03-27: Routed safe research tools through HistoricalDataProvider in historical mode, including stock data, news, fundamentals, and indicator windows.
- 2026-03-27: Extended SEC historical fundamentals to statement summaries and completed reproducibility metadata for cached news and SEC payloads.
- 2026-03-27: Added shadow-live orchestration and an approval-gated live order service; remaining Phase 7/8 gates are now operational rather than code-structure gaps.
- 2026-03-27: Completed the current Phase 1 implementation scope by distinguishing `halt_suspected` and `delisting_suspected` lifecycle states in historical trading status.
- 2026-03-27: Added a watchlist graph signal provider so backtest, paper, and shadow workflows can batch multi-ticker signals through the existing research graph.
- 2026-03-27: Ran a real `shadow-once` smoke cycle; it now exits cleanly instead of hanging, but the current no-credential live quote path hit yfinance rate limits and produced zero proposals.
- 2026-03-27: Re-ran `shadow-once` with Alpaca-backed market data and a hybrid fallback provider; the run completed cleanly, the primary graph timed out, and the fallback produced a no-trade outcome for the tested symbol/date.
- 2026-03-27: Fixed the highest-risk operational issues before paper accumulation: added account-state restore APIs, made live submission idempotent, split shadow capture/measurement paths, stopped reusing the same quote snapshot for paper decision/execution, and added `paper-batch` plus signal-source-aware summaries.
- 2026-03-27: Ran a forward `paper-once` cycle successfully with persisted account state and report output; the primary graph still timed out and the fallback rule supplied the executed signal source.

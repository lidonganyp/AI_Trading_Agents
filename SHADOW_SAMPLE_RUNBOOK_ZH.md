# Shadow 样本积累 Runbook

最后更新：2026-03-29

## 目标

持续积累真实 `shadow drift` 样本，为 `live-readiness` 的 `shadow_drift` 门禁提供足够证据。

## 推荐日常流程

推荐优先使用总控脚本：

```bash
scripts/shadow_sample_daily.sh full "NVDA,MSFT,AMD,AVGO,AAPL,GOOGL,META,AMZN" ./shadow_runs/daily
```

它会依次执行：

- capture
- measure
- summary

如果你要拆开跑，也可以继续使用下面的单步命令。

## 安装定时任务

命令：

```bash
bash scripts/install_shadow_cron.sh
```

当前安装后的 cron 计划：

- `CRON_TZ=America/New_York`
- 工作日 `09:25` 运行 capture
- 工作日 `09:35` 运行 measure + summary
- 工作日 `09:45` 运行 `compare-live-paths` 回归篮子
- 工作日 `09:50` 运行 `go-live-pack`

日志位置：

- `results/automation_logs/shadow_capture.log`
- `results/automation_logs/shadow_measure.log`
- `results/automation_logs/compare_live_paths.log`
- `results/automation_logs/go_live_pack.log`

说明：

- `compare-live-paths` 默认读取 `scripts/ops_daily.env` 里的 `REGRESSION_TICKERS`
- 这样日常回归不会被全量 watchlist 拖慢

### 1. 开盘前捕获 proposals

命令：

```bash
python -m cli.main shadow-cycle \
  --tickers NVDA,MSFT,AMD,AVGO,AAPL,GOOGL,META,AMZN \
  --analysts market,news,fundamentals \
  --trade-date 2026-03-29 \
  --output-dir ./shadow_runs/daily \
  --no-fast \
  --signal-max-concurrency 8
```

作用：

- 运行研究图
- 记录 shadow proposals
- 写入 `shadow.db`
- 追加一条 `shadow_cycle_journal.jsonl`

也可以直接用脚本：

```bash
scripts/shadow_capture_daily.sh "NVDA,MSFT,AMD,AVGO,AAPL,GOOGL,META,AMZN" ./shadow_runs/daily
```

### 2. 开盘后一段时间测量 drift

命令：

```bash
python -m cli.main shadow-cycle \
  --output-dir ./shadow_runs/daily \
  --trade-date 2026-03-29 \
  --generated-at 2026-03-29T09:00:00Z \
  --measured-at 2026-03-29T09:31:00Z
```

也可以直接用脚本：

```bash
scripts/shadow_measure_daily.sh ./shadow_runs/daily 2026-03-29T09:00:00Z
```

### 3. 定期汇总 shadow 样本

命令：

```bash
python -m cli.main shadow-summary \
  --shadow-db-path ./shadow_runs/daily/shadow.db \
  --output-path ./shadow_runs/daily/shadow_summary.json
```

## 关键产物

- `shadow.db`
- `shadow_cycle_result.json`
- `shadow_capture_result.json`
- `shadow_measure_result.json`
- `shadow_cycle_journal.jsonl`
- `shadow_summary.json`

## live-smoke 提交失败后的人工恢复

如果 `live-smoke` 进入 `submission_failed`，不要直接重跑整轮 live 提交。

推荐先检查：

- `live_smoke_result.json`
- `approval/queue.json`
- broker 侧真实订单回执

### 场景 1：确认 broker 侧其实已经成功下单

命令：

```bash
scripts/live_approval_confirm_failed.sh ./live_runs/latest/live_smoke_result.json
```

作用：

- 把 `submission_failed` 人工确认成 `submitted`
- 保留原 `submission_records` 和 `last_error` 作为审计痕迹
- 阻止后续误重放

### 场景 2：只重试剩余未提交订单

命令：

```bash
scripts/live_approval_reopen_failed.sh ./live_runs/latest/live_smoke_result.json AAPL,MSFT
```

作用：

- 把失败请求重新置回 `approved`
- 只保留指定 ticker 的剩余订单
- 避免已成交订单被重复提交

说明：

- 如果不传 ticker 列表，会保留原请求中的全部订单重新开放
- 只有在 broker 侧确认未成交时，才应该做 reopen

## 推荐自动化

- 每个交易日开盘前运行一次 capture
- 每个交易日开盘后固定时间运行一次 measure
- 每周或每天收盘后运行一次 summary

## 进入 readiness 的条件

- `shadow_summary.json` 中有足够多 drift 样本
- 平均 adverse drift 在上线阈值内
- 结果可以被 `go-live-pack` 引用

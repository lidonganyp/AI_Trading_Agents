# 低频商用品运行手册

## 定位

本仓库当前应被视为低频、小资金、强人工监管的交易产品底座，不适用于自主高频交易。

产品目标：
- 日频/低频信号研究与执行
- 小资金 go-live
- 人工审批后再提交真实订单
- 每日固定产物：shadow、回归、go-live 包、ops-status、dashboard

非目标：
- 高频交易
- 无人值守自动真钱下单
- 在当前架构上追求 HFT alpha

## 固定入口

- 策略档：`./profiles/low_freq_commercial_core5_v1.json`
- 环境模板：`./scripts/ops_low_freq_commercial.env.example`
- 学习通道初始化：`./scripts/init_low_freq_product_learning_lane.sh`
- 产品控制文件：`./scripts/ops_low_freq_product_controls.json`
- kill-switch 自检：`./scripts/test_low_freq_product_kill_switch.sh`
- checklist 同步：`./scripts/sync_low_freq_product_checklist.sh`
- 学习回填：`./scripts/bootstrap_low_freq_product_learning.sh`
- shadow 历史导入：`./scripts/seed_low_freq_product_shadow_history.sh`
- 日常刷新：`./scripts/low_freq_product_refresh.sh`
- 定时安装：`./scripts/install_low_freq_product_cron.sh`

## 首次落地

1. 复制环境模板：
   `cp ./scripts/ops_low_freq_commercial.env.example ./scripts/ops_low_freq_commercial.env`
2. 初始化产品独立学习通道：
   `./scripts/init_low_freq_product_learning_lane.sh`
3. 校验路径、API key、账户配置。
4. 如需调整上线控制项，修改 `./scripts/ops_low_freq_product_controls.json`。
5. 先执行 kill-switch 自检并同步 checklist：
   `OPS_ENV_PATH=./scripts/ops_low_freq_commercial.env ./scripts/test_low_freq_product_kill_switch.sh`
   `OPS_ENV_PATH=./scripts/ops_low_freq_commercial.env ./scripts/sync_low_freq_product_checklist.sh`
6. 再人工跑一轮产品 shadow：
   `OPS_ENV_PATH=./scripts/ops_low_freq_commercial.env ./scripts/shadow_capture_cron.sh`
   `OPS_ENV_PATH=./scripts/ops_low_freq_commercial.env ./scripts/shadow_measure_cron.sh`
7. 再刷新产品产物：
   `OPS_ENV_PATH=./scripts/ops_low_freq_commercial.env ./scripts/low_freq_product_refresh.sh`
8. 确认产物生成在以下隔离目录：
   - `./shadow_runs/low_freq_product_daily`
   - `./mode_compare/low_freq_product_daily`
   - `./go_live_packages/low_freq_product_daily`
   - `./live_runs/low_freq_product_daily`
   - `./results/dashboard/low_freq_product_daily`
9. 再安装 cron：
   `./scripts/install_low_freq_product_cron.sh ./scripts/ops_low_freq_commercial.env`

## 每日运维节奏

1. 09:25 ET 后生成 shadow capture。
2. 09:35 ET 后完成 shadow measure。
3. 09:45 ET 后完成 live path regression。
4. 09:50 ET 后生成 go-live package 和 ops-status。
5. 09:55 ET 后刷新产品 dashboard。
6. 如需预演下单，执行 `live-smoke`，只在人工审批后继续。
7. 如需变更审批状态，使用：
   - `./scripts/live_approval_approve.sh`
   - `./scripts/live_approval_reject.sh`
   - `./scripts/live_smoke_sync_approval.sh`

## 上线门槛

必须同时满足：
- `ops-status` 没有高优先级 blocker
- `go_live_package.json` 为 `eligible_for_small_capital_go_live`
- `live_readiness_report.json` 通过
- `live_path_regression.json` 无错误，方向一致性达标
- `live_smoke_result.json` 仅作为预演或审批产物，不自动提交真实订单

## 产品边界

继续演进时优先做：
- 稳定性
- 监控与审计
- 配置冻结
- 低频 alpha 验证
- operator UX

不要在当前仓库优先做：
- HFT
- 自主无监管实盘
- 为了追求速度牺牲可审计性

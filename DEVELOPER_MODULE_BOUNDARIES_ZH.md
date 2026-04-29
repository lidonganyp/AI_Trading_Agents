# TradingAgents 开发模块边界说明

版本: 2026-04-08
状态: 当前代码实现对应说明
适用范围: `cli/paper_ops.py` 重构后的平台层、报告层、批量评估层

## 1. 文档目的

本文档用于约束后续开发时“新逻辑应该放到哪里”，避免已经拆出的平台层逻辑再次回流到 `cli/paper_ops.py`。

当前原则:

- `cli/paper_ops.py` 只保留 orchestration glue、CLI 兼容 wrapper、少量仓库内回调拼装
- 可复用平台逻辑优先进入 `tradingagents/platform`
- 可复用报告 payload / 页面 payload 优先进入 `tradingagents/reporting`
- 纯数据结构优先进入独立 types 模块

## 2. 当前模块分工

### 2.1 `tradingagents/platform/runtime_types.py`

放这里的内容:

- 运行时 bundle / aggregation state / planning result 的 dataclass

典型对象:

- `PaperRuntimeBundle`
- `CurrentDateRuntimeBundle`
- `CurrentDateSignalPlanBundle`
- `LiveExecutionBundle`
- `PaperBatchAggregationState`
- `LearningBootstrapAggregationState`

不应放这里的内容:

- 业务逻辑
- 报告拼装
- CLI 输出

### 2.2 `tradingagents/platform/runtime_planning.py`

放这里的内容:

- signal enrichment
- allocation planning
- risk planning
- 可通过 callback 注入的通用 orchestration

典型函数:

- `build_signal_enrichment_bundle`
- `build_allocation_plan`
- `build_risk_plan`

不应放这里的内容:

- Alpaca / approval queue 具体执行
- HTML / JSON 报告拼装

### 2.3 `tradingagents/platform/batch_aggregation.py`

放这里的内容:

- 批量回测 / bootstrap 的 run 收集
- batch summary 聚合
- learning bootstrap summary 聚合

典型函数:

- `record_paper_batch_result`
- `build_paper_batch_summary`
- `record_learning_bootstrap_run`
- `build_learning_bootstrap_summary`

### 2.4 `tradingagents/platform/live_execution.py`

放这里的内容:

- 审批提交
- live/noop 提交适配
- watchlist/reconciliation/operator artifact 组装

典型函数:

- `serialize_live_submission_result`
- `execute_live_smoke_flow`

### 2.5 `tradingagents/platform/runtime_env.py`

放这里的内容:

- runtime env 探针
- gateway auth 探针
- runtime graph config 生成
- readiness / smoke 探针

典型函数:

- `build_runtime_graph_config_impl`
- `validate_runtime_gateway_auth_impl`
- `inspect_runtime_readiness_impl`
- `run_runtime_smoke_check_impl`

### 2.6 `tradingagents/platform/runtime_contracts.py`

放这里的内容:

- runtime contract payload
- gateway registry 构建

典型函数:

- `build_runtime_contract_payload`
- `build_paper_gateway_registry`
- `build_shadow_gateway_registry`
- `build_live_gateway_registry`

### 2.7 `tradingagents/reporting/evaluation_payloads.py`

放这里的内容:

- 研究评估 / optimizer / promotion gate 的 JSON payload builder

典型函数:

- `build_learning_comparison_report_payload`
- `build_learning_promotion_gate_result`
- `build_optimizer_window_payload`
- `build_auto_optimizer_report_payload`

## 3. `cli/paper_ops.py` 当前允许保留的内容

当前允许继续保留在 `cli/paper_ops.py` 的内容:

- CLI 兼容入口
- 仓库特定 callback 注入
- 与现有测试 patch 点强绑定的 wrapper
- 少量尚未迁移的 orchestrator glue

不应继续新增到 `cli/paper_ops.py` 的内容:

- 新的 dataclass bundle
- 新的 batch summary builder
- 新的 runtime env/readiness 逻辑
- 新的 live execution 报告拼装
- 新的 optimizer window payload 拼装

## 4. 后续新增逻辑落点规则

新增逻辑时按以下顺序判断:

1. 是否是纯数据结构
是: 放 `runtime_types.py`

2. 是否是可复用的 planning / execution / aggregation 逻辑
是: 放 `tradingagents/platform/*`

3. 是否是纯报告 payload / dashboard payload
是: 放 `tradingagents/reporting/*`

4. 是否只是为了兼容 CLI 参数和现有 patch 点的薄封装
是: 可留在 `cli/paper_ops.py`

## 5. 测试边界规则

当前要求:

- 新增 `tradingagents/platform/*` 共用逻辑时，优先补模块级测试，而不是只通过 `cli/paper_ops.py` 间接覆盖
- 新增 `tradingagents/reporting/*` payload builder 时，优先补 payload 结构测试
- 若某个 wrapper 只为了兼容现有 patch 点保留，则至少要有一个直接测试对应的新模块实现

不推荐:

- 继续只在 `cli/paper_ops.py` 上堆 patch 风格测试而不覆盖新模块
- 让平台层公共 API 只靠 CLI 入口回归间接验证

## 6. 当前重构状态结论

当前已经从“单文件堆逻辑”进入“平台层分模块”阶段，但还没有完全结束。

当前结论:

- 文档和代码已支持继续按模块边界演进
- 后续新增共用逻辑不应再直接写入 `cli/paper_ops.py`
- 下一阶段重点应转向减少 wrapper 数量和清理遗留 glue

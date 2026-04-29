# TradingAgents 平台重构迁移完成清单

版本: 2026-04-08
状态: 当前阶段完成清单
适用范围: `cli/paper_ops.py` 平台层拆分后的维护与后续开发

## 1. 当前已完成迁移

### 1.1 平台层模块

已拆出的模块:

- `tradingagents/platform/runtime_types.py`
- `tradingagents/platform/runtime_planning.py`
- `tradingagents/platform/batch_aggregation.py`
- `tradingagents/platform/live_execution.py`
- `tradingagents/platform/runtime_env.py`
- `tradingagents/platform/runtime_contracts.py`

### 1.2 报告层模块

已拆出的模块:

- `tradingagents/reporting/evaluation_payloads.py`

### 1.3 已迁出的逻辑类别

已迁出 `cli/paper_ops.py` 的逻辑:

- runtime contract payload
- gateway registry builder
- runtime env / readiness / smoke 探针实现
- signal enrichment / allocation / risk planning 主体逻辑
- live submit / approval / operator artifacts 主体逻辑
- paper batch / learning bootstrap aggregation 主体逻辑
- learning effect / model comparison / promotion gate / optimizer 的 payload builder

## 2. 当前仍保留在 `cli/paper_ops.py` 的内容

当前仍保留的内容属于以下几类:

- CLI 兼容入口
- 仓库内部 callback 注入
- 少量为了兼容现有测试 patch 点的 wrapper
- 与仓库其他未拆分逻辑紧耦合的 orchestration glue

当前结论:

- `cli/paper_ops.py` 仍然较大，但已不再承载多数共用平台逻辑的真实实现
- 新增共用逻辑不应再直接写入 `cli/paper_ops.py`

## 3. 当前建议保留的 wrapper

以下 wrapper 当前建议保留:

- 需要把本地 callback 传入 `platform/*` 模块的 wrapper
- 仍被现有 `tests/*` patch/monkeypatch 直接依赖的 wrapper
- 需要保持 CLI 导入路径稳定的兼容入口

当前典型保留原因:

- `runtime_env` 相关 wrapper:
  需要保持 `tests/test_paper_ops_auth.py` 的 patch 点稳定
- `planning` / `batch aggregation` / `live execution` 相关 wrapper:
  需要把仓库内已有 helper、callback、factory 注入到平台模块
- `CLI` 直接调用的入口:
  需要保持 `cli.main` 导入路径不变

以下 wrapper 后续可以继续评估删除:

- 仅做一层转发且未被测试 patch 依赖的 wrapper
- 已有等价 `tradingagents.platform` 公开 API 的内部私有 helper

## 4. 新增逻辑落点清单

新增逻辑前先判断:

1. 是不是 dataclass / state bundle
是: 放 `runtime_types.py`

2. 是不是 signal / allocation / risk planning
是: 放 `runtime_planning.py`

3. 是不是 batch run 收集或 summary 聚合
是: 放 `batch_aggregation.py`

4. 是不是 live approval / submission / operator artifact
是: 放 `live_execution.py`

5. 是不是 env / readiness / smoke / graph config
是: 放 `runtime_env.py`

6. 是不是 runtime contract / gateway registry
是: 放 `runtime_contracts.py`

7. 是不是评估类 JSON payload builder
是: 放 `reporting/evaluation_payloads.py`

## 5. 测试完成清单

当前已经补齐或加强的测试类型:

- 平台公共 API 导出测试
- 平台 contract / runtime env 模块级测试
- paper / shadow / live_smoke 高层兼容回归
- learning bootstrap / effect / model comparison / optimizer / promotion gate 高层兼容回归

后续新增平台逻辑时要求:

- 优先给 `tradingagents/platform/*` 补模块级测试
- 不允许只依赖 `cli/paper_ops.py` 间接覆盖

## 6. 当前遗留问题

当前已知遗留项:

- `cli/paper_ops.py` 仍保留部分兼容 wrapper
- 仍缺一份面向运维/研究人员的“新平台层调用图”

已处理项:

- 仓库内主要 SQLite 连接已切到显式关闭，`ResourceWarning` 主问题已修复

## 7. 下一阶段建议

下一阶段不建议继续大规模拆结构，优先做：

1. 审核并删除少量已无必要的 wrapper
2. 补一份更短的开发者迁移完成公告或 README 章节
3. 补一份面向运维/研究人员的平台调用图
4. 若后续新增平台逻辑，强制按模块边界落地，不再回流到 `cli/paper_ops.py`

# 上线前清单

最后更新：2026-03-29
适用范围：TradingAgents 从当前本地研发状态推进到“小资金真实上线”

## 1. 目标定义

本清单分两个目标：

1. 可小资金真实上线
2. 能积累足够证据判断是否具备长期正收益潜力

当前系统的主要问题已经不再是“能不能跑”，而是：

- 是否通过客观门禁，具备上线资格
- 是否经过足够长周期验证，具备长期收益证据

## 2. 当前状态判断

### 2.1 已基本完成

- current-date `full` 路径时延已压到秒级
- `paper` / `shadow` / `live-smoke` / 审批队列已打通
- Alpaca 只读账户、行情、审批式提交链已验证
- 多 ticker watchlist 的 current-date 处理已可运行
- `full vs direct` 历史一致性已有回归能力

### 2.2 尚未完成

- 缺少足够长的连续 `paper + shadow` 验证样本
- `live-readiness` 仍需作为真正的 go/no-go 门禁
- 缺少实盘后对账、异常恢复、告警和运营流程闭环
- 尚无足够 out-of-sample 证据证明长期大概率正收益

## 3. 小资金真实上线门禁

以下项目全部满足，才允许进入小资金真实上线：

### 3.1 客观验证门禁

- 连续完成足够天数的 `paper` / `shadow` 验证
- `total_return` 不为负
- `Sharpe` 达到最低阈值
- `max_drawdown` 不超过上线阈值
- `fallback_ratio` 不超过阈值
- `shadow_drift` 在容忍范围内

说明：

- 这些门禁应由 `live-readiness` 客观生成，不依赖主观口头判断
- `live-smoke` / `live-submit` 应支持读取 readiness JSON 报告并阻断不合格提交

### 3.2 运营与控制门禁

- 风险限额已明确并写入配置
- kill switch 已验证
- 手工审批模式默认开启
- 初始实盘资金上限已明确
- 订单重复保护、失败重试、异常状态处理已验证
- `submission_failed -> submitted/approved` 的人工恢复流程已演练
- 恢复操作已固化为脚本，不依赖值班时手写命令
- 实盘后持仓/订单/账户对账链条可用

### 3.3 结果交付门禁

- watchlist 运行结果有结构化摘要
- 摘要可直接供运营、审批、下游脚本消费
- 每轮运行能定位最慢 ticker、错误 ticker、无动作 ticker、可执行 ticker

## 4. 长期正收益验证门禁

以下项目未满足前，不应宣称“长期大概率正收益”：

- 足够长的 walk-forward / out-of-sample 验证
- 跨牛市、熊市、震荡、事件冲击的稳定性验证
- 对 `SPY` / `QQQ` / 简单规则策略的基准对比
- 成本、滑点、成交偏差后的收益仍为正
- 多 watchlist、不同并发、不同供应商条件下结果稳定
- 实盘或准实盘长期样本证明收益不是偶然

## 5. 代码完善优先级

### P0：上线门禁硬化

- `live-readiness` 支持输出 JSON 报告
- `live-smoke` / 后续 live 提交流程支持读取 readiness 报告并阻断不合格提交
- checklist 的 `paper_validation` / `shadow_validation` 与 readiness 结果对齐

### P1：运营摘要与交付

- watchlist 结果输出 `json/csv`
- 运行结果包含评级分布、可执行标的、无动作标的、最慢标的
- 运行结果可直接给审批或调度脚本消费

### P2：批量吞吐量

- watchlist 多 ticker 并发参数可配置
- 跨日期 signal pipeline 可配置
- snapshot 预热摘要进入 batch summary
- 继续压多 ticker cold-start 的外部请求成本

### P3：实盘闭环

- broker 回执、账户状态、订单状态、持仓状态统一落盘
- `live_approval_confirm_failed.sh` / `live_approval_reopen_failed.sh` 纳入值班手册
- 实盘后对账报告自动生成
- 异常订单、异常账户状态、数据异常触发告警

### P4：长期收益验证

- 增加更长周期样本验证
- 增加更明确的基准对比报告
- 增加收益来源拆解和稳定性分析

## 6. 当前推荐推进顺序

1. 先完成 P0，让上线门禁变成硬约束
2. 再完成 P1，让 watchlist 结果可直接运营使用
3. 继续完成 P2，提升多 ticker / 多日期吞吐量
4. 再推进 P3，补全实盘运营闭环
5. 最后用 P4 累积长期收益证据

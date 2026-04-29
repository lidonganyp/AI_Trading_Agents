# TradingAgents 商用正收益改造 Backlog

版本: 2026-04-18
状态: 新增执行文档
适用范围: 当前仓库从“低频、小资金、强人工监管的交易产品底座”推进到“可商用、可核算、可验证”的下一阶段

## 1. 文档目的

本文档不重复描述当前仓库已经有什么能力。
本文档只回答一个问题：

- 围绕“商用 + 正收益”这个目标，当前仓库下一步应该优先做什么

这里的“正收益”分两层：

1. 策略层面:
   - after-cost 为正
   - 相对基准有超额收益
   - 风险调整后收益可复现
2. 商业层面:
   - 客户愿意持续付费
   - 单位经济为正
   - 运维成本和模型成本可控

## 2. 当前状态结论

基于当前仓库内现有文档、门禁报告、dashboard 产物和 profile 演进，当前状态可概括为：

- 系统工程闭环已经基本成立
- 默认基线更接近“谨慎不过度亏损”，而不是“稳定放大利润”
- 当前最主要瓶颈不是“缺少基础设施”，而是“缺少足够宽且可重复的 alpha 供给”
- 当前仓库更像内部研究/交易基础设施，不是已经完成商用品包装的 SaaS 或投研平台

当前必须正视的现实：

- 默认工作基线仍以低暴露和少犯错为主
- 外部候选中被证明能稳定闭环的名字仍然很少
- 最近 live smoke 仍可能出现全 `HOLD`、零订单
- learning lane 还有“labeled sample 不足”的问题
- 现有 PnL 门禁还没有把完整 LLM / 数据 / 运维成本纳入利润核算
- 仓库是 Apache 2.0 开源框架，真正可收费的护城河不能只依赖源码

## 3. 目标重新定义

### 3.1 未来 90 天核心目标

90 天内不追求“大规模真实资金自动化”，只追求：

- 形成 1 个可解释、可回放、可审计的主交易主线
- 让主交易主线通过更长周期 sample-out + shadow-live 验证
- 建立完整单位经济报表
- 建立可卖的 B2B 产品雏形

### 3.2 北极星指标

策略北极星指标:

- `after_cost_total_return > 0`
- `after_cost_excess_return > 0`
- `Sharpe > 1.2`
- `max_drawdown < 10%`
- `fallback_ratio < 10%`
- `avg_gross_exposure_ratio` 进入 `10% ~ 25%` 的可部署区间
- 最近 30 天 deployable signals 的 `win_rate >= 48%`
- 最近 30 天 deployable signals 的 `avg_after_cost_directional_return > 0`

商业北极星指标:

- 每轮运行输出 `LLM + 数据 + 执行 + 运维` 成本估算
- 单客户毛利可核算
- 单轮 operator 处理时长可量化
- 默认交付形态可以被客户直接消费，而不是只能由仓库维护者解释

## 4. 优先级总原则

推进顺序固定如下：

1. 先补真实利润核算，再讨论“正收益”
2. 先补可重复 alpha，再讨论“扩大暴露”
3. 先补样本和学习闭环，再讨论“自动放权”
4. 先补 B2B 产品壳，再讨论“规模化商用”

以下事情当前不应优先：

- HFT
- 无人值守真钱自主下单
- 为了提高交易频率而放松风控
- 在没有单位经济核算前继续堆 agent 数量

## 5. 分阶段 Backlog

### P0：真实利润核算与单位经济透明化

优先级: `最高`
目标: 让当前所有“收益”表述变成“可核算的净收益”

需要做的事:

- 把现有 token 统计扩展为按 provider/model 估算 `llm_cost_usd`
- 为市场数据、新闻、基本面供应商增加 `data_cost_usd` 占位和配置
- 在 `paper_batch` / `shadow` / `live_smoke` / `dashboard` 产物中输出：
  - `gross_pnl`
  - `execution_cost_usd`
  - `llm_cost_usd`
  - `data_cost_usd`
  - `operator_cost_usd`
  - `net_strategy_pnl`
  - `net_business_pnl`
- 在 readiness / go-live 中新增“不允许净业务利润口径长期显著为负”的提示项
- 对当前不同 profile 生成统一单位经济对比报表

建议落点:

- `cli/stats_handler.py`
- `tradingagents/platform/runtime_contracts.py`
- `tradingagents/platform/batch_aggregation.py`
- `tradingagents/reporting/user_dashboard.py`
- `cli/paper_ops.py`
- `tests/test_runtime_settings.py`
- `tests/test_user_dashboard.py`

完成标准:

- 任意一次 `paper_batch` 都能输出完整成本拆解
- dashboard 能看到策略利润和业务利润两条口径
- profile 比较时不再只按 `after_cost_total_return` 排序

### P1：alpha 供给扩展与信号校准

优先级: `最高`
目标: 让系统不再主要依赖“减少错误交易”，而是能稳定找到少量高质量可部署机会

需要做的事:

- 将当前信号按以下维度分桶统计：
  - `ticker`
  - `source`
  - `regime`
  - `direction`
  - `holding_horizon`
  - `entry_pattern`
- 新增校准报告，比较：
  - `expected_return` vs `forward_return`
  - `confidence` vs `win_rate`
  - `directional_edge` vs `after_cost_return`
- 对表现持续为负的桶增加降权/封禁逻辑
- 对表现持续为正的桶，允许更高 target weight 或更低进入阈值
- 继续扩展 adaptive universe，但不以“候选评分高”作为放量依据，而以“候选完成 entry -> position -> exit 闭环的真实质量”作为依据
- 将 `external candidate` 从“单名字特例治理”升级到“来源和 setup 级别治理”

建议落点:

- `tradingagents/portfolio/allocator.py`
- `tradingagents/optimizer.py`
- `tradingagents/learning.py`
- `tradingagents/reporting/`
- `tradingagents/signals/`
- `profiles/low_freq_commercial_*.json`
- `results/autonomy/*`
- `tests/test_strategy_optimizer.py`
- `tests/test_allocator.py`
- `tests/test_learning.py`
- `tests/test_false_breakout_report.py`

完成标准:

- 每个 deployable signal 都能归类到明确 bucket
- 能输出最近 30/60 天各 bucket 的正负贡献
- 当前 champion profile 不再依赖人工口头解释“为什么这次可以放量”

### P2：labeling 与 learning 闭环补齐

优先级: `高`
目标: 让 learning lane 变成真实反馈系统，而不是仅有离线 model 文件

需要做的事:

- 自动把 `paper` / `shadow` / `live` 的已结束持仓写回 experience store
- 明确 pending experience 的关闭条件、标签写入时机和失败恢复机制
- 区分：
  - 所有信号样本
  - 可部署信号样本
  - 实际执行样本
- 所有在线 learning 指标默认基于“可部署/已执行样本”展示
- 当最近 30 天 deployable signals 的 `win_rate` 或 `avg_after_cost_directional_return` 为负时，触发 profile 降级或 risk scale 降级
- 把 false breakout / expectancy decay / regime failure 做成自动化告警

建议落点:

- `tradingagents/learning.py`
- `tradingagents/storage/`
- `tradingagents/reporting/`
- `live_runs/*`
- `paper_runs/*`
- `tests/test_learning_bootstrap.py`
- `tests/test_goal_gap_report.py`
- `tests/test_daily_report.py`

完成标准:

- live artifact 不再频繁出现 `insufficient_labeled_samples`
- `experience.db` 中 labeled experience 持续增长
- online metrics 能真实反映近期可部署效果

### P3：更长周期验证和更严格 promotion gate

优先级: `高`
目标: 让“可上线”与“可宣称具备正收益潜力”彻底分离

需要做的事:

- 增加 `60 / 120 / 250` 交易日滚动验证视图
- 增加跨 regime 汇总：
  - bull
  - bear
  - high_volatility
  - sideways
- 将 promotion gate 从单一短窗口扩展为多窗口聚合
- 对 champion/challenger 引入稳定性分，而不是只看单次 aggregate score
- 完成 `1-3` 个月连续 shadow-live 运营门禁
- 在 go-live summary 中明确区分：
  - `eligible_for_small_capital_go_live`
  - `eligible_for_commercial_distribution`
  - `eligible_to_claim_long_term_positive_return_potential`

建议落点:

- `tradingagents/optimizer.py`
- `tradingagents/backtest/`
- `tradingagents/experiments/`
- `go_live_packages/*`
- `mode_compare/*`
- `tests/test_walk_forward.py`
- `tests/test_overfitting.py`
- `tests/test_live_readiness.py`

完成标准:

- 新 champion profile 至少通过多窗口聚合门禁
- shadow-live 连续运行达到路线图里的时间门槛
- 文档和产物中不再混用“可上线”和“可商用推广”

### P4：把内部工具变成可卖产品

优先级: `高`
目标: 从“仓库维护者可用”变成“客户可直接用”

需要做的事:

- 明确第一商业形态，建议优先：
  - `B2B 研究/决策支持平台`
  - 不优先做“全自动投顾承诺收益产品”
- 补产品层能力：
  - 账号体系
  - 组织 / 多租户
  - RBAC
  - 审计日志
  - API key / provider 配置隔离
  - 客户级 profile / watchlist / artifact 隔离
  - 账单与配额
- 提供可交付界面：
  - 客户 dashboard
  - 策略日报
  - watchlist 建议
  - 风险摘要
  - 审批历史
- 把关键运行入口沉淀成 API 或服务化接口，而不只是一组 CLI 命令

建议落点:

- 新增独立产品层服务目录或单独仓库
- 当前仓库保留策略引擎、研究链路、回测与运行时底座
- `tradingagents/reporting/` 继续承担 payload 组装，但不建议把完整 SaaS 继续堆在 `cli/`

完成标准:

- 非仓库开发者可登录、查看、筛选和导出结果
- 一个客户与另一个客户的配置、结果、成本、审批完全隔离
- 可以按客户维度计算收入、成本和毛利

### P5：护城河建设

优先级: `中高`
目标: 避免“开源框架 + 一层 UI”被快速替代

需要做的事:

- 积累专有标签与执行反馈数据
- 积累 bucket 级真实表现统计
- 沉淀 operator workflow、异常恢复 SOP 和调度经验
- 做 profile 治理、审批治理、候选治理的专有资产
- 用结果数据而不是模型名称做主要竞争壁垒

完成标准:

- 新客户即使拿到开源框架，也无法快速复制你的真实部署效果
- 主要价值来自数据闭环与运营闭环，而不是 prompt 拼接

## 6. 推荐第一阶段冲刺

建议先开一个最小 2 周冲刺，只做下面三件事：

1. `P0-1`：补齐单位经济报表
2. `P1-1`：新增 deployable signal bucket 校准报告
3. `P2-1`：把 pending experience 自动闭环并恢复 labeled sample 增长

这三个任务完成前，不建议继续做：

- 新 agent 角色
- 更激进的放量参数
- 更复杂的外部候选扩展
- 新的前端包装

## 7. 建议新增的硬门禁

新增门禁建议:

- 最近 30 天 deployable signal `sample_count < 20` 时，不允许宣称 learning 有效
- 最近 30 天 deployable signal `avg_after_cost_directional_return <= 0` 时，禁止提高暴露
- `net_business_pnl < 0` 时，不允许把 profile 标为“可商用扩张”
- `fallback_ratio > 10%` 时，不允许把 profile 作为默认 champion
- 未完成 `1-3` 个月 shadow-live 时，不允许去掉人工审批

## 8. 当前推荐推进顺序

1. 先把 `P0` 做完，让收益口径真实可信
2. 再做 `P1` 和 `P2`，把 alpha 和 learning 闭环做实
3. 再做 `P3`，把“可上线”和“可证明正收益潜力”分开
4. 最后做 `P4` 和 `P5`，完成真正的商用包装和护城河建设

## 9. 一句话结论

当前仓库下一步最该补的不是更多 agent，也不是更复杂的执行通道。
最该补的是：

- 真实利润核算
- 可重复 alpha 供给
- learning 样本闭环
- 客户可直接消费的产品层

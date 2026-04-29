# TradingAgents 当前需求文档

版本: 2026-04-07
状态: 当前实现对齐文档，已补充 `v8` 默认工作基线、外部候选治理约束与平台层 runtime contract
适用范围: 本仓库现有代码、CLI、自动化研究/仿真/影子运行/上线门禁能力

本次文档处理结论: `更新，不重构`

原因:

- 当前文档的章节结构仍然覆盖系统目标、能力边界、CLI、环境、验收和限制
- 本轮项目变化主要是默认基线、外部候选治理、风险误伤修复、归因口径修复与运维默认入口更新
- 这些变化属于“当前实现细化”和“默认工作方式收口”，适合增量更新，不需要整体重写

## 1. 文档目的

本文档用于描述 TradingAgents 当前版本已经实现的系统目标、功能边界、运行方式、外部依赖、非功能要求和交付约束。

本文档不是未来愿景文档，也不是空白 PRD。
它只基于当前仓库已经开发完成并可被验证的功能编写，目的是：

- 统一当前系统范围认知
- 为后续自动化、实验、交接和扩展提供基线
- 明确哪些能力已经上线，哪些能力仍属于限制或后续事项

## 2. 系统目标

TradingAgents 当前系统的目标是构建一个可运行、可验证、可回测、可纸面运行、可影子运行、可做上线门禁评估的多智能体交易研究与决策框架。

系统当前重点不是直接做真实资金全自动交易，而是完成以下闭环：

- 多智能体研究与讨论
- 结构化交易信号生成
- 组合分配、风险调整与模拟执行
- 历史回放、纸面交易、影子实盘验证
- live smoke、审批队列、对账、上线门禁与运维摘要
- 外部依赖可诊断、可替换、可降级

### 2.1 当前默认工作基线

当前仓库已经形成一个明确的默认工作基线：

- 默认策略 profile:
  - `./results/strategy_profiles/pm_context_v8_working_baseline.json`
- 默认运维入口:
  - `scripts/ops_daily.env` 中默认指向该 profile
  - `go-live` 打包链默认跟随最新 `batch_summary.json`
- 当前 dashboard 默认展示基线回测结果

该默认基线的含义是：

- `adaptive_universe` 保持开启
- `preferred recovery` 默认关闭
- `adaptive_excluded_external_candidates` 默认生效
- 当前系统优先保证“不过度亏损、风控不误伤、默认入口一致”，而不是默认追求高暴露

### 2.2 当前默认外部候选治理结论

基于当前仓库内的历史验证和外部候选失败归因报告：

- `NOW` 是当前唯一被证明能稳定完成“候选 -> 信号 -> 仓位 -> 退出”闭环的默认外部名字
- `INTU` 已被加入默认 denylist，不作为默认外部候选
- `NFLX` / `PLTR` 等被验证为高分但低质量的外部候选，默认不应重新放开
- `preferred recovery` 白名单能力仍保留，但默认关闭，只允许在显式试验时打开

### 2.3 当前主要问题

当前系统的主要问题已经从“能不能跑”切换为：

- 默认工作基线虽然已经接近 break-even，但股票腿暴露偏低
- 外部候选的正向 alpha 供给过窄
- 当前最优基线更多体现为“减少错误交易”，而不是“稳定放大利润”

当前不应宣称系统已经具备长期稳定正收益能力。

## 3. 当前用户与使用场景

### 3.1 目标用户

- 量化研究人员
- 策略工程师
- 自动交易系统开发者
- 需要做 LLM 多智能体金融研究实验的开发者

### 3.2 当前主要使用场景

- 对单一标的做完整 `full` 分析
- 比较 `full` 与 `compressed` / `minimal` / `direct` 的输出一致性
- 比较 current-date 严格参考路径与当前优化 live 路径的一致性
- 对一组标的执行历史纸面交易
- 做 `shadow capture -> measure -> summary` 验证但不真实下单
- 执行 `live-smoke` 生成审批、watchlist 摘要和对账报告
- 生成 `live-readiness` / `go-live-pack` / `ops-status` 产物
- 对当前环境进行运行前探针检查

## 4. 系统边界

### 4.1 当前系统负责

- 调用多角色 LLM 完成研究、辩论、交易建议和最终组合裁决
- 从市场、新闻、基本面数据源中拉取并压缩 AI 可用输入
- 将 LLM 输出转为结构化 `Signal`
- 通过模拟 broker 完成组合再平衡和账户状态更新
- 通过 Alpaca 只读接口获取账户状态和行情快照
- 记录运行状态、实验结果、快照、报告和自动化健康状态

### 4.2 当前系统不负责

- 保证任意第三方网关稳定
- 保证任意第三方数据源不限流
- 提供真实券商资金托管
- 提供免人工审查的真实自动下单闭环
- 提供投资建议担保
- 证明策略已经具备长期大概率正收益

## 5. 当前系统架构

### 5.1 多智能体层

当前系统包含以下角色：

- Analyst Team
  - Market Analyst
  - Social Analyst
  - News Analyst
  - Fundamentals Analyst
- Research Team
  - Bull Researcher
  - Bear Researcher
  - Research Manager
- Trading Team
  - Trader
- Risk Team
  - Aggressive Analyst
  - Conservative Analyst
  - Neutral Analyst
- Portfolio Management
  - Portfolio Manager
- 优化模式附加
  - Direct Portfolio Manager

### 5.2 数据层

当前系统支持：

- `yfinance`
- `alpha_vantage`
- `SEC EDGAR` 点时基本面快照
- `Alpaca` 只读账户与实时行情快照

当前系统已实现：

- point-in-time 历史数据访问
- 历史新闻按发布时间过滤
- 点时基本面 / 财务快照
- snapshot 缓存、stale cache 回退与当前日期独立宏观新闻路径
- current-date 统一按 `America/New_York` 市场日期判断

### 5.3 执行层

当前系统已实现：

- 结构化信号 schema
- 确定性分配器
- 确定性风险引擎
- 模拟 broker
- 账户、持仓、NAV 快照
- 纸面交易服务
- 影子运行服务
- 只读 broker 账户同步
- 人工审批队列
- no-op 提交适配器与 Alpaca 实盘提交适配器
- live-vs-paper 对账与 drift 汇总
- adaptive external 候选治理
- adaptive external 仓位来源 provenance 持久化
- adaptive/external 专用 thesis expiry 风控
- 外部候选失败归因报告

### 5.4 运维与门禁层

当前系统已实现：

- `runtime-check` / `runtime-smoke`
- `live-readiness`
- `go-live-pack`
- `ops-status`
- `dashboard`
- `dashboard-serve`
- `paper-attribution`
- `adaptive-override-report`
- `external-candidate-report`
- daily shadow / regression / go-live 打包脚本
- cron 驱动的自动化执行链

### 5.5 平台运行时契约层

当前系统已开始引入平台层 runtime contract，用于把已有能力从“脚本 orchestration”收口为稳定平台接口。

当前已实现的 contract 包括：

- `Runtime Mode`
  - `paper`
  - `shadow`
  - `live_smoke`
  - `live_submit`
- `Gateway Registry`
  - 统一登记当前运行实际使用的 `market_data` / `broker` / `signal_provider` / `approval` / `order_execution` / `research_data` 等网关能力
- `Strategy Lifecycle`
  - 统一记录运行阶段，如 `initialize`、`generate_signals`、`risk_check`、`execute`、`label_and_learn`

当前这些 contract 已接入：

- `paper_once` 结果产物
- `paper_batch` 汇总产物
- `shadow_capture` 结果产物
- `live_smoke` 结果产物
- `dashboard` payload 透传

## 6. 当前核心功能需求

### 6.1 研究图执行

系统必须支持以下图执行模式：

- `full`
- `compressed`
- `minimal`
- `direct`

其中 `full` 必须支持：

- analyst 并行执行
- 分阶段 checkpoint
- 失败后续跑
- 阶段耗时 profiling
- current-date 快速 analyst 路径
- current-date investment / risk deterministic short-circuit

当前实现要求：

- current-date 判断必须基于美东市场日期，而不是宿主机本地日期
- current-date 优化路径必须能与严格参考路径做回归比较

### 6.2 Analyst 输入输出

### 6.3 运行模式与生命周期

系统当前必须为主要运行路径输出统一 runtime contract，使后续 dashboard、自动化、门禁与外部适配层不再依赖零散字段。

当前要求：

- `paper` 批次产物必须输出统一 `runtime_contract`
- `shadow` 捕获产物必须输出统一 `runtime_contract`
- `live_smoke` 产物必须输出统一 `runtime_contract`
- `runtime_contract` 至少包含：
  - `mode`
  - `gateway_registry`
  - `lifecycle`
- `paper_batch` 必须对 `gateway_registry` 和 `lifecycle` 输出聚合摘要

当前约束：

- 该 contract 当前用于统一平台边界与可观测性，不改变交易决策逻辑
- 该 contract 是第一阶段平台重构，不等同于已经完成 orchestration 全量拆分

系统必须满足：

- analyst 阶段优先使用单次高层 snapshot 工具
- analyst 输出必须是 compact JSON，而不是长报告
- analyst 输出应能被后续节点直接机器消费

当前已实现的高层 snapshot 工具包括：

- `get_market_snapshot`
- `get_company_news_snapshot`
- `get_combined_news_snapshot`
- `get_fundamentals_snapshot_bundle`

### 6.3 研究与风控讨论

系统必须支持：

- Bull/Bear 研究对抗
- Aggressive/Conservative/Neutral 风控对抗
- Manager/Portfolio Manager 汇总决策

当前已实现的性能与正确性要求：

- 在单轮 debate 配置下，研究与风控开场观点并行生成
- 后续节点统一消费 `analysis_packet`
- 当前日期的 `HOLD` 场景允许 deterministic short-circuit

### 6.4 结构化信号

系统必须输出结构化信号，至少包含：

- ticker
- rating
- confidence
- entry_timing
- thesis
- metadata

当前系统中：

- `trader` 支持 deterministic fast-path
- `portfolio_manager` 支持 deterministic fast-path
- 解析失败时允许回退到 LLM 路径
- watchlist / paper / shadow / live-smoke 统一消费结构化信号
- `adaptive_candidate_context` 会进入 `trader` / `portfolio_manager` 的 deterministic fast-path
- 对过度追涨的外部候选，系统允许做 `BUY/OVERWEIGHT -> HOLD` 降级
- 对轻度过热的外部候选，系统允许保留 `OVERWEIGHT` 但强制缩小 `target_weight_hint`
- 默认工作基线中，外部候选入场强调“小仓试错 + 次日 thesis 验证”，而不是一次性放大仓位

### 6.5 实验比较与回归

系统必须支持：

- `full` 与优化模式输出对比
- current-date 严格参考路径与优化 live 路径对比
- 输出 agreement metrics
- 记录超时、错误、平均耗时

当前系统已实现：

- `compare-modes`
- `compare-submit`
- `compare-status`
- `compare-monitor`
- `compare-live-paths`
- `external-candidate-report`
- `paper-attribution`
- adaptive external override 验证报告

### 6.6 纸面交易

系统必须支持：

- 单日 paper run
- 日期区间 batch run
- 账户状态恢复
- 报表输出
- 运行失败不污染快照
- signal pipeline prefetch
- 默认工作基线 profile 由环境或显式参数决定，CLI 在不显式提供 adaptive universe 参数时必须尊重 profile
- `paper` 路径必须支持外部候选失败归因产物，用于逐日分析候选为何没有转成仓位

### 6.7 影子运行

系统必须支持：

- 只读市场数据接入
- 生成影子订单
- 分离 `capture` 与 `measure`
- 记录预期执行与实际观测偏差
- 输出 drift summary

当前实现要求：

- `generated_at` 必须作为 shadow 批次主键
- 自动化 measure 路径默认使用严格批次匹配，不能静默混入旧批次

### 6.8 Live Smoke 与审批

系统必须支持：

- 只读 broker 账户同步
- 多 ticker watchlist current-date 运行
- 人工审批队列
- no-op 提交与真实提交适配器切换
- readiness 报告驱动的 real-order 阻断

当前 `live-smoke` 必须输出：

- `watchlist_summary.json`
- `watchlist_summary.csv`
- `operator_packet.json`
- `operator_summary.md`
- `reconciliation_report.json`
- `reconciliation_report.md`

### 6.9 上线门禁与交付包

系统必须支持：

- 从 paper/shadow 产物生成 readiness JSON
- 从 readiness、regression、live-smoke、checklist 生成 go-live package
- 为未通过门禁项生成 remediation plan

当前已实现 CLI：

- `live-readiness`
- `go-live-pack`
- `ops-status`

### 6.10 运维自动化

系统必须支持：

- daily shadow capture
- daily shadow measure / summary
- daily current-date regression
- daily go-live 打包
- 自动化状态汇总

当前已实现脚本：

- `scripts/shadow_capture_cron.sh`
- `scripts/shadow_measure_cron.sh`
- `scripts/compare_live_paths_daily.sh`
- `scripts/go_live_pack_daily.sh`
- `scripts/install_shadow_cron.sh`

当前实现要求：

- `ops-status` / `go-live-pack` 默认跟随最新 `batch_summary.json`
- 不允许再默认固定 pin 某个历史 batch 作为当前默认结果
- `ops_daily.env` 中的策略 profile / adaptive universe 默认值必须真正传递到 Python 子进程

## 7. 当前推荐模型分工

基于当前已验证配置，推荐的 provider 分工为：

- 主裁决链
  - `research_manager`
  - `trader`
  - `portfolio_manager`
  - 推荐: `n1n / gpt-5.4`
- analyst 与 risk debator
  - `market`
  - `social`
  - `news`
  - `fundamentals`
  - `aggressive`
  - `conservative`
  - `neutral`
  - 推荐: `DeepSeek official / deepseek-chat`
- role override
  - 支持按角色覆盖 OpenAI-compatible base URL / key / model
  - fundamentals 可独立切到单独 provider

该分工目标是：

- 用较快且稳定的线路承接高并发、多角色、短 JSON 推理
- 用更强模型承接最终综合裁决

## 8. 当前环境需求

### 8.1 必需项

- 主 LLM API
  - `OPENAI_API_KEY`
  - `OPENAI_BASE_URL`
  - `OPENAI_MODEL`
- 数据源
  - `ALPHA_VANTAGE_API_KEY`
- 若启用 broker / live 路径
  - `APCA_API_KEY_ID`
  - `APCA_API_SECRET_KEY`

### 8.2 推荐项

- `TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY`
- `TRADINGAGENTS_FUNDAMENTALS_OPENAI_BASE_URL`
- `TRADINGAGENTS_FUNDAMENTALS_OPENAI_MODEL`
- `TRADINGAGENTS_MARKET_OPENAI_*`
- `TRADINGAGENTS_SOCIAL_OPENAI_*`
- `TRADINGAGENTS_NEWS_OPENAI_*`
- `TRADINGAGENTS_AGGRESSIVE_OPENAI_*`
- `TRADINGAGENTS_CONSERVATIVE_OPENAI_*`
- `TRADINGAGENTS_NEUTRAL_OPENAI_*`
- `SEC_API_USER_AGENT`
- `TRADINGAGENTS_ALLOW_CONFIG_TOKEN` 仅用于受控调试，不建议作为长期默认路径
- `TRADINGAGENTS_STRATEGY_PROFILE_PATH`
- `TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE`

### 8.3 当前默认环境约束

当前默认工作基线建议：

- `TRADINGAGENTS_STRATEGY_PROFILE_PATH=./results/strategy_profiles/pm_context_v8_working_baseline.json`
- `TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_ENABLED=0`
- `TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE=./assets/adaptive_excluded_external_candidates.txt`

说明:

- `preferred recovery` 能力默认关闭
- `INTU` denylist 默认生效
- 若运维脚本使用 `scripts/ops_daily.env`，其中变量应被导出给子进程

## 9. 当前非功能要求

### 9.1 稳定性

系统必须支持：

- 外部依赖预检
- snapshot 缓存
- stale cache 回退
- `full` 分阶段 checkpoint
- shadow/live/paper 路径的失败隔离

### 9.2 可观测性

系统必须记录：

- experiment 结果文件
- status 文件
- full stage checkpoint
- execution profile
- 账户与持仓快照
- watchlist summary
- operator packet
- reconciliation report
- readiness report
- ops-status JSON

### 9.3 正确性

系统必须尽量避免：

- look-ahead bias
- 失败 run 污染账户快照
- 非结构化长文本级联放大
- 用宿主机错误时区判断 current-date
- shadow 测量误用非目标批次
- 风险规则误伤对冲仓或非 adaptive 来源仓位
- 归因报告跨 run 串用经验库记录
- 外部候选报告漏算次日 forced exit

### 9.4 性能

当前系统优化目标是：

- analyst 阶段压缩到秒级
- 研究图内部尽量以 compact JSON 流转
- 同一日期 / 标的重复运行优先命中缓存与 checkpoint
- watchlist batch 优先减少外部请求与冷启动成本
- timeout 触发后不得长期在后台继续消耗 graph 执行资源

### 9.5 运维

当前系统要求：

- 工作日定时自动化脚本能够独立执行
- 自动化状态需要能区分 `ok` / `degraded` / `blocked` / `pending`
- 非到期窗口不能被误判为自动化故障
- 默认脚本必须自动跟随最新基线产物，而不是长期固定某个历史 batch summary

## 10. 当前 CLI 需求

系统当前必须提供以下命令：

- `analyze`
- `paper-once`
- `paper-batch`
- `paper-attribution`
- `adaptive-override-report`
- `external-candidate-report`
- `compare-modes`
- `compare-live-paths`
- `compare-submit`
- `compare-status`
- `compare-monitor`
- `runtime-check`
- `runtime-template`
- `runtime-smoke`
- `live-smoke`
- `live-readiness`
- `go-live-pack`
- `ops-status`
- `dashboard`
- `dashboard-serve`
- `shadow-once`
- `shadow-capture`
- `shadow-measure`
- `shadow-summary`
- `shadow-cycle`

## 11. 当前限制

### 11.1 外部依赖限制

- 第三方 LLM 网关仍可能间歇性失效
- 第三方市场数据源可能限流
- `yfinance` 仍可能触发 rate limit 与回退路径
- 真实运行结果仍受外部 provider 稳定性影响

### 11.2 架构限制

- live 真下单仍不是默认启用途径
- 是否允许 real-order 提交仍依赖 readiness / checklist / operator 决策
- 仍缺少足够长的连续 `paper + shadow` 样本来支撑长期收益判断
- batch prefetch 与 watchlist 性能仍受外部 provider 延迟影响
- 当前默认最佳基线 `v8` 仍然偏低暴露，系统更接近“接近不亏”而非“稳定正收益”
- 当前外部 alpha 默认来源高度集中于极少数名字，默认外部票池尚未形成足够宽度

## 12. 当前验收标准

一个当前版本可认为“可运行”的最低标准是：

- `runtime-check` 主链 `ok`
- `runtime-smoke` 的 main LLM、snapshot probes 全部 `ok`
- `full` 能在当前 provider 组合下成功完成至少一个真实样本
- `compare-modes` 能产出 `comparable_cases > 0`
- `compare-live-paths` 能产出 `comparable_cases > 0` 且无 current-date mode errors/timeouts
- `paper-once` 能完成单日 run 并写出结果
- `paper-batch` 能写出 summary
- `external-candidate-report` 能对当前 batch 生成报告，且 forced exit / selected_dates 口径一致
- `shadow-capture -> shadow-measure -> shadow-summary` 能完成一轮闭环
- `live-smoke` 能写出 watchlist / operator / reconciliation 产物
- `live-readiness` 能写出 JSON 报告
- `ops-status` 在到期窗口内不应出现无解释 blocker

## 13. 当前后续事项

当前版本之后的优先事项建议为：

1. 在 `v8` 基线之上继续提高有效股票腿暴露，而不重新引入坏外部样本
2. 持续积累 `paper + shadow` 的连续真实样本
3. 持续验证 current-date 严格参考路径与优化路径的一致性
4. 继续减少对 `yfinance` fallback 的依赖
5. 完成更长周期的 out-of-sample / benchmark / drift 验证
6. 仅在 readiness、ops、reconciliation 持续通过后，再推进小资金真实上线

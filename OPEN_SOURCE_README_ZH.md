# AI Trading Agents

AI Trading Agents 是一个面向股票低频量化研究、模拟交易、风控评估与运营监控的多智能体交易系统。项目基于 TradingAgents 框架扩展，结合大语言模型、多数据源、规则化信号、组合管理、回测评估、影子盘和人工审批流程，帮助研究者和开发者搭建可验证、可复盘、可渐进上线的 AI 交易实验平台。

> 风险提示：本项目仅用于技术研究、策略验证和工程学习，不构成任何投资建议、交易建议或收益承诺。实盘交易存在本金损失风险，使用者应自行承担全部风险。

## 项目特点

- 多智能体交易分析：包含市场、新闻、基本面、研究员、交易员、风控和组合经理等角色。
- 多模型接入：支持 OpenAI 兼容接口、Google Gemini、Anthropic Claude、xAI、OpenRouter，以及本地 Ollama 模型。
- 多数据源能力：支持 yfinance、Alpha Vantage、SEC Edgar、历史快照和本地缓存。
- 结构化交易信号：统一输出 `BUY`、`OVERWEIGHT`、`HOLD`、`UNDERWEIGHT`、`SELL` 等信号和置信度。
- 组合与风控模块：包含仓位约束、行业/个股上限、止盈止损、回撤熔断、对冲和再平衡逻辑。
- 回测与走样验证：支持历史回测、walk-forward、过拟合诊断、成本压力测试和基准比较。
- 低频交易产品线：内置低频主线配置、候选池、学习状态、运营检查和上线清单。
- 影子盘与纸面交易：支持 shadow run、paper trading、审批队列、运营日报和用户仪表盘。
- 可审计运行产物：关键流程输出 JSON、Markdown、数据库或 dashboard payload，方便复盘和问题定位。

## 适用场景

- AI 量化交易系统原型开发
- 多智能体金融研究实验
- 股票低频策略回测与模拟交易
- LLM 交易信号生成与结构化解析
- 组合管理、风险控制和上线前运营检查
- 学习型策略优化、候选池筛选和影子盘验证

## 目录结构

```text
.
├── cli/                         # 命令行入口和运营命令
├── tradingagents/               # 核心 Python 包
│   ├── agents/                  # 分析师、研究员、交易员、组合经理等智能体
│   ├── backtest/                # 回测、绩效分析、walk-forward 和过拟合诊断
│   ├── dataflows/               # 数据源、历史数据、SEC 和 ticker 工具
│   ├── experiments/             # 图模式对比和实验任务管理
│   ├── graph/                   # 多智能体图编排与信号传播
│   ├── live/                    # 实盘/影子盘相关接口、审批、检查和订单服务
│   ├── platform/                # 运行时配置、网关、生命周期和批处理聚合
│   ├── portfolio/               # 组合模型和确定性分配器
│   ├── reporting/               # 日报、目标差距、用户仪表盘和评估 payload
│   ├── risk/                    # 风控引擎
│   ├── signals/                 # 信号 schema、解析器、fallback provider
│   ├── sim/                     # 模拟交易和状态存储
│   └── storage/                 # SQLite 与影子盘存储
├── tests/                       # 单元测试和集成测试
├── scripts/                     # 日常运行、影子盘、低频主线和上线检查脚本
├── profiles/                    # 低频交易策略 profile
├── assets/                      # 图片、候选池和策略上下文资产
├── .env.example                 # 环境变量模板，不包含真实密钥
├── pyproject.toml               # Python 项目配置
└── README.md                    # 原始项目说明
```

## 环境要求

- Python 3.10 或更高版本
- Git
- 可选：`uv`、`conda` 或 `venv` 用于环境管理
- 可选：Redis，用于部分缓存或扩展运行场景
- 可选：Alpha Vantage API Key、SEC User-Agent、券商 API Key 等外部服务配置

## 安装

```bash
git clone https://github.com/lidonganyp/AI_Trading_Agents.git
cd AI_Trading_Agents

python -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install .
```

如果使用 `uv`：

```bash
uv sync
```

## 配置

复制环境变量模板：

```bash
cp .env.example .env
```

按需填写以下变量。不要把 `.env`、`config.toml`、API Key、账号密码或券商凭据提交到 Git。

```bash
OPENAI_API_KEY=
OPENAI_BASE_URL=
OPENAI_MODEL=
OPENAI_REASONING_EFFORT=

GOOGLE_API_KEY=
ANTHROPIC_API_KEY=
XAI_API_KEY=
OPENROUTER_API_KEY=

ALPHA_VANTAGE_API_KEY=
SEC_API_USER_AGENT=
```

项目已在 `.gitignore` 中忽略本地运行配置、缓存、数据库和运行结果目录，包括：

```text
.env
config.toml
results/
paper_runs/
shadow_runs/
live_runs/
eval_results/
tradingagents/dataflows/data_cache/
*.db
```

## 快速开始

启动交互式 CLI：

```bash
tradingagents
```

或从源码运行：

```bash
python -m cli.main
```

运行主程序示例：

```bash
python main.py
```

运行低频产品线相关脚本前，请先阅读脚本中的环境变量路径，并确认不会连接真实券商或提交真实订单。

```bash
bash scripts/low_freq_product_refresh.sh
bash scripts/low_freq_product_mainline_cycle.sh
```

## 测试

本项目包含较完整的单元测试和集成测试。推荐在提交前运行：

```bash
python -m unittest discover -s tests -v
```

在当前整理版本中，全量 `unittest` 曾通过 475 个测试用例。部分测试可能依赖网络、缓存或外部数据源，实际运行结果会受本地环境影响。

## 运行产物

系统运行过程中可能生成以下本地目录：

- `results/`：学习状态、仪表盘、自动化日志和评估结果
- `paper_runs/`：纸面交易回测和批量运行结果
- `shadow_runs/`：影子盘提案、漂移评估和 SQLite 存储
- `live_runs/`：上线检查、审批队列和实盘 smoke 结果
- `eval_results/`：历史评估输出
- `tradingagents/dataflows/data_cache/`：行情、新闻、SEC 等数据缓存

这些目录通常不应提交到公开仓库。公开仓库只保留源码、测试、脚本、模板配置和必要样例资产。

## 安全建议

- 不要在代码、README、issue、commit message 或截图中暴露账号、密码、API Key、券商凭据。
- 不要把 `.env`、`config.toml`、数据库文件和运行缓存提交到 Git。
- 使用 GitHub Personal Access Token 或 SSH Key 进行推送，不要使用 GitHub 登录密码。
- 如果密钥已经泄露，应立即在对应平台吊销并重新生成。
- 真实交易前必须加入人工审批、风险限额、熔断机制和小资金验证。
- 本项目默认更适合研究、模拟交易、影子盘和低频验证，不建议直接无人值守实盘运行。

## 开源前检查清单

发布到 GitHub 前建议执行：

```bash
git status --short
git diff --check
python -m unittest discover -s tests -v
```

敏感信息检查示例：

```bash
git grep -n -I -E 'ghp_|github_pat_|sk-[A-Za-z0-9]|AKIA[0-9A-Z]|BEGIN .*PRIVATE KEY' HEAD -- . ':!uv.lock'
```

确认以下文件或目录没有被跟踪：

```bash
git ls-files | grep -E '(^|/)\.env$|(^|/)config\.toml$|\.(db|sqlite|sqlite3)$|(^|/)(results|paper_runs|shadow_runs|live_runs|eval_results)(/|$)'
```

## 路线图

- 完善中文开源文档和使用教程
- 拆分更清晰的示例配置和最小运行 Demo
- 增加更多数据源适配器和离线样例数据
- 增强回测报告、风控报告和可视化 dashboard
- 提供更完整的 paper trading 到 shadow trading 迁移指南
- 增加 CI 测试、代码风格检查和安全扫描流程

## 贡献

欢迎提交 issue、讨论和 pull request。建议贡献前先运行测试，并确保没有提交任何真实凭据或本地运行产物。

贡献方向包括：

- 修复 bug 或补充测试
- 增加数据源、broker adapter 或模拟交易能力
- 优化多智能体提示词、结构化输出和信号解析
- 改进回测、风控、仪表盘和运营工具
- 完善文档、示例和新手教程

## 许可证

本项目保留原始仓库许可证文件 `LICENSE`。使用、修改和分发前请阅读许可证条款，并遵守第三方依赖、数据源和模型服务的使用协议。

## 免责声明

本项目仅用于软件工程、AI Agent、量化研究和自动化交易流程学习。任何由本项目产生的分析、信号、回测结果、模拟交易结果或自动化输出都不构成投资建议。金融市场具有不确定性，历史表现不代表未来收益。使用者应自行评估风险，并对自己的交易和资金结果负责。

from typing import Optional
import datetime
import json
import typer
from pathlib import Path
from functools import wraps
from rich.console import Console
from dotenv import load_dotenv
from tradingagents.runtime_warnings import suppress_known_runtime_warnings

# Load environment variables from .env file
suppress_known_runtime_warnings()
load_dotenv()
from rich.panel import Panel
from rich.spinner import Spinner
from rich.live import Live
from rich.columns import Columns
from rich.markdown import Markdown
from rich.layout import Layout
from rich.text import Text
from rich.table import Table
from collections import deque
import time
from rich.tree import Tree
from rich import box
from rich.align import Align
from rich.rule import Rule
import os

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.runtime_settings import load_runtime_settings
from tradingagents.reporting import (
    build_autonomy_director_report,
    build_autonomy_goal_gap_report,
    build_user_dashboard,
    serve_user_dashboard,
)
from cli.paper_ops import (
    LearningPromotionGateConfig,
    get_mainline_promotion_gate_defaults,
    build_external_candidate_failure_report,
    build_false_breakout_report,
    build_learning_status,
    build_ops_status,
    build_go_live_package,
    build_low_freq_product_mainline,
    run_low_freq_product_mainline_cycle,
    build_live_readiness_report_from_artifacts,
    build_adaptive_override_validation_report,
    build_paper_attribution_report,
    build_risk_calibration_report,
    build_runtime_env_template,
    build_runtime_toml_template,
    run_runtime_smoke_check,
    approve_live_approval_request,
    confirm_live_submission_failure,
    reject_live_approval_request,
    reopen_live_submission_failure,
    sync_live_smoke_approval_status,
    parse_analyst_list,
    resolve_ticker_inputs,
    parse_ticker_list,
    get_graph_mode_compare_job_status,
    inspect_runtime_readiness,
    run_graph_mode_compare,
    run_graph_mode_compare_job,
    run_learning_effect_evaluation,
    run_learning_model_comparison,
    run_live_path_regression,
    run_live_smoke,
    run_auto_strategy_optimization,
    run_learning_bootstrap_batches,
    run_learning_bootstrap,
    refresh_learning_artifacts,
    run_paper_batch,
    run_paper_batch_isolated_learning,
    run_paper_once,
    run_shadow_capture,
    run_shadow_cycle,
    run_shadow_measure,
    run_shadow_once,
    run_shadow_summary,
    submit_graph_mode_compare_job,
    monitor_graph_mode_compare_job,
    write_live_mode_override_from_ops_status,
    parse_int_list,
)
from cli.models import AnalystType
from cli.utils import *
from cli.announcements import fetch_announcements, display_announcements
from cli.stats_handler import StatsCallbackHandler
console = Console()
MAX_LOG_CONTENT_CHARS = 4000
_MAINLINE_PROMOTION_GATE_DEFAULTS = get_mainline_promotion_gate_defaults()

app = typer.Typer(
    name="TradingAgents",
    help="TradingAgents CLI: Multi-Agents LLM Financial Trading Framework",
    add_completion=True,  # Enable shell completion
)


def _normalize_proxy_environment() -> None:
    """Drop malformed ALL_PROXY socks URLs and keep HTTP(S) proxy fallback."""
    all_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy")
    if all_proxy and all_proxy.startswith("socks://"):
        os.environ.pop("ALL_PROXY", None)
        os.environ.pop("all_proxy", None)


# Create a deque to store recent messages with a maximum length
class MessageBuffer:
    # Fixed teams that always run (not user-selectable)
    FIXED_AGENTS = {
        "Research Team": ["Bull Researcher", "Bear Researcher", "Research Manager"],
        "Trading Team": ["Trader"],
        "Risk Management": ["Aggressive Analyst", "Neutral Analyst", "Conservative Analyst"],
        "Portfolio Management": ["Portfolio Manager"],
    }

    # Analyst name mapping
    ANALYST_MAPPING = {
        "market": "Market Analyst",
        "social": "Social Analyst",
        "news": "News Analyst",
        "fundamentals": "Fundamentals Analyst",
    }

    # Report section mapping: section -> (analyst_key for filtering, finalizing_agent)
    # analyst_key: which analyst selection controls this section (None = always included)
    # finalizing_agent: which agent must be "completed" for this report to count as done
    REPORT_SECTIONS = {
        "market_report": ("market", "Market Analyst"),
        "sentiment_report": ("social", "Social Analyst"),
        "news_report": ("news", "News Analyst"),
        "fundamentals_report": ("fundamentals", "Fundamentals Analyst"),
        "investment_plan": (None, "Research Manager"),
        "trader_investment_plan": (None, "Trader"),
        "final_trade_decision": (None, "Portfolio Manager"),
    }

    def __init__(self, max_length=100):
        self.messages = deque(maxlen=max_length)
        self.tool_calls = deque(maxlen=max_length)
        self.current_report = None
        self.final_report = None  # Store the complete final report
        self.agent_status = {}
        self.current_agent = None
        self.report_sections = {}
        self.selected_analysts = []
        self._last_message_id = None

    def init_for_analysis(self, selected_analysts):
        """Initialize agent status and report sections based on selected analysts.

        Args:
            selected_analysts: List of analyst type strings (e.g., ["market", "news"])
        """
        self.selected_analysts = [a.lower() for a in selected_analysts]

        # Build agent_status dynamically
        self.agent_status = {}

        # Add selected analysts
        for analyst_key in self.selected_analysts:
            if analyst_key in self.ANALYST_MAPPING:
                self.agent_status[self.ANALYST_MAPPING[analyst_key]] = "pending"

        # Add fixed teams
        for team_agents in self.FIXED_AGENTS.values():
            for agent in team_agents:
                self.agent_status[agent] = "pending"

        # Build report_sections dynamically
        self.report_sections = {}
        for section, (analyst_key, _) in self.REPORT_SECTIONS.items():
            if analyst_key is None or analyst_key in self.selected_analysts:
                self.report_sections[section] = None

        # Reset other state
        self.current_report = None
        self.final_report = None
        self.current_agent = None
        self.messages.clear()
        self.tool_calls.clear()
        self._last_message_id = None

    def get_completed_reports_count(self):
        """Count reports that are finalized (their finalizing agent is completed).

        A report is considered complete when:
        1. The report section has content (not None), AND
        2. The agent responsible for finalizing that report has status "completed"

        This prevents interim updates (like debate rounds) from counting as completed.
        """
        count = 0
        for section in self.report_sections:
            if section not in self.REPORT_SECTIONS:
                continue
            _, finalizing_agent = self.REPORT_SECTIONS[section]
            # Report is complete if it has content AND its finalizing agent is done
            has_content = self.report_sections.get(section) is not None
            agent_done = self.agent_status.get(finalizing_agent) == "completed"
            if has_content and agent_done:
                count += 1
        return count

    def add_message(self, message_type, content):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.messages.append((timestamp, message_type, content))

    def add_tool_call(self, tool_name, args):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.tool_calls.append((timestamp, tool_name, args))

    def update_agent_status(self, agent, status):
        if agent in self.agent_status:
            self.agent_status[agent] = status
            self.current_agent = agent

    def update_report_section(self, section_name, content):
        if section_name in self.report_sections:
            self.report_sections[section_name] = content
            self._update_current_report()

    def _update_current_report(self):
        # For the panel display, only show the most recently updated section
        latest_section = None
        latest_content = None

        # Find the most recently updated section
        for section, content in self.report_sections.items():
            if content is not None:
                latest_section = section
                latest_content = content
               
        if latest_section and latest_content:
            # Format the current section for display
            section_titles = {
                "market_report": "Market Analysis",
                "sentiment_report": "Social Sentiment",
                "news_report": "News Analysis",
                "fundamentals_report": "Fundamentals Analysis",
                "investment_plan": "Research Team Decision",
                "trader_investment_plan": "Trading Team Plan",
                "final_trade_decision": "Portfolio Management Decision",
            }
            self.current_report = (
                f"### {section_titles[latest_section]}\n{latest_content}"
            )

        # Update the final complete report
        self._update_final_report()

    def _update_final_report(self):
        report_parts = []

        # Analyst Team Reports - use .get() to handle missing sections
        analyst_sections = ["market_report", "sentiment_report", "news_report", "fundamentals_report"]
        if any(self.report_sections.get(section) for section in analyst_sections):
            report_parts.append("## Analyst Team Reports")
            if self.report_sections.get("market_report"):
                report_parts.append(
                    f"### Market Analysis\n{self.report_sections['market_report']}"
                )
            if self.report_sections.get("sentiment_report"):
                report_parts.append(
                    f"### Social Sentiment\n{self.report_sections['sentiment_report']}"
                )
            if self.report_sections.get("news_report"):
                report_parts.append(
                    f"### News Analysis\n{self.report_sections['news_report']}"
                )
            if self.report_sections.get("fundamentals_report"):
                report_parts.append(
                    f"### Fundamentals Analysis\n{self.report_sections['fundamentals_report']}"
                )

        # Research Team Reports
        if self.report_sections.get("investment_plan"):
            report_parts.append("## Research Team Decision")
            report_parts.append(f"{self.report_sections['investment_plan']}")

        # Trading Team Reports
        if self.report_sections.get("trader_investment_plan"):
            report_parts.append("## Trading Team Plan")
            report_parts.append(f"{self.report_sections['trader_investment_plan']}")

        # Portfolio Management Decision
        if self.report_sections.get("final_trade_decision"):
            report_parts.append("## Portfolio Management Decision")
            report_parts.append(f"{self.report_sections['final_trade_decision']}")

        self.final_report = "\n\n".join(report_parts) if report_parts else None


message_buffer = MessageBuffer()


def create_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="main"),
        Layout(name="footer", size=3),
    )
    layout["main"].split_column(
        Layout(name="upper", ratio=3), Layout(name="analysis", ratio=5)
    )
    layout["upper"].split_row(
        Layout(name="progress", ratio=2), Layout(name="messages", ratio=3)
    )
    return layout


def format_tokens(n):
    """Format token count for display."""
    if n >= 1000:
        return f"{n/1000:.1f}k"
    return str(n)


def update_display(layout, spinner_text=None, stats_handler=None, start_time=None):
    # Header with welcome message
    layout["header"].update(
        Panel(
            "[bold green]Welcome to TradingAgents CLI[/bold green]\n"
            "[dim]© [Tauric Research](https://github.com/TauricResearch)[/dim]",
            title="Welcome to TradingAgents",
            border_style="green",
            padding=(1, 2),
            expand=True,
        )
    )

    # Progress panel showing agent status
    progress_table = Table(
        show_header=True,
        header_style="bold magenta",
        show_footer=False,
        box=box.SIMPLE_HEAD,  # Use simple header with horizontal lines
        title=None,  # Remove the redundant Progress title
        padding=(0, 2),  # Add horizontal padding
        expand=True,  # Make table expand to fill available space
    )
    progress_table.add_column("Team", style="cyan", justify="center", width=20)
    progress_table.add_column("Agent", style="green", justify="center", width=20)
    progress_table.add_column("Status", style="yellow", justify="center", width=20)

    # Group agents by team - filter to only include agents in agent_status
    all_teams = {
        "Analyst Team": [
            "Market Analyst",
            "Social Analyst",
            "News Analyst",
            "Fundamentals Analyst",
        ],
        "Research Team": ["Bull Researcher", "Bear Researcher", "Research Manager"],
        "Trading Team": ["Trader"],
        "Risk Management": ["Aggressive Analyst", "Neutral Analyst", "Conservative Analyst"],
        "Portfolio Management": ["Portfolio Manager"],
    }

    # Filter teams to only include agents that are in agent_status
    teams = {}
    for team, agents in all_teams.items():
        active_agents = [a for a in agents if a in message_buffer.agent_status]
        if active_agents:
            teams[team] = active_agents

    for team, agents in teams.items():
        # Add first agent with team name
        first_agent = agents[0]
        status = message_buffer.agent_status.get(first_agent, "pending")
        if status == "in_progress":
            spinner = Spinner(
                "dots", text="[blue]in_progress[/blue]", style="bold cyan"
            )
            status_cell = spinner
        else:
            status_color = {
                "pending": "yellow",
                "completed": "green",
                "error": "red",
            }.get(status, "white")
            status_cell = f"[{status_color}]{status}[/{status_color}]"
        progress_table.add_row(team, first_agent, status_cell)

        # Add remaining agents in team
        for agent in agents[1:]:
            status = message_buffer.agent_status.get(agent, "pending")
            if status == "in_progress":
                spinner = Spinner(
                    "dots", text="[blue]in_progress[/blue]", style="bold cyan"
                )
                status_cell = spinner
            else:
                status_color = {
                    "pending": "yellow",
                    "completed": "green",
                    "error": "red",
                }.get(status, "white")
                status_cell = f"[{status_color}]{status}[/{status_color}]"
            progress_table.add_row("", agent, status_cell)

        # Add horizontal line after each team
        progress_table.add_row("─" * 20, "─" * 20, "─" * 20, style="dim")

    layout["progress"].update(
        Panel(progress_table, title="Progress", border_style="cyan", padding=(1, 2))
    )

    # Messages panel showing recent messages and tool calls
    messages_table = Table(
        show_header=True,
        header_style="bold magenta",
        show_footer=False,
        expand=True,  # Make table expand to fill available space
        box=box.MINIMAL,  # Use minimal box style for a lighter look
        show_lines=True,  # Keep horizontal lines
        padding=(0, 1),  # Add some padding between columns
    )
    messages_table.add_column("Time", style="cyan", width=8, justify="center")
    messages_table.add_column("Type", style="green", width=10, justify="center")
    messages_table.add_column(
        "Content", style="white", no_wrap=False, ratio=1
    )  # Make content column expand

    # Combine tool calls and messages
    all_messages = []

    # Add tool calls
    for timestamp, tool_name, args in message_buffer.tool_calls:
        formatted_args = format_tool_args(args)
        all_messages.append((timestamp, "Tool", f"{tool_name}: {formatted_args}"))

    # Add regular messages
    for timestamp, msg_type, content in message_buffer.messages:
        content_str = str(content) if content else ""
        if len(content_str) > 200:
            content_str = content_str[:197] + "..."
        all_messages.append((timestamp, msg_type, content_str))

    # Sort by timestamp descending (newest first)
    all_messages.sort(key=lambda x: x[0], reverse=True)

    # Calculate how many messages we can show based on available space
    max_messages = 12

    # Get the first N messages (newest ones)
    recent_messages = all_messages[:max_messages]

    # Add messages to table (already in newest-first order)
    for timestamp, msg_type, content in recent_messages:
        # Format content with word wrapping
        wrapped_content = Text(content, overflow="fold")
        messages_table.add_row(timestamp, msg_type, wrapped_content)

    layout["messages"].update(
        Panel(
            messages_table,
            title="Messages & Tools",
            border_style="blue",
            padding=(1, 2),
        )
    )

    # Analysis panel showing current report
    if message_buffer.current_report:
        layout["analysis"].update(
            Panel(
                Markdown(message_buffer.current_report),
                title="Current Report",
                border_style="green",
                padding=(1, 2),
            )
        )
    else:
        layout["analysis"].update(
            Panel(
                "[italic]Waiting for analysis report...[/italic]",
                title="Current Report",
                border_style="green",
                padding=(1, 2),
            )
        )

    # Footer with statistics
    # Agent progress - derived from agent_status dict
    agents_completed = sum(
        1 for status in message_buffer.agent_status.values() if status == "completed"
    )
    agents_total = len(message_buffer.agent_status)

    # Report progress - based on agent completion (not just content existence)
    reports_completed = message_buffer.get_completed_reports_count()
    reports_total = len(message_buffer.report_sections)

    # Build stats parts
    stats_parts = [f"Agents: {agents_completed}/{agents_total}"]

    # LLM and tool stats from callback handler
    if stats_handler:
        stats = stats_handler.get_stats()
        stats_parts.append(f"LLM: {stats['llm_calls']}")
        stats_parts.append(f"Tools: {stats['tool_calls']}")

        # Token display with graceful fallback
        if stats["tokens_in"] > 0 or stats["tokens_out"] > 0:
            tokens_str = f"Tokens: {format_tokens(stats['tokens_in'])}\u2191 {format_tokens(stats['tokens_out'])}\u2193"
        else:
            tokens_str = "Tokens: --"
        stats_parts.append(tokens_str)

    stats_parts.append(f"Reports: {reports_completed}/{reports_total}")

    # Elapsed time
    if start_time:
        elapsed = time.time() - start_time
        elapsed_str = f"\u23f1 {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        stats_parts.append(elapsed_str)

    stats_table = Table(show_header=False, box=None, padding=(0, 2), expand=True)
    stats_table.add_column("Stats", justify="center")
    stats_table.add_row(" | ".join(stats_parts))

    layout["footer"].update(Panel(stats_table, border_style="grey50"))


def get_user_selections():
    """Get all user selections before starting the analysis display."""
    # Display ASCII art welcome message
    with open(Path(__file__).parent / "static" / "welcome.txt", "r") as f:
        welcome_ascii = f.read()

    # Create welcome box content
    welcome_content = f"{welcome_ascii}\n"
    welcome_content += "[bold green]TradingAgents: Multi-Agents LLM Financial Trading Framework - CLI[/bold green]\n\n"
    welcome_content += "[bold]Workflow Steps:[/bold]\n"
    welcome_content += "I. Analyst Team → II. Research Team → III. Trader → IV. Risk Management → V. Portfolio Management\n\n"
    welcome_content += (
        "[dim]Built by [Tauric Research](https://github.com/TauricResearch)[/dim]"
    )

    # Create and center the welcome box
    welcome_box = Panel(
        welcome_content,
        border_style="green",
        padding=(1, 2),
        title="Welcome to TradingAgents",
        subtitle="Multi-Agents LLM Financial Trading Framework",
    )
    console.print(Align.center(welcome_box))
    console.print()
    console.print()  # Add vertical space before announcements

    # Fetch and display announcements (silent on failure)
    announcements = fetch_announcements()
    display_announcements(console, announcements)

    # Create a boxed questionnaire for each step
    def create_question_box(title, prompt, default=None):
        box_content = f"[bold]{title}[/bold]\n"
        box_content += f"[dim]{prompt}[/dim]"
        if default:
            box_content += f"\n[dim]Default: {default}[/dim]"
        return Panel(box_content, border_style="blue", padding=(1, 2))

    # Step 1: Ticker symbol
    console.print(
        create_question_box(
            "Step 1: Ticker Symbol",
            "Enter the exact ticker symbol to analyze, including exchange suffix when needed (examples: SPY, CNC.TO, 7203.T, 0700.HK)",
            "SPY",
        )
    )
    selected_ticker = get_ticker()

    # Step 2: Analysis date
    default_date = datetime.datetime.now().strftime("%Y-%m-%d")
    console.print(
        create_question_box(
            "Step 2: Analysis Date",
            "Enter the analysis date (YYYY-MM-DD)",
            default_date,
        )
    )
    analysis_date = get_analysis_date()

    # Step 3: Select analysts
    console.print(
        create_question_box(
            "Step 3: Analysts Team", "Select your LLM analyst agents for the analysis"
        )
    )
    selected_analysts = select_analysts()
    console.print(
        f"[green]Selected analysts:[/green] {', '.join(analyst.value for analyst in selected_analysts)}"
    )

    # Step 4: Research depth
    console.print(
        create_question_box(
            "Step 4: Research Depth", "Select your research depth level"
        )
    )
    selected_research_depth = select_research_depth()

    # Step 5: OpenAI backend
    console.print(
        create_question_box(
            "Step 5: OpenAI backend", "Select which service to talk to"
        )
    )
    selected_llm_provider, backend_url = select_llm_provider()
    
    # Step 6: Thinking agents
    console.print(
        create_question_box(
            "Step 6: Thinking Agents", "Select your thinking agents for analysis"
        )
    )
    selected_shallow_thinker = select_shallow_thinking_agent(selected_llm_provider)
    selected_deep_thinker = select_deep_thinking_agent(selected_llm_provider)

    # Step 7: Provider-specific thinking configuration
    thinking_level = None
    reasoning_effort = None
    anthropic_effort = None

    provider_lower = selected_llm_provider.lower()
    if provider_lower == "google":
        console.print(
            create_question_box(
                "Step 7: Thinking Mode",
                "Configure Gemini thinking mode"
            )
        )
        thinking_level = ask_gemini_thinking_config()
    elif provider_lower == "openai":
        console.print(
            create_question_box(
                "Step 7: Reasoning Effort",
                "Configure OpenAI reasoning effort level"
            )
        )
        reasoning_effort = ask_openai_reasoning_effort()
    elif provider_lower == "anthropic":
        console.print(
            create_question_box(
                "Step 7: Effort Level",
                "Configure Claude effort level"
            )
        )
        anthropic_effort = ask_anthropic_effort()

    return {
        "ticker": selected_ticker,
        "analysis_date": analysis_date,
        "analysts": selected_analysts,
        "research_depth": selected_research_depth,
        "llm_provider": selected_llm_provider.lower(),
        "backend_url": backend_url,
        "shallow_thinker": selected_shallow_thinker,
        "deep_thinker": selected_deep_thinker,
        "google_thinking_level": thinking_level,
        "openai_reasoning_effort": reasoning_effort,
        "anthropic_effort": anthropic_effort,
    }


def get_ticker():
    """Get ticker symbol from user input."""
    return typer.prompt("", default="SPY")


def get_analysis_date():
    """Get the analysis date from user input."""
    while True:
        date_str = typer.prompt(
            "", default=datetime.datetime.now().strftime("%Y-%m-%d")
        )
        try:
            # Validate date format and ensure it's not in the future
            analysis_date = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            if analysis_date.date() > datetime.datetime.now().date():
                console.print("[red]Error: Analysis date cannot be in the future[/red]")
                continue
            return date_str
        except ValueError:
            console.print(
                "[red]Error: Invalid date format. Please use YYYY-MM-DD[/red]"
            )


def save_report_to_disk(final_state, ticker: str, save_path: Path):
    """Save complete analysis report to disk with organized subfolders."""
    save_path.mkdir(parents=True, exist_ok=True)
    sections = []

    # 1. Analysts
    analysts_dir = save_path / "1_analysts"
    analyst_parts = []
    if final_state.get("market_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "market.md").write_text(final_state["market_report"])
        analyst_parts.append(("Market Analyst", final_state["market_report"]))
    if final_state.get("sentiment_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "sentiment.md").write_text(final_state["sentiment_report"])
        analyst_parts.append(("Social Analyst", final_state["sentiment_report"]))
    if final_state.get("news_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "news.md").write_text(final_state["news_report"])
        analyst_parts.append(("News Analyst", final_state["news_report"]))
    if final_state.get("fundamentals_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "fundamentals.md").write_text(final_state["fundamentals_report"])
        analyst_parts.append(("Fundamentals Analyst", final_state["fundamentals_report"]))
    if analyst_parts:
        content = "\n\n".join(f"### {name}\n{text}" for name, text in analyst_parts)
        sections.append(f"## I. Analyst Team Reports\n\n{content}")

    # 2. Research
    if final_state.get("investment_debate_state"):
        research_dir = save_path / "2_research"
        debate = final_state["investment_debate_state"]
        research_parts = []
        if debate.get("bull_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bull.md").write_text(debate["bull_history"])
            research_parts.append(("Bull Researcher", debate["bull_history"]))
        if debate.get("bear_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bear.md").write_text(debate["bear_history"])
            research_parts.append(("Bear Researcher", debate["bear_history"]))
        if debate.get("judge_decision"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "manager.md").write_text(debate["judge_decision"])
            research_parts.append(("Research Manager", debate["judge_decision"]))
        if research_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in research_parts)
            sections.append(f"## II. Research Team Decision\n\n{content}")

    # 3. Trading
    if final_state.get("trader_investment_plan"):
        trading_dir = save_path / "3_trading"
        trading_dir.mkdir(exist_ok=True)
        (trading_dir / "trader.md").write_text(final_state["trader_investment_plan"])
        sections.append(f"## III. Trading Team Plan\n\n### Trader\n{final_state['trader_investment_plan']}")

    # 4. Risk Management
    if final_state.get("risk_debate_state"):
        risk_dir = save_path / "4_risk"
        risk = final_state["risk_debate_state"]
        risk_parts = []
        if risk.get("aggressive_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "aggressive.md").write_text(risk["aggressive_history"])
            risk_parts.append(("Aggressive Analyst", risk["aggressive_history"]))
        if risk.get("conservative_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "conservative.md").write_text(risk["conservative_history"])
            risk_parts.append(("Conservative Analyst", risk["conservative_history"]))
        if risk.get("neutral_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "neutral.md").write_text(risk["neutral_history"])
            risk_parts.append(("Neutral Analyst", risk["neutral_history"]))
        if risk_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in risk_parts)
            sections.append(f"## IV. Risk Management Team Decision\n\n{content}")

        # 5. Portfolio Manager
        if risk.get("judge_decision"):
            portfolio_dir = save_path / "5_portfolio"
            portfolio_dir.mkdir(exist_ok=True)
            (portfolio_dir / "decision.md").write_text(risk["judge_decision"])
            sections.append(f"## V. Portfolio Manager Decision\n\n### Portfolio Manager\n{risk['judge_decision']}")

    # Write consolidated report
    header = f"# Trading Analysis Report: {ticker}\n\nGenerated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    (save_path / "complete_report.md").write_text(header + "\n\n".join(sections))
    return save_path / "complete_report.md"


def display_complete_report(final_state):
    """Display the complete analysis report sequentially (avoids truncation)."""
    console.print()
    console.print(Rule("Complete Analysis Report", style="bold green"))

    # I. Analyst Team Reports
    analysts = []
    if final_state.get("market_report"):
        analysts.append(("Market Analyst", final_state["market_report"]))
    if final_state.get("sentiment_report"):
        analysts.append(("Social Analyst", final_state["sentiment_report"]))
    if final_state.get("news_report"):
        analysts.append(("News Analyst", final_state["news_report"]))
    if final_state.get("fundamentals_report"):
        analysts.append(("Fundamentals Analyst", final_state["fundamentals_report"]))
    if analysts:
        console.print(Panel("[bold]I. Analyst Team Reports[/bold]", border_style="cyan"))
        for title, content in analysts:
            console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

    # II. Research Team Reports
    if final_state.get("investment_debate_state"):
        debate = final_state["investment_debate_state"]
        research = []
        if debate.get("bull_history"):
            research.append(("Bull Researcher", debate["bull_history"]))
        if debate.get("bear_history"):
            research.append(("Bear Researcher", debate["bear_history"]))
        if debate.get("judge_decision"):
            research.append(("Research Manager", debate["judge_decision"]))
        if research:
            console.print(Panel("[bold]II. Research Team Decision[/bold]", border_style="magenta"))
            for title, content in research:
                console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

    # III. Trading Team
    if final_state.get("trader_investment_plan"):
        console.print(Panel("[bold]III. Trading Team Plan[/bold]", border_style="yellow"))
        console.print(Panel(Markdown(final_state["trader_investment_plan"]), title="Trader", border_style="blue", padding=(1, 2)))

    # IV. Risk Management Team
    if final_state.get("risk_debate_state"):
        risk = final_state["risk_debate_state"]
        risk_reports = []
        if risk.get("aggressive_history"):
            risk_reports.append(("Aggressive Analyst", risk["aggressive_history"]))
        if risk.get("conservative_history"):
            risk_reports.append(("Conservative Analyst", risk["conservative_history"]))
        if risk.get("neutral_history"):
            risk_reports.append(("Neutral Analyst", risk["neutral_history"]))
        if risk_reports:
            console.print(Panel("[bold]IV. Risk Management Team Decision[/bold]", border_style="red"))
            for title, content in risk_reports:
                console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

        # V. Portfolio Manager Decision
        if risk.get("judge_decision"):
            console.print(Panel("[bold]V. Portfolio Manager Decision[/bold]", border_style="green"))
            console.print(Panel(Markdown(risk["judge_decision"]), title="Portfolio Manager", border_style="blue", padding=(1, 2)))


def update_research_team_status(status):
    """Update status for research team members (not Trader)."""
    research_team = ["Bull Researcher", "Bear Researcher", "Research Manager"]
    for agent in research_team:
        message_buffer.update_agent_status(agent, status)


# Ordered list of analysts for status transitions
ANALYST_ORDER = ["market", "social", "news", "fundamentals"]
ANALYST_AGENT_NAMES = {
    "market": "Market Analyst",
    "social": "Social Analyst",
    "news": "News Analyst",
    "fundamentals": "Fundamentals Analyst",
}
ANALYST_REPORT_MAP = {
    "market": "market_report",
    "social": "sentiment_report",
    "news": "news_report",
    "fundamentals": "fundamentals_report",
}


def update_analyst_statuses(message_buffer, chunk):
    """Update analyst statuses based on accumulated report state.

    Logic:
    - Store new report content from the current chunk if present
    - Check accumulated report_sections (not just current chunk) for status
    - Analysts with reports = completed
    - First analyst without report = in_progress
    - Remaining analysts without reports = pending
    - When all analysts done, set Bull Researcher to in_progress
    """
    selected = message_buffer.selected_analysts
    found_active = False

    for analyst_key in ANALYST_ORDER:
        if analyst_key not in selected:
            continue

        agent_name = ANALYST_AGENT_NAMES[analyst_key]
        report_key = ANALYST_REPORT_MAP[analyst_key]

        # Capture new report content from current chunk
        if chunk.get(report_key):
            message_buffer.update_report_section(report_key, chunk[report_key])

        # Determine status from accumulated sections, not just current chunk
        has_report = bool(message_buffer.report_sections.get(report_key))

        if has_report:
            message_buffer.update_agent_status(agent_name, "completed")
        elif not found_active:
            message_buffer.update_agent_status(agent_name, "in_progress")
            found_active = True
        else:
            message_buffer.update_agent_status(agent_name, "pending")

    # When all analysts complete, transition research team to in_progress
    if not found_active and selected:
        if message_buffer.agent_status.get("Bull Researcher") == "pending":
            message_buffer.update_agent_status("Bull Researcher", "in_progress")

def extract_content_string(content):
    """Extract string content from various message formats.
    Returns None if no meaningful text content is found.
    """
    import ast

    def is_empty(val):
        """Check if value is empty using Python's truthiness."""
        if val is None or val == '':
            return True
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return True
            try:
                return not bool(ast.literal_eval(s))
            except (ValueError, SyntaxError):
                return False  # Can't parse = real text
        return not bool(val)

    if is_empty(content):
        return None

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, dict):
        text = content.get('text', '')
        return text.strip() if not is_empty(text) else None

    if isinstance(content, list):
        text_parts = [
            item.get('text', '').strip() if isinstance(item, dict) and item.get('type') == 'text'
            else (item.strip() if isinstance(item, str) else '')
            for item in content
        ]
        result = ' '.join(t for t in text_parts if t and not is_empty(t))
        return result if result else None

    return str(content).strip() if not is_empty(content) else None


def classify_message_type(message) -> tuple[str, str | None]:
    """Classify LangChain message into display type and extract content.

    Returns:
        (type, content) - type is one of: User, Agent, Data, Control
                        - content is extracted string or None
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    content = extract_content_string(getattr(message, 'content', None))

    if isinstance(message, HumanMessage):
        if content and content.strip() == "Continue":
            return ("Control", content)
        return ("User", content)

    if isinstance(message, ToolMessage):
        return ("Data", content)

    if isinstance(message, AIMessage):
        return ("Agent", content)

    # Fallback for unknown types
    return ("System", content)


def format_tool_args(args, max_length=80) -> str:
    """Format tool arguments for terminal display."""
    result = str(args)
    if len(result) > max_length:
        return result[:max_length - 3] + "..."
    return result

def run_analysis():
    _normalize_proxy_environment()

    # First get all user selections
    selections = get_user_selections()
    runtime_settings = load_runtime_settings()
    configured_model = str(runtime_settings.get("model") or "")

    if runtime_settings.get("api_key"):
        os.environ["OPENAI_API_KEY"] = str(runtime_settings["api_key"])
    if selections.get("backend_url"):
        os.environ["OPENAI_BASE_URL"] = str(selections["backend_url"])

    if (
        selections.get("llm_provider", "").lower() == "openai"
        and not is_official_openai_base_url(str(selections.get("backend_url") or ""))
        and configured_model
    ):
        selections["shallow_thinker"] = configured_model
        selections["deep_thinker"] = configured_model
        console.print(
            f"[dim]Configured gateway detected. Using configured model for both thinking agents: {configured_model}[/dim]"
        )

    # Create config with selected research depth
    config = DEFAULT_CONFIG.copy()
    config["max_debate_rounds"] = selections["research_depth"]
    config["max_risk_discuss_rounds"] = selections["research_depth"]
    config["quick_think_llm"] = selections["shallow_thinker"]
    config["deep_think_llm"] = selections["deep_thinker"]
    config["backend_url"] = selections["backend_url"]
    config["llm_provider"] = selections["llm_provider"].lower()
    # Provider-specific thinking configuration
    config["google_thinking_level"] = selections.get("google_thinking_level")
    config["openai_reasoning_effort"] = selections.get("openai_reasoning_effort")
    config["anthropic_effort"] = selections.get("anthropic_effort")
    if runtime_settings.get("alpha_vantage_min_interval_seconds") is not None:
        config["alpha_vantage_min_interval_seconds"] = float(
            runtime_settings["alpha_vantage_min_interval_seconds"]
        )

    # Create stats callback handler for tracking LLM/tool calls
    stats_handler = StatsCallbackHandler()

    # Normalize analyst selection to predefined order (selection is a 'set', order is fixed)
    selected_set = {analyst.value for analyst in selections["analysts"]}
    selected_analyst_keys = [a for a in ANALYST_ORDER if a in selected_set]

    # Initialize the graph with callbacks bound to LLMs
    graph = TradingAgentsGraph(
        selected_analyst_keys,
        config=config,
        debug=True,
        callbacks=[stats_handler],
    )

    # Initialize message buffer with selected analysts
    message_buffer.init_for_analysis(selected_analyst_keys)

    # Track start time for elapsed display
    start_time = time.time()

    # Create result directory
    results_dir = Path(config["results_dir"]) / selections["ticker"] / selections["analysis_date"]
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir = results_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "message_tool.log"
    log_file.touch(exist_ok=True)

    def _compact_log_content(content: str) -> str:
        compact = content.replace("\n", " ").strip()
        if len(compact) <= MAX_LOG_CONTENT_CHARS:
            return compact
        return compact[:MAX_LOG_CONTENT_CHARS] + " ...[truncated]"

    def save_message_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, message_type, content = obj.messages[-1]
            with open(log_file, "a") as f:
                f.write(f"{timestamp} [{message_type}] {_compact_log_content(content)}\n")
        return wrapper
    
    def save_tool_call_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, tool_name, args = obj.tool_calls[-1]
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
            with open(log_file, "a") as f:
                f.write(f"{timestamp} [Tool Call] {tool_name}({args_str})\n")
        return wrapper

    def save_report_section_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(section_name, content):
            func(section_name, content)
            if section_name in obj.report_sections and obj.report_sections[section_name] is not None:
                content = obj.report_sections[section_name]
                if content:
                    file_name = f"{section_name}.md"
                    text = "\n".join(str(item) for item in content) if isinstance(content, list) else content
                    with open(report_dir / file_name, "w") as f:
                        f.write(text)
        return wrapper

    message_buffer.add_message = save_message_decorator(message_buffer, "add_message")
    message_buffer.add_tool_call = save_tool_call_decorator(message_buffer, "add_tool_call")
    message_buffer.update_report_section = save_report_section_decorator(message_buffer, "update_report_section")

    # Now start the display layout
    layout = create_layout()

    with Live(layout, refresh_per_second=4) as live:
        # Initial display
        update_display(layout, stats_handler=stats_handler, start_time=start_time)

        # Add initial messages
        message_buffer.add_message("System", f"Selected ticker: {selections['ticker']}")
        message_buffer.add_message(
            "System", f"Analysis date: {selections['analysis_date']}"
        )
        message_buffer.add_message(
            "System",
            f"Selected analysts: {', '.join(analyst.value for analyst in selections['analysts'])}",
        )
        update_display(layout, stats_handler=stats_handler, start_time=start_time)

        # Update agent status to in_progress for the first analyst
        first_analyst = f"{selections['analysts'][0].value.capitalize()} Analyst"
        message_buffer.update_agent_status(first_analyst, "in_progress")
        update_display(layout, stats_handler=stats_handler, start_time=start_time)

        # Create spinner text
        spinner_text = (
            f"Analyzing {selections['ticker']} on {selections['analysis_date']}..."
        )
        update_display(layout, spinner_text, stats_handler=stats_handler, start_time=start_time)

        # Initialize state and get graph args with callbacks
        init_agent_state = graph.propagator.create_initial_state(
            selections["ticker"], selections["analysis_date"]
        )
        # Pass callbacks to graph config for tool execution tracking
        # (LLM tracking is handled separately via LLM constructor)
        args = graph.propagator.get_graph_args(callbacks=[stats_handler])

        # Stream the analysis
        trace = []
        for chunk in graph.graph.stream(init_agent_state, **args):
            # Process messages if present (skip duplicates via message ID)
            if len(chunk["messages"]) > 0:
                last_message = chunk["messages"][-1]
                msg_id = getattr(last_message, "id", None)

                if msg_id != message_buffer._last_message_id:
                    message_buffer._last_message_id = msg_id

                    # Add message to buffer
                    msg_type, content = classify_message_type(last_message)
                    if content and content.strip():
                        message_buffer.add_message(msg_type, content)

                    # Handle tool calls
                    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                        for tool_call in last_message.tool_calls:
                            if isinstance(tool_call, dict):
                                message_buffer.add_tool_call(
                                    tool_call["name"], tool_call["args"]
                                )
                            else:
                                message_buffer.add_tool_call(tool_call.name, tool_call.args)

            # Update analyst statuses based on report state (runs on every chunk)
            update_analyst_statuses(message_buffer, chunk)

            # Research Team - Handle Investment Debate State
            if chunk.get("investment_debate_state"):
                debate_state = chunk["investment_debate_state"]
                bull_hist = debate_state.get("bull_history", "").strip()
                bear_hist = debate_state.get("bear_history", "").strip()
                judge = debate_state.get("judge_decision", "").strip()

                # Only update status when there's actual content
                if bull_hist or bear_hist:
                    update_research_team_status("in_progress")
                if bull_hist:
                    message_buffer.update_report_section(
                        "investment_plan", f"### Bull Researcher Analysis\n{bull_hist}"
                    )
                if bear_hist:
                    message_buffer.update_report_section(
                        "investment_plan", f"### Bear Researcher Analysis\n{bear_hist}"
                    )
                if judge:
                    message_buffer.update_report_section(
                        "investment_plan", f"### Research Manager Decision\n{judge}"
                    )
                    update_research_team_status("completed")
                    message_buffer.update_agent_status("Trader", "in_progress")

            # Trading Team
            if chunk.get("trader_investment_plan"):
                message_buffer.update_report_section(
                    "trader_investment_plan", chunk["trader_investment_plan"]
                )
                if message_buffer.agent_status.get("Trader") != "completed":
                    message_buffer.update_agent_status("Trader", "completed")
                    message_buffer.update_agent_status("Aggressive Analyst", "in_progress")

            # Risk Management Team - Handle Risk Debate State
            if chunk.get("risk_debate_state"):
                risk_state = chunk["risk_debate_state"]
                agg_hist = risk_state.get("aggressive_history", "").strip()
                con_hist = risk_state.get("conservative_history", "").strip()
                neu_hist = risk_state.get("neutral_history", "").strip()
                judge = risk_state.get("judge_decision", "").strip()

                if agg_hist:
                    if message_buffer.agent_status.get("Aggressive Analyst") != "completed":
                        message_buffer.update_agent_status("Aggressive Analyst", "in_progress")
                    message_buffer.update_report_section(
                        "final_trade_decision", f"### Aggressive Analyst Analysis\n{agg_hist}"
                    )
                if con_hist:
                    if message_buffer.agent_status.get("Conservative Analyst") != "completed":
                        message_buffer.update_agent_status("Conservative Analyst", "in_progress")
                    message_buffer.update_report_section(
                        "final_trade_decision", f"### Conservative Analyst Analysis\n{con_hist}"
                    )
                if neu_hist:
                    if message_buffer.agent_status.get("Neutral Analyst") != "completed":
                        message_buffer.update_agent_status("Neutral Analyst", "in_progress")
                    message_buffer.update_report_section(
                        "final_trade_decision", f"### Neutral Analyst Analysis\n{neu_hist}"
                    )
                if judge:
                    if message_buffer.agent_status.get("Portfolio Manager") != "completed":
                        message_buffer.update_agent_status("Portfolio Manager", "in_progress")
                        message_buffer.update_report_section(
                            "final_trade_decision", f"### Portfolio Manager Decision\n{judge}"
                        )
                        message_buffer.update_agent_status("Aggressive Analyst", "completed")
                        message_buffer.update_agent_status("Conservative Analyst", "completed")
                        message_buffer.update_agent_status("Neutral Analyst", "completed")
                        message_buffer.update_agent_status("Portfolio Manager", "completed")

            # Update the display
            update_display(layout, stats_handler=stats_handler, start_time=start_time)

            trace.append(chunk)

        # Get final state and decision
        final_state = trace[-1]
        decision = graph.process_signal(final_state["final_trade_decision"])

        # Update all agent statuses to completed
        for agent in message_buffer.agent_status:
            message_buffer.update_agent_status(agent, "completed")

        message_buffer.add_message(
            "System", f"Completed analysis for {selections['analysis_date']}"
        )

        # Update final report sections
        for section in message_buffer.report_sections.keys():
            if section in final_state:
                message_buffer.update_report_section(section, final_state[section])

        update_display(layout, stats_handler=stats_handler, start_time=start_time)

    # Post-analysis prompts (outside Live context for clean interaction)
    console.print("\n[bold cyan]Analysis Complete![/bold cyan]\n")

    # Prompt to save report
    save_choice = typer.prompt("Save report?", default="Y").strip().upper()
    if save_choice in ("Y", "YES", ""):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = Path.cwd() / "reports" / f"{selections['ticker']}_{timestamp}"
        save_path_str = typer.prompt(
            "Save path (press Enter for default)",
            default=str(default_path)
        ).strip()
        save_path = Path(save_path_str)
        try:
            report_file = save_report_to_disk(final_state, selections["ticker"], save_path)
            console.print(f"\n[green]✓ Report saved to:[/green] {save_path.resolve()}")
            console.print(f"  [dim]Complete report:[/dim] {report_file.name}")
        except Exception as e:
            console.print(f"[red]Error saving report: {e}[/red]")

    # Prompt to display full report
    display_choice = typer.prompt("\nDisplay full report on screen?", default="Y").strip().upper()
    if display_choice in ("Y", "YES", ""):
        display_complete_report(final_state)


@app.command()
def analyze():
    run_analysis()


@app.command("paper-once")
def paper_once(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date in YYYY-MM-DD format",
    ),
    cash: float = typer.Option(100000.0, help="Starting cash for the paper account"),
    output_dir: str = typer.Option("./paper_runs/latest", help="Directory for paper-run artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational smoke runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    allow_rerun: bool = typer.Option(False, help="Allow overwriting an already-completed trade date"),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Run one local paper-trading cycle using the current research graph."""
    result = run_paper_once(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        allow_rerun=allow_rerun,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
        trade_date=trade_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
    )
    console.print(Panel(f"Paper run completed for {trade_date}", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Signal errors: {result['signal_errors']}")
    console.print(f"Signal sources: {result['signal_sources']}")
    console.print(f"Signal runtime: {result.get('signal_runtime', {})}")
    if (result.get("signal_runtime", {}) or {}).get("execution_profile_summary"):
        console.print(
            f"Execution profile: {result['signal_runtime']['execution_profile_summary']}"
        )
    console.print(f"Risk runtime: {result.get('risk_runtime', {})}")
    console.print(f"Status: {result['status']}")
    if result["runtime_error"]:
        console.print(f"Runtime error: {result['runtime_error']}")
    if result["result"] is not None:
        console.print(f"Report path: {result['result'].report_path}")


@app.command("paper-batch")
def paper_batch(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="End date in YYYY-MM-DD format"),
    cash: float = typer.Option(100000.0, help="Starting cash for the paper account"),
    output_dir: str = typer.Option("./paper_runs/batch", help="Directory for paper-batch artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Run paper trading over a historical date range and accumulate results."""
    result = run_paper_batch(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel(f"Paper batch completed for {start_date} -> {end_date}", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Summary path: {result['summary_path']}")
    console.print(f"Batch status: {result['summary']['status']}")
    console.print(f"Signal source summary: {result['summary']['signal_source_summary']}")
    console.print(f"Snapshot cache summary: {result['summary']['snapshot_cache_status_summary']}")
    console.print(
        f"Avg signal generation seconds: {result['summary']['avg_signal_generation_duration_seconds']:.3f}"
    )
    console.print(f"Primary signals: {result['summary']['total_primary_signal_count']}")
    console.print(f"Fallback signals: {result['summary']['total_fallback_signal_count']}")
    console.print(
        f"Signal pipeline summary: {result['summary'].get('signal_pipeline_summary', {})}"
    )
    console.print(
        f"Execution profile summary: {result['summary'].get('execution_profile_summary', {})}"
    )
    console.print(
        f"Learning artifacts: {result.get('learning_artifact_paths', {})}"
    )
    console.print(f"Completed days: {result['summary']['completed_count']}")
    console.print(f"Errored days: {result['summary']['error_count']}")
    if result["summary"].get("warning"):
        console.print(f"Warning: {result['summary']['warning']}")


@app.command("paper-batch-isolated-learning")
def paper_batch_isolated_learning(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list, e.g. NVDA,MSFT"),
    tickers_file: str = typer.Option(
        "",
        help="Optional path to a newline/comma-separated ticker file; can be combined with --tickers",
    ),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="End date in YYYY-MM-DD format"),
    cash: float = typer.Option(100000.0, help="Starting cash for the paper account"),
    output_dir: str = typer.Option(
        "./paper_runs/isolated_learning_batch",
        help="Directory for isolated paper-batch artifacts",
    ),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    adaptive_universe: Optional[bool] = typer.Option(
        None,
        help="Expand the watchlist from a broader universe using point-in-time prefiltering",
    ),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
    seed_current_models: bool = typer.Option(
        True,
        help="Seed the isolated learning_store with the current champion/challenger models before replay.",
    ),
    seed_model_path: str = typer.Option(
        "",
        help="Optional explicit champion model seed path for the isolated learning_store",
    ),
    seed_challenger_path: str = typer.Option(
        "",
        help="Optional explicit challenger model seed path for the isolated learning_store",
    ),
    refresh_learning_after_run: bool = typer.Option(
        False,
        help="Refresh labels/models inside the isolated learning_store after replay; disabled by default for strict A/B reproducibility",
    ),
):
    """Run paper trading with learning enabled but isolated to an output-local learning_store."""
    result = run_paper_batch_isolated_learning(
        tickers=resolve_ticker_inputs(
            raw_tickers=tickers,
            tickers_file=Path(tickers_file) if tickers_file else None,
        ),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
        seed_current_models=seed_current_models,
        seed_model_path=Path(seed_model_path) if seed_model_path else None,
        seed_challenger_path=Path(seed_challenger_path) if seed_challenger_path else None,
        refresh_learning_after_run=refresh_learning_after_run,
    )
    console.print(Panel(f"Isolated paper batch completed for {start_date} -> {end_date}", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Summary path: {result['summary_path']}")
    console.print(f"Batch status: {result['summary']['status']}")
    console.print(f"Signal source summary: {result['summary']['signal_source_summary']}")
    console.print(
        f"Learning artifacts: {result.get('learning_artifact_paths', {})}"
    )
    console.print(
        f"Isolated learning store: {result.get('isolated_learning_artifacts', {})}"
    )
    console.print(f"Completed days: {result['summary']['completed_count']}")
    console.print(f"Errored days: {result['summary']['error_count']}")


@app.command("learning-effect")
def learning_effect(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list, e.g. NVDA,MSFT"),
    tickers_file: str = typer.Option(
        "",
        help="Optional path to a newline/comma-separated ticker file; can be combined with --tickers",
    ),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="End date in YYYY-MM-DD format"),
    cash: float = typer.Option(100000.0, help="Starting cash for each comparison run"),
    output_dir: str = typer.Option("./results/learning/effect", help="Directory for learning effect artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
    seed_current_models: bool = typer.Option(
        True,
        help="Seed the isolated evaluation with the current champion/challenger models before running learning-on.",
    ),
):
    """Compare sample-out paper performance with learning disabled vs enabled."""
    result = run_learning_effect_evaluation(
        tickers=resolve_ticker_inputs(
            raw_tickers=tickers,
            tickers_file=Path(tickers_file) if tickers_file else None,
        ),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
        seed_current_models=seed_current_models,
    )
    report = result["report"]
    comparison = report["comparison"]
    console.print(Panel("Learning Effect", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Report path: {result['report_path']}")
    console.print(f"Baseline output: {result['baseline_output_dir']}")
    console.print(f"Learning output: {result['learning_output_dir']}")
    console.print(f"Verdict: {comparison['verdict']}")
    console.print(f"Recommendation: {comparison['recommendation']}")
    console.print(f"Delta: {comparison['delta']}")
    console.print(
        f"Seeded model available: {report['isolated_learning_artifacts']['seeded_model_available']}"
    )
    console.print(f"Learning model-loaded runs: {comparison['learning_model_loaded_runs']}")
    console.print(f"Learning prediction count: {comparison['learning_prediction_count']}")
    console.print(f"Learning adjusted count: {comparison['learning_adjusted_count']}")


@app.command("learning-model-compare")
def learning_model_compare(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list, e.g. NVDA,MSFT"),
    tickers_file: str = typer.Option(
        "",
        help="Optional path to a newline/comma-separated ticker file; can be combined with --tickers",
    ),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="End date in YYYY-MM-DD format"),
    cash: float = typer.Option(100000.0, help="Starting cash for each comparison run"),
    output_dir: str = typer.Option("./results/learning/model_compare", help="Directory for model comparison artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    baseline_model_path: str = typer.Option(
        "",
        help="Optional baseline model JSON path; defaults to the current champion model",
    ),
    candidate_model_path: str = typer.Option(
        "",
        help="Optional candidate model JSON path; defaults to the current challenger model",
    ),
    baseline_label: str = typer.Option("champion", help="Label for the baseline model in the report"),
    candidate_label: str = typer.Option("challenger", help="Label for the candidate model in the report"),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Compare two learning models on the same historical paper-trading window."""
    result = run_learning_model_comparison(
        tickers=resolve_ticker_inputs(
            raw_tickers=tickers,
            tickers_file=Path(tickers_file) if tickers_file else None,
        ),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        baseline_model_path=Path(baseline_model_path) if baseline_model_path else None,
        candidate_model_path=Path(candidate_model_path) if candidate_model_path else None,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    report = result["report"]
    comparison = report["comparison"]
    console.print(Panel("Learning Model Compare", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Report path: {result['report_path']}")
    console.print(f"Baseline output: {result['baseline_output_dir']}")
    console.print(f"Candidate output: {result['candidate_output_dir']}")
    console.print(f"Verdict: {comparison['verdict']}")
    console.print(f"Recommendation: {comparison['recommendation']}")
    console.print(f"Delta: {comparison['delta']}")
    console.print(f"Baseline model-loaded runs: {comparison['baseline_model_loaded_runs']}")
    console.print(f"Candidate model-loaded runs: {comparison['candidate_model_loaded_runs']}")
    console.print(f"Baseline prediction count: {comparison['baseline_prediction_count']}")
    console.print(f"Candidate prediction count: {comparison['candidate_prediction_count']}")


@app.command("auto-optimize")
def auto_optimize(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Base analyst list used for default candidate generation"),
    start_date: str = typer.Option(..., help="Optimization start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="Optimization end date in YYYY-MM-DD format"),
    cash: float = typer.Option(100000.0, help="Starting cash for each candidate batch run"),
    output_dir: str = typer.Option("./results/optimizer/latest", help="Directory for optimizer artifacts"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    train_size: int = typer.Option(10, help="Walk-forward train window length in executable trade dates"),
    validation_size: int = typer.Option(5, help="Walk-forward validation window length in executable trade dates"),
    test_size: int = typer.Option(5, help="Walk-forward test window length in executable trade dates"),
    step_size: int = typer.Option(5, help="Walk-forward step size in executable trade dates"),
    train_validation_gap: int = typer.Option(
        0,
        help="Optional embargo gap between train and validation windows in executable trade dates",
    ),
    validation_test_gap: int = typer.Option(
        0,
        help="Optional embargo gap between validation and test windows in executable trade dates",
    ),
    candidate_catalog_path: str = typer.Option(
        "",
        help="Optional JSON catalog of candidate strategy profiles; defaults to the built-in candidate set",
    ),
    promote_path: str = typer.Option(
        "./results/optimizer/latest_strategy_profile.json",
        help="Optional promoted strategy profile output path; written only when the champion clears promotion gates",
    ),
):
    """Run walk-forward candidate evaluation and optionally promote the champion strategy profile."""
    result = run_auto_strategy_optimization(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        starting_cash=cash,
        output_dir=Path(output_dir),
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
        step_size=step_size,
        train_validation_gap=train_validation_gap,
        validation_test_gap=validation_test_gap,
        candidate_catalog_path=Path(candidate_catalog_path) if candidate_catalog_path else None,
        promote_path=Path(promote_path) if promote_path else None,
    )
    report = result["report"]
    console.print(Panel("Auto Optimize", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Report path: {result['report_path']}")
    console.print(f"Trade dates: {report['trade_date_count']}")
    console.print(f"Windows: {report['window_count']}")
    console.print(f"Candidates: {report['candidate_count']}")
    console.print(f"Ranking: {report['ranking']}")
    console.print(f"Mainline-ready candidates: {report.get('mainline_ready_candidate_count')}")
    champion_selection = dict(report.get("champion_selection") or {})
    if champion_selection:
        console.print(
            f"Champion selection policy: {champion_selection.get('policy')} used_mainline_ready_pool={champion_selection.get('used_mainline_ready_pool')}"
        )
    champion_mainline = dict(report.get("champion_mainline_readiness") or {})
    if champion_mainline:
        console.print(
            f"Champion mainline ready: {champion_mainline.get('ready_for_mainline_promotion')} blockers={((champion_mainline.get('gate') or {}).get('blockers'))}"
        )
    console.print(f"Champion profile: {result['champion_strategy_profile_path']}")
    console.print(f"Promoted profile: {result['promoted_strategy_profile_path']}")
    console.print(f"Promotion performed: {report['promotion_performed']}")


@app.command("learning-status")
def learning_status(
    experience_db_path: str = typer.Option(
        "",
        help="Optional experience DB path; falls back to TRADINGAGENTS_EXPERIENCE_DB_PATH or the default store",
    ),
    meta_model_path: str = typer.Option(
        "",
        help="Optional meta model JSON path; falls back to TRADINGAGENTS_META_MODEL_PATH or the default model",
    ),
):
    """Show accumulated learning samples and the current trained meta-model state."""
    result = build_learning_status(
        experience_db_path=Path(experience_db_path) if experience_db_path else None,
        meta_model_path=Path(meta_model_path) if meta_model_path else None,
    )
    console.print(Panel("Learning Status", border_style="green"))
    console.print(f"Experience DB: {result['experience_db_path']}")
    console.print(f"Meta model: {result['meta_model_path']}")
    console.print(f"Experience summary: {result['experience_summary']}")
    console.print(f"Model available: {result['model_available']}")
    if result.get("model"):
        console.print(f"Model: {result['model']}")


@app.command("learning-refresh")
def learning_refresh(
    experience_db_path: str = typer.Option(
        "",
        help="Optional experience DB path; falls back to TRADINGAGENTS_EXPERIENCE_DB_PATH or the default store",
    ),
    meta_model_path: str = typer.Option(
        "",
        help="Optional meta model JSON path; falls back to TRADINGAGENTS_META_MODEL_PATH or the default model",
    ),
    minimum_sample_count: int = typer.Option(20, help="Minimum labeled sample count before writing a model"),
    horizon_days: int = typer.Option(5, help="Forward labeling horizon in trading days"),
    promotion_gate_tickers: str = typer.Option(
        "",
        help="Optional comma-separated ticker list for sample-out promotion gating, e.g. NVDA,MSFT",
    ),
    promotion_gate_tickers_file: str = typer.Option(
        "",
        help="Optional ticker file for sample-out promotion gating; can be combined with --promotion-gate-tickers",
    ),
    promotion_gate_analysts: str = typer.Option(
        "market,news",
        help="Comma-separated analyst list for sample-out promotion gating",
    ),
    promotion_gate_start_date: str = typer.Option(
        "",
        help="Optional holdout start date in YYYY-MM-DD format for sample-out promotion gating",
    ),
    promotion_gate_end_date: str = typer.Option(
        "",
        help="Optional holdout end date in YYYY-MM-DD format for sample-out promotion gating",
    ),
    promotion_gate_cash: float = typer.Option(
        100000.0,
        help="Starting cash for the sample-out promotion gate comparison runs",
    ),
    promotion_gate_output_dir: str = typer.Option(
        "",
        help="Optional output directory for sample-out promotion gate artifacts",
    ),
    promotion_gate_fast: bool = typer.Option(
        True,
        help="Use compressed graph execution for sample-out promotion gating",
    ),
    promotion_gate_signal_timeout: int = typer.Option(
        180,
        help="Per-ticker signal generation timeout in seconds for sample-out promotion gating",
    ),
    promotion_gate_signal_max_concurrency: int = typer.Option(
        4,
        help="Max concurrent ticker signal jobs for sample-out promotion gating",
    ),
    promotion_gate_pipeline_prefetch_workers: int = typer.Option(
        4,
        help="Max in-flight prefetched trade dates for sample-out promotion gating",
    ),
    promotion_gate_strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path for sample-out promotion gating",
    ),
    promotion_gate_batch_days: int = typer.Option(
        0,
        help="Optional calendar batch size for multi-window sample-out gating (0 = use one window)",
    ),
    promotion_gate_max_batches: int = typer.Option(
        0,
        help="Optional cap on sample-out gate windows to evaluate (0 = all windows)",
    ),
    promotion_gate_minimum_pass_windows: int = typer.Option(
        1,
        help="Required number of consecutive passing sample-out windows before promotion is allowed",
    ),
    promotion_gate_min_aggregate_after_cost_excess_return: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["min_aggregate_after_cost_excess_return"],
        help="Minimum weighted average after-cost excess return required across all promotion-gate windows",
    ),
    promotion_gate_min_aggregate_stressed_after_cost_excess_return: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["min_aggregate_stressed_after_cost_excess_return"],
        help="Minimum weighted average stressed after-cost excess return required across all promotion-gate windows",
    ),
    promotion_gate_max_aggregate_avg_daily_turnover_ratio: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["max_aggregate_avg_daily_turnover_ratio"],
        help="Maximum weighted average daily turnover ratio allowed across all promotion-gate windows",
    ),
    promotion_gate_min_aggregate_days_with_executions: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["min_aggregate_days_with_executions"],
        help="Minimum weighted average executed trading days required across all promotion-gate windows; defaults to the mainline threshold",
    ),
    promotion_gate_min_aggregate_avg_gross_exposure_ratio: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["min_aggregate_avg_gross_exposure_ratio"],
        help="Minimum weighted average gross exposure ratio required across all promotion-gate windows; defaults to the mainline threshold",
    ),
    promotion_gate_max_aggregate_false_breakout_rate: float = typer.Option(
        _MAINLINE_PROMOTION_GATE_DEFAULTS["max_aggregate_false_breakout_rate"],
        help="Maximum weighted average false-breakout rate allowed across all promotion-gate windows; defaults to the mainline threshold",
    ),
    promotion_gate_required_regimes: str = typer.Option(
        "",
        help="Optional comma-separated regime keys that must appear in sample-out windows, e.g. bull,bear,high_volatility",
    ),
):
    """Backfill labels for matured experiences and retrain the trend meta-model."""
    promotion_gate = None
    gate_requested = any(
        [
            promotion_gate_tickers.strip(),
            promotion_gate_tickers_file.strip(),
            promotion_gate_start_date.strip(),
            promotion_gate_end_date.strip(),
            promotion_gate_output_dir.strip(),
            promotion_gate_strategy_profile_path.strip(),
            promotion_gate_batch_days > 0,
            promotion_gate_max_batches > 0,
            promotion_gate_minimum_pass_windows != 1,
        ]
    )
    if gate_requested:
        if not promotion_gate_start_date.strip():
            raise typer.BadParameter(
                "promotion_gate_start_date is required when sample-out promotion gating is enabled."
            )
        if not promotion_gate_end_date.strip():
            raise typer.BadParameter(
                "promotion_gate_end_date is required when sample-out promotion gating is enabled."
            )
        if promotion_gate_minimum_pass_windows <= 0:
            raise typer.BadParameter(
                "promotion_gate_minimum_pass_windows must be positive."
            )
        if promotion_gate_batch_days < 0:
            raise typer.BadParameter("promotion_gate_batch_days must be non-negative.")
        if promotion_gate_max_batches < 0:
            raise typer.BadParameter("promotion_gate_max_batches must be non-negative.")
        if promotion_gate_minimum_pass_windows > 1 and promotion_gate_batch_days == 0:
            raise typer.BadParameter(
                "promotion_gate_batch_days must be set when promotion_gate_minimum_pass_windows is greater than 1."
            )
        promotion_gate = LearningPromotionGateConfig(
            tickers=resolve_ticker_inputs(
                raw_tickers=promotion_gate_tickers,
                tickers_file=Path(promotion_gate_tickers_file) if promotion_gate_tickers_file else None,
            ),
            selected_analysts=parse_analyst_list(promotion_gate_analysts),
            start_date=promotion_gate_start_date,
            end_date=promotion_gate_end_date,
            starting_cash=promotion_gate_cash,
            fast_mode=promotion_gate_fast,
            per_ticker_timeout_seconds=promotion_gate_signal_timeout,
            signal_max_concurrency=promotion_gate_signal_max_concurrency,
            pipeline_prefetch_workers=promotion_gate_pipeline_prefetch_workers,
            strategy_profile_path=(
                Path(promotion_gate_strategy_profile_path)
                if promotion_gate_strategy_profile_path
                else None
            ),
            output_dir=Path(promotion_gate_output_dir) if promotion_gate_output_dir else None,
            batch_days=promotion_gate_batch_days or None,
            max_batches=promotion_gate_max_batches or None,
            minimum_pass_windows=promotion_gate_minimum_pass_windows,
            min_aggregate_after_cost_excess_return=promotion_gate_min_aggregate_after_cost_excess_return,
            min_aggregate_stressed_after_cost_excess_return=promotion_gate_min_aggregate_stressed_after_cost_excess_return,
            max_aggregate_avg_daily_turnover_ratio=promotion_gate_max_aggregate_avg_daily_turnover_ratio,
            min_aggregate_days_with_executions=(
                promotion_gate_min_aggregate_days_with_executions
                if promotion_gate_min_aggregate_days_with_executions > 0
                else None
            ),
            min_aggregate_avg_gross_exposure_ratio=(
                promotion_gate_min_aggregate_avg_gross_exposure_ratio
                if promotion_gate_min_aggregate_avg_gross_exposure_ratio > 0
                else None
            ),
            max_aggregate_false_breakout_rate=(
                promotion_gate_max_aggregate_false_breakout_rate
                if promotion_gate_max_aggregate_false_breakout_rate >= 0
                else None
            ),
            required_regime_keys=tuple(
                item.strip().lower()
                for item in promotion_gate_required_regimes.split(",")
                if item.strip()
            ),
        )
    result = refresh_learning_artifacts(
        experience_db_path=Path(experience_db_path) if experience_db_path else None,
        meta_model_path=Path(meta_model_path) if meta_model_path else None,
        minimum_sample_count=minimum_sample_count,
        horizon_days=horizon_days,
        promotion_gate=promotion_gate,
    )
    console.print(Panel("Learning Refresh", border_style="green"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("learning-bootstrap")
def learning_bootstrap(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list used for historical bootstrap"),
    tickers_file: str = typer.Option(
        "",
        help="Optional path to a newline/comma-separated ticker file; can be combined with --tickers",
    ),
    analysts: str = typer.Option("market,news,fundamentals", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Bootstrap start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="Bootstrap end date in YYYY-MM-DD format"),
    output_dir: str = typer.Option("./results/learning/bootstrap", help="Directory for bootstrap artifacts"),
    fast: bool = typer.Option(True, help="Use compressed graph execution during bootstrap"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    minimum_sample_count: int = typer.Option(20, help="Minimum labeled sample count before writing a model"),
    horizons: str = typer.Option("3,5,10", help="Comma-separated forward label horizons"),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
    use_existing_model_overlay: bool = typer.Option(
        False,
        help="Apply the current champion model while bootstrapping; disabled by default to avoid self-distillation bias",
    ),
):
    """Bootstrap learning samples from historical replay without waiting for live time to pass."""
    result = run_learning_bootstrap(
        tickers=resolve_ticker_inputs(
            raw_tickers=tickers,
            tickers_file=Path(tickers_file) if tickers_file else None,
        ),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        minimum_sample_count=minimum_sample_count,
        horizon_days=parse_int_list(horizons),
        use_existing_model_overlay=use_existing_model_overlay,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel("Learning Bootstrap", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Report path: {result['report_path']}")
    console.print(f"Status: {result['summary']['status']}")
    console.print(f"Trade dates: {len(result['summary']['trade_dates'])}")
    console.print(f"Completed runs: {result['summary']['completed_count']}")
    console.print(f"Errored runs: {result['summary']['error_count']}")
    console.print(f"Signal source summary: {result['summary']['signal_source_summary']}")
    console.print(f"Learning artifacts: {result['learning_artifact_paths']}")


@app.command("learning-bootstrap-batches")
def learning_bootstrap_batches(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list used for historical bootstrap"),
    tickers_file: str = typer.Option(
        "",
        help="Optional path to a newline/comma-separated ticker file; can be combined with --tickers",
    ),
    analysts: str = typer.Option("market,news,fundamentals", help="Comma-separated analyst list"),
    start_date: str = typer.Option(..., help="Bootstrap start date in YYYY-MM-DD format"),
    end_date: str = typer.Option(..., help="Bootstrap end date in YYYY-MM-DD format"),
    output_dir: str = typer.Option("./results/learning/bootstrap_batches", help="Directory for batched bootstrap artifacts"),
    fast: bool = typer.Option(True, help="Use compressed graph execution during bootstrap"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Max in-flight prefetched trade dates"),
    minimum_sample_count: int = typer.Option(20, help="Minimum labeled sample count before writing a model"),
    horizons: str = typer.Option("3,5,10", help="Comma-separated forward label horizons"),
    batch_days: int = typer.Option(14, help="Calendar days per bootstrap batch"),
    max_batches: int = typer.Option(0, help="Optional cap on batch count; 0 means all batches"),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
    use_existing_model_overlay: bool = typer.Option(
        False,
        help="Apply the current champion model while bootstrapping; disabled by default to avoid self-distillation bias",
    ),
):
    """Run historical bootstrap in sequential date batches for faster checkpoints and easier monitoring."""
    result = run_learning_bootstrap_batches(
        tickers=resolve_ticker_inputs(
            raw_tickers=tickers,
            tickers_file=Path(tickers_file) if tickers_file else None,
        ),
        selected_analysts=parse_analyst_list(analysts),
        start_date=start_date,
        end_date=end_date,
        output_dir=Path(output_dir),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
        minimum_sample_count=minimum_sample_count,
        horizon_days=parse_int_list(horizons),
        use_existing_model_overlay=use_existing_model_overlay,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
        batch_days=batch_days,
        max_batches=None if max_batches <= 0 else max_batches,
    )
    console.print(Panel("Learning Bootstrap Batches", border_style="green"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Report path: {result['report_path']}")
    console.print(f"Status: {result['summary']['status']}")
    console.print(f"Batches: {result['summary']['batch_count']}")
    console.print(f"Completed batches: {result['summary']['completed_batches']}")
    console.print(f"Errored batches: {result['summary']['errored_batches']}")


@app.command("compare-modes")
def compare_modes(
    tickers: str = typer.Option(..., help="Comma-separated ticker list"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_dates: str = typer.Option(..., help="Comma-separated trade dates in YYYY-MM-DD format"),
    output_dir: str = typer.Option("./mode_compare/latest", help="Directory for comparison artifacts"),
    optimized_mode: str = typer.Option("compressed", help="Optimized mode: compressed or minimal"),
    full_timeout: int = typer.Option(0, help="Per-ticker timeout for full mode (0 = no timeout)"),
    fast_timeout: int = typer.Option(0, help="Per-ticker timeout for fast mode (0 = no timeout)"),
):
    """Compare TradingAgentsGraph outputs between full and fast modes."""
    result = run_graph_mode_compare(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        trade_dates=[item.strip() for item in trade_dates.split(",") if item.strip()],
        output_dir=Path(output_dir),
        full_timeout_seconds=full_timeout,
        fast_timeout_seconds=fast_timeout,
        optimized_mode=optimized_mode,
    )
    summary = result["comparison"].summary
    console.print(Panel("Graph mode comparison completed", border_style="magenta"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Comparison path: {result['output_path']}")
    console.print(f"Optimized mode: {result['comparison'].fast_mode_name}")
    console.print(f"Comparable cases: {summary.comparable_cases}/{summary.total_cases}")
    console.print(f"Exact rating agreement: {summary.exact_rating_agreement_rate:.2%}")
    console.print(f"Direction agreement: {summary.direction_agreement_rate:.2%}")
    console.print(f"Full errors/timeouts: {summary.full_errors}/{summary.full_timeouts}")
    console.print(f"Fast errors/timeouts: {summary.fast_errors}/{summary.fast_timeouts}")


@app.command("compare-live-paths")
def compare_live_paths(
    tickers: str = typer.Option(..., help="Comma-separated ticker list"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Current-date trade date in YYYY-MM-DD format",
    ),
    output_dir: str = typer.Option("./mode_compare/live_path_regression", help="Directory for regression artifacts"),
    timeout: int = typer.Option(0, help="Per-ticker timeout in seconds (0 = no timeout)"),
):
    """Compare strict current-date full path against the optimized live path."""
    result = run_live_path_regression(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        trade_date=trade_date,
        output_dir=Path(output_dir),
        timeout_seconds=timeout,
    )
    summary = result["comparison"].summary
    console.print(Panel("Live Path Regression", border_style="magenta"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Regression path: {result['output_path']}")
    console.print(f"Comparable cases: {summary.comparable_cases}/{summary.total_cases}")
    console.print(f"Exact rating agreement: {summary.exact_rating_agreement_rate:.2%}")
    console.print(f"Direction agreement: {summary.direction_agreement_rate:.2%}")
    console.print(f"Reference errors/timeouts: {summary.full_errors}/{summary.full_timeouts}")
    console.print(f"Optimized errors/timeouts: {summary.fast_errors}/{summary.fast_timeouts}")


@app.command("compare-submit")
def compare_submit(
    tickers: str = typer.Option(..., help="Comma-separated ticker list"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_dates: str = typer.Option(..., help="Comma-separated trade dates in YYYY-MM-DD format"),
    optimized_mode: str = typer.Option("compressed", help="Optimized mode: compressed or minimal"),
    full_timeout: int = typer.Option(0, help="Per-ticker timeout for full mode (0 = no timeout)"),
    fast_timeout: int = typer.Option(0, help="Per-ticker timeout for fast mode (0 = no timeout)"),
):
    """Submit an asynchronous full-vs-optimized comparison job."""
    result = submit_graph_mode_compare_job(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        trade_dates=[item.strip() for item in trade_dates.split(",") if item.strip()],
        optimized_mode=optimized_mode,
        full_timeout_seconds=full_timeout,
        fast_timeout_seconds=fast_timeout,
    )
    console.print(Panel("Graph mode comparison job submitted", border_style="magenta"))
    console.print(f"Job ID: {result['job_id']}")
    console.print(f"Job dir: {result['job_dir']}")
    console.print(f"State: {result['status']['state']}")


@app.command("compare-status")
def compare_status(
    job_id: str = typer.Option(..., help="Comparison job ID"),
):
    """Read the status of an asynchronous comparison job."""
    status = get_graph_mode_compare_job_status(job_id=job_id)
    console.print(Panel("Graph mode comparison job status", border_style="magenta"))
    for key, value in status.items():
        console.print(f"{key}: {value}")


@app.command("compare-monitor")
def compare_monitor(
    job_id: str = typer.Option(..., help="Comparison job ID"),
    poll_seconds: int = typer.Option(600, help="Polling interval in seconds"),
    log_file: str = typer.Option("", help="Optional log file path"),
):
    """Poll a comparison job until completion and emit status updates."""
    result = monitor_graph_mode_compare_job(
        job_id=job_id,
        poll_seconds=poll_seconds,
        log_path=Path(log_file) if log_file else None,
    )
    console.print(Panel("Graph mode comparison monitor finished", border_style="magenta"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("runtime-check")
def runtime_check(
    timeout_seconds: int = typer.Option(
        10, help="Authentication probe timeout in seconds"
    ),
    allow_config_token: bool = typer.Option(
        False,
        help="Temporarily allow config.toml experimental_bearer_token during this check",
    ),
):
    """Inspect whether the local environment is ready for full graph execution."""
    result = inspect_runtime_readiness(
        timeout_seconds=float(timeout_seconds),
        allow_config_token=allow_config_token,
    )
    console.print(Panel("Runtime Readiness", border_style="cyan"))
    console.print(f"Main LLM: {result['main_llm']['status']}")
    console.print(f"  configured_provider={result['main_llm']['configured_provider']}")
    console.print(f"  effective_provider={result['main_llm']['effective_provider']}")
    console.print(f"  base_url={result['main_llm']['base_url']}")
    console.print(f"  model={result['main_llm']['model']}")
    console.print(f"  allow_config_token={result['main_llm']['allow_config_token']}")
    console.print(f"  api_key={result['main_llm']['api_key_redacted']}")
    if result["main_llm"]["error"]:
        console.print(f"  error={result['main_llm']['error']}")

    console.print(f"Fundamentals LLM: {result['fundamentals_llm']['status']}")
    console.print(f"  override_active={result['fundamentals_llm']['override_active']}")
    console.print(f"  effective_provider={result['fundamentals_llm']['effective_provider']}")
    console.print(f"  base_url={result['fundamentals_llm']['base_url']}")
    console.print(f"  model={result['fundamentals_llm']['model']}")
    console.print(f"  allow_config_token={result['fundamentals_llm']['allow_config_token']}")
    console.print(f"  api_key={result['fundamentals_llm']['api_key_redacted']}")
    if result["fundamentals_llm"]["error"]:
        console.print(f"  error={result['fundamentals_llm']['error']}")

    console.print("Market data:")
    console.print(
        f"  alpha_vantage_api_key_present={result['market_data']['alpha_vantage_api_key_present']}"
    )
    console.print(
        f"  sec_api_user_agent_present={result['market_data']['sec_api_user_agent_present']}"
    )
    console.print(
        f"  preferred_market_vendor={result['market_data']['preferred_market_vendor']}"
    )
    console.print("Security:")
    console.print(
        f"  repo_env_file_present={result['security']['repo_env_file_present']}"
    )

    if result["recommendations"]:
        console.print("Recommendations:")
        for item in result["recommendations"]:
            console.print(f"  - {item}")


@app.command("runtime-template")
def runtime_template():
    """Print a copy-paste friendly runtime environment template."""
    console.print(Panel("Runtime Environment Template", border_style="cyan"))
    console.print(build_runtime_env_template(), markup=False)
    console.print()
    console.print(Panel("Runtime config.toml Override Template", border_style="cyan"))
    console.print(build_runtime_toml_template(), markup=False)


@app.command("runtime-smoke")
def runtime_smoke(
    ticker: str = typer.Option("NVDA", help="Ticker used for dependency smoke checks"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date used for snapshot probes",
    ),
    timeout_seconds: int = typer.Option(15, help="Probe timeout in seconds"),
    allow_config_token: bool = typer.Option(
        False,
        help="Temporarily allow config.toml experimental_bearer_token during this smoke check",
    ),
):
    """Run direct smoke probes for LLM and snapshot dependencies."""
    result = run_runtime_smoke_check(
        ticker=ticker,
        trade_date=trade_date,
        timeout_seconds=float(timeout_seconds),
        allow_config_token=allow_config_token,
    )
    console.print(Panel("Runtime Smoke Check", border_style="cyan"))
    console.print(f"ticker={result['ticker']} trade_date={result['trade_date']}")
    for section in (
        "main_llm_probe",
        "fundamentals_llm_probe",
        "market_snapshot_probe",
        "news_snapshot_probe",
        "fundamentals_snapshot_probe",
    ):
        payload = result[section]
        console.print(f"{section}: {payload['status']} duration={payload['duration_seconds']}")
        if payload.get("keys") is not None:
            console.print(f"  keys={payload['keys']}")
        if payload.get("preview") is not None:
            console.print(f"  preview={payload['preview']}")
        if payload.get("error"):
            console.print(f"  error={payload['error']}")


@app.command("live-smoke")
def live_smoke(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date in YYYY-MM-DD format",
    ),
    output_dir: str = typer.Option("./live_runs/latest", help="Directory for live-smoke artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational smoke runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    paper: bool = typer.Option(True, help="Use Alpaca paper trading endpoint"),
    broker_base_url: str = typer.Option(
        "",
        help="Optional Alpaca trading API base URL; both base and base/v2 are accepted",
    ),
    readiness_report_path: str = typer.Option(
        "",
        help="Optional live-readiness JSON report path; when provided it gates checklist paper/shadow validation",
    ),
    auto_approve: bool = typer.Option(False, help="Auto-approve the generated request"),
    submit_approved: bool = typer.Option(
        False,
        help="Submit the approved request through the live order service",
    ),
    smoke_ready_checklist: bool = typer.Option(
        False,
        help="Mark every checklist item complete for this smoke run",
    ),
    real_orders: bool = typer.Option(
        False,
        help="Use Alpaca live order submission instead of the default no-op adapter",
    ),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Run an approval-gated live smoke cycle with Alpaca account state."""
    result = run_live_smoke(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        trade_date=trade_date,
        output_dir=Path(output_dir),
        paper=paper,
        broker_base_url=broker_base_url or None,
        readiness_report_path=Path(readiness_report_path) if readiness_report_path else None,
        auto_approve=auto_approve,
        submit_approved=submit_approved,
        mark_checklist_ready=smoke_ready_checklist,
        use_real_orders=real_orders,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel(f"Live smoke completed for {trade_date}", border_style="yellow"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Result path: {result['result_path']}")
    console.print(f"Status: {result['status']}")
    console.print(f"Approval request: {result['approval_request_id']}")
    console.print(f"Approval status: {result['approval_status']}")
    console.print(f"Order count: {result['order_count']}")
    console.print(f"Signal errors: {result['signal_errors']}")
    console.print(f"Signal sources: {result['signal_sources']}")
    console.print(f"Signal runtime: {result.get('signal_runtime', {})}")
    if result.get("watchlist_summary"):
        console.print(f"Watchlist summary: {result['watchlist_summary']}")
    if result.get("watchlist_artifact_paths"):
        console.print(f"Watchlist artifacts: {result['watchlist_artifact_paths']}")
    if result.get("operator_artifact_paths"):
        console.print(f"Operator artifacts: {result['operator_artifact_paths']}")
    if result.get("readiness_gate"):
        console.print(f"Readiness gate: {result['readiness_gate']}")
    console.print(f"Risk runtime: {result.get('risk_runtime', {})}")
    account_sync = result.get("account_sync") or {}
    if account_sync:
        console.print(
            "Account sync: "
            f"broker_nav={account_sync.get('broker_nav')} "
            f"internal_nav={account_sync.get('internal_nav')} "
            f"nav_diff={account_sync.get('nav_diff')}"
        )
    if result["submission"] is not None:
        console.print(f"Submission: {result['submission']}")
    if result["runtime_error"]:
        console.print(f"Runtime error: {result['runtime_error']}")


@app.command("live-readiness")
def live_readiness(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    shadow_db_path: str = typer.Option("", help="Optional shadow DB path for drift summary"),
    shadow_recent_days: int = typer.Option(0, help="Optional recent-day window for shadow drift filtering (0 = all samples)"),
    output_path: str = typer.Option("", help="Optional output path for readiness JSON report"),
):
    """Evaluate whether paper/shadow results clear minimum live-trading gates."""
    _summary, report = build_live_readiness_report_from_artifacts(
        batch_summary_path=Path(batch_summary_path),
        shadow_db_path=Path(shadow_db_path) if shadow_db_path else None,
        shadow_recent_days=shadow_recent_days or None,
    )

    console.print(Panel("Live Readiness", border_style="cyan"))
    console.print(f"passed={report.passed}")
    for check in report.checks:
        console.print(
            f"{check.name}: passed={check.passed} observed={check.observed} "
            f"{check.comparator} threshold={check.threshold}"
        )
        console.print(f"  {check.message}")
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.write_json(output_path)
        console.print(f"Report path: {output_path}")




@app.command("live-approval-approve")
def live_approval_approve(
    approval_queue_path: str = typer.Option("", help="Optional approval queue JSON path"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path used to infer queue path and request id"),
    request_id: str = typer.Option("", help="Optional approval request id; inferred from live_smoke_result.json when omitted"),
    notes: str = typer.Option(
        "operator_approved_pending_request",
        help="Audit note written to the approval queue record",
    ),
):
    """Approve a pending live-order request without submitting any orders."""
    result = approve_live_approval_request(
        approval_queue_path=Path(approval_queue_path) if approval_queue_path else None,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        request_id=request_id or None,
        notes=notes,
    )
    console.print(Panel("Live Approval Approved", border_style="green"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("live-approval-reject")
def live_approval_reject(
    approval_queue_path: str = typer.Option("", help="Optional approval queue JSON path"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path used to infer queue path and request id"),
    request_id: str = typer.Option("", help="Optional approval request id; inferred from live_smoke_result.json when omitted"),
    notes: str = typer.Option(
        "operator_rejected_pending_request",
        help="Audit note written to the approval queue record",
    ),
):
    """Reject a pending live-order request without submitting any orders."""
    result = reject_live_approval_request(
        approval_queue_path=Path(approval_queue_path) if approval_queue_path else None,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        request_id=request_id or None,
        notes=notes,
    )
    console.print(Panel("Live Approval Rejected", border_style="red"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("live-approval-confirm-failed")
def live_approval_confirm_failed(
    approval_queue_path: str = typer.Option("", help="Optional approval queue JSON path"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path used to infer queue path and request id"),
    request_id: str = typer.Option("", help="Optional approval request id; inferred from live_smoke_result.json when omitted"),
    notes: str = typer.Option(
        "operator_confirmed_after_broker_check",
        help="Audit note written to the approval queue record",
    ),
):
    """Manually confirm a submission_failed request after broker-side verification."""
    result = confirm_live_submission_failure(
        approval_queue_path=Path(approval_queue_path) if approval_queue_path else None,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        request_id=request_id or None,
        notes=notes,
    )
    console.print(Panel("Live Approval Confirmed", border_style="green"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("live-approval-reopen-failed")
def live_approval_reopen_failed(
    approval_queue_path: str = typer.Option("", help="Optional approval queue JSON path"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path used to infer queue path and request id"),
    request_id: str = typer.Option("", help="Optional approval request id; inferred from live_smoke_result.json when omitted"),
    retry_tickers: str = typer.Option(
        "",
        help="Optional comma-separated subset of tickers to keep for retry; default keeps all original orders",
    ),
    notes: str = typer.Option(
        "reopened_after_submission_failure",
        help="Audit note written to the approval queue record",
    ),
):
    """Reopen a submission_failed request so the remaining orders can be retried."""
    result = reopen_live_submission_failure(
        approval_queue_path=Path(approval_queue_path) if approval_queue_path else None,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        request_id=request_id or None,
        retry_tickers=parse_ticker_list(retry_tickers) if retry_tickers else None,
        notes=notes,
    )
    console.print(Panel("Live Approval Reopened", border_style="yellow"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("live-smoke-sync-approval")
def live_smoke_sync_approval(
    live_smoke_result_path: str = typer.Option(..., help="Path to live_smoke_result.json"),
    approval_queue_path: str = typer.Option("", help="Optional approval queue JSON path"),
    request_id: str = typer.Option("", help="Optional approval request id"),
):
    """Refresh live_smoke_result approval status from the approval queue."""
    result = sync_live_smoke_approval_status(
        live_smoke_result_path=Path(live_smoke_result_path),
        approval_queue_path=Path(approval_queue_path) if approval_queue_path else None,
        request_id=request_id or None,
    )
    console.print(Panel("Live Smoke Approval Synced", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("go-live-pack")
def go_live_pack(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    shadow_db_path: str = typer.Option("", help="Optional shadow DB path used to derive readiness when no report is provided"),
    shadow_recent_days: int = typer.Option(0, help="Optional recent-day window for shadow drift filtering (0 = all samples)"),
    readiness_report_path: str = typer.Option("", help="Optional existing readiness JSON report path"),
    compare_live_regression_path: str = typer.Option("", help="Optional compare-live-paths regression JSON path"),
    live_smoke_result_path: str = typer.Option("", help="Optional live-smoke result JSON path"),
    checklist_path: str = typer.Option("", help="Optional live checklist JSON path"),
    output_dir: str = typer.Option("./go_live_packages/latest", help="Directory for go-live package artifacts"),
):
    """Build a consolidated go-live handoff package."""
    result = build_go_live_package(
        output_dir=Path(output_dir),
        batch_summary_path=Path(batch_summary_path),
        shadow_db_path=Path(shadow_db_path) if shadow_db_path else None,
        shadow_recent_days=shadow_recent_days or None,
        readiness_report_path=Path(readiness_report_path) if readiness_report_path else None,
        compare_live_regression_path=Path(compare_live_regression_path) if compare_live_regression_path else None,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        checklist_path=Path(checklist_path) if checklist_path else None,
    )
    console.print(Panel("Go-Live Package", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("low-freq-mainline")
def low_freq_mainline(
    comparison_report_path: str = typer.Option(
        "./results/autonomy/low_freq_product_v2/sample_out_candidate_comparison_clean.json",
        help="Path to the clean sample-out candidate comparison JSON",
    ),
    candidate_label: str = typer.Option(
        "",
        help="Optional candidate label to pin as the low-frequency mainline",
    ),
    base_ops_env_path: str = typer.Option(
        "./scripts/ops_low_freq_commercial_v2.env",
        help="Base ops env used to inherit tickers and lane defaults",
    ),
    output_dir: str = typer.Option(
        "./results/mainline/low_freq_product",
        help="Directory for mainline state artifacts",
    ),
    promoted_profile_output_path: str = typer.Option(
        "./profiles/low_freq_commercial_mainline.json",
        help="Canonical promoted strategy profile path for the low-frequency product",
    ),
    ops_env_output_path: str = typer.Option(
        "./scripts/ops_low_freq_commercial_mainline.env",
        help="Canonical ops env path consumed by low-frequency automation scripts",
    ),
    product_controls_output_path: str = typer.Option(
        "./scripts/ops_low_freq_product_mainline_controls.json",
        help="Canonical product controls path for checklist/manual-approval sync",
    ),
    require_eligible: bool = typer.Option(
        True,
        help="Require the selected candidate to have cleared the promotion gate",
    ),
):
    """Promote a validated low-frequency candidate into the canonical commercial mainline lane."""
    result = build_low_freq_product_mainline(
        comparison_report_path=Path(comparison_report_path),
        output_dir=Path(output_dir),
        base_ops_env_path=Path(base_ops_env_path) if base_ops_env_path else None,
        ops_env_output_path=Path(ops_env_output_path) if ops_env_output_path else None,
        promoted_profile_output_path=Path(promoted_profile_output_path) if promoted_profile_output_path else None,
        product_controls_output_path=Path(product_controls_output_path) if product_controls_output_path else None,
        candidate_label=candidate_label or None,
        require_eligible=require_eligible,
    )
    console.print(Panel("Low-Freq Mainline", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("low-freq-mainline-cycle")
def low_freq_mainline_cycle(
    ops_env_path: str = typer.Option(
        "./scripts/ops_low_freq_commercial_mainline.env",
        help="Canonical ops env path for the low-frequency commercial mainline",
    ),
    trade_date: str = typer.Option(
        "",
        help="Optional trade date in YYYY-MM-DD format; defaults to the current America/New_York trade date",
    ),
    stage: str = typer.Option(
        "advance",
        help="Pipeline stage: advance, capture, measure, post, or bootstrap_learning",
    ),
    generated_at: str = typer.Option(
        "",
        help="Optional generated_at timestamp used by measure/post stages",
    ),
    measured_at: str = typer.Option(
        "",
        help="Optional measured_at timestamp used during measure stage",
    ),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational shadow runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    live_path_timeout: int = typer.Option(180, help="Timeout in seconds for live-path regression runs"),
    max_artifact_age_hours: int = typer.Option(36, help="Freshness threshold for ops-status artifacts"),
    bootstrap_start_date: str = typer.Option(
        "",
        help="Optional bootstrap-learning start date in YYYY-MM-DD format",
    ),
    bootstrap_end_date: str = typer.Option(
        "",
        help="Optional bootstrap-learning end date in YYYY-MM-DD format",
    ),
    bootstrap_output_dir: str = typer.Option(
        "",
        help="Optional output dir for bootstrap-learning artifacts",
    ),
    bootstrap_batch_days: int = typer.Option(14, help="Bootstrap-learning batch window size in days"),
    bootstrap_minimum_sample_count: int = typer.Option(20, help="Bootstrap-learning minimum labeled sample count"),
    pipeline_prefetch_workers: int = typer.Option(4, help="Bootstrap-learning pipeline prefetch worker count"),
):
    """Advance the canonical low-frequency commercial mainline pipeline."""
    result = run_low_freq_product_mainline_cycle(
        ops_env_path=Path(ops_env_path) if ops_env_path else None,
        trade_date=trade_date or None,
        stage=stage,
        generated_at=generated_at or None,
        measured_at=measured_at or None,
        fast_mode=fast,
        signal_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        live_path_timeout_seconds=live_path_timeout,
        max_artifact_age_hours=max_artifact_age_hours,
        bootstrap_start_date=bootstrap_start_date or None,
        bootstrap_end_date=bootstrap_end_date or None,
        bootstrap_output_dir=Path(bootstrap_output_dir) if bootstrap_output_dir else None,
        bootstrap_batch_days=bootstrap_batch_days,
        bootstrap_minimum_sample_count=bootstrap_minimum_sample_count,
        pipeline_prefetch_workers=pipeline_prefetch_workers,
    )
    console.print(Panel("Low-Freq Mainline Cycle", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("risk-calibration")
def risk_calibration(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    live_smoke_result_path: str = typer.Option("", help="Optional live-smoke result JSON path"),
    shadow_capture_result_path: str = typer.Option("", help="Optional shadow-capture result JSON path"),
    shadow_summary_path: str = typer.Option("", help="Optional shadow summary JSON path"),
    current_max_portfolio_beta: float = typer.Option(0.55, help="Current max portfolio beta setting"),
    current_max_inverse_hedge_weight: float = typer.Option(0.12, help="Current max inverse hedge weight setting"),
    output_path: str = typer.Option("", help="Optional output path for the calibration report JSON"),
):
    """Build a calibration report for beta and hedge limits from recent artifacts."""
    report = build_risk_calibration_report(
        batch_summary_path=Path(batch_summary_path),
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        shadow_capture_result_path=Path(shadow_capture_result_path) if shadow_capture_result_path else None,
        shadow_summary_path=Path(shadow_summary_path) if shadow_summary_path else None,
        current_max_portfolio_beta=current_max_portfolio_beta,
        current_max_inverse_hedge_weight=current_max_inverse_hedge_weight,
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("Risk Calibration", border_style="cyan"))
    console.print(f"Suggested overrides: {report['suggested_parameter_overrides']}")
    console.print(f"Beta recommendation: {report['recommendations']['max_portfolio_beta']}")
    console.print(f"Hedge recommendation: {report['recommendations']['max_inverse_hedge_weight']}")
    if output_path:
        console.print(f"Report path: {output_path}")


@app.command("paper-attribution")
def paper_attribution(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    snapshots_db_path: str = typer.Option("", help="Optional path to paper_snapshots.db; defaults to the batch summary directory"),
    output_path: str = typer.Option("", help="Optional output path for the attribution report JSON"),
):
    """Build a PnL and risk attribution report for a paper batch."""
    report = build_paper_attribution_report(
        batch_summary_path=Path(batch_summary_path),
        snapshots_db_path=Path(snapshots_db_path) if snapshots_db_path else None,
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("Paper Attribution", border_style="cyan"))
    console.print(f"Leg PnL: {report['pnl_attribution']}")
    console.print(f"Interpretation: {report['interpretation']}")
    if output_path:
        console.print(f"Report path: {output_path}")


@app.command("adaptive-override-report")
def adaptive_override_report(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    output_path: str = typer.Option("", help="Optional output path for the adaptive override validation report JSON"),
):
    """Build a validation report for adaptive external override samples."""
    report = build_adaptive_override_validation_report(
        batch_summary_path=Path(batch_summary_path),
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("Adaptive Override Validation", border_style="cyan"))
    console.print(f"Summary: {report['summary']}")
    console.print(f"By ticker: {report['by_ticker']}")
    if output_path:
        console.print(f"Report path: {output_path}")


@app.command("external-candidate-report")
def external_candidate_report(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    experience_db_path: str = typer.Option("", help="Optional path to learning experience.db"),
    output_path: str = typer.Option("", help="Optional output path for the external candidate failure report JSON"),
):
    """Build a failure-attribution report for adaptive external candidates."""
    report = build_external_candidate_failure_report(
        batch_summary_path=Path(batch_summary_path),
        experience_db_path=Path(experience_db_path) if experience_db_path else None,
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("External Candidate Failure Report", border_style="cyan"))
    console.print(f"Summary: {report['summary']}")
    console.print(f"By ticker: {report['by_ticker']}")
    if output_path:
        console.print(f"Report path: {output_path}")


@app.command("autonomy-gap")
def autonomy_gap(
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    live_smoke_result_path: str = typer.Option("", help="Optional live-smoke result JSON path"),
    go_live_package_path: str = typer.Option("", help="Optional go-live package JSON path"),
    output_path: str = typer.Option("", help="Optional output path for the autonomy gap report JSON"),
):
    """Estimate how far the current system is from autonomous positive after-cost trading in real environments."""
    report = build_autonomy_goal_gap_report(
        batch_summary_path=Path(batch_summary_path),
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        go_live_package_path=Path(go_live_package_path) if go_live_package_path else None,
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("Autonomy Goal Gap", border_style="cyan"))
    console.print(f"stage={report['overall_assessment']['stage']}")
    console.print(
        f"autonomous_low_frequency_readiness={report['overall_assessment']['autonomous_low_frequency_readiness']}"
    )
    console.print(f"high_frequency_readiness={report['overall_assessment']['high_frequency_readiness']}")
    console.print(f"blockers={report['blockers']}")
    for item in report["priority_actions"]:
        console.print(f"[{item['priority']}] {item['focus']}: {item['action']}")
    if output_path:
        console.print(f"Report path: {output_path}")




@app.command("autonomy-director")
def autonomy_director(
    strategy_profile_path: str = typer.Option(..., help="Path to the base strategy profile JSON"),
    batch_summary_path: str = typer.Option(..., help="Path to paper batch summary JSON"),
    live_smoke_result_path: str = typer.Option("", help="Optional live-smoke result JSON path"),
    go_live_package_path: str = typer.Option("", help="Optional go-live package JSON path"),
    output_path: str = typer.Option("", help="Optional output path for the autonomy-director report JSON"),
    candidate_catalog_path: str = typer.Option("", help="Optional output path for generated self-repair candidate profiles JSON"),
):
    """Build a self-repair autonomy plan on top of the existing stack instead of rewriting the repo."""
    report = build_autonomy_director_report(
        strategy_profile_path=Path(strategy_profile_path),
        batch_summary_path=Path(batch_summary_path),
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        go_live_package_path=Path(go_live_package_path) if go_live_package_path else None,
        output_path=Path(output_path) if output_path else None,
        candidate_catalog_path=Path(candidate_catalog_path) if candidate_catalog_path else None,
    )
    console.print(Panel("Autonomy Director", border_style="cyan"))
    console.print(f"recommended_path={report['architecture_decision']['recommended_path']}")
    console.print(f"rewrite_recommended={report['architecture_decision']['rewrite_recommended']}")
    console.print(f"current_phase={report['control_plane']['current_phase']}")
    console.print(
        f"autonomous_order_submission_allowed={report['control_plane']['autonomous_order_submission_allowed']}"
    )
    console.print(f"candidate_count={report['candidate_count']}")
    console.print(f"blockers={report['goal_gap']['blockers']}")
    if report.get('candidate_catalog_path'):
        console.print(f"Candidate catalog: {report['candidate_catalog_path']}")
    for item in report['candidate_profiles']:
        console.print(f"- {item['name']}: {item['parameter_changes']}")
    if output_path:
        console.print(f"Report path: {output_path}")

@app.command("ops-status")
def ops_status(
    output_path: str = typer.Option("", help="Optional output path for ops-status JSON"),
    max_artifact_age_hours: int = typer.Option(36, help="Freshness threshold for automation artifacts"),
):
    """Summarize cron-driven trading automation health and latest artifact freshness."""
    result = build_ops_status(
        max_artifact_age_hours=max_artifact_age_hours,
    )
    console.print(Panel("Ops Status", border_style="cyan"))
    console.print(f"automation_health={result['automation_health']}")
    console.print(f"go_live_status={result['go_live_status']}")
    console.print(f"trade_date_et={result['trade_date_et']}")
    console.print(f"current_time_et={result['current_time_et']}")
    console.print(
        "components: "
        f"shadow={result['shadow']['status']} "
        f"live_path_regression={result['live_path_regression']['status']} "
        f"go_live_package={result['go_live_package']['status']}"
    )
    console.print(f"blockers={result['blockers']}")
    console.print(f"warnings={result['warnings']}")
    console.print(f"notes={result.get('notes', [])}")
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        console.print(f"Output path: {output_file}")


@app.command("live-mode-override")
def live_mode_override(
    ops_status_path: str = typer.Option(
        "./results/automation_logs/ops_status.json",
        help="Path to ops-status JSON",
    ),
    output_path: str = typer.Option(
        "./results/automation_logs/live_mode_override.json",
        help="Output path for the live mode override JSON",
    ),
):
    """Write an automation-consumable live-mode override based on ops-status blockers."""
    result = write_live_mode_override_from_ops_status(
        ops_status_path=Path(ops_status_path),
        output_path=Path(output_path),
    )
    console.print(Panel("Live Mode Override", border_style="yellow"))
    console.print(f"Output path: {result['output_path']}")
    console.print(f"Override: {result['override']}")


@app.command("dashboard")
def dashboard(
    output_dir: str = typer.Option("./results/dashboard/latest", help="Directory for dashboard HTML artifacts"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path"),
    batch_summary_path: str = typer.Option("", help="Optional batch_summary.json path"),
    go_live_package_path: str = typer.Option("", help="Optional go_live_package.json path"),
    ops_status_path: str = typer.Option("", help="Optional ops_status.json path"),
    live_path_regression_path: str = typer.Option("", help="Optional live_path_regression.json path"),
):
    """Build a user-facing static dashboard from current trading artifacts."""
    result = build_user_dashboard(
        output_dir=Path(output_dir),
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        batch_summary_path=Path(batch_summary_path) if batch_summary_path else None,
        go_live_package_path=Path(go_live_package_path) if go_live_package_path else None,
        ops_status_path=Path(ops_status_path) if ops_status_path else None,
        live_path_regression_path=Path(live_path_regression_path) if live_path_regression_path else None,
    )
    console.print(Panel("User Dashboard", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("false-breakout-report")
def false_breakout_report(
    experience_db_path: str = typer.Option(
        "./results/learning/v8_working_baseline/experience.db",
        help="Path to the learning experience DB",
    ),
    recent_days: int = typer.Option(30, help="Recent-day window to inspect"),
    horizon_days: int = typer.Option(0, help="Label horizon to inspect (0 = auto primary horizon)"),
    batch_summary_path: str = typer.Option(
        "",
        help="Optional batch_summary.json path used to filter the report to one run_tag",
    ),
    output_path: str = typer.Option(
        "./results/reports/false_breakout_report.json",
        help="Output JSON path for the report",
    ),
):
    """Build a recent false-breakout sample report from labeled learning experiences."""
    result = build_false_breakout_report(
        experience_db_path=Path(experience_db_path),
        recent_days=recent_days,
        horizon_days=None if horizon_days <= 0 else horizon_days,
        batch_summary_path=Path(batch_summary_path) if batch_summary_path else None,
        output_path=Path(output_path),
    )
    console.print(Panel("False Breakout Report", border_style="cyan"))
    console.print(f"experience_db_path: {result['artifact_paths']['experience_db_path']}")
    console.print(f"false_breakout_count: {result['summary']['false_breakout_count']}")
    console.print(
        f"actionable_false_breakout_count: {result['summary'].get('actionable_false_breakout_count')}"
    )
    console.print(f"ticker_count: {result['summary']['ticker_count']}")
    console.print(f"by_source: {result['summary']['by_source']}")
    console.print(f"by_regime: {result['summary']['by_regime']}")
    console.print(f"Output JSON: {result['artifact_paths'].get('report_json_path')}")
    console.print(f"Output MD: {result['artifact_paths'].get('report_md_path')}")


@app.command("dashboard-serve")
def dashboard_serve(
    host: str = typer.Option("127.0.0.1", help="Host to bind the local dashboard server"),
    port: int = typer.Option(8765, help="Port to bind the local dashboard server"),
    auto_refresh_seconds: int = typer.Option(30, help="Client-side auto refresh interval in seconds"),
    live_smoke_result_path: str = typer.Option("", help="Optional live_smoke_result.json path"),
    batch_summary_path: str = typer.Option("", help="Optional batch_summary.json path"),
    go_live_package_path: str = typer.Option("", help="Optional go_live_package.json path"),
    ops_status_path: str = typer.Option("", help="Optional ops_status.json path"),
    live_path_regression_path: str = typer.Option("", help="Optional live_path_regression.json path"),
):
    """Serve a dynamic user-facing dashboard that reloads the latest trading artifacts."""
    console.print(Panel("Dynamic User Dashboard", border_style="cyan"))
    console.print(f"URL: http://{host}:{port}")
    console.print(f"Auto refresh: {auto_refresh_seconds}s")
    serve_user_dashboard(
        host=host,
        port=port,
        auto_refresh_seconds=auto_refresh_seconds,
        live_smoke_result_path=Path(live_smoke_result_path) if live_smoke_result_path else None,
        batch_summary_path=Path(batch_summary_path) if batch_summary_path else None,
        go_live_package_path=Path(go_live_package_path) if go_live_package_path else None,
        ops_status_path=Path(ops_status_path) if ops_status_path else None,
        live_path_regression_path=Path(live_path_regression_path) if live_path_regression_path else None,
    )


@app.command("compare-modes-runner", hidden=True)
def compare_modes_runner(
    job_dir: str = typer.Option(..., help="Internal async runner job directory"),
):
    """Internal command used by background comparison jobs."""
    run_graph_mode_compare_job(job_dir=Path(job_dir))


@app.command("shadow-once")
def shadow_once(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date in YYYY-MM-DD format",
    ),
    output_dir: str = typer.Option("./shadow_runs/latest", help="Directory for shadow-run artifacts"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational smoke runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    signal_mode: str = typer.Option("hybrid", help="Signal mode: hybrid or fallback_only"),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Run one local shadow-live cycle without submitting any real orders."""
    result = run_shadow_once(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        signal_mode=signal_mode,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        trade_date=trade_date,
        output_dir=Path(output_dir),
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel(f"Shadow run completed for {trade_date}", border_style="cyan"))
    console.print(f"Artifacts: {result['output_dir']}")
    console.print(f"Status: {result['status']}")
    console.print(f"Signal errors: {result['signal_errors']}")
    console.print(f"Signal sources: {result['signal_sources']}")
    console.print(f"Risk runtime: {result.get('risk_runtime', {})}")
    if result["runtime_error"]:
        console.print(f"Runtime error: {result['runtime_error']}")
    console.print(f"Proposals: {result['proposal_count']}, drifts: {result['drift_count']}")


@app.command("shadow-capture")
def shadow_capture(
    tickers: str = typer.Option(..., help="Comma-separated ticker list, e.g. NVDA,MSFT"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date in YYYY-MM-DD format",
    ),
    output_dir: str = typer.Option("./shadow_runs/latest", help="Directory for shadow artifacts"),
    generated_at: str = typer.Option("", help="Optional generated_at timestamp in UTC"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational smoke runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    signal_mode: str = typer.Option("hybrid", help="Signal mode: hybrid or fallback_only"),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Capture shadow proposals now and measure drift later."""
    result = run_shadow_capture(
        tickers=parse_ticker_list(tickers),
        selected_analysts=parse_analyst_list(analysts),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        signal_mode=signal_mode,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        trade_date=trade_date,
        output_dir=Path(output_dir),
        generated_at=generated_at or None,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel(f"Shadow capture completed for {trade_date}", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("shadow-measure")
def shadow_measure(
    output_dir: str = typer.Option("./shadow_runs/latest", help="Directory containing shadow.db"),
    generated_at: str = typer.Option(..., help="Proposal batch timestamp in UTC"),
    measured_at: str = typer.Option(..., help="Measurement timestamp in UTC"),
    tickers: str = typer.Option("", help="Optional comma-separated ticker list; defaults to stored proposals"),
    strict_generated_at: bool = typer.Option(False, help="Fail if the requested generated_at batch is missing"),
):
    """Measure drifts for a previously captured shadow proposal set."""
    result = run_shadow_measure(
        output_dir=Path(output_dir),
        generated_at=generated_at,
        measured_at=measured_at,
        tickers=parse_ticker_list(tickers) if tickers else None,
        allow_latest_generated_at_fallback=not strict_generated_at,
    )
    console.print(Panel("Shadow measure completed", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("shadow-summary")
def shadow_summary(
    shadow_db_path: str = typer.Option(..., help="Path to shadow.db"),
    recent_days: int = typer.Option(0, help="Optional recent-day window for drift filtering (0 = all samples)"),
    output_path: str = typer.Option("", help="Optional JSON output path"),
):
    """Summarize stored shadow proposals and drift records."""
    result = run_shadow_summary(
        shadow_db_path=Path(shadow_db_path),
        recent_days=recent_days or None,
        output_path=Path(output_path) if output_path else None,
    )
    console.print(Panel("Shadow Summary", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command("shadow-cycle")
def shadow_cycle(
    tickers: str = typer.Option("", help="Optional comma-separated ticker list for capture; optional for measure mode"),
    analysts: str = typer.Option("market,news", help="Comma-separated analyst list"),
    trade_date: str = typer.Option(
        datetime.datetime.now().strftime("%Y-%m-%d"),
        help="Trade date in YYYY-MM-DD format",
    ),
    output_dir: str = typer.Option("./shadow_runs/latest", help="Directory for shadow artifacts"),
    generated_at: str = typer.Option("", help="If provided, run measure mode for this generated_at timestamp"),
    measured_at: str = typer.Option("", help="Optional measured_at timestamp used in measure mode"),
    strict_generated_at: bool = typer.Option(False, help="Fail if the requested generated_at batch is missing in measure mode"),
    fast: bool = typer.Option(True, help="Use reduced debate depth for operational runs"),
    signal_timeout: int = typer.Option(180, help="Per-ticker signal generation timeout in seconds"),
    signal_max_concurrency: int = typer.Option(4, help="Max concurrent ticker signal jobs"),
    signal_mode: str = typer.Option("hybrid", help="Signal mode: hybrid or fallback_only"),
    adaptive_universe: Optional[bool] = typer.Option(None, help="Expand the watchlist from a broader universe using point-in-time prefiltering"),
    adaptive_universe_file: str = typer.Option(
        "",
        help="Optional newline/comma-separated universe file used when adaptive universe is enabled",
    ),
    adaptive_universe_target_size: Optional[int] = typer.Option(
        None,
        help="Total watchlist size after adaptive universe expansion",
    ),
    strategy_profile_path: str = typer.Option(
        "",
        help="Optional strategy profile JSON path; falls back to TRADINGAGENTS_STRATEGY_PROFILE_PATH when unset",
    ),
):
    """Capture shadow proposals now, or measure a previously captured proposal batch."""
    result = run_shadow_cycle(
        tickers=parse_ticker_list(tickers) if tickers else [],
        selected_analysts=parse_analyst_list(analysts),
        fast_mode=fast,
        per_ticker_timeout_seconds=signal_timeout,
        signal_max_concurrency=signal_max_concurrency,
        signal_mode=signal_mode,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=Path(adaptive_universe_file) if adaptive_universe_file else None,
        adaptive_universe_target_size=adaptive_universe_target_size,
        trade_date=trade_date,
        output_dir=Path(output_dir),
        generated_at=generated_at or None,
        measured_at=measured_at or None,
        allow_latest_generated_at_fallback=not strict_generated_at,
        strategy_profile_path=Path(strategy_profile_path) if strategy_profile_path else None,
    )
    console.print(Panel("Shadow Cycle", border_style="cyan"))
    for key, value in result.items():
        console.print(f"{key}: {value}")


if __name__ == "__main__":
    app()

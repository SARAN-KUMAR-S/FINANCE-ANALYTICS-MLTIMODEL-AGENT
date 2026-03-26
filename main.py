"""
main.py — Multi-Agent Financial Intelligence System
Entry point: CLI usage, scheduling, and orchestration.

Usage:
    python main.py --asset AAPL
    python main.py --assets AAPL BTC-USD TSLA
    python main.py --asset AAPL --watch          (auto-refresh every 60s)
    python main.py --asset AAPL --json           (output raw JSON)
    python main.py --asset AAPL --lightweight    (skip transformer models)
"""

import argparse
import json
import time
import logging
import sys
import os
from datetime import datetime
from typing import Optional

# ── Setup logging ──────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("./data/system.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# ── Try rich for pretty terminal output ───────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import print as rprint
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None

# ── Import system components ───────────────────────────────
from config import (
    REFRESH_INTERVAL_SECONDS, DATA_LOOKBACK_PERIOD,
    DATA_INTERVAL, DEFAULT_ASSETS, USE_LIGHTWEIGHT_MODE
)
from data.market_fetcher import MarketDataFetcher
from data.news_fetcher import NewsFetcher
from agents.technical_agent import TechnicalAnalystAgent
from agents.fundamental_agent import FundamentalAnalystAgent
from engine.debate_engine import DebateEngine
from engine.decision_engine import DecisionEngine
from utils.memory import AgentMemory


class FinancialIntelligenceSystem:
    """
    Main system orchestrator.
    Coordinates data ingestion, agent analysis, debate, and decision.
    """

    def __init__(self, use_transformer: bool = False):
        os.makedirs("./data", exist_ok=True)

        self.market = MarketDataFetcher()
        self.news = NewsFetcher()
        self.memory = AgentMemory()
        self.technical_agent = TechnicalAnalystAgent(memory=self.memory)
        self.fundamental_agent = FundamentalAnalystAgent(
            memory=self.memory,
            use_transformer=use_transformer and not USE_LIGHTWEIGHT_MODE
        )
        self.debate_engine = DebateEngine()
        self.decision_engine = DecisionEngine()

        print("🧠 Multi-Agent Financial Intelligence System initialized")
        print(f"   Mode: {'Full Transformer' if use_transformer else 'Lightweight (rule-based)'}")

    def analyze(self, symbol: str) -> dict:
        """
        Full analysis pipeline for a single asset.

        Flow:
        1. Fetch market data (yfinance)
        2. Fetch news (RSS/APIs)
        3. Technical Agent analyzes price data
        4. Fundamental Agent analyzes news + fundamentals
        5. Debate Engine runs cross-examination
        6. Decision Engine produces final recommendation
        7. Save to memory
        """
        print(f"\n{'='*60}")
        print(f"  Analyzing: {symbol}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")

        # ── Step 1: Fetch Data ─────────────────────────────────
        print(f"📡 Fetching market data for {symbol}...")
        price_df = self.market.get_price_data(
            symbol,
            period=DATA_LOOKBACK_PERIOD,
            interval=DATA_INTERVAL
        )
        current_quote = self.market.get_current_price(symbol)
        fundamentals = self.market.get_fundamentals(symbol)
        current_price = current_quote.get("price") if current_quote else None

        if current_price:
            change = current_quote.get("change_pct", 0)
            emoji = "🟢" if change >= 0 else "🔴"
            print(f"   {emoji} {symbol}: ${current_price:.4f} ({change:+.2f}%)")

        # ── Step 2: Fetch News ─────────────────────────────────
        print(f"📰 Fetching news for {symbol}...")
        news_articles = self.news.fetch_for_symbol(symbol)
        key_events = self.news.extract_key_events(news_articles, symbol)
        print(f"   Found {len(news_articles)} articles, {len(key_events)} key events")

        # ── Step 3: Technical Analysis ─────────────────────────
        print("📈 Running Technical Analysis...")
        technical_analysis = self.technical_agent.analyze(symbol, price_df)
        print(
            f"   Signal: {technical_analysis.get('action')} | "
            f"Trend: {technical_analysis.get('trend')} | "
            f"Confidence: {technical_analysis.get('confidence'):.0f}%"
        )

        # ── Step 4: Fundamental Analysis ──────────────────────
        print("📰 Running Fundamental Analysis...")
        fundamental_analysis = self.fundamental_agent.analyze(
            symbol, news_articles, fundamentals,
            key_events=key_events, current_price=current_price
        )
        print(
            f"   Signal: {fundamental_analysis.get('action')} | "
            f"Sentiment: {fundamental_analysis.get('sentiment')} | "
            f"Confidence: {fundamental_analysis.get('confidence'):.0f}%"
        )

        # ── Step 5: Debate ─────────────────────────────────────
        print("⚔️  Running Agent Debate...")
        debate_result = self.debate_engine.run_debate(
            technical_analysis,
            fundamental_analysis,
            self.technical_agent,
            self.fundamental_agent
        )
        conflict_info = "CONFLICT!" if debate_result["conflict_detected"] else "AGREEMENT"
        print(f"   Debate: {conflict_info} (severity: {debate_result.get('conflict_severity', 'N/A')})")

        # ── Step 6: Final Decision ─────────────────────────────
        print("🎯 Making Final Decision...")
        final_output = self.decision_engine.make_decision(
            symbol, debate_result, current_price=current_price
        )

        # ── Step 7: Save to Memory ─────────────────────────────
        decision_id = self.memory.save_decision(symbol, final_output, price=current_price)

        action = final_output["final_decision"]["action"]
        conf = final_output["final_decision"]["confidence"]
        risk = final_output["final_decision"]["risk"]

        action_emoji = {"BUY": "🟢", "STRONG BUY": "💚", "SELL": "🔴",
                        "STRONG SELL": "❤️", "HOLD": "🟡"}.get(action, "⚪")
        print(f"\n{action_emoji} FINAL: {action} | Confidence: {conf:.0f}% | Risk: {risk}")
        print(f"   {final_output['final_decision']['reason'][:120]}...")

        return final_output

    def analyze_multiple(self, symbols: list) -> dict:
        """Analyze multiple assets and return all results."""
        results = {}
        for symbol in symbols:
            try:
                result = self.analyze(symbol)
                results[symbol] = result
            except Exception as e:
                logger.error(f"Analysis failed for {symbol}: {e}")
                results[symbol] = {"error": str(e), "asset": symbol}
        return results

    def watch(self, symbol: str, interval: int = REFRESH_INTERVAL_SECONDS):
        """Continuously analyze an asset at regular intervals."""
        print(f"\n🔄 Watch mode: {symbol} | Refreshing every {interval}s | Ctrl+C to stop\n")
        try:
            while True:
                result = self.analyze(symbol)
                print_result(result)
                print(f"\n⏳ Next update in {interval}s...")
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n👋 Watch mode stopped.")

    def print_summary_table(self, results: dict):
        """Print a summary table of multiple asset analyses."""
        if not RICH_AVAILABLE:
            print("\n=== SUMMARY ===")
            for symbol, r in results.items():
                if "error" not in r:
                    fd = r.get("final_decision", {})
                    print(f"{symbol}: {fd.get('action')} | {fd.get('confidence'):.0f}% | {fd.get('risk')}")
            return

        table = Table(title="📊 Multi-Asset Analysis Summary")
        table.add_column("Asset", style="cyan bold")
        table.add_column("Price")
        table.add_column("TA Signal")
        table.add_column("FA Signal")
        table.add_column("Final Decision", style="bold")
        table.add_column("Confidence")
        table.add_column("Risk")

        for symbol, r in results.items():
            if "error" in r:
                table.add_row(symbol, "ERROR", "-", "-", "-", "-", "-")
                continue

            ta = r.get("technical_analysis", {})
            fa = r.get("fundamental_analysis", {})
            fd = r.get("final_decision", {})
            price = r.get("current_price")

            action = fd.get("action", "HOLD")
            action_style = {
                "BUY": "green",
                "STRONG BUY": "bold green",
                "SELL": "red",
                "STRONG SELL": "bold red",
                "HOLD": "yellow"
            }.get(action, "white")

            table.add_row(
                symbol,
                f"${price:.2f}" if price else "N/A",
                f"{ta.get('action')} ({ta.get('confidence'):.0f}%)",
                f"{fa.get('action')} ({fa.get('confidence'):.0f}%)",
                Text(action, style=action_style),
                f"{fd.get('confidence'):.0f}%",
                fd.get("risk", "MEDIUM"),
            )

        console.print(table)


def print_result(result: dict, verbose: bool = False):
    """Print formatted analysis result."""
    if not result:
        return

    symbol = result.get("asset", "UNKNOWN")
    fd = result.get("final_decision", {})
    ta = result.get("technical_analysis", {})
    fa = result.get("fundamental_analysis", {})

    action = fd.get("action", "HOLD")
    conf = fd.get("confidence", 50)
    risk = fd.get("risk", "MEDIUM")

    output_lines = [
        f"\n{'━'*60}",
        f"  ANALYSIS: {symbol}",
        f"{'━'*60}",
        f"",
        f"  📈 TECHNICAL: {ta.get('action')} ({ta.get('confidence'):.0f}%)",
        f"     Trend: {ta.get('trend')} | RSI: {ta.get('indicators', {}).get('rsi', 'N/A')}",
        f"",
        f"  📰 FUNDAMENTAL: {fa.get('action')} ({fa.get('confidence'):.0f}%)",
        f"     Sentiment: {fa.get('sentiment')} | Valuation: {fa.get('valuation')}",
        f"",
        f"  ⚔️  DEBATE: {result.get('debate_summary', '')[:100]}...",
        f"",
        f"  🎯 FINAL DECISION: {action}",
        f"     Confidence: {conf:.0f}%  |  Risk: {risk}",
        f"     {fd.get('reason', '')[:150]}",
        f"{'━'*60}",
    ]

    print("\n".join(output_lines))

    if verbose:
        print("\n  📊 KEY SIGNALS:")
        for sig in fd.get("combined_signals", [])[:6]:
            print(f"    {sig}")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Financial Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --asset AAPL
  python main.py --assets AAPL BTC-USD TSLA MSFT
  python main.py --asset BTC-USD --watch
  python main.py --asset GOOGL --json
  python main.py --assets AAPL MSFT NVDA --table
        """
    )

    parser.add_argument("--asset", type=str, help="Single asset to analyze (e.g., AAPL, BTC-USD)")
    parser.add_argument("--assets", nargs="+", help="Multiple assets to analyze")
    parser.add_argument("--watch", action="store_true", help="Auto-refresh mode")
    parser.add_argument("--interval", type=int, default=60, help="Refresh interval in seconds")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--table", action="store_true", help="Summary table for multiple assets")
    parser.add_argument("--transformer", action="store_true", help="Use FinBERT transformer model")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--defaults", action="store_true", help="Analyze default assets")

    args = parser.parse_args()

    # Initialize system
    system = FinancialIntelligenceSystem(use_transformer=args.transformer)

    # Determine assets to analyze
    if args.defaults:
        symbols = DEFAULT_ASSETS
    elif args.assets:
        symbols = args.assets
    elif args.asset:
        symbols = [args.asset]
    else:
        print("⚠️ No asset specified. Use --asset AAPL or --assets AAPL BTC-USD")
        print("   Running with default: AAPL")
        symbols = ["AAPL"]

    # Run analysis
    if len(symbols) == 1 and args.watch:
        system.watch(symbols[0], interval=args.interval)
    elif len(symbols) == 1:
        result = system.analyze(symbols[0])
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            print_result(result, verbose=args.verbose)
    else:
        results = system.analyze_multiple(symbols)
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        elif args.table:
            system.print_summary_table(results)
        else:
            for symbol, result in results.items():
                if "error" not in result:
                    print_result(result, verbose=args.verbose)
            system.print_summary_table(results)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Backtest trading strategy on January 2026 data.

This script fetches historical data for January 2026 and evaluates the trading
strategy using all available metrics for all 5 trading pairs.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.api.binance_client import BinanceClient
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.backtest.evaluator import StrategyEvaluator


# Configuration
TRADING_PAIRS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
START_DATE = "2026-01-01"
END_DATE = "2026-01-31"
INTERVAL = "15m"
INITIAL_BALANCE = 10000.0
TRADING_FEE_PCT = 0.001  # 0.1%
SLIPPAGE_PCT = 0.0005  # 0.05%


def print_separator(char="=", length=70):
    """Print a separator line."""
    print(char * length)


def print_section_header(title):
    """Print a section header."""
    print(f"\n--- {title} ---")


def print_detailed_report(symbol: str, report, result):
    """Print detailed performance report for a symbol."""
    print_separator("=")
    print(f"DETAILED BACKTEST REPORT: {symbol}")
    print(f"Period: {START_DATE} to {END_DATE} | Interval: {INTERVAL}")
    print(f"Initial Balance: ${INITIAL_BALANCE:,.2f} | Final Balance: ${result.final_balance:,.2f}")
    print_separator("=")

    # Returns
    print_section_header("RETURNS")
    print(f"  Total Return:          ${report.returns['total_return']:,.2f}")
    print(f"  Total Return %:        {report.returns['total_return_pct']:.2f}%")
    print(f"  Annualized Return:     {report.returns['annualized_return']:.2f}%")
    print(f"  Avg Trade Return %:    {report.returns['avg_trade_return_pct']:.4f}%")

    # Risk Metrics
    print_section_header("RISK METRICS")
    print(f"  Max Drawdown:          {report.risk_metrics['max_drawdown_pct']:.2f}%")
    print(f"  Sharpe Ratio:          {report.risk_metrics['sharpe_ratio']:.2f}")
    print(f"  Sortino Ratio:         {report.risk_metrics['sortino_ratio']:.2f}")
    print(f"  Calmar Ratio:          {report.risk_metrics['calmar_ratio']:.2f}")
    print(f"  Volatility:            {report.risk_metrics['volatility_pct']:.2f}%")
    print(f"  VaR (95%):             {report.risk_metrics['var_95_pct']:.2f}%")

    # Trade Statistics
    print_section_header("TRADE STATISTICS")
    stats = report.trade_statistics
    print(f"  Total Trades:          {stats.get('total_trades', 0)}")
    print(f"  Winning Trades:        {stats.get('winning_trades', 0)}")
    print(f"  Losing Trades:         {stats.get('losing_trades', 0)}")
    print(f"  Win Rate:              {stats.get('win_rate_pct', 0):.2f}%")
    print(f"  Profit Factor:         {stats.get('profit_factor', 0):.2f}")
    print(f"  Avg Win:               ${stats.get('avg_win', 0):.2f}")
    print(f"  Avg Loss:              ${stats.get('avg_loss', 0):.2f}")
    print(f"  Win/Loss Ratio:        {stats.get('win_loss_ratio', 0):.2f}")
    print(f"  Expectancy:            ${stats.get('expectancy', 0):.2f}")
    print(f"  Largest Win:           ${stats.get('largest_win', 0):.2f}")
    print(f"  Largest Loss:          ${stats.get('largest_loss', 0):.2f}")
    print(f"  Avg Duration (hours):  {stats.get('avg_duration_hours', 0):.2f}")
    print(f"  Total Fees:            ${stats.get('total_fees', 0):.2f}")

    # Exit Reason Analysis
    print_section_header("EXIT REASON ANALYSIS")
    by_exit_reason = report.trade_analysis.get("by_exit_reason", {})
    if by_exit_reason:
        for reason, data in by_exit_reason.items():
            win_rate = 0
            if data["count"] > 0:
                # Count wins for this exit reason by checking PnL
                wins = sum(1 for t in result.trades if t.exit_reason == reason and t.pnl > 0)
                win_rate = (wins / data["count"]) * 100
            print(f"  {reason}:")
            print(f"    Count: {data['count']} | Total PnL: ${data['total_pnl']:.2f} | Win Rate: {win_rate:.1f}%")
    else:
        print("  No trades to analyze")

    # Streak Analysis
    print_section_header("STREAK ANALYSIS")
    streak = report.trade_analysis.get("streak_analysis", {})
    print(f"  Max Winning Streak:    {streak.get('max_winning_streak', 0)}")
    print(f"  Max Losing Streak:     {streak.get('max_losing_streak', 0)}")
    print(f"  Current Streak:        {streak.get('current_streak', 0)} ({streak.get('current_streak_type', 'none')})")

    # Time Analysis
    print_section_header("TIME ANALYSIS")
    time_analysis = report.trade_analysis.get("time_analysis", {})

    # By Hour
    by_hour = time_analysis.get("by_hour", {})
    if by_hour:
        print("  Performance by Hour (UTC):")
        sorted_hours = sorted(by_hour.keys())
        for hour in sorted_hours:
            data = by_hour[hour]
            win_rate = (data["wins"] / data["count"] * 100) if data["count"] > 0 else 0
            print(f"    {hour:02d}:00 - Count: {data['count']:3d} | PnL: ${data['total_pnl']:8.2f} | Win Rate: {win_rate:.1f}%")

    # By Day
    by_day = time_analysis.get("by_day", {})
    if by_day:
        print("\n  Performance by Day of Week:")
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        for day in day_order:
            if day in by_day:
                data = by_day[day]
                win_rate = (data["wins"] / data["count"] * 100) if data["count"] > 0 else 0
                print(f"    {day:9s} - Count: {data['count']:3d} | PnL: ${data['total_pnl']:8.2f} | Win Rate: {win_rate:.1f}%")

    print()


def main():
    """Run January 2026 backtest for all trading pairs."""
    print_separator("=")
    print("JANUARY 2026 BACKTEST - TRADING STRATEGY EVALUATION")
    print_separator("=")
    print(f"\nConfiguration:")
    print(f"  Date Range:      {START_DATE} to {END_DATE}")
    print(f"  Trading Pairs:   {', '.join(TRADING_PAIRS)}")
    print(f"  Interval:        {INTERVAL}")
    print(f"  Initial Balance: ${INITIAL_BALANCE:,.2f} per pair")
    print(f"  Trading Fee:     {TRADING_FEE_PCT * 100:.2f}%")
    print(f"  Slippage:        {SLIPPAGE_PCT * 100:.3f}%")
    print()

    # Initialize components
    print("Initializing Binance client...")
    client = BinanceClient()
    engine = BacktestEngine(client=client)
    evaluator = StrategyEvaluator()

    # Run backtests for all symbols
    print("\nRunning backtests for all trading pairs...")
    print("(This may take a moment if data needs to be fetched)\n")

    results = {}
    reports = {}

    for symbol in TRADING_PAIRS:
        print(f"Processing {symbol}...", end=" ", flush=True)
        try:
            config = BacktestConfig(
                symbol=symbol,
                start_date=START_DATE,
                end_date=END_DATE,
                interval=INTERVAL,
                initial_balance=INITIAL_BALANCE,
                trading_fee_pct=TRADING_FEE_PCT,
                slippage_pct=SLIPPAGE_PCT,
            )
            result = engine.run(config)
            results[symbol] = result

            # Generate detailed performance report
            report = evaluator.evaluate(result)
            reports[symbol] = report

            print(f"Done! ({result.total_trades} trades, {result.total_return_pct*100:.2f}% return)")
        except Exception as e:
            print(f"FAILED: {e}")
            results[symbol] = None
            reports[symbol] = None

    # Print detailed reports for each symbol
    print("\n" + "=" * 70)
    print("DETAILED RESULTS BY SYMBOL")
    print("=" * 70)

    for symbol in TRADING_PAIRS:
        if results[symbol] is not None and reports[symbol] is not None:
            print_detailed_report(symbol, reports[symbol], results[symbol])
        else:
            print(f"\n[SKIPPED] {symbol} - No data available\n")

    # Print comparison table
    print_separator("=")
    print("COMPARISON TABLE - ALL TRADING PAIRS")
    print_separator("=")

    valid_results = {k: v for k, v in results.items() if v is not None}

    if valid_results:
        comparison_df = evaluator.compare_results(valid_results)

        # Format and print the comparison table
        print(f"\n{'Symbol':<10} {'Return %':>10} {'Trades':>8} {'Win Rate':>10} {'Profit F':>10} {'Max DD %':>10} {'Sharpe':>10} {'Avg PnL':>12}")
        print("-" * 90)

        for _, row in comparison_df.iterrows():
            print(f"{row['symbol']:<10} {row['total_return_pct']:>10.2f} {row['total_trades']:>8} {row['win_rate_pct']:>10.2f} {row['profit_factor']:>10.2f} {row['max_drawdown_pct']:>10.2f} {row['sharpe_ratio']:>10.2f} ${row['avg_trade_pnl']:>10.2f}")

        print("-" * 90)

        # Summary statistics
        print("\nSUMMARY STATISTICS:")
        print(f"  Best Performer:       {comparison_df.loc[comparison_df['total_return_pct'].idxmax(), 'symbol']} ({comparison_df['total_return_pct'].max():.2f}%)")
        print(f"  Worst Performer:      {comparison_df.loc[comparison_df['total_return_pct'].idxmin(), 'symbol']} ({comparison_df['total_return_pct'].min():.2f}%)")
        print(f"  Average Return:       {comparison_df['total_return_pct'].mean():.2f}%")
        print(f"  Total Trades:         {comparison_df['total_trades'].sum()}")
        print(f"  Average Win Rate:     {comparison_df['win_rate_pct'].mean():.2f}%")
        print(f"  Average Sharpe:       {comparison_df['sharpe_ratio'].mean():.2f}")

        # Combined portfolio return (equal allocation)
        total_initial = INITIAL_BALANCE * len(valid_results)
        total_final = sum(r.final_balance for r in valid_results.values())
        portfolio_return = ((total_final - total_initial) / total_initial) * 100

        print(f"\n  PORTFOLIO (Equal Allocation):")
        print(f"    Total Initial:      ${total_initial:,.2f}")
        print(f"    Total Final:        ${total_final:,.2f}")
        print(f"    Portfolio Return:   {portfolio_return:.2f}%")
    else:
        print("\nNo valid results to compare.")

    print_separator("=")
    print("BACKTEST COMPLETE")
    print_separator("=")


if __name__ == "__main__":
    main()

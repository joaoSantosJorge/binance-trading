"""Strategy evaluation and performance reporting."""
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np

from .engine import BacktestResult, BacktestTrade
from ..utils.logger import get_logger

logger = get_logger("strategy_evaluator")


@dataclass
class PerformanceReport:
    """Comprehensive performance report."""

    returns: Dict[str, float]
    risk_metrics: Dict[str, float]
    trade_statistics: Dict[str, Any]
    monthly_returns: pd.DataFrame
    trade_analysis: Dict[str, Any]


class StrategyEvaluator:
    """
    Evaluates trading strategy performance.

    Provides:
    - Detailed performance metrics
    - Risk analysis
    - Trade statistics
    - Comparison between strategies/symbols
    """

    def evaluate(self, result: BacktestResult) -> PerformanceReport:
        """
        Generate comprehensive performance report.

        Args:
            result: BacktestResult from backtesting

        Returns:
            PerformanceReport with detailed analysis
        """
        returns = self._calculate_return_metrics(result)
        risk_metrics = self._calculate_risk_metrics(result)
        trade_stats = self._calculate_trade_statistics(result)
        monthly_returns = self._calculate_monthly_returns(result)
        trade_analysis = self._analyze_trades(result.trades)

        return PerformanceReport(
            returns=returns,
            risk_metrics=risk_metrics,
            trade_statistics=trade_stats,
            monthly_returns=monthly_returns,
            trade_analysis=trade_analysis,
        )

    def _calculate_return_metrics(self, result: BacktestResult) -> Dict[str, float]:
        """Calculate return-related metrics."""
        return {
            "total_return": result.total_return,
            "total_return_pct": result.total_return_pct * 100,
            "annualized_return": self._annualize_return(
                result.total_return_pct, result.equity_curve
            )
            * 100,
            "avg_trade_return_pct": (
                np.mean([t.pnl_pct for t in result.trades]) * 100
                if result.trades
                else 0
            ),
        }

    def _calculate_risk_metrics(self, result: BacktestResult) -> Dict[str, float]:
        """Calculate risk-related metrics."""
        if result.trades:
            returns = [t.pnl_pct for t in result.trades]
            volatility = np.std(returns, ddof=1) if len(returns) > 1 else 0
            downside_returns = [r for r in returns if r < 0]
            downside_std = (
                np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else 0
            )
        else:
            volatility = 0
            downside_std = 0

        sortino = (
            (result.total_return_pct / downside_std) if downside_std > 0 else 0
        )

        calmar = (
            (result.total_return_pct / result.max_drawdown)
            if result.max_drawdown > 0
            else 0
        )

        return {
            "max_drawdown_pct": result.max_drawdown * 100,
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "volatility_pct": volatility * 100,
            "var_95_pct": self._calculate_var(result.trades, 0.95) * 100,
        }

    def _calculate_trade_statistics(self, result: BacktestResult) -> Dict[str, Any]:
        """Calculate trade statistics."""
        if not result.trades:
            return {
                "total_trades": 0,
                "win_rate_pct": 0,
                "profit_factor": 0,
                "avg_win": 0,
                "avg_loss": 0,
                "win_loss_ratio": 0,
                "expectancy": 0,
                "avg_duration_hours": 0,
                "total_fees": 0,
            }

        win_loss_ratio = result.avg_win / result.avg_loss if result.avg_loss > 0 else 0
        expectancy = (result.win_rate * result.avg_win) - (
            (1 - result.win_rate) * result.avg_loss
        )

        return {
            "total_trades": result.total_trades,
            "winning_trades": result.winning_trades,
            "losing_trades": result.losing_trades,
            "win_rate_pct": result.win_rate * 100,
            "profit_factor": result.profit_factor,
            "avg_win": result.avg_win,
            "avg_loss": result.avg_loss,
            "win_loss_ratio": win_loss_ratio,
            "expectancy": expectancy,
            "largest_win": result.largest_win,
            "largest_loss": result.largest_loss,
            "avg_duration_hours": result.avg_trade_duration_hours,
            "total_fees": result.total_fees,
        }

    def _calculate_monthly_returns(self, result: BacktestResult) -> pd.DataFrame:
        """Calculate monthly return breakdown."""
        if result.equity_curve.empty:
            return pd.DataFrame()

        equity = result.equity_curve.copy()
        if "balance" not in equity.columns:
            return pd.DataFrame()

        equity["month"] = pd.to_datetime(equity.index).to_period("M")

        monthly = equity.groupby("month").agg(
            start_balance=("balance", "first"),
            end_balance=("balance", "last"),
        )

        monthly["return"] = (
            monthly["end_balance"] - monthly["start_balance"]
        ) / monthly["start_balance"]
        monthly["return_pct"] = monthly["return"] * 100

        return monthly

    def _analyze_trades(self, trades: List[BacktestTrade]) -> Dict[str, Any]:
        """Analyze trade patterns and statistics."""
        if not trades:
            return {
                "by_exit_reason": {},
                "streak_analysis": {},
                "time_analysis": {},
            }

        exit_reasons = {}
        for trade in trades:
            reason = trade.exit_reason
            if reason not in exit_reasons:
                exit_reasons[reason] = {"count": 0, "total_pnl": 0}
            exit_reasons[reason]["count"] += 1
            exit_reasons[reason]["total_pnl"] += trade.pnl

        streak_analysis = self._analyze_streaks(trades)

        time_analysis = self._analyze_by_time(trades)

        return {
            "by_exit_reason": exit_reasons,
            "streak_analysis": streak_analysis,
            "time_analysis": time_analysis,
        }

    def _analyze_streaks(self, trades: List[BacktestTrade]) -> Dict[str, int]:
        """Analyze winning and losing streaks."""
        if not trades:
            return {
                "max_winning_streak": 0,
                "max_losing_streak": 0,
                "current_streak": 0,
            }

        current_streak = 0
        max_win_streak = 0
        max_loss_streak = 0
        is_winning = None

        for trade in trades:
            if trade.pnl > 0:
                if is_winning is True:
                    current_streak += 1
                else:
                    current_streak = 1
                    is_winning = True
                max_win_streak = max(max_win_streak, current_streak)
            else:
                if is_winning is False:
                    current_streak += 1
                else:
                    current_streak = 1
                    is_winning = False
                max_loss_streak = max(max_loss_streak, current_streak)

        return {
            "max_winning_streak": max_win_streak,
            "max_losing_streak": max_loss_streak,
            "current_streak": current_streak if trades else 0,
            "current_streak_type": "win" if is_winning else "loss" if is_winning is False else "none",
        }

    def _analyze_by_time(self, trades: List[BacktestTrade]) -> Dict[str, Any]:
        """Analyze performance by time of day and day of week."""
        if not trades:
            return {"by_hour": {}, "by_day": {}}

        by_hour = {}
        by_day = {}

        for trade in trades:
            hour = trade.entry_time.hour
            day = trade.entry_time.strftime("%A")

            if hour not in by_hour:
                by_hour[hour] = {"count": 0, "wins": 0, "total_pnl": 0}
            by_hour[hour]["count"] += 1
            by_hour[hour]["total_pnl"] += trade.pnl
            if trade.pnl > 0:
                by_hour[hour]["wins"] += 1

            if day not in by_day:
                by_day[day] = {"count": 0, "wins": 0, "total_pnl": 0}
            by_day[day]["count"] += 1
            by_day[day]["total_pnl"] += trade.pnl
            if trade.pnl > 0:
                by_day[day]["wins"] += 1

        return {"by_hour": by_hour, "by_day": by_day}

    def _annualize_return(
        self, total_return: float, equity_curve: pd.DataFrame
    ) -> float:
        """Convert total return to annualized return."""
        if equity_curve.empty:
            return 0.0

        start_date = equity_curve.index[0]
        end_date = equity_curve.index[-1]
        days = (end_date - start_date).days

        if days <= 0:
            return 0.0

        years = days / 365
        if years == 0:
            return 0.0

        return ((1 + total_return) ** (1 / years)) - 1

    def _calculate_var(
        self, trades: List[BacktestTrade], confidence: float = 0.95
    ) -> float:
        """
        Calculate Value at Risk.

        Args:
            trades: List of trades
            confidence: Confidence level (0.95 = 95%)

        Returns:
            VaR as decimal
        """
        if not trades:
            return 0.0

        returns = [t.pnl_pct for t in trades]
        return np.percentile(returns, (1 - confidence) * 100)

    def compare_results(
        self, results: Dict[str, BacktestResult]
    ) -> pd.DataFrame:
        """
        Compare backtest results across multiple symbols/strategies.

        Args:
            results: Dictionary mapping names to BacktestResults

        Returns:
            DataFrame with comparison metrics
        """
        comparison = []

        for name, result in results.items():
            if result is None:
                continue

            comparison.append(
                {
                    "symbol": name,
                    "total_return_pct": result.total_return_pct * 100,
                    "total_trades": result.total_trades,
                    "win_rate_pct": result.win_rate * 100,
                    "profit_factor": result.profit_factor,
                    "max_drawdown_pct": result.max_drawdown * 100,
                    "sharpe_ratio": result.sharpe_ratio,
                    "avg_trade_pnl": result.avg_trade_pnl,
                }
            )

        return pd.DataFrame(comparison)

    def print_report(self, result: BacktestResult) -> None:
        """
        Print formatted performance report.

        Args:
            result: BacktestResult to report on
        """
        report = self.evaluate(result)

        print("\n" + "=" * 60)
        print(f"BACKTEST REPORT: {result.symbol}")
        print(f"Period: {result.start_date} to {result.end_date}")
        print("=" * 60)

        print("\n--- RETURNS ---")
        for key, value in report.returns.items():
            print(f"  {key}: {value:.2f}")

        print("\n--- RISK METRICS ---")
        for key, value in report.risk_metrics.items():
            print(f"  {key}: {value:.2f}")

        print("\n--- TRADE STATISTICS ---")
        for key, value in report.trade_statistics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")

        print("\n--- EXIT REASON ANALYSIS ---")
        for reason, stats in report.trade_analysis["by_exit_reason"].items():
            print(f"  {reason}: {stats['count']} trades, PnL: {stats['total_pnl']:.2f}")

        print("\n--- STREAK ANALYSIS ---")
        for key, value in report.trade_analysis["streak_analysis"].items():
            print(f"  {key}: {value}")

        print("\n" + "=" * 60)

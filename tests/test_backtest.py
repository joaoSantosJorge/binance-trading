"""Tests for backtesting components."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.backtest.engine import BacktestEngine, BacktestConfig, BacktestResult
from src.backtest.evaluator import StrategyEvaluator, PerformanceReport
from src.strategy.signal_generator import SignalGenerator


@pytest.fixture
def sample_historical_data():
    """Generate sample historical data for backtesting."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=500, freq="15min")
    base_price = 50000.0

    returns = np.random.normal(0.0001, 0.015, 500)
    close_prices = base_price * np.cumprod(1 + returns)

    df = pd.DataFrame(
        {
            "open": close_prices * (1 - np.abs(np.random.normal(0, 0.003, 500))),
            "high": close_prices * (1 + np.abs(np.random.normal(0, 0.008, 500))),
            "low": close_prices * (1 - np.abs(np.random.normal(0, 0.008, 500))),
            "close": close_prices,
            "volume": np.random.uniform(100, 1000, 500),
            "quote_volume": np.random.uniform(5000000, 50000000, 500),
            "trades": np.random.randint(1000, 10000, 500),
            "taker_buy_base": np.random.uniform(50, 500, 500),
            "taker_buy_quote": np.random.uniform(2500000, 25000000, 500),
            "ignore": [0] * 500,
        },
        index=dates,
    )
    return df


@pytest.fixture
def mock_backtest_engine(sample_historical_data, monkeypatch):
    """Create a backtest engine with mocked data fetching."""
    engine = BacktestEngine()

    def mock_fetch(*args, **kwargs):
        return sample_historical_data

    monkeypatch.setattr(engine, "fetch_data", mock_fetch)
    return engine


class TestBacktestEngine:
    """Tests for BacktestEngine."""

    def test_initialization(self):
        """Test BacktestEngine initialization."""
        engine = BacktestEngine()
        assert engine.signal_generator is not None

    def test_run_backtest(self, mock_backtest_engine):
        """Test running a backtest."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
            initial_balance=10000.0,
        )

        result = mock_backtest_engine.run(config)

        assert isinstance(result, BacktestResult)
        assert result.symbol == "BTCUSDT"
        assert result.initial_balance == 10000.0
        assert result.final_balance > 0

    def test_backtest_result_structure(self, mock_backtest_engine):
        """Test BacktestResult has all expected fields."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )

        result = mock_backtest_engine.run(config)

        assert hasattr(result, "total_return")
        assert hasattr(result, "total_return_pct")
        assert hasattr(result, "total_trades")
        assert hasattr(result, "winning_trades")
        assert hasattr(result, "losing_trades")
        assert hasattr(result, "win_rate")
        assert hasattr(result, "max_drawdown")
        assert hasattr(result, "sharpe_ratio")
        assert hasattr(result, "trades")
        assert hasattr(result, "equity_curve")

    def test_backtest_fees_applied(self, mock_backtest_engine):
        """Test that trading fees are applied."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
            trading_fee_pct=0.001,
        )

        result = mock_backtest_engine.run(config)

        if result.total_trades > 0:
            assert result.total_fees > 0

    def test_backtest_equity_curve(self, mock_backtest_engine):
        """Test equity curve generation."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )

        result = mock_backtest_engine.run(config)

        assert isinstance(result.equity_curve, pd.DataFrame)
        if not result.equity_curve.empty:
            assert "balance" in result.equity_curve.columns

    def test_backtest_config_defaults(self):
        """Test BacktestConfig default values."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )

        assert config.interval == "15m"
        assert config.initial_balance == 10000.0
        assert config.trading_fee_pct == 0.001
        assert config.slippage_pct == 0.0005


class TestStrategyEvaluator:
    """Tests for StrategyEvaluator."""

    @pytest.fixture
    def sample_backtest_result(self, mock_backtest_engine):
        """Generate a sample backtest result."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )
        return mock_backtest_engine.run(config)

    def test_evaluator_initialization(self):
        """Test StrategyEvaluator initialization."""
        evaluator = StrategyEvaluator()
        assert evaluator is not None

    def test_evaluate_returns_report(self, sample_backtest_result):
        """Test that evaluate returns PerformanceReport."""
        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(sample_backtest_result)

        assert isinstance(report, PerformanceReport)
        assert "returns" in dir(report)
        assert "risk_metrics" in dir(report)
        assert "trade_statistics" in dir(report)

    def test_return_metrics(self, sample_backtest_result):
        """Test return metrics calculation."""
        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(sample_backtest_result)

        assert "total_return" in report.returns
        assert "total_return_pct" in report.returns

    def test_risk_metrics(self, sample_backtest_result):
        """Test risk metrics calculation."""
        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(sample_backtest_result)

        assert "max_drawdown_pct" in report.risk_metrics
        assert "sharpe_ratio" in report.risk_metrics
        assert "sortino_ratio" in report.risk_metrics
        assert "volatility_pct" in report.risk_metrics

    def test_trade_statistics(self, sample_backtest_result):
        """Test trade statistics calculation."""
        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(sample_backtest_result)

        assert "total_trades" in report.trade_statistics
        assert "win_rate_pct" in report.trade_statistics
        assert "profit_factor" in report.trade_statistics
        assert "expectancy" in report.trade_statistics

    def test_compare_results(self, mock_backtest_engine):
        """Test comparing multiple backtest results."""
        evaluator = StrategyEvaluator()

        config1 = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )
        config2 = BacktestConfig(
            symbol="ETHUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
        )

        result1 = mock_backtest_engine.run(config1)
        result2 = mock_backtest_engine.run(config2)

        comparison = evaluator.compare_results({"BTCUSDT": result1, "ETHUSDT": result2})

        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2
        assert "symbol" in comparison.columns
        assert "total_return_pct" in comparison.columns

    def test_trade_analysis(self, sample_backtest_result):
        """Test trade analysis."""
        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(sample_backtest_result)

        assert "by_exit_reason" in report.trade_analysis
        assert "streak_analysis" in report.trade_analysis
        assert "time_analysis" in report.trade_analysis


class TestBacktestIntegration:
    """Integration tests for backtesting."""

    def test_full_backtest_workflow(self, mock_backtest_engine):
        """Test complete backtest workflow."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
            initial_balance=10000.0,
            trading_fee_pct=0.001,
            slippage_pct=0.0005,
        )
        result = mock_backtest_engine.run(config)

        evaluator = StrategyEvaluator()
        report = evaluator.evaluate(result)

        assert result.initial_balance == 10000.0
        assert result.final_balance > 0
        assert isinstance(report, PerformanceReport)

    def test_backtest_preserves_capital(self, mock_backtest_engine):
        """Test that backtest doesn't lose all capital unreasonably."""
        config = BacktestConfig(
            symbol="BTCUSDT",
            start_date="1 Jan 2023",
            end_date="1 Feb 2023",
            initial_balance=10000.0,
        )

        result = mock_backtest_engine.run(config)

        assert result.final_balance > result.initial_balance * 0.5

"""Tests for trading strategy components."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.strategy.signal_generator import SignalGenerator, SignalType, TradingSignal
from src.strategy.trading_strategy import (
    TradingStrategy,
    Position,
    PositionSide,
    TradeOrder,
    OrderType,
)


@pytest.fixture
def sample_ohlcv_df():
    """Generate sample OHLCV data with 300 candles."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=300, freq="15min")
    base_price = 100.0

    returns = np.random.normal(0, 0.01, 300)
    close_prices = base_price * np.cumprod(1 + returns)

    df = pd.DataFrame(
        {
            "open": close_prices * (1 - np.random.uniform(0, 0.005, 300)),
            "high": close_prices * (1 + np.random.uniform(0, 0.01, 300)),
            "low": close_prices * (1 - np.random.uniform(0, 0.01, 300)),
            "close": close_prices,
            "volume": np.random.uniform(1000, 10000, 300),
        },
        index=dates,
    )
    return df


@pytest.fixture
def oversold_df():
    """Generate data that triggers oversold condition."""
    dates = pd.date_range("2023-01-01", periods=300, freq="15min")

    prices = [100.0]
    for i in range(1, 200):
        prices.append(prices[-1] * 1.001)
    for i in range(200, 300):
        prices.append(prices[-1] * 0.995)

    close_prices = np.array(prices)

    df = pd.DataFrame(
        {
            "open": close_prices,
            "high": close_prices * 1.001,
            "low": close_prices * 0.999,
            "close": close_prices,
            "volume": np.ones(300) * 1000,
        },
        index=dates,
    )
    return df


class TestSignalGenerator:
    """Tests for SignalGenerator."""

    def test_initialization(self):
        """Test SignalGenerator initialization."""
        sg = SignalGenerator()
        assert sg.rsi is not None
        assert sg.macd is not None
        assert sg.ma is not None

    def test_calculate_indicators(self, sample_ohlcv_df):
        """Test indicator calculation."""
        sg = SignalGenerator()
        df = sg.calculate_indicators(sample_ohlcv_df)

        assert "rsi" in df.columns
        assert "macd" in df.columns
        assert "macd_signal" in df.columns
        assert "macd_hist" in df.columns
        assert "ema_fast" in df.columns
        assert "ema_slow" in df.columns
        assert "ema_trend" in df.columns

    def test_generate_signal_returns_trading_signal(self, sample_ohlcv_df):
        """Test that generate_signal returns TradingSignal."""
        sg = SignalGenerator()
        signal = sg.generate_signal(sample_ohlcv_df, "BTCUSDT")

        assert isinstance(signal, TradingSignal)
        assert signal.symbol == "BTCUSDT"
        assert isinstance(signal.signal, SignalType)
        assert signal.price > 0
        assert 0 <= signal.strength <= 1

    def test_generate_signal_insufficient_data(self):
        """Test signal with insufficient data."""
        sg = SignalGenerator()
        df = pd.DataFrame(
            {
                "open": [100] * 50,
                "high": [101] * 50,
                "low": [99] * 50,
                "close": [100] * 50,
                "volume": [1000] * 50,
            },
            index=pd.date_range("2023-01-01", periods=50, freq="15min"),
        )

        signal = sg.generate_signal(df, "BTCUSDT")
        assert signal.signal == SignalType.HOLD
        assert "Insufficient data" in signal.reason

    def test_get_indicator_summary(self, sample_ohlcv_df):
        """Test indicator summary."""
        sg = SignalGenerator()
        summary = sg.get_indicator_summary(sample_ohlcv_df, "BTCUSDT")

        assert "symbol" in summary
        assert "price" in summary
        assert "rsi" in summary
        assert "macd" in summary
        assert "moving_averages" in summary
        assert "trend" in summary


class TestTradingStrategy:
    """Tests for TradingStrategy."""

    def test_initialization(self):
        """Test TradingStrategy initialization."""
        strategy = TradingStrategy()
        assert strategy.stop_loss_pct > 0
        assert strategy.take_profit_pct > 0
        assert len(strategy.positions) == 0
        assert len(strategy.trade_history) == 0

    def test_calculate_stop_loss_long(self):
        """Test stop-loss calculation for long position."""
        strategy = TradingStrategy(stop_loss_pct=0.02)
        sl = strategy.calculate_stop_loss(100.0, PositionSide.LONG)
        assert sl == 98.0  # 100 * (1 - 0.02)

    def test_calculate_take_profit_long(self):
        """Test take-profit calculation for long position."""
        strategy = TradingStrategy(take_profit_pct=0.03)
        tp = strategy.calculate_take_profit(100.0, PositionSide.LONG)
        assert tp == 103.0  # 100 * (1 + 0.03)

    def test_open_position(self):
        """Test opening a position."""
        strategy = TradingStrategy()
        position = strategy.open_position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
        )

        assert isinstance(position, Position)
        assert position.symbol == "BTCUSDT"
        assert position.side == PositionSide.LONG
        assert position.entry_price == 50000.0
        assert position.quantity == 0.1
        assert position.stop_loss < position.entry_price
        assert position.take_profit > position.entry_price
        assert strategy.has_position("BTCUSDT")

    def test_close_position(self):
        """Test closing a position."""
        strategy = TradingStrategy()
        strategy.open_position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
        )

        result = strategy.close_position(
            symbol="BTCUSDT",
            exit_price=51000.0,
            reason="Test close",
        )

        assert result is not None
        assert result.pnl == (51000.0 - 50000.0) * 0.1
        assert result.pnl_percent == (51000.0 - 50000.0) / 50000.0
        assert not strategy.has_position("BTCUSDT")
        assert len(strategy.trade_history) == 1

    def test_should_exit_stop_loss(self):
        """Test stop-loss exit detection."""
        strategy = TradingStrategy(stop_loss_pct=0.02)
        position = Position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
            entry_time=datetime.utcnow(),
            stop_loss=49000.0,
            take_profit=51500.0,
        )

        should_exit, reason = strategy.should_exit_position(position, 48500.0)
        assert should_exit is True
        assert "stop loss" in reason.lower()

    def test_should_exit_take_profit(self):
        """Test take-profit exit detection."""
        strategy = TradingStrategy()
        position = Position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
            entry_time=datetime.utcnow(),
            stop_loss=49000.0,
            take_profit=51500.0,
        )

        should_exit, reason = strategy.should_exit_position(position, 52000.0)
        assert should_exit is True
        assert "take profit" in reason.lower()

    def test_trailing_stop_activation(self):
        """Test trailing stop activation."""
        strategy = TradingStrategy(
            trailing_activation_pct=0.02,
            trailing_distance_pct=0.01,
        )

        position = Position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
            entry_time=datetime.utcnow(),
            stop_loss=49000.0,
            take_profit=52000.0,
        )

        strategy.update_trailing_stop(position, 51500.0)
        assert position.trailing_stop_active is True
        assert position.trailing_stop_price is not None
        assert position.highest_price == 51500.0

    def test_process_buy_signal(self):
        """Test processing a buy signal."""
        strategy = TradingStrategy()
        signal = TradingSignal(
            signal=SignalType.BUY,
            symbol="BTCUSDT",
            price=50000.0,
            timestamp=pd.Timestamp.now(),
            strength=0.8,
            indicators={},
            reason="Test buy",
        )

        orders = strategy.process_signal(signal, position_size=0.1)
        assert len(orders) == 1
        assert orders[0].side == "BUY"
        assert orders[0].quantity == 0.1

    def test_process_sell_signal_with_position(self):
        """Test processing a sell signal with open position."""
        strategy = TradingStrategy()
        strategy.open_position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            entry_price=50000.0,
            quantity=0.1,
        )

        signal = TradingSignal(
            signal=SignalType.SELL,
            symbol="BTCUSDT",
            price=51000.0,
            timestamp=pd.Timestamp.now(),
            strength=0.8,
            indicators={},
            reason="Test sell",
        )

        orders = strategy.process_signal(signal, position_size=0.1)
        assert len(orders) == 1
        assert orders[0].side == "SELL"
        assert orders[0].quantity == 0.1

    def test_process_sell_signal_without_position(self):
        """Test processing a sell signal without position (should be ignored)."""
        strategy = TradingStrategy()

        signal = TradingSignal(
            signal=SignalType.SELL,
            symbol="BTCUSDT",
            price=51000.0,
            timestamp=pd.Timestamp.now(),
            strength=0.8,
            indicators={},
            reason="Test sell",
        )

        orders = strategy.process_signal(signal, position_size=0.1)
        assert len(orders) == 0

    def test_performance_summary(self):
        """Test performance summary calculation."""
        strategy = TradingStrategy()

        strategy.open_position("BTCUSDT", PositionSide.LONG, 50000, 0.1)
        strategy.close_position("BTCUSDT", 51000, reason="Win")

        strategy.open_position("BTCUSDT", PositionSide.LONG, 51000, 0.1)
        strategy.close_position("BTCUSDT", 50000, reason="Loss")

        summary = strategy.get_performance_summary()

        assert summary["total_trades"] == 2
        assert summary["winning_trades"] == 1
        assert summary["losing_trades"] == 1
        assert summary["win_rate"] == 0.5

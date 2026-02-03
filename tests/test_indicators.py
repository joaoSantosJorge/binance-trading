"""Tests for technical indicators."""
import pytest
import pandas as pd
import numpy as np

from src.indicators.rsi import RSI
from src.indicators.macd import MACD
from src.indicators.moving_average import MovingAverage


@pytest.fixture
def sample_prices():
    """Generate sample price data for testing."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=300, freq="15min")
    base_price = 100.0
    returns = np.random.normal(0, 0.02, 300)
    prices = base_price * np.cumprod(1 + returns)
    return pd.Series(prices, index=dates, name="close")


@pytest.fixture
def sample_df(sample_prices):
    """Generate sample OHLCV DataFrame."""
    df = pd.DataFrame(
        {
            "open": sample_prices * (1 - np.random.uniform(0, 0.01, len(sample_prices))),
            "high": sample_prices * (1 + np.random.uniform(0, 0.02, len(sample_prices))),
            "low": sample_prices * (1 - np.random.uniform(0, 0.02, len(sample_prices))),
            "close": sample_prices,
            "volume": np.random.uniform(1000, 10000, len(sample_prices)),
        },
        index=sample_prices.index,
    )
    return df


class TestRSI:
    """Tests for RSI indicator."""

    def test_rsi_initialization(self):
        """Test RSI initialization with defaults."""
        rsi = RSI()
        assert rsi.period == 14
        assert rsi.overbought == 70.0
        assert rsi.oversold == 30.0

    def test_rsi_custom_params(self):
        """Test RSI initialization with custom parameters."""
        rsi = RSI(period=7, overbought=80, oversold=20)
        assert rsi.period == 7
        assert rsi.overbought == 80.0
        assert rsi.oversold == 20.0

    def test_rsi_calculation(self, sample_prices):
        """Test RSI calculation returns valid values."""
        rsi = RSI()
        result = rsi.calculate(sample_prices)

        assert len(result) == len(sample_prices)
        valid_values = result.dropna()
        assert all(0 <= v <= 100 for v in valid_values)

    def test_rsi_from_df(self, sample_df):
        """Test RSI calculation from DataFrame."""
        rsi = RSI()
        result = rsi.calculate_from_df(sample_df, price_col="close")

        assert len(result) == len(sample_df)

    def test_rsi_overbought_signal(self):
        """Test RSI overbought detection."""
        rsi = RSI(overbought=70)

        assert rsi.is_overbought(75) is True
        assert rsi.is_overbought(70) is True
        assert rsi.is_overbought(65) is False

    def test_rsi_oversold_signal(self):
        """Test RSI oversold detection."""
        rsi = RSI(oversold=30)

        assert rsi.is_oversold(25) is True
        assert rsi.is_oversold(30) is True
        assert rsi.is_oversold(35) is False

    def test_rsi_get_signal(self):
        """Test RSI signal generation."""
        rsi = RSI()

        assert rsi.get_signal(25) == "BUY"
        assert rsi.get_signal(75) == "SELL"
        assert rsi.get_signal(50) is None
        assert rsi.get_signal(np.nan) is None

    def test_rsi_add_to_df(self, sample_df):
        """Test adding RSI column to DataFrame."""
        rsi = RSI()
        result_df = rsi.add_to_df(sample_df)

        assert "rsi" in result_df.columns
        assert len(result_df) == len(sample_df)


class TestMACD:
    """Tests for MACD indicator."""

    def test_macd_initialization(self):
        """Test MACD initialization with defaults."""
        macd = MACD()
        assert macd.fast_period == 12
        assert macd.slow_period == 26
        assert macd.signal_period == 9

    def test_macd_custom_params(self):
        """Test MACD initialization with custom parameters."""
        macd = MACD(fast_period=8, slow_period=21, signal_period=5)
        assert macd.fast_period == 8
        assert macd.slow_period == 21
        assert macd.signal_period == 5

    def test_macd_calculation(self, sample_prices):
        """Test MACD calculation returns valid components."""
        macd = MACD()
        result = macd.calculate(sample_prices)

        assert len(result.macd_line) == len(sample_prices)
        assert len(result.signal_line) == len(sample_prices)
        assert len(result.histogram) == len(sample_prices)

        assert not all(pd.isna(result.macd_line))
        assert not all(pd.isna(result.signal_line))

    def test_macd_histogram_relation(self, sample_prices):
        """Test that histogram = MACD line - Signal line."""
        macd = MACD()
        result = macd.calculate(sample_prices)

        expected_hist = result.macd_line - result.signal_line
        pd.testing.assert_series_equal(
            result.histogram, expected_hist, check_names=False
        )

    def test_macd_bullish_crossover(self):
        """Test MACD bullish crossover detection."""
        macd = MACD()

        assert macd.is_bullish_crossover(
            macd_current=1.0,
            signal_current=0.5,
            macd_prev=-0.5,
            signal_prev=0.5,
        ) is True

        assert macd.is_bullish_crossover(
            macd_current=0.5,
            signal_current=1.0,
            macd_prev=-0.5,
            signal_prev=0.5,
        ) is False

    def test_macd_bearish_crossover(self):
        """Test MACD bearish crossover detection."""
        macd = MACD()

        assert macd.is_bearish_crossover(
            macd_current=-0.5,
            signal_current=0.5,
            macd_prev=1.0,
            signal_prev=0.5,
        ) is True

        assert macd.is_bearish_crossover(
            macd_current=1.0,
            signal_current=0.5,
            macd_prev=-0.5,
            signal_prev=0.5,
        ) is False

    def test_macd_add_to_df(self, sample_df):
        """Test adding MACD columns to DataFrame."""
        macd = MACD()
        result_df = macd.add_to_df(sample_df)

        assert "macd" in result_df.columns
        assert "macd_signal" in result_df.columns
        assert "macd_hist" in result_df.columns


class TestMovingAverage:
    """Tests for Moving Average indicators."""

    def test_ma_initialization(self):
        """Test MA initialization with defaults."""
        ma = MovingAverage()
        assert ma.fast_period == 20
        assert ma.slow_period == 50
        assert ma.trend_period == 200

    def test_sma_calculation(self, sample_prices):
        """Test SMA calculation."""
        ma = MovingAverage()
        result = ma.sma(sample_prices, period=20)

        assert len(result) == len(sample_prices)
        assert result.iloc[19:].notna().all()

    def test_ema_calculation(self, sample_prices):
        """Test EMA calculation."""
        ma = MovingAverage()
        result = ma.ema(sample_prices, period=20)

        assert len(result) == len(sample_prices)
        assert not result.isna().all()

    def test_calculate_all(self, sample_prices):
        """Test calculating all MAs at once."""
        ma = MovingAverage()
        result = ma.calculate_all(sample_prices, ma_type="ema")

        assert "fast" in result
        assert "slow" in result
        assert "trend" in result

    def test_golden_cross(self):
        """Test golden cross detection."""
        ma = MovingAverage()

        assert ma.is_golden_cross(
            fast_current=110,
            slow_current=100,
            fast_prev=95,
            slow_prev=100,
        ) is True

        assert ma.is_golden_cross(
            fast_current=95,
            slow_current=100,
            fast_prev=110,
            slow_prev=100,
        ) is False

    def test_death_cross(self):
        """Test death cross detection."""
        ma = MovingAverage()

        assert ma.is_death_cross(
            fast_current=90,
            slow_current=100,
            fast_prev=105,
            slow_prev=100,
        ) is True

        assert ma.is_death_cross(
            fast_current=110,
            slow_current=100,
            fast_prev=90,
            slow_prev=100,
        ) is False

    def test_trend_signal(self):
        """Test trend detection."""
        ma = MovingAverage()

        assert ma.get_trend_signal(105, 100) == "UPTREND"
        assert ma.get_trend_signal(95, 100) == "DOWNTREND"
        assert ma.get_trend_signal(100, np.nan) is None

    def test_add_to_df(self, sample_df):
        """Test adding MA columns to DataFrame."""
        ma = MovingAverage()
        result_df = ma.add_to_df(sample_df, ma_type="ema")

        assert "EMA_20" in result_df.columns
        assert "EMA_50" in result_df.columns
        assert "EMA_200" in result_df.columns

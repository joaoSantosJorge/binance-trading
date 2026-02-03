"""MACD (Moving Average Convergence Divergence) indicator calculation."""
from dataclasses import dataclass
from typing import Optional, Tuple
import pandas as pd

from ..config import trading_config


@dataclass
class MACDResult:
    """Container for MACD calculation results."""

    macd_line: pd.Series
    signal_line: pd.Series
    histogram: pd.Series


class MACD:
    """
    Moving Average Convergence Divergence indicator.

    MACD shows the relationship between two EMAs:
    - MACD Line: Fast EMA - Slow EMA
    - Signal Line: EMA of MACD Line
    - Histogram: MACD Line - Signal Line

    Buy signal: MACD crosses above signal line
    Sell signal: MACD crosses below signal line
    """

    def __init__(
        self,
        fast_period: int = None,
        slow_period: int = None,
        signal_period: int = None,
    ):
        """
        Initialize MACD indicator.

        Args:
            fast_period: Fast EMA period (default from config)
            slow_period: Slow EMA period (default from config)
            signal_period: Signal line EMA period (default from config)
        """
        self.fast_period = fast_period or trading_config.macd_fast
        self.slow_period = slow_period or trading_config.macd_slow
        self.signal_period = signal_period or trading_config.macd_signal

    def calculate(self, prices: pd.Series) -> MACDResult:
        """
        Calculate MACD values.

        Args:
            prices: Series of closing prices

        Returns:
            MACDResult with macd_line, signal_line, and histogram
        """
        fast_ema = prices.ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = prices.ewm(span=self.slow_period, adjust=False).mean()

        macd_line = fast_ema - slow_ema

        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()

        histogram = macd_line - signal_line

        return MACDResult(
            macd_line=macd_line, signal_line=signal_line, histogram=histogram
        )

    def calculate_from_df(
        self, df: pd.DataFrame, price_col: str = "close"
    ) -> MACDResult:
        """
        Calculate MACD from a DataFrame.

        Args:
            df: DataFrame with price data
            price_col: Column name for closing prices

        Returns:
            MACDResult with all MACD components
        """
        return self.calculate(df[price_col])

    def is_bullish_crossover(
        self, macd_current: float, signal_current: float,
        macd_prev: float, signal_prev: float
    ) -> bool:
        """
        Check if MACD just crossed above signal line.

        Args:
            macd_current: Current MACD value
            signal_current: Current signal line value
            macd_prev: Previous MACD value
            signal_prev: Previous signal line value

        Returns:
            True if bullish crossover occurred
        """
        if any(pd.isna([macd_current, signal_current, macd_prev, signal_prev])):
            return False
        return macd_prev <= signal_prev and macd_current > signal_current

    def is_bearish_crossover(
        self, macd_current: float, signal_current: float,
        macd_prev: float, signal_prev: float
    ) -> bool:
        """
        Check if MACD just crossed below signal line.

        Args:
            macd_current: Current MACD value
            signal_current: Current signal line value
            macd_prev: Previous MACD value
            signal_prev: Previous signal line value

        Returns:
            True if bearish crossover occurred
        """
        if any(pd.isna([macd_current, signal_current, macd_prev, signal_prev])):
            return False
        return macd_prev >= signal_prev and macd_current < signal_current

    def get_crossover_signal(
        self, result: MACDResult, lookback: int = 1
    ) -> Optional[str]:
        """
        Get trading signal based on MACD crossover.

        Args:
            result: MACDResult from calculate()
            lookback: Number of periods to look back for crossover

        Returns:
            'BUY' for bullish crossover, 'SELL' for bearish, None otherwise
        """
        if len(result.macd_line) < lookback + 2:
            return None

        macd_current = result.macd_line.iloc[-1]
        signal_current = result.signal_line.iloc[-1]
        macd_prev = result.macd_line.iloc[-1 - lookback]
        signal_prev = result.signal_line.iloc[-1 - lookback]

        if self.is_bullish_crossover(
            macd_current, signal_current, macd_prev, signal_prev
        ):
            return "BUY"
        if self.is_bearish_crossover(
            macd_current, signal_current, macd_prev, signal_prev
        ):
            return "SELL"
        return None

    def get_histogram_signal(self, result: MACDResult) -> Optional[str]:
        """
        Get signal based on histogram direction.

        Args:
            result: MACDResult from calculate()

        Returns:
            'BUY' if histogram turning positive, 'SELL' if turning negative
        """
        if len(result.histogram) < 2:
            return None

        current = result.histogram.iloc[-1]
        previous = result.histogram.iloc[-2]

        if pd.isna(current) or pd.isna(previous):
            return None

        if previous < 0 and current >= 0:
            return "BUY"
        if previous > 0 and current <= 0:
            return "SELL"
        return None

    def add_to_df(
        self,
        df: pd.DataFrame,
        price_col: str = "close",
        prefix: str = "macd",
    ) -> pd.DataFrame:
        """
        Add MACD columns to DataFrame.

        Args:
            df: DataFrame with price data
            price_col: Column name for closing prices
            prefix: Prefix for new column names

        Returns:
            DataFrame with MACD columns added
        """
        df = df.copy()
        result = self.calculate(df[price_col])
        df[f"{prefix}"] = result.macd_line
        df[f"{prefix}_signal"] = result.signal_line
        df[f"{prefix}_hist"] = result.histogram
        return df

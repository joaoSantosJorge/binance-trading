"""Moving Average indicator calculations."""
from typing import Optional, Literal
import pandas as pd

from ..config import trading_config


class MovingAverage:
    """
    Moving Average indicators (SMA and EMA).

    - SMA (Simple Moving Average): Equal weight to all periods
    - EMA (Exponential Moving Average): More weight to recent prices

    Common signals:
    - Price above MA: Bullish
    - Price below MA: Bearish
    - Fast MA crosses above Slow MA: Golden Cross (bullish)
    - Fast MA crosses below Slow MA: Death Cross (bearish)
    """

    def __init__(
        self,
        fast_period: int = None,
        slow_period: int = None,
        trend_period: int = None,
    ):
        """
        Initialize Moving Average indicator.

        Args:
            fast_period: Fast MA period (default from config)
            slow_period: Slow MA period (default from config)
            trend_period: Trend MA period (default from config)
        """
        self.fast_period = fast_period or trading_config.ma_fast
        self.slow_period = slow_period or trading_config.ma_slow
        self.trend_period = trend_period or trading_config.ma_trend

    def sma(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Calculate Simple Moving Average.

        Args:
            prices: Series of prices
            period: Number of periods

        Returns:
            Series of SMA values
        """
        return prices.rolling(window=period).mean()

    def ema(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Calculate Exponential Moving Average.

        Args:
            prices: Series of prices
            period: Number of periods

        Returns:
            Series of EMA values
        """
        return prices.ewm(span=period, adjust=False).mean()

    def calculate(
        self,
        prices: pd.Series,
        period: int,
        ma_type: Literal["sma", "ema"] = "ema",
    ) -> pd.Series:
        """
        Calculate moving average of specified type.

        Args:
            prices: Series of prices
            period: Number of periods
            ma_type: 'sma' or 'ema'

        Returns:
            Series of MA values
        """
        if ma_type == "sma":
            return self.sma(prices, period)
        return self.ema(prices, period)

    def calculate_all(
        self,
        prices: pd.Series,
        ma_type: Literal["sma", "ema"] = "ema",
    ) -> dict:
        """
        Calculate all configured moving averages.

        Args:
            prices: Series of prices
            ma_type: 'sma' or 'ema'

        Returns:
            Dictionary with 'fast', 'slow', and 'trend' MAs
        """
        return {
            "fast": self.calculate(prices, self.fast_period, ma_type),
            "slow": self.calculate(prices, self.slow_period, ma_type),
            "trend": self.calculate(prices, self.trend_period, ma_type),
        }

    def is_price_above_ma(self, price: float, ma_value: float) -> bool:
        """
        Check if price is above moving average.

        Args:
            price: Current price
            ma_value: Moving average value

        Returns:
            True if price is above MA
        """
        if pd.isna(ma_value):
            return False
        return price > ma_value

    def is_price_below_ma(self, price: float, ma_value: float) -> bool:
        """
        Check if price is below moving average.

        Args:
            price: Current price
            ma_value: Moving average value

        Returns:
            True if price is below MA
        """
        if pd.isna(ma_value):
            return False
        return price < ma_value

    def is_golden_cross(
        self,
        fast_current: float,
        slow_current: float,
        fast_prev: float,
        slow_prev: float,
    ) -> bool:
        """
        Check for golden cross (fast MA crosses above slow MA).

        Args:
            fast_current: Current fast MA value
            slow_current: Current slow MA value
            fast_prev: Previous fast MA value
            slow_prev: Previous slow MA value

        Returns:
            True if golden cross occurred
        """
        if any(pd.isna([fast_current, slow_current, fast_prev, slow_prev])):
            return False
        return fast_prev <= slow_prev and fast_current > slow_current

    def is_death_cross(
        self,
        fast_current: float,
        slow_current: float,
        fast_prev: float,
        slow_prev: float,
    ) -> bool:
        """
        Check for death cross (fast MA crosses below slow MA).

        Args:
            fast_current: Current fast MA value
            slow_current: Current slow MA value
            fast_prev: Previous fast MA value
            slow_prev: Previous slow MA value

        Returns:
            True if death cross occurred
        """
        if any(pd.isna([fast_current, slow_current, fast_prev, slow_prev])):
            return False
        return fast_prev >= slow_prev and fast_current < slow_current

    def get_trend_signal(self, price: float, trend_ma: float) -> Optional[str]:
        """
        Get trend direction based on 200 EMA.

        Args:
            price: Current price
            trend_ma: Trend MA (200 EMA) value

        Returns:
            'UPTREND' or 'DOWNTREND', None if insufficient data
        """
        if pd.isna(trend_ma):
            return None
        return "UPTREND" if price > trend_ma else "DOWNTREND"

    def get_crossover_signal(
        self,
        fast_ma: pd.Series,
        slow_ma: pd.Series,
        lookback: int = 1,
    ) -> Optional[str]:
        """
        Get trading signal based on MA crossover.

        Args:
            fast_ma: Fast MA series
            slow_ma: Slow MA series
            lookback: Number of periods to look back

        Returns:
            'BUY' for golden cross, 'SELL' for death cross, None otherwise
        """
        if len(fast_ma) < lookback + 2 or len(slow_ma) < lookback + 2:
            return None

        if self.is_golden_cross(
            fast_ma.iloc[-1],
            slow_ma.iloc[-1],
            fast_ma.iloc[-1 - lookback],
            slow_ma.iloc[-1 - lookback],
        ):
            return "BUY"

        if self.is_death_cross(
            fast_ma.iloc[-1],
            slow_ma.iloc[-1],
            fast_ma.iloc[-1 - lookback],
            slow_ma.iloc[-1 - lookback],
        ):
            return "SELL"

        return None

    def add_to_df(
        self,
        df: pd.DataFrame,
        price_col: str = "close",
        ma_type: Literal["sma", "ema"] = "ema",
        prefix: str = "",
    ) -> pd.DataFrame:
        """
        Add moving average columns to DataFrame.

        Args:
            df: DataFrame with price data
            price_col: Column name for prices
            ma_type: 'sma' or 'ema'
            prefix: Prefix for column names

        Returns:
            DataFrame with MA columns added
        """
        df = df.copy()
        ma_prefix = f"{prefix}_" if prefix else ""
        ma_suffix = ma_type.upper()

        df[f"{ma_prefix}{ma_suffix}_{self.fast_period}"] = self.calculate(
            df[price_col], self.fast_period, ma_type
        )
        df[f"{ma_prefix}{ma_suffix}_{self.slow_period}"] = self.calculate(
            df[price_col], self.slow_period, ma_type
        )
        df[f"{ma_prefix}{ma_suffix}_{self.trend_period}"] = self.calculate(
            df[price_col], self.trend_period, ma_type
        )

        return df

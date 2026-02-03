"""RSI (Relative Strength Index) indicator calculation."""
from typing import Optional
import numpy as np
import pandas as pd

from ..config import trading_config


class RSI:
    """
    Relative Strength Index indicator.

    RSI measures the speed and magnitude of price movements.
    Values range from 0 to 100:
    - Above 70: Overbought (potential sell signal)
    - Below 30: Oversold (potential buy signal)
    """

    def __init__(
        self,
        period: int = None,
        overbought: float = None,
        oversold: float = None,
    ):
        """
        Initialize RSI indicator.

        Args:
            period: RSI calculation period (default from config)
            overbought: Overbought threshold (default from config)
            oversold: Oversold threshold (default from config)
        """
        self.period = period or trading_config.rsi_period
        self.overbought = overbought or trading_config.rsi_overbought
        self.oversold = oversold or trading_config.rsi_oversold

    def calculate(self, prices: pd.Series) -> pd.Series:
        """
        Calculate RSI values.

        Args:
            prices: Series of closing prices

        Returns:
            Series of RSI values (0-100)
        """
        delta = prices.diff()

        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)

        avg_gain = gain.ewm(alpha=1 / self.period, min_periods=self.period).mean()
        avg_loss = loss.ewm(alpha=1 / self.period, min_periods=self.period).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.replace([np.inf, -np.inf], np.nan)

        return rsi

    def calculate_from_df(
        self, df: pd.DataFrame, price_col: str = "close"
    ) -> pd.Series:
        """
        Calculate RSI from a DataFrame.

        Args:
            df: DataFrame with price data
            price_col: Column name for closing prices

        Returns:
            Series of RSI values
        """
        return self.calculate(df[price_col])

    def is_overbought(self, rsi_value: float) -> bool:
        """
        Check if RSI indicates overbought condition.

        Args:
            rsi_value: Current RSI value

        Returns:
            True if overbought
        """
        return rsi_value >= self.overbought

    def is_oversold(self, rsi_value: float) -> bool:
        """
        Check if RSI indicates oversold condition.

        Args:
            rsi_value: Current RSI value

        Returns:
            True if oversold
        """
        return rsi_value <= self.oversold

    def get_signal(self, rsi_value: float) -> Optional[str]:
        """
        Get trading signal based on RSI.

        Args:
            rsi_value: Current RSI value

        Returns:
            'BUY' if oversold, 'SELL' if overbought, None otherwise
        """
        if pd.isna(rsi_value):
            return None
        if self.is_oversold(rsi_value):
            return "BUY"
        if self.is_overbought(rsi_value):
            return "SELL"
        return None

    def add_to_df(
        self, df: pd.DataFrame, price_col: str = "close", col_name: str = "rsi"
    ) -> pd.DataFrame:
        """
        Add RSI column to DataFrame.

        Args:
            df: DataFrame with price data
            price_col: Column name for closing prices
            col_name: Name for the new RSI column

        Returns:
            DataFrame with RSI column added
        """
        df = df.copy()
        df[col_name] = self.calculate(df[price_col])
        return df

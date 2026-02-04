"""Signal generator combining multiple technical indicators."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any
import pandas as pd

from ..indicators import RSI, MACD, MovingAverage
from ..config import trading_config
from ..utils.logger import get_logger

logger = get_logger("signal_generator")


class SignalType(Enum):
    """Trading signal types."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE_LONG = "CLOSE_LONG"


@dataclass
class TradingSignal:
    """Container for trading signal with metadata."""

    signal: SignalType
    symbol: str
    price: float
    timestamp: pd.Timestamp
    strength: float  # 0.0 to 1.0, based on indicator alignment
    indicators: Dict[str, Any]
    reason: str


class SignalGenerator:
    """
    Generates trading signals by combining multiple indicators.

    Signal Logic:
    - BUY: RSI < 30 AND MACD crosses above signal AND price > MA200
    - SELL: RSI > 70 AND MACD crosses below signal
    - CLOSE_LONG: Price crosses below MA50
    """

    def __init__(
        self,
        rsi: RSI = None,
        macd: MACD = None,
        ma: MovingAverage = None,
    ):
        """
        Initialize signal generator with indicators.

        Args:
            rsi: RSI indicator instance
            macd: MACD indicator instance
            ma: MovingAverage indicator instance
        """
        self.rsi = rsi or RSI()
        self.macd = macd or MACD()
        self.ma = ma or MovingAverage()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all indicators and add to DataFrame.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with indicator columns added
        """
        df = df.copy()

        df["rsi"] = self.rsi.calculate(df["close"])

        macd_result = self.macd.calculate(df["close"])
        df["macd"] = macd_result.macd_line
        df["macd_signal"] = macd_result.signal_line
        df["macd_hist"] = macd_result.histogram

        df["ema_fast"] = self.ma.ema(df["close"], self.ma.fast_period)
        df["ema_slow"] = self.ma.ema(df["close"], self.ma.slow_period)
        df["ema_trend"] = self.ma.ema(df["close"], self.ma.trend_period)

        return df

    def _check_buy_conditions(self, df: pd.DataFrame) -> tuple[bool, float, str]:
        """
        Check if buy conditions are met.

        Conditions:
        1. RSI < 30 (oversold)
        2. MACD crosses above signal line
        3. Price above 200 EMA (uptrend)

        Returns:
            Tuple of (conditions_met, strength, reason)
        """
        if len(df) < 2:
            return False, 0.0, "Insufficient data"

        current = df.iloc[-1]
        previous = df.iloc[-2]

        conditions = []
        reasons = []
        strength = 0.0

        rsi_oversold = current["rsi"] <= self.rsi.oversold
        if rsi_oversold:
            conditions.append(True)
            reasons.append(f"RSI oversold ({current['rsi']:.1f})")
            strength += 0.33
        else:
            conditions.append(False)

        macd_crossover = self.macd.is_bullish_crossover(
            current["macd"],
            current["macd_signal"],
            previous["macd"],
            previous["macd_signal"],
        )
        if macd_crossover:
            conditions.append(True)
            reasons.append("MACD bullish crossover")
            strength += 0.33
        else:
            conditions.append(False)

        # Strategy B: Use 50 EMA instead of 200 EMA for trend confirmation
        price_above_trend = current["close"] > current["ema_slow"]
        if price_above_trend:
            conditions.append(True)
            reasons.append(f"Price above 50 EMA (uptrend)")
            strength += 0.34
        else:
            conditions.append(False)

        all_conditions_met = all(conditions)
        reason = " | ".join(reasons) if reasons else "No buy conditions met"

        return all_conditions_met, strength, reason

    def _check_sell_conditions(self, df: pd.DataFrame) -> tuple[bool, float, str]:
        """
        Check if sell conditions are met.

        Conditions:
        1. RSI > 70 (overbought)
        2. MACD crosses below signal line

        Returns:
            Tuple of (conditions_met, strength, reason)
        """
        if len(df) < 2:
            return False, 0.0, "Insufficient data"

        current = df.iloc[-1]
        previous = df.iloc[-2]

        conditions = []
        reasons = []
        strength = 0.0

        rsi_overbought = current["rsi"] >= self.rsi.overbought
        if rsi_overbought:
            conditions.append(True)
            reasons.append(f"RSI overbought ({current['rsi']:.1f})")
            strength += 0.5
        else:
            conditions.append(False)

        macd_crossover = self.macd.is_bearish_crossover(
            current["macd"],
            current["macd_signal"],
            previous["macd"],
            previous["macd_signal"],
        )
        if macd_crossover:
            conditions.append(True)
            reasons.append("MACD bearish crossover")
            strength += 0.5
        else:
            conditions.append(False)

        all_conditions_met = all(conditions)
        reason = " | ".join(reasons) if reasons else "No sell conditions met"

        return all_conditions_met, strength, reason

    def _check_close_long_conditions(
        self, df: pd.DataFrame
    ) -> tuple[bool, float, str]:
        """
        Check if close long conditions are met.

        Conditions:
        1. Price crosses below MA50

        Returns:
            Tuple of (conditions_met, strength, reason)
        """
        if len(df) < 2:
            return False, 0.0, "Insufficient data"

        current = df.iloc[-1]
        previous = df.iloc[-2]

        price_crossed_below = (
            previous["close"] >= previous["ema_slow"]
            and current["close"] < current["ema_slow"]
        )

        if price_crossed_below:
            reason = f"Price crossed below 50 EMA"
            return True, 1.0, reason

        return False, 0.0, "No close long conditions met"

    def generate_signal(
        self, df: pd.DataFrame, symbol: str
    ) -> TradingSignal:
        """
        Generate trading signal based on current market data.

        Args:
            df: DataFrame with OHLCV data (indicators will be calculated)
            symbol: Trading pair symbol

        Returns:
            TradingSignal with recommendation
        """
        df_with_indicators = self.calculate_indicators(df)

        if len(df_with_indicators) < self.ma.trend_period + 10:
            current = df_with_indicators.iloc[-1]
            return TradingSignal(
                signal=SignalType.HOLD,
                symbol=symbol,
                price=current["close"],
                timestamp=current.name,
                strength=0.0,
                indicators=self._get_current_indicators(df_with_indicators),
                reason="Insufficient data for reliable signals",
            )

        current = df_with_indicators.iloc[-1]

        buy_met, buy_strength, buy_reason = self._check_buy_conditions(
            df_with_indicators
        )
        if buy_met:
            logger.info(f"{symbol}: BUY signal - {buy_reason}")
            return TradingSignal(
                signal=SignalType.BUY,
                symbol=symbol,
                price=current["close"],
                timestamp=current.name,
                strength=buy_strength,
                indicators=self._get_current_indicators(df_with_indicators),
                reason=buy_reason,
            )

        sell_met, sell_strength, sell_reason = self._check_sell_conditions(
            df_with_indicators
        )
        if sell_met:
            logger.info(f"{symbol}: SELL signal - {sell_reason}")
            return TradingSignal(
                signal=SignalType.SELL,
                symbol=symbol,
                price=current["close"],
                timestamp=current.name,
                strength=sell_strength,
                indicators=self._get_current_indicators(df_with_indicators),
                reason=sell_reason,
            )

        close_met, close_strength, close_reason = self._check_close_long_conditions(
            df_with_indicators
        )
        if close_met:
            logger.info(f"{symbol}: CLOSE_LONG signal - {close_reason}")
            return TradingSignal(
                signal=SignalType.CLOSE_LONG,
                symbol=symbol,
                price=current["close"],
                timestamp=current.name,
                strength=close_strength,
                indicators=self._get_current_indicators(df_with_indicators),
                reason=close_reason,
            )

        return TradingSignal(
            signal=SignalType.HOLD,
            symbol=symbol,
            price=current["close"],
            timestamp=current.name,
            strength=0.0,
            indicators=self._get_current_indicators(df_with_indicators),
            reason="No trading conditions met",
        )

    def _get_current_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get current indicator values from DataFrame.

        Args:
            df: DataFrame with calculated indicators

        Returns:
            Dictionary of current indicator values
        """
        current = df.iloc[-1]
        return {
            "rsi": current.get("rsi"),
            "macd": current.get("macd"),
            "macd_signal": current.get("macd_signal"),
            "macd_hist": current.get("macd_hist"),
            "ema_fast": current.get("ema_fast"),
            "ema_slow": current.get("ema_slow"),
            "ema_trend": current.get("ema_trend"),
            "close": current.get("close"),
        }

    def get_indicator_summary(self, df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
        """
        Get a summary of all indicators for display.

        Args:
            df: DataFrame with OHLCV data
            symbol: Trading pair symbol

        Returns:
            Dictionary with indicator summary
        """
        df_with_indicators = self.calculate_indicators(df)
        current = df_with_indicators.iloc[-1]

        trend = "UPTREND" if current["close"] > current["ema_trend"] else "DOWNTREND"

        return {
            "symbol": symbol,
            "price": current["close"],
            "rsi": {
                "value": current["rsi"],
                "status": (
                    "oversold"
                    if current["rsi"] <= self.rsi.oversold
                    else "overbought"
                    if current["rsi"] >= self.rsi.overbought
                    else "neutral"
                ),
            },
            "macd": {
                "line": current["macd"],
                "signal": current["macd_signal"],
                "histogram": current["macd_hist"],
                "status": (
                    "bullish" if current["macd"] > current["macd_signal"] else "bearish"
                ),
            },
            "moving_averages": {
                "ema_fast": current["ema_fast"],
                "ema_slow": current["ema_slow"],
                "ema_trend": current["ema_trend"],
            },
            "trend": trend,
        }

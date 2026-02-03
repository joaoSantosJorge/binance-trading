"""Configuration management for the trading bot."""
import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class TradingConfig:
    """Trading configuration parameters."""

    # Trading pairs
    trading_pairs: List[str] = field(
        default_factory=lambda: ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
    )

    # Timeframes
    timeframes: List[str] = field(default_factory=lambda: ["15m", "1h"])
    primary_timeframe: str = "15m"

    # RSI parameters
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    # MACD parameters
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Moving Average parameters
    ma_fast: int = 20
    ma_slow: int = 50
    ma_trend: int = 200

    # Position sizing
    position_size_pct: float = 0.02  # 2% per trade
    max_positions_per_pair: int = 3
    max_portfolio_exposure: float = 0.10  # 10% max total exposure

    # Risk management
    max_daily_loss_pct: float = 0.05  # 5% max daily loss
    max_drawdown_pct: float = 0.10  # 10% max drawdown before pause
    consecutive_loss_cooldown: int = 3  # Cooldown after 3 consecutive losses
    cooldown_minutes: int = 60  # 1 hour cooldown

    # Trade parameters
    stop_loss_pct: float = 0.015  # 1.5% stop loss
    take_profit_pct: float = 0.03  # 3% take profit
    trailing_stop_activation_pct: float = 0.02  # Activate at 2% profit
    trailing_stop_distance_pct: float = 0.01  # Trail by 1%

    # Margin settings
    use_isolated_margin: bool = True
    max_leverage: int = 3

    # Fees and slippage
    trading_fee_pct: float = 0.001  # 0.1% per trade
    slippage_pct: float = 0.0005  # 0.05% slippage

    # Data settings
    candle_limit: int = 500  # Number of candles to fetch


@dataclass
class APIConfig:
    """API configuration from environment variables."""

    api_key: str = field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    use_testnet: bool = field(
        default_factory=lambda: os.getenv("BINANCE_TESTNET", "false").lower() == "true"
    )
    testnet_api_key: str = field(
        default_factory=lambda: os.getenv("BINANCE_TESTNET_API_KEY", "")
    )
    testnet_api_secret: str = field(
        default_factory=lambda: os.getenv("BINANCE_TESTNET_API_SECRET", "")
    )

    @property
    def active_api_key(self) -> str:
        """Get the active API key based on testnet setting."""
        return self.testnet_api_key if self.use_testnet else self.api_key

    @property
    def active_api_secret(self) -> str:
        """Get the active API secret based on testnet setting."""
        return self.testnet_api_secret if self.use_testnet else self.api_secret


# Global config instances
trading_config = TradingConfig()
api_config = APIConfig()

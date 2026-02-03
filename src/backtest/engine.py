"""Backtesting engine for strategy validation."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
import pandas as pd
import numpy as np

from ..api.binance_client import BinanceClient
from ..strategy.signal_generator import SignalGenerator, SignalType
from ..strategy.trading_strategy import TradingStrategy, Position, PositionSide
from ..risk.risk_manager import RiskManager
from ..portfolio.tracker import PortfolioTracker
from ..config import trading_config
from ..utils.logger import get_logger

logger = get_logger("backtest_engine")


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""

    symbol: str
    start_date: str
    end_date: str
    interval: str = "15m"
    initial_balance: float = 10000.0
    trading_fee_pct: float = 0.001
    slippage_pct: float = 0.0005
    use_cached_data: bool = True
    cache_dir: str = "data"


@dataclass
class BacktestTrade:
    """Record of a backtested trade."""

    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    side: str
    pnl: float
    pnl_pct: float
    exit_reason: str
    fees: float


@dataclass
class BacktestResult:
    """Results from a backtest run."""

    symbol: str
    start_date: str
    end_date: str
    interval: str
    initial_balance: float
    final_balance: float
    total_return: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    avg_trade_pnl: float
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    avg_trade_duration_hours: float
    total_fees: float
    trades: List[BacktestTrade] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)


class BacktestEngine:
    """
    Backtesting engine for strategy validation.

    Features:
    - Historical data fetching and caching
    - Realistic fee and slippage simulation
    - Performance metrics calculation
    - Equity curve generation
    """

    def __init__(
        self,
        client: BinanceClient = None,
        signal_generator: SignalGenerator = None,
    ):
        """
        Initialize backtest engine.

        Args:
            client: Binance client for data fetching
            signal_generator: Signal generator instance
        """
        self.client = client
        self.signal_generator = signal_generator or SignalGenerator()

    def fetch_data(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
        cache_dir: str = "data",
    ) -> pd.DataFrame:
        """
        Fetch historical data with caching.

        Args:
            symbol: Trading pair
            interval: Candlestick interval
            start_date: Start date string
            end_date: End date string
            use_cache: Whether to use cached data
            cache_dir: Directory for cache files

        Returns:
            DataFrame with OHLCV data
        """
        cache_path = Path(cache_dir)
        cache_path.mkdir(exist_ok=True)

        cache_file = (
            cache_path
            / f"{symbol}_{interval}_{start_date.replace(' ', '_')}_{end_date.replace(' ', '_')}.csv"
        )

        if use_cache and cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return df

        if self.client is None:
            raise ValueError("Binance client required for data fetching")

        logger.info(f"Fetching data for {symbol} from {start_date} to {end_date}")
        df = self.client.get_historical_klines(
            symbol=symbol,
            interval=interval,
            start_str=start_date,
            end_str=end_date,
        )

        if use_cache:
            df.to_csv(cache_file)
            logger.info(f"Data cached to {cache_file}")

        return df

    def run(self, config: BacktestConfig) -> BacktestResult:
        """
        Run backtest with given configuration.

        Args:
            config: Backtest configuration

        Returns:
            BacktestResult with performance metrics
        """
        logger.info(
            f"Starting backtest: {config.symbol} "
            f"from {config.start_date} to {config.end_date}"
        )

        df = self.fetch_data(
            symbol=config.symbol,
            interval=config.interval,
            start_date=config.start_date,
            end_date=config.end_date,
            use_cache=config.use_cached_data,
            cache_dir=config.cache_dir,
        )

        if len(df) < trading_config.ma_trend + 50:
            raise ValueError(
                f"Insufficient data: {len(df)} candles, "
                f"need at least {trading_config.ma_trend + 50}"
            )

        strategy = TradingStrategy(signal_generator=self.signal_generator)

        trades: List[BacktestTrade] = []
        equity_curve = []
        balance = config.initial_balance
        current_position: Optional[Position] = None

        warmup_period = trading_config.ma_trend + 10

        for i in range(warmup_period, len(df)):
            current_data = df.iloc[: i + 1]
            current_candle = df.iloc[i]
            current_price = current_candle["close"]
            current_time = current_candle.name

            equity_curve.append(
                {
                    "timestamp": current_time,
                    "balance": balance,
                    "price": current_price,
                }
            )

            if current_position:
                strategy.update_trailing_stop(current_position, current_price)
                should_exit, exit_reason = strategy.should_exit_position(
                    current_position, current_price
                )

                if should_exit:
                    exit_price = current_price * (1 - config.slippage_pct)
                    trade = self._close_position(
                        current_position,
                        exit_price,
                        current_time,
                        exit_reason,
                        config.trading_fee_pct,
                    )
                    trades.append(trade)
                    balance += trade.pnl
                    current_position = None
                    continue

            signal = self.signal_generator.generate_signal(current_data, config.symbol)

            if signal.signal == SignalType.BUY and current_position is None:
                position_value = balance * trading_config.position_size_pct
                entry_price = current_price * (1 + config.slippage_pct)
                quantity = position_value / entry_price

                current_position = strategy.open_position(
                    symbol=config.symbol,
                    side=PositionSide.LONG,
                    entry_price=entry_price,
                    quantity=quantity,
                    entry_time=current_time,
                )

            elif signal.signal in [SignalType.SELL, SignalType.CLOSE_LONG]:
                if current_position and current_position.side == PositionSide.LONG:
                    exit_price = current_price * (1 - config.slippage_pct)
                    trade = self._close_position(
                        current_position,
                        exit_price,
                        current_time,
                        signal.reason,
                        config.trading_fee_pct,
                    )
                    trades.append(trade)
                    balance += trade.pnl
                    current_position = None

        if current_position:
            final_price = df.iloc[-1]["close"] * (1 - config.slippage_pct)
            final_time = df.iloc[-1].name
            trade = self._close_position(
                current_position,
                final_price,
                final_time,
                "End of backtest",
                config.trading_fee_pct,
            )
            trades.append(trade)
            balance += trade.pnl

        equity_df = pd.DataFrame(equity_curve)
        if not equity_df.empty:
            equity_df = equity_df.set_index("timestamp")

        result = self._calculate_results(
            config=config,
            final_balance=balance,
            trades=trades,
            equity_df=equity_df,
        )

        logger.info(
            f"Backtest complete: {result.total_trades} trades, "
            f"Return: {result.total_return_pct*100:.2f}%, "
            f"Win rate: {result.win_rate*100:.1f}%"
        )

        return result

    def _close_position(
        self,
        position: Position,
        exit_price: float,
        exit_time: datetime,
        exit_reason: str,
        fee_pct: float,
    ) -> BacktestTrade:
        """
        Close position and create trade record.

        Args:
            position: Position to close
            exit_price: Exit price
            exit_time: Exit timestamp
            exit_reason: Reason for closing
            fee_pct: Trading fee percentage

        Returns:
            BacktestTrade record
        """
        entry_value = position.entry_price * position.quantity
        exit_value = exit_price * position.quantity
        fees = (entry_value + exit_value) * fee_pct

        if position.side == PositionSide.LONG:
            gross_pnl = exit_value - entry_value
        else:
            gross_pnl = entry_value - exit_value

        pnl = gross_pnl - fees
        pnl_pct = pnl / entry_value if entry_value > 0 else 0

        return BacktestTrade(
            entry_time=position.entry_time,
            exit_time=exit_time,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            side=position.side.value,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_reason,
            fees=fees,
        )

    def _calculate_results(
        self,
        config: BacktestConfig,
        final_balance: float,
        trades: List[BacktestTrade],
        equity_df: pd.DataFrame,
    ) -> BacktestResult:
        """
        Calculate comprehensive backtest results.

        Args:
            config: Backtest configuration
            final_balance: Final account balance
            trades: List of completed trades
            equity_df: Equity curve DataFrame

        Returns:
            BacktestResult with all metrics
        """
        total_return = final_balance - config.initial_balance
        total_return_pct = total_return / config.initial_balance

        winning_trades = [t for t in trades if t.pnl > 0]
        losing_trades = [t for t in trades if t.pnl <= 0]

        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))

        durations = [
            (t.exit_time - t.entry_time).total_seconds() / 3600 for t in trades
        ]

        returns = [t.pnl_pct for t in trades]
        sharpe = self._calculate_sharpe(returns)
        max_dd = self._calculate_max_drawdown(equity_df)

        return BacktestResult(
            symbol=config.symbol,
            start_date=config.start_date,
            end_date=config.end_date,
            interval=config.interval,
            initial_balance=config.initial_balance,
            final_balance=final_balance,
            total_return=total_return,
            total_return_pct=total_return_pct,
            total_trades=len(trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=len(winning_trades) / len(trades) if trades else 0,
            profit_factor=total_wins / total_losses if total_losses > 0 else float("inf"),
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            avg_trade_pnl=np.mean([t.pnl for t in trades]) if trades else 0,
            avg_win=total_wins / len(winning_trades) if winning_trades else 0,
            avg_loss=total_losses / len(losing_trades) if losing_trades else 0,
            largest_win=max((t.pnl for t in trades), default=0),
            largest_loss=min((t.pnl for t in trades), default=0),
            avg_trade_duration_hours=np.mean(durations) if durations else 0,
            total_fees=sum(t.fees for t in trades),
            trades=trades,
            equity_curve=equity_df,
        )

    def _calculate_sharpe(self, returns: List[float], risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio from trade returns."""
        if len(returns) < 2:
            return 0.0

        returns_array = np.array(returns)
        mean_return = np.mean(returns_array)
        std_return = np.std(returns_array, ddof=1)

        if std_return == 0:
            return 0.0

        trades_per_day = 4
        annualized = np.sqrt(365 * trades_per_day)
        return ((mean_return - risk_free_rate) / std_return) * annualized

    def _calculate_max_drawdown(self, equity_df: pd.DataFrame) -> float:
        """Calculate maximum drawdown from equity curve."""
        if equity_df.empty or "balance" not in equity_df.columns:
            return 0.0

        values = equity_df["balance"].values
        peak = values[0]
        max_drawdown = 0.0

        for value in values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)

        return max_drawdown

    def run_multi_symbol(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        interval: str = "15m",
        initial_balance: float = 10000.0,
    ) -> Dict[str, BacktestResult]:
        """
        Run backtest for multiple symbols.

        Args:
            symbols: List of trading pairs
            start_date: Start date
            end_date: End date
            interval: Candlestick interval
            initial_balance: Starting balance per symbol

        Returns:
            Dictionary mapping symbols to results
        """
        results = {}

        for symbol in symbols:
            config = BacktestConfig(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                initial_balance=initial_balance,
            )

            try:
                results[symbol] = self.run(config)
            except Exception as e:
                logger.error(f"Backtest failed for {symbol}: {e}")
                results[symbol] = None

        return results

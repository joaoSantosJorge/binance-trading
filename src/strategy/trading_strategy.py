"""Trading strategy with entry/exit logic and position management."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum
import pandas as pd

from .signal_generator import SignalGenerator, TradingSignal, SignalType
from ..config import trading_config
from ..utils.logger import get_logger

logger = get_logger("trading_strategy")


class PositionSide(Enum):
    """Position side."""

    LONG = "LONG"
    SHORT = "SHORT"


class OrderType(Enum):
    """Order type."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"


@dataclass
class Position:
    """Active position information."""

    symbol: str
    side: PositionSide
    entry_price: float
    quantity: float
    entry_time: datetime
    stop_loss: float
    take_profit: float
    trailing_stop_active: bool = False
    trailing_stop_price: Optional[float] = None
    highest_price: Optional[float] = None  # For trailing stop calculation


@dataclass
class TradeOrder:
    """Order to be executed."""

    symbol: str
    side: str  # 'BUY' or 'SELL'
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    stop_price: Optional[float] = None
    reason: str = ""


@dataclass
class TradeResult:
    """Result of a completed trade."""

    symbol: str
    side: PositionSide
    entry_price: float
    exit_price: float
    quantity: float
    entry_time: datetime
    exit_time: datetime
    pnl: float
    pnl_percent: float
    exit_reason: str


class TradingStrategy:
    """
    Trading strategy implementation.

    Handles:
    - Entry logic based on signals
    - Position tracking
    - Stop-loss and take-profit management
    - Trailing stop activation and updates
    - Exit logic
    """

    def __init__(
        self,
        signal_generator: SignalGenerator = None,
        stop_loss_pct: float = None,
        take_profit_pct: float = None,
        trailing_activation_pct: float = None,
        trailing_distance_pct: float = None,
    ):
        """
        Initialize trading strategy.

        Args:
            signal_generator: Signal generator instance
            stop_loss_pct: Stop loss percentage (default from config)
            take_profit_pct: Take profit percentage (default from config)
            trailing_activation_pct: Trailing stop activation (default from config)
            trailing_distance_pct: Trailing stop distance (default from config)
        """
        self.signal_generator = signal_generator or SignalGenerator()
        self.stop_loss_pct = stop_loss_pct or trading_config.stop_loss_pct
        self.take_profit_pct = take_profit_pct or trading_config.take_profit_pct
        self.trailing_activation_pct = (
            trailing_activation_pct or trading_config.trailing_stop_activation_pct
        )
        self.trailing_distance_pct = (
            trailing_distance_pct or trading_config.trailing_stop_distance_pct
        )

        self.positions: Dict[str, Position] = {}
        self.trade_history: List[TradeResult] = []

    def has_position(self, symbol: str) -> bool:
        """Check if there's an open position for a symbol."""
        return symbol in self.positions

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get open position for a symbol."""
        return self.positions.get(symbol)

    def calculate_stop_loss(
        self, entry_price: float, side: PositionSide
    ) -> float:
        """
        Calculate stop loss price.

        Args:
            entry_price: Entry price
            side: Position side

        Returns:
            Stop loss price
        """
        if side == PositionSide.LONG:
            return entry_price * (1 - self.stop_loss_pct)
        return entry_price * (1 + self.stop_loss_pct)

    def calculate_take_profit(
        self, entry_price: float, side: PositionSide
    ) -> float:
        """
        Calculate take profit price.

        Args:
            entry_price: Entry price
            side: Position side

        Returns:
            Take profit price
        """
        if side == PositionSide.LONG:
            return entry_price * (1 + self.take_profit_pct)
        return entry_price * (1 - self.take_profit_pct)

    def update_trailing_stop(
        self, position: Position, current_price: float
    ) -> Optional[float]:
        """
        Update trailing stop for a position.

        Args:
            position: Current position
            current_price: Current market price

        Returns:
            New trailing stop price if updated, None otherwise
        """
        if position.side != PositionSide.LONG:
            return None

        profit_pct = (current_price - position.entry_price) / position.entry_price

        if profit_pct >= self.trailing_activation_pct:
            position.trailing_stop_active = True

            if position.highest_price is None or current_price > position.highest_price:
                position.highest_price = current_price

            new_trailing_stop = position.highest_price * (
                1 - self.trailing_distance_pct
            )

            if (
                position.trailing_stop_price is None
                or new_trailing_stop > position.trailing_stop_price
            ):
                position.trailing_stop_price = new_trailing_stop
                return new_trailing_stop

        return None

    def should_exit_position(
        self, position: Position, current_price: float
    ) -> tuple[bool, str]:
        """
        Check if position should be exited based on price levels.

        Args:
            position: Current position
            current_price: Current market price

        Returns:
            Tuple of (should_exit, reason)
        """
        if position.side == PositionSide.LONG:
            if current_price <= position.stop_loss:
                return True, "Stop loss triggered"

            if current_price >= position.take_profit:
                return True, "Take profit triggered"

            if position.trailing_stop_active and position.trailing_stop_price:
                if current_price <= position.trailing_stop_price:
                    return True, "Trailing stop triggered"

        return False, ""

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        entry_price: float,
        quantity: float,
        entry_time: datetime = None,
    ) -> Position:
        """
        Open a new position.

        Args:
            symbol: Trading pair
            side: Position side
            entry_price: Entry price
            quantity: Position size
            entry_time: Entry timestamp

        Returns:
            Created Position object
        """
        entry_time = entry_time or datetime.utcnow()

        position = Position(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            quantity=quantity,
            entry_time=entry_time,
            stop_loss=self.calculate_stop_loss(entry_price, side),
            take_profit=self.calculate_take_profit(entry_price, side),
        )

        self.positions[symbol] = position
        logger.info(
            f"Opened {side.value} position: {symbol} @ {entry_price}, "
            f"qty={quantity}, SL={position.stop_loss:.2f}, TP={position.take_profit:.2f}"
        )

        return position

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        exit_time: datetime = None,
        reason: str = "Manual close",
    ) -> Optional[TradeResult]:
        """
        Close an existing position.

        Args:
            symbol: Trading pair
            exit_price: Exit price
            exit_time: Exit timestamp
            reason: Reason for closing

        Returns:
            TradeResult if position existed, None otherwise
        """
        position = self.positions.pop(symbol, None)
        if not position:
            logger.warning(f"No position to close for {symbol}")
            return None

        exit_time = exit_time or datetime.utcnow()

        if position.side == PositionSide.LONG:
            pnl = (exit_price - position.entry_price) * position.quantity
            pnl_percent = (exit_price - position.entry_price) / position.entry_price
        else:
            pnl = (position.entry_price - exit_price) * position.quantity
            pnl_percent = (position.entry_price - exit_price) / position.entry_price

        result = TradeResult(
            symbol=symbol,
            side=position.side,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            entry_time=position.entry_time,
            exit_time=exit_time,
            pnl=pnl,
            pnl_percent=pnl_percent,
            exit_reason=reason,
        )

        self.trade_history.append(result)
        logger.info(
            f"Closed {position.side.value} position: {symbol} @ {exit_price}, "
            f"PnL={pnl:.4f} ({pnl_percent*100:.2f}%), reason={reason}"
        )

        return result

    def process_signal(
        self,
        signal: TradingSignal,
        position_size: float,
        current_time: datetime = None,
    ) -> List[TradeOrder]:
        """
        Process a trading signal and generate orders.

        Args:
            signal: Trading signal from signal generator
            position_size: Position size in base currency
            current_time: Current timestamp

        Returns:
            List of TradeOrder objects to execute
        """
        orders = []
        current_time = current_time or datetime.utcnow()
        symbol = signal.symbol

        position = self.get_position(symbol)

        if signal.signal == SignalType.BUY:
            if not position:
                orders.append(
                    TradeOrder(
                        symbol=symbol,
                        side="BUY",
                        order_type=OrderType.MARKET,
                        quantity=position_size,
                        reason=signal.reason,
                    )
                )
                logger.info(f"Generated BUY order for {symbol}: {signal.reason}")

        elif signal.signal == SignalType.SELL:
            if position and position.side == PositionSide.LONG:
                orders.append(
                    TradeOrder(
                        symbol=symbol,
                        side="SELL",
                        order_type=OrderType.MARKET,
                        quantity=position.quantity,
                        reason=signal.reason,
                    )
                )
                logger.info(f"Generated SELL order for {symbol}: {signal.reason}")

        elif signal.signal == SignalType.CLOSE_LONG:
            if position and position.side == PositionSide.LONG:
                orders.append(
                    TradeOrder(
                        symbol=symbol,
                        side="SELL",
                        order_type=OrderType.MARKET,
                        quantity=position.quantity,
                        reason=signal.reason,
                    )
                )
                logger.info(f"Generated CLOSE order for {symbol}: {signal.reason}")

        return orders

    def check_and_update_positions(
        self, prices: Dict[str, float]
    ) -> List[TradeOrder]:
        """
        Check all positions for stop-loss, take-profit, or trailing stop.

        Args:
            prices: Dictionary mapping symbols to current prices

        Returns:
            List of exit orders to execute
        """
        orders = []

        for symbol, position in list(self.positions.items()):
            current_price = prices.get(symbol)
            if current_price is None:
                continue

            self.update_trailing_stop(position, current_price)

            should_exit, reason = self.should_exit_position(position, current_price)

            if should_exit:
                orders.append(
                    TradeOrder(
                        symbol=symbol,
                        side="SELL" if position.side == PositionSide.LONG else "BUY",
                        order_type=OrderType.MARKET,
                        quantity=position.quantity,
                        reason=reason,
                    )
                )
                logger.info(f"Exit order generated for {symbol}: {reason}")

        return orders

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        position_size: float,
    ) -> tuple[TradingSignal, List[TradeOrder]]:
        """
        Evaluate market data and generate signals/orders.

        This is the main method to call for strategy evaluation.

        Args:
            df: DataFrame with OHLCV data
            symbol: Trading pair symbol
            position_size: Position size to use for orders

        Returns:
            Tuple of (signal, orders)
        """
        signal = self.signal_generator.generate_signal(df, symbol)

        orders = self.process_signal(signal, position_size)

        return signal, orders

    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get performance summary of completed trades.

        Returns:
            Dictionary with performance metrics
        """
        if not self.trade_history:
            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "avg_pnl": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
            }

        total_trades = len(self.trade_history)
        winning_trades = [t for t in self.trade_history if t.pnl > 0]
        losing_trades = [t for t in self.trade_history if t.pnl <= 0]

        total_pnl = sum(t.pnl for t in self.trade_history)
        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))

        return {
            "total_trades": total_trades,
            "winning_trades": len(winning_trades),
            "losing_trades": len(losing_trades),
            "win_rate": len(winning_trades) / total_trades if total_trades > 0 else 0,
            "total_pnl": total_pnl,
            "avg_pnl": total_pnl / total_trades if total_trades > 0 else 0,
            "avg_win": (
                total_wins / len(winning_trades) if winning_trades else 0
            ),
            "avg_loss": (
                total_losses / len(losing_trades) if losing_trades else 0
            ),
            "profit_factor": (
                total_wins / total_losses if total_losses > 0 else float("inf")
            ),
        }

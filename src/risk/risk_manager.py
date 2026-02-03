"""Risk management for trading operations."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import deque

from ..config import trading_config
from ..utils.logger import get_logger

logger = get_logger("risk_manager")


@dataclass
class DailyStats:
    """Daily trading statistics."""

    date: datetime
    starting_balance: float
    current_balance: float
    trades_count: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0

    @property
    def daily_return(self) -> float:
        """Calculate daily return percentage."""
        if self.starting_balance == 0:
            return 0.0
        return (self.current_balance - self.starting_balance) / self.starting_balance


@dataclass
class PositionRisk:
    """Risk assessment for a potential position."""

    symbol: str
    can_trade: bool
    reason: str
    max_position_size: float
    risk_score: float  # 0.0 (low risk) to 1.0 (high risk)


class RiskManager:
    """
    Risk management for trading operations.

    Handles:
    - Position sizing based on account balance
    - Maximum portfolio exposure limits
    - Daily loss limits
    - Maximum drawdown monitoring
    - Consecutive loss cooldowns
    """

    def __init__(
        self,
        initial_balance: float,
        position_size_pct: float = None,
        max_positions_per_pair: int = None,
        max_portfolio_exposure: float = None,
        max_daily_loss_pct: float = None,
        max_drawdown_pct: float = None,
        consecutive_loss_limit: int = None,
        cooldown_minutes: int = None,
    ):
        """
        Initialize risk manager.

        Args:
            initial_balance: Starting account balance in quote currency (USDT)
            position_size_pct: Max position size as % of balance
            max_positions_per_pair: Max concurrent positions per trading pair
            max_portfolio_exposure: Max total exposure as % of balance
            max_daily_loss_pct: Max daily loss before pausing
            max_drawdown_pct: Max drawdown before stopping
            consecutive_loss_limit: Losses before cooldown
            cooldown_minutes: Cooldown duration in minutes
        """
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.peak_balance = initial_balance

        self.position_size_pct = (
            position_size_pct or trading_config.position_size_pct
        )
        self.max_positions_per_pair = (
            max_positions_per_pair or trading_config.max_positions_per_pair
        )
        self.max_portfolio_exposure = (
            max_portfolio_exposure or trading_config.max_portfolio_exposure
        )
        self.max_daily_loss_pct = (
            max_daily_loss_pct or trading_config.max_daily_loss_pct
        )
        self.max_drawdown_pct = (
            max_drawdown_pct or trading_config.max_drawdown_pct
        )
        self.consecutive_loss_limit = (
            consecutive_loss_limit or trading_config.consecutive_loss_cooldown
        )
        self.cooldown_minutes = (
            cooldown_minutes or trading_config.cooldown_minutes
        )

        self.active_positions: Dict[str, int] = {}  # symbol -> position count
        self.total_exposure: float = 0.0

        self.consecutive_losses = 0
        self.cooldown_until: Optional[datetime] = None

        self.daily_stats: Dict[str, DailyStats] = {}
        self._init_daily_stats()

        self.loss_history: deque = deque(maxlen=100)

    def _init_daily_stats(self) -> None:
        """Initialize daily stats for today."""
        today = datetime.utcnow().date()
        today_key = str(today)
        if today_key not in self.daily_stats:
            self.daily_stats[today_key] = DailyStats(
                date=datetime.utcnow(),
                starting_balance=self.current_balance,
                current_balance=self.current_balance,
            )

    def _get_today_stats(self) -> DailyStats:
        """Get or create today's stats."""
        self._init_daily_stats()
        today_key = str(datetime.utcnow().date())
        return self.daily_stats[today_key]

    def update_balance(self, new_balance: float) -> None:
        """
        Update current balance and peak.

        Args:
            new_balance: New account balance
        """
        self.current_balance = new_balance
        if new_balance > self.peak_balance:
            self.peak_balance = new_balance

        today_stats = self._get_today_stats()
        today_stats.current_balance = new_balance

    def calculate_position_size(
        self,
        symbol: str,
        current_price: float,
    ) -> float:
        """
        Calculate maximum position size for a trade.

        Position size is the smaller of:
        1. percentage of balance
        2. remaining available exposure

        Args:
            symbol: Trading pair
            current_price: Current asset price

        Returns:
            Maximum position size in base currency
        """
        max_by_pct = self.current_balance * self.position_size_pct

        max_total_exposure = self.current_balance * self.max_portfolio_exposure
        remaining_exposure = max_total_exposure - self.total_exposure
        max_by_exposure = max(0, remaining_exposure)

        max_position_value = min(max_by_pct, max_by_exposure)

        position_size = max_position_value / current_price

        return position_size

    def can_open_position(self, symbol: str) -> PositionRisk:
        """
        Check if a new position can be opened.

        Args:
            symbol: Trading pair

        Returns:
            PositionRisk assessment
        """
        if self.is_in_cooldown():
            cooldown_remaining = (
                self.cooldown_until - datetime.utcnow()
            ).total_seconds() / 60
            return PositionRisk(
                symbol=symbol,
                can_trade=False,
                reason=f"In cooldown period ({cooldown_remaining:.0f}m remaining)",
                max_position_size=0,
                risk_score=1.0,
            )

        if self.is_daily_loss_exceeded():
            return PositionRisk(
                symbol=symbol,
                can_trade=False,
                reason="Daily loss limit exceeded",
                max_position_size=0,
                risk_score=1.0,
            )

        if self.is_max_drawdown_exceeded():
            return PositionRisk(
                symbol=symbol,
                can_trade=False,
                reason="Maximum drawdown exceeded",
                max_position_size=0,
                risk_score=1.0,
            )

        current_positions = self.active_positions.get(symbol, 0)
        if current_positions >= self.max_positions_per_pair:
            return PositionRisk(
                symbol=symbol,
                can_trade=False,
                reason=f"Max positions per pair reached ({current_positions})",
                max_position_size=0,
                risk_score=0.8,
            )

        max_exposure = self.current_balance * self.max_portfolio_exposure
        if self.total_exposure >= max_exposure:
            return PositionRisk(
                symbol=symbol,
                can_trade=False,
                reason="Maximum portfolio exposure reached",
                max_position_size=0,
                risk_score=0.9,
            )

        risk_score = self._calculate_risk_score(symbol)

        return PositionRisk(
            symbol=symbol,
            can_trade=True,
            reason="Trading allowed",
            max_position_size=self.current_balance * self.position_size_pct,
            risk_score=risk_score,
        )

    def _calculate_risk_score(self, symbol: str) -> float:
        """
        Calculate current risk score (0.0 = low, 1.0 = high).

        Args:
            symbol: Trading pair

        Returns:
            Risk score between 0 and 1
        """
        score = 0.0

        drawdown = self.get_current_drawdown()
        score += min(drawdown / self.max_drawdown_pct, 1.0) * 0.3

        today_stats = self._get_today_stats()
        daily_loss = abs(min(today_stats.daily_return, 0))
        score += min(daily_loss / self.max_daily_loss_pct, 1.0) * 0.3

        exposure_ratio = self.total_exposure / (
            self.current_balance * self.max_portfolio_exposure
        )
        score += min(exposure_ratio, 1.0) * 0.2

        loss_ratio = self.consecutive_losses / self.consecutive_loss_limit
        score += min(loss_ratio, 1.0) * 0.2

        return min(score, 1.0)

    def record_trade_result(
        self, symbol: str, pnl: float, is_win: bool
    ) -> None:
        """
        Record the result of a completed trade.

        Args:
            symbol: Trading pair
            pnl: Profit/loss amount
            is_win: Whether the trade was profitable
        """
        today_stats = self._get_today_stats()
        today_stats.trades_count += 1
        today_stats.total_pnl += pnl

        if is_win:
            today_stats.winning_trades += 1
            self.consecutive_losses = 0
        else:
            today_stats.losing_trades += 1
            self.consecutive_losses += 1
            self.loss_history.append(datetime.utcnow())

            if self.consecutive_losses >= self.consecutive_loss_limit:
                self._activate_cooldown()

        self.update_balance(self.current_balance + pnl)

        logger.info(
            f"Trade recorded: {symbol}, PnL={pnl:.4f}, "
            f"Consecutive losses={self.consecutive_losses}"
        )

    def add_position(self, symbol: str, position_value: float) -> None:
        """
        Register a new open position.

        Args:
            symbol: Trading pair
            position_value: Position value in quote currency
        """
        self.active_positions[symbol] = self.active_positions.get(symbol, 0) + 1
        self.total_exposure += position_value
        logger.info(
            f"Position added: {symbol}, exposure={position_value:.2f}, "
            f"total_exposure={self.total_exposure:.2f}"
        )

    def remove_position(self, symbol: str, position_value: float) -> None:
        """
        Remove a closed position.

        Args:
            symbol: Trading pair
            position_value: Position value in quote currency
        """
        if symbol in self.active_positions:
            self.active_positions[symbol] -= 1
            if self.active_positions[symbol] <= 0:
                del self.active_positions[symbol]

        self.total_exposure = max(0, self.total_exposure - position_value)
        logger.info(
            f"Position removed: {symbol}, exposure={position_value:.2f}, "
            f"total_exposure={self.total_exposure:.2f}"
        )

    def is_in_cooldown(self) -> bool:
        """Check if currently in cooldown period."""
        if self.cooldown_until is None:
            return False
        return datetime.utcnow() < self.cooldown_until

    def _activate_cooldown(self) -> None:
        """Activate cooldown after consecutive losses."""
        self.cooldown_until = datetime.utcnow() + timedelta(
            minutes=self.cooldown_minutes
        )
        logger.warning(
            f"Cooldown activated until {self.cooldown_until} "
            f"after {self.consecutive_losses} consecutive losses"
        )

    def is_daily_loss_exceeded(self) -> bool:
        """Check if daily loss limit has been exceeded."""
        today_stats = self._get_today_stats()
        return abs(today_stats.daily_return) >= self.max_daily_loss_pct

    def is_max_drawdown_exceeded(self) -> bool:
        """Check if maximum drawdown has been exceeded."""
        return self.get_current_drawdown() >= self.max_drawdown_pct

    def get_current_drawdown(self) -> float:
        """
        Calculate current drawdown from peak.

        Returns:
            Drawdown as a decimal (0.05 = 5%)
        """
        if self.peak_balance == 0:
            return 0.0
        return (self.peak_balance - self.current_balance) / self.peak_balance

    def get_risk_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive risk summary.

        Returns:
            Dictionary with risk metrics
        """
        today_stats = self._get_today_stats()

        return {
            "current_balance": self.current_balance,
            "peak_balance": self.peak_balance,
            "initial_balance": self.initial_balance,
            "total_return": (
                (self.current_balance - self.initial_balance) / self.initial_balance
                if self.initial_balance > 0
                else 0
            ),
            "current_drawdown": self.get_current_drawdown(),
            "max_drawdown_limit": self.max_drawdown_pct,
            "daily_pnl": today_stats.total_pnl,
            "daily_return": today_stats.daily_return,
            "daily_trades": today_stats.trades_count,
            "active_positions": dict(self.active_positions),
            "total_exposure": self.total_exposure,
            "exposure_ratio": self.total_exposure
            / (self.current_balance * self.max_portfolio_exposure)
            if self.current_balance > 0
            else 0,
            "consecutive_losses": self.consecutive_losses,
            "in_cooldown": self.is_in_cooldown(),
            "cooldown_until": (
                self.cooldown_until.isoformat() if self.cooldown_until else None
            ),
            "daily_loss_exceeded": self.is_daily_loss_exceeded(),
            "drawdown_exceeded": self.is_max_drawdown_exceeded(),
        }

    def reset_daily_stats(self) -> None:
        """Reset daily statistics (call at start of new trading day)."""
        self._init_daily_stats()
        today_stats = self._get_today_stats()
        today_stats.starting_balance = self.current_balance
        logger.info("Daily stats reset")

    def validate_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
    ) -> tuple[bool, str]:
        """
        Validate an order before execution.

        Args:
            symbol: Trading pair
            side: 'BUY' or 'SELL'
            quantity: Order quantity
            price: Order price

        Returns:
            Tuple of (is_valid, reason)
        """
        if side == "BUY":
            position_risk = self.can_open_position(symbol)
            if not position_risk.can_trade:
                return False, position_risk.reason

            order_value = quantity * price
            if order_value > position_risk.max_position_size:
                return False, f"Order size exceeds max ({order_value:.2f} > {position_risk.max_position_size:.2f})"

        return True, "Order validated"

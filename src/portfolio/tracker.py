"""Portfolio tracking and performance metrics."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd

from ..utils.logger import get_logger

logger = get_logger("portfolio_tracker")


@dataclass
class TradeRecord:
    """Record of a completed trade."""

    id: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    entry_time: datetime
    exit_time: datetime
    pnl_quote: float  # PnL in quote currency (USDT)
    pnl_base: float  # PnL in base currency (BTC equivalent)
    fee_quote: float
    exit_reason: str


@dataclass
class PortfolioSnapshot:
    """Point-in-time portfolio state."""

    timestamp: datetime
    balance_quote: float  # Balance in USDT
    balance_btc: float  # Balance in BTC
    btc_price: float
    positions_value: float
    total_value_quote: float
    total_value_btc: float


class PortfolioTracker:
    """
    Portfolio tracking with BTC and USD denominations.

    Tracks:
    - Real-time portfolio valuation
    - Trade history and P&L
    - Performance metrics (Sharpe ratio, win rate, etc.)
    - Equity curve for analysis
    """

    def __init__(
        self,
        initial_balance_quote: float,
        initial_btc_price: float,
        trading_fee_pct: float = 0.001,
    ):
        """
        Initialize portfolio tracker.

        Args:
            initial_balance_quote: Starting balance in quote currency (USDT)
            initial_btc_price: BTC price at initialization
            trading_fee_pct: Trading fee as decimal (0.001 = 0.1%)
        """
        self.balance_quote = initial_balance_quote
        self.trading_fee_pct = trading_fee_pct

        self.initial_balance_quote = initial_balance_quote
        self.initial_balance_btc = initial_balance_quote / initial_btc_price

        self.trade_history: List[TradeRecord] = []
        self.equity_curve: List[PortfolioSnapshot] = []
        self._trade_counter = 0

        self._record_snapshot(initial_btc_price, 0.0)

        logger.info(
            f"Portfolio initialized: {initial_balance_quote} USDT "
            f"({self.initial_balance_btc:.6f} BTC)"
        )

    def _generate_trade_id(self) -> str:
        """Generate unique trade ID."""
        self._trade_counter += 1
        return f"T{self._trade_counter:06d}"

    def _record_snapshot(
        self, btc_price: float, positions_value: float
    ) -> PortfolioSnapshot:
        """
        Record current portfolio state.

        Args:
            btc_price: Current BTC/USDT price
            positions_value: Value of open positions in USDT

        Returns:
            PortfolioSnapshot
        """
        total_value_quote = self.balance_quote + positions_value
        total_value_btc = total_value_quote / btc_price if btc_price > 0 else 0

        snapshot = PortfolioSnapshot(
            timestamp=datetime.utcnow(),
            balance_quote=self.balance_quote,
            balance_btc=self.balance_quote / btc_price if btc_price > 0 else 0,
            btc_price=btc_price,
            positions_value=positions_value,
            total_value_quote=total_value_quote,
            total_value_btc=total_value_btc,
        )

        self.equity_curve.append(snapshot)
        return snapshot

    def record_trade(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        entry_time: datetime,
        exit_time: datetime,
        exit_reason: str,
        btc_price: float,
    ) -> TradeRecord:
        """
        Record a completed trade.

        Args:
            symbol: Trading pair
            side: 'LONG' or 'SHORT'
            entry_price: Entry price
            exit_price: Exit price
            quantity: Position size
            entry_time: Entry timestamp
            exit_time: Exit timestamp
            exit_reason: Reason for exit
            btc_price: Current BTC price for BTC-denominated PnL

        Returns:
            TradeRecord
        """
        if side == "LONG":
            gross_pnl = (exit_price - entry_price) * quantity
        else:
            gross_pnl = (entry_price - exit_price) * quantity

        fee_quote = (entry_price * quantity + exit_price * quantity) * self.trading_fee_pct
        pnl_quote = gross_pnl - fee_quote

        pnl_base = pnl_quote / btc_price if btc_price > 0 else 0

        self.balance_quote += pnl_quote

        trade = TradeRecord(
            id=self._generate_trade_id(),
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            entry_time=entry_time,
            exit_time=exit_time,
            pnl_quote=pnl_quote,
            pnl_base=pnl_base,
            fee_quote=fee_quote,
            exit_reason=exit_reason,
        )

        self.trade_history.append(trade)
        self._record_snapshot(btc_price, 0.0)

        logger.info(
            f"Trade recorded: {trade.id} {symbol} {side} "
            f"PnL={pnl_quote:.2f} USDT ({pnl_base:.6f} BTC)"
        )

        return trade

    def update_snapshot(
        self, btc_price: float, positions_value: float = 0.0
    ) -> PortfolioSnapshot:
        """
        Update portfolio snapshot with current prices.

        Args:
            btc_price: Current BTC/USDT price
            positions_value: Current value of open positions

        Returns:
            New PortfolioSnapshot
        """
        return self._record_snapshot(btc_price, positions_value)

    def get_total_value(self, btc_price: float, positions_value: float = 0.0) -> Dict[str, float]:
        """
        Get current total portfolio value.

        Args:
            btc_price: Current BTC/USDT price
            positions_value: Current value of open positions

        Returns:
            Dictionary with 'quote' and 'btc' values
        """
        total_quote = self.balance_quote + positions_value
        total_btc = total_quote / btc_price if btc_price > 0 else 0

        return {
            "quote": total_quote,
            "btc": total_btc,
            "available_quote": self.balance_quote,
            "positions_value": positions_value,
        }

    def get_total_pnl(self, btc_price: float) -> Dict[str, float]:
        """
        Get total profit/loss since inception.

        Args:
            btc_price: Current BTC/USDT price

        Returns:
            Dictionary with PnL in various formats
        """
        current_value_quote = self.balance_quote
        pnl_quote = current_value_quote - self.initial_balance_quote
        pnl_pct = (
            pnl_quote / self.initial_balance_quote
            if self.initial_balance_quote > 0
            else 0
        )

        current_value_btc = current_value_quote / btc_price if btc_price > 0 else 0
        pnl_btc = current_value_btc - self.initial_balance_btc

        return {
            "pnl_quote": pnl_quote,
            "pnl_btc": pnl_btc,
            "pnl_pct": pnl_pct,
            "total_fees": sum(t.fee_quote for t in self.trade_history),
        }

    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Calculate comprehensive performance metrics.

        Returns:
            Dictionary with performance metrics
        """
        if not self.trade_history:
            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_trade_duration": None,
                "largest_win": 0.0,
                "largest_loss": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
            }

        winning_trades = [t for t in self.trade_history if t.pnl_quote > 0]
        losing_trades = [t for t in self.trade_history if t.pnl_quote <= 0]

        total_wins = sum(t.pnl_quote for t in winning_trades)
        total_losses = abs(sum(t.pnl_quote for t in losing_trades))

        durations = [
            (t.exit_time - t.entry_time).total_seconds() / 3600
            for t in self.trade_history
        ]

        returns = self._calculate_returns()
        sharpe = self._calculate_sharpe_ratio(returns)
        max_dd = self._calculate_max_drawdown()

        return {
            "total_trades": len(self.trade_history),
            "winning_trades": len(winning_trades),
            "losing_trades": len(losing_trades),
            "win_rate": len(winning_trades) / len(self.trade_history),
            "avg_win": total_wins / len(winning_trades) if winning_trades else 0,
            "avg_loss": total_losses / len(losing_trades) if losing_trades else 0,
            "profit_factor": total_wins / total_losses if total_losses > 0 else float("inf"),
            "avg_trade_duration_hours": np.mean(durations) if durations else 0,
            "largest_win": max((t.pnl_quote for t in self.trade_history), default=0),
            "largest_loss": min((t.pnl_quote for t in self.trade_history), default=0),
            "max_drawdown": max_dd,
            "sharpe_ratio": sharpe,
            "total_pnl_quote": sum(t.pnl_quote for t in self.trade_history),
            "total_fees": sum(t.fee_quote for t in self.trade_history),
        }

    def _calculate_returns(self) -> List[float]:
        """Calculate per-trade returns."""
        returns = []
        for trade in self.trade_history:
            trade_value = trade.entry_price * trade.quantity
            if trade_value > 0:
                returns.append(trade.pnl_quote / trade_value)
        return returns

    def _calculate_sharpe_ratio(
        self, returns: List[float], risk_free_rate: float = 0.0
    ) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            returns: List of returns
            risk_free_rate: Annual risk-free rate

        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0

        returns_array = np.array(returns)
        mean_return = np.mean(returns_array)
        std_return = np.std(returns_array, ddof=1)

        if std_return == 0:
            return 0.0

        trades_per_day = 4
        annualized_multiplier = np.sqrt(365 * trades_per_day)

        sharpe = ((mean_return - risk_free_rate) / std_return) * annualized_multiplier

        return sharpe

    def _calculate_max_drawdown(self) -> float:
        """
        Calculate maximum drawdown from equity curve.

        Returns:
            Maximum drawdown as decimal (0.15 = 15%)
        """
        if len(self.equity_curve) < 2:
            return 0.0

        values = [s.total_value_quote for s in self.equity_curve]
        peak = values[0]
        max_drawdown = 0.0

        for value in values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)

        return max_drawdown

    def get_equity_curve_df(self) -> pd.DataFrame:
        """
        Get equity curve as DataFrame.

        Returns:
            DataFrame with timestamp and portfolio values
        """
        if not self.equity_curve:
            return pd.DataFrame()

        data = [
            {
                "timestamp": s.timestamp,
                "balance_quote": s.balance_quote,
                "balance_btc": s.balance_btc,
                "positions_value": s.positions_value,
                "total_value_quote": s.total_value_quote,
                "total_value_btc": s.total_value_btc,
                "btc_price": s.btc_price,
            }
            for s in self.equity_curve
        ]

        df = pd.DataFrame(data)
        df = df.set_index("timestamp")
        return df

    def get_trade_history_df(self) -> pd.DataFrame:
        """
        Get trade history as DataFrame.

        Returns:
            DataFrame with all trades
        """
        if not self.trade_history:
            return pd.DataFrame()

        data = [
            {
                "id": t.id,
                "symbol": t.symbol,
                "side": t.side,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "quantity": t.quantity,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "pnl_quote": t.pnl_quote,
                "pnl_base": t.pnl_base,
                "fee_quote": t.fee_quote,
                "exit_reason": t.exit_reason,
            }
            for t in self.trade_history
        ]

        return pd.DataFrame(data)

    def get_summary(self, btc_price: float) -> Dict[str, Any]:
        """
        Get comprehensive portfolio summary.

        Args:
            btc_price: Current BTC price

        Returns:
            Dictionary with portfolio summary
        """
        total_value = self.get_total_value(btc_price)
        total_pnl = self.get_total_pnl(btc_price)
        metrics = self.get_performance_metrics()

        return {
            "portfolio": {
                "balance_quote": self.balance_quote,
                "balance_btc": self.balance_quote / btc_price if btc_price > 0 else 0,
                "initial_balance_quote": self.initial_balance_quote,
                "initial_balance_btc": self.initial_balance_btc,
            },
            "pnl": total_pnl,
            "performance": metrics,
            "current_btc_price": btc_price,
        }

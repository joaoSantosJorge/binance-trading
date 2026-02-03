"""Main entry point for the trading bot."""
import asyncio
import signal
import sys
from datetime import datetime
from typing import Dict, Optional
import time

from .api.binance_client import BinanceClient
from .strategy.signal_generator import SignalGenerator, SignalType
from .strategy.trading_strategy import TradingStrategy, PositionSide, TradeOrder
from .risk.risk_manager import RiskManager
from .portfolio.tracker import PortfolioTracker
from .config import trading_config, api_config
from .utils.logger import setup_logger, get_logger

logger = setup_logger("trading_bot")


class TradingBot:
    """
    Main trading bot orchestrating all components.

    Handles:
    - Market data fetching
    - Signal generation for all pairs
    - Order execution
    - Position management
    - Risk monitoring
    - Portfolio tracking
    """

    def __init__(
        self,
        client: BinanceClient = None,
        testnet: bool = None,
        dry_run: bool = True,
    ):
        """
        Initialize trading bot.

        Args:
            client: Binance client (created if not provided)
            testnet: Use testnet (defaults to config)
            dry_run: If True, don't execute real trades
        """
        self.dry_run = dry_run
        self.testnet = testnet if testnet is not None else api_config.use_testnet

        self.client = client or BinanceClient(testnet=self.testnet)

        self.signal_generator = SignalGenerator()
        self.strategy = TradingStrategy(signal_generator=self.signal_generator)

        initial_balance = self._get_initial_balance()
        self.risk_manager = RiskManager(initial_balance=initial_balance)

        btc_price = self._get_btc_price()
        self.portfolio = PortfolioTracker(
            initial_balance_quote=initial_balance,
            initial_btc_price=btc_price,
        )

        self.running = False
        self._setup_signal_handlers()

        mode = "DRY RUN" if dry_run else "LIVE"
        net = "TESTNET" if self.testnet else "MAINNET"
        logger.info(f"Trading bot initialized - Mode: {mode}, Network: {net}")
        logger.info(f"Initial balance: {initial_balance:.2f} USDT")
        logger.info(f"Trading pairs: {trading_config.trading_pairs}")

    def _get_initial_balance(self) -> float:
        """Get initial USDT balance from exchange."""
        try:
            balance = self.client.get_asset_balance("USDT")
            return balance["free"]
        except Exception as e:
            logger.warning(f"Could not fetch balance: {e}, using default")
            return 10000.0

    def _get_btc_price(self) -> float:
        """Get current BTC price."""
        try:
            return self.client.get_current_price("BTCUSDT")
        except Exception as e:
            logger.warning(f"Could not fetch BTC price: {e}, using default")
            return 50000.0

    def _setup_signal_handlers(self) -> None:
        """Setup handlers for graceful shutdown."""

        def handle_shutdown(signum, frame):
            logger.info("Shutdown signal received, stopping bot...")
            self.running = False

        signal.signal(signal.SIGINT, handle_shutdown)
        signal.signal(signal.SIGTERM, handle_shutdown)

    def _fetch_market_data(self, symbol: str) -> Optional[dict]:
        """
        Fetch latest market data for a symbol.

        Args:
            symbol: Trading pair

        Returns:
            DataFrame with OHLCV data or None on error
        """
        try:
            df = self.client.get_klines(
                symbol=symbol,
                interval=trading_config.primary_timeframe,
                limit=trading_config.candle_limit,
            )
            return df
        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {e}")
            return None

    def _execute_order(self, order: TradeOrder) -> Optional[Dict]:
        """
        Execute a trade order.

        Args:
            order: TradeOrder to execute

        Returns:
            Order result or None
        """
        if self.dry_run:
            logger.info(
                f"[DRY RUN] Would execute: {order.side} {order.quantity:.6f} "
                f"{order.symbol} - {order.reason}"
            )
            return {"status": "DRY_RUN", "orderId": 0}

        try:
            is_valid, reason = self.risk_manager.validate_order(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                price=self.client.get_current_price(order.symbol),
            )

            if not is_valid:
                logger.warning(f"Order rejected by risk manager: {reason}")
                return None

            quantity = self.client.round_step_size(order.quantity, order.symbol)

            result = self.client.place_market_order(
                symbol=order.symbol,
                side=order.side,
                quantity=quantity,
            )

            logger.info(
                f"Order executed: {order.side} {quantity:.6f} {order.symbol} "
                f"Order ID: {result.get('orderId')}"
            )

            return result

        except Exception as e:
            logger.error(f"Order execution failed: {e}")
            return None

    def _process_symbol(self, symbol: str, prices: Dict[str, float]) -> None:
        """
        Process a single trading pair.

        Args:
            symbol: Trading pair
            prices: Current prices for all pairs
        """
        df = self._fetch_market_data(symbol)
        if df is None or len(df) < trading_config.ma_trend + 10:
            return

        current_price = prices.get(symbol)
        if current_price is None:
            return

        risk_check = self.risk_manager.can_open_position(symbol)

        signal, orders = self.strategy.evaluate(
            df=df,
            symbol=symbol,
            position_size=self.risk_manager.calculate_position_size(
                symbol, current_price
            ),
        )

        if signal.signal != SignalType.HOLD:
            logger.info(
                f"{symbol}: Signal={signal.signal.value}, "
                f"Price={current_price:.2f}, Strength={signal.strength:.2f}"
            )

        for order in orders:
            if order.side == "BUY" and not risk_check.can_trade:
                logger.warning(
                    f"Skipping {symbol} buy order: {risk_check.reason}"
                )
                continue

            result = self._execute_order(order)

            if result and order.side == "BUY":
                position_value = order.quantity * current_price
                self.risk_manager.add_position(symbol, position_value)

                self.strategy.open_position(
                    symbol=symbol,
                    side=PositionSide.LONG,
                    entry_price=current_price,
                    quantity=order.quantity,
                )

            elif result and order.side == "SELL":
                position = self.strategy.get_position(symbol)
                if position:
                    position_value = position.quantity * position.entry_price
                    self.risk_manager.remove_position(symbol, position_value)

                    trade_result = self.strategy.close_position(
                        symbol=symbol,
                        exit_price=current_price,
                        reason=order.reason,
                    )

                    if trade_result:
                        self.risk_manager.record_trade_result(
                            symbol=symbol,
                            pnl=trade_result.pnl,
                            is_win=trade_result.pnl > 0,
                        )

                        btc_price = prices.get("BTCUSDT", 50000.0)
                        self.portfolio.record_trade(
                            symbol=symbol,
                            side="LONG",
                            entry_price=trade_result.entry_price,
                            exit_price=trade_result.exit_price,
                            quantity=trade_result.quantity,
                            entry_time=trade_result.entry_time,
                            exit_time=trade_result.exit_time,
                            exit_reason=trade_result.exit_reason,
                            btc_price=btc_price,
                        )

    def _check_positions(self, prices: Dict[str, float]) -> None:
        """
        Check all positions for stop-loss/take-profit.

        Args:
            prices: Current prices for all pairs
        """
        exit_orders = self.strategy.check_and_update_positions(prices)

        for order in exit_orders:
            result = self._execute_order(order)

            if result:
                position = self.strategy.get_position(order.symbol)
                current_price = prices.get(order.symbol)

                if position and current_price:
                    position_value = position.quantity * position.entry_price
                    self.risk_manager.remove_position(order.symbol, position_value)

                    trade_result = self.strategy.close_position(
                        symbol=order.symbol,
                        exit_price=current_price,
                        reason=order.reason,
                    )

                    if trade_result:
                        self.risk_manager.record_trade_result(
                            symbol=order.symbol,
                            pnl=trade_result.pnl,
                            is_win=trade_result.pnl > 0,
                        )

                        btc_price = prices.get("BTCUSDT", 50000.0)
                        self.portfolio.record_trade(
                            symbol=order.symbol,
                            side="LONG",
                            entry_price=trade_result.entry_price,
                            exit_price=trade_result.exit_price,
                            quantity=trade_result.quantity,
                            entry_time=trade_result.entry_time,
                            exit_time=trade_result.exit_time,
                            exit_reason=trade_result.exit_reason,
                            btc_price=btc_price,
                        )

    def _log_status(self, prices: Dict[str, float]) -> None:
        """Log current bot status."""
        btc_price = prices.get("BTCUSDT", 0)
        risk_summary = self.risk_manager.get_risk_summary()
        portfolio_summary = self.portfolio.get_summary(btc_price)

        logger.info(
            f"Status: Balance={risk_summary['current_balance']:.2f} USDT, "
            f"Positions={len(risk_summary['active_positions'])}, "
            f"Exposure={risk_summary['exposure_ratio']*100:.1f}%, "
            f"Daily PnL={risk_summary['daily_pnl']:.2f}"
        )

    def run_once(self) -> None:
        """Run a single iteration of the trading loop."""
        try:
            prices = self.client.get_all_prices()
            prices = {
                s: p for s, p in prices.items() if s in trading_config.trading_pairs
            }

            self._check_positions(prices)

            for symbol in trading_config.trading_pairs:
                self._process_symbol(symbol, prices)

            btc_price = prices.get("BTCUSDT", 50000.0)
            positions_value = sum(
                p.quantity * prices.get(p.symbol, 0)
                for p in self.strategy.positions.values()
            )
            self.portfolio.update_snapshot(btc_price, positions_value)

        except Exception as e:
            logger.error(f"Error in trading loop: {e}")

    def run(self, interval_seconds: int = 60) -> None:
        """
        Run the main trading loop.

        Args:
            interval_seconds: Seconds between iterations
        """
        self.running = True
        logger.info(f"Starting trading loop (interval: {interval_seconds}s)")

        iteration = 0
        while self.running:
            iteration += 1
            logger.debug(f"--- Iteration {iteration} ---")

            self.run_once()

            if iteration % 15 == 0:
                prices = self.client.get_all_prices()
                self._log_status(prices)

            time.sleep(interval_seconds)

        logger.info("Trading bot stopped")
        self._print_final_summary()

    def _print_final_summary(self) -> None:
        """Print final performance summary."""
        btc_price = self._get_btc_price()
        summary = self.portfolio.get_summary(btc_price)

        logger.info("\n" + "=" * 50)
        logger.info("FINAL SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Final Balance: {summary['portfolio']['balance_quote']:.2f} USDT")
        logger.info(f"Total PnL: {summary['pnl']['pnl_quote']:.2f} USDT ({summary['pnl']['pnl_pct']*100:.2f}%)")
        logger.info(f"Total Trades: {summary['performance']['total_trades']}")
        logger.info(f"Win Rate: {summary['performance']['win_rate']*100:.1f}%")
        logger.info(f"Profit Factor: {summary['performance']['profit_factor']:.2f}")
        logger.info(f"Max Drawdown: {summary['performance']['max_drawdown']*100:.2f}%")
        logger.info("=" * 50)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Binance Trading Bot")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Run in dry-run mode (no real trades)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run in live mode (execute real trades)",
    )
    parser.add_argument(
        "--testnet",
        action="store_true",
        help="Use Binance testnet",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Loop interval in seconds (default: 60)",
    )

    args = parser.parse_args()

    dry_run = not args.live

    if not dry_run:
        logger.warning("=" * 50)
        logger.warning("LIVE TRADING MODE - REAL MONEY AT RISK!")
        logger.warning("=" * 50)
        response = input("Are you sure you want to proceed? (yes/no): ")
        if response.lower() != "yes":
            logger.info("Aborted.")
            sys.exit(0)

    bot = TradingBot(
        testnet=args.testnet,
        dry_run=dry_run,
    )

    try:
        bot.run(interval_seconds=args.interval)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise


if __name__ == "__main__":
    main()

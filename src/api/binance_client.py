"""Binance API wrapper for trading operations."""
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from ..config import api_config, trading_config
from ..utils.logger import get_logger

logger = get_logger("binance_client")


class BinanceClient:
    """Wrapper class for Binance API interactions."""

    TESTNET_BASE_URL = "https://testnet.binance.vision/api"

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: Optional[bool] = None,
    ):
        """
        Initialize the Binance client.

        Args:
            api_key: Binance API key (uses config if not provided)
            api_secret: Binance API secret (uses config if not provided)
            testnet: Whether to use testnet (uses config if not provided)
        """
        self.testnet = testnet if testnet is not None else api_config.use_testnet

        if self.testnet:
            key = api_key or api_config.testnet_api_key
            secret = api_secret or api_config.testnet_api_secret
        else:
            key = api_key or api_config.api_key
            secret = api_secret or api_config.api_secret

        self.client = Client(key, secret, testnet=self.testnet)

        if self.testnet:
            self.client.API_URL = self.TESTNET_BASE_URL

        logger.info(f"Binance client initialized (testnet={self.testnet})")

    def get_account_balance(self) -> Dict[str, float]:
        """
        Get account balances for all assets.

        Returns:
            Dictionary mapping asset symbols to free balances
        """
        try:
            account = self.client.get_account()
            balances = {}
            for balance in account["balances"]:
                free = float(balance["free"])
                if free > 0:
                    balances[balance["asset"]] = free
            return balances
        except BinanceAPIException as e:
            logger.error(f"Failed to get account balance: {e}")
            raise

    def get_asset_balance(self, asset: str) -> Dict[str, float]:
        """
        Get balance for a specific asset.

        Args:
            asset: Asset symbol (e.g., 'BTC', 'USDT')

        Returns:
            Dictionary with 'free' and 'locked' amounts
        """
        try:
            balance = self.client.get_asset_balance(asset=asset)
            return {
                "free": float(balance["free"]),
                "locked": float(balance["locked"]),
            }
        except BinanceAPIException as e:
            logger.error(f"Failed to get {asset} balance: {e}")
            raise

    def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Get candlestick/kline data for a symbol.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            interval: Candlestick interval (e.g., '15m', '1h')
            limit: Number of candles to fetch (max 1000)
            start_time: Start timestamp in milliseconds
            end_time: End timestamp in milliseconds

        Returns:
            DataFrame with OHLCV data
        """
        try:
            klines = self.client.get_klines(
                symbol=symbol,
                interval=interval,
                limit=limit,
                startTime=start_time,
                endTime=end_time,
            )

            df = pd.DataFrame(
                klines,
                columns=[
                    "open_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "close_time",
                    "quote_volume",
                    "trades",
                    "taker_buy_base",
                    "taker_buy_quote",
                    "ignore",
                ],
            )

            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

            for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
                df[col] = df[col].astype(float)

            df = df.set_index("open_time")

            return df

        except BinanceAPIException as e:
            logger.error(f"Failed to get klines for {symbol}: {e}")
            raise

    def get_current_price(self, symbol: str) -> float:
        """
        Get the current price for a symbol.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')

        Returns:
            Current price as float
        """
        try:
            ticker = self.client.get_symbol_ticker(symbol=symbol)
            return float(ticker["price"])
        except BinanceAPIException as e:
            logger.error(f"Failed to get price for {symbol}: {e}")
            raise

    def get_all_prices(self) -> Dict[str, float]:
        """
        Get current prices for all trading pairs.

        Returns:
            Dictionary mapping symbols to prices
        """
        try:
            tickers = self.client.get_all_tickers()
            return {t["symbol"]: float(t["price"]) for t in tickers}
        except BinanceAPIException as e:
            logger.error(f"Failed to get all prices: {e}")
            raise

    def get_symbol_info(self, symbol: str) -> Dict[str, Any]:
        """
        Get trading rules and filters for a symbol.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')

        Returns:
            Symbol information including filters
        """
        try:
            info = self.client.get_symbol_info(symbol)
            return info
        except BinanceAPIException as e:
            logger.error(f"Failed to get symbol info for {symbol}: {e}")
            raise

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        quote_quantity: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Place a market order.

        Args:
            symbol: Trading pair
            side: 'BUY' or 'SELL'
            quantity: Amount in base asset (e.g., BTC amount)
            quote_quantity: Amount in quote asset (e.g., USDT amount) - for BUY orders

        Returns:
            Order response from Binance
        """
        try:
            if quote_quantity and side == "BUY":
                order = self.client.order_market(
                    symbol=symbol,
                    side=side,
                    quoteOrderQty=quote_quantity,
                )
            else:
                order = self.client.order_market(
                    symbol=symbol,
                    side=side,
                    quantity=quantity,
                )
            logger.info(
                f"Market {side} order placed: {symbol}, qty={quantity or quote_quantity}"
            )
            return order
        except BinanceAPIException as e:
            logger.error(f"Failed to place market order: {e}")
            raise

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> Dict[str, Any]:
        """
        Place a limit order.

        Args:
            symbol: Trading pair
            side: 'BUY' or 'SELL'
            quantity: Amount in base asset
            price: Limit price
            time_in_force: Order duration ('GTC', 'IOC', 'FOK')

        Returns:
            Order response from Binance
        """
        try:
            order = self.client.order_limit(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                timeInForce=time_in_force,
            )
            logger.info(
                f"Limit {side} order placed: {symbol}, qty={quantity}, price={price}"
            )
            return order
        except BinanceAPIException as e:
            logger.error(f"Failed to place limit order: {e}")
            raise

    def place_stop_loss_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
        price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Place a stop-loss order.

        Args:
            symbol: Trading pair
            side: 'BUY' or 'SELL'
            quantity: Amount in base asset
            stop_price: Trigger price for the stop
            price: Limit price (if None, uses stop_price for market-like execution)

        Returns:
            Order response from Binance
        """
        try:
            if price is None:
                order = self.client.create_order(
                    symbol=symbol,
                    side=side,
                    type="STOP_LOSS",
                    quantity=quantity,
                    stopPrice=stop_price,
                )
            else:
                order = self.client.create_order(
                    symbol=symbol,
                    side=side,
                    type="STOP_LOSS_LIMIT",
                    quantity=quantity,
                    price=price,
                    stopPrice=stop_price,
                    timeInForce="GTC",
                )
            logger.info(
                f"Stop-loss order placed: {symbol}, qty={quantity}, stop={stop_price}"
            )
            return order
        except BinanceAPIException as e:
            logger.error(f"Failed to place stop-loss order: {e}")
            raise

    def place_take_profit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
        price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Place a take-profit order.

        Args:
            symbol: Trading pair
            side: 'BUY' or 'SELL'
            quantity: Amount in base asset
            stop_price: Trigger price for take profit
            price: Limit price (if None, uses stop_price for market-like execution)

        Returns:
            Order response from Binance
        """
        try:
            if price is None:
                order = self.client.create_order(
                    symbol=symbol,
                    side=side,
                    type="TAKE_PROFIT",
                    quantity=quantity,
                    stopPrice=stop_price,
                )
            else:
                order = self.client.create_order(
                    symbol=symbol,
                    side=side,
                    type="TAKE_PROFIT_LIMIT",
                    quantity=quantity,
                    price=price,
                    stopPrice=stop_price,
                    timeInForce="GTC",
                )
            logger.info(
                f"Take-profit order placed: {symbol}, qty={quantity}, stop={stop_price}"
            )
            return order
        except BinanceAPIException as e:
            logger.error(f"Failed to place take-profit order: {e}")
            raise

    def cancel_order(self, symbol: str, order_id: int) -> Dict[str, Any]:
        """
        Cancel an open order.

        Args:
            symbol: Trading pair
            order_id: Order ID to cancel

        Returns:
            Cancellation response
        """
        try:
            result = self.client.cancel_order(symbol=symbol, orderId=order_id)
            logger.info(f"Order cancelled: {symbol}, order_id={order_id}")
            return result
        except BinanceAPIException as e:
            logger.error(f"Failed to cancel order: {e}")
            raise

    def get_order_status(self, symbol: str, order_id: int) -> Dict[str, Any]:
        """
        Get the status of an order.

        Args:
            symbol: Trading pair
            order_id: Order ID

        Returns:
            Order status information
        """
        try:
            order = self.client.get_order(symbol=symbol, orderId=order_id)
            return order
        except BinanceAPIException as e:
            logger.error(f"Failed to get order status: {e}")
            raise

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get all open orders.

        Args:
            symbol: Trading pair (optional, gets all if not specified)

        Returns:
            List of open orders
        """
        try:
            if symbol:
                orders = self.client.get_open_orders(symbol=symbol)
            else:
                orders = self.client.get_open_orders()
            return orders
        except BinanceAPIException as e:
            logger.error(f"Failed to get open orders: {e}")
            raise

    def get_recent_trades(self, symbol: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get recent trades for a symbol.

        Args:
            symbol: Trading pair
            limit: Number of trades to fetch

        Returns:
            List of recent trades
        """
        try:
            trades = self.client.get_recent_trades(symbol=symbol, limit=limit)
            return trades
        except BinanceAPIException as e:
            logger.error(f"Failed to get recent trades: {e}")
            raise

    def get_historical_klines(
        self,
        symbol: str,
        interval: str,
        start_str: str,
        end_str: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Get historical klines with date strings.

        Args:
            symbol: Trading pair
            interval: Candlestick interval
            start_str: Start date string (e.g., '1 Jan 2023')
            end_str: End date string (optional)

        Returns:
            DataFrame with historical OHLCV data
        """
        try:
            klines = self.client.get_historical_klines(
                symbol=symbol,
                interval=interval,
                start_str=start_str,
                end_str=end_str,
            )

            df = pd.DataFrame(
                klines,
                columns=[
                    "open_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "close_time",
                    "quote_volume",
                    "trades",
                    "taker_buy_base",
                    "taker_buy_quote",
                    "ignore",
                ],
            )

            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

            for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
                df[col] = df[col].astype(float)

            df = df.set_index("open_time")

            return df

        except BinanceAPIException as e:
            logger.error(f"Failed to get historical klines: {e}")
            raise

    def get_exchange_info(self) -> Dict[str, Any]:
        """
        Get exchange information including trading rules.

        Returns:
            Exchange information
        """
        try:
            return self.client.get_exchange_info()
        except BinanceAPIException as e:
            logger.error(f"Failed to get exchange info: {e}")
            raise

    def round_step_size(self, quantity: float, symbol: str) -> float:
        """
        Round quantity to valid step size for a symbol.

        Args:
            quantity: Quantity to round
            symbol: Trading pair

        Returns:
            Rounded quantity
        """
        info = self.get_symbol_info(symbol)
        for f in info["filters"]:
            if f["filterType"] == "LOT_SIZE":
                step_size = float(f["stepSize"])
                precision = len(str(step_size).rstrip("0").split(".")[-1])
                return round(quantity - (quantity % step_size), precision)
        return quantity

    def round_price(self, price: float, symbol: str) -> float:
        """
        Round price to valid tick size for a symbol.

        Args:
            price: Price to round
            symbol: Trading pair

        Returns:
            Rounded price
        """
        info = self.get_symbol_info(symbol)
        for f in info["filters"]:
            if f["filterType"] == "PRICE_FILTER":
                tick_size = float(f["tickSize"])
                precision = len(str(tick_size).rstrip("0").split(".")[-1])
                return round(price - (price % tick_size), precision)
        return price

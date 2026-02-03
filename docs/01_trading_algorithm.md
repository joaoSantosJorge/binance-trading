# 01 - Binance Crypto Trading Algorithm

## Status: ✅ Implemented

## Overview
A Python-based cryptocurrency trading bot for Binance spot margin trading using technical indicators (RSI, MACD, Moving Averages) on 15m/1h timeframes for the top 5 trading pairs.

## Trading Pairs
- BTC/USDT
- ETH/USDT
- BNB/USDT
- SOL/USDT
- XRP/USDT

## Technical Indicators

### RSI (Relative Strength Index)
- Period: 14
- Overbought threshold: 70
- Oversold threshold: 30

### MACD (Moving Average Convergence Divergence)
- Fast EMA: 12 periods
- Slow EMA: 26 periods
- Signal line: 9 periods

### Moving Averages
- Fast MA: 20 periods (EMA)
- Slow MA: 50 periods (EMA)
- Trend confirmation: 200 EMA

## Signal Logic

### Entry Conditions (BUY)
All three conditions must be met:
1. RSI < 30 (oversold)
2. MACD crosses above signal line (bullish crossover)
3. Price > 200 EMA (uptrend confirmation)

### Exit Conditions (SELL)
Either condition triggers exit:
1. RSI > 70 AND MACD crosses below signal line
2. Price crosses below 50 EMA

## Risk Management

### Position Sizing
- Max 2% of portfolio per trade
- Max 3 concurrent positions per pair
- Max 10% total portfolio exposure

### Loss Limits
- Max daily loss: 5% of portfolio
- Max drawdown before pause: 10%
- Cooldown after 3 consecutive losses: 1 hour

### Stop-Loss & Take-Profit
- Stop loss: 1.5% below entry
- Take profit: 3% above entry (2:1 risk-reward ratio)
- Trailing stop: Activate at 2% profit, trail by 1%

## Project Structure
```
binance-trading/
├── src/
│   ├── main.py                 # Entry point
│   ├── config.py               # Configuration management
│   ├── api/
│   │   └── binance_client.py   # Binance API wrapper
│   ├── indicators/
│   │   ├── rsi.py              # RSI calculation
│   │   ├── macd.py             # MACD calculation
│   │   └── moving_average.py   # MA/EMA calculation
│   ├── strategy/
│   │   ├── signal_generator.py # Combine indicators into signals
│   │   └── trading_strategy.py # Entry/exit logic
│   ├── risk/
│   │   └── risk_manager.py     # Position sizing, stop-loss, limits
│   ├── portfolio/
│   │   └── tracker.py          # Balance tracking (BTC & USD)
│   ├── backtest/
│   │   ├── engine.py           # Backtesting engine
│   │   └── evaluator.py        # Performance metrics
│   └── utils/
│       └── logger.py           # Logging utilities
├── tests/                      # Unit tests
├── data/                       # Historical data cache
└── docs/                       # Documentation
```

## Usage

### Installation
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your Binance API credentials
```

### Running the Bot

**Dry Run Mode (default, recommended for testing):**
```bash
python -m src.main --dry-run
```

**Live Trading:**
```bash
python -m src.main --live
```

**With Testnet:**
```bash
python -m src.main --testnet
```

### Running Tests
```bash
pytest tests/ -v
```

### Backtesting
```python
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.backtest.evaluator import StrategyEvaluator
from src.api.binance_client import BinanceClient

client = BinanceClient()
engine = BacktestEngine(client=client)

config = BacktestConfig(
    symbol="BTCUSDT",
    start_date="1 Jan 2024",
    end_date="1 Jul 2024",
    initial_balance=10000.0,
)

result = engine.run(config)

evaluator = StrategyEvaluator()
evaluator.print_report(result)
```

## Configuration

All trading parameters can be adjusted in `src/config.py`:

```python
# Trading pairs
TRADING_PAIRS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]

# Indicator settings
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# Risk settings
POSITION_SIZE_PCT = 0.02
MAX_DAILY_LOSS_PCT = 0.05
STOP_LOSS_PCT = 0.015
TAKE_PROFIT_PCT = 0.03
```

## Security Notes
- API keys stored in `.env` file (gitignored)
- Recommend using read-only API key for backtesting
- For live trading, use IP whitelisting
- Never enable withdrawal permissions on API key

## Performance Metrics
The backtesting engine calculates:
- Total return (absolute and percentage)
- Win rate
- Profit factor
- Maximum drawdown
- Sharpe ratio
- Average trade duration
- Total fees paid

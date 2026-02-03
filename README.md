# Binance Crypto Trading Bot

A Python-based cryptocurrency trading bot for Binance spot trading using technical indicators (RSI, MACD, Moving Averages).

## Features

- ✅ Technical Analysis: RSI, MACD, Moving Averages
- ✅ Multi-pair trading: BTC, ETH, BNB, SOL, XRP
- ✅ Risk Management: Position sizing, stop-loss, daily limits
- ✅ Backtesting: Historical data analysis with performance metrics
- ✅ Portfolio Tracking: BTC and USD denominations
- ✅ Dry Run Mode: Test without real trades

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
```bash
cp .env.example .env
# Edit .env with your Binance API credentials
```

### 3. Run in Dry-Run Mode
```bash
python -m src.main --dry-run
```

## Documentation

See [docs/01_trading_algorithm.md](docs/01_trading_algorithm.md) for detailed documentation.

## Project Structure

```
binance-trading/
├── src/
│   ├── main.py           # Entry point
│   ├── config.py         # Configuration
│   ├── api/              # Binance API client
│   ├── indicators/       # RSI, MACD, MA
│   ├── strategy/         # Signal generation & trading logic
│   ├── risk/             # Risk management
│   ├── portfolio/        # Portfolio tracking
│   ├── backtest/         # Backtesting engine
│   └── utils/            # Logging utilities
├── tests/                # Unit tests
├── data/                 # Historical data cache
└── docs/                 # Documentation
```

## Testing

```bash
pytest tests/ -v
```

## Implemented Features

- [x] Project setup and dependencies
- [x] Binance API client
- [x] Technical indicators (RSI, MACD, MA)
- [x] Signal generator
- [x] Risk manager
- [x] Trading strategy
- [x] Portfolio tracker
- [x] Backtesting engine
- [x] Strategy evaluator
- [x] Main trading loop

## License

MIT License

## Disclaimer

This software is for educational purposes only. Trading cryptocurrencies involves significant risk of loss. Use at your own risk.

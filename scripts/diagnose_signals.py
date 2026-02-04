#!/usr/bin/env python3
"""Diagnose why no BUY signals are being generated."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from src.strategy.signal_generator import SignalGenerator
from src.indicators import RSI, MACD, MovingAverage

# Load cached BTC data
data_file = Path("data/BTCUSDT_15m_2025-01-01_2025-12-31.csv")
if not data_file.exists():
    print(f"Data file not found: {data_file}")
    sys.exit(1)

print("Loading BTCUSDT 2025 data...")
df = pd.read_csv(data_file, index_col=0, parse_dates=True)
print(f"Loaded {len(df)} candles from {df.index[0]} to {df.index[-1]}")

# Initialize signal generator and calculate indicators
sg = SignalGenerator()
df_ind = sg.calculate_indicators(df)

# Skip warmup period
warmup = 210  # 200 EMA + buffer
df_analysis = df_ind.iloc[warmup:].copy()

print(f"\nAnalyzing {len(df_analysis)} candles (after {warmup} warmup period)")
print("=" * 70)

# BUY Conditions Analysis
print("\n### BUY CONDITIONS ANALYSIS ###")
print("Required: RSI ≤ 30 AND MACD bullish crossover AND Price > 200 EMA")
print("-" * 70)

# Condition 1: RSI <= 30
rsi_oversold = df_analysis['rsi'] <= 30
rsi_count = rsi_oversold.sum()
print(f"\n1. RSI ≤ 30 (oversold):")
print(f"   Count: {rsi_count} candles ({rsi_count/len(df_analysis)*100:.2f}%)")
print(f"   RSI Range: min={df_analysis['rsi'].min():.1f}, max={df_analysis['rsi'].max():.1f}, mean={df_analysis['rsi'].mean():.1f}")

# Condition 2: MACD Bullish Crossover
macd = MACD()
df_analysis['macd_crossover'] = False
for i in range(1, len(df_analysis)):
    curr = df_analysis.iloc[i]
    prev = df_analysis.iloc[i-1]
    if macd.is_bullish_crossover(curr['macd'], curr['macd_signal'], prev['macd'], prev['macd_signal']):
        df_analysis.iloc[i, df_analysis.columns.get_loc('macd_crossover')] = True

macd_cross_count = df_analysis['macd_crossover'].sum()
print(f"\n2. MACD Bullish Crossover:")
print(f"   Count: {macd_cross_count} candles ({macd_cross_count/len(df_analysis)*100:.2f}%)")

# Condition 3: Price > 200 EMA
price_above_ema = df_analysis['close'] > df_analysis['ema_trend']
price_above_count = price_above_ema.sum()
print(f"\n3. Price > 200 EMA (uptrend):")
print(f"   Count: {price_above_count} candles ({price_above_count/len(df_analysis)*100:.2f}%)")

# Combined conditions
print("\n" + "-" * 70)
print("COMBINED CONDITIONS:")

# RSI + MACD
rsi_and_macd = rsi_oversold & df_analysis['macd_crossover']
print(f"   RSI ≤ 30 AND MACD crossover: {rsi_and_macd.sum()} candles")

# RSI + Price above EMA
rsi_and_price = rsi_oversold & price_above_ema
print(f"   RSI ≤ 30 AND Price > 200 EMA: {rsi_and_price.sum()} candles")

# MACD + Price above EMA
macd_and_price = df_analysis['macd_crossover'] & price_above_ema
print(f"   MACD crossover AND Price > 200 EMA: {macd_and_price.sum()} candles")

# All three
all_conditions = rsi_oversold & df_analysis['macd_crossover'] & price_above_ema
print(f"\n   ALL THREE CONDITIONS: {all_conditions.sum()} candles")

# Analysis of the problem
print("\n" + "=" * 70)
print("DIAGNOSIS:")
print("=" * 70)

# When RSI is oversold, where is price relative to 200 EMA?
if rsi_count > 0:
    oversold_periods = df_analysis[rsi_oversold]
    pct_below_ema_when_oversold = (oversold_periods['close'] < oversold_periods['ema_trend']).sum() / len(oversold_periods) * 100
    print(f"\nWhen RSI ≤ 30:")
    print(f"  - {pct_below_ema_when_oversold:.1f}% of the time, price is BELOW 200 EMA")
    print(f"  - {100-pct_below_ema_when_oversold:.1f}% of the time, price is ABOVE 200 EMA")

# Show RSI distribution
print(f"\nRSI Distribution:")
print(f"  RSI < 25:  {(df_analysis['rsi'] < 25).sum()} candles")
print(f"  RSI < 30:  {(df_analysis['rsi'] < 30).sum()} candles")
print(f"  RSI < 35:  {(df_analysis['rsi'] < 35).sum()} candles")
print(f"  RSI < 40:  {(df_analysis['rsi'] < 40).sum()} candles")
print(f"  RSI < 45:  {(df_analysis['rsi'] < 45).sum()} candles")

# Suggested fix
print("\n" + "=" * 70)
print("RECOMMENDATIONS:")
print("=" * 70)
print("""
The BUY conditions are too restrictive because:

1. RSI ≤ 30 is very rare (extreme oversold)
2. When RSI is that low, price is usually BELOW the 200 EMA (downtrend)
3. This creates a contradiction: looking for oversold + uptrend

Suggested adjustments:
- Option A: Raise RSI threshold to 35-40 (less extreme oversold)
- Option B: Use shorter EMA (50 or 100) for trend confirmation
- Option C: Remove trend requirement, use RSI + MACD only
- Option D: Use RSI < 40 OR (RSI < 50 AND MACD crossover AND uptrend)
""")

#!/usr/bin/env python3
"""
Ultra-fast signal parameter optimizer.
Tests detector parameters directly on data without full backtest simulation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import json
import numpy as np
import pandas as pd
from src.delta_oi_strategy.data_fetcher import load_candles_from_csv
from src.delta_oi_strategy.oi_divergence import (
    OIDivergenceDetector, DivergenceType, SignalStrength,
    create_detector, TechnicalIndicators, PivotDetector, PivotPoint
)
import logging

logging.basicConfig(level=logging.WARNING)

# Load data ONCE
print("Loading data...")
data_dir = Path(__file__).parent.parent / "data"
candles_5m = load_candles_from_csv(str(data_dir / "XRPUSDT_5m_2026-01-01_2026-11-28.csv"))
candles_5m.sort(key=lambda c: c.timestamp)

print(f"Loaded {len(candles_5m)} 5m candles")

# Convert to arrays for fast processing
ts = np.array([c.timestamp for c in candles_5m])
close = np.array([c.close for c in candles_5m])
high = np.array([c.high for c in candles_5m])
low = np.array([c.low for c in candles_5m])
volume = np.array([c.volume for c in candles_5m])
oi = np.array([c.oi for c in candles_5m])

# Split into quarters
def get_quarter_data(q: int):
    """Get data for quarter q (1-4)."""
    import datetime
    if q == 1:
        start = int(datetime.datetime(2026, 1, 1).timestamp() * 1000)
        end = int(datetime.datetime(2026, 3, 31).timestamp() * 1000)
    elif q == 2:
        start = int(datetime.datetime(2026, 4, 1).timestamp() * 1000)
        end = int(datetime.datetime(2026, 6, 30).timestamp() * 1000)
    elif q == 3:
        start = int(datetime.datetime(2026, 7, 1).timestamp() * 1000)
        end = int(datetime.datetime(2026, 9, 30).timestamp() * 1000)
    elif q == 4:
        start = int(datetime.datetime(2026, 10, 1).timestamp() * 1000)
        end = int(datetime.datetime(2026, 11, 28).timestamp() * 1000)

    mask = (ts >= start) & (ts <= end)
    return {
        'ts': ts[mask], 'close': close[mask], 'high': high[mask],
        'low': low[mask], 'volume': volume[mask], 'oi': oi[mask]
    }

# Test detector parameters directly
def test_detector_params(
    oi_change_thresh: float = 0.005,
    price_change_thresh: float = 0.0015,
    min_div_bars: int = 3,
    max_div_bars: int = 50,
    require_rsi: bool = False,
    require_vol: bool = False,
    trade_bullish: bool = True,
    trade_bearish: bool = True,
    min_strength: str = "WEAK"
) -> dict:
    """Test detector parameters on all quarters."""

    results = {}

    for q in [1, 2, 3, 4]:
        data = get_quarter_data(q)
        quarter_len = len(data['ts'])

        # Create detector with params - set lookback to quarter size
        config_path = Path(__file__).parent.parent / "src" / "delta_oi_strategy" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        config["strategy"]["oi_change_threshold"] = oi_change_thresh
        config["strategy"]["price_change_threshold"] = price_change_thresh
        config["strategy"]["min_divergence_bars"] = min_div_bars
        config["strategy"]["max_divergence_bars"] = max_div_bars
        config["strategy"]["require_rsi_confirmation"] = require_rsi
        config["strategy"]["require_volume_confirmation"] = require_vol
        config["strategy"]["trade_bullish_divergence"] = trade_bullish
        config["strategy"]["trade_bearish_divergence"] = trade_bearish
        config["strategy"]["min_signal_strength"] = min_strength
        # CRITICAL: Set lookback to quarter data size minus buffer (prepare_data requires lookback + 10)
        config["strategy"]["price_lookback"] = quarter_len - 20
        config["strategy"]["oi_lookback"] = quarter_len - 20

        detector = create_detector(config)

        # Create candle objects for detector
        class SimpleCandle:
            def __init__(self, ts, o, h, l, c, v, oi_val):
                self.timestamp = ts
                self.open = o
                self.high = h
                self.low = l
                self.close = c
                self.volume = v
                self.oi = oi_val

        price_candles = [SimpleCandle(
            data['ts'][i], data['close'][i], data['high'][i], data['low'][i],
            data['close'][i], data['volume'][i], data['oi'][i]
        ) for i in range(len(data['ts']))]

        oi_candles = [SimpleCandle(
            data['ts'][i], data['oi'][i], data['oi'][i], data['oi'][i],
            data['oi'][i], data['volume'][i], data['oi'][i]
        ) for i in range(len(data['ts']))]

        # Detect signals
        signals = detector.detect_divergences("XRPUSDT", price_candles, oi_candles, "5m")

        # Filter by strength
        min_strength_val = SignalStrength[min_strength].value
        signals = [s for s in signals if s.strength.value >= min_strength_val]

        # Separate bullish/bearish
        bullish = [s for s in signals if s.divergence_type in (DivergenceType.BULLISH_REGULAR, DivergenceType.BULLISH_HIDDEN)]
        bearish = [s for s in signals if s.divergence_type in (DivergenceType.BEARISH_REGULAR, DivergenceType.BEARISH_HIDDEN)]

        results[f"Q{q}"] = {
            "total_signals": len(signals),
            "bullish": len(bullish),
            "bearish": len(bearish),
            "avg_strength": np.mean([s.strength.value for s in signals]) if signals else 0,
            "avg_rr": np.mean([s.risk_reward for s in signals]) if signals else 0,
        }

    return results


def quick_signal_test():
    """Run quick parameter sweep on signal quality metrics."""

    print("="*80)
    print("ULTRA-FAST SIGNAL PARAMETER OPTIMIZATION")
    print("="*80)

    # Parameter grid - focus on most impactful
    test_configs = [
        # Baseline
        {"name": "Baseline", "params": {}},

        # OI threshold
        {"name": "OI=0.003", "params": {"oi_change_thresh": 0.003}},
        {"name": "OI=0.008", "params": {"oi_change_thresh": 0.008}},
        {"name": "OI=0.01", "params": {"oi_change_thresh": 0.01}},

        # Price threshold
        {"name": "Price=0.001", "params": {"price_change_thresh": 0.001}},
        {"name": "Price=0.003", "params": {"price_change_thresh": 0.003}},

        # Divergence bars
        {"name": "MinDiv=5", "params": {"min_div_bars": 5}},
        {"name": "MinDiv=10", "params": {"min_div_bars": 10}},
        {"name": "MaxDiv=30", "params": {"max_div_bars": 30}},

        # Confirmations
        {"name": "RSI confirm", "params": {"require_rsi": True}},
        {"name": "Vol confirm", "params": {"require_vol": True}},
        {"name": "Both confirm", "params": {"require_rsi": True, "require_vol": True}},

        # Direction filter
        {"name": "Bearish only", "params": {"trade_bullish": False, "trade_bearish": True}},
        {"name": "Bullish only", "params": {"trade_bullish": True, "trade_bearish": False}},

        # Strength filter
        {"name": "MODERATE+", "params": {"min_strength": "MODERATE"}},
        {"name": "STRONG+", "params": {"min_strength": "STRONG"}},

        # Combined best candidates
        {"name": "Combo 1 (tight + RSI + bearish)", "params": {
            "oi_change_thresh": 0.005, "price_change_thresh": 0.001,
            "require_rsi": True, "trade_bullish": False, "trade_bearish": True,
            "min_strength": "MODERATE"
        }},
        {"name": "Combo 2 (loose + bearish)", "params": {
            "oi_change_thresh": 0.003, "price_change_thresh": 0.0015,
            "trade_bullish": False, "trade_bearish": True,
            "min_strength": "MODERATE"
        }},
        {"name": "Combo 3 (tight + vol + bearish)", "params": {
            "oi_change_thresh": 0.005, "price_change_thresh": 0.001,
            "require_vol": True, "trade_bullish": False, "trade_bearish": True,
            "min_strength": "MODERATE"
        }},
        {"name": "Combo 4 (very tight)", "params": {
            "oi_change_thresh": 0.008, "price_change_thresh": 0.003,
            "min_div_bars": 5, "max_div_bars": 30,
            "trade_bullish": False, "trade_bearish": True,
            "min_strength": "MODERATE"
        }},
    ]

    all_results = []

    for test in test_configs:
        print(f"\nTesting: {test['name']}")
        params = test['params']
        results = test_detector_params(**params)

        # Aggregate across quarters
        total_signals = sum(r['total_signals'] for r in results.values())
        total_bullish = sum(r['bullish'] for r in results.values())
        total_bearish = sum(r['bearish'] for r in results.values())
        avg_rr = np.mean([r['avg_rr'] for r in results.values() if r['avg_rr'] > 0]) if any(r['avg_rr'] > 0 for r in results.values()) else 0

        print(f"  Signals: {total_signals} (Bull={total_bullish}, Bear={total_bearish}) | Avg RR: {avg_rr:.2f}")
        for q, r in results.items():
            print(f"    {q}: {r['total_signals']} sigs (Bull={r['bullish']}, Bear={r['bearish']}), RR={r['avg_rr']:.2f}")

        all_results.append({
            "name": test['name'],
            "params": params,
            "total_signals": total_signals,
            "bullish": total_bullish,
            "bearish": total_bearish,
            "avg_rr": avg_rr,
            "quarters": results
        })

    # Sort by total signals (descending) then by bearish ratio
    all_results.sort(key=lambda x: (x['bearish'] / max(x['total_signals'], 1), x['total_signals']), reverse=True)

    print("\n" + "="*80)
    print("SIGNAL QUALITY RANKING (by bearish signal ratio)")
    print("="*80)
    for i, r in enumerate(all_results[:15]):
        bear_ratio = r['bearish'] / max(r['total_signals'], 1)
        print(f"\n{i+1}. {r['name']}")
        print(f"   Total: {r['total_signals']} | Bearish: {r['bearish']} ({bear_ratio:.1%}) | Bullish: {r['bullish']} | Avg RR: {r['avg_rr']:.2f}")
        print(f"   Params: {r['params']}")

    # Save
    with open("signal_optimization_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nSaved to signal_optimization_results.json")


if __name__ == "__main__":
    quick_signal_test()
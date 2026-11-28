#!/usr/bin/env python3
"""
Fast parameter optimization using 3-month windows.
Tests key parameters systematically.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import json
import numpy as np
from src.delta_oi_strategy.data_fetcher import load_candles_from_csv, load_funding_from_csv
from src.delta_oi_strategy.backtest_engine import BacktestEngine
from src.delta_oi_strategy.oi_divergence import create_detector, DivergenceType, SignalStrength, TechnicalIndicators
from src.delta_oi_strategy.risk_manager import RiskManager, PositionManager
import logging

logging.basicConfig(level=logging.WARNING)

# Load data ONCE
print("Loading data...")
data_dir = Path(__file__).parent.parent / "data"
candles_5m = load_candles_from_csv(str(data_dir / "XRPUSDT_5m_2026-01-01_2026-11-28.csv"))
candles_15m = load_candles_from_csv(str(data_dir / "XRPUSDT_15m_2026-01-01_2026-11-28.csv"))
candles_1h = load_candles_from_csv(str(data_dir / "XRPUSDT_1h_2026-01-01_2026-11-28.csv"))
funding = load_funding_from_csv(str(data_dir / "XRPUSDT_funding_2026-01-01_2026-11-28.csv"))

print(f"Loaded: 5m={len(candles_5m)}, 15m={len(candles_15m)}, 1h={len(candles_1h)}")

# Split into 3-month windows
WINDOWS = [
    ("2026-01-01", "2026-03-31", "Q1"),
    ("2026-04-01", "2026-06-30", "Q2"),
    ("2026-07-01", "2026-09-30", "Q3"),
    ("2026-10-01", "2026-11-28", "Q4"),
]

def filter_candles(candles, start, end):
    import datetime
    start_ts = int(datetime.datetime.fromisoformat(start).timestamp() * 1000)
    end_ts = int(datetime.datetime.fromisoformat(end).timestamp() * 1000)
    return [c for c in candles if start_ts <= c.timestamp <= end_ts]

def filter_funding(funding, start, end):
    import datetime
    start_ts = int(datetime.datetime.fromisoformat(start).timestamp() * 1000)
    end_ts = int(datetime.datetime.fromisoformat(end).timestamp() * 1000)
    return [f for f in funding if start_ts <= f['timestamp'] <= end_ts]

# Pre-filter candles for each window
window_data = {}
for start, end, name in WINDOWS:
    window_data[name] = {
        '5m': filter_candles(candles_5m, start, end),
        '15m': filter_candles(candles_15m, start, end),
        '1h': filter_candles(candles_1h, start, end),
        'funding': filter_funding(funding, start, end),
    }
    print(f"  {name}: 5m={len(window_data[name]['5m'])}, 15m={len(window_data[name]['15m'])}, 1h={len(window_data[name]['1h'])}")

# Base config
config_path = Path(__file__).parent.parent / "src" / "delta_oi_strategy" / "config.yaml"
with open(config_path) as f:
    BASE_CONFIG = yaml.safe_load(f)

def run_backtest_window(window_name: str, params: dict) -> dict:
    """Run backtest on a single window with given params."""
    data = window_data[window_name]

    config = BASE_CONFIG.copy()
    # Apply params
    config["strategy"]["oi_change_threshold"] = params.get("oi_change_threshold", 0.005)
    config["strategy"]["price_change_threshold"] = params.get("price_change_threshold", 0.0015)
    config["strategy"]["min_signal_strength"] = params.get("min_signal_strength", "WEAK")
    config["strategy"]["require_rsi_confirmation"] = params.get("require_rsi_confirmation", False)
    config["strategy"]["require_volume_confirmation"] = params.get("require_volume_confirmation", False)
    config["strategy"]["trade_bullish_divergence"] = params.get("trade_bullish", True)
    config["strategy"]["trade_bearish_divergence"] = params.get("trade_bearish", True)

    config["risk"]["stop_loss_atr_mult"] = params.get("stop_loss_atr_mult", 2.0)
    config["risk"]["take_profit_rr"] = params.get("take_profit_rr", 2.0)
    config["risk"]["risk_per_trade_pct"] = params.get("risk_per_trade_pct", 0.02)

    config["position"]["trailing_stop"]["activate_at_rr"] = params.get("trail_activate_rr", 1.5)
    config["position"]["trailing_stop"]["trail_atr_mult"] = params.get("trail_atr_mult", 1.5)

    config["simulation"]["slippage_bps"] = params.get("slippage_bps", 2)
    config["simulation"]["maker_fee_bps"] = params.get("maker_fee_bps", 2)
    config["simulation"]["taker_fee_bps"] = params.get("taker_fee_bps", 5)

    # Create engine with pre-loaded data
    engine = BacktestEngine(config)
    engine.price_data = data
    engine.funding_data = data['funding']

    result = engine.run_backtest()

    return {
        "window": window_name,
        "return_pct": result.total_return_pct,
        "profit_factor": result.profit_factor,
        "win_rate": result.win_rate,
        "total_trades": result.total_trades,
        "max_dd_pct": result.max_drawdown_pct,
        "sharpe": result.sharpe_ratio,
        "sortino": result.sortino_ratio,
        "calmar": result.calmar_ratio,
        "avg_win": result.avg_win,
        "avg_loss": result.avg_loss,
        "total_fees": result.total_fees,
    }

def test_param_set(params: dict) -> dict:
    """Test a parameter set across all windows."""
    results = []
    for window_name in ["Q1", "Q2", "Q3", "Q4"]:
        try:
            r = run_backtest_window(window_name, params)
            results.append(r)
        except Exception as e:
            print(f"  Error in {window_name}: {e}")
            return None

    # Aggregate
    avg_return = np.mean([r["return_pct"] for r in results])
    avg_pf = np.mean([r["profit_factor"] for r in results if np.isfinite(r["profit_factor"])])
    avg_wr = np.mean([r["win_rate"] for r in results])
    total_trades = sum(r["total_trades"] for r in results)
    max_dd = max(r["max_dd_pct"] for r in results)
    avg_sharpe = np.mean([r["sharpe"] for r in results])

    return {
        "params": params,
        "avg_return_pct": avg_return,
        "avg_profit_factor": avg_pf,
        "avg_win_rate": avg_wr,
        "total_trades": total_trades,
        "max_drawdown_pct": max_dd,
        "avg_sharpe": avg_sharpe,
        "windows": results
    }

# Test parameter combinations
print("\n" + "="*80)
print("FAST PARAMETER OPTIMIZATION")
print("="*80)

# Key parameters to test
param_tests = [
    # Baseline
    {"name": "Baseline", "params": {}},

    # SL/TP variations
    {"name": "SL=2.5, TP=2.0", "params": {"stop_loss_atr_mult": 2.5, "take_profit_rr": 2.0}},
    {"name": "SL=3.0, TP=2.0", "params": {"stop_loss_atr_mult": 3.0, "take_profit_rr": 2.0}},
    {"name": "SL=2.0, TP=1.5", "params": {"stop_loss_atr_mult": 2.0, "take_profit_rr": 1.5}},
    {"name": "SL=2.0, TP=2.5", "params": {"stop_loss_atr_mult": 2.0, "take_profit_rr": 2.5}},
    {"name": "SL=2.5, TP=2.5", "params": {"stop_loss_atr_mult": 2.5, "take_profit_rr": 2.5}},
    {"name": "SL=3.0, TP=3.0", "params": {"stop_loss_atr_mult": 3.0, "take_profit_rr": 3.0}},

    # Signal thresholds
    {"name": "OI_thresh=0.003", "params": {"oi_change_threshold": 0.003}},
    {"name": "OI_thresh=0.008", "params": {"oi_change_threshold": 0.008}},
    {"name": "Price_thresh=0.001", "params": {"price_change_threshold": 0.001}},
    {"name": "Price_thresh=0.003", "params": {"price_change_threshold": 0.003}},
    {"name": "Both tighter", "params": {"oi_change_threshold": 0.003, "price_change_threshold": 0.001}},
    {"name": "Both looser", "params": {"oi_change_threshold": 0.008, "price_change_threshold": 0.003}},

    # Confirmations
    {"name": "RSI confirm", "params": {"require_rsi_confirmation": True}},
    {"name": "Volume confirm", "params": {"require_volume_confirmation": True}},
    {"name": "Both confirm", "params": {"require_rsi_confirmation": True, "require_volume_confirmation": True}},
    {"name": "MODERATE only", "params": {"min_signal_strength": "MODERATE"}},

    # Direction filter (longs losing in 2026)
    {"name": "Bearish only", "params": {"trade_bullish": False, "trade_bearish": True}},
    {"name": "Bullish only", "params": {"trade_bullish": True, "trade_bearish": False}},

    # Trailing stops
    {"name": "Trail 1.0R, 1.0ATR", "params": {"trail_activate_rr": 1.0, "trail_atr_mult": 1.0}},
    {"name": "Trail 2.0R, 2.0ATR", "params": {"trail_activate_rr": 2.0, "trail_atr_mult": 2.0}},
    {"name": "Trail 1.5R, 2.0ATR", "params": {"trail_activate_rr": 1.5, "trail_atr_mult": 2.0}},

    # Combined best candidates
    {"name": "Best combo 1", "params": {
        "stop_loss_atr_mult": 2.5, "take_profit_rr": 2.0,
        "oi_change_threshold": 0.005, "price_change_threshold": 0.0015,
        "require_rsi_confirmation": True, "trade_bullish": False, "trade_bearish": True,
        "trail_activate_rr": 1.5, "trail_atr_mult": 1.5,
        "min_signal_strength": "MODERATE"
    }},
    {"name": "Best combo 2", "params": {
        "stop_loss_atr_mult": 3.0, "take_profit_rr": 2.5,
        "oi_change_threshold": 0.005, "price_change_threshold": 0.0015,
        "require_rsi_confirmation": True, "trade_bullish": False, "trade_bearish": True,
        "trail_activate_rr": 1.5, "trail_atr_mult": 2.0,
        "min_signal_strength": "MODERATE"
    }},
    {"name": "Best combo 3", "params": {
        "stop_loss_atr_mult": 2.5, "take_profit_rr": 1.5,
        "oi_change_threshold": 0.003, "price_change_threshold": 0.001,
        "require_rsi_confirmation": True, "trade_bullish": False, "trade_bearish": True,
        "trail_activate_rr": 1.0, "trail_atr_mult": 1.5,
        "min_signal_strength": "MODERATE"
    }},
]

all_results = []

for test in param_tests:
    print(f"\nTesting: {test['name']}")
    print(f"  Params: {test['params']}")
    result = test_param_set(test['params'])
    if result:
        all_results.append(result)
        print(f"  -> Avg Return: {result['avg_return_pct']:.2%} | PF: {result['avg_profit_factor']:.2f} | WR: {result['avg_win_rate']:.1%} | Trades: {result['total_trades']} | Sharpe: {result['avg_sharpe']:.2f}")
        for w in result['windows']:
            print(f"     {w['window']}: Ret={w['return_pct']:.2%}, PF={w['profit_factor']:.2f}, WR={w['win_rate']:.1%}, Trades={w['total_trades']}")
    else:
        print(f"  -> FAILED")

# Sort by avg profit factor (then sharpe)
all_results.sort(key=lambda x: (x['avg_profit_factor'], x['avg_sharpe']), reverse=True)

print("\n" + "="*80)
print("OPTIMIZATION RESULTS - TOP 10")
print("="*80)
for i, r in enumerate(all_results[:10]):
    print(f"\n{i+1}. {r.get('name', 'Custom')}")
    print(f"   Avg Return: {r['avg_return_pct']:.2%} | PF: {r['avg_profit_factor']:.2f} | WR: {r['avg_win_rate']:.1%}")
    print(f"   Total Trades: {r['total_trades']} | Max DD: {r['max_drawdown_pct']:.2%} | Sharpe: {r['avg_sharpe']:.2f}")
    print(f"   Params: {r['params']}")

# Save
with open("fast_optimization_results.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\n\nSaved to fast_optimization_results.json")
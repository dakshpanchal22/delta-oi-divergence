#!/usr/bin/env python3
"""
Run single paper trading cycle (for GitHub Actions / cron)
Usage: python run_single_cycle.py [config_file]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.delta_oi_strategy.coindcx_paper import CoinDCXPaperTrader
import yaml


def main():
    # Load config (default to aggressive for more trades)
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config_aggressive.yaml"
    config_path = Path(__file__).parent / config_file
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print(f"Using config: {config_file}")

    # Create trader
    trader = CoinDCXPaperTrader(config, initial_capital=5000)

    # Load existing state if available
    import json
    state_file = Path("paper_trading_state.json")
    if state_file.exists():
        with open(state_file) as f:
            state = json.load(f)
        trader.equity = state.get('equity', 5000)
        trader.trades = []
        for t in state.get('trades', []):
            from src.delta_oi_strategy.coindcx_paper import PaperTrade
            trader.trades.append(PaperTrade(**t))
        trader.peak_equity = max(trader.equity, trader.initial_capital)
        print(f"Resumed: equity=${trader.equity:.2f}, trades={len(trader.trades)}")

    # Debug: fetch and show data
    print("Fetching live data...")
    trader.update_data()
    print(f"  1m candles: {len(trader.candles_1m) if hasattr(trader, 'candles_1m') else 'N/A'}")
    print(f"  5m candles: {len(trader.candles_5m)}")
    print(f"  15m candles: {len(trader.candles_15m)}")
    print(f"  1h candles: {len(trader.candles_1h)}")

    if trader.candles_15m:
        print(f"  Latest 15m: O={trader.candles_15m[-1].open:.4f} H={trader.candles_15m[-1].high:.4f} L={trader.candles_15m[-1].low:.4f} C={trader.candles_15m[-1].close:.4f} OI={trader.candles_15m[-1].oi:.0f}")

    print("Computing signals...")
    trader.compute_signals()
    print(f"  Signals in cache: {len(trader.signals_cache)}")
    for ts, sig in trader.signals_cache.items():
        age_min = (trader.candles_15m[-1].timestamp - ts) / 60000 if trader.candles_15m else 0
        print(f"    ts={ts}, price={sig.price_at_signal:.4f}, type={sig.divergence_type.value}, strength={sig.strength.value}, age={age_min:.1f}min")

    signal = trader.get_current_signal()
    print(f"  Current valid signal: {signal}")

    ticker = trader.fetch_ticker()
    print(f"  Ticker: {ticker}")

    # Run single update cycle
    trader.run_single_cycle()

    print('State saved')


if __name__ == "__main__":
    main()
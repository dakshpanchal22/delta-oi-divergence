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

    # Run single update cycle
    trader.run_single_cycle()

    print('State saved')


if __name__ == "__main__":
    main()
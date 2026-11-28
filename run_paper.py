#!/usr/bin/env python3
"""
Paper Trading Runner for CoinDCX
Usage: python run_paper.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.delta_oi_strategy.coindcx_paper import main

if __name__ == "__main__":
    print("=" * 60)
    print("XRPUSDT OI DIVERGENCE - COINDCX PAPER TRADING")
    print("=" * 60)
    print("Capital: ₹5,000 (~$60)")
    print("Exchange: CoinDCX Pro (Indian, legal)")
    print("Strategy: OI Divergence (Short only)")
    print("Data: Live CoinDCX 1m/15m/1h candles")
    print("=" * 60)
    print("\nPress Ctrl+C to stop\n")

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nPaper trading stopped by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
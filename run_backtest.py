#!/usr/bin/env python3
"""
Entry point for OI Divergence Backtest
Run: python run_backtest.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from delta_oi_strategy.run_backtest import main
import asyncio

if __name__ == "__main__":
    asyncio.run(main())
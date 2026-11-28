#!/usr/bin/env python3
"""
Run script for XRPUSDT OI Divergence Backtest
Downloads real data from Binance, then runs realistic backtest simulation.
"""

import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from .data_fetcher import download_full_dataset
from .backtest_engine import run_backtest

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/backtest.log")
    ]
)
logger = logging.getLogger(__name__)


async def main():
    print("=" * 60)
    print("XRPUSDT OI DIVERGENCE BACKTEST")
    print("=" * 60)
    print("Data Source: Binance Futures (free, no API key)")
    print("Simulation: Delta Exchange environment")
    print("=" * 60)

    # Load config to get parameters
    import yaml
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    symbol = config.get("data", {}).get("symbol", "XRPUSDT")
    timeframes = config.get("timeframes", ["5m", "15m", "1h"])
    start_date = config.get("backtest", {}).get("start_date", "2024-01-01")
    end_date = config.get("backtest", {}).get("end_date", "2024-12-31")
    data_dir = str(Path(__file__).parent.parent.parent / "data")

    print(f"\nSymbol:      {symbol}")
    print(f"Timeframes:  {timeframes}")
    print(f"Period:      {start_date} to {end_date}")
    print(f"Data Dir:    {data_dir}")
    print("-" * 60)

    # Step 1: Download data from Binance
    print("\n[1/2] Downloading historical data from Binance...")
    try:
        await download_full_dataset(
            symbol=symbol,
            timeframes=timeframes,
            start_date=start_date,
            end_date=end_date,
            output_dir=data_dir
        )
        print("Data download complete!")
    except Exception as e:
        logger.error(f"Data download failed: {e}")
        print(f"ERROR: {e}")
        sys.exit(1)

    # Step 2: Run backtest
    print("\n[2/2] Running backtest simulation...")
    try:
        config_path = str(Path(__file__).parent / "config.yaml")
        result = run_backtest(config_path=config_path, data_dir=data_dir)
        print("\nBacktest complete!")
    except Exception as e:
        logger.error(f"Backtest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
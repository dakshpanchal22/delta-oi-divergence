"""
OI Divergence Strategy for XRPUSDT Perpetual Futures
=====================================================
A realistic backtesting framework using Binance data with synthetic OI generation.

Strategy: Bearish OI Divergence (Price higher high + OI lower high = SHORT)
- Stop Loss: 3.0x ATR
- Take Profit: 2.0R (partial TPs at 1R, 2R, 3R)
- Trailing Stop: Activates at 1.5R, trails at 1.5x ATR
- Risk: 2% per trade, 5% daily loss limit, max 1 position
"""

__version__ = "1.0.0"
__author__ = "Quant Algo Developer"

from .data_fetcher import BinanceDataFetcher, load_candles_from_csv, load_funding_from_csv
from .oi_divergence import OIDivergenceDetector, DivergenceType, SignalStrength, create_detector
from .backtest_engine import BacktestEngine
from .risk_manager import RiskManager, PositionManager

__all__ = [
    'BinanceDataFetcher',
    'load_candles_from_csv',
    'load_funding_from_csv',
    'OIDivergenceDetector',
    'DivergenceType',
    'SignalStrength',
    'create_detector',
    'BacktestEngine',
    'RiskManager',
    'PositionManager',
]
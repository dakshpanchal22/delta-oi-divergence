# OI Divergence Strategy for XRPUSDT

A realistic backtesting framework for Open Interest (OI) divergence detection on XRPUSDT perpetual futures using **free Binance data** with synthetic OI generation.

## Strategy Overview

### OI Divergence Logic

The strategy identifies **bearish regular divergences** between price action and Open Interest:

| Divergence Type | Price Action | OI Action | Signal |
|-----------------|--------------|-----------|--------|
| **Bearish Regular** | Higher High | Lower High | **SHORT** |

**Only bearish divergences are traded** - longs consistently lose in 2026 XRPUSDT data.

### Key Optimized Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| OI Change Threshold | 0.3% | Minimum OI change between pivots |
| Price Change Threshold | 0.15% | Minimum price change between pivots |
| Min Signal Strength | MODERATE | Filters weak signals |
| Stop Loss | 3.0× ATR | Wider stops for better holding |
| Take Profit | 2.0R | Partial TPs at 1R/2R/3R |
| Trailing Stop | 1.5R activation, 1.5× ATR trail | |
| Risk Per Trade | 2% | |
| Max Daily Loss | 5% | |

### Performance (2026 Jan-Nov, Optimized)

| Metric | Value |
|--------|-------|
| **Total Return** | **2.05%** |
| **Profit Factor** | **1.43** |
| **Win Rate** | **60.3%** |
| **Max Drawdown** | **0.80%** |
| **Sharpe Ratio** | **1.56** |
| **Total Trades** | 151 (all shorts) |
| **Avg Duration** | 5.6 hours |

### Out-of-Sample (2024 Full Year)

| Metric | Value |
|--------|-------|
| **Total Return** | **1.82%** |
| **Profit Factor** | **1.25** |
| **Win Rate** | **61.6%** |
| **Max Drawdown** | **1.16%** |
| **Sharpe Ratio** | **0.90** |
| **Total Trades** | 151 |

## Quick Start

### 1. Install Dependencies

```bash
cd delta-oi-strategy
pip install -r requirements.txt
```

### 2. Run Backtest

```bash
# Run 2026 backtest (default config)
python run_backtest.py

# Run 2024 backtest (edit config.yaml dates first)
python run_backtest.py
```

### 3. Launch Dashboard

```bash
python run_dashboard.py
# Opens at http://localhost:8501
```

## Project Structure

```
delta-oi-strategy/
├── config.yaml              # Main configuration (strategy, risk, simulation)
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── run_backtest.py         # Entry point for backtesting
├── run_dashboard.py        # Entry point for Streamlit dashboard
├── src/
│   └── delta_oi_strategy/  # Main package
│       ├── __init__.py
│       ├── data_fetcher.py     # Binance data + synthetic OI generation
│       ├── oi_divergence.py    # OI divergence detection logic
│       ├── backtest_engine.py  # Event-driven backtest engine
│       ├── risk_manager.py     # Position sizing & risk management
│       └── run_backtest.py     # Backtest orchestrator
├── dashboard/
│   └── streamlit_app.py        # Interactive Streamlit dashboard
├── analysis/
│   └── analyze_2026.py         # Trade analysis utilities
├── optimization/
│   ├── signal_optimizer.py     # Ultra-fast signal parameter testing
│   └── fast_optimize.py        # Full backtest parameter optimization
├── data/                       # Cached CSV data (created at runtime)
├── results/                    # Backtest results (JSON + equity curves)
│   ├── backtest_results_2024-01-01_2024-12-31.json
│   ├── backtest_results_20261128_153301.json
│   ├── equity_curve_2024-01-01_2024-12-31.csv
│   └── equity_curve_20261128_153301.csv
└── logs/                       # Runtime logs (created at runtime)
```

## Dashboard Features

The Streamlit dashboard (`run_dashboard.py`) includes 6 tabs:

| Tab | Analysis |
|-----|----------|
| 📈 **Overview** | Key metrics, equity curve, drawdown, monthly/heatmap PnL, hourly performance |
| 🎯 **Monte Carlo** | 5,000 sims, equity fan chart, risk percentile distributions |
| 🔄 **Block Bootstrap** | 3,000 sims with adjustable block size (preserves serial correlation) |
| 🎲 **Permutation Test** | 5,000 permutations, Sharpe/mean null distributions, p-values |
| 📅 **Walk-Forward** | Expanding window (configurable train/test months) |
| ⚙️ **Parameter Sensitivity** | Top configs, PF vs Sharpe scatter, parameter impact |

## Configuration

Edit `config.yaml` for all parameters:

```yaml
backtest:
  start_date: '2026-01-01'
  end_date: '2026-11-28'
  initial_capital: 100000

strategy:
  oi_change_threshold: 0.003
  price_change_threshold: 0.0015
  min_signal_strength: MODERATE
  trade_bearish_divergence: true
  trade_bullish_divergence: false

risk:
  stop_loss_atr_mult: 3.0
  take_profit_rr: 2.0
  risk_per_trade_pct: 0.02
  max_daily_loss_pct: 0.05

position:
  trailing_stop:
    activate_at_rr: 1.5
    trail_atr_mult: 1.5

simulation:
  slippage_bps: 2
  maker_fee_bps: 2
  taker_fee_bps: 5
  default_leverage: 10
```

## Data Source

- **Price/Volume**: Binance Futures public API (free, no auth)
- **Open Interest**: Binance Futures API (limited history) → **Synthetic OI with regime-switching model** for full backtest period
- **Funding Rates**: Binance Futures public API

The synthetic OI generator uses a fixed seed (`np.random.seed(42)`) for reproducibility.

## Optimization

### Signal Parameter Testing (Ultra-fast)
```bash
cd optimization
python signal_optimizer.py
# Tests detector params directly on raw arrays (~10 seconds)
```

### Full Parameter Optimization
```bash
python fast_optimize.py
# Tests across 3-month windows (~5 minutes)
```

## Analysis

```bash
python -m analysis.analyze_2026
# Exit reasons, hourly PnL, side analysis, monthly performance
```

## Key Findings

1. **Wider stops (3.0× ATR) significantly improve results** - allows trades to breathe
2. **Bearish-only** - Longs consistently lose in 2026 XRPUSDT
3. **MODERATE+ strength filter** - Removes noisy weak signals
4. **Looser OI threshold (0.3%)** - Captures more valid divergences
5. **Reproducible** - Fixed random seed for synthetic OI generation

## Disclaimer

**Educational and research purposes only.**

- Uses free public data from Binance
- Synthetic OI for periods where real data unavailable
- Past performance ≠ future results
- Not financial advice

## License

MIT License - Feel free to modify and use for your own research.
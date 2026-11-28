#!/usr/bin/env python3
"""
CoinDCX Paper Trading Engine for XRPUSDT OI Divergence Strategy
Uses live CoinDCX data + simulated execution
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from .data_fetcher import Candle
from .oi_divergence import OIDivergenceDetector, create_detector, DivergenceSignal
from .risk_manager import RiskManager, PositionManager, RiskCheckResult, RiskAction
from .backtest_engine import BacktestTrade, ExitReason

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    """Current paper trading position."""
    symbol: str = ""
    side: str = ""           # "long" or "short"
    entry_price: float = 0.0
    size: float = 0.0        # Contracts
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: int = 0      # Unix ms
    entry_idx: int = 0       # Candle index
    partial_tps: List[Dict] = field(default_factory=list)
    trailing_active: bool = False
    trailing_price: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class PaperTrade:
    """Completed paper trade record."""
    symbol: str
    entry_time: int
    exit_time: int
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pct: float
    exit_reason: str
    bars_held: int
    fees_paid: float
    funding_paid: float
    partial_tps: List[Dict]


class CoinDCXPaperTrader:
    """
    Paper trading engine using live CoinDCX data.
    Simulates Delta Exchange environment with CoinDCX fees/params.
    """

    def __init__(self, config: Dict, initial_capital: float = 5000):
        self.config = config
        self.initial_capital = initial_capital
        self.equity = initial_capital
        self.peak_equity = initial_capital

        # CoinDCX Pro simulation params
        self.symbol = config.get("data", {}).get("symbol", "XRPUSDT")
        self.pair_format = f"B-{self.symbol.replace('USDT', '_USDT')}"

        # Fees (CoinDCX Pro)
        self.maker_fee = config.get("simulation", {}).get("maker_fee_bps", 2) / 10000  # 0.02%
        self.taker_fee = config.get("simulation", {}).get("taker_fee_bps", 5) / 10000  # 0.05%
        self.slippage = config.get("simulation", {}).get("slippage_bps", 2) / 10000   # 0.02%
        self.leverage = config.get("simulation", {}).get("default_leverage", 10)

        # Risk
        self.risk_manager = RiskManager(config)
        self.position_manager = PositionManager(config)

        # Strategy - create detector with live-appropriate lookback
        live_config = config.copy()
        live_config["strategy"] = config.get("strategy", {}).copy()
        live_config["strategy"]["price_lookback"] = 500  # Enough for live data
        live_config["strategy"]["oi_lookback"] = 500
        self.detector = create_detector(live_config)

        # Data buffers
        self.candles_5m: List[Candle] = []
        self.candles_15m: List[Candle] = []
        self.candles_1h: List[Candle] = []

        # State
        self.position: Optional[PaperPosition] = None
        self.trades: List[PaperTrade] = []
        self.equity_curve: List[tuple] = [(int(time.time() * 1000), self.equity)]
        self.daily_pnl = 0.0
        self.day_start_equity = initial_capital
        self.last_day = datetime.now().date()

        # Signal cache
        self.signals_cache: Dict[int, DivergenceSignal] = {}
        self.last_signal_check = 0

        # Stats
        self.total_fees = 0.0
        self.total_funding = 0.0

    # ============================================================
    # DATA FETCHING (CoinDCX Public API)
    # ============================================================

    def fetch_candles(self, interval: str, limit: int = 500) -> List[Candle]:
        """Fetch candles from CoinDCX public API."""
        url = "https://public.coindcx.com/market_data/candles"
        params = {
            "pair": self.pair_format,
            "interval": interval,
            "limit": limit
        }

        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code != 200:
                logger.error(f"CoinDCX API error {r.status_code}: {r.text}")
                return []

            data = r.json()
            candles = []
            for c in data:
                candles.append(Candle(
                    timestamp=int(c["time"]),
                    open=float(c["open"]),
                    high=float(c["high"]),
                    low=float(c["low"]),
                    close=float(c["close"]),
                    volume=float(c["volume"]),
                    quote_volume=float(c["volume"]) * float(c["close"]),
                    trades=100,  # Approximate
                    oi=0.0  # Will be synthetic
                ))
            # CoinDCX returns newest first, we need oldest first
            candles.sort(key=lambda c: c.timestamp)
            return candles

        except Exception as e:
            logger.error(f"Failed to fetch {interval} candles: {e}")
            return []

    def fetch_ticker(self) -> Dict:
        """Fetch current ticker from CoinDCX."""
        url = "https://api.coindcx.com/exchange/ticker"
        try:
            r = requests.get(url, timeout=5)
            data = r.json()
            for d in data:
                if d["market"] == self.symbol:
                    return {
                        "last": float(d["last_price"]),
                        "bid": float(d["bid"]),
                        "ask": float(d["ask"]),
                        "volume": float(d["volume"]),
                        "timestamp": int(d["timestamp"]) * 1000
                    }
        except Exception as e:
            logger.error(f"Ticker fetch error: {e}")
        return {}

    def generate_synthetic_oi(self, candles: List[Candle]) -> List[Candle]:
        """Add synthetic OI to candles using regime-switching model."""
        if not candles:
            return candles

        np.random.seed(42)  # Reproducible
        oi = 50_000_000  # Base OI for XRPUSDT

        for i, c in enumerate(candles):
            if i == 0:
                c.oi = oi
                continue

            # Price change
            price_change = (c.close - candles[i-1].close) / candles[i-1].close
            vol_ratio = c.volume / max(candles[max(0,i-20):i], key=lambda x: x.volume).volume if i > 20 else 1.0

            # Regime detection
            if i > 50:
                recent_returns = [(candles[j].close - candles[j-1].close) / candles[j-1].close
                                 for j in range(i-50, i)]
                vol = np.std(recent_returns) * np.sqrt(288)  # Annualized
                trend = np.mean(recent_returns)
            else:
                vol = 0.5
                trend = 0.0

            # OI dynamics
            if vol > 0.8:  # High vol regime
                oi_change = 0.02 * np.random.randn() + 0.001 * abs(price_change) * 100
            elif abs(trend) > 0.0001:  # Trending
                oi_change = 0.01 * np.sign(trend) * np.random.rand() + 0.0005 * price_change * 100
            else:  # Ranging
                oi_change = -0.001 * (oi - 50_000_000) / 50_000_000 + 0.005 * np.random.randn()

            # Volume correlation
            oi_change *= (0.5 + 0.5 * min(vol_ratio, 2.0))

            oi = max(10_000_000, oi * (1 + oi_change))
            c.oi = oi

        return candles

    def update_data(self):
        """Fetch latest data for all timeframes."""
        logger.info("Fetching live data from CoinDCX...")

        # Fetch candles
        self.candles_5m = self.fetch_candles("1m", 1000)  # CoinDCX has 1m not 5m
        self.candles_15m = self.fetch_candles("15m", 1000)
        self.candles_1h = self.fetch_candles("1h", 1000)

        # Convert 1m to 5m if needed
        if self.candles_5m and len(self.candles_5m) >= 5:
            self.candles_5m = self._resample_1m_to_5m(self.candles_5m)

        # Generate synthetic OI
        self.candles_5m = self.generate_synthetic_oi(self.candles_5m)
        self.candles_15m = self.generate_synthetic_oi(self.candles_15m)
        self.candles_1h = self.generate_synthetic_oi(self.candles_1h)

        logger.info(f"Data updated: 5m={len(self.candles_5m)}, 15m={len(self.candles_15m)}, 1h={len(self.candles_1h)}")

    def _resample_1m_to_5m(self, candles_1m: List[Candle]) -> List[Candle]:
        """Resample 1m candles to 5m."""
        candles_5m = []
        for i in range(0, len(candles_1m), 5):
            chunk = candles_1m[i:i+5]
            if len(chunk) < 5:
                continue
            candles_5m.append(Candle(
                timestamp=chunk[0].timestamp,
                open=chunk[0].open,
                high=max(c.high for c in chunk),
                low=min(c.low for c in chunk),
                close=chunk[-1].close,
                volume=sum(c.volume for c in chunk),
                quote_volume=sum(c.quote_volume for c in chunk),
                trades=sum(c.trades for c in chunk),
                oi=chunk[-1].oi
            ))
        return candles_5m

    # ============================================================
    # SIGNAL GENERATION
    # ============================================================

    def compute_signals(self) -> List[DivergenceSignal]:
        """Compute divergence signals on latest data using 15m timeframe (more history)."""
        if len(self.candles_15m) < 100:
            return []

        # Use 15m candles for signal generation (more history available)
        signals = self.detector.detect_divergences(self.symbol, self.candles_15m, self.candles_15m, "15m")
        # Cache signals by timestamp
        for s in signals:
            self.signals_cache[s.timestamp] = s
        return signals

    def get_current_signal(self) -> Optional[DivergenceSignal]:
        """Get the most recent valid signal (not older than 20 bars / 5 hours)."""
        if not self.candles_15m or not self.signals_cache:
            return None

        latest_candle_ts = self.candles_15m[-1].timestamp
        # Signal timestamps are pivot timestamps (right_bars=3 bars in the past)
        # Look for signals within the last 20 candles (5 hours max)
        max_age_ms = 20 * 15 * 60 * 1000

        valid_signals = [
            s for s in self.signals_cache.values()
            if latest_candle_ts - s.timestamp <= max_age_ms and s.timestamp <= latest_candle_ts
        ]

        if not valid_signals:
            return None

        # Return the most recent signal
        return max(valid_signals, key=lambda s: s.timestamp)

    # ============================================================
    # POSITION MANAGEMENT
    # ============================================================

    def calculate_position_size(self, entry_price: float, stop_loss: float) -> float:
        """Calculate position size based on 2% risk."""
        risk_amount = self.equity * 0.02
        risk_per_contract = abs(entry_price - stop_loss)
        if risk_per_contract <= 0:
            return 0
        size = risk_amount / risk_per_contract
        # Max position: $10,000 notional
        max_size = 10000 / entry_price
        return min(size, max_size)

    def check_entry_conditions(self, signal: DivergenceSignal) -> bool:
        """Check if we should enter a position."""
        if self.position is not None:
            return False

        # Only bearish divergences (shorts)
        if signal.divergence_type.value != "bearish_regular":
            return False

        # Signal strength filter
        if signal.strength.value < 2:  # MODERATE=2, STRONG=3, VERY_STRONG=4
            return False

        # Daily loss limit
        if self.daily_pnl <= -self.equity * 0.05:
            logger.warning("Daily loss limit reached")
            return False

        # Cooldown after loss
        if self.trades and self.trades[-1].pnl < 0:
            last_exit = self.trades[-1].exit_time
            if (self.candles_5m[-1].timestamp - last_exit) < 30 * 60 * 1000:  # 30 min
                return False

        return True

    def enter_position(self, signal: DivergenceSignal, current_price: float):
        """Open a new position."""
        # Calculate stop loss and take profit
        atr = self._calculate_atr(14)
        sl_mult = self.config.get("risk", {}).get("stop_loss_atr_mult", 3.0)
        tp_rr = self.config.get("risk", {}).get("take_profit_rr", 2.0)

        stop_loss = current_price + atr * sl_mult  # Short: SL above entry
        take_profit = current_price - (stop_loss - current_price) * tp_rr

        size = self.calculate_position_size(current_price, stop_loss)
        if size <= 0:
            return

        # Apply slippage
        entry_price = current_price * (1 + self.slippage)

        # Entry fee (taker)
        notional = size * entry_price
        fee = notional * self.taker_fee
        self.total_fees += fee
        self.equity -= fee

        self.position = PaperPosition(
            symbol=self.symbol,
            side="short",
            entry_price=entry_price,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=self.candles_5m[-1].timestamp,
            entry_idx=len(self.candles_5m) - 1,
            partial_tps=[],
            trailing_active=False,
            trailing_price=0.0
        )

        logger.info(f"📉 ENTER SHORT: {size:.0f} XRP @ {entry_price:.4f} | SL: {stop_loss:.4f} | TP: {take_profit:.4f} | Fee: ${fee:.2f}")

    def check_exit_conditions(self, current_price: float, current_ts: int) -> Optional[str]:
        """Check if position should be exited. Returns exit reason or None."""
        if not self.position:
            return None

        pos = self.position

        # Stop loss
        if current_price >= pos.stop_loss:
            return "SL"

        # Take profit
        if current_price <= pos.take_profit:
            return "TP"

        # Trailing stop
        if pos.trailing_active and current_price >= pos.trailing_price:
            return "TRAILING"

        # Activate trailing stop
        if not pos.trailing_active:
            rr_achieved = (pos.entry_price - current_price) / (pos.entry_price - pos.stop_loss)
            if rr_achieved >= 1.5:
                pos.trailing_active = True
                pos.trailing_price = current_price + self._calculate_atr(14) * 1.5

        # Update trailing
        if pos.trailing_active:
            new_trail = current_price + self._calculate_atr(14) * 1.5
            if new_trail < pos.trailing_price:
                pos.trailing_price = new_trail

        # Partial TPs
        rr_achieved = (pos.entry_price - current_price) / (pos.entry_price - pos.stop_loss)
        tp_levels = self.config.get("position", {}).get("partial_tp_levels", [
            {"pct": 0.3, "rr": 1.0},
            {"pct": 0.3, "rr": 2.0},
            {"pct": 0.4, "rr": 3.0}
        ])

        for level in tp_levels:
            if rr_achieved >= level["rr"] and level not in pos.partial_tps:
                pos.partial_tps.append(level)
                # In paper trading, we just log it
                logger.info(f"🎯 PARTIAL TP {level['rr']}R: {level['pct']*100}% @ {current_price:.4f}")

        return None

    def exit_position(self, exit_price: float, exit_reason: str, current_ts: int):
        """Close current position."""
        if not self.position:
            return

        pos = self.position
        # Apply slippage
        exit_price = exit_price * (1 - self.slippage if pos.side == "short" else 1 + self.slippage)

        # PnL calculation
        pnl = (pos.entry_price - exit_price) * pos.size  # Short
        pnl_pct = pnl / (pos.entry_price * pos.size)

        # Exit fee
        notional = pos.size * exit_price
        fee = notional * self.taker_fee
        self.total_fees += fee
        pnl -= fee

        # Funding (simplified)
        hours_held = (current_ts - pos.entry_time) / (1000 * 3600)
        funding_per_hour = 0.0001  # ~0.01% per 8h = 0.00125% per hour
        funding = pos.size * pos.entry_price * funding_per_hour * hours_held
        self.total_funding += funding
        pnl -= funding

        # Update equity
        self.equity += pnl
        self.daily_pnl += pnl
        self.peak_equity = max(self.peak_equity, self.equity)

        # Record trade
        trade = PaperTrade(
            symbol=pos.symbol,
            entry_time=pos.entry_time,
            exit_time=current_ts,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_reason,
            bars_held=(current_ts - pos.entry_time) // (5 * 60 * 1000),
            fees_paid=fee,
            funding_paid=funding,
            partial_tps=pos.partial_tps
        )
        self.trades.append(trade)

        logger.info(f"📤 EXIT {exit_reason}: {pos.size:.0f} XRP @ {exit_price:.4f} | PnL: ${pnl:.2f} ({pnl_pct*100:.2f}%) | Equity: ${self.equity:.2f}")

        self.position = None

    def _calculate_atr(self, period: int = 14) -> float:
        """Calculate ATR from 15m candles (primary timeframe)."""
        candles = self.candles_15m if len(self.candles_15m) > period + 1 else self.candles_5m
        if len(candles) < period + 1:
            return candles[-1].close * 0.01  # 1% fallback

        trs = []
        for i in range(-period, 0):
            c = candles[i]
            pc = candles[i-1]
            tr = max(
                c.high - c.low,
                abs(c.high - pc.close),
                abs(c.low - pc.close)
            )
            trs.append(tr)
        return np.mean(trs)

    # ============================================================
    # SINGLE CYCLE (for GitHub Actions / scheduled runs)
    # ============================================================

    def run_single_cycle(self):
        """Run one iteration of the trading logic (for scheduled runs)."""
        import time
        from datetime import datetime

        current_ts = int(time.time() * 1000)

        # Check day rollover
        today = datetime.now().date()
        if today != self.last_day:
            self.last_day = today
            self.daily_pnl = 0.0
            self.day_start_equity = self.equity
            logger.info(f"📅 New day: {today} | Equity: ${self.equity:.2f}")

        # Update data
        self.update_data()

        # Recompute signals
        self.compute_signals()

        # Get current price
        ticker = self.fetch_ticker()
        if not ticker:
            logger.warning("No ticker data")
            return

        current_price = ticker["last"]

        # Update equity curve
        if self.position:
            unrealized = (self.position.entry_price - current_price) * self.position.size
            self.equity_curve.append((current_ts, self.equity + unrealized))
        else:
            self.equity_curve.append((current_ts, self.equity))

        # Check for entry
        if not self.position:
            signal = self.get_current_signal()
            if signal and self.check_entry_conditions(signal):
                self.enter_position(signal, current_price)

        # Check for exit
        if self.position:
            exit_reason = self.check_exit_conditions(current_price, current_ts)
            if exit_reason:
                self.exit_position(current_price, exit_reason, current_ts)

        # Log status
        drawdown = (self.peak_equity - self.equity) / self.peak_equity * 100
        pos_str = 'SHORT' if self.position else 'FLAT'
        logger.info(f"💹 Cycle: Equity=\${self.equity:.2f} | DD={drawdown:.2f}% | Trades={len(self.trades)} | Pos={pos_str}")

        # Save state
        self.save_state()


    # ============================================================
    # MAIN LOOP (continuous)
    # ============================================================

    async def run_paper_trading(self, update_interval: int = 60):
        """
        Main paper trading loop.
        update_interval: seconds between data updates
        """
        logger.info("=" * 60)
        logger.info("COINDCX PAPER TRADING STARTED")
        logger.info(f"Symbol: {self.symbol} | Capital: ${self.initial_capital:,.2f}")
        logger.info(f"Update interval: {update_interval}s")
        logger.info("=" * 60)

        # Initial data load
        self.update_data()
        self.compute_signals()

        iteration = 0
        while True:
            try:
                iteration += 1
                current_ts = int(time.time() * 1000)

                # Check day rollover
                today = datetime.now().date()
                if today != self.last_day:
                    self.last_day = today
                    self.daily_pnl = 0.0
                    self.day_start_equity = self.equity
                    logger.info(f"📅 New day: {today} | Equity: ${self.equity:.2f}")

                # Update data
                self.update_data()

                # Recompute signals periodically
                if iteration % 12 == 0:  # Every 12 updates
                    self.compute_signals()

                # Get current price
                ticker = self.fetch_ticker()
                if not ticker:
                    logger.warning("No ticker data")
                    await asyncio.sleep(update_interval)
                    continue

                current_price = ticker["last"]

                # Update equity curve
                if self.position:
                    # Mark-to-market
                    unrealized = (self.position.entry_price - current_price) * self.position.size
                    self.equity_curve.append((current_ts, self.equity + unrealized))
                else:
                    self.equity_curve.append((current_ts, self.equity))

                # Check for entry
                if not self.position:
                    signal = self.get_current_signal()
                    if signal and self.check_entry_conditions(signal):
                        self.enter_position(signal, current_price)

                # Check for exit
                if self.position:
                    exit_reason = self.check_exit_conditions(current_price, current_ts)
                    if exit_reason:
                        self.exit_position(current_price, exit_reason, current_ts)

                # Log status every 100 iterations
                if iteration % 100 == 0:
                    drawdown = (self.peak_equity - self.equity) / self.peak_equity * 100
                    logger.info(f"💹 Status: Equity=${self.equity:.2f} | DD={drawdown:.2f}% | Trades={len(self.trades)} | Pos={'SHORT' if self.position else 'FLAT'}")

                # Save state periodically
                if iteration % 500 == 0:
                    self.save_state()

                await asyncio.sleep(update_interval)

            except KeyboardInterrupt:
                logger.info("Shutdown requested")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                await asyncio.sleep(update_interval)

        # Final save
        self.save_state()
        self.print_summary()

    def save_state(self):
        """Save paper trading state to disk."""
        state = {
            "timestamp": int(time.time() * 1000),
            "equity": self.equity,
            "initial_capital": self.initial_capital,
            "total_return_pct": (self.equity - self.initial_capital) / self.initial_capital * 100,
            "trades": [
                {
                    "symbol": t.symbol,
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "side": t.side,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "size": t.size,
                    "pnl": t.pnl,
                    "pnl_pct": t.pnl_pct,
                    "exit_reason": t.exit_reason,
                    "bars_held": t.bars_held,
                    "fees_paid": t.fees_paid,
                    "funding_paid": t.funding_paid,
                    "partial_tps": t.partial_tps
                }
                for t in self.trades
            ],
            "equity_curve": [{"timestamp": ts, "equity": eq} for ts, eq in self.equity_curve[-10000:]],
            "config": self.config
        }

        Path("paper_trading_state.json").write_text(json.dumps(state, indent=2))
        logger.debug("State saved")

    def print_summary(self):
        """Print final summary."""
        if not self.trades:
            logger.info("No trades executed")
            return

        wins = [t for t in self.trades if t.pnl > 0]
        losses = [t for t in self.trades if t.pnl <= 0]

        print("\n" + "=" * 60)
        print("PAPER TRADING SUMMARY")
        print("=" * 60)
        print(f"Initial Capital:  ${self.initial_capital:,.2f}")
        print(f"Final Equity:     ${self.equity:,.2f}")
        print(f"Total Return:     ${self.equity - self.initial_capital:,.2f} ({(self.equity/self.initial_capital-1)*100:.2f}%)")
        print(f"Total Trades:     {len(self.trades)}")
        print(f"Winning Trades:   {len(wins)}")
        print(f"Losing Trades:    {len(losses)}")
        print(f"Win Rate:         {len(wins)/len(self.trades)*100:.1f}%")
        print(f"Profit Factor:    {sum(t.pnl for t in wins)/abs(sum(t.pnl for t in losses)):.2f}" if losses else "Profit Factor:    INF")
        print(f"Total Fees:       ${self.total_fees:.2f}")
        print(f"Total Funding:    ${self.total_funding:.2f}")
        print(f"Max Drawdown:     ${self.peak_equity - self.equity:.2f} ({(self.peak_equity - self.equity)/self.peak_equity*100:.2f}%)")
        print("=" * 60)


async def main():
    import yaml

    # Load config
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("paper_trading.log")
        ]
    )

    # Run paper trading
    trader = CoinDCXPaperTrader(config, initial_capital=5000)
    await trader.run_paper_trading(update_interval=60)  # Update every minute


if __name__ == "__main__":
    asyncio.run(main())
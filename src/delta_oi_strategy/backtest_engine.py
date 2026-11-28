"""
Realistic Backtest Engine for OI Divergence Strategy
Simulates Delta Exchange trading environment using real Binance data.
"""

import logging
import yaml
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from collections import defaultdict

from .data_fetcher import Candle, load_candles_from_csv, load_funding_from_csv
from .oi_divergence import (
    OIDivergenceDetector, DivergenceSignal, DivergenceType, SignalStrength,
    create_detector, TechnicalIndicators, PivotDetector, PivotPoint
)
from .risk_manager import RiskManager, PositionManager, RiskCheckResult, RiskAction, PositionRisk

logger = logging.getLogger(__name__)


class ExitReason(Enum):
    STOP_LOSS = "SL"
    TAKE_PROFIT = "TP"
    TRAILING_STOP = "TRAILING"
    PARTIAL_TP = "PARTIAL_TP"
    END_OF_DATA = "EOD"
    DAILY_LOSS_LIMIT = "DAILY_LIMIT"
    RISK_REJECT = "RISK_REJECT"


@dataclass
class BacktestTrade:
    """Record of a completed trade."""
    symbol: str
    entry_time: int          # Unix timestamp (ms)
    exit_time: Optional[int]
    side: str                # "long" or "short"
    entry_price: float
    exit_price: Optional[float]
    size: float              # Contracts
    stop_loss: float
    take_profit: float
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""
    bars_held: int = 0
    max_favorable: float = 0.0   # Max favorable excursion (in R)
    max_adverse: float = 0.0     # Max adverse excursion (in R)
    fees_paid: float = 0.0
    funding_paid: float = 0.0
    partial_tps: List[Dict] = field(default_factory=list)  # Partial TP records


@dataclass
class BacktestResult:
    """Complete backtest results."""
    config: Dict
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    total_return: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    avg_trade_duration_hours: float
    avg_bars_held: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    var_95: float
    cvar_95: float
    max_leverage_used: float
    total_fees: float
    total_funding: float
    trades: List[Dict]
    equity_curve: List[Tuple[int, float]]
    daily_returns: List[Tuple[int, float]]

    def print_summary(self):
        """Print formatted summary."""
        print("\n" + "=" * 70)
        print("BACKTEST RESULTS SUMMARY - XRPUSDT OI DIVERGENCE")
        print("=" * 70)
        print(f"Period:           {self.start_date} to {self.end_date}")
        print(f"Initial Capital:  ${self.initial_capital:,.2f}")
        print(f"Final Capital:    ${self.final_capital:,.2f}")
        print(f"Total Return:     ${self.total_return:,.2f} ({self.total_return_pct:.2%})")
        print("-" * 70)
        print(f"Total Trades:     {self.total_trades}")
        print(f"Win Rate:         {self.win_rate:.2%}")
        print(f"Profit Factor:    {self.profit_factor:.2f}")
        print(f"Avg Win:          {self.avg_win:.2%}")
        print(f"Avg Loss:         {self.avg_loss:.2%}")
        print(f"Max Consec Wins:  {self.max_consecutive_wins}")
        print(f"Max Consec Loss:  {self.max_consecutive_losses}")
        print("-" * 70)
        print(f"Max Drawdown:     ${self.max_drawdown:,.2f} ({self.max_drawdown_pct:.2%})")
        print(f"Sharpe Ratio:     {self.sharpe_ratio:.2f}")
        print(f"Sortino Ratio:    {self.sortino_ratio:.2f}")
        print(f"Calmar Ratio:     {self.calmar_ratio:.2f}")
        print("-" * 70)
        print(f"Avg Duration:     {self.avg_trade_duration_hours:.1f} hours")
        print(f"Avg Bars Held:    {self.avg_bars_held:.1f}")
        print(f"VaR (95%):        {self.var_95:.2%}")
        print(f"CVaR (95%):       {self.cvar_95:.2%}")
        print(f"Total Fees:       ${self.total_fees:,.2f}")
        print(f"Total Funding:    ${self.total_funding:,.2f}")
        print(f"Max Leverage:     {self.max_leverage_used:.1f}x")
        print("=" * 70)


class BacktestEngine:
    """
    Event-driven backtest engine simulating Delta Exchange environment.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.backtest_config = config.get("backtest", {})
        self.strategy_config = config.get("strategy", {})
        self.simulation_config = config.get("simulation", {})
        self.risk_config = config.get("risk", {})
        self.position_config = config.get("position", {})
        self.execution_config = config.get("execution", {})

        self.detector = create_detector(config)
        self.risk_manager = RiskManager(config)
        self.position_manager = PositionManager(config)
        self.indicators = TechnicalIndicators()

        # Data
        self.price_data: Dict[str, List[Candle]] = {}  # timeframe -> candles
        self.funding_data: List[Dict] = []

        # Simulation state
        self.equity = 0.0
        self.initial_capital = 0.0
        self.daily_start_equity = 0.0
        self.last_daily_reset = 0

    def load_data(
        self,
        symbol: str = "XRPUSDT",
        timeframes: List[str] = None,
        start_date: str = None,
        end_date: str = None,
        data_dir: str = "data"
    ):
        """Load historical data from CSV files."""
        if timeframes is None:
            timeframes = self.config.get("timeframes", ["5m", "15m", "1h"])
        if start_date is None:
            start_date = self.backtest_config.get("start_date", "2024-01-01")
        if end_date is None:
            end_date = self.backtest_config.get("end_date", "2024-12-31")

        logger.info(f"Loading data for {symbol} from {start_date} to {end_date}...")

        for tf in timeframes:
            csv_path = f"{data_dir}/{symbol}_{tf}_{start_date}_{end_date}.csv"
            try:
                candles = load_candles_from_csv(csv_path)
                # Sort chronologically (oldest first)
                candles.sort(key=lambda c: c.timestamp)
                self.price_data[tf] = candles
                logger.info(f"  Loaded {len(candles)} {tf} candles from {csv_path}")
            except FileNotFoundError:
                logger.error(f"  File not found: {csv_path}")
                raise

        # Load funding rates
        funding_path = f"{data_dir}/{symbol}_funding_{start_date}_{end_date}.csv"
        try:
            self.funding_data = load_funding_from_csv(funding_path)
            logger.info(f"  Loaded {len(self.funding_data)} funding rate records")
        except FileNotFoundError:
            logger.warning(f"  Funding data not found: {funding_path}")
            self.funding_data = []

    def run_backtest(self) -> BacktestResult:
        """Run the complete backtest simulation."""
        logger.info("Starting backtest simulation...")

        # Initialize state
        self.initial_capital = self.backtest_config.get("initial_capital", 100000)
        self.equity = self.initial_capital
        self.daily_start_equity = self.initial_capital

        equity_curve = [(self._get_start_timestamp(), self.equity)]
        daily_returns = []
        trades: List[BacktestTrade] = []
        open_position: Optional[BacktestTrade] = None

        # Get primary timeframe timestamps as simulation steps
        primary_tf = self.config.get("timeframes", ["5m", "15m", "1h"])[0]
        timestamps = [c.timestamp for c in self.price_data[primary_tf]]
        logger.info(f"Simulating over {len(timestamps)} time steps ({primary_tf} candles)...")

        # Pre-compute all signals (rolling window to handle lookback)
        all_signals = self._precompute_signals(primary_tf, timestamps)

        # Track signal cooldown
        last_signal_idx = -100
        signal_cooldown_bars = 20  # Minimum bars between signals

        total_fees = 0.0
        total_funding = 0.0
        max_leverage = 0.0

        last_date = datetime.fromtimestamp(timestamps[0] / 1000).date()

        # Main simulation loop
        for i, ts in enumerate(timestamps):
            current_date = datetime.fromtimestamp(ts / 1000).date()

            # Daily reset
            if current_date != last_date:
                daily_return = (self.equity - self.daily_start_equity) / self.daily_start_equity if self.daily_start_equity > 0 else 0
                daily_returns.append((int(datetime.combine(last_date, datetime.min.time()).timestamp() * 1000), daily_return))
                self.daily_start_equity = self.equity
                last_date = current_date
                self.risk_manager.reset_daily(self.equity)

            # Update equity curve
            equity_curve.append((ts, self.equity))

            # Apply funding if we have a position
            if open_position:
                funding_cost = self._apply_funding(open_position, ts)
                total_funding += funding_cost
                self.equity -= funding_cost
                open_position.funding_paid += funding_cost

            # Check exit conditions for open position
            if open_position:
                exit_result = self._check_exit(open_position, ts, i, timestamps)
                if exit_result:
                    exit_price, exit_reason, partial = exit_result
                    self._close_trade(trades, open_position, exit_price, ts, exit_reason, partial)
                    self.equity += open_position.pnl
                    total_fees += open_position.fees_paid
                    max_leverage = max(max_leverage, self.risk_config.get("max_leverage", 10))
                    open_position = None

            # Generate new signals (only if no open position and cooldown passed)
            if open_position is None:
                if i - last_signal_idx < signal_cooldown_bars:
                    continue

                signal = all_signals.get(i)
                if signal and signal.strength.value >= SignalStrength[self.strategy_config.get("min_signal_strength", "WEAK")].value:
                    trade = self._open_trade(signal, ts, i, self.equity)
                    if trade:
                        open_position = trade
                        last_signal_idx = i

        # Close any remaining position at end
        if open_position:
            last_price = self._get_price_at(primary_tf, timestamps[-1])
            if last_price:
                self._close_trade(trades, open_position, last_price, timestamps[-1], "EOD")
                self.equity += open_position.pnl
                total_fees += open_position.fees_paid

        # Final equity point
        equity_curve.append((timestamps[-1], self.equity))

        # Calculate metrics
        return self._calculate_results(
            trades, equity_curve, daily_returns,
            total_fees, total_funding, max_leverage
        )

    def _precompute_signals(self, primary_tf: str, timestamps: List[int]) -> Dict[int, Optional[DivergenceSignal]]:
        """Pre-compute signals by running detector once on full dataset with full lookback."""
        logger.info("Pre-computing signals on full dataset...")

        candles = self.price_data[primary_tf]
        if len(candles) < 60:
            return {}

        # Temporarily increase lookback to cover full dataset
        orig_price_lb = self.detector.price_lookback
        orig_oi_lb = self.detector.oi_lookback
        full_lookback = len(candles) - 10
        self.detector.price_lookback = full_lookback
        self.detector.oi_lookback = full_lookback

        try:
            # Create OI candles (same data, just for detector interface)
            oi_candles = [Candle(
                timestamp=c.timestamp, open=c.open, high=c.high, low=c.low,
                close=c.close, volume=c.volume, quote_volume=c.quote_volume,
                trades=c.trades, oi=c.oi
            ) for c in candles]

            # Run detector ONCE on full dataset
            all_signals = self.detector.detect_divergences(
                "XRPUSDT", candles, oi_candles, primary_tf
            )
        finally:
            self.detector.price_lookback = orig_price_lb
            self.detector.oi_lookback = orig_oi_lb

        # Map signals to simulation indices
        signals_by_idx = {}
        min_strength = self.strategy_config.get("min_signal_strength", "WEAK")

        for signal in all_signals:
            if signal.strength.value < SignalStrength[min_strength].value:
                continue

            # Find the simulation index where signal becomes available
            # signal.timestamp is the pivot confirmation time
            signal_idx = None
            for idx, ts in enumerate(timestamps):
                if ts >= signal.timestamp:
                    signal_idx = idx
                    break

            if signal_idx is not None:
                # Keep strongest signal per index
                if signal_idx not in signals_by_idx or signal.strength.value > signals_by_idx[signal_idx].strength.value:
                    signals_by_idx[signal_idx] = signal

        logger.info(f"Mapped {len(signals_by_idx)} signals to simulation timeline")
        return signals_by_idx

    def _open_trade(self, signal: DivergenceSignal, ts: int, idx: int, equity: float) -> Optional[BacktestTrade]:
        """Open a new trade based on signal."""
        # Determine side
        if signal.divergence_type in (DivergenceType.BULLISH_REGULAR, DivergenceType.BULLISH_HIDDEN):
            side = "long"
        else:
            side = "short"

        entry_price = signal.suggested_entry
        stop_loss = signal.suggested_sl
        take_profit = signal.suggested_tp

        # Apply slippage
        slippage_bps = self.simulation_config.get("slippage_bps", 2)
        if side == "long":
            entry_price *= (1 + slippage_bps / 10000)
        else:
            entry_price *= (1 - slippage_bps / 10000)

        # Calculate position size
        size = self.risk_manager.calculate_position_size(
            symbol="XRPUSDT",
            entry_price=entry_price,
            stop_loss=stop_loss,
            equity=equity,
        )

        if size <= 0:
            return None

        # Apply max position size limit
        max_pos_usd = self.risk_config.get("max_position_size_usd", 10000)
        position_value = size * entry_price
        if position_value > max_pos_usd:
            size = max_pos_usd / entry_price

        # Entry fee (taker for market orders)
        taker_fee_bps = self.simulation_config.get("taker_fee_bps", 5)
        entry_fee = position_value * taker_fee_bps / 10000

        trade = BacktestTrade(
            symbol="XRPUSDT",
            entry_time=ts,
            exit_time=None,
            side=side,
            entry_price=entry_price,
            exit_price=None,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            fees_paid=entry_fee,
        )

        logger.info(f"OPEN {side.upper()} @ {entry_price:.4f} size={size:.0f} SL={stop_loss:.4f} TP={take_profit:.4f} R={signal.risk_reward:.2f}")
        return trade

    def _check_exit(self, position: BacktestTrade, ts: int, idx: int, timestamps: List[int]) -> Optional[Tuple[float, str, List[Dict]]]:
        """Check if position should be exited."""
        current_price = self._get_price_at("5m", ts)
        if current_price is None:
            return None

        # Track max favorable/adverse excursion
        if position.side == "long":
            favorable = (current_price - position.entry_price) / (position.entry_price - position.stop_loss)
            adverse = (position.entry_price - current_price) / (position.entry_price - position.stop_loss)
        else:
            favorable = (position.entry_price - current_price) / (position.stop_loss - position.entry_price)
            adverse = (current_price - position.entry_price) / (position.stop_loss - position.entry_price)

        position.max_favorable = max(position.max_favorable, favorable)
        position.max_adverse = max(position.max_adverse, adverse)
        position.bars_held += 1

        # Check stop loss
        if position.side == "long" and current_price <= position.stop_loss:
            return (position.stop_loss, "SL", [])
        if position.side == "short" and current_price >= position.stop_loss:
            return (position.stop_loss, "SL", [])

        # Check take profit (full)
        if position.side == "long" and current_price >= position.take_profit:
            return (position.take_profit, "TP", [])
        if position.side == "short" and current_price <= position.take_profit:
            return (position.take_profit, "TP", [])

        # Check partial TPs
        partial_tps = []
        for tp_level in self.position_config.get("partial_tp_levels", []):
            tp_price = position.entry_price + (position.take_profit - position.entry_price) * (tp_level["rr"] / self.risk_config.get("take_profit_rr", 2.0))
            tp_hit = False
            if position.side == "long" and current_price >= tp_price:
                tp_hit = True
            elif position.side == "short" and current_price <= tp_price:
                tp_hit = True

            if tp_hit and not any(p["rr"] == tp_level["rr"] for p in position.partial_tps):
                # Record partial TP
                partial_tps.append({
                    "rr": tp_level["rr"],
                    "price": tp_price,
                    "pct": tp_level["pct"]
                })
                position.partial_tps.append({
                    "rr": tp_level["rr"],
                    "price": tp_price,
                    "pct": tp_level["pct"]
                })
                # Reduce position size
                reduce_size = position.size * tp_level["pct"]
                position.size -= reduce_size
                # Pay fee on reduced portion
                maker_fee_bps = self.simulation_config.get("maker_fee_bps", 2)
                partial_fee = reduce_size * tp_price * maker_fee_bps / 10000
                position.fees_paid += partial_fee

        # Check trailing stop
        trailing_config = self.position_config.get("trailing_stop", {})
        if trailing_config.get("activate_at_rr", 1.5) > 0:
            activate_rr = trailing_config["activate_at_rr"]
            trail_mult = trailing_config["trail_atr_mult"]

            if position.max_favorable >= activate_rr:
                # Calculate trailing stop
                # Get ATR at current position
                atr = self._get_atr_at("5m", ts)
                if atr > 0:
                    trail_dist = atr * trail_mult
                    if position.side == "long":
                        new_sl = current_price - trail_dist
                        if new_sl > position.stop_loss:
                            position.stop_loss = new_sl
                    else:
                        new_sl = current_price + trail_dist
                        if new_sl < position.stop_loss:
                            position.stop_loss = new_sl

                    # Check if trailing stop hit
                    if position.side == "long" and current_price <= position.stop_loss:
                        return (position.stop_loss, "TRAILING", [])
                    if position.side == "short" and current_price >= position.stop_loss:
                        return (position.stop_loss, "TRAILING", [])

        # Check daily loss limit
        daily_loss = (self.daily_start_equity - self.equity) / self.daily_start_equity if self.daily_start_equity > 0 else 0
        max_daily_loss = self.risk_config.get("max_daily_loss_pct", 0.05)
        if daily_loss >= max_daily_loss:
            return (current_price, "DAILY_LIMIT", [])

        return None

    def _close_trade(self, trades: List[BacktestTrade], position: BacktestTrade,
                     exit_price: float, exit_ts: int, reason: str, partial_tps: List[Dict] = None):
        """Close a trade and calculate PnL."""
        # Apply slippage on exit
        slippage_bps = self.simulation_config.get("slippage_bps", 2)
        if position.side == "long":
            exit_price *= (1 - slippage_bps / 10000)
        else:
            exit_price *= (1 + slippage_bps / 10000)

        # Exit fee
        taker_fee_bps = self.simulation_config.get("taker_fee_bps", 5)
        exit_fee = position.size * exit_price * taker_fee_bps / 10000
        position.fees_paid += exit_fee

        # Calculate PnL
        if position.side == "long":
            pnl = (exit_price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - exit_price) * position.size

        position.pnl = pnl - position.fees_paid
        position.pnl_pct = position.pnl / (position.entry_price * position.size) if position.size > 0 else 0
        position.exit_price = exit_price
        position.exit_time = exit_ts
        position.exit_reason = reason

        trades.append(position)

        logger.info(f"CLOSE {position.side.upper()} @ {exit_price:.4f} PnL=${position.pnl:.2f} ({position.pnl_pct:.2%}) reason={reason} bars={position.bars_held}")

    def _get_price_at(self, timeframe: str, ts: int) -> Optional[float]:
        """Get close price at timestamp."""
        candles = self.price_data.get(timeframe, [])
        for c in candles:
            if c.timestamp == ts:
                return c.close
        # Find closest
        for c in reversed(candles):
            if c.timestamp <= ts:
                return c.close
        return None

    def _get_atr_at(self, timeframe: str, ts: int, period: int = 14) -> float:
        """Get ATR at timestamp."""
        candles = self.price_data.get(timeframe, [])
        idx = -1
        for i, c in enumerate(candles):
            if c.timestamp == ts:
                idx = i
                break
            if c.timestamp > ts:
                idx = i - 1
                break

        if idx < period:
            return candles[0].close * 0.01 if candles else 0

        highs = np.array([c.high for c in candles[idx-period:idx+1]])
        lows = np.array([c.low for c in candles[idx-period:idx+1]])
        closes = np.array([c.close for c in candles[idx-period:idx+1]])

        atr = self.indicators.atr(highs, lows, closes, period)
        return atr[-1] if len(atr) > 0 else closes[-1] * 0.01

    def _apply_funding(self, position: BacktestTrade, ts: int) -> float:
        """Apply funding cost if funding timestamp matches."""
        # Find funding rate at this timestamp
        for fr in self.funding_data:
            if fr["timestamp"] == ts:
                funding_rate = fr["funding_rate"]
                position_value = position.size * position.entry_price
                # Funding paid every 8 hours, position pays if long and rate > 0, or short and rate < 0
                if position.side == "long":
                    cost = position_value * funding_rate
                else:
                    cost = -position_value * funding_rate
                return cost
        return 0.0

    def _get_start_timestamp(self) -> int:
        """Get start timestamp from primary timeframe."""
        primary_tf = self.config.get("timeframes", ["5m", "15m", "1h"])[0]
        return self.price_data[primary_tf][0].timestamp if self.price_data.get(primary_tf) else 0

    def _calculate_results(
        self,
        trades: List[BacktestTrade],
        equity_curve: List[Tuple[int, float]],
        daily_returns: List[Tuple[int, float]],
        total_fees: float,
        total_funding: float,
        max_leverage: float
    ) -> BacktestResult:
        """Calculate final metrics."""
        total_return = self.equity - self.initial_capital
        total_return_pct = total_return / self.initial_capital if self.initial_capital > 0 else 0

        winning = [t for t in trades if t.pnl > 0]
        losing = [t for t in trades if t.pnl <= 0]

        total_trades = len(trades)
        winning_trades = len(winning)
        losing_trades = len(losing)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        avg_win = np.mean([t.pnl_pct for t in winning]) if winning else 0
        avg_loss = np.mean([t.pnl_pct for t in losing]) if losing else 0

        gross_profit = sum(t.pnl for t in winning)
        gross_loss = abs(sum(t.pnl for t in losing))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Drawdown
        peak = self.initial_capital
        max_dd = 0
        for _, eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        max_drawdown = max_dd * self.initial_capital

        # Sharpe/Sortino
        if len(daily_returns) > 1:
            returns = [r[1] for r in daily_returns]
            mean_ret = np.mean(returns)
            std_ret = np.std(returns)
            downside_returns = [r for r in returns if r < 0]
            downside_std = np.std(downside_returns) if downside_returns else std_ret

            sharpe = (mean_ret / std_ret * np.sqrt(252)) if std_ret > 0 else 0
            sortino = (mean_ret / downside_std * np.sqrt(252)) if downside_std > 0 else 0
        else:
            sharpe = sortino = 0

        calmar = (total_return_pct / max_dd) if max_dd > 0 else 0

        # Trade duration
        durations = [(t.exit_time - t.entry_time) / (1000 * 3600) for t in trades if t.exit_time]
        avg_duration = np.mean(durations) if durations else 0
        avg_bars = np.mean([t.bars_held for t in trades]) if trades else 0

        # Consecutive wins/losses
        max_consec_wins = max_consec_losses = 0
        current_wins = current_losses = 0
        for t in trades:
            if t.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consec_wins = max(max_consec_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consec_losses = max(max_consec_losses, current_losses)

        # VaR/CVaR
        if len(daily_returns) > 10:
            returns = [r[1] for r in daily_returns]
            var_95 = np.percentile(returns, 5)
            cvar_95 = np.mean([r for r in returns if r <= var_95])
        else:
            var_95 = cvar_95 = 0

        # Prepare trades for output
        trades_output = []
        for t in trades:
            trades_output.append({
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
                "max_favorable_R": t.max_favorable,
                "max_adverse_R": t.max_adverse,
                "fees_paid": t.fees_paid,
                "funding_paid": t.funding_paid,
                "partial_tps": t.partial_tps
            })

        return BacktestResult(
            config=self.config,
            start_date=self.backtest_config.get("start_date", ""),
            end_date=self.backtest_config.get("end_date", ""),
            initial_capital=self.initial_capital,
            final_capital=self.equity,
            total_return=total_return,
            total_return_pct=total_return_pct,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            avg_trade_duration_hours=avg_duration,
            avg_bars_held=avg_bars,
            max_consecutive_wins=max_consec_wins,
            max_consecutive_losses=max_consec_losses,
            var_95=var_95,
            cvar_95=cvar_95,
            max_leverage_used=max_leverage,
            total_fees=total_fees,
            total_funding=total_funding,
            trades=trades_output,
            equity_curve=equity_curve,
            daily_returns=daily_returns
        )


def run_backtest(config_path: str = None, data_dir: str = None) -> BacktestResult:
    """Main entry point to run backtest."""
    from pathlib import Path
    base_dir = Path(__file__).parent.parent.parent
    if config_path is None:
        config_path = base_dir / "src" / "delta_oi_strategy" / "config.yaml"
    if data_dir is None:
        data_dir = base_dir / "data"

    with open(config_path) as f:
        config = yaml.safe_load(f)

    engine = BacktestEngine(config)
    engine.load_data(
        symbol=config.get("data", {}).get("symbol", "XRPUSDT"),
        timeframes=config.get("timeframes", ["5m", "15m", "1h"]),
        start_date=config.get("backtest", {}).get("start_date", "2024-01-01"),
        end_date=config.get("backtest", {}).get("end_date", "2024-12-31"),
        data_dir=str(data_dir)
    )

    result = engine.run_backtest()
    result.print_summary()

    # Save results
    import json
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)
    output_file = results_dir / f"backtest_results_{timestamp}.json"

    # Convert tuples to lists for JSON
    output = {
        "config": config,
        "summary": {
            "period": f"{result.start_date} to {result.end_date}",
            "initial_capital": result.initial_capital,
            "final_capital": result.final_capital,
            "total_return": result.total_return,
            "total_return_pct": result.total_return_pct,
            "total_trades": result.total_trades,
            "win_rate": result.win_rate,
            "profit_factor": result.profit_factor,
            "max_drawdown": result.max_drawdown,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": result.sortino_ratio,
            "calmar_ratio": result.calmar_ratio,
            "total_fees": result.total_fees,
            "total_funding": result.total_funding,
        },
        "trades": result.trades,
        "equity_curve": [{"timestamp": ts, "equity": eq} for ts, eq in result.equity_curve],
        "daily_returns": [{"timestamp": ts, "return": ret} for ts, ret in result.daily_returns]
    }

    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    # Save equity curve CSV
    eq_df = pd.DataFrame(result.equity_curve, columns=["timestamp", "equity"])
    eq_df["datetime"] = pd.to_datetime(eq_df["timestamp"], unit="ms")
    eq_df.to_csv(results_dir / f"equity_curve_{timestamp}.csv", index=False)

    logger.info(f"Results saved to {output_file}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_backtest()
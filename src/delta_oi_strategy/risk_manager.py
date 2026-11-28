"""
Risk Management Module for OI Divergence Strategy
Handles position sizing, stop losses, take profits, and portfolio risk.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import numpy as np

logger = logging.getLogger(__name__)


class RiskAction(Enum):
    ALLOW = "allow"
    REDUCE_SIZE = "reduce_size"
    REJECT = "reject"
    CLOSE_POSITION = "close_position"
    COOLDOWN = "cooldown"


@dataclass
class RiskCheckResult:
    action: RiskAction
    adjusted_size: float
    reason: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class PositionRisk:
    symbol: str
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    margin_used: float
    leverage: float
    liquidation_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    atr: Optional[float] = None


class RiskManager:
    """Portfolio and position risk management."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.risk_config = config.get("risk", {})
        self.position_config = config.get("position", {})

        # Risk limits
        self.max_position_size_usd = self.risk_config.get("max_position_size_usd", 10000)
        self.max_total_exposure_usd = self.risk_config.get("max_total_exposure_usd", 50000)
        self.max_leverage = self.risk_config.get("max_leverage", 10)
        self.risk_per_trade_pct = self.risk_config.get("risk_per_trade_pct", 0.02)
        self.stop_loss_atr_mult = self.risk_config.get("stop_loss_atr_mult", 2.0)
        self.take_profit_rr = self.risk_config.get("take_profit_rr", 2.0)
        self.max_open_positions = self.risk_config.get("max_open_positions", 3)
        self.max_daily_loss_pct = self.risk_config.get("max_daily_loss_pct", 0.05)
        self.cooldown_after_loss_min = self.risk_config.get("cooldown_after_loss_min", 30)

        # State tracking
        self.daily_pnl = 0.0
        self.daily_start_equity = 0.0
        self.last_reset_date = datetime.now().date()
        self.last_loss_time: Optional[datetime] = None
        self.consecutive_losses = 0
        self.position_history: List[Dict] = []

    def reset_daily(self, equity: float):
        """Reset daily tracking (call at start of each day)."""
        today = datetime.now().date()
        if today != self.last_reset_date:
            self.daily_pnl = 0.0
            self.daily_start_equity = equity
            self.last_reset_date = today
            logger.info(f"Daily risk reset: equity={equity:.2f}")

    def update_pnl(self, realized_pnl: float, unrealized_pnl: float):
        """Update PnL tracking."""
        self.daily_pnl = realized_pnl + unrealized_pnl

    def check_daily_loss_limit(self) -> RiskCheckResult:
        """Check if daily loss limit exceeded."""
        if self.daily_start_equity <= 0:
            return RiskCheckResult(RiskAction.ALLOW, 1.0, "No equity baseline")

        daily_loss_pct = abs(min(0, self.daily_pnl)) / self.daily_start_equity
        if daily_loss_pct >= self.max_daily_loss_pct:
            return RiskCheckResult(
                RiskAction.COOLDOWN,
                0.0,
                f"Daily loss limit exceeded: {daily_loss_pct:.2%} >= {self.max_daily_loss_pct:.2%}",
            )
        elif daily_loss_pct >= self.max_daily_loss_pct * 0.8:
            return RiskCheckResult(
                RiskAction.REDUCE_SIZE,
                0.5,
                f"Approaching daily loss limit: {daily_loss_pct:.2%}",
                warnings=["Reduce position sizes"],
            )
        return RiskCheckResult(RiskAction.ALLOW, 1.0, "Daily loss OK")

    def check_cooldown(self) -> RiskCheckResult:
        """Check if in cooldown period after a loss."""
        if self.last_loss_time is None:
            return RiskCheckResult(RiskAction.ALLOW, 1.0, "No cooldown")

        elapsed = (datetime.now() - self.last_loss_time).total_seconds() / 60
        if elapsed < self.cooldown_after_loss_min:
            remaining = self.cooldown_after_loss_min - elapsed
            return RiskCheckResult(
                RiskAction.COOLDOWN,
                0.0,
                f"Cooldown active: {remaining:.1f} min remaining",
            )
        return RiskCheckResult(RiskAction.ALLOW, 1.0, "Cooldown expired")

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_loss: float,
        equity: float,
        atr: Optional[float] = None,
    ) -> float:
        """Calculate position size based on risk per trade."""
        risk_amount = equity * self.risk_per_trade_pct
        sl_distance = abs(entry_price - stop_loss)

        if sl_distance <= 0:
            logger.warning(f"Invalid stop loss distance for {symbol}")
            return 0.0

        # Position size in contracts (assuming 1 contract = 1 unit of base currency)
        position_size = risk_amount / sl_distance

        # Cap at max position size
        max_size = self.max_position_size_usd / entry_price
        position_size = min(position_size, max_size)

        # Round to precision
        precision = self.config.get("execution", {}).get("size_precision", 4)
        position_size = round(position_size, precision)

        logger.info(
            f"Position sizing {symbol}: equity={equity:.2f}, risk={risk_amount:.2f}, "
            f"sl_dist={sl_distance:.2f}, size={position_size:.4f}"
        )
        return position_size

    def validate_new_position(
        self,
        symbol: str,
        side: str,
        size: float,
        entry_price: float,
        stop_loss: float,
        take_profit: Optional[float],
        current_positions: Dict[str, PositionRisk],
        equity: float,
    ) -> RiskCheckResult:
        """Comprehensive validation for new position."""
        warnings = []

        # Check cooldown
        cooldown_check = self.check_cooldown()
        if cooldown_check.action != RiskAction.ALLOW:
            return cooldown_check

        # Check daily loss limit
        daily_check = self.check_daily_loss_limit()
        if daily_check.action != RiskAction.ALLOW:
            return daily_check
        if daily_check.warnings:
            warnings.extend(daily_check.warnings)

        # Check max open positions
        open_count = sum(1 for p in current_positions.values() if abs(p.size) > 0)
        if open_count >= self.max_open_positions:
            return RiskCheckResult(
                RiskAction.REJECT,
                0.0,
                f"Max open positions reached: {open_count}/{self.max_open_positions}",
            )

        # Check total exposure
        new_exposure = size * entry_price
        current_exposure = sum(abs(p.size) * p.current_price for p in current_positions.values())
        total_exposure = current_exposure + new_exposure

        if total_exposure > self.max_total_exposure_usd:
            # Reduce size to fit
            allowed_exposure = self.max_total_exposure_usd - current_exposure
            if allowed_exposure <= 0:
                return RiskCheckResult(
                    RiskAction.REJECT,
                    0.0,
                    f"Total exposure limit exceeded: ${current_exposure:.0f}/{self.max_total_exposure_usd:.0f}",
                )
            adjusted_size = allowed_exposure / entry_price
            return RiskCheckResult(
                RiskAction.REDUCE_SIZE,
                adjusted_size,
                f"Reduced to fit exposure limit: ${total_exposure:.0f} -> ${self.max_total_exposure_usd:.0f}",
                warnings=["Position size reduced for exposure limit"],
            )

        # Check leverage
        position_value = size * entry_price
        margin_required = position_value / self.max_leverage
        available_margin = equity - sum(p.margin_used for p in current_positions.values())
        if margin_required > available_margin * 0.9:  # Keep 10% buffer
            return RiskCheckResult(
                RiskAction.REDUCE_SIZE,
                size * 0.5,
                f"Insufficient margin: required=${margin_required:.0f}, available=${available_margin:.0f}",
                warnings=["Margin constraint"],
            )

        # Validate stop loss distance
        sl_distance_pct = abs(entry_price - stop_loss) / entry_price
        if sl_distance_pct < 0.005:  # Less than 0.5%
            return RiskCheckResult(
                RiskAction.REJECT,
                0.0,
                f"Stop loss too tight: {sl_distance_pct:.2%}",
            )
        if sl_distance_pct > 0.10:  # More than 10%
            warnings.append(f"Wide stop loss: {sl_distance_pct:.2%}")

        # Validate risk:reward
        if take_profit and stop_loss:
            rr = abs(take_profit - entry_price) / abs(entry_price - stop_loss)
            if rr < 1.5:
                warnings.append(f"Low R:R ratio: {rr:.2f}")

        # Check for duplicate symbol positions
        if symbol in current_positions and abs(current_positions[symbol].size) > 0:
            existing = current_positions[symbol]
            if (side == "buy" and existing.size > 0) or (side == "sell" and existing.size < 0):
                return RiskCheckResult(
                    RiskAction.REJECT,
                    0.0,
                    f"Already have {side} position in {symbol}",
                )

        return RiskCheckResult(
            RiskAction.ALLOW,
            size,
            "Position validated",
            warnings=warnings,
        )

    def check_position_risk(self, position: PositionRisk) -> RiskCheckResult:
        """Check risk for existing position."""
        warnings = []

        # Check unrealized loss
        if position.unrealized_pnl_pct < -0.05:  # 5% unrealized loss
            warnings.append(f"Large unrealized loss: {position.unrealized_pnl_pct:.2%}")

        # Check proximity to liquidation
        if position.liquidation_price and position.current_price:
            if position.size > 0:  # Long
                dist_to_liq = (position.current_price - position.liquidation_price) / position.current_price
            else:  # Short
                dist_to_liq = (position.liquidation_price - position.current_price) / position.current_price

            if dist_to_liq < 0.10:  # Within 10% of liquidation
                return RiskCheckResult(
                    RiskAction.CLOSE_POSITION,
                    0.0,
                    f"Near liquidation: {dist_to_liq:.1%} away",
                )
            elif dist_to_liq < 0.20:
                warnings.append(f"Approaching liquidation: {dist_to_liq:.1%} away")

        # Check leverage
        if position.leverage > self.max_leverage * 0.8:
            warnings.append(f"High leverage: {position.leverage:.1f}x")

        return RiskCheckResult(RiskAction.ALLOW, position.size, "Position OK", warnings=warnings)

    def record_trade_result(self, symbol: str, pnl: float, pnl_pct: float, is_winner: bool):
        """Record trade result for statistics."""
        self.position_history.append({
            "symbol": symbol,
            "timestamp": datetime.now(),
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "winner": is_winner,
        })

        if not is_winner:
            self.consecutive_losses += 1
            self.last_loss_time = datetime.now()
        else:
            self.consecutive_losses = 0

        # Keep last 100 trades
        if len(self.position_history) > 100:
            self.position_history = self.position_history[-100:]

    def get_stats(self) -> Dict:
        """Get risk statistics."""
        if not self.position_history:
            return {}

        wins = [t for t in self.position_history if t["winner"]]
        losses = [t for t in self.position_history if not t["winner"]]

        return {
            "total_trades": len(self.position_history),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": len(wins) / len(self.position_history) if self.position_history else 0,
            "avg_win": np.mean([t["pnl_pct"] for t in wins]) if wins else 0,
            "avg_loss": np.mean([t["pnl_pct"] for t in losses]) if losses else 0,
            "profit_factor": (
                abs(np.sum([t["pnl"] for t in wins])) / abs(np.sum([t["pnl"] for t in losses]))
                if losses and np.sum([t["pnl"] for t in losses]) != 0 else float('inf')
            ),
            "consecutive_losses": self.consecutive_losses,
            "daily_pnl": self.daily_pnl,
            "daily_pnl_pct": self.daily_pnl / self.daily_start_equity if self.daily_start_equity > 0 else 0,
        }


class PositionManager:
    """Manages active positions with trailing stops and partial TP."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.position_config = config.get("position", {})
        self.risk_config = config.get("risk", {})

        self.partial_tp_levels = self.position_config.get("partial_tp_levels", [])
        self.trailing_stop = self.position_config.get("trailing_stop", {})

    def calculate_initial_stops(
        self,
        entry_price: float,
        side: str,
        atr: float,
    ) -> Tuple[float, float]:
        """Calculate initial stop loss and take profit."""
        sl_mult = self.risk_config.get("stop_loss_atr_mult", 2.0)
        rr = self.risk_config.get("take_profit_rr", 2.0)

        sl_distance = atr * sl_mult
        tp_distance = sl_distance * rr

        if side == "buy":
            stop_loss = entry_price - sl_distance
            take_profit = entry_price + tp_distance
        else:
            stop_loss = entry_price + sl_distance
            take_profit = entry_price - tp_distance

        return stop_loss, take_profit

    def update_trailing_stop(
        self,
        position: PositionRisk,
        current_price: float,
        atr: float,
    ) -> Optional[float]:
        """Update trailing stop if conditions met."""
        if not self.trailing_stop:
            return position.stop_loss

        activate_rr = self.trailing_stop.get("activate_at_rr", 1.5)
        trail_mult = self.trailing_stop.get("trail_atr_mult", 1.5)

        # Calculate current R multiple
        if position.size > 0:  # Long
            r_multiple = (current_price - position.entry_price) / (position.entry_price - position.stop_loss)
            if r_multiple >= activate_rr:
                new_sl = current_price - (atr * trail_mult)
                if new_sl > position.stop_loss:
                    return new_sl
        else:  # Short
            r_multiple = (position.entry_price - current_price) / (position.stop_loss - position.entry_price)
            if r_multiple >= activate_rr:
                new_sl = current_price + (atr * trail_mult)
                if new_sl < position.stop_loss:
                    return new_sl

        return position.stop_loss

    def check_partial_tp(
        self,
        position: PositionRisk,
        current_price: float,
    ) -> List[Dict]:
        """Check if any partial take profit levels hit."""
        hits = []

        if not self.partial_tp_levels:
            return hits

        entry = position.entry_price
        sl = position.stop_loss
        risk_per_contract = abs(entry - sl)

        for level in self.partial_tp_levels:
            rr_target = level.get("rr", 0)
            pct = level.get("pct", 0)

            if position.size > 0:  # Long
                tp_price = entry + (risk_per_contract * rr_target)
                if current_price >= tp_price:
                    hits.append({
                        "level": rr_target,
                        "pct": pct,
                        "price": tp_price,
                        "side": "sell",
                    })
            else:  # Short
                tp_price = entry - (risk_per_contract * rr_target)
                if current_price <= tp_price:
                    hits.append({
                        "level": rr_target,
                        "pct": pct,
                        "price": tp_price,
                        "side": "buy",
                    })

        return hits

    def should_close_position(
        self,
        position: PositionRisk,
        current_price: float,
    ) -> Tuple[bool, str]:
        """Check if position should be closed (SL/TP hit)."""
        if position.size > 0:  # Long
            if position.stop_loss and current_price <= position.stop_loss:
                return True, "STOP_LOSS"
            if position.take_profit and current_price >= position.take_profit:
                return True, "TAKE_PROFIT"
        else:  # Short
            if position.stop_loss and current_price >= position.stop_loss:
                return True, "STOP_LOSS"
            if position.take_profit and current_price <= position.take_profit:
                return True, "TAKE_PROFIT"
        return False, ""
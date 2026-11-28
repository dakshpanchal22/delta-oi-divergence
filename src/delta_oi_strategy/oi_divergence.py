"""
OI Divergence Detection and Signal Generation
Core logic for detecting price/OI divergences and generating trading signals.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class DivergenceType(Enum):
    BULLISH_REGULAR = "bullish_regular"      # Price lower low, OI higher low
    BEARISH_REGULAR = "bearish_regular"      # Price higher high, OI lower high
    BULLISH_HIDDEN = "bullish_hidden"        # Price higher low, OI lower low (trend continuation)
    BEARISH_HIDDEN = "bearish_hidden"        # Price lower high, OI higher high (trend continuation)


class SignalStrength(Enum):
    WEAK = 1
    MODERATE = 2
    STRONG = 3
    VERY_STRONG = 4


@dataclass
class DivergenceSignal:
    symbol: str
    divergence_type: DivergenceType
    strength: SignalStrength
    timestamp: int
    price_at_signal: float
    oi_at_signal: float

    # Divergence details
    price_pivot_idx: int
    oi_pivot_idx: int
    price_pivot_value: float
    oi_pivot_value: float
    prev_price_pivot_value: float
    prev_oi_pivot_value: float
    bars_between_pivots: int

    # Confirmation metrics
    rsi_at_signal: Optional[float] = None
    volume_ratio: Optional[float] = None
    oi_change_pct: float = 0.0
    price_change_pct: float = 0.0

    # Trade parameters
    suggested_entry: Optional[float] = None
    suggested_sl: Optional[float] = None
    suggested_tp: Optional[float] = None
    risk_reward: Optional[float] = None

    # Metadata
    timeframe: str = "5m"
    confirmed: bool = False
    notes: str = ""


@dataclass
class PivotPoint:
    index: int
    value: float
    timestamp: int
    is_high: bool  # True for high/pivot high, False for low/pivot low


class TechnicalIndicators:
    """Technical indicator calculations."""

    @staticmethod
    def rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
        """Calculate RSI."""
        deltas = np.diff(prices, prepend=prices[0])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = pd.Series(gains).rolling(window=period, min_periods=1).mean().values
        avg_loss = pd.Series(losses).rolling(window=period, min_periods=1).mean().values

        rs = avg_gain / np.where(avg_loss == 0, 1e-10, avg_loss)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """Calculate Average True Range."""
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]

        tr1 = high - low
        tr2 = np.abs(high - prev_close)
        tr3 = np.abs(low - prev_close)

        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        atr = pd.Series(tr).rolling(window=period, min_periods=1).mean().values
        return atr

    @staticmethod
    def ema(prices: np.ndarray, period: int) -> np.ndarray:
        """Calculate Exponential Moving Average."""
        return pd.Series(prices).ewm(span=period, adjust=False).mean().values

    @staticmethod
    def sma(prices: np.ndarray, period: int) -> np.ndarray:
        """Calculate Simple Moving Average."""
        return pd.Series(prices).rolling(window=period, min_periods=1).mean().values

    @staticmethod
    def volume_sma(volume: np.ndarray, period: int = 20) -> np.ndarray:
        """Calculate Volume SMA."""
        return pd.Series(volume).rolling(window=period, min_periods=1).mean().values


class PivotDetector:
    """Detect pivot highs and lows in price and OI series."""

    def __init__(self, left_bars: int = 3, right_bars: int = 3):
        self.left_bars = left_bars
        self.right_bars = right_bars

    def find_pivots(
        self, values: np.ndarray, timestamps: np.ndarray
    ) -> Tuple[List[PivotPoint], List[PivotPoint]]:
        """Find pivot highs and lows."""
        highs = []
        lows = []
        n = len(values)

        for i in range(self.left_bars, n - self.right_bars):
            # Check for pivot high
            is_high = True
            for j in range(i - self.left_bars, i + self.right_bars + 1):
                if j != i and values[j] >= values[i]:
                    is_high = False
                    break

            if is_high:
                highs.append(PivotPoint(i, values[i], timestamps[i], True))

            # Check for pivot low
            is_low = True
            for j in range(i - self.left_bars, i + self.right_bars + 1):
                if j != i and values[j] <= values[i]:
                    is_low = False
                    break

            if is_low:
                lows.append(PivotPoint(i, values[i], timestamps[i], False))

        return highs, lows


class OIDivergenceDetector:
    """Main class for detecting OI divergences."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.strategy_config = config.get("strategy", {})
        self.risk_config = config.get("risk", {})
        self.position_config = config.get("position", {})

        self.pivot_detector = PivotDetector(left_bars=3, right_bars=3)
        self.indicators = TechnicalIndicators()

        # Parameters
        self.oi_lookback = self.strategy_config.get("oi_lookback", 20)
        self.price_lookback = self.strategy_config.get("price_lookback", 20)
        self.min_divergence_bars = self.strategy_config.get("min_divergence_bars", 3)
        self.max_divergence_bars = self.strategy_config.get("max_divergence_bars", 50)
        self.oi_change_threshold = self.strategy_config.get("oi_change_threshold", 0.05)
        self.price_change_threshold = self.strategy_config.get("price_change_threshold", 0.01)
        self.rsi_period = self.strategy_config.get("rsi_period", 14)
        self.rsi_overbought = self.strategy_config.get("rsi_overbought", 70)
        self.rsi_oversold = self.strategy_config.get("rsi_oversold", 30)
        self.require_volume_confirmation = self.strategy_config.get("require_volume_confirmation", True)
        self.volume_spike_threshold = self.strategy_config.get("volume_spike_threshold", 1.5)
        self.require_rsi_confirmation = self.strategy_config.get("require_rsi_confirmation", True)
        self.trade_bullish = self.strategy_config.get("trade_bullish_divergence", True)
        self.trade_bearish = self.strategy_config.get("trade_bearish_divergence", True)
        self.trade_hidden = self.strategy_config.get("trade_hidden_divergence", False)

    def prepare_data(
        self,
        price_candles: List[Any],
        oi_candles: List[Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare aligned price and OI data arrays."""
        # Convert to DataFrames for easier alignment
        price_df = pd.DataFrame([
            {
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in price_candles
        ])

        oi_df = pd.DataFrame([
            {"timestamp": c.timestamp, "oi": c.oi}
            for c in oi_candles
        ])

        if price_df.empty or oi_df.empty:
            raise ValueError("Empty candle data")

        # Merge on timestamp
        merged = pd.merge(price_df, oi_df, on="timestamp", how="inner").sort_values("timestamp")

        if len(merged) < max(self.oi_lookback, self.price_lookback) + 10:
            raise ValueError(f"Insufficient data: {len(merged)} candles")

        return (
            merged["close"].values,
            merged["high"].values,
            merged["low"].values,
            merged["volume"].values,
            merged["oi"].values,
            merged["timestamp"].values,
        )

    def detect_divergences(
        self,
        symbol: str,
        price_candles: List[Any],
        oi_candles: List[Any],
        timeframe: str = "5m",
    ) -> List[DivergenceSignal]:
        """Main detection method - returns list of divergence signals."""
        try:
            close, high, low, volume, oi, timestamps = self.prepare_data(price_candles, oi_candles)
        except ValueError as e:
            logger.warning(f"{symbol} {timeframe}: {e}")
            return []

        signals = []

        # Calculate indicators
        rsi = self.indicators.rsi(close, self.rsi_period)
        atr = self.indicators.atr(high, low, close, 14)
        vol_sma = self.indicators.volume_sma(volume, 20)

        # Find pivots in price and OI
        price_highs, price_lows = self.pivot_detector.find_pivots(close, timestamps)
        oi_highs, oi_lows = self.pivot_detector.find_pivots(oi, timestamps)

        # Detect regular divergences
        if self.trade_bullish:
            bullish_signals = self._detect_bullish_divergence(
                symbol, close, oi, timestamps, rsi, volume, vol_sma, atr,
                price_lows, oi_lows, timeframe
            )
            signals.extend(bullish_signals)

        if self.trade_bearish:
            bearish_signals = self._detect_bearish_divergence(
                symbol, close, oi, timestamps, rsi, volume, vol_sma, atr,
                price_highs, oi_highs, timeframe
            )
            signals.extend(bearish_signals)

        # Detect hidden divergences (trend continuation)
        if self.trade_hidden:
            hidden_signals = self._detect_hidden_divergences(
                symbol, close, oi, timestamps, rsi, volume, vol_sma, atr,
                price_highs, price_lows, oi_highs, oi_lows, timeframe
            )
            signals.extend(hidden_signals)

        # Sort by timestamp (newest first)
        signals.sort(key=lambda s: s.timestamp, reverse=True)

        return signals

    def _detect_bullish_divergence(
        self,
        symbol: str,
        close: np.ndarray,
        oi: np.ndarray,
        timestamps: np.ndarray,
        rsi: np.ndarray,
        volume: np.ndarray,
        vol_sma: np.ndarray,
        atr: np.ndarray,
        price_lows: List[PivotPoint],
        oi_lows: List[PivotPoint],
        timeframe: str,
    ) -> List[DivergenceSignal]:
        """Detect bullish regular divergence: Price lower low, OI higher low."""
        signals = []

        # Need at least 2 price lows and 2 OI lows
        if len(price_lows) < 2 or len(oi_lows) < 2:
            return signals

        # Check recent pivots (within lookback)
        recent_price_lows = [p for p in price_lows if p.index >= len(close) - self.price_lookback]
        recent_oi_lows = [p for p in oi_lows if p.index >= len(oi) - self.oi_lookback]

        if len(recent_price_lows) < 2 or len(recent_oi_lows) < 2:
            return signals

        # Check all combinations of recent pivots (not just last 2)
        # We want the most recent price low to form the divergence
        for i in range(len(recent_price_lows) - 1):
            curr_price_low = recent_price_lows[-(i+1)]
            prev_price_low = recent_price_lows[-(i+2)]

            for j in range(len(recent_oi_lows) - 1):
                curr_oi_low = recent_oi_lows[-(j+1)]
                prev_oi_low = recent_oi_lows[-(j+2)]

                # Check time proximity - pivots should be roughly aligned
                bars_between = abs(curr_price_low.index - curr_oi_low.index)
                if bars_between > 10:  # Allow some misalignment
                    continue

                bars_between_pivots = curr_price_low.index - prev_price_low.index
                if not (self.min_divergence_bars <= bars_between_pivots <= self.max_divergence_bars):
                    continue

                # BULLISH DIVERGENCE CONDITIONS:
                # 1. Price makes lower low
                price_lower_low = curr_price_low.value < prev_price_low.value
                # 2. OI makes higher low
                oi_higher_low = curr_oi_low.value > prev_oi_low.value

                if not (price_lower_low and oi_higher_low):
                    continue

                # Calculate changes
                price_change_pct = (curr_price_low.value - prev_price_low.value) / prev_price_low.value
                oi_change_pct = (curr_oi_low.value - prev_oi_low.value) / prev_oi_low.value

                # Check minimum thresholds
                if abs(price_change_pct) < self.price_change_threshold:
                    continue
                if abs(oi_change_pct) < self.oi_change_threshold:
                    continue

                # Current index (signal candle)
                signal_idx = curr_price_low.index
                if signal_idx >= len(close):
                    continue

                # Confirmations
                confirmations = []
                rsi_at_signal = rsi[signal_idx] if signal_idx < len(rsi) else None
                volume_ratio = volume[signal_idx] / vol_sma[signal_idx] if signal_idx < len(vol_sma) and vol_sma[signal_idx] > 0 else None

                # RSI confirmation: oversold or rising from oversold
                rsi_confirmed = False
                if self.require_rsi_confirmation and rsi_at_signal is not None:
                    rsi_confirmed = rsi_at_signal < self.rsi_oversold or (
                        rsi_at_signal < 50 and signal_idx > 0 and rsi[signal_idx] > rsi[signal_idx - 1]
                    )
                    if rsi_confirmed:
                        confirmations.append("RSI")

                # Volume confirmation
                vol_confirmed = False
                if self.require_volume_confirmation and volume_ratio is not None:
                    vol_confirmed = volume_ratio >= self.volume_spike_threshold
                    if vol_confirmed:
                        confirmations.append("Volume")

                # Determine strength
                strength = self._calculate_strength(
                    price_change_pct, oi_change_pct, rsi_at_signal, volume_ratio, len(confirmations)
                )

                # Calculate trade parameters
                entry_price = close[signal_idx]
                atr_val = atr[signal_idx] if signal_idx < len(atr) else close[signal_idx] * 0.02
                sl_distance = atr_val * self.risk_config.get("stop_loss_atr_mult", 2.0)
                sl_price = entry_price - sl_distance
                tp_distance = sl_distance * self.risk_config.get("take_profit_rr", 2.0)
                tp_price = entry_price + tp_distance
                rr = tp_distance / sl_distance if sl_distance > 0 else 0

                signal = DivergenceSignal(
                    symbol=symbol,
                    divergence_type=DivergenceType.BULLISH_REGULAR,
                    strength=strength,
                    timestamp=int(timestamps[signal_idx]),
                    price_at_signal=entry_price,
                    oi_at_signal=oi[signal_idx] if signal_idx < len(oi) else 0,
                    price_pivot_idx=curr_price_low.index,
                    oi_pivot_idx=curr_oi_low.index,
                    price_pivot_value=curr_price_low.value,
                    oi_pivot_value=curr_oi_low.value,
                    prev_price_pivot_value=prev_price_low.value,
                    prev_oi_pivot_value=prev_oi_low.value,
                    bars_between_pivots=bars_between_pivots,
                    rsi_at_signal=rsi_at_signal,
                    volume_ratio=volume_ratio,
                    oi_change_pct=oi_change_pct,
                    price_change_pct=price_change_pct,
                    suggested_entry=entry_price,
                    suggested_sl=sl_price,
                    suggested_tp=tp_price,
                    risk_reward=rr,
                    timeframe=timeframe,
                    confirmed=len(confirmations) >= 1,  # At least one confirmation
                    notes=f"Confirmations: {', '.join(confirmations) if confirmations else 'None'}",
                )

                signals.append(signal)
                logger.info(f"Bullish divergence detected: {symbol} @ {entry_price:.2f}, strength={strength.name}")

        return signals


    def _detect_bearish_divergence(
        self,
        symbol: str,
        close: np.ndarray,
        oi: np.ndarray,
        timestamps: np.ndarray,
        rsi: np.ndarray,
        volume: np.ndarray,
        vol_sma: np.ndarray,
        atr: np.ndarray,
        price_highs: List[PivotPoint],
        oi_highs: List[PivotPoint],
        timeframe: str,
    ) -> List[DivergenceSignal]:
        """Detect bearish regular divergence: Price higher high, OI lower high."""
        signals = []

        if len(price_highs) < 2 or len(oi_highs) < 2:
            return signals

        recent_price_highs = [p for p in price_highs if p.index >= len(close) - self.price_lookback]
        recent_oi_highs = [p for p in oi_highs if p.index >= len(oi) - self.oi_lookback]

        if len(recent_price_highs) < 2 or len(recent_oi_highs) < 2:
            return signals

        # Check all combinations of recent pivots
        for i in range(len(recent_price_highs) - 1):
            curr_price_high = recent_price_highs[-(i+1)]
            prev_price_high = recent_price_highs[-(i+2)]

            for j in range(len(recent_oi_highs) - 1):
                curr_oi_high = recent_oi_highs[-(j+1)]
                prev_oi_high = recent_oi_highs[-(j+2)]

                bars_between = abs(curr_price_high.index - curr_oi_high.index)
                if bars_between > 10:
                    continue

                bars_between_pivots = curr_price_high.index - prev_price_high.index
                if not (self.min_divergence_bars <= bars_between_pivots <= self.max_divergence_bars):
                    continue

                # BEARISH DIVERGENCE CONDITIONS:
                # 1. Price makes higher high
                price_higher_high = curr_price_high.value > prev_price_high.value
                # 2. OI makes lower high
                oi_lower_high = curr_oi_high.value < prev_oi_high.value

                if not (price_higher_high and oi_lower_high):
                    continue

                price_change_pct = (curr_price_high.value - prev_price_high.value) / prev_price_high.value
                oi_change_pct = (curr_oi_high.value - prev_oi_high.value) / prev_oi_high.value

                if abs(price_change_pct) < self.price_change_threshold:
                    continue
                if abs(oi_change_pct) < self.oi_change_threshold:
                    continue

                signal_idx = curr_price_high.index
                if signal_idx >= len(close):
                    continue

                # Confirmations
                confirmations = []
                rsi_at_signal = rsi[signal_idx] if signal_idx < len(rsi) else None
                volume_ratio = volume[signal_idx] / vol_sma[signal_idx] if signal_idx < len(vol_sma) and vol_sma[signal_idx] > 0 else None

                rsi_confirmed = False
                if self.require_rsi_confirmation and rsi_at_signal is not None:
                    rsi_confirmed = rsi_at_signal > self.rsi_overbought or (
                        rsi_at_signal > 50 and signal_idx > 0 and rsi[signal_idx] < rsi[signal_idx - 1]
                    )
                    if rsi_confirmed:
                        confirmations.append("RSI")

                vol_confirmed = False
                if self.require_volume_confirmation and volume_ratio is not None:
                    vol_confirmed = volume_ratio >= self.volume_spike_threshold
                    if vol_confirmed:
                        confirmations.append("Volume")

                strength = self._calculate_strength(
                    price_change_pct, oi_change_pct, rsi_at_signal, volume_ratio, len(confirmations)
                )

                entry_price = close[signal_idx]
                atr_val = atr[signal_idx] if signal_idx < len(atr) else close[signal_idx] * 0.02
                sl_distance = atr_val * self.risk_config.get("stop_loss_atr_mult", 2.0)
                sl_price = entry_price + sl_distance
                tp_distance = sl_distance * self.risk_config.get("take_profit_rr", 2.0)
                tp_price = entry_price - tp_distance
                rr = tp_distance / sl_distance if sl_distance > 0 else 0

                signal = DivergenceSignal(
                    symbol=symbol,
                    divergence_type=DivergenceType.BEARISH_REGULAR,
                    strength=strength,
                    timestamp=int(timestamps[signal_idx]),
                    price_at_signal=entry_price,
                    oi_at_signal=oi[signal_idx] if signal_idx < len(oi) else 0,
                    price_pivot_idx=curr_price_high.index,
                    oi_pivot_idx=curr_oi_high.index,
                    price_pivot_value=curr_price_high.value,
                    oi_pivot_value=curr_oi_high.value,
                    prev_price_pivot_value=prev_price_high.value,
                    prev_oi_pivot_value=prev_oi_high.value,
                    bars_between_pivots=bars_between_pivots,
                    rsi_at_signal=rsi_at_signal,
                    volume_ratio=volume_ratio,
                    oi_change_pct=oi_change_pct,
                    price_change_pct=price_change_pct,
                    suggested_entry=entry_price,
                    suggested_sl=sl_price,
                    suggested_tp=tp_price,
                    risk_reward=rr,
                    timeframe=timeframe,
                    confirmed=len(confirmations) >= 1,
                    notes=f"Confirmations: {', '.join(confirmations) if confirmations else 'None'}",
                )

                signals.append(signal)
                logger.info(f"Bearish divergence detected: {symbol} @ {entry_price:.2f}, strength={strength.name}")

        return signals

    def _detect_hidden_divergences(
        self,
        symbol: str,
        close: np.ndarray,
        oi: np.ndarray,
        timestamps: np.ndarray,
        rsi: np.ndarray,
        volume: np.ndarray,
        vol_sma: np.ndarray,
        atr: np.ndarray,
        price_highs: List[PivotPoint],
        price_lows: List[PivotPoint],
        oi_highs: List[PivotPoint],
        oi_lows: List[PivotPoint],
        timeframe: str,
    ) -> List[DivergenceSignal]:
        """Detect hidden divergences (trend continuation patterns)."""
        signals = []
        # Hidden bullish: Price higher low, OI lower low (in uptrend)
        # Hidden bearish: Price lower high, OI higher high (in downtrend)
        # Implementation similar to regular but with opposite OI relationship
        # Omitted for brevity - can be added if needed
        return signals

    def _calculate_strength(
        self,
        price_change_pct: float,
        oi_change_pct: float,
        rsi: Optional[float],
        volume_ratio: Optional[float],
        num_confirmations: int,
    ) -> SignalStrength:
        """Calculate signal strength based on multiple factors."""
        score = 0

        # Magnitude of divergence
        div_magnitude = abs(price_change_pct) + abs(oi_change_pct)
        if div_magnitude > 0.15:
            score += 3
        elif div_magnitude > 0.10:
            score += 2
        elif div_magnitude > 0.05:
            score += 1

        # RSI extremity
        if rsi is not None:
            if rsi < 20 or rsi > 80:
                score += 2
            elif rsi < 30 or rsi > 70:
                score += 1

        # Volume spike
        if volume_ratio is not None:
            if volume_ratio > 3.0:
                score += 2
            elif volume_ratio > 2.0:
                score += 1
            elif volume_ratio > 1.5:
                score += 0.5

        # Confirmations
        score += num_confirmations * 0.5

        if score >= 6:
            return SignalStrength.VERY_STRONG
        elif score >= 4:
            return SignalStrength.STRONG
        elif score >= 2:
            return SignalStrength.MODERATE
        return SignalStrength.WEAK


def create_detector(config: Dict[str, Any]) -> OIDivergenceDetector:
    """Factory function to create detector from config."""
    return OIDivergenceDetector(config)
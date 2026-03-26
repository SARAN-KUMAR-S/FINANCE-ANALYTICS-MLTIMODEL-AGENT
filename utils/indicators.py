"""
utils/indicators.py — Technical indicator calculations
Uses the 'ta' library (pip install ta) with numpy fallbacks.
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()

def _std(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).std()


class TechnicalIndicators:
    """Computes all technical indicators for the Technical Agent."""

    def __init__(self, config: dict = None):
        self.config = config or {
            "rsi_period": 14,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "bb_period": 20,
            "bb_std": 2,
            "ma_short": 20,
            "ma_mid": 50,
            "ma_long": 200,
            "volume_ma": 20,
            "atr_period": 14,
            "stoch_k": 14,
            "stoch_d": 3,
        }

    def compute_all(self, df: pd.DataFrame) -> dict:
        """
        Compute all indicators and return a flat dictionary
        of current values plus signals.
        """
        if df is None or len(df) < 20:
            return {"error": "Insufficient data"}

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        results = {}

        # ── Moving Averages ────────────────────────────────────
        results["ma20"] = self._safe_last(_sma(close, 20))
        results["ma50"] = self._safe_last(_sma(close, 50))
        results["ma200"] = self._safe_last(_sma(close, min(200, len(df))))
        results["ema9"] = self._safe_last(_ema(close, 9))
        results["ema21"] = self._safe_last(_ema(close, 21))

        # MA Crossover signals
        ma50 = _sma(close, 50)
        ma200 = _sma(close, min(200, len(df)))
        results["golden_cross"] = (
            ma50.iloc[-1] > ma200.iloc[-1] and
            ma50.iloc[-2] <= ma200.iloc[-2]
        ) if len(df) >= 3 else False
        results["death_cross"] = (
            ma50.iloc[-1] < ma200.iloc[-1] and
            ma50.iloc[-2] >= ma200.iloc[-2]
        ) if len(df) >= 3 else False
        results["above_ma200"] = close.iloc[-1] > ma200.iloc[-1]
        results["above_ma50"] = close.iloc[-1] > ma50.iloc[-1]
        results["above_ma20"] = close.iloc[-1] > _sma(close, 20).iloc[-1]

        # ── RSI ────────────────────────────────────────────────
        results["rsi"] = self._compute_rsi(close, self.config["rsi_period"])
        results["rsi_signal"] = self._rsi_signal(results["rsi"])

        # ── MACD ───────────────────────────────────────────────
        macd_data = self._compute_macd(
            close,
            self.config["macd_fast"],
            self.config["macd_slow"],
            self.config["macd_signal"]
        )
        results.update(macd_data)

        # ── Bollinger Bands ────────────────────────────────────
        bb_data = self._compute_bollinger(close, self.config["bb_period"], self.config["bb_std"])
        results.update(bb_data)

        # ── ATR (Volatility) ───────────────────────────────────
        results["atr"] = self._compute_atr(high, low, close, self.config["atr_period"])
        results["atr_pct"] = (results["atr"] / close.iloc[-1] * 100) if close.iloc[-1] > 0 else 0
        results["volatility_level"] = (
            "HIGH" if results["atr_pct"] > 3 else
            "MEDIUM" if results["atr_pct"] > 1.5 else "LOW"
        )

        # ── Stochastic Oscillator ──────────────────────────────
        stoch = self._compute_stochastic(high, low, close, self.config["stoch_k"], self.config["stoch_d"])
        results.update(stoch)

        # ── Volume ─────────────────────────────────────────────
        vol_ma = _sma(volume, self.config["volume_ma"])
        results["vol_ma20"] = self._safe_last(vol_ma)
        results["vol_ratio"] = (volume.iloc[-1] / vol_ma.iloc[-1]) if vol_ma.iloc[-1] > 0 else 1.0
        results["high_volume"] = results["vol_ratio"] > 1.5

        # ── OBV (On-Balance Volume) ────────────────────────────
        results["obv_trend"] = self._compute_obv_trend(close, volume)

        # ── Support & Resistance ───────────────────────────────
        sr = self._compute_support_resistance(df)
        results.update(sr)

        # ── Price Action ───────────────────────────────────────
        results["current_price"] = float(close.iloc[-1])
        results["price_change_1d"] = float((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100) if len(df) >= 2 else 0
        results["price_change_5d"] = float((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100) if len(df) >= 5 else 0
        results["price_change_20d"] = float((close.iloc[-1] - close.iloc[-20]) / close.iloc[-20] * 100) if len(df) >= 20 else 0

        # ── 52W High/Low ───────────────────────────────────────
        year_data = df["Close"].iloc[-min(252, len(df)):]
        results["52w_high"] = float(year_data.max())
        results["52w_low"] = float(year_data.min())
        results["from_52w_high_pct"] = (close.iloc[-1] - results["52w_high"]) / results["52w_high"] * 100
        results["from_52w_low_pct"] = (close.iloc[-1] - results["52w_low"]) / results["52w_low"] * 100

        return results

    def _safe_last(self, series: pd.Series) -> Optional[float]:
        try:
            val = series.iloc[-1]
            return None if pd.isna(val) else round(float(val), 4)
        except Exception:
            return None

    def _compute_rsi(self, close: pd.Series, period: int) -> Optional[float]:
        try:
            delta = close.diff()
            gain = delta.where(delta > 0, 0.0)
            loss = -delta.where(delta < 0, 0.0)
            avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
            avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            return round(float(rsi.iloc[-1]), 2)
        except Exception as e:
            logger.warning(f"RSI computation failed: {e}")
            return None

    def _rsi_signal(self, rsi: Optional[float]) -> str:
        if rsi is None:
            return "UNKNOWN"
        if rsi >= 80:
            return "EXTREMELY_OVERBOUGHT"
        if rsi >= 70:
            return "OVERBOUGHT"
        if rsi >= 60:
            return "BULLISH_MOMENTUM"
        if rsi >= 40:
            return "NEUTRAL"
        if rsi >= 30:
            return "BEARISH_MOMENTUM"
        if rsi >= 20:
            return "OVERSOLD"
        return "EXTREMELY_OVERSOLD"

    def _compute_macd(self, close: pd.Series, fast: int, slow: int, signal: int) -> dict:
        try:
            ema_fast = _ema(close, fast)
            ema_slow = _ema(close, slow)
            macd_line = ema_fast - ema_slow
            signal_line = _ema(macd_line, signal)
            histogram = macd_line - signal_line

            current_hist = float(histogram.iloc[-1])
            prev_hist = float(histogram.iloc[-2]) if len(histogram) > 1 else 0

            # Crossover detection
            macd_crossover = (
                macd_line.iloc[-1] > signal_line.iloc[-1] and
                macd_line.iloc[-2] <= signal_line.iloc[-2]
            ) if len(macd_line) > 1 else False

            macd_crossunder = (
                macd_line.iloc[-1] < signal_line.iloc[-1] and
                macd_line.iloc[-2] >= signal_line.iloc[-2]
            ) if len(macd_line) > 1 else False

            return {
                "macd": round(float(macd_line.iloc[-1]), 4),
                "macd_signal": round(float(signal_line.iloc[-1]), 4),
                "macd_histogram": round(current_hist, 4),
                "macd_bullish": float(macd_line.iloc[-1]) > float(signal_line.iloc[-1]),
                "macd_crossover_up": macd_crossover,
                "macd_crossover_down": macd_crossunder,
                "macd_divergence": "BULLISH" if current_hist > prev_hist else "BEARISH",
            }
        except Exception as e:
            logger.warning(f"MACD computation failed: {e}")
            return {}

    def _compute_bollinger(self, close: pd.Series, period: int, num_std: float) -> dict:
        try:
            middle = _sma(close, period)
            std = _std(close, period)
            upper = middle + (num_std * std)
            lower = middle - (num_std * std)
            current = float(close.iloc[-1])

            bandwidth = (float(upper.iloc[-1]) - float(lower.iloc[-1])) / float(middle.iloc[-1]) * 100

            position = "ABOVE_UPPER" if current > upper.iloc[-1] else (
                "BELOW_LOWER" if current < lower.iloc[-1] else "INSIDE"
            )

            # %B indicator
            band_range = upper.iloc[-1] - lower.iloc[-1]
            pct_b = (current - lower.iloc[-1]) / band_range if band_range != 0 else 0.5

            return {
                "bb_upper": round(float(upper.iloc[-1]), 4),
                "bb_middle": round(float(middle.iloc[-1]), 4),
                "bb_lower": round(float(lower.iloc[-1]), 4),
                "bb_bandwidth": round(bandwidth, 2),
                "bb_position": position,
                "bb_pct_b": round(float(pct_b), 3),
                "bb_squeeze": bandwidth < 5.0,  # Low volatility squeeze
            }
        except Exception as e:
            logger.warning(f"Bollinger computation failed: {e}")
            return {}

    def _compute_atr(self, high, low, close, period: int) -> float:
        try:
            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            atr = tr.ewm(com=period - 1, min_periods=period).mean()
            return round(float(atr.iloc[-1]), 4)
        except Exception:
            return 0.0

    def _compute_stochastic(self, high, low, close, k_period, d_period) -> dict:
        try:
            lowest_low = low.rolling(k_period).min()
            highest_high = high.rolling(k_period).max()
            stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)
            stoch_d = _sma(stoch_k, d_period)

            return {
                "stoch_k": round(float(stoch_k.iloc[-1]), 2),
                "stoch_d": round(float(stoch_d.iloc[-1]), 2),
                "stoch_overbought": float(stoch_k.iloc[-1]) > 80,
                "stoch_oversold": float(stoch_k.iloc[-1]) < 20,
            }
        except Exception:
            return {"stoch_k": None, "stoch_d": None}

    def _compute_obv_trend(self, close, volume) -> str:
        try:
            obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
            obv_ma = _sma(obv, 10)
            trend = "BULLISH" if obv.iloc[-1] > obv_ma.iloc[-1] else "BEARISH"
            return trend
        except Exception:
            return "NEUTRAL"

    def _compute_support_resistance(self, df: pd.DataFrame) -> dict:
        """Identify key S/R levels using recent swing highs/lows."""
        try:
            close = df["Close"]
            high = df["High"]
            low = df["Low"]

            # Use last 60 days
            lookback = df.iloc[-60:]
            current = float(close.iloc[-1])

            # Resistance: recent pivot highs above current price
            pivot_highs = []
            for i in range(2, len(lookback) - 2):
                h = float(lookback["High"].iloc[i])
                if (h > lookback["High"].iloc[i-1] and h > lookback["High"].iloc[i-2] and
                    h > lookback["High"].iloc[i+1] and h > lookback["High"].iloc[i+2]):
                    pivot_highs.append(h)

            # Support: recent pivot lows below current price
            pivot_lows = []
            for i in range(2, len(lookback) - 2):
                l = float(lookback["Low"].iloc[i])
                if (l < lookback["Low"].iloc[i-1] and l < lookback["Low"].iloc[i-2] and
                    l < lookback["Low"].iloc[i+1] and l < lookback["Low"].iloc[i+2]):
                    pivot_lows.append(l)

            # Nearest resistance above current price
            resistances = sorted([h for h in pivot_highs if h > current])
            nearest_resistance = resistances[0] if resistances else float(high.max())

            # Nearest support below current price
            supports = sorted([l for l in pivot_lows if l < current], reverse=True)
            nearest_support = supports[0] if supports else float(low.min())

            # Risk/reward ratio
            risk = current - nearest_support
            reward = nearest_resistance - current
            rr_ratio = reward / risk if risk > 0 else 0

            return {
                "nearest_resistance": round(nearest_resistance, 4),
                "nearest_support": round(nearest_support, 4),
                "dist_to_resistance_pct": round((nearest_resistance - current) / current * 100, 2),
                "dist_to_support_pct": round((current - nearest_support) / current * 100, 2),
                "risk_reward_ratio": round(rr_ratio, 2),
            }
        except Exception as e:
            logger.warning(f"S/R computation failed: {e}")
            return {}

    def detect_chart_patterns(self, df: pd.DataFrame) -> list:
        """Detect common chart patterns (simplified)."""
        patterns = []
        if len(df) < 20:
            return patterns

        close = df["Close"]
        high = df["High"]
        low = df["Low"]

        # Higher Highs & Higher Lows = Uptrend
        recent = close.iloc[-10:]
        if recent.iloc[-1] > recent.iloc[0] and recent.max() == recent.iloc[-1]:
            patterns.append("Uptrend (Higher Highs)")

        # Lower Highs & Lower Lows = Downtrend
        if recent.iloc[-1] < recent.iloc[0] and recent.min() == recent.iloc[-1]:
            patterns.append("Downtrend (Lower Lows)")

        # Doji / Indecision candle (last candle)
        last_open = float(df["Open"].iloc[-1])
        last_close = float(close.iloc[-1])
        last_high = float(high.iloc[-1])
        last_low = float(low.iloc[-1])
        body = abs(last_close - last_open)
        wick_range = last_high - last_low
        if wick_range > 0 and body / wick_range < 0.1:
            patterns.append("Doji Candle (Indecision)")

        # Hammer pattern
        upper_wick = last_high - max(last_open, last_close)
        lower_wick = min(last_open, last_close) - last_low
        if lower_wick > 2 * body and upper_wick < body:
            patterns.append("Hammer (Potential Reversal)")

        # Breakout above recent high
        prev_high = float(high.iloc[-20:-1].max())
        if last_close > prev_high:
            patterns.append(f"Breakout above 20-day high ({prev_high:.2f})")

        # Breakdown below recent low
        prev_low = float(low.iloc[-20:-1].min())
        if last_close < prev_low:
            patterns.append(f"Breakdown below 20-day low ({prev_low:.2f})")

        return patterns

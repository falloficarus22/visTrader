"""
Advanced order block features for enhanced trading signals.

Implements:
- Fair Value Gaps (FVG) / Imbalance detection
- Liquidity sweep detection
- Order block refinement (wick vs body zones)
- Premium/Discount zone analysis
- Multi-timeframe confluence scoring
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple, Dict
import pandas as pd
import numpy as np
from loguru import logger


class FVGType(Enum):
    """Fair Value Gap type."""
    BULLISH = "bullish"  # Gap up - expect price to return and fill
    BEARISH = "bearish"  # Gap down - expect price to return and fill


class LiquidityType(Enum):
    """Type of liquidity."""
    BUY_SIDE = "buy_side"   # Stops above highs (shorts' stop losses)
    SELL_SIDE = "sell_side"  # Stops below lows (longs' stop losses)


@dataclass
class FairValueGap:
    """Represents a Fair Value Gap (imbalance zone)."""
    fvg_type: FVGType
    index: int
    timestamp: pd.Timestamp
    
    # Gap zone boundaries
    high: float  # Upper boundary of gap
    low: float   # Lower boundary of gap
    
    # Gap metrics
    gap_size: float
    gap_pct: float  # Gap as % of price
    
    # Status
    filled: bool = False
    partially_filled: bool = False
    fill_pct: float = 0.0
    
    @property
    def midpoint(self) -> float:
        return (self.high + self.low) / 2


@dataclass
class LiquiditySweep:
    """Represents a liquidity sweep event."""
    liquidity_type: LiquidityType
    index: int
    timestamp: pd.Timestamp
    
    # The swing that was swept
    swept_level: float
    sweep_price: float  # How far price went beyond
    
    # Reversal metrics
    reversal_candles: int  # How many candles until reversal
    reversal_strength: float  # % move after sweep


@dataclass 
class RefinedOrderBlock:
    """Order block with refined entry zones."""
    # Original zone (full candle range)
    full_high: float
    full_low: float
    
    # Refined zone (body-based for tighter entries)
    body_high: float
    body_low: float
    
    # Extreme zone (wick extreme for aggressive entries)
    extreme_high: float
    extreme_low: float
    
    # Recommended entry based on analysis
    recommended_entry: float
    entry_type: str  # "conservative", "moderate", "aggressive"


class AdvancedFeatures:
    """
    Advanced order block analysis features.
    
    These features provide additional confluence for higher
    probability trade setups.
    """
    
    def __init__(self, atr_period: int = 14):
        self.atr_period = atr_period
    
    def detect_fair_value_gaps(
        self,
        df: pd.DataFrame,
        min_gap_atr_mult: float = 0.3,
    ) -> List[FairValueGap]:
        """
        Detect Fair Value Gaps (imbalances) in price action.
        
        FVG occurs when:
        - Bullish: Current candle low > previous candle high (gap up)
        - Bearish: Current candle high < previous candle low (gap down)
        
        Args:
            df: OHLCV DataFrame
            min_gap_atr_mult: Minimum gap size as ATR multiple
            
        Returns:
            List of FairValueGap objects
        """
        fvgs = []
        atr = self._calculate_atr(df)
        
        for i in range(2, len(df)):
            prev_candle = df.iloc[i - 2]
            curr_candle = df.iloc[i]
            
            atr_value = atr.iloc[i] if not pd.isna(atr.iloc[i]) else 0
            min_gap = atr_value * min_gap_atr_mult
            
            # Bullish FVG: Gap up (candle i low > candle i-2 high)
            if curr_candle["low"] > prev_candle["high"]:
                gap_size = curr_candle["low"] - prev_candle["high"]
                if gap_size >= min_gap:
                    fvgs.append(FairValueGap(
                        fvg_type=FVGType.BULLISH,
                        index=i,
                        timestamp=df.index[i],
                        high=curr_candle["low"],
                        low=prev_candle["high"],
                        gap_size=gap_size,
                        gap_pct=(gap_size / curr_candle["close"]) * 100,
                    ))
            
            # Bearish FVG: Gap down (candle i high < candle i-2 low)
            elif curr_candle["high"] < prev_candle["low"]:
                gap_size = prev_candle["low"] - curr_candle["high"]
                if gap_size >= min_gap:
                    fvgs.append(FairValueGap(
                        fvg_type=FVGType.BEARISH,
                        index=i,
                        timestamp=df.index[i],
                        high=prev_candle["low"],
                        low=curr_candle["high"],
                        gap_size=gap_size,
                        gap_pct=(gap_size / curr_candle["close"]) * 100,
                    ))
        
        # Update fill status
        fvgs = self._update_fvg_fill_status(df, fvgs)
        
        logger.debug(f"Detected {len(fvgs)} Fair Value Gaps")
        return fvgs
    
    def _update_fvg_fill_status(
        self,
        df: pd.DataFrame,
        fvgs: List[FairValueGap],
    ) -> List[FairValueGap]:
        """Update FVG fill status based on subsequent price action."""
        for fvg in fvgs:
            future_data = df.iloc[fvg.index + 1:]
            
            for _, row in future_data.iterrows():
                if fvg.fvg_type == FVGType.BULLISH:
                    # Price needs to come down into gap
                    if row["low"] <= fvg.high:
                        penetration = min(row["low"], fvg.high) - fvg.low
                        fvg.fill_pct = max(0, penetration / fvg.gap_size * 100)
                        fvg.partially_filled = True
                        if row["low"] <= fvg.low:
                            fvg.filled = True
                            break
                else:
                    # Price needs to come up into gap
                    if row["high"] >= fvg.low:
                        penetration = fvg.high - max(row["high"], fvg.low)
                        fvg.fill_pct = max(0, penetration / fvg.gap_size * 100)
                        fvg.partially_filled = True
                        if row["high"] >= fvg.high:
                            fvg.filled = True
                            break
        
        return fvgs
    
    def detect_liquidity_sweeps(
        self,
        df: pd.DataFrame,
        swing_lookback: int = 5,
        min_reversal_candles: int = 3,
    ) -> List[LiquiditySweep]:
        """
        Detect liquidity sweep events (stop hunts).
        
        A sweep occurs when price breaks a swing high/low but then
        reverses, indicating stops were taken out.
        
        Args:
            df: OHLCV DataFrame
            swing_lookback: Candles to look back for swing points
            min_reversal_candles: Min candles to confirm reversal
            
        Returns:
            List of LiquiditySweep objects
        """
        sweeps = []
        
        # Find swing highs and lows
        for i in range(swing_lookback, len(df) - min_reversal_candles):
            # Check for swing high
            window_highs = df["high"].iloc[i - swing_lookback:i].values
            current_high = df["high"].iloc[i]
            
            if current_high > window_highs.max():
                # Potential buy-side liquidity sweep
                # Check if price reversed after
                future = df.iloc[i + 1:i + 1 + min_reversal_candles]
                if len(future) >= min_reversal_candles:
                    if all(future["close"] < current_high):
                        reversal_low = future["low"].min()
                        sweeps.append(LiquiditySweep(
                            liquidity_type=LiquidityType.BUY_SIDE,
                            index=i,
                            timestamp=df.index[i],
                            swept_level=window_highs.max(),
                            sweep_price=current_high,
                            reversal_candles=min_reversal_candles,
                            reversal_strength=((current_high - reversal_low) / current_high) * 100,
                        ))
            
            # Check for swing low
            window_lows = df["low"].iloc[i - swing_lookback:i].values
            current_low = df["low"].iloc[i]
            
            if current_low < window_lows.min():
                # Potential sell-side liquidity sweep
                future = df.iloc[i + 1:i + 1 + min_reversal_candles]
                if len(future) >= min_reversal_candles:
                    if all(future["close"] > current_low):
                        reversal_high = future["high"].max()
                        sweeps.append(LiquiditySweep(
                            liquidity_type=LiquidityType.SELL_SIDE,
                            index=i,
                            timestamp=df.index[i],
                            swept_level=window_lows.min(),
                            sweep_price=current_low,
                            reversal_candles=min_reversal_candles,
                            reversal_strength=((reversal_high - current_low) / current_low) * 100,
                        ))
        
        logger.debug(f"Detected {len(sweeps)} liquidity sweeps")
        return sweeps
    
    def refine_order_block_zone(
        self,
        ob_open: float,
        ob_high: float,
        ob_low: float,
        ob_close: float,
        is_bullish: bool,
    ) -> RefinedOrderBlock:
        """
        Refine order block entry zone for tighter entries.
        
        Provides three entry options:
        - Conservative: Full candle range (safest)
        - Moderate: Body of candle (balanced)
        - Aggressive: Wick extreme (tightest stop)
        
        Args:
            ob_*: Order block candle OHLC values
            is_bullish: True for bullish OB (demand zone)
            
        Returns:
            RefinedOrderBlock with different zone options
        """
        body_high = max(ob_open, ob_close)
        body_low = min(ob_open, ob_close)
        
        if is_bullish:
            # For bullish OB, we want to buy low
            recommended = body_low  # Entry at body low
            extreme = ob_low  # Aggressive at wick low
        else:
            # For bearish OB, we want to sell high
            recommended = body_high  # Entry at body high
            extreme = ob_high  # Aggressive at wick high
        
        return RefinedOrderBlock(
            full_high=ob_high,
            full_low=ob_low,
            body_high=body_high,
            body_low=body_low,
            extreme_high=ob_high,
            extreme_low=ob_low,
            recommended_entry=recommended,
            entry_type="moderate",
        )
    
    def calculate_premium_discount_zones(
        self,
        df: pd.DataFrame,
        lookback: int = 50,
    ) -> Dict[str, float]:
        """
        Calculate premium and discount zones based on recent range.
        
        - Premium zone: Upper 50% of range (sell zone)
        - Discount zone: Lower 50% of range (buy zone)
        - Equilibrium: 50% level
        
        Args:
            df: OHLCV DataFrame
            lookback: Candles to consider for range
            
        Returns:
            Dictionary with zone levels
        """
        recent = df.iloc[-lookback:]
        range_high = recent["high"].max()
        range_low = recent["low"].min()
        range_size = range_high - range_low
        
        equilibrium = range_low + (range_size * 0.5)
        
        return {
            "range_high": range_high,
            "range_low": range_low,
            "equilibrium": equilibrium,
            "premium_zone": equilibrium,  # Above this = premium
            "discount_zone": equilibrium,  # Below this = discount
            "deep_discount": range_low + (range_size * 0.25),
            "deep_premium": range_low + (range_size * 0.75),
            "optimal_long_entry": range_low + (range_size * 0.3),
            "optimal_short_entry": range_low + (range_size * 0.7),
        }
    
    def calculate_confluence_score(
        self,
        ob_price: float,
        fvgs: List[FairValueGap],
        sweeps: List[LiquiditySweep],
        zones: Dict[str, float],
        is_bullish: bool,
        max_distance_pct: float = 1.0,
    ) -> float:
        """
        Calculate confluence score for an order block.
        
        Higher scores indicate more factors aligning:
        - FVG overlap
        - Near liquidity sweep
        - In premium/discount zone
        - Recent structure break
        
        Args:
            ob_price: Order block price level
            fvgs: List of Fair Value Gaps
            sweeps: List of liquidity sweeps
            zones: Premium/Discount zone levels
            is_bullish: Order block direction
            max_distance_pct: Max distance for confluence
            
        Returns:
            Confluence score (0-100)
        """
        score = 0.0
        
        # Base score for having an OB
        score += 20.0
        
        # FVG confluence (+20 if OB overlaps with unfilled FVG)
        for fvg in fvgs:
            if not fvg.filled:
                if fvg.low <= ob_price <= fvg.high:
                    if (is_bullish and fvg.fvg_type == FVGType.BULLISH) or \
                       (not is_bullish and fvg.fvg_type == FVGType.BEARISH):
                        score += 20.0
                        break
        
        # Liquidity sweep confluence (+15 if near recent sweep)
        for sweep in sweeps[-10:]:  # Recent sweeps
            distance_pct = abs(ob_price - sweep.swept_level) / ob_price * 100
            if distance_pct <= max_distance_pct:
                if (is_bullish and sweep.liquidity_type == LiquidityType.SELL_SIDE) or \
                   (not is_bullish and sweep.liquidity_type == LiquidityType.BUY_SIDE):
                    score += 15.0
                    break
        
        # Premium/Discount zone alignment (+20)
        if is_bullish:
            if ob_price <= zones.get("discount_zone", float("inf")):
                score += 15.0
            if ob_price <= zones.get("deep_discount", float("inf")):
                score += 5.0  # Bonus for deep discount
        else:
            if ob_price >= zones.get("premium_zone", 0):
                score += 15.0
            if ob_price >= zones.get("deep_premium", 0):
                score += 5.0  # Bonus for deep premium
        
        # Cap at 100
        return min(score, 100.0)
    
    def _calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Average True Range."""
        high, low, close = df["high"], df["low"], df["close"]
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=self.atr_period).mean()
    
    def annotate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all advanced features to DataFrame.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            DataFrame with added feature columns
        """
        result = df.copy()
        
        # Detect all features
        fvgs = self.detect_fair_value_gaps(df)
        sweeps = self.detect_liquidity_sweeps(df)
        zones = self.calculate_premium_discount_zones(df)
        
        # Add FVG markers
        result["fvg_bullish"] = False
        result["fvg_bearish"] = False
        for fvg in fvgs:
            if fvg.fvg_type == FVGType.BULLISH:
                result.loc[result.index[fvg.index], "fvg_bullish"] = True
            else:
                result.loc[result.index[fvg.index], "fvg_bearish"] = True
        
        # Add sweep markers
        result["sweep_buy_side"] = False
        result["sweep_sell_side"] = False
        for sweep in sweeps:
            if sweep.liquidity_type == LiquidityType.BUY_SIDE:
                result.loc[result.index[sweep.index], "sweep_buy_side"] = True
            else:
                result.loc[result.index[sweep.index], "sweep_sell_side"] = True
        
        # Add zone classification
        result["in_premium"] = result["close"] > zones["premium_zone"]
        result["in_discount"] = result["close"] < zones["discount_zone"]
        
        return result


if __name__ == "__main__":
    # Test advanced features
    import numpy as np
    
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=200, freq="15min")
    
    base = 40000
    prices = [base]
    for i in range(199):
        change = np.random.randn() * 50 + (20 if i % 30 < 15 else -20)
        prices.append(prices[-1] + change)
    prices = np.array(prices)
    
    df = pd.DataFrame({
        "open": prices,
        "high": prices + np.random.uniform(20, 100, 200),
        "low": prices - np.random.uniform(20, 100, 200),
        "close": prices + np.random.uniform(-40, 40, 200),
        "volume": np.random.uniform(100, 1000, 200),
    }, index=dates)
    
    features = AdvancedFeatures()
    
    fvgs = features.detect_fair_value_gaps(df)
    print(f"Fair Value Gaps: {len(fvgs)}")
    for fvg in fvgs[:3]:
        print(f"  {fvg.fvg_type.value}: {fvg.low:.0f}-{fvg.high:.0f} (filled: {fvg.filled})")
    
    sweeps = features.detect_liquidity_sweeps(df)
    print(f"\nLiquidity Sweeps: {len(sweeps)}")
    for sweep in sweeps[:3]:
        print(f"  {sweep.liquidity_type.value}: swept {sweep.swept_level:.0f}")
    
    zones = features.calculate_premium_discount_zones(df)
    print(f"\nZones:")
    for k, v in zones.items():
        print(f"  {k}: {v:.0f}")

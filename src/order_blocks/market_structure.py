"""
Market structure analysis for order block detection.

Implements swing high/low detection, Break of Structure (BOS),
and Change of Character (CHoCH) identification.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger


class Trend(Enum):
    """Market trend direction."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    RANGING = "ranging"


class StructureBreak(Enum):
    """Type of structure break."""
    BOS_BULLISH = "bos_bullish"  # Break of Structure - continuation
    BOS_BEARISH = "bos_bearish"
    CHOCH_BULLISH = "choch_bullish"  # Change of Character - reversal
    CHOCH_BEARISH = "choch_bearish"


@dataclass
class SwingPoint:
    """Represents a swing high or low point."""
    index: int
    timestamp: pd.Timestamp
    price: float
    is_high: bool  # True for swing high, False for swing low
    confirmed: bool = True


@dataclass
class StructureEvent:
    """Represents a structure break event (BOS or CHoCH)."""
    break_type: StructureBreak
    index: int
    timestamp: pd.Timestamp
    break_price: float
    previous_swing: SwingPoint


class MarketStructure:
    """
    Analyzes market structure including swing points and structure breaks.
    
    The market structure is the foundation for order block detection,
    as order blocks form at key swing points before structure breaks.
    """
    
    def __init__(
        self,
        swing_lookback: int = 5,
        bos_lookback: int = 10,
        min_swing_atr_mult: float = 0.5,
    ):
        """
        Initialize market structure analyzer.
        
        Args:
            swing_lookback: Number of candles on each side to confirm swing point
            bos_lookback: Number of candles to look back for structure breaks
            min_swing_atr_mult: Minimum ATR multiplier for swing significance
        """
        self.swing_lookback = swing_lookback
        self.bos_lookback = bos_lookback
        self.min_swing_atr_mult = min_swing_atr_mult
    
    def detect_swing_highs(self, df: pd.DataFrame) -> List[SwingPoint]:
        """
        Detect swing high points in price data.
        
        A swing high is a high that is higher than the highs 
        of the surrounding candles.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            List of SwingPoint objects for swing highs
        """
        swing_highs = []
        highs = df["high"].values
        
        for i in range(self.swing_lookback, len(df) - self.swing_lookback):
            # Get surrounding highs
            left_highs = highs[i - self.swing_lookback:i]
            right_highs = highs[i + 1:i + self.swing_lookback + 1]
            current_high = highs[i]
            
            # Check if current is highest
            if current_high > left_highs.max() and current_high > right_highs.max():
                swing_highs.append(SwingPoint(
                    index=i,
                    timestamp=df.index[i],
                    price=current_high,
                    is_high=True,
                ))
        
        return swing_highs
    
    def detect_swing_lows(self, df: pd.DataFrame) -> List[SwingPoint]:
        """
        Detect swing low points in price data.
        
        A swing low is a low that is lower than the lows
        of the surrounding candles.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            List of SwingPoint objects for swing lows
        """
        swing_lows = []
        lows = df["low"].values
        
        for i in range(self.swing_lookback, len(df) - self.swing_lookback):
            # Get surrounding lows
            left_lows = lows[i - self.swing_lookback:i]
            right_lows = lows[i + 1:i + self.swing_lookback + 1]
            current_low = lows[i]
            
            # Check if current is lowest
            if current_low < left_lows.min() and current_low < right_lows.min():
                swing_lows.append(SwingPoint(
                    index=i,
                    timestamp=df.index[i],
                    price=current_low,
                    is_high=False,
                ))
        
        return swing_lows
    
    def get_all_swing_points(self, df: pd.DataFrame) -> List[SwingPoint]:
        """
        Get all swing points (highs and lows) sorted by index.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            List of all swing points sorted chronologically
        """
        highs = self.detect_swing_highs(df)
        lows = self.detect_swing_lows(df)
        
        all_swings = highs + lows
        all_swings.sort(key=lambda x: x.index)
        
        return all_swings
    
    def detect_structure_breaks(
        self,
        df: pd.DataFrame,
        swing_points: Optional[List[SwingPoint]] = None,
    ) -> List[StructureEvent]:
        """
        Detect Break of Structure (BOS) and Change of Character (CHoCH) events.
        
        BOS: Price breaks a swing in the direction of the trend (continuation)
        CHoCH: Price breaks a swing against the trend (reversal)
        
        Args:
            df: DataFrame with OHLCV data
            swing_points: Pre-computed swing points (optional)
            
        Returns:
            List of StructureEvent objects
        """
        if swing_points is None:
            swing_points = self.get_all_swing_points(df)
        
        if len(swing_points) < 2:
            return []
        
        structure_events = []
        current_trend = Trend.RANGING
        
        # Track the most recent significant swing points
        last_high: Optional[SwingPoint] = None
        last_low: Optional[SwingPoint] = None
        
        for i, swing in enumerate(swing_points):
            if swing.is_high:
                # Check for break of previous high
                if last_high is not None and swing.price > last_high.price:
                    # Bullish structure - check if this is BOS or CHoCH
                    if current_trend == Trend.BULLISH:
                        break_type = StructureBreak.BOS_BULLISH
                    else:
                        break_type = StructureBreak.CHOCH_BULLISH
                        current_trend = Trend.BULLISH
                    
                    structure_events.append(StructureEvent(
                        break_type=break_type,
                        index=swing.index,
                        timestamp=swing.timestamp,
                        break_price=swing.price,
                        previous_swing=last_high,
                    ))
                
                last_high = swing
            else:
                # Check for break of previous low
                if last_low is not None and swing.price < last_low.price:
                    # Bearish structure
                    if current_trend == Trend.BEARISH:
                        break_type = StructureBreak.BOS_BEARISH
                    else:
                        break_type = StructureBreak.CHOCH_BEARISH
                        current_trend = Trend.BEARISH
                    
                    structure_events.append(StructureEvent(
                        break_type=break_type,
                        index=swing.index,
                        timestamp=swing.timestamp,
                        break_price=swing.price,
                        previous_swing=last_low,
                    ))
                
                last_low = swing
        
        return structure_events
    
    def get_current_trend(self, df: pd.DataFrame) -> Trend:
        """
        Determine the current market trend based on structure.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Current market Trend
        """
        structure_events = self.detect_structure_breaks(df)
        
        if not structure_events:
            return Trend.RANGING
        
        # Get the most recent structure break
        last_event = structure_events[-1]
        
        if last_event.break_type in [StructureBreak.BOS_BULLISH, StructureBreak.CHOCH_BULLISH]:
            return Trend.BULLISH
        elif last_event.break_type in [StructureBreak.BOS_BEARISH, StructureBreak.CHOCH_BEARISH]:
            return Trend.BEARISH
        
        return Trend.RANGING
    
    def calculate_atr(
        self,
        df: pd.DataFrame,
        period: int = 14,
    ) -> pd.Series:
        """
        Calculate Average True Range (ATR).
        
        Args:
            df: DataFrame with OHLCV data
            period: ATR period
            
        Returns:
            Series with ATR values
        """
        high = df["high"]
        low = df["low"]
        close = df["close"]
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    def filter_significant_swings(
        self,
        df: pd.DataFrame,
        swing_points: List[SwingPoint],
        min_atr_mult: Optional[float] = None,
    ) -> List[SwingPoint]:
        """
        Filter swing points to keep only significant ones.
        
        Significant swings have sufficient distance from previous swings
        based on ATR.
        
        Args:
            df: DataFrame with OHLCV data
            swing_points: List of swing points to filter
            min_atr_mult: Minimum ATR multiplier for significance
            
        Returns:
            Filtered list of significant swing points
        """
        if not swing_points:
            return []
        
        min_atr_mult = min_atr_mult or self.min_swing_atr_mult
        atr = self.calculate_atr(df)
        
        significant_swings = []
        last_significant: Optional[SwingPoint] = None
        
        for swing in swing_points:
            if last_significant is None:
                significant_swings.append(swing)
                last_significant = swing
                continue
            
            # Get ATR at swing point
            atr_value = atr.iloc[swing.index]
            min_distance = atr_value * min_atr_mult
            
            # Check distance from last significant swing
            distance = abs(swing.price - last_significant.price)
            
            if distance >= min_distance:
                significant_swings.append(swing)
                last_significant = swing
        
        return significant_swings
    
    def annotate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add market structure annotations to DataFrame.
        
        Adds columns for swing highs, swing lows, structure breaks,
        and current trend.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added structure columns
        """
        result_df = df.copy()
        
        # Initialize columns
        result_df["swing_high"] = False
        result_df["swing_low"] = False
        result_df["structure_break"] = None
        result_df["trend"] = None
        
        # Detect swing points
        highs = self.detect_swing_highs(df)
        lows = self.detect_swing_lows(df)
        
        for swing in highs:
            result_df.loc[result_df.index[swing.index], "swing_high"] = True
        
        for swing in lows:
            result_df.loc[result_df.index[swing.index], "swing_low"] = True
        
        # Detect structure breaks
        all_swings = self.get_all_swing_points(df)
        structure_events = self.detect_structure_breaks(df, all_swings)
        
        current_trend = Trend.RANGING
        trend_start_idx = 0
        
        for event in structure_events:
            result_df.loc[result_df.index[event.index], "structure_break"] = event.break_type.value
            
            # Update trend
            if event.break_type in [StructureBreak.CHOCH_BULLISH, StructureBreak.BOS_BULLISH]:
                new_trend = Trend.BULLISH
            else:
                new_trend = Trend.BEARISH
            
            if new_trend != current_trend:
                result_df.loc[result_df.index[trend_start_idx]:result_df.index[event.index], "trend"] = current_trend.value
                current_trend = new_trend
                trend_start_idx = event.index
        
        # Fill remaining trend
        result_df.loc[result_df.index[trend_start_idx]:, "trend"] = current_trend.value
        
        return result_df


if __name__ == "__main__":
    # Test market structure detection
    import numpy as np
    
    # Create sample data with trending behavior
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=200, freq="15min")
    
    # Simulate trending price with swings
    base_price = 40000
    trend = np.linspace(0, 2000, 200)  # Uptrend
    noise = np.random.randn(200) * 100
    swings = np.sin(np.linspace(0, 8*np.pi, 200)) * 300  # Oscillation
    
    prices = base_price + trend + noise + swings
    
    df = pd.DataFrame({
        "open": prices,
        "high": prices + np.random.uniform(50, 150, 200),
        "low": prices - np.random.uniform(50, 150, 200),
        "close": prices + np.random.uniform(-50, 50, 200),
        "volume": np.random.uniform(100, 1000, 200),
    }, index=dates)
    
    # Analyze market structure
    ms = MarketStructure(swing_lookback=5)
    
    swing_highs = ms.detect_swing_highs(df)
    swing_lows = ms.detect_swing_lows(df)
    
    print(f"Found {len(swing_highs)} swing highs")
    print(f"Found {len(swing_lows)} swing lows")
    
    structure_events = ms.detect_structure_breaks(df)
    print(f"\nFound {len(structure_events)} structure breaks:")
    for event in structure_events[:5]:
        print(f"  {event.break_type.value} at {event.timestamp} (price: {event.break_price:.0f})")
    
    # Annotate DataFrame
    annotated = ms.annotate_dataframe(df)
    print(f"\nTrend distribution:")
    print(annotated["trend"].value_counts())

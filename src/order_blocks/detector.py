"""
Order Block detection algorithm.

Implements ICT (Inner Circle Trader) style order block identification
with volume analysis and validity filtering.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger

from .market_structure import MarketStructure, SwingPoint, StructureEvent, StructureBreak, Trend
from ..config import config


class OrderBlockType(Enum):
    """Type of order block."""
    BULLISH = "bullish"  # Demand zone - expect price to go up
    BEARISH = "bearish"  # Supply zone - expect price to go down


class OrderBlockStatus(Enum):
    """Current status of an order block."""
    ACTIVE = "active"  # Still valid, not yet tested
    TESTED = "tested"  # Price has returned to the zone
    BROKEN = "broken"  # Price has invalidated the zone
    FILLED = "filled"  # Trade was taken and completed


@dataclass
class OrderBlock:
    """Represents an order block zone."""
    ob_type: OrderBlockType
    status: OrderBlockStatus
    
    # Formation details
    formation_index: int
    formation_timestamp: pd.Timestamp
    
    # Price zone (the order block rectangle)
    zone_high: float
    zone_low: float
    
    # The candle that forms the order block
    ob_open: float
    ob_high: float
    ob_low: float
    ob_close: float
    ob_volume: float
    
    # Associated structure break
    structure_break: Optional[StructureEvent] = None
    
    # Trading details (filled after test)
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    
    # Metrics
    volume_ratio: float = 1.0  # vs average volume
    move_pct: float = 0.0  # % move after OB formation
    
    @property
    def zone_size(self) -> float:
        """Get the size of the order block zone."""
        return self.zone_high - self.zone_low
    
    @property
    def zone_midpoint(self) -> float:
        """Get the midpoint of the order block zone."""
        return (self.zone_high + self.zone_low) / 2
    
    def is_bullish(self) -> bool:
        """Check if this is a bullish order block."""
        return self.ob_type == OrderBlockType.BULLISH
    
    def is_valid_entry(self, current_price: float) -> bool:
        """Check if current price is in valid entry zone."""
        if self.status != OrderBlockStatus.ACTIVE:
            return False
        return self.zone_low <= current_price <= self.zone_high


class OrderBlockDetector:
    """
    Detects order blocks based on market structure and price action.
    
    Order Block Detection Logic:
    - Bullish OB: Last down candle before a significant upward move (BOS)
    - Bearish OB: Last up candle before a significant downward move (BOS)
    
    Features:
    - Volume-based filtering
    - ATR-based move significance
    - Structure break confirmation
    - Zone refinement options
    """
    
    def __init__(
        self,
        min_move_pct: Optional[float] = None,
        atr_multiplier: Optional[float] = None,
        atr_period: int = 14,
        volume_threshold: Optional[float] = None,
        swing_lookback: Optional[int] = None,
    ):
        """
        Initialize order block detector.
        
        Args:
            min_move_pct: Minimum % move for OB validity
            atr_multiplier: ATR multiplier for dynamic threshold
            atr_period: Period for ATR calculation
            volume_threshold: Minimum volume ratio for OB candle
            swing_lookback: Lookback period for swing point detection
        """
        self.min_move_pct = min_move_pct or config.order_blocks.min_move_pct
        self.atr_multiplier = atr_multiplier or config.order_blocks.atr_multiplier
        self.atr_period = atr_period
        self.volume_threshold = volume_threshold or config.order_blocks.volume_threshold
        self.swing_lookback = swing_lookback or config.order_blocks.swing_lookback
        
        # Market structure analyzer
        self.market_structure = MarketStructure(
            swing_lookback=self.swing_lookback,
        )
    
    def _calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Calculate ATR for the DataFrame."""
        return self.market_structure.calculate_atr(df, self.atr_period)
    
    def _calculate_volume_ratio(
        self,
        df: pd.DataFrame,
        index: int,
        lookback: int = 20,
    ) -> float:
        """
        Calculate volume ratio compared to recent average.
        
        Args:
            df: DataFrame with volume data
            index: Index of the candle to analyze
            lookback: Period for average volume calculation
            
        Returns:
            Volume ratio (1.0 = average)
        """
        start_idx = max(0, index - lookback)
        avg_volume = df["volume"].iloc[start_idx:index].mean()
        
        if avg_volume == 0:
            return 1.0
        
        return df["volume"].iloc[index] / avg_volume
    
    def _is_down_candle(self, row: pd.Series) -> bool:
        """Check if the candle is a down candle (bearish body)."""
        return row["close"] < row["open"]
    
    def _is_up_candle(self, row: pd.Series) -> bool:
        """Check if the candle is an up candle (bullish body)."""
        return row["close"] > row["open"]
    
    def _find_last_opposing_candle(
        self,
        df: pd.DataFrame,
        structure_break_idx: int,
        structure_type: StructureBreak,
        lookback: int = 20,
    ) -> Optional[int]:
        """
        Find the last opposing candle before a structure break.
        
        For bullish BOS: Find last down candle
        For bearish BOS: Find last up candle
        
        Args:
            df: DataFrame with OHLCV data
            structure_break_idx: Index of the structure break
            structure_type: Type of structure break
            lookback: How many candles back to search
            
        Returns:
            Index of the opposing candle or None
        """
        is_bullish_break = structure_type in [
            StructureBreak.BOS_BULLISH,
            StructureBreak.CHOCH_BULLISH,
        ]
        
        start_idx = max(0, structure_break_idx - lookback)
        
        for i in range(structure_break_idx - 1, start_idx - 1, -1):
            row = df.iloc[i]
            
            if is_bullish_break and self._is_down_candle(row):
                return i
            elif not is_bullish_break and self._is_up_candle(row):
                return i
        
        return None
    
    def _calculate_subsequent_move(
        self,
        df: pd.DataFrame,
        ob_index: int,
        ob_type: OrderBlockType,
        candles_forward: int = 10,
    ) -> float:
        """
        Calculate the % move after order block formation.
        
        Args:
            df: DataFrame with OHLCV data
            ob_index: Index of the order block candle
            ob_type: Type of order block
            candles_forward: How many candles to look ahead
            
        Returns:
            Percentage move (positive for favorable, negative for adverse)
        """
        end_idx = min(len(df), ob_index + candles_forward)
        future_data = df.iloc[ob_index + 1:end_idx]
        
        if future_data.empty:
            return 0.0
        
        ob_close = df.iloc[ob_index]["close"]
        
        if ob_type == OrderBlockType.BULLISH:
            # For bullish OB, we want price to go up
            max_price = future_data["high"].max()
            return ((max_price - ob_close) / ob_close) * 100
        else:
            # For bearish OB, we want price to go down
            min_price = future_data["low"].min()
            return ((ob_close - min_price) / ob_close) * 100
    
    def detect_order_blocks(
        self,
        df: pd.DataFrame,
        include_untested: bool = True,
    ) -> List[OrderBlock]:
        """
        Detect all order blocks in the dataset.
        
        Args:
            df: DataFrame with OHLCV data
            include_untested: Include OBs that haven't been tested yet
            
        Returns:
            List of OrderBlock objects
        """
        if len(df) < self.swing_lookback * 2:
            logger.warning("Insufficient data for order block detection")
            return []
        
        order_blocks = []
        atr = self._calculate_atr(df)
        
        # Get structure breaks
        swing_points = self.market_structure.get_all_swing_points(df)
        structure_events = self.market_structure.detect_structure_breaks(df, swing_points)
        
        logger.debug(f"Analyzing {len(structure_events)} structure breaks")
        
        for event in structure_events:
            # Find the order block candle
            ob_idx = self._find_last_opposing_candle(
                df=df,
                structure_break_idx=event.index,
                structure_type=event.break_type,
            )
            
            if ob_idx is None:
                continue
            
            ob_row = df.iloc[ob_idx]
            
            # Determine OB type
            if event.break_type in [StructureBreak.BOS_BULLISH, StructureBreak.CHOCH_BULLISH]:
                ob_type = OrderBlockType.BULLISH
            else:
                ob_type = OrderBlockType.BEARISH
            
            # Calculate metrics
            volume_ratio = self._calculate_volume_ratio(df, ob_idx)
            move_pct = self._calculate_subsequent_move(df, ob_idx, ob_type)
            
            # Apply filters
            atr_value = atr.iloc[ob_idx]
            min_move = max(self.min_move_pct, (atr_value / ob_row["close"]) * 100 * self.atr_multiplier)
            
            if move_pct < min_move:
                logger.debug(f"OB at {ob_idx} rejected: move {move_pct:.2f}% < min {min_move:.2f}%")
                continue
            
            if volume_ratio < self.volume_threshold:
                logger.debug(f"OB at {ob_idx} rejected: volume ratio {volume_ratio:.2f} < {self.volume_threshold}")
                continue
            
            # Create order block
            order_block = OrderBlock(
                ob_type=ob_type,
                status=OrderBlockStatus.ACTIVE,
                formation_index=ob_idx,
                formation_timestamp=df.index[ob_idx],
                zone_high=ob_row["high"],
                zone_low=ob_row["low"],
                ob_open=ob_row["open"],
                ob_high=ob_row["high"],
                ob_low=ob_row["low"],
                ob_close=ob_row["close"],
                ob_volume=ob_row["volume"],
                structure_break=event,
                volume_ratio=volume_ratio,
                move_pct=move_pct,
            )
            
            order_blocks.append(order_block)
        
        logger.info(f"Detected {len(order_blocks)} order blocks")
        return order_blocks
    
    def update_order_block_status(
        self,
        order_blocks: List[OrderBlock],
        df: pd.DataFrame,
        stop_loss_buffer: Optional[float] = None,
    ) -> List[OrderBlock]:
        """
        Update the status of order blocks based on price action.
        
        Args:
            order_blocks: List of order blocks to update
            df: Current DataFrame with OHLCV data
            stop_loss_buffer: Extra buffer beyond OB for stop loss
            
        Returns:
            Updated list of order blocks
        """
        stop_loss_buffer = stop_loss_buffer or config.backtest.stop_loss_buffer
        
        for ob in order_blocks:
            if ob.status != OrderBlockStatus.ACTIVE:
                continue
            
            # Get price action after OB formation
            future_data = df.iloc[ob.formation_index + 1:]
            
            if future_data.empty:
                continue
            
            for idx, row in future_data.iterrows():
                # Check if price tested the zone
                if ob.is_bullish():
                    # Bullish OB: price should come down to test
                    if row["low"] <= ob.zone_high:
                        if row["low"] < ob.zone_low * (1 - stop_loss_buffer):
                            # Price broke below OB - invalidated
                            ob.status = OrderBlockStatus.BROKEN
                        else:
                            # Valid test
                            ob.status = OrderBlockStatus.TESTED
                            ob.entry_price = ob.zone_midpoint
                            ob.stop_loss = ob.zone_low * (1 - stop_loss_buffer)
                            ob.take_profit = ob.entry_price + (ob.entry_price - ob.stop_loss) * config.backtest.risk_reward_ratio
                        break
                else:
                    # Bearish OB: price should come up to test
                    if row["high"] >= ob.zone_low:
                        if row["high"] > ob.zone_high * (1 + stop_loss_buffer):
                            # Price broke above OB - invalidated
                            ob.status = OrderBlockStatus.BROKEN
                        else:
                            # Valid test
                            ob.status = OrderBlockStatus.TESTED
                            ob.entry_price = ob.zone_midpoint
                            ob.stop_loss = ob.zone_high * (1 + stop_loss_buffer)
                            ob.take_profit = ob.entry_price - (ob.stop_loss - ob.entry_price) * config.backtest.risk_reward_ratio
                        break
        
        return order_blocks
    
    def get_active_order_blocks(
        self,
        df: pd.DataFrame,
        max_age_candles: int = 100,
    ) -> List[OrderBlock]:
        """
        Get currently active (untested) order blocks.
        
        Args:
            df: DataFrame with OHLCV data
            max_age_candles: Maximum age of OB in candles
            
        Returns:
            List of active order blocks
        """
        all_obs = self.detect_order_blocks(df)
        all_obs = self.update_order_block_status(all_obs, df)
        
        # Filter to active and recent
        current_idx = len(df) - 1
        active_obs = [
            ob for ob in all_obs
            if ob.status == OrderBlockStatus.ACTIVE
            and (current_idx - ob.formation_index) <= max_age_candles
        ]
        
        return active_obs
    
    def annotate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add order block annotations to DataFrame.
        
        Adds columns for OB formation, zones, and status.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added OB columns
        """
        result_df = df.copy()
        
        # Initialize columns
        result_df["ob_bullish"] = False
        result_df["ob_bearish"] = False
        result_df["ob_zone_high"] = np.nan
        result_df["ob_zone_low"] = np.nan
        
        # Detect order blocks
        order_blocks = self.detect_order_blocks(df)
        
        for ob in order_blocks:
            idx = result_df.index[ob.formation_index]
            
            if ob.is_bullish():
                result_df.loc[idx, "ob_bullish"] = True
            else:
                result_df.loc[idx, "ob_bearish"] = True
            
            result_df.loc[idx, "ob_zone_high"] = ob.zone_high
            result_df.loc[idx, "ob_zone_low"] = ob.zone_low
        
        # Add market structure annotations
        result_df = self.market_structure.annotate_dataframe(result_df)
        
        return result_df


if __name__ == "__main__":
    # Test order block detection
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=300, freq="15min")
    
    # Simulate price with order block formation patterns
    base_price = 40000
    prices = [base_price]
    
    for i in range(1, 300):
        # Create some trending moves with pullbacks
        if i % 50 < 10:
            # Consolidation
            change = np.random.randn() * 20
        elif i % 50 < 30:
            # Trend up
            change = np.random.randn() * 30 + 50
        else:
            # Pullback
            change = np.random.randn() * 30 - 20
        
        prices.append(prices[-1] + change)
    
    prices = np.array(prices)
    
    df = pd.DataFrame({
        "open": prices,
        "high": prices + np.random.uniform(20, 80, 300),
        "low": prices - np.random.uniform(20, 80, 300),
        "close": prices + np.random.uniform(-30, 30, 300),
        "volume": np.random.uniform(100, 1000, 300),
    }, index=dates)
    
    # Detect order blocks
    detector = OrderBlockDetector(
        min_move_pct=0.5,
        atr_multiplier=1.5,
        volume_threshold=0.8,
    )
    
    order_blocks = detector.detect_order_blocks(df)
    
    print(f"\nFound {len(order_blocks)} order blocks:")
    for ob in order_blocks[:5]:
        print(f"  {ob.ob_type.value} at {ob.formation_timestamp}")
        print(f"    Zone: {ob.zone_low:.0f} - {ob.zone_high:.0f}")
        print(f"    Move: {ob.move_pct:.2f}%, Volume ratio: {ob.volume_ratio:.2f}")
    
    # Update status
    order_blocks = detector.update_order_block_status(order_blocks, df)
    
    status_counts = {}
    for ob in order_blocks:
        status_counts[ob.status.value] = status_counts.get(ob.status.value, 0) + 1
    
    print(f"\nOrder Block Status Distribution:")
    for status, count in status_counts.items():
        print(f"  {status}: {count}")

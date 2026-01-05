"""
Multi-Timeframe (MTF) analysis for order block confluence.

Higher timeframe order blocks provide stronger support/resistance.
This module aggregates signals across timeframes for higher probability setups.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import pandas as pd
from loguru import logger

from .detector import OrderBlockDetector, OrderBlock, OrderBlockType
from .advanced_features import AdvancedFeatures
from ..data.storage import DataStorage


@dataclass
class MTFOrderBlock:
    """Order block with multi-timeframe context."""
    order_block: OrderBlock
    timeframe: str
    
    # MTF confluence
    htf_alignment: bool  # Aligned with higher timeframe bias
    htf_ob_nearby: bool  # Near a higher TF order block
    confluence_score: float  # Overall MTF score
    
    # Timeframe weight (higher = more significant)
    tf_weight: float


@dataclass
class MTFAnalysis:
    """Complete multi-timeframe analysis result."""
    primary_timeframe: str
    bias: str  # "bullish", "bearish", "neutral"
    
    # Order blocks by timeframe
    order_blocks: Dict[str, List[OrderBlock]]
    
    # Confluence zones (where multiple TF OBs overlap)
    confluence_zones: List[Tuple[float, float, int]]  # (low, high, num_overlaps)
    
    # Overall scores
    bullish_score: float
    bearish_score: float


class MultiTimeframeAnalyzer:
    """
    Analyzes order blocks across multiple timeframes.
    
    Concept:
    - Higher timeframe (HTF) OBs act as stronger levels
    - LTF OBs within HTF OBs have higher probability
    - Confluence of multiple TF OBs = highest probability
    """
    
    # Timeframe hierarchy and weights
    TIMEFRAME_WEIGHTS = {
        "1m": 0.1,
        "5m": 0.2,
        "15m": 0.4,
        "1h": 0.6,
        "4h": 0.8,
        "1d": 1.0,
        "1w": 1.2,
    }
    
    def __init__(
        self,
        primary_timeframe: str = "15m",
        higher_timeframes: List[str] = None,
    ):
        """
        Initialize MTF analyzer.
        
        Args:
            primary_timeframe: Main trading timeframe
            higher_timeframes: List of HTFs to consider
        """
        self.primary_tf = primary_timeframe
        self.higher_tfs = higher_timeframes or ["1h", "4h"]
        
        self.detector = OrderBlockDetector()
        self.storage = DataStorage()
    
    def resample_to_timeframe(
        self,
        df: pd.DataFrame,
        target_tf: str,
    ) -> pd.DataFrame:
        """
        Resample OHLCV data to a higher timeframe.
        
        Args:
            df: Source DataFrame (lower timeframe)
            target_tf: Target timeframe string
            
        Returns:
            Resampled DataFrame
        """
        # Map timeframe string to pandas offset
        tf_map = {
            "1m": "1T",
            "5m": "5T",
            "15m": "15T",
            "1h": "1H",
            "4h": "4H",
            "1d": "1D",
            "1w": "1W",
        }
        
        offset = tf_map.get(target_tf, "1H")
        
        resampled = df.resample(offset).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()
        
        return resampled
    
    def analyze_timeframe(
        self,
        df: pd.DataFrame,
        timeframe: str,
    ) -> List[OrderBlock]:
        """
        Detect order blocks for a specific timeframe.
        
        Args:
            df: OHLCV DataFrame (at target timeframe)
            timeframe: Timeframe string for labeling
            
        Returns:
            List of detected order blocks
        """
        order_blocks = self.detector.detect_order_blocks(df)
        return order_blocks
    
    def analyze_mtf(
        self,
        df: pd.DataFrame,
        pair: str = "BTC/USDT",
    ) -> MTFAnalysis:
        """
        Perform full multi-timeframe analysis.
        
        Args:
            df: Primary timeframe OHLCV data
            pair: Trading pair (for loading HTF data)
            
        Returns:
            Complete MTFAnalysis
        """
        all_order_blocks: Dict[str, List[OrderBlock]] = {}
        
        # Analyze primary timeframe
        primary_obs = self.analyze_timeframe(df, self.primary_tf)
        all_order_blocks[self.primary_tf] = primary_obs
        logger.info(f"{self.primary_tf}: {len(primary_obs)} order blocks")
        
        # Analyze higher timeframes
        for htf in self.higher_tfs:
            htf_df = self.resample_to_timeframe(df, htf)
            if len(htf_df) > 50:  # Need enough data
                htf_obs = self.analyze_timeframe(htf_df, htf)
                all_order_blocks[htf] = htf_obs
                logger.info(f"{htf}: {len(htf_obs)} order blocks")
        
        # Find confluence zones
        confluence_zones = self._find_confluence_zones(all_order_blocks)
        
        # Calculate bias scores
        bullish_score, bearish_score = self._calculate_bias_scores(all_order_blocks)
        
        # Determine overall bias
        if bullish_score > bearish_score * 1.2:
            bias = "bullish"
        elif bearish_score > bullish_score * 1.2:
            bias = "bearish"
        else:
            bias = "neutral"
        
        return MTFAnalysis(
            primary_timeframe=self.primary_tf,
            bias=bias,
            order_blocks=all_order_blocks,
            confluence_zones=confluence_zones,
            bullish_score=bullish_score,
            bearish_score=bearish_score,
        )
    
    def _find_confluence_zones(
        self,
        all_obs: Dict[str, List[OrderBlock]],
        overlap_threshold: float = 0.5,
    ) -> List[Tuple[float, float, int]]:
        """
        Find price zones where multiple TF order blocks overlap.
        
        Args:
            all_obs: Order blocks by timeframe
            overlap_threshold: Min overlap ratio to count
            
        Returns:
            List of (zone_low, zone_high, overlap_count) tuples
        """
        # Flatten all OBs into zones
        all_zones = []
        for tf, obs in all_obs.items():
            weight = self.TIMEFRAME_WEIGHTS.get(tf, 0.5)
            for ob in obs:
                all_zones.append({
                    "low": ob.zone_low,
                    "high": ob.zone_high,
                    "type": ob.ob_type,
                    "weight": weight,
                })
        
        if not all_zones:
            return []
        
        # Sort by price level
        all_zones.sort(key=lambda x: x["low"])
        
        # Find overlapping clusters
        confluence = []
        i = 0
        
        while i < len(all_zones):
            zone = all_zones[i]
            cluster_low = zone["low"]
            cluster_high = zone["high"]
            overlap_count = 1
            total_weight = zone["weight"]
            
            # Check for overlapping zones
            j = i + 1
            while j < len(all_zones):
                next_zone = all_zones[j]
                if next_zone["low"] <= cluster_high:
                    # Overlap found
                    cluster_high = max(cluster_high, next_zone["high"])
                    overlap_count += 1
                    total_weight += next_zone["weight"]
                    j += 1
                else:
                    break
            
            if overlap_count >= 2:
                confluence.append((cluster_low, cluster_high, overlap_count))
            
            i = j
        
        # Sort by overlap count (most confluence first)
        confluence.sort(key=lambda x: x[2], reverse=True)
        
        return confluence
    
    def _calculate_bias_scores(
        self,
        all_obs: Dict[str, List[OrderBlock]],
    ) -> Tuple[float, float]:
        """
        Calculate overall bullish/bearish bias from all OBs.
        
        Higher timeframe OBs contribute more weight.
        
        Returns:
            (bullish_score, bearish_score)
        """
        bullish_score = 0.0
        bearish_score = 0.0
        
        for tf, obs in all_obs.items():
            weight = self.TIMEFRAME_WEIGHTS.get(tf, 0.5)
            
            for ob in obs:
                if ob.is_bullish():
                    bullish_score += weight
                else:
                    bearish_score += weight
        
        return bullish_score, bearish_score
    
    def get_high_confluence_obs(
        self,
        analysis: MTFAnalysis,
        current_price: float,
        max_distance_pct: float = 2.0,
    ) -> List[MTFOrderBlock]:
        """
        Get order blocks with high MTF confluence near current price.
        
        Args:
            analysis: MTF analysis result
            current_price: Current market price
            max_distance_pct: Max distance from price to consider
            
        Returns:
            List of MTFOrderBlock with confluence scores
        """
        results = []
        
        primary_obs = analysis.order_blocks.get(self.primary_tf, [])
        
        for ob in primary_obs:
            # Check distance from current price
            distance_pct = abs(ob.zone_midpoint - current_price) / current_price * 100
            if distance_pct > max_distance_pct:
                continue
            
            # Check HTF alignment
            htf_alignment = (
                (ob.is_bullish() and analysis.bias == "bullish") or
                (not ob.is_bullish() and analysis.bias == "bearish")
            )
            
            # Check if near HTF OB
            htf_ob_nearby = False
            for tf in self.higher_tfs:
                htf_obs = analysis.order_blocks.get(tf, [])
                for htf_ob in htf_obs:
                    if htf_ob.zone_low <= ob.zone_midpoint <= htf_ob.zone_high:
                        htf_ob_nearby = True
                        break
            
            # Calculate confluence score
            score = 30.0  # Base score
            if htf_alignment:
                score += 30.0
            if htf_ob_nearby:
                score += 40.0
            
            results.append(MTFOrderBlock(
                order_block=ob,
                timeframe=self.primary_tf,
                htf_alignment=htf_alignment,
                htf_ob_nearby=htf_ob_nearby,
                confluence_score=score,
                tf_weight=self.TIMEFRAME_WEIGHTS.get(self.primary_tf, 0.5),
            ))
        
        # Sort by confluence score
        results.sort(key=lambda x: x.confluence_score, reverse=True)
        
        return results


if __name__ == "__main__":
    import numpy as np
    
    # Generate test data
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=1000, freq="15min")
    
    base = 40000
    prices = [base]
    for i in range(999):
        trend = 10 if i < 500 else -10
        prices.append(prices[-1] + np.random.randn() * 50 + trend)
    prices = np.array(prices)
    
    df = pd.DataFrame({
        "open": prices,
        "high": prices + np.random.uniform(20, 100, 1000),
        "low": prices - np.random.uniform(20, 100, 1000),
        "close": prices + np.random.uniform(-40, 40, 1000),
        "volume": np.random.uniform(100, 1000, 1000),
    }, index=dates)
    
    # Analyze
    analyzer = MultiTimeframeAnalyzer(
        primary_timeframe="15m",
        higher_timeframes=["1h", "4h"],
    )
    
    analysis = analyzer.analyze_mtf(df)
    
    print(f"\nMTF Analysis:")
    print(f"  Bias: {analysis.bias}")
    print(f"  Bullish Score: {analysis.bullish_score:.1f}")
    print(f"  Bearish Score: {analysis.bearish_score:.1f}")
    print(f"  Confluence Zones: {len(analysis.confluence_zones)}")
    
    for zone in analysis.confluence_zones[:3]:
        print(f"    {zone[0]:.0f} - {zone[1]:.0f} ({zone[2]} overlaps)")

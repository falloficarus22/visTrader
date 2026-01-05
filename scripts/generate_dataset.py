#!/usr/bin/env python3
"""
Training Data Generation Script for ViT Trading System.

Generates labeled chart images for training the ViT model.
Uses backtesting to automatically label trades as WIN/LOSS.

Usage:
    python scripts/generate_dataset.py --pair BTC/USDT
    python scripts/generate_dataset.py --sample 1000  # Generate 1000 samples per class
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import random

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

from src.config import config
from src.data.storage import DataStorage
from src.order_blocks.detector import OrderBlockDetector, OrderBlock, OrderBlockType, OrderBlockStatus
from src.charts.renderer import ChartRenderer


@dataclass
class TradeLabel:
    """Label for a training sample."""
    pair: str
    timestamp: str
    label: str  # "winning_trades", "losing_trades", "no_trade"
    
    # Order block details
    ob_type: str
    ob_zone_high: float
    ob_zone_low: float
    
    # Trade details (if applicable)
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    
    # Outcome
    pnl_pct: Optional[float] = None
    risk_reward: Optional[float] = None
    
    # Image path
    image_path: str = ""


class BacktestEngine:
    """
    Simple backtesting engine for labeling order block trades.
    
    For each order block:
    1. Simulate entry when price tests the zone
    2. Track if stop loss or take profit is hit first
    3. Label as WIN or LOSS
    """
    
    def __init__(
        self,
        risk_reward_ratio: float = 2.0,
        stop_loss_buffer: float = 0.002,
    ):
        """
        Initialize backtest engine.
        
        Args:
            risk_reward_ratio: Target RR for take profit
            stop_loss_buffer: Buffer beyond OB zone for stop loss
        """
        self.risk_reward_ratio = risk_reward_ratio
        self.stop_loss_buffer = stop_loss_buffer
    
    def simulate_trade(
        self,
        df: pd.DataFrame,
        order_block: OrderBlock,
        max_hold_candles: int = 100,
    ) -> Tuple[str, Optional[float], Optional[Dict]]:
        """
        Simulate a trade from an order block.
        
        Args:
            df: OHLCV DataFrame
            order_block: Order block to trade
            max_hold_candles: Maximum candles to hold position
            
        Returns:
            (label, pnl_pct, trade_details)
        """
        ob = order_block
        
        # Find where price tests the OB zone
        future_data = df.iloc[ob.formation_index + 1:]
        
        entry_idx = None
        entry_price = None
        
        for i, (idx, row) in enumerate(future_data.iterrows()):
            if i > max_hold_candles:
                break
            
            # Check if price enters the zone
            if ob.is_bullish():
                if row["low"] <= ob.zone_high:
                    entry_idx = i
                    entry_price = ob.zone_midpoint
                    break
            else:
                if row["high"] >= ob.zone_low:
                    entry_idx = i
                    entry_price = ob.zone_midpoint
                    break
        
        if entry_idx is None:
            return "no_trade", None, None
        
        # Calculate SL and TP
        if ob.is_bullish():
            stop_loss = ob.zone_low * (1 - self.stop_loss_buffer)
            risk = entry_price - stop_loss
            take_profit = entry_price + (risk * self.risk_reward_ratio)
        else:
            stop_loss = ob.zone_high * (1 + self.stop_loss_buffer)
            risk = stop_loss - entry_price
            take_profit = entry_price - (risk * self.risk_reward_ratio)
        
        # Simulate trade outcome
        trade_data = future_data.iloc[entry_idx:]
        
        for i, (idx, row) in enumerate(trade_data.iterrows()):
            if i > max_hold_candles:
                # Timeout - close at current price
                exit_price = row["close"]
                pnl_pct = self._calculate_pnl(entry_price, exit_price, ob.is_bullish())
                return "losing_trades" if pnl_pct < 0 else "winning_trades", pnl_pct, {
                    "entry_price": entry_price,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "exit_price": exit_price,
                    "exit_reason": "timeout",
                }
            
            if ob.is_bullish():
                # Check stop loss first (worst case)
                if row["low"] <= stop_loss:
                    pnl_pct = self._calculate_pnl(entry_price, stop_loss, True)
                    return "losing_trades", pnl_pct, {
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "exit_price": stop_loss,
                        "exit_reason": "stop_loss",
                    }
                
                # Check take profit
                if row["high"] >= take_profit:
                    pnl_pct = self._calculate_pnl(entry_price, take_profit, True)
                    return "winning_trades", pnl_pct, {
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "exit_price": take_profit,
                        "exit_reason": "take_profit",
                    }
            else:
                # Bearish OB - check stop loss (price going up)
                if row["high"] >= stop_loss:
                    pnl_pct = self._calculate_pnl(entry_price, stop_loss, False)
                    return "losing_trades", pnl_pct, {
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "exit_price": stop_loss,
                        "exit_reason": "stop_loss",
                    }
                
                # Check take profit (price going down)
                if row["low"] <= take_profit:
                    pnl_pct = self._calculate_pnl(entry_price, take_profit, False)
                    return "winning_trades", pnl_pct, {
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "exit_price": take_profit,
                        "exit_reason": "take_profit",
                    }
        
        # No conclusion reached
        return "no_trade", None, None
    
    def _calculate_pnl(
        self,
        entry: float,
        exit: float,
        is_long: bool,
    ) -> float:
        """Calculate PnL percentage."""
        if is_long:
            return ((exit - entry) / entry) * 100
        else:
            return ((entry - exit) / entry) * 100


class DatasetGenerator:
    """
    Generates labeled training data for the ViT model.
    
    Process:
    1. Load OHLCV data
    2. Detect order blocks
    3. Backtest each OB to determine outcome
    4. Generate chart images
    5. Save with metadata labels
    """
    
    def __init__(
        self,
        candle_count: int = 150,
        chart_width: int = 384,
        chart_height: int = 384,
    ):
        """
        Initialize dataset generator.
        
        Args:
            candle_count: Number of candles per chart
            chart_width: Chart image width
            chart_height: Chart image height
        """
        self.candle_count = candle_count
        
        self.storage = DataStorage()
        self.detector = OrderBlockDetector()
        self.renderer = ChartRenderer(
            width=chart_width,
            height=chart_height,
            candle_count=candle_count,
        )
        self.backtest = BacktestEngine()
    
    def generate_for_pair(
        self,
        pair: str,
        timeframe: str = "15m",
        split: str = "train",
        max_samples: Optional[int] = None,
    ) -> List[TradeLabel]:
        """
        Generate dataset for a trading pair.
        
        Args:
            pair: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe
            split: Dataset split ("train", "validation", "test")
            max_samples: Maximum samples per class
            
        Returns:
            List of TradeLabel objects
        """
        # Load data
        df = self.storage.load(pair, timeframe)
        
        if df.empty:
            logger.error(f"No data found for {pair}")
            return []
        
        logger.info(f"Loaded {len(df)} candles for {pair}")
        
        # Apply temporal split
        df = self._apply_split(df, split)
        logger.info(f"After {split} split: {len(df)} candles")
        
        if len(df) < self.candle_count:
            logger.error("Insufficient data after split")
            return []
        
        # Detect order blocks
        order_blocks = self.detector.detect_order_blocks(df)
        logger.info(f"Detected {len(order_blocks)} order blocks")
        
        # Generate samples
        labels: List[TradeLabel] = []
        class_counts = {"winning_trades": 0, "losing_trades": 0, "no_trade": 0}
        
        for ob in tqdm(order_blocks, desc="Processing order blocks"):
            # Check if we've hit max samples for all classes
            if max_samples:
                if all(c >= max_samples for c in class_counts.values()):
                    break
            
            # Backtest the trade
            label, pnl_pct, trade_details = self.backtest.simulate_trade(df, ob)
            
            # Skip if we've maxed this class
            if max_samples and class_counts[label] >= max_samples:
                continue
            
            # Generate chart image
            window_start = max(0, ob.formation_index - self.candle_count + 20)
            window_end = window_start + self.candle_count
            
            if window_end > len(df):
                continue
            
            window_df = df.iloc[window_start:window_end]
            
            # Filter OBs visible in window
            visible_obs = [
                o for o in order_blocks
                if window_start <= o.formation_index < window_end
            ]
            
            # Save chart
            output_dir = config.data.dataset_path / split / label
            output_dir.mkdir(parents=True, exist_ok=True)
            
            safe_pair = pair.replace("/", "_")
            timestamp_str = ob.formation_timestamp.strftime("%Y%m%d_%H%M")
            image_name = f"{safe_pair}_{timestamp_str}_{ob.formation_index}.png"
            image_path = output_dir / image_name
            
            self.renderer.render_training_image(
                df=window_df,
                order_blocks=visible_obs,
                save_path=image_path,
            )
            
            # Create label
            trade_label = TradeLabel(
                pair=pair,
                timestamp=ob.formation_timestamp.isoformat(),
                label=label,
                ob_type=ob.ob_type.value,
                ob_zone_high=ob.zone_high,
                ob_zone_low=ob.zone_low,
                entry_price=trade_details.get("entry_price") if trade_details else None,
                stop_loss=trade_details.get("stop_loss") if trade_details else None,
                take_profit=trade_details.get("take_profit") if trade_details else None,
                pnl_pct=pnl_pct,
                risk_reward=self.backtest.risk_reward_ratio if label == "winning_trades" else None,
                image_path=str(image_path.relative_to(config.data.dataset_path)),
            )
            
            labels.append(trade_label)
            class_counts[label] += 1
        
        # Save metadata
        self._save_metadata(labels, split)
        
        logger.info(f"\nGenerated samples by class:")
        for cls, count in class_counts.items():
            logger.info(f"  {cls}: {count}")
        
        return labels
    
    def _apply_split(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        """
        Apply temporal split to data.
        
        Args:
            df: Full DataFrame
            split: "train", "validation", or "test"
            
        Returns:
            Filtered DataFrame
        """
        train_end = pd.Timestamp(config.backtest.train_end)
        val_end = pd.Timestamp(config.backtest.validation_end)
        
        if split == "train":
            return df[df.index <= train_end]
        elif split == "validation":
            return df[(df.index > train_end) & (df.index <= val_end)]
        else:  # test
            return df[df.index > val_end]
    
    def _save_metadata(self, labels: List[TradeLabel], split: str) -> None:
        """
        Save labels metadata to JSON.
        
        Args:
            labels: List of TradeLabel objects
            split: Dataset split name
        """
        output_path = config.data.dataset_path / split / "metadata.json"
        
        # Load existing if present
        existing = []
        if output_path.exists():
            with open(output_path, "r") as f:
                existing = json.load(f)
        
        # Append new labels
        all_labels = existing + [asdict(label) for label in labels]
        
        with open(output_path, "w") as f:
            json.dump(all_labels, f, indent=2)
        
        logger.info(f"Saved metadata to {output_path}")


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate labeled training data for ViT trading model",
    )
    
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Trading pairs to process (default: from config)",
    )
    
    parser.add_argument(
        "--timeframe",
        default="15m",
        help="Candle timeframe (default: 15m)",
    )
    
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        help="Dataset splits to generate",
    )
    
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Maximum samples per class per split",
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging",
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    
    logger.info("=" * 60)
    logger.info("ViT Trading System - Dataset Generation")
    logger.info("=" * 60)
    
    # Ensure directories
    config.ensure_directories()
    
    pairs = args.pairs or config.data.trading_pairs
    
    generator = DatasetGenerator()
    
    total_samples = 0
    
    for pair in pairs:
        for split in args.splits:
            logger.info(f"\nGenerating {split} data for {pair}")
            
            labels = generator.generate_for_pair(
                pair=pair,
                timeframe=args.timeframe,
                split=split,
                max_samples=args.samples,
            )
            
            total_samples += len(labels)
    
    logger.info(f"\n✓ Generated {total_samples} total samples")
    
    # Print dataset summary
    logger.info("\nDataset Summary:")
    for split in args.splits:
        split_dir = config.data.dataset_path / split
        for label_dir in split_dir.iterdir():
            if label_dir.is_dir():
                count = len(list(label_dir.glob("*.png")))
                logger.info(f"  {split}/{label_dir.name}: {count} images")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

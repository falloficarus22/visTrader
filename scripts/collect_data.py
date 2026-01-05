#!/usr/bin/env python3
"""
Data Collection Script for ViT Trading System.

Collects historical OHLCV data from cryptocurrency exchanges
and saves to Parquet files for training data generation.

Usage:
    python scripts/collect_data.py --pairs BTC/USDT ETH/USDT --days 365
    python scripts/collect_data.py --quick  # Quick test with 7 days
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from src.config import config
from src.data.collector import DataCollector
from src.data.storage import DataStorage


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )
    
    # Log to file
    log_file = config.data.raw_data_path.parent.parent / "logs" / "data_collection.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(log_file, rotation="10 MB", level="DEBUG")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect cryptocurrency OHLCV data for ViT training",
    )
    
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Trading pairs to collect (default: from config)",
    )
    
    parser.add_argument(
        "--exchanges",
        nargs="+",
        default=None,
        help="Exchanges to use (default: from config)",
    )
    
    parser.add_argument(
        "--timeframe",
        default="15m",
        help="Candle timeframe (default: 15m)",
    )
    
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Number of days of history to collect (default: from config)",
    )
    
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date (YYYY-MM-DD format)",
    )
    
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date (YYYY-MM-DD format)",
    )
    
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: collect only 7 days for testing",
    )
    
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update existing data with new candles",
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
    logger.info("ViT Trading System - Data Collection")
    logger.info("=" * 60)
    
    # Ensure directories exist
    config.ensure_directories()
    
    # Determine date range
    end_date = datetime.utcnow()
    
    if args.end_date:
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
    
    if args.start_date:
        start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
    elif args.quick:
        start_date = end_date - timedelta(days=7)
        logger.info("Quick mode: collecting only 7 days of data")
    elif args.days:
        start_date = end_date - timedelta(days=args.days)
    else:
        start_date = end_date - timedelta(days=config.data.history_days)
    
    # Get pairs and exchanges
    pairs = args.pairs or config.data.trading_pairs
    exchanges = args.exchanges or config.data.exchanges
    timeframe = args.timeframe
    
    logger.info(f"Date range: {start_date.date()} to {end_date.date()}")
    logger.info(f"Pairs: {pairs}")
    logger.info(f"Exchanges: {exchanges}")
    logger.info(f"Timeframe: {timeframe}")
    
    # Initialize collector and storage
    collector = DataCollector(
        exchanges=exchanges,
        pairs=pairs,
        timeframe=timeframe,
    )
    
    storage = DataStorage()
    
    # Collect data for each pair
    success_count = 0
    fail_count = 0
    
    for pair in pairs:
        logger.info(f"\n{'='*50}")
        logger.info(f"Collecting {pair}")
        logger.info(f"{'='*50}")
        
        actual_start = start_date
        
        # Check for existing data if updating
        if args.update:
            latest = storage.get_latest_timestamp(pair, timeframe)
            if latest:
                actual_start = latest + timedelta(minutes=1)
                logger.info(f"Updating from {actual_start}")
        
        try:
            df = collector.fetch_historical_data(
                pair=pair,
                start_date=actual_start,
                end_date=end_date,
            )
            
            if df.empty:
                logger.error(f"Failed to collect data for {pair}")
                fail_count += 1
                continue
            
            # Detect and fill gaps
            gaps = collector.detect_gaps(df)
            if gaps:
                logger.warning(f"Found {len(gaps)} gaps in {pair} data")
                df = collector.fill_gaps(df, pair, gaps)
            
            # Save to storage
            mode = "append" if args.update else "overwrite"
            if storage.save(df, pair, timeframe, mode=mode):
                success_count += 1
                logger.info(f"✓ Saved {len(df)} candles for {pair}")
            else:
                fail_count += 1
                logger.error(f"Failed to save {pair}")
                
        except Exception as e:
            logger.exception(f"Error collecting {pair}: {e}")
            fail_count += 1
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Collection Summary")
    logger.info("=" * 60)
    logger.info(f"Successful: {success_count}/{len(pairs)}")
    logger.info(f"Failed: {fail_count}/{len(pairs)}")
    
    # Print data summary
    summary = storage.get_data_summary()
    if summary:
        logger.info("\nStored Data:")
        for name, info in summary.items():
            logger.info(f"  {name}:")
            logger.info(f"    Candles: {info['candles']:,}")
            logger.info(f"    Range: {info['start']} to {info['end']}")
            logger.info(f"    Size: {info['size_mb']:.2f} MB")
    
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

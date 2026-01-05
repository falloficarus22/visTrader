"""
Market data collection using CCXT.

Supports multiple exchanges with automatic fallback,
rate limiting, and gap detection/filling.
"""

import time
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
import ccxt
from loguru import logger

from ..config import config, PROJECT_ROOT


class DataCollector:
    """
    Collects OHLCV data from cryptocurrency exchanges using CCXT.
    
    Features:
    - Multi-exchange support with automatic fallback
    - Rate limit handling with exponential backoff
    - Gap detection and filling
    - Incremental updates
    """
    
    # Exchange-specific rate limits (requests per minute)
    RATE_LIMITS = {
        "binance": 1200,
        "bybit": 100,
        "okx": 60,
    }
    
    # Timeframe to milliseconds mapping
    TIMEFRAME_MS = {
        "1m": 60 * 1000,
        "5m": 5 * 60 * 1000,
        "15m": 15 * 60 * 1000,
        "1h": 60 * 60 * 1000,
        "4h": 4 * 60 * 60 * 1000,
        "1d": 24 * 60 * 60 * 1000,
    }
    
    def __init__(
        self,
        exchanges: Optional[List[str]] = None,
        pairs: Optional[List[str]] = None,
        timeframe: str = "15m",
    ):
        """
        Initialize the data collector.
        
        Args:
            exchanges: List of exchange names (uses config default if None)
            pairs: List of trading pairs (uses config default if None)
            timeframe: OHLCV timeframe (default: 15m)
        """
        self.exchanges_names = exchanges or config.data.exchanges
        self.pairs = pairs or config.data.trading_pairs
        self.timeframe = timeframe
        
        # Initialize exchange connections
        self.exchanges: Dict[str, ccxt.Exchange] = {}
        self._init_exchanges()
        
        # Track request counts for rate limiting
        self._request_counts: Dict[str, List[float]] = {ex: [] for ex in self.exchanges_names}
        
    def _init_exchanges(self) -> None:
        """Initialize CCXT exchange objects."""
        for exchange_name in self.exchanges_names:
            try:
                exchange_class = getattr(ccxt, exchange_name)
                exchange = exchange_class({
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                })
                # Load markets
                exchange.load_markets()
                self.exchanges[exchange_name] = exchange
                logger.info(f"✓ Initialized {exchange_name} exchange")
            except Exception as e:
                logger.warning(f"✗ Failed to initialize {exchange_name}: {e}")
    
    def _wait_for_rate_limit(self, exchange_name: str) -> None:
        """Wait if we're approaching rate limits."""
        if exchange_name not in self._request_counts:
            return
            
        now = time.time()
        minute_ago = now - 60
        
        # Clean old requests
        self._request_counts[exchange_name] = [
            t for t in self._request_counts[exchange_name] if t > minute_ago
        ]
        
        # Check if near limit
        limit = self.RATE_LIMITS.get(exchange_name, 60)
        current_count = len(self._request_counts[exchange_name])
        
        if current_count >= limit * 0.8:  # 80% threshold
            sleep_time = 60 - (now - self._request_counts[exchange_name][0]) + 1
            if sleep_time > 0:
                logger.debug(f"Rate limit approaching for {exchange_name}, sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)
        
        self._request_counts[exchange_name].append(now)
    
    def fetch_ohlcv(
        self,
        pair: str,
        timeframe: Optional[str] = None,
        since: Optional[int] = None,
        limit: int = 1000,
        exchange_name: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data from exchange.
        
        Args:
            pair: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe (default: instance timeframe)
            since: Start timestamp in milliseconds
            limit: Number of candles to fetch
            exchange_name: Specific exchange to use (tries all if None)
            
        Returns:
            DataFrame with OHLCV data
        """
        timeframe = timeframe or self.timeframe
        exchanges_to_try = [exchange_name] if exchange_name else list(self.exchanges.keys())
        
        for ex_name in exchanges_to_try:
            if ex_name not in self.exchanges:
                continue
                
            exchange = self.exchanges[ex_name]
            
            try:
                self._wait_for_rate_limit(ex_name)
                
                ohlcv = exchange.fetch_ohlcv(
                    symbol=pair,
                    timeframe=timeframe,
                    since=since,
                    limit=limit,
                )
                
                if not ohlcv:
                    logger.warning(f"No data returned from {ex_name} for {pair}")
                    continue
                
                df = pd.DataFrame(
                    ohlcv,
                    columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)
                df["exchange"] = ex_name
                
                logger.debug(f"Fetched {len(df)} candles from {ex_name} for {pair}")
                return df
                
            except ccxt.RateLimitExceeded:
                logger.warning(f"Rate limit exceeded on {ex_name}, trying next exchange")
                time.sleep(5)
            except ccxt.NetworkError as e:
                logger.warning(f"Network error on {ex_name}: {e}")
            except Exception as e:
                logger.error(f"Error fetching from {ex_name}: {e}")
        
        logger.error(f"Failed to fetch data for {pair} from all exchanges")
        return pd.DataFrame()
    
    def fetch_historical_data(
        self,
        pair: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        timeframe: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data with pagination.
        
        Args:
            pair: Trading pair
            start_date: Start of historical period
            end_date: End of historical period (default: now)
            timeframe: Candle timeframe
            
        Returns:
            DataFrame with complete historical data
        """
        timeframe = timeframe or self.timeframe
        end_date = end_date or datetime.utcnow()
        
        if start_date is None:
            start_date = end_date - timedelta(days=config.data.history_days)
        
        timeframe_ms = self.TIMEFRAME_MS.get(timeframe, 15 * 60 * 1000)
        
        all_data: List[pd.DataFrame] = []
        current_since = int(start_date.timestamp() * 1000)
        end_ts = int(end_date.timestamp() * 1000)
        
        logger.info(f"Fetching {pair} data from {start_date} to {end_date}")
        
        batch_count = 0
        while current_since < end_ts:
            df = self.fetch_ohlcv(
                pair=pair,
                timeframe=timeframe,
                since=current_since,
                limit=1000,
            )
            
            if df.empty:
                logger.warning(f"Empty response at timestamp {current_since}, advancing...")
                current_since += 1000 * timeframe_ms
                continue
            
            all_data.append(df)
            
            # Move to next batch (last timestamp + 1 candle)
            last_ts = int(df.index[-1].timestamp() * 1000)
            current_since = last_ts + timeframe_ms
            
            batch_count += 1
            if batch_count % 10 == 0:
                progress = (current_since - int(start_date.timestamp() * 1000)) / (end_ts - int(start_date.timestamp() * 1000)) * 100
                logger.info(f"Progress: {progress:.1f}% ({len(all_data) * 1000} candles)")
            
            # Small delay to be nice to the API
            time.sleep(0.1)
        
        if not all_data:
            logger.error(f"No data collected for {pair}")
            return pd.DataFrame()
        
        # Combine all batches
        result = pd.concat(all_data)
        result = result[~result.index.duplicated(keep="first")]
        result.sort_index(inplace=True)
        
        logger.info(f"✓ Collected {len(result)} candles for {pair}")
        return result
    
    def detect_gaps(
        self,
        df: pd.DataFrame,
        timeframe: Optional[str] = None,
    ) -> List[Tuple[datetime, datetime]]:
        """
        Detect gaps in OHLCV data.
        
        Args:
            df: DataFrame with datetime index
            timeframe: Expected timeframe between candles
            
        Returns:
            List of (gap_start, gap_end) tuples
        """
        if df.empty or len(df) < 2:
            return []
        
        timeframe = timeframe or self.timeframe
        expected_delta = pd.Timedelta(self.TIMEFRAME_MS.get(timeframe, 15 * 60 * 1000), unit="ms")
        
        gaps = []
        time_diffs = df.index.to_series().diff()
        
        for i, diff in enumerate(time_diffs):
            if diff is not pd.NaT and diff > expected_delta * 1.5:
                gap_start = df.index[i - 1]
                gap_end = df.index[i]
                gaps.append((gap_start, gap_end))
                logger.warning(f"Gap detected: {gap_start} to {gap_end} ({diff})")
        
        return gaps
    
    def fill_gaps(
        self,
        df: pd.DataFrame,
        pair: str,
        gaps: List[Tuple[datetime, datetime]],
        timeframe: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Attempt to fill gaps in data from alternative exchanges.
        
        Args:
            df: Original DataFrame
            pair: Trading pair
            gaps: List of gap ranges
            timeframe: Candle timeframe
            
        Returns:
            DataFrame with gaps filled where possible
        """
        if not gaps:
            return df
        
        timeframe = timeframe or self.timeframe
        filled_df = df.copy()
        
        for gap_start, gap_end in gaps:
            logger.info(f"Attempting to fill gap: {gap_start} to {gap_end}")
            
            # Try each exchange
            for ex_name in self.exchanges.keys():
                if ex_name == df.get("exchange", pd.Series()).iloc[0] if not df.empty else None:
                    continue  # Skip the exchange that had the gap
                
                gap_data = self.fetch_ohlcv(
                    pair=pair,
                    timeframe=timeframe,
                    since=int(gap_start.timestamp() * 1000),
                    limit=1000,
                    exchange_name=ex_name,
                )
                
                if not gap_data.empty:
                    # Filter to gap range
                    gap_data = gap_data[(gap_data.index > gap_start) & (gap_data.index < gap_end)]
                    if not gap_data.empty:
                        filled_df = pd.concat([filled_df, gap_data])
                        logger.info(f"Filled {len(gap_data)} candles from {ex_name}")
                        break
        
        # Re-sort and deduplicate
        filled_df = filled_df[~filled_df.index.duplicated(keep="first")]
        filled_df.sort_index(inplace=True)
        
        return filled_df
    
    def collect_all_pairs(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Collect data for all configured trading pairs.
        
        Args:
            start_date: Start of historical period
            end_date: End of historical period
            
        Returns:
            Dictionary mapping pair names to DataFrames
        """
        results = {}
        
        for pair in self.pairs:
            logger.info(f"\n{'='*50}\nCollecting data for {pair}\n{'='*50}")
            
            df = self.fetch_historical_data(
                pair=pair,
                start_date=start_date,
                end_date=end_date,
            )
            
            if not df.empty:
                # Detect and fill gaps
                gaps = self.detect_gaps(df)
                if gaps:
                    df = self.fill_gaps(df, pair, gaps)
                
                results[pair] = df
                logger.info(f"✓ Completed {pair}: {len(df)} candles")
            else:
                logger.error(f"✗ Failed to collect {pair}")
        
        return results


if __name__ == "__main__":
    # Test the collector
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    
    collector = DataCollector(
        exchanges=["binance"],
        pairs=["BTC/USDT"],
        timeframe="15m",
    )
    
    # Fetch 1 week of data for testing
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=7)
    
    df = collector.fetch_historical_data(
        pair="BTC/USDT",
        start_date=start_date,
        end_date=end_date,
    )
    
    print(f"\nCollected {len(df)} candles")
    print(df.head())
    print(df.tail())

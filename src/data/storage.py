"""
Data storage management using Parquet files.

Provides efficient storage, retrieval, and incremental updates
for OHLCV market data.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict
import pandas as pd
from loguru import logger

from ..config import config, PROJECT_ROOT


class DataStorage:
    """
    Manages OHLCV data storage using Parquet files.
    
    Features:
    - Efficient columnar storage with compression
    - Partitioning by pair and timeframe
    - Incremental updates with deduplication
    - Data validation and integrity checks
    """
    
    def __init__(self, base_path: Optional[Path] = None):
        """
        Initialize storage manager.
        
        Args:
            base_path: Root path for data storage (uses config default if None)
        """
        self.base_path = base_path or config.data.raw_data_path
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def _get_file_path(self, pair: str, timeframe: str) -> Path:
        """
        Get the file path for a pair/timeframe combination.
        
        Args:
            pair: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe (e.g., "15m")
            
        Returns:
            Path to the Parquet file
        """
        # Sanitize pair name for filesystem
        safe_pair = pair.replace("/", "_")
        return self.base_path / f"{safe_pair}_{timeframe}.parquet"
    
    def save(
        self,
        df: pd.DataFrame,
        pair: str,
        timeframe: str,
        mode: str = "append",
    ) -> bool:
        """
        Save OHLCV data to Parquet file.
        
        Args:
            df: DataFrame with OHLCV data
            pair: Trading pair
            timeframe: Candle timeframe
            mode: "overwrite" or "append"
            
        Returns:
            True if successful, False otherwise
        """
        if df.empty:
            logger.warning(f"Empty DataFrame, nothing to save for {pair}")
            return False
        
        file_path = self._get_file_path(pair, timeframe)
        
        try:
            if mode == "append" and file_path.exists():
                # Load existing data and merge
                existing_df = pd.read_parquet(file_path)
                combined_df = pd.concat([existing_df, df])
                combined_df = combined_df[~combined_df.index.duplicated(keep="last")]
                combined_df.sort_index(inplace=True)
                df = combined_df
                logger.info(f"Appending to existing data: {len(existing_df)} + {len(df)} = {len(combined_df)} candles")
            
            # Validate data before saving
            if not self._validate_df(df):
                logger.error(f"Data validation failed for {pair}")
                return False
            
            # Save with compression
            df.to_parquet(
                file_path,
                compression="snappy",
                index=True,
            )
            
            logger.info(f"✓ Saved {len(df)} candles to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save data for {pair}: {e}")
            return False
    
    def load(
        self,
        pair: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Load OHLCV data from Parquet file.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            start_date: Filter start date (optional)
            end_date: Filter end date (optional)
            
        Returns:
            DataFrame with OHLCV data
        """
        file_path = self._get_file_path(pair, timeframe)
        
        if not file_path.exists():
            logger.warning(f"No data file found for {pair} at {file_path}")
            return pd.DataFrame()
        
        try:
            df = pd.read_parquet(file_path)
            
            # Apply date filters
            if start_date is not None:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date is not None:
                df = df[df.index <= pd.Timestamp(end_date)]
            
            logger.info(f"Loaded {len(df)} candles for {pair}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load data for {pair}: {e}")
            return pd.DataFrame()
    
    def get_latest_timestamp(self, pair: str, timeframe: str) -> Optional[datetime]:
        """
        Get the most recent timestamp in stored data.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            
        Returns:
            Latest timestamp or None if no data exists
        """
        file_path = self._get_file_path(pair, timeframe)
        
        if not file_path.exists():
            return None
        
        try:
            df = pd.read_parquet(file_path)
            if df.empty:
                return None
            return df.index.max().to_pydatetime()
        except Exception as e:
            logger.error(f"Failed to read latest timestamp for {pair}: {e}")
            return None
    
    def get_data_summary(self) -> Dict[str, Dict]:
        """
        Get summary of all stored data.
        
        Returns:
            Dictionary with metadata for each stored pair/timeframe
        """
        summary = {}
        
        for file_path in self.base_path.glob("*.parquet"):
            try:
                df = pd.read_parquet(file_path)
                name = file_path.stem
                
                summary[name] = {
                    "file": str(file_path),
                    "candles": len(df),
                    "start": df.index.min().isoformat() if not df.empty else None,
                    "end": df.index.max().isoformat() if not df.empty else None,
                    "size_mb": file_path.stat().st_size / (1024 * 1024),
                }
            except Exception as e:
                logger.error(f"Failed to read {file_path}: {e}")
        
        return summary
    
    def _validate_df(self, df: pd.DataFrame) -> bool:
        """
        Validate DataFrame structure and content.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if valid, False otherwise
        """
        required_columns = ["open", "high", "low", "close", "volume"]
        
        # Check columns
        for col in required_columns:
            if col not in df.columns:
                logger.error(f"Missing required column: {col}")
                return False
        
        # Check for NaN values in OHLC data
        ohlc_cols = ["open", "high", "low", "close"]
        nan_count = df[ohlc_cols].isna().sum().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values in OHLC data")
        
        # Check for invalid OHLC relationships (high >= low)
        invalid_count = (df["high"] < df["low"]).sum()
        if invalid_count > 0:
            logger.error(f"Found {invalid_count} candles where high < low")
            return False
        
        # Check for negative volumes
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            logger.error(f"Found {neg_vol} negative volume values")
            return False
        
        return True
    
    def export_to_csv(
        self,
        pair: str,
        timeframe: str,
        output_path: Optional[Path] = None,
    ) -> bool:
        """
        Export data to CSV for external analysis.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            output_path: Output file path (default: same location as parquet)
            
        Returns:
            True if successful
        """
        df = self.load(pair, timeframe)
        if df.empty:
            return False
        
        if output_path is None:
            safe_pair = pair.replace("/", "_")
            output_path = self.base_path / f"{safe_pair}_{timeframe}.csv"
        
        try:
            df.to_csv(output_path)
            logger.info(f"Exported to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to export: {e}")
            return False
    
    def delete(self, pair: str, timeframe: str) -> bool:
        """
        Delete stored data for a pair/timeframe.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            
        Returns:
            True if deleted successfully
        """
        file_path = self._get_file_path(pair, timeframe)
        
        if not file_path.exists():
            logger.warning(f"No data file to delete for {pair}")
            return False
        
        try:
            file_path.unlink()
            logger.info(f"Deleted {file_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete {file_path}: {e}")
            return False


if __name__ == "__main__":
    # Test storage
    import numpy as np
    
    storage = DataStorage()
    
    # Create test data
    dates = pd.date_range(start="2024-01-01", periods=100, freq="15min")
    test_df = pd.DataFrame({
        "open": np.random.uniform(40000, 45000, 100),
        "high": np.random.uniform(40000, 45000, 100),
        "low": np.random.uniform(40000, 45000, 100),
        "close": np.random.uniform(40000, 45000, 100),
        "volume": np.random.uniform(100, 1000, 100),
    }, index=dates)
    
    # Ensure high >= low
    test_df["high"] = test_df[["open", "high", "low", "close"]].max(axis=1)
    test_df["low"] = test_df[["open", "high", "low", "close"]].min(axis=1)
    
    # Save
    storage.save(test_df, "TEST/USDT", "15m")
    
    # Load
    loaded = storage.load("TEST/USDT", "15m")
    print(f"Loaded {len(loaded)} candles")
    
    # Summary
    print(storage.get_data_summary())
    
    # Cleanup
    storage.delete("TEST/USDT", "15m")

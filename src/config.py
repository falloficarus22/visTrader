"""
Configuration management for ViT Trading System.

Provides centralized access to all configuration parameters
with validation and environment variable overrides.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()


@dataclass
class DataConfig:
    """Configuration for data collection."""
    exchanges: List[str] = field(default_factory=lambda: ["binance", "bybit", "okx"])
    trading_pairs: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    primary_timeframe: str = "15m"
    additional_timeframes: List[str] = field(default_factory=lambda: ["1h", "4h"])
    history_days: int = 2920  # ~8 years
    
    # Storage paths
    raw_data_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_data_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    charts_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "charts")
    dataset_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "dataset")


@dataclass
class OrderBlockConfig:
    """Configuration for order block detection."""
    min_move_pct: float = 1.5
    atr_multiplier: float = 2.0
    atr_period: int = 14
    volume_threshold: float = 1.2
    swing_lookback: int = 5
    bos_lookback: int = 10


@dataclass
class ChartConfig:
    """Configuration for chart generation."""
    width: int = 384
    height: int = 384
    candle_count: int = 150
    
    # Colors
    color_up: str = "#26a69a"
    color_down: str = "#ef5350"
    background: str = "#131722"
    volume_alpha: float = 0.5


@dataclass
class ModelConfig:
    """Configuration for ViT model."""
    architecture: str = "vit_base_patch16_384"
    num_classes: int = 3  # NO_TRADE, LONG, SHORT
    pretrained: bool = True
    
    # Training
    batch_size: int = 32
    learning_rate: float = 1e-4
    epochs: int = 100
    early_stopping_patience: int = 10
    optimizer: str = "adamw"
    scheduler: str = "cosine"


@dataclass  
class BacktestConfig:
    """Configuration for backtesting and labeling."""
    risk_reward_ratio: float = 2.0
    stop_loss_buffer: float = 0.002
    train_end: str = "2022-12-31"
    validation_end: str = "2023-06-30"


@dataclass
class TradingConfig:
    """Configuration for live trading."""
    max_open_positions: int = 2
    risk_per_trade: float = 0.02
    max_drawdown: float = 0.15
    daily_loss_limit: float = 0.05
    min_confidence: float = 0.75


@dataclass
class Config:
    """Main configuration class combining all settings."""
    data: DataConfig = field(default_factory=DataConfig)
    order_blocks: OrderBlockConfig = field(default_factory=OrderBlockConfig)
    charts: ChartConfig = field(default_factory=ChartConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    
    @classmethod
    def from_yaml(cls, yaml_path: Optional[Path] = None) -> "Config":
        """Load configuration from YAML file."""
        if yaml_path is None:
            yaml_path = PROJECT_ROOT / "config" / "settings.yaml"
        
        if not yaml_path.exists():
            print(f"Config file not found at {yaml_path}, using defaults")
            return cls()
        
        with open(yaml_path, "r") as f:
            yaml_config = yaml.safe_load(f)
        
        return cls._from_dict(yaml_config)
    
    @classmethod
    def _from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create config from dictionary."""
        data_cfg = config_dict.get("data", {})
        ob_cfg = config_dict.get("order_blocks", {})
        chart_cfg = config_dict.get("charts", {})
        model_cfg = config_dict.get("model", {})
        bt_cfg = config_dict.get("backtesting", {})
        trade_cfg = config_dict.get("trading", {})
        
        return cls(
            data=DataConfig(
                exchanges=data_cfg.get("exchanges", ["binance"]),
                trading_pairs=data_cfg.get("trading_pairs", ["BTC/USDT"]),
                primary_timeframe=data_cfg.get("timeframes", {}).get("primary", "15m"),
                additional_timeframes=data_cfg.get("timeframes", {}).get("additional", []),
                history_days=data_cfg.get("history_days", 2920),
                raw_data_path=PROJECT_ROOT / data_cfg.get("storage", {}).get("raw_data", "data/raw"),
                processed_data_path=PROJECT_ROOT / data_cfg.get("storage", {}).get("processed_data", "data/processed"),
                charts_path=PROJECT_ROOT / data_cfg.get("storage", {}).get("charts", "data/charts"),
                dataset_path=PROJECT_ROOT / data_cfg.get("storage", {}).get("dataset", "data/dataset"),
            ),
            order_blocks=OrderBlockConfig(
                min_move_pct=ob_cfg.get("min_move_pct", 1.5),
                atr_multiplier=ob_cfg.get("atr_multiplier", 2.0),
                atr_period=ob_cfg.get("atr_period", 14),
                volume_threshold=ob_cfg.get("volume_threshold", 1.2),
                swing_lookback=ob_cfg.get("swing_lookback", 5),
                bos_lookback=ob_cfg.get("bos_lookback", 10),
            ),
            charts=ChartConfig(
                width=chart_cfg.get("resolution", {}).get("width", 384),
                height=chart_cfg.get("resolution", {}).get("height", 384),
                candle_count=chart_cfg.get("candle_count", 150),
                color_up=chart_cfg.get("style", {}).get("colorup", "#26a69a"),
                color_down=chart_cfg.get("style", {}).get("colordown", "#ef5350"),
                background=chart_cfg.get("style", {}).get("background", "#131722"),
                volume_alpha=chart_cfg.get("style", {}).get("volume_alpha", 0.5),
            ),
            model=ModelConfig(
                architecture=model_cfg.get("architecture", "vit_base_patch16_384"),
                num_classes=model_cfg.get("num_classes", 3),
                pretrained=model_cfg.get("pretrained", True),
                batch_size=model_cfg.get("training", {}).get("batch_size", 32),
                learning_rate=model_cfg.get("training", {}).get("learning_rate", 1e-4),
                epochs=model_cfg.get("training", {}).get("epochs", 100),
                early_stopping_patience=model_cfg.get("training", {}).get("early_stopping_patience", 10),
                optimizer=model_cfg.get("training", {}).get("optimizer", "adamw"),
                scheduler=model_cfg.get("training", {}).get("scheduler", "cosine"),
            ),
            backtest=BacktestConfig(
                risk_reward_ratio=bt_cfg.get("risk_reward_ratio", 2.0),
                stop_loss_buffer=bt_cfg.get("stop_loss_buffer", 0.002),
                train_end=bt_cfg.get("train_end", "2022-12-31"),
                validation_end=bt_cfg.get("validation_end", "2023-06-30"),
            ),
            trading=TradingConfig(
                max_open_positions=trade_cfg.get("max_open_positions", 2),
                risk_per_trade=trade_cfg.get("risk_per_trade", 0.02),
                max_drawdown=trade_cfg.get("max_drawdown", 0.15),
                daily_loss_limit=trade_cfg.get("daily_loss_limit", 0.05),
                min_confidence=trade_cfg.get("min_confidence", 0.75),
            ),
        )
    
    def ensure_directories(self) -> None:
        """Create all necessary directories."""
        dirs = [
            self.data.raw_data_path,
            self.data.processed_data_path,
            self.data.charts_path,
            self.data.dataset_path,
            self.data.dataset_path / "train" / "winning_trades",
            self.data.dataset_path / "train" / "losing_trades",
            self.data.dataset_path / "train" / "no_trade",
            self.data.dataset_path / "validation" / "winning_trades",
            self.data.dataset_path / "validation" / "losing_trades",
            self.data.dataset_path / "validation" / "no_trade",
            self.data.dataset_path / "test" / "winning_trades",
            self.data.dataset_path / "test" / "losing_trades",
            self.data.dataset_path / "test" / "no_trade",
            PROJECT_ROOT / "logs",
            PROJECT_ROOT / "models",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config.from_yaml()

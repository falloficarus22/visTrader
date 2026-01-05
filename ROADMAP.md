# ViT Trading System - Roadmap

_Computer Vision based Trading System using Vision Transformers_

## ✅ Implementation Status

### Phase 1: Data Infrastructure ✅ COMPLETE
- [x] CCXT integration for exchange connectivity (Binance, Bybit, OKX)
- [x] Multi-exchange data collection with fallback
- [x] Rate limiting and gap detection
- [x] Parquet storage with validation
- [x] Configuration management system
- **Files**: `src/data/collector.py`, `src/data/storage.py`, `scripts/collect_data.py`

### Phase 2: Order Block Logic ✅ COMPLETE
- [x] Swing high/low detection algorithm
- [x] Break of Structure (BOS) detection
- [x] Change of Character (CHoCH) detection  
- [x] Order block identification (bullish/bearish)
- [x] Volume and ATR-based filtering
- **Files**: `src/order_blocks/market_structure.py`, `src/order_blocks/detector.py`

### Phase 3: Chart Rendering ✅ COMPLETE
- [x] mplfinance integration for candlestick charts
- [x] Order block rectangle visualization
- [x] ML-optimized clean rendering (no axes/labels)
- [x] Batch chart generation
- **Files**: `src/charts/renderer.py`

### Phase 4: Training Data Generation ✅ COMPLETE
- [x] Backtesting engine for labeling
- [x] Automated WIN/LOSS classification
- [x] Temporal train/val/test splits
- [x] Metadata JSON generation
- **Files**: `scripts/generate_dataset.py`

### Phase 5: ViT Model Development ✅ COMPLETE
- [x] Pre-trained ViT with timm
- [x] Custom classification head (NO_TRADE/LONG/SHORT)
- [x] Optional confidence output
- [x] PyTorch Dataset with augmentation
- [x] Class weighting for imbalanced data
- **Files**: `src/model/vit_model.py`, `src/model/dataset.py`, `scripts/train_model.py`

### Phase 6: Inference & Trade Execution 🔄 NEXT
- [ ] Real-time data pipeline
- [ ] Live inference engine
- [ ] Trade execution via CCXT
- [ ] Position management
- [ ] Risk management

### Phase 7: Frontend & Monitoring ⏳ PENDING
- [ ] Streamlit dashboard
- [ ] Performance metrics display
- [ ] Trade history visualization
- [ ] Telegram/Discord alerts

### Phase 8: Deployment ⏳ PENDING
- [ ] Docker containerization
- [ ] Cloud deployment setup
- [ ] Paper trading mode
- [ ] Production deployment

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Collect data (quick test - 7 days)
python scripts/collect_data.py --quick

# 3. Generate training dataset
python scripts/generate_dataset.py --pairs BTC/USDT

# 4. Train the model
python scripts/train_model.py --epochs 50
```

## 📁 Project Structure

```
visTrader/
├── config/
│   └── settings.yaml       # Central configuration
├── scripts/
│   ├── collect_data.py     # Data collection CLI
│   ├── generate_dataset.py # Dataset generation
│   └── train_model.py      # Model training
├── src/
│   ├── data/
│   │   ├── collector.py    # CCXT data collection
│   │   └── storage.py      # Parquet storage
│   ├── order_blocks/
│   │   ├── market_structure.py  # Swing/BOS detection
│   │   └── detector.py     # Order block detection
│   ├── charts/
│   │   └── renderer.py     # Chart image generation
│   └── model/
│       ├── vit_model.py    # ViT architecture
│       └── dataset.py      # PyTorch dataset
├── data/                   # Data storage (gitignored)
├── models/                 # Trained models (gitignored)
└── requirements.txt
```

## Notes
- Training data temporal split: Train (≤2022), Val (2023 H1), Test (2023 H2+)
- Target metrics: >55% accuracy, >1:2 RR, <15% max drawdown
- Start with paper trading before live deployment
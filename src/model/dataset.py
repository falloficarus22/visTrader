"""
PyTorch Dataset for loading trading chart images.
"""

import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from loguru import logger

from ..config import config


class TradingChartDataset(Dataset):
    """Dataset for trading chart images."""
    
    LABEL_MAP = {"winning_trades": 0, "losing_trades": 1, "no_trade": 2}
    
    def __init__(self, root_dir: Optional[Path] = None, split: str = "train",
                 transform: Optional[Callable] = None):
        self.root_dir = Path(root_dir) if root_dir else config.data.dataset_path
        self.split_dir = self.root_dir / split
        self.transform = transform or self._default_transform(split)
        self.samples: List[Tuple[Path, int]] = []
        self._load_samples()
        logger.info(f"Loaded {len(self.samples)} samples for {split}")
    
    def _default_transform(self, split: str) -> transforms.Compose:
        base = [transforms.Resize((config.charts.height, config.charts.width)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        if split == "train":
            base.insert(1, transforms.ColorJitter(brightness=0.1, contrast=0.1))
        return transforms.Compose(base)
    
    def _load_samples(self) -> None:
        if not self.split_dir.exists():
            return
        for name, idx in self.LABEL_MAP.items():
            label_dir = self.split_dir / name
            if label_dir.exists():
                for p in label_dir.glob("*.png"):
                    self.samples.append((p, idx))
        np.random.shuffle(self.samples)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image), label
    
    def get_class_weights(self) -> torch.Tensor:
        counts = [sum(1 for _, l in self.samples if l == i) for i in range(3)]
        total = sum(counts)
        return torch.tensor([total / (3 * c) if c > 0 else 1.0 for c in counts])


def create_dataloaders(batch_size: int = 32, num_workers: int = 4) -> Tuple[DataLoader, ...]:
    datasets = [TradingChartDataset(split=s) for s in ["train", "validation", "test"]]
    return tuple(DataLoader(d, batch_size=batch_size, shuffle=i==0, 
                           num_workers=num_workers, pin_memory=True) for i, d in enumerate(datasets))

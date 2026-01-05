#!/usr/bin/env python3
"""
Training Script for ViT Trading Model.

Usage:
    python scripts/train_model.py --epochs 50 --batch-size 32
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from loguru import logger

from src.config import config, PROJECT_ROOT
from src.model.vit_model import TradingViT
from src.model.dataset import TradingChartDataset, create_dataloaders


class Trainer:
    """Training manager for ViT model."""
    
    def __init__(self, model: TradingViT, device: str = "cuda",
                 lr: float = 1e-4, epochs: int = 50, patience: int = 10):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.patience = patience
        
        # Get class weights for imbalanced data
        train_dataset = TradingChartDataset(split="train")
        class_weights = train_dataset.get_class_weights().to(device)
        
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.save_dir = PROJECT_ROOT / "models"
        self.save_dir.mkdir(exist_ok=True)
    
    def train_epoch(self, loader) -> tuple:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        
        pbar = tqdm(loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            logits, _ = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=loss.item(), acc=correct/total)
        
        return total_loss / len(loader), correct / total
    
    @torch.no_grad()
    def validate(self, loader) -> tuple:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            logits, _ = self.model(images)
            loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        return total_loss / len(loader), correct / total
    
    def train(self, train_loader, val_loader) -> dict:
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        for epoch in range(self.epochs):
            logger.info(f"\nEpoch {epoch+1}/{self.epochs}")
            
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            self.scheduler.step()
            
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            
            logger.info(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.patience_counter = 0
                self.model.save(self.save_dir / "best_model.pt")
                logger.info(f"✓ New best model saved (acc: {val_acc:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model", default="vit_tiny_patch16_384")
    args = parser.parse_args()
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Create model
    model = TradingViT(model_name=args.model, num_classes=3, pretrained=True)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(args.batch_size)
    
    # Train
    trainer = Trainer(model, device, lr=args.lr, epochs=args.epochs)
    history = trainer.train(train_loader, val_loader)
    
    # Final test
    test_loss, test_acc = trainer.validate(test_loader)
    logger.info(f"\nTest Accuracy: {test_acc:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

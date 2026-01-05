"""
Vision Transformer model for trading signal classification.

Uses pre-trained ViT with custom classification head for
NO_TRADE, LONG, SHORT predictions.
"""

from pathlib import Path
from typing import Optional, Dict, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from loguru import logger

from ..config import config


class TradingViT(nn.Module):
    """
    Vision Transformer for trading signal classification.
    
    Architecture:
    - Pre-trained ViT backbone (timm)
    - Custom classification head with dropout
    - Optional confidence output head
    
    Classes:
    0: NO_TRADE - No clear signal
    1: LONG - Bullish order block, expect price up
    2: SHORT - Bearish order block, expect price down
    """
    
    CLASS_NAMES = ["NO_TRADE", "LONG", "SHORT"]
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        output_confidence: bool = True,
    ):
        """
        Initialize trading ViT model.
        
        Args:
            model_name: timm model name (e.g., "vit_base_patch16_384")
            num_classes: Number of output classes
            pretrained: Use pre-trained weights
            dropout_rate: Dropout rate in classification head
            output_confidence: Add confidence prediction head
        """
        super().__init__()
        
        self.model_name = model_name or config.model.architecture
        self.num_classes = num_classes
        self.output_confidence = output_confidence
        
        # Load pre-trained ViT
        self.backbone = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove original head
        )
        
        # Get feature dimension from backbone
        self.feature_dim = self.backbone.num_features
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
        # Confidence head (optional)
        if output_confidence:
            self.confidence_head = nn.Sequential(
                nn.Linear(self.feature_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 1),
                nn.Sigmoid(),
            )
        else:
            self.confidence_head = None
        
        logger.info(f"Initialized TradingViT with {self.model_name}")
        logger.info(f"  Feature dim: {self.feature_dim}")
        logger.info(f"  Classes: {num_classes}")
    
    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            (logits, confidence) tuple
            - logits: [B, num_classes] class logits
            - confidence: [B, 1] confidence scores (if enabled)
        """
        # Extract features
        features = self.backbone(x)  # [B, feature_dim]
        
        # Classification
        logits = self.classifier(features)  # [B, num_classes]
        
        # Confidence
        confidence = None
        if self.confidence_head is not None:
            confidence = self.confidence_head(features)  # [B, 1]
        
        return logits, confidence
    
    def predict(
        self,
        x: torch.Tensor,
        return_probs: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with class names.
        
        Args:
            x: Input tensor [B, C, H, W]
            return_probs: Also return class probabilities
            
        Returns:
            Dictionary with predictions
        """
        self.eval()
        with torch.no_grad():
            logits, confidence = self.forward(x)
        
        probs = F.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probs, dim=-1)
        
        result = {
            "class_idx": predicted_class,
            "class_names": [self.CLASS_NAMES[idx] for idx in predicted_class.cpu().numpy()],
            "max_prob": probs.max(dim=-1).values,
        }
        
        if confidence is not None:
            result["confidence"] = confidence.squeeze(-1)
        
        if return_probs:
            result["probs"] = probs
        
        return result
    
    def get_attention_maps(
        self,
        x: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Get attention maps from all transformer layers.
        
        Useful for model interpretability and debugging.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            List of attention maps from each layer
        """
        attention_maps = []
        
        # Register hooks to capture attention
        hooks = []
        
        def hook_fn(module, input, output):
            # Capture attention weights
            if hasattr(output, 'attention_weights'):
                attention_maps.append(output.attention_weights)
        
        # Register hooks on attention layers
        for block in self.backbone.blocks:
            hook = block.attn.register_forward_hook(hook_fn)
            hooks.append(hook)
        
        # Forward pass
        with torch.no_grad():
            self.backbone(x)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        return attention_maps
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters for fine-tuning only the head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen")
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen")
    
    def save(self, path: Path) -> None:
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "output_confidence": self.output_confidence,
            "feature_dim": self.feature_dim,
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Saved model to {path}")
    
    @classmethod
    def load(cls, path: Path, device: str = "cuda") -> "TradingViT":
        """
        Load model from checkpoint.
        
        Args:
            path: Path to checkpoint
            device: Device to load model on
            
        Returns:
            Loaded model
        """
        checkpoint = torch.load(path, map_location=device)
        
        model = cls(
            model_name=checkpoint["model_name"],
            num_classes=checkpoint["num_classes"],
            pretrained=False,  # Loading our weights
            output_confidence=checkpoint.get("output_confidence", True),
        )
        
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        
        logger.info(f"Loaded model from {path}")
        return model


class TradingViTEnsemble(nn.Module):
    """
    Ensemble of multiple ViT models for robust predictions.
    
    Combines predictions from multiple models using
    averaging or voting strategies.
    """
    
    def __init__(
        self,
        models: List[TradingViT],
        strategy: str = "average",
    ):
        """
        Initialize ensemble.
        
        Args:
            models: List of TradingViT models
            strategy: Combination strategy ("average", "vote")
        """
        super().__init__()
        self.models = nn.ModuleList(models)
        self.strategy = strategy
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Ensemble forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Combined (logits, confidence)
        """
        all_logits = []
        all_confidences = []
        
        for model in self.models:
            logits, confidence = model(x)
            all_logits.append(logits)
            if confidence is not None:
                all_confidences.append(confidence)
        
        # Combine predictions
        if self.strategy == "average":
            combined_logits = torch.stack(all_logits).mean(dim=0)
        else:  # vote
            probs = torch.stack([F.softmax(l, dim=-1) for l in all_logits])
            combined_logits = probs.mean(dim=0)  # Average probabilities
        
        combined_confidence = None
        if all_confidences:
            combined_confidence = torch.stack(all_confidences).mean(dim=0)
        
        return combined_logits, combined_confidence


if __name__ == "__main__":
    # Test model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create model
    model = TradingViT(
        model_name="vit_tiny_patch16_384",  # Smaller for testing
        num_classes=3,
        pretrained=True,
    ).to(device)
    
    # Test input
    batch_size = 4
    x = torch.randn(batch_size, 3, 384, 384).to(device)
    
    # Forward pass
    logits, confidence = model(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Confidence shape: {confidence.shape}")
    
    # Predictions
    preds = model.predict(x, return_probs=True)
    print(f"\nPredicted classes: {preds['class_names']}")
    print(f"Confidence: {preds['confidence'].cpu().numpy()}")
    print(f"Class probs:\n{preds['probs'].cpu().numpy()}")
    
    # Model size
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

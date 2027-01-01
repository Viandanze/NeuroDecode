"""
Transfer Learning Module for EEG-based BCI
Cross-subject transfer learning with several transfer strategies

Main features:
1. Fine-tuning strategies: frozen features / gradual unfreeze / discriminative lr
2. Domain Adaptation: DANN + CORAL
3. Pretrain-Finetune workflow
4. Leave-One-Subject-Out evaluation

Author: Viandanze
"""

import os
import copy
import logging
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, StepLR

from ..models.eegnet import EEGNet, EEGNetClassifier
from .trainer import Trainer, TrainingConfig, EEGDataset, set_seed

logger = logging.getLogger(__name__)


class FreezeStrategy(Enum):
    """Freezing strategy enum"""
    NONE = "none"              # no freezing, everything is trainable
    FROZEN_BACKBONE = "frozen_backbone"  # freeze the backbone, train the head only
    GRADUAL_UNFREEZE = "gradual_unfreeze"  # unfreeze layer by layer
    DISCRIMINATIVE = "discriminative"  # discriminative learning rates


class TransferMode(Enum):
    """Transfer mode enum"""
    FINE_TUNE = "fine_tune"
    DANN = "dann"
    CORAL = "coral"
    PRETRAIN_FINETUNE = "pretrain_finetune"


@dataclass
class TransferConfig:
    """
    Transfer learning configuration
    
    Attributes:
        mode: transfer mode
        freeze_strategy: freezing strategy
        base_lr: base learning rate
        feature_lr_factor: lr factor for the feature layers
        classifier_lr_factor: lr factor for the classifier
        weight_decay: weight decay
        dann_lambda: weight of the DANN domain adversarial loss
        coral_alpha: weight of the CORAL alignment loss
        gradual_unfreeze_epochs: epoch interval between unfreezing steps
        warmup_epochs: number of warmup epochs
        device: device
        seed: random seed
    """
    mode: TransferMode = TransferMode.FINE_TUNE
    freeze_strategy: FreezeStrategy = FreezeStrategy.DISCRIMINATIVE
    base_lr: float = 0.001
    feature_lr_factor: float = 0.1
    classifier_lr_factor: float = 1.0
    weight_decay: float = 0.01
    dann_lambda: float = 1.0
    coral_alpha: float = 1.0
    gradual_unfreeze_epochs: int = 20
    warmup_epochs: int = 5
    device: str = "auto"
    seed: int = 42
    # extra arguments
    early_stopping_patience: int = 15
    batch_size: int = 64
    max_epochs: int = 100
    log_interval: int = 10
    
    def __post_init__(self):
        """Coerce the types"""
        if isinstance(self.mode, str):
            self.mode = TransferMode(self.mode)
        if isinstance(self.freeze_strategy, str):
            self.freeze_strategy = FreezeStrategy(self.freeze_strategy)


class _GradientReversalFn(torch.autograd.Function):
    """autograd gradient reversal: identity forward, multiply the gradient by -lambda backward.

    It must be called through torch.autograd.Function.apply, otherwise the backward pass has no effect
    (a plain backward method on an nn.Module is not part of autograd).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer (GRL)

    Identity in the forward pass, multiplies the gradient by -lambda in the backward pass; used by DANN (Domain Adversarial Neural Network)

    Formula:
        Forward: y = x
        Backward: dL/dx = -lambda * dL/dy

    Args:
        lambda_: reversal strength
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Identity forward; backward multiplies by -lambda through autograd.Function"""
        return _GradientReversalFn.apply(x, self.lambda_)

    def extra_repr(self) -> str:
        return f"lambda_={self.lambda_}"


class DomainClassifier(nn.Module):
    """
    Domain Classifier
    
    Used by DANN to tell whether a sample comes from the source or the target domain
    Contains the GRL (Gradient Reversal Layer)
    
    Structure:
        GlobalAvgPool -> Linear -> ReLU -> Dropout -> Linear -> Sigmoid
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        lambda_: float = 1.0,
    ):
        """
        Args:
            in_features: input feature dimension
            hidden_dim: hidden layer dimension
            lambda_: GRL reversal strength
        """
        super().__init__()
        
        # gradient reversal layer
        self.grl = GradientReversalLayer(lambda_)
        
        # domain classifier network
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),  # binary: source domain / target domain
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: feature tensor
            
        Returns:
            domain prediction probability
        """
        x = self.grl(x)
        x = self.classifier(x)
        return torch.sigmoid(x)


class TransferModel(nn.Module):
    """
    Transfer learning model wrapper
    
    Supported strategies:
    1. Standard transfer: backbone + classifier head
    2. DANN: backbone + classifier head + domain classifier
    3. CORAL: backbone + classifier head + CORAL loss
    
    Args:
        backbone: feature extractor (EEGNet)
        n_classes: number of classes
        use_domain_classifier: whether to attach the domain classifier
        dann_lambda: GRL strength for DANN
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        n_classes: int,
        use_domain_classifier: bool = False,
        dann_lambda: float = 1.0,
    ):
        super().__init__()
        
        self.backbone = backbone
        self.n_classes = n_classes
        self.use_domain_classifier = use_domain_classifier
        
        # output feature dimension of the backbone
        if hasattr(backbone, 'final_features'):
            feat_dim = backbone.final_features
        elif hasattr(backbone, 'classifier'):
            # read it from the classifier
            feat_dim = self._get_backbone_features_dim(backbone)
        else:
            feat_dim = 64  # fallback value
        
        # classifier head
        self.classifier = nn.Linear(feat_dim, n_classes)
        
        # domain classifier (used by DANN)
        if use_domain_classifier:
            self.domain_classifier = DomainClassifier(
                in_features=feat_dim,
                hidden_dim=64,
                lambda_=dann_lambda,
            )
        else:
            self.domain_classifier = None
    
    def _get_backbone_features_dim(self, backbone: nn.Module) -> int:
        """Infer the backbone feature dimension"""
        # try to infer it with a forward pass
        try:
            dummy = torch.randn(1, 1, 64, 321)
            with torch.no_grad():
                # features before pooling
                x = backbone.conv_temporal(dummy)
                x = backbone.conv_spatial(x)
                x = backbone.pool1(x)
                x = backbone.dropout1(x)
                x = backbone.conv_separable_depth(x)
                x = backbone.conv_separable_point(x)
                x = backbone.pool2(x)
                return x.shape[1] * x.shape[2] * x.shape[3]
        except Exception:
            return 64
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features (for domain analysis)
        
        Args:
            x: input EEG data
            
        Returns:
            feature vector
        """
        # 3D input (B, ch, time): add the channel axis, same as extract_features
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # forward up to the pooling layer
        x = self.backbone.conv_temporal(x)
        if hasattr(self.backbone, 'bn1'):
            x = self.backbone.bn1(x)
        x = F.elu(x)
        
        x = self.backbone.conv_spatial(x)
        if hasattr(self.backbone, 'bn2'):
            x = self.backbone.bn2(x)
        x = F.elu(x)
        x = self.backbone.pool1(x)
        x = self.backbone.dropout1(x)
        
        x = self.backbone.conv_separable_depth(x)
        if hasattr(self.backbone, 'bn3'):
            x = self.backbone.bn3(x)
        x = F.elu(x)
        x = self.backbone.conv_separable_point(x)
        x = F.elu(x)
        x = self.backbone.pool2(x)
        x = self.backbone.dropout2(x)
        
        # flatten
        features = x.view(x.size(0), -1)
        return features
    
    def forward(
        self,
        x: torch.Tensor,
        return_domain: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: input data
            return_domain: whether to return the domain prediction
            
        Returns:
            dict with class logits and the domain prediction
        """
        features = self.get_features(x)
        logits = self.classifier(features)
        
        result = {'logits': logits, 'features': features}
        
        if self.use_domain_classifier and return_domain:
            domain_pred = self.domain_classifier(features)
            result['domain_pred'] = domain_pred
        
        return result
    
    def extract_features(self, x: torch.Tensor) -> np.ndarray:
        """
        Extract features in batches
        
        Args:
            x: input tensor
            
        Returns:
            numpy array of features
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(1)
            features = self.get_features(x)
            return features.cpu().numpy()


class TransferTrainer:
    """
    Transfer learning trainer
    
    Supports:
    1. standard fine-tuning
    2. DANN domain adversarial transfer
    3. CORAL alignment
    4. gradual unfreezing
    
    Args:
        model: TransferModel instance
        config: TransferConfig
    """
    
    def __init__(
        self,
        model: TransferModel,
        config: TransferConfig,
    ):
        self.model = model
        self.config = config
        
        # pick the device
        if config.device == "auto":
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device
        
        self.model.to(self.device)
        
        # seed everything
        set_seed(config.seed)
        
        # training state
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.training_history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'domain_loss': [], 'coral_loss': [],
            'lr': [],
        }
        
        # apply the freezing strategy
        self._apply_freeze_strategy()
    
    def _apply_freeze_strategy(self) -> None:
        """Apply the freezing strategy"""
        if self.config.freeze_strategy == FreezeStrategy.NONE:
            return
        
        if self.config.freeze_strategy == FreezeStrategy.FROZEN_BACKBONE:
            # freeze the backbone
            for param in self.model.backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone frozen, only classifier trainable")
        
        elif self.config.freeze_strategy == FreezeStrategy.GRADUAL_UNFREEZE:
            # prepare gradual unfreezing, applied later
            self._unfreeze_schedule = []
            logger.info("Gradual unfreezing scheduled")
        
        elif self.config.freeze_strategy == FreezeStrategy.DISCRIMINATIVE:
            # discriminative lr is set in the optimizer
            logger.info("Discriminative learning rates configured")
    
    def _get_optimizer(self) -> torch.optim.Optimizer:
        """
        Create the optimizer, with discriminative learning rates
        
        feature layers: lr * feature_lr_factor
        classifier: lr * classifier_lr_factor
        """
        feature_params = []
        classifier_params = []
        
        # classifier head parameters
        classifier_params.extend(list(self.model.classifier.parameters()))
        
        # domain classifier parameters
        if self.model.domain_classifier is not None:
            classifier_params.extend(
                list(self.model.domain_classifier.parameters())
            )
        
        # backbone parameters
        feature_params.extend(list(self.model.backbone.parameters()))
        
        optimizer_params = [
            {'params': feature_params, 'lr': self.config.base_lr * self.config.feature_lr_factor},
            {'params': classifier_params, 'lr': self.config.base_lr * self.config.classifier_lr_factor},
        ]
        
        return AdamW(optimizer_params, weight_decay=self.config.weight_decay)
    
    def _get_scheduler(self, optimizer: torch.optim.Optimizer):
        """Create the learning rate scheduler"""
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=20,
            T_mult=2,
            eta_min=1e-6,
        )
    
    def _compute_coral_loss(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the CORAL loss
        
        CORAL = 1/4 * ||C_S - C_T||_F^2
        
        where C_S and C_T are the covariance matrices of the source and target domain
        
        Args:
            source_features: source domain features
            target_features: target domain features
            
        Returns:
            CORAL loss
        """
        def coral_cov(x: torch.Tensor) -> torch.Tensor:
            """Compute a covariance matrix"""
            x = x - x.mean(dim=0, keepdim=True)
            # covariance of the d-dimensional vectors
            d = x.shape[1]
            # add l2 regularisation to keep it invertible
            cov = torch.mm(x.t(), x) / (x.shape[0] - 1) + torch.eye(d, device=x.device) * 1e-3
            return cov
        
        c_source = coral_cov(source_features)
        c_target = coral_cov(target_features)
        
        # squared Frobenius norm
        loss = torch.sum((c_source - c_target) ** 2) / 4
        return loss
    
    def _compute_dann_loss(
        self,
        domain_logits: torch.Tensor,
        domain_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the DANN domain adversarial loss
        
        Args:
            domain_logits: domain prediction logits
            domain_labels: domain labels (0 = source, 1 = target)
            
        Returns:
            cross-entropy loss of the domain classifier
        """
        return F.binary_cross_entropy(domain_logits, domain_labels)
    
    def _train_epoch_dann(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        source_domain_label: float = 0.0,
        target_domain_label: float = 1.0,
    ) -> Dict[str, float]:
        """
        Train one DANN epoch
        
        Train on a mix of source and target domain data
        
        Args:
            loader: loader yielding (source_x, target_x, labels)
            optimizer: optimizer
            source_domain_label: source domain label
            target_domain_label: target domain label
            
        Returns:
            training metrics dict
        """
        self.model.train()
        
        total_loss = 0.0
        total_class_loss = 0.0
        total_domain_loss = 0.0
        correct = 0
        total = 0
        
        for batch in loader:
            # unpack the batch
            if len(batch) == 3:
                source_x, target_x, labels = batch
            else:
                source_x, labels = batch
                target_x = None
            
            # source domain data
            source_x = source_x.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            # forward pass
            outputs = self.model(source_x, return_domain=True)
            logits = outputs['logits']
            
            # classification loss
            class_loss = F.cross_entropy(logits, labels)
            
            # domain adversarial loss (source data only)
            if target_x is not None and self.model.domain_classifier is not None:
                target_x = target_x.to(self.device)
                
                # stack both domains for the domain classifier
                combined_x = torch.cat([source_x, target_x], dim=0)
                combined_outputs = self.model(combined_x, return_domain=True)
                
                # domain labels
                n_source = source_x.size(0)
                n_target = target_x.size(0)
                domain_labels = torch.tensor(
                    [source_domain_label] * n_source + [target_domain_label] * n_target,
                    device=self.device,
                ).unsqueeze(1).float()
                
                # domain loss
                domain_loss = self._compute_dann_loss(
                    combined_outputs['domain_pred'], domain_labels
                )
                
                # total loss
                loss = class_loss + self.config.dann_lambda * domain_loss
                
                # backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                total_class_loss += class_loss.item()
                total_domain_loss += domain_loss.item()
                
                # bookkeeping
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            else:
                loss = class_loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                total_class_loss += loss.item()
                
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        n_batches = max(len(loader), 1)
        return {
            'loss': total_loss / n_batches,
            'class_loss': total_class_loss / n_batches,
            'domain_loss': total_domain_loss / n_batches,
            'accuracy': correct / total if total > 0 else 0.0,
        }
    
    def _train_epoch_coral(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """
        Train one CORAL epoch
        
        Alternate between source and target domain batches
        
        Args:
            source_loader: source domain loader
            target_loader: target domain loader
            optimizer: optimizer
            
        Returns:
            training metrics dict
        """
        self.model.train()
        
        total_loss = 0.0
        total_class_loss = 0.0
        total_coral_loss = 0.0
        correct = 0
        total = 0
        
        # iterator over the target domain
        target_iter = iter(target_loader)
        
        for source_batch in source_loader:
            try:
                target_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target_batch = next(target_iter)
            
            source_x, labels = source_batch
            target_x = target_batch if isinstance(target_batch, torch.Tensor) else target_batch[0]
            
            source_x = source_x.to(self.device)
            target_x = target_x.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            # extract features
            source_features = self.model.get_features(source_x)
            target_features = self.model.get_features(target_x)
            
            # classification loss
            logits = self.model.classifier(source_features)
            class_loss = F.cross_entropy(logits, labels)
            
            # CORAL loss
            coral_loss = self._compute_coral_loss(source_features, target_features)
            
            # total loss
            loss = class_loss + self.config.coral_alpha * coral_loss
            
            # backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_class_loss += class_loss.item()
            total_coral_loss += coral_loss.item()
            
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        n_batches = max(len(source_loader), 1)
        return {
            'loss': total_loss / n_batches,
            'class_loss': total_class_loss / n_batches,
            'coral_loss': total_coral_loss / n_batches,
            'accuracy': correct / total if total > 0 else 0.0,
        }
    
    def _train_epoch_standard(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """Train one standard epoch"""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = F.cross_entropy(outputs['logits'], y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs['logits'].max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
        
        n_batches = max(len(loader), 1)
        return {
            'loss': total_loss / n_batches,
            'accuracy': correct / total if total > 0 else 0.0,
        }
    
    def _validate(self, loader: DataLoader) -> Dict[str, float]:
        """Validate"""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X, y in loader:
                X, y = X.to(self.device), y.to(self.device)
                outputs = self.model(X)
                loss = F.cross_entropy(outputs['logits'], y)
                
                total_loss += loss.item()
                _, predicted = outputs['logits'].max(1)
                total += y.size(0)
                correct += predicted.eq(y).sum().item()
        
        n_batches = max(len(loader), 1)
        return {
            'loss': total_loss / n_batches,
            'accuracy': correct / total if total > 0 else 0.0,
        }
    
    def _gradual_unfreeze_step(self, epoch: int) -> None:
        """
        Gradual unfreezing step
        
        Unfreeze more backbone layers after the given epoch
        
        Args:
            epoch: current epoch
        """
        if self.config.freeze_strategy != FreezeStrategy.GRADUAL_UNFREEZE:
            return
        
        # turn it into a list so it can be modified
        backbone_params = list(self.model.backbone.parameters())
        n_layers = len(backbone_params)
        unfreeze_after = self.config.gradual_unfreeze_epochs
        
        # how many layers should be unfrozen by now
        layers_to_unfreeze = min(
            (epoch // unfreeze_after) * (n_layers // 5),
            n_layers
        )
        
        for i, param in enumerate(backbone_params):
            if i >= n_layers - layers_to_unfreeze:
                param.requires_grad = True
        
        if layers_to_unfreeze > 0:
            logger.info(f"Epoch {epoch}: Unfroze {layers_to_unfreeze}/{n_layers} backbone layers")
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        source_val_loader: Optional[DataLoader] = None,
        target_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """
        Train the model
        
        Args:
            train_loader: training data loader
            val_loader: validation data loader
            source_val_loader: source domain validation loader (for DANN/CORAL)
            target_loader: target domain loader (for DANN/CORAL)
            epochs: number of epochs
            
        Returns:
            training history
        """
        epochs = epochs or self.config.max_epochs
        
        optimizer = self._get_optimizer()
        scheduler = self._get_scheduler(optimizer)
        
        patience_counter = 0
        
        for epoch in range(epochs):
            self.current_epoch = epoch + 1
            
            # gradual unfreezing
            self._gradual_unfreeze_step(epoch)
            
            # train
            if self.config.mode == TransferMode.DANN:
                metrics = self._train_epoch_dann(train_loader, optimizer)
            elif self.config.mode == TransferMode.CORAL and target_loader is not None:
                metrics = self._train_epoch_coral(
                    train_loader, target_loader, optimizer
                )
            else:
                metrics = self._train_epoch_standard(train_loader, optimizer)
            
            # update the history
            self.training_history['train_loss'].append(metrics.get('loss', 0))
            self.training_history['train_acc'].append(metrics.get('accuracy', 0))
            
            if 'domain_loss' in metrics:
                self.training_history['domain_loss'].append(metrics['domain_loss'])
            if 'coral_loss' in metrics:
                self.training_history['coral_loss'].append(metrics['coral_loss'])
            
            # validate
            if val_loader is not None:
                val_metrics = self._validate(val_loader)
                self.training_history['val_loss'].append(val_metrics['loss'])
                self.training_history['val_acc'].append(val_metrics['accuracy'])
                
                # Early stopping
                if val_metrics['accuracy'] > self.best_accuracy:
                    self.best_accuracy = val_metrics['accuracy']
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
            
            # step the scheduler
            scheduler.step()
            self.training_history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # logging
            if epoch % self.config.log_interval == 0:
                msg = f"Epoch {epoch+1}/{epochs} | "
                msg += f"Loss: {metrics.get('loss', 0):.4f}, "
                msg += f"Acc: {metrics.get('accuracy', 0):.4f}"
                if val_loader is not None:
                    msg += f" | Val Acc: {val_metrics['accuracy']:.4f}"
                logger.info(msg)
        
        return self.training_history
    
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model
        
        Args:
            loader: test data loader
            
        Returns:
            evaluation metrics
        """
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                outputs = self.model(X)
                probs = F.softmax(outputs['logits'], dim=1)
                _, preds = outputs['logits'].max(1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = (all_preds == all_labels).mean()
        
        return {
            'accuracy': accuracy,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
        }
    
    def save_model(self, path: str) -> None:
        """Save the model"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': {
                'n_classes': self.model.n_classes,
                'use_domain_classifier': self.model.use_domain_classifier,
            },
            'best_accuracy': self.best_accuracy,
            'training_history': self.training_history,
        }, path)
        
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str) -> None:
        """Load the model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_accuracy = checkpoint.get('best_accuracy', 0.0)
        self.training_history = checkpoint.get('training_history', self.training_history)
        
        logger.info(f"Model loaded from {path}")


def create_transfer_model(
    n_channels: int,
    n_times: int,
    n_classes: int,
    config: TransferConfig,
) -> TransferModel:
    """
    Create a transfer learning model
    
    Args:
        n_channels: number of EEG channels
        n_times: number of time samples
        n_classes: number of classes
        config: transfer learning configuration
        
    Returns:
        TransferModel instance
    """
    # build the EEGNet backbone
    backbone = EEGNet(
        n_channels=n_channels,
        n_times=n_times,
        n_classes=n_classes,
        F1=8,
        D=2,
        kernel_length=64,
        dropout_rate=0.5,
    )
    
    # decide whether to attach the domain classifier
    use_domain_classifier = (
        config.mode == TransferMode.DANN or
        config.freeze_strategy == FreezeStrategy.DISCRIMINATIVE
    )
    
    model = TransferModel(
        backbone=backbone,
        n_classes=n_classes,
        use_domain_classifier=use_domain_classifier,
        dann_lambda=config.dann_lambda,
    )
    
    return model


def pretrain_on_subjects(
    subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
    config: TransferConfig,
    val_subject: Optional[int] = None,
    n_epochs: int = 50,
) -> TransferModel:
    """
    Pretrain on several subjects
    
    Pretrain the model on data from several source domain subjects
    
    Args:
        subject_data: dict mapping subject id to (data, labels)
        config: transfer learning configuration
        val_subject: subject id used for validation
        n_epochs: pretraining epochs per subject
        
    Returns:
        the pretrained model
    """
    # concatenate all subject data
    all_X = []
    all_y = []
    
    for subj_id, (X, y) in subject_data.items():
        if subj_id != val_subject:
            all_X.append(X)
            all_y.append(y)
    
    X_train = np.concatenate(all_X, axis=0)
    y_train = np.concatenate(all_y, axis=0)
    
    # shuffle
    indices = np.random.permutation(len(X_train))
    X_train = X_train[indices]
    y_train = y_train[indices]
    
    # build the data loader
    n_channels = X_train.shape[1]
    n_times = X_train.shape[2]
    
    # build the model
    model = create_transfer_model(
        n_channels=n_channels,
        n_times=n_times,
        n_classes=len(np.unique(y_train)),
        config=config,
    )
    
    # build the trainer
    trainer = TransferTrainer(model, config)
    
    # build the data loader
    train_dataset = EEGDataset(X_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    
    # validation data
    val_loader = None
    if val_subject is not None and val_subject in subject_data:
        X_val, y_val = subject_data[val_subject]
        val_dataset = EEGDataset(X_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
    
    # pretrain
    logger.info(f"Pretraining on {len(X_train)} samples for {n_epochs} epochs")
    trainer.train(train_loader, val_loader, epochs=n_epochs)
    
    return model


def finetune_on_target(
    pretrained_model: TransferModel,
    source_data: Tuple[np.ndarray, np.ndarray],
    target_data: Tuple[np.ndarray, np.ndarray],
    config: TransferConfig,
    n_epochs: Optional[int] = None,
) -> Tuple[TransferModel, Dict[str, Any]]:
    """
    Fine-tune a pretrained model on the target subject
    
    Args:
        pretrained_model: pretrained model
        source_data: source domain data (X, y)
        target_data: target domain data (X, y)
        config: transfer learning configuration
        n_epochs: number of fine-tuning epochs
        
    Returns:
        (fine-tuned model, training history)
    """
    X_source, y_source = source_data
    X_target, y_target = target_data
    
    # configure the fine-tuning mode
    finetune_config = copy.deepcopy(config)
    finetune_config.mode = TransferMode.FINE_TUNE
    finetune_config.max_epochs = n_epochs or config.max_epochs
    
    # rebuild the trainer around the pretrained model
    trainer = TransferTrainer(pretrained_model, finetune_config)
    
    # build the data loader
    if config.mode == TransferMode.DANN:
        # DANN: mix source and target domain data
        source_dataset = EEGDataset(X_source, y_source)
        target_dataset = EEGDataset(X_target, np.zeros(len(X_target)))  # dummy labels
        
        source_loader = DataLoader(
            source_dataset,
            batch_size=config.batch_size // 2,
            shuffle=True,
        )
        target_loader = DataLoader(
            target_dataset,
            batch_size=config.batch_size // 2,
            shuffle=True,
        )
        
        # build the paired loader
        class PairedLoader:
            def __init__(self, source, target):
                self.source_iter = iter(source)
                self.target_iter = iter(target)
                self.source = source
                self.target = target
            
            def __iter__(self):
                self.source_iter = iter(self.source)
                self.target_iter = iter(self.target)
                return self
            
            def __next__(self):
                try:
                    source_batch = next(self.source_iter)
                except StopIteration:
                    raise StopIteration
                
                try:
                    target_batch = next(self.target_iter)
                except StopIteration:
                    self.target_iter = iter(self.target)
                    target_batch = next(self.target_iter)
                
                if len(source_batch) == 2:
                    source_x, labels = source_batch
                    return source_x, target_batch[0], labels
                else:
                    return source_batch, target_batch[0], source_batch[1]
            
            def __len__(self):
                return max(len(self.source), len(self.target))
        
        train_loader = PairedLoader(source_loader, target_loader)
        
        history = trainer.train(
            train_loader,
            target_loader=target_loader,
            epochs=n_epochs,
        )
    elif config.mode == TransferMode.CORAL:
        # CORAL: separate source and target loaders
        source_dataset = EEGDataset(X_source, y_source)
        target_dataset = EEGDataset(X_target, np.zeros(len(X_target)))
        
        source_loader = DataLoader(source_dataset, batch_size=config.batch_size, shuffle=True)
        target_loader = DataLoader(target_dataset, batch_size=config.batch_size, shuffle=True)
        
        history = trainer.train(
            source_loader,
            target_loader=target_loader,
            epochs=n_epochs,
        )
    else:
        # standard fine-tuning: source domain data only
        # mix source data with part of the target data
        n_target_train = int(len(X_target) * 0.5)  # 50% of the target data for training
        X_train = np.concatenate([X_source, X_target[:n_target_train]], axis=0)
        y_train = np.concatenate([y_source, y_target[:n_target_train]], axis=0)
        
        train_dataset = EEGDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        
        # the remaining target data is used for validation
        if n_target_train < len(X_target):
            X_val = X_target[n_target_train:]
            y_val = y_target[n_target_train:]
            val_dataset = EEGDataset(X_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
        else:
            val_loader = None
        
        history = trainer.train(
            train_loader,
            val_loader,
            epochs=n_epochs,
        )
    
    # evaluate on the target domain
    X_test = X_target[n_target_train:] if config.mode != TransferMode.DANN else X_target
    y_test = y_target[n_target_train:] if config.mode != TransferMode.DANN else y_target
    
    if len(X_test) > 0:
        test_dataset = EEGDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=config.batch_size)
        eval_results = trainer.evaluate(test_loader)
    else:
        eval_results = {'accuracy': 0.0}
    
    return pretrained_model, {
        'history': history,
        'test_accuracy': eval_results['accuracy'],
    }


def compute_domain_distance(
    source_features: np.ndarray,
    target_features: np.ndarray,
    method: str = 'coral',
) -> float:
    """
    Compute the distance between domains
    
    Args:
        source_features: source domain features
        target_features: target domain features
        method: 'coral', 'mmd', 'euclidean'
        
    Returns:
        domain distance
    """
    if method == 'coral':
        # CORAL distance: Frobenius distance between covariance matrices
        def covariance(x):
            x = x - x.mean(axis=0)
            return np.cov(x, rowvar=False)
        
        c_source = covariance(source_features)
        c_target = covariance(target_features)
        
        distance = np.sum((c_source - c_target) ** 2)
        return distance / 4
    
    elif method == 'mmd':
        # maximum mean discrepancy (Gaussian kernel)
        def gaussian_kernel(x, y, sigma=1.0):
            diff = x[:, np.newaxis, :] - y[np.newaxis, :, :]
            diff = np.sum(diff ** 2, axis=2)
            return np.exp(-diff / (2 * sigma ** 2))
        
        k_ss = gaussian_kernel(source_features, source_features).mean()
        k_tt = gaussian_kernel(target_features, target_features).mean()
        k_st = gaussian_kernel(source_features, target_features).mean()
        
        return k_ss + k_tt - 2 * k_st
    
    elif method == 'euclidean':
        # euclidean distance between means
        return np.linalg.norm(
            source_features.mean(axis=0) - target_features.mean(axis=0)
        )
    
    else:
        raise ValueError(f"Unknown method: {method}")


# exports
__all__ = [
    'TransferConfig',
    'TransferMode',
    'FreezeStrategy',
    'TransferModel',
    'TransferTrainer',
    'DomainClassifier',
    'GradientReversalLayer',
    'create_transfer_model',
    'pretrain_on_subjects',
    'finetune_on_target',
    'compute_domain_distance',
]

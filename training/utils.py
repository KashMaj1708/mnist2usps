import torch
import numpy as np
import os
from typing import Dict, Any, Optional


class EarlyStopping:
    """
    Early stopping utility to stop training when validation loss stops improving.
    """
    
    def __init__(self, patience=7, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        """Save the best model weights."""
        self.best_weights = model.state_dict().copy()


class LearningRateScheduler:
    """
    Learning rate scheduler with various strategies.
    """
    
    def __init__(self, optimizer, strategy='step', **kwargs):
        self.optimizer = optimizer
        self.strategy = strategy
        self.kwargs = kwargs
        
        if strategy == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, 
                step_size=kwargs.get('step_size', 30),
                gamma=kwargs.get('gamma', 0.1)
            )
        elif strategy == 'exponential':
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=kwargs.get('gamma', 0.95)
            )
        elif strategy == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=kwargs.get('T_max', 100)
            )
        elif strategy == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=kwargs.get('mode', 'min'),
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 10),
                threshold=kwargs.get('threshold', 1e-4)
            )
        else:
            raise ValueError(f"Unknown scheduler strategy: {strategy}")
    
    def step(self, metric=None):
        """Step the scheduler."""
        if self.strategy == 'plateau':
            if metric is not None:
                self.scheduler.step(metric)
        else:
            self.scheduler.step()
    
    def get_lr(self):
        """Get current learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


class ModelCheckpoint:
    """
    Model checkpoint utility to save models during training.
    """
    
    def __init__(self, filepath, monitor='val_loss', mode='min', save_best_only=True, 
                 save_weights_only=False, period=1):
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.period = period
        self.best = None
        self.epochs_since_last_save = 0
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    def __call__(self, epoch, logs, model, optimizer=None):
        self.epochs_since_last_save += 1
        
        if self.epochs_since_last_save >= self.period:
            self.epochs_since_last_save = 0
            
            if self.save_best_only:
                current = logs.get(self.monitor)
                if current is None:
                    print(f"Warning: Can save best model only with {self.monitor} available")
                    return
                
                if self.best is None:
                    self.best = current
                    self.save_model(epoch, model, optimizer, logs)
                else:
                    if self.mode == 'min' and current < self.best:
                        self.best = current
                        self.save_model(epoch, model, optimizer, logs)
                    elif self.mode == 'max' and current > self.best:
                        self.best = current
                        self.save_model(epoch, model, optimizer, logs)
            else:
                self.save_model(epoch, model, optimizer, logs)
    
    def save_model(self, epoch, model, optimizer, logs):
        """Save the model."""
        if self.save_weights_only:
            torch.save(model.state_dict(), self.filepath)
        else:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'logs': logs
            }
            if optimizer is not None:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            torch.save(checkpoint, self.filepath)


class MetricsTracker:
    """
    Utility to track and compute training metrics.
    """
    
    def __init__(self):
        self.metrics = {}
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
    
    def update(self, **kwargs):
        """Update metrics with new values."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
    
    def get_average(self, key):
        """Get average value for a metric."""
        if key not in self.metrics:
            return 0.0
        return np.mean(self.metrics[key])
    
    def get_summary(self):
        """Get summary of all metrics."""
        summary = {}
        for key, values in self.metrics.items():
            summary[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values)
            }
        return summary


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save a checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath, model, optimizer=None):
    """Load a checkpoint."""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

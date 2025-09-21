import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """
    Standard classification loss (Cross-Entropy).
    """
    
    def __init__(self, weight=None, reduction='mean'):
        super(ClassificationLoss, self).__init__()
        self.loss = nn.CrossEntropyLoss(weight=weight, reduction=reduction)
    
    def forward(self, predictions, targets):
        """
        Compute classification loss.
        
        Args:
            predictions: Model predictions (logits)
            targets: True class labels
        
        Returns:
            loss: Classification loss
        """
        return self.loss(predictions, targets)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, predictions, targets):
        """
        Compute focal loss.
        
        Args:
            predictions: Model predictions (logits)
            targets: True class labels
        
        Returns:
            loss: Focal loss
        """
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss for better generalization.
    """
    
    def __init__(self, smoothing=0.1, reduction='mean'):
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(self, predictions, targets):
        """
        Compute label smoothing loss.
        
        Args:
            predictions: Model predictions (logits)
            targets: True class labels
        
        Returns:
            loss: Label smoothing loss
        """
        num_classes = predictions.size(-1)
        log_preds = F.log_softmax(predictions, dim=-1)
        
        # Create smoothed targets
        smooth_targets = torch.zeros_like(predictions)
        smooth_targets.fill_(self.smoothing / (num_classes - 1))
        smooth_targets.scatter_(-1, targets.unsqueeze(-1), 1 - self.smoothing)
        
        loss = -smooth_targets * log_preds
        
        if self.reduction == 'mean':
            return loss.sum(dim=-1).mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss.sum(dim=-1)


class ConsistencyLoss(nn.Module):
    """
    Consistency loss for semi-supervised learning.
    """
    
    def __init__(self, lambda_=1.0):
        super(ConsistencyLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.MSELoss()
    
    def forward(self, predictions1, predictions2):
        """
        Compute consistency loss between two predictions.
        
        Args:
            predictions1: First set of predictions
            predictions2: Second set of predictions
        
        Returns:
            loss: Consistency loss
        """
        return self.lambda_ * self.loss(predictions1, predictions2)


class EntropyLoss(nn.Module):
    """
    Entropy loss for encouraging confident predictions.
    """
    
    def __init__(self, lambda_=1.0):
        super(EntropyLoss, self).__init__()
        self.lambda_ = lambda_
    
    def forward(self, predictions):
        """
        Compute entropy loss.
        
        Args:
            predictions: Model predictions (logits)
        
        Returns:
            loss: Entropy loss
        """
        probs = F.softmax(predictions, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
        return self.lambda_ * entropy.mean()


class KLDivergenceLoss(nn.Module):
    """
    KL divergence loss for distribution matching.
    """
    
    def __init__(self, lambda_=1.0):
        super(KLDivergenceLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, predictions1, predictions2):
        """
        Compute KL divergence loss.
        
        Args:
            predictions1: First distribution (log probabilities)
            predictions2: Second distribution (probabilities)
        
        Returns:
            loss: KL divergence loss
        """
        log_probs1 = F.log_softmax(predictions1, dim=1)
        probs2 = F.softmax(predictions2, dim=1)
        return self.lambda_ * self.loss(log_probs1, probs2)

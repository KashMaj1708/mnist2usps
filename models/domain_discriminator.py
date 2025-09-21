import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainDiscriminator(nn.Module):
    """
    Domain discriminator for adversarial training in CyCADA.
    Distinguishes between source and target domain features.
    """
    
    def __init__(self, feature_dim=500, hidden_dim=256):
        super(DomainDiscriminator, self).__init__()
        
        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Forward pass through the domain discriminator.
        
        Args:
            features: Input features of shape (batch_size, feature_dim)
        
        Returns:
            logits: Domain predictions of shape (batch_size, 1)
        """
        return self.discriminator(features)
    
    def predict_domain(self, features):
        """Get domain predictions (0 for source, 1 for target)."""
        logits = self.forward(features)
        return torch.sigmoid(logits)


class GradientReversalLayer(torch.autograd.Function):
    """
    Gradient Reversal Layer for adversarial training.
    Reverses the gradient during backpropagation.
    """
    
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.lambda_
        return output, None


class GradientReversalModule(nn.Module):
    """
    Module wrapper for Gradient Reversal Layer.
    """
    
    def __init__(self, lambda_=1.0):
        super(GradientReversalModule, self).__init__()
        self.lambda_ = lambda_
    
    def forward(self, x):
        return GradientReversalLayer.apply(x, self.lambda_)


class AdversarialDomainDiscriminator(nn.Module):
    """
    Domain discriminator with gradient reversal for adversarial training.
    """
    
    def __init__(self, feature_dim=500, hidden_dim=256, lambda_=1.0):
        super(AdversarialDomainDiscriminator, self).__init__()
        
        self.grl = GradientReversalModule(lambda_)
        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Forward pass through the adversarial domain discriminator.
        
        Args:
            features: Input features of shape (batch_size, feature_dim)
        
        Returns:
            logits: Domain predictions of shape (batch_size, 1)
        """
        # Apply gradient reversal
        features = self.grl(features)
        return self.discriminator(features)
    
    def predict_domain(self, features):
        """Get domain predictions (0 for source, 1 for target)."""
        logits = self.forward(features)
        return torch.sigmoid(logits)
    
    def set_lambda(self, lambda_):
        """Set the gradient reversal strength."""
        self.grl.lambda_ = lambda_


class MultiLayerDomainDiscriminator(nn.Module):
    """
    Multi-layer domain discriminator with more capacity.
    """
    
    def __init__(self, feature_dim=500, hidden_dims=[512, 256, 128]):
        super(MultiLayerDomainDiscriminator, self).__init__()
        
        layers = []
        in_dim = feature_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, 1))
        
        self.discriminator = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Forward pass through the multi-layer domain discriminator.
        
        Args:
            features: Input features of shape (batch_size, feature_dim)
        
        Returns:
            logits: Domain predictions of shape (batch_size, 1)
        """
        return self.discriminator(features)
    
    def predict_domain(self, features):
        """Get domain predictions (0 for source, 1 for target)."""
        logits = self.forward(features)
        return torch.sigmoid(logits)

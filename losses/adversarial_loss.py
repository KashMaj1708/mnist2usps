import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss(nn.Module):
    """
    GAN loss for CycleGAN training.
    """
    
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.MSELoss()
    
    def get_target_tensor(self, prediction, target_is_real):
        """Create label tensors with the same size as the input."""
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)
    
    def __call__(self, prediction, target_is_real):
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)


class AdversarialLoss(nn.Module):
    """
    Adversarial loss for domain adaptation.
    """
    
    def __init__(self, loss_type='mse'):
        super(AdversarialLoss, self).__init__()
        self.loss_type = loss_type
        
        if loss_type == 'mse':
            self.loss = nn.MSELoss()
        elif loss_type == 'bce':
            self.loss = nn.BCEWithLogitsLoss()
        elif loss_type == 'ce':
            self.loss = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, predictions, target_domain):
        """
        Compute adversarial loss.
        
        Args:
            predictions: Discriminator predictions
            target_domain: Target domain (0 for source, 1 for target)
        
        Returns:
            loss: Adversarial loss
        """
        if self.loss_type == 'mse':
            # For MSE loss, create target tensor
            target = torch.ones_like(predictions) if target_domain == 1 else torch.zeros_like(predictions)
            return self.loss(predictions, target)
        elif self.loss_type == 'bce':
            # For BCE loss, create target tensor
            target = torch.ones_like(predictions) if target_domain == 1 else torch.zeros_like(predictions)
            return self.loss(predictions, target)
        elif self.loss_type == 'ce':
            # For CE loss, create target tensor
            target = torch.full((predictions.size(0),), target_domain, dtype=torch.long, device=predictions.device)
            return self.loss(predictions, target)


class DomainAdversarialLoss(nn.Module):
    """
    Domain adversarial loss for feature-level adaptation.
    """
    
    def __init__(self, lambda_=1.0):
        super(DomainAdversarialLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.BCEWithLogitsLoss()
    
    def forward(self, domain_predictions, domain_labels):
        """
        Compute domain adversarial loss.
        
        Args:
            domain_predictions: Domain discriminator predictions
            domain_labels: True domain labels (0 for source, 1 for target)
        
        Returns:
            loss: Domain adversarial loss
        """
        # Create target tensor
        target = torch.ones_like(domain_predictions) if domain_labels[0] == 1 else torch.zeros_like(domain_predictions)
        return self.lambda_ * self.loss(domain_predictions, target)


class FeatureAdversarialLoss(nn.Module):
    """
    Feature-level adversarial loss for CyCADA.
    """
    
    def __init__(self, lambda_=1.0):
        super(FeatureAdversarialLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.BCEWithLogitsLoss()
    
    def forward(self, source_features, target_features, domain_discriminator):
        """
        Compute feature-level adversarial loss.
        
        Args:
            source_features: Source domain features
            target_features: Target domain features
            domain_discriminator: Domain discriminator network
        
        Returns:
            loss: Feature adversarial loss
        """
        # Combine features
        all_features = torch.cat([source_features, target_features], dim=0)
        
        # Create domain labels (0 for source, 1 for target)
        source_labels = torch.zeros(source_features.size(0), 1, device=source_features.device)
        target_labels = torch.ones(target_features.size(0), 1, device=target_features.device)
        domain_labels = torch.cat([source_labels, target_labels], dim=0)
        
        # Get domain predictions
        domain_predictions = domain_discriminator(all_features)
        
        # Compute loss
        return self.lambda_ * self.loss(domain_predictions, domain_labels)


class PixelAdversarialLoss(nn.Module):
    """
    Pixel-level adversarial loss for CycleGAN.
    """
    
    def __init__(self, lambda_=1.0):
        super(PixelAdversarialLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.MSELoss()
    
    def forward(self, real_predictions, fake_predictions):
        """
        Compute pixel-level adversarial loss.
        
        Args:
            real_predictions: Discriminator predictions on real images
            fake_predictions: Discriminator predictions on fake images
        
        Returns:
            loss: Pixel adversarial loss
        """
        # Real images should be classified as real (1)
        real_target = torch.ones_like(real_predictions)
        real_loss = self.loss(real_predictions, real_target)
        
        # Fake images should be classified as fake (0)
        fake_target = torch.zeros_like(fake_predictions)
        fake_loss = self.loss(fake_predictions, fake_target)
        
        return self.lambda_ * (real_loss + fake_loss)

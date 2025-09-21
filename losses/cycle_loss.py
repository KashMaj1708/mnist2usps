import torch
import torch.nn as nn
import torch.nn.functional as F


class CycleConsistencyLoss(nn.Module):
    """
    Cycle consistency loss for CycleGAN training.
    Ensures that G_AB(G_BA(x)) ≈ x and G_BA(G_AB(y)) ≈ y
    """
    
    def __init__(self, lambda_=10.0, loss_type='l1'):
        super(CycleConsistencyLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss_type = loss_type
        
        if loss_type == 'l1':
            self.loss = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, real_images, reconstructed_images):
        """
        Compute cycle consistency loss.
        
        Args:
            real_images: Original images
            reconstructed_images: Reconstructed images after cycle
        
        Returns:
            loss: Cycle consistency loss
        """
        return self.lambda_ * self.loss(reconstructed_images, real_images)


class IdentityLoss(nn.Module):
    """
    Identity loss for CycleGAN training.
    Ensures that G_AB(y) ≈ y and G_BA(x) ≈ x
    """
    
    def __init__(self, lambda_=5.0, loss_type='l1'):
        super(IdentityLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss_type = loss_type
        
        if loss_type == 'l1':
            self.loss = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, input_images, output_images):
        """
        Compute identity loss.
        
        Args:
            input_images: Input images
            output_images: Output images (should be same as input)
        
        Returns:
            loss: Identity loss
        """
        return self.lambda_ * self.loss(output_images, input_images)


class SemanticConsistencyLoss(nn.Module):
    """
    Semantic consistency loss for CyCADA.
    Ensures that translated images maintain semantic content.
    """
    
    def __init__(self, lambda_=1.0):
        super(SemanticConsistencyLoss, self).__init__()
        self.lambda_ = lambda_
        self.loss = nn.MSELoss()
    
    def forward(self, source_features, translated_features):
        """
        Compute semantic consistency loss.
        
        Args:
            source_features: Features from original source images
            translated_features: Features from translated images
        
        Returns:
            loss: Semantic consistency loss
        """
        return self.lambda_ * self.loss(translated_features, source_features)


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using a pre-trained network.
    """
    
    def __init__(self, lambda_=1.0, feature_extractor=None):
        super(PerceptualLoss, self).__init__()
        self.lambda_ = lambda_
        self.feature_extractor = feature_extractor
        self.loss = nn.MSELoss()
    
    def forward(self, real_images, fake_images):
        """
        Compute perceptual loss.
        
        Args:
            real_images: Real images
            fake_images: Generated images
        
        Returns:
            loss: Perceptual loss
        """
        if self.feature_extractor is None:
            return torch.tensor(0.0, device=real_images.device)
        
        # Extract features
        real_features = self.feature_extractor.get_features(real_images)
        fake_features = self.feature_extractor.get_features(fake_images)
        
        return self.lambda_ * self.loss(fake_features, real_features)

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    """
    CNN feature extractor based on LeNet architecture adapted for 32x32 images.
    This is the backbone network used for feature extraction in CyCADA.
    """
    
    def __init__(self, input_channels=3, feature_dim=500):
        super(FeatureExtractor, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 20, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5, stride=1, padding=2)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Calculate the size after conv and pool layers
        # Input: 32x32 -> After conv1: 32x32 -> After pool: 16x16
        # After conv2: 16x16 -> After pool: 8x8
        # So the feature map size is 8x8x50 = 3200
        self.fc1 = nn.Linear(8 * 8 * 50, feature_dim)
        self.dropout = nn.Dropout(0.5)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the feature extractor.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
        
        Returns:
            features: Extracted features of shape (batch_size, feature_dim)
        """
        # First conv block
        x = self.pool(F.relu(self.conv1(x)))
        
        # Second conv block
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten for fully connected layer
        x = x.view(x.size(0), -1)
        
        # Fully connected layer
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        return x
    
    def get_features(self, x):
        """Get features without dropout for evaluation."""
        # First conv block
        x = self.pool(F.relu(self.conv1(x)))
        
        # Second conv block
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten for fully connected layer
        x = x.view(x.size(0), -1)
        
        # Fully connected layer (no dropout)
        x = F.relu(self.fc1(x))
        
        return x


class FeatureExtractorV2(nn.Module):
    """
    Alternative feature extractor with more layers for better feature representation.
    """
    
    def __init__(self, input_channels=3, feature_dim=500):
        super(FeatureExtractorV2, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Calculate the size after conv and pool layers
        # Input: 32x32 -> After conv1+pool: 16x16
        # After conv2+pool: 8x8
        # After conv3+pool: 4x4
        # So the feature map size is 4x4x128 = 2048
        self.fc1 = nn.Linear(4 * 4 * 128, feature_dim)
        self.dropout = nn.Dropout(0.5)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the feature extractor.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
        
        Returns:
            features: Extracted features of shape (batch_size, feature_dim)
        """
        # First conv block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Second conv block
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Third conv block
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten for fully connected layer
        x = x.view(x.size(0), -1)
        
        # Fully connected layer
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        return x
    
    def get_features(self, x):
        """Get features without dropout for evaluation."""
        # First conv block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Second conv block
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Third conv block
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten for fully connected layer
        x = x.view(x.size(0), -1)
        
        # Fully connected layer (no dropout)
        x = F.relu(self.fc1(x))
        
        return x

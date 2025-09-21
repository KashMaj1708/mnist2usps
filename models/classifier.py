import torch
import torch.nn as nn
import torch.nn.functional as F


class Classifier(nn.Module):
    """
    Digit classifier for MNIST/USPS datasets.
    Takes features from the feature extractor and outputs class predictions.
    """
    
    def __init__(self, feature_dim=500, num_classes=10):
        super(Classifier, self).__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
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
        Forward pass through the classifier.
        
        Args:
            features: Input features of shape (batch_size, feature_dim)
        
        Returns:
            logits: Class predictions of shape (batch_size, num_classes)
        """
        return self.classifier(features)
    
    def predict(self, features):
        """Get class predictions."""
        logits = self.forward(features)
        return F.softmax(logits, dim=1)
    
    def predict_class(self, features):
        """Get predicted class indices."""
        logits = self.forward(features)
        return torch.argmax(logits, dim=1)


class LeNetClassifier(nn.Module):
    """
    LeNet-style classifier that combines feature extraction and classification.
    This is used for the source-only baseline.
    """
    
    def __init__(self, input_channels=3, num_classes=10):
        super(LeNetClassifier, self).__init__()
        
        # Feature extraction layers
        self.conv1 = nn.Conv2d(input_channels, 20, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Classification layers
        self.fc1 = nn.Linear(8 * 8 * 50, 500)
        self.fc2 = nn.Linear(500, num_classes)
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
        Forward pass through the LeNet classifier.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
        
        Returns:
            logits: Class predictions of shape (batch_size, num_classes)
        """
        # Feature extraction
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Classification
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def get_features(self, x):
        """Extract features from the input."""
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return x
    
    def predict(self, x):
        """Get class predictions."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict_class(self, x):
        """Get predicted class indices."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

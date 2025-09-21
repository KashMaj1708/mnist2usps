import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os

from models.cyclegan import CycleGAN
from models.feature_extractor import FeatureExtractor
from models.classifier import Classifier
from models.domain_discriminator import DomainDiscriminator
from losses.adversarial_loss import GANLoss, FeatureAdversarialLoss
from losses.cycle_loss import CycleConsistencyLoss, SemanticConsistencyLoss
from losses.classification_loss import ClassificationLoss
from .utils import MetricsTracker, ModelCheckpoint, EarlyStopping


class CyCADATrainer:
    """
    Trainer for CyCADA model.
    """
    
    def __init__(self, cyclegan_model, feature_extractor, classifier, domain_discriminator, 
                 device, config):
        self.cyclegan_model = cyclegan_model
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.domain_discriminator = domain_discriminator
        self.device = device
        self.config = config
        
        # Move models to device
        self.cyclegan_model.to(device)
        self.feature_extractor.to(device)
        self.classifier.to(device)
        self.domain_discriminator.to(device)
        
        # Initialize optimizers
        self.optimizer_F = optim.Adam(
            self.feature_extractor.parameters(),
            lr=config['lr_f'], betas=(0.5, 0.999)
        )
        
        self.optimizer_C = optim.Adam(
            self.classifier.parameters(),
            lr=config['lr_c'], betas=(0.5, 0.999)
        )
        
        self.optimizer_D = optim.Adam(
            self.domain_discriminator.parameters(),
            lr=config['lr_d'], betas=(0.5, 0.999)
        )
        
        # Initialize loss functions
        self.classification_loss = ClassificationLoss()
        self.feature_adversarial_loss = FeatureAdversarialLoss(lambda_=config['lambda_adv'])
        self.semantic_consistency_loss = SemanticConsistencyLoss(lambda_=config['lambda_sem'])
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # Initialize checkpointing
        self.checkpoint = ModelCheckpoint(
            filepath=os.path.join(config['checkpoint_dir'], 'cycada_best.pth'),
            monitor='total_loss',
            mode='min',
            save_best_only=True
        )
        
        # Initialize early stopping
        self.early_stopping = EarlyStopping(patience=config['patience'])
        
        # Learning rate schedulers
        self.scheduler_F = optim.lr_scheduler.StepLR(
            self.optimizer_F, step_size=config['step_size'], gamma=0.5
        )
        self.scheduler_C = optim.lr_scheduler.StepLR(
            self.optimizer_C, step_size=config['step_size'], gamma=0.5
        )
        self.scheduler_D = optim.lr_scheduler.StepLR(
            self.optimizer_D, step_size=config['step_size'], gamma=0.5
        )
    
    def pretrain_source_classifier(self, source_loader, epochs=10):
        """Pretrain the classifier on source domain only."""
        print("Pretraining source classifier...")
        
        self.feature_extractor.train()
        self.classifier.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch in tqdm(source_loader, desc=f"Pretraining Epoch {epoch+1}"):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Only use source domain samples
                source_mask = batch['domain'] == 0
                if source_mask.sum() == 0:
                    continue
                
                source_images = images[source_mask]
                source_labels = labels[source_mask]
                
                # Forward pass
                features = self.feature_extractor(source_images)
                predictions = self.classifier(features)
                
                # Compute loss
                loss = self.classification_loss(predictions, source_labels)
                
                # Backward pass
                self.optimizer_F.zero_grad()
                self.optimizer_C.zero_grad()
                loss.backward()
                self.optimizer_F.step()
                self.optimizer_C.step()
                
                # Update metrics
                total_loss += loss.item()
                _, predicted = torch.max(predictions.data, 1)
                total += source_labels.size(0)
                correct += (predicted == source_labels).sum().item()
            
            accuracy = 100 * correct / total
            avg_loss = total_loss / len(source_loader)
            print(f"Pretraining Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
        
        print("Source classifier pretraining completed!")
    
    def train_epoch(self, combined_loader):
        """Train for one epoch."""
        self.feature_extractor.train()
        self.classifier.train()
        self.domain_discriminator.train()
        
        for batch in tqdm(combined_loader, desc="Training CyCADA"):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            domains = batch['domain'].to(self.device)
            
            # Separate source and target samples
            source_mask = domains == 0
            target_mask = domains == 1
            
            if source_mask.sum() == 0 or target_mask.sum() == 0:
                continue
            
            source_images = images[source_mask]
            source_labels = labels[source_mask]
            target_images = images[target_mask]
            
            # Generate translated images
            with torch.no_grad():
                translated_source = self.cyclegan_model.generate_mnist_to_usps(source_images)
                translated_target = self.cyclegan_model.generate_usps_to_mnist(target_images)
            
            # Train feature extractor and classifier
            self.optimizer_F.zero_grad()
            self.optimizer_C.zero_grad()
            
            # Source domain classification loss
            source_features = self.feature_extractor(source_images)
            source_predictions = self.classifier(source_features)
            source_class_loss = self.classification_loss(source_predictions, source_labels)
            
            # Semantic consistency loss
            translated_source_features = self.feature_extractor(translated_source)
            semantic_loss = self.semantic_consistency_loss(source_features, translated_source_features)
            
            # Feature adversarial loss
            target_features = self.feature_extractor(target_images)
            feature_adv_loss = self.feature_adversarial_loss(
                source_features, target_features, self.domain_discriminator
            )
            
            # Total loss for feature extractor and classifier
            total_loss = source_class_loss + semantic_loss + feature_adv_loss
            
            total_loss.backward()
            self.optimizer_F.step()
            self.optimizer_C.step()
            
            # Train domain discriminator
            self.optimizer_D.zero_grad()
            
            # Get features for domain discrimination
            with torch.no_grad():
                source_features = self.feature_extractor(source_images)
                target_features = self.feature_extractor(target_images)
            
            all_features = torch.cat([source_features, target_features], dim=0)
            domain_labels = torch.cat([
                torch.zeros(source_features.size(0), 1, device=self.device),
                torch.ones(target_features.size(0), 1, device=self.device)
            ], dim=0)
            
            domain_predictions = self.domain_discriminator(all_features)
            domain_loss = nn.BCEWithLogitsLoss()(domain_predictions, domain_labels)
            
            domain_loss.backward()
            self.optimizer_D.step()
            
            # Update metrics
            self.metrics_tracker.update(
                source_class_loss=source_class_loss.item(),
                semantic_loss=semantic_loss.item(),
                feature_adv_loss=feature_adv_loss.item(),
                domain_loss=domain_loss.item(),
                total_loss=total_loss.item()
            )
    
    def train(self, combined_loader, test_loader):
        """Train the CyCADA model."""
        print("Starting CyCADA training...")
        
        # First pretrain the source classifier
        self.pretrain_source_classifier(combined_loader, epochs=self.config['pretrain_epochs'])
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            # Train one epoch
            self.train_epoch(combined_loader)
            
            # Update learning rates
            self.scheduler_F.step()
            self.scheduler_C.step()
            self.scheduler_D.step()
            
            # Get average metrics
            metrics = self.metrics_tracker.get_summary()
            print(f"Average Source Class Loss: {metrics['source_class_loss']['mean']:.4f}")
            print(f"Average Semantic Loss: {metrics['semantic_loss']['mean']:.4f}")
            print(f"Average Feature Adv Loss: {metrics['feature_adv_loss']['mean']:.4f}")
            print(f"Average Domain Loss: {metrics['domain_loss']['mean']:.4f}")
            print(f"Average Total Loss: {metrics['total_loss']['mean']:.4f}")
            
            # Evaluate on test set
            if (epoch + 1) % self.config['eval_interval'] == 0:
                accuracy = self.evaluate(test_loader)
                print(f"Test Accuracy: {accuracy:.2f}%")
            
            # Save checkpoint
            self.checkpoint(epoch, metrics, self.feature_extractor)
            
            # Early stopping
            if self.early_stopping(metrics['total_loss']['mean'], self.feature_extractor):
                print("Early stopping triggered")
                break
            
            # Reset metrics for next epoch
            self.metrics_tracker.reset()
        
        print("CyCADA training completed!")
    
    def evaluate(self, test_loader):
        """Evaluate the model on test set."""
        self.feature_extractor.eval()
        self.classifier.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                domains = batch['domain'].to(self.device)
                
                # Only evaluate on target domain (USPS)
                target_mask = domains == 1
                if target_mask.sum() == 0:
                    continue
                
                target_images = images[target_mask]
                target_labels = labels[target_mask]
                
                # Forward pass
                features = self.feature_extractor(target_images)
                predictions = self.classifier(features)
                
                # Get predictions
                _, predicted = torch.max(predictions.data, 1)
                total += target_labels.size(0)
                correct += (predicted == target_labels).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy
    
    def save_model(self, filepath):
        """Save the trained model."""
        torch.save({
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'classifier_state_dict': self.classifier.state_dict(),
            'domain_discriminator_state_dict': self.domain_discriminator.state_dict(),
            'optimizer_F_state_dict': self.optimizer_F.state_dict(),
            'optimizer_C_state_dict': self.optimizer_C.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'config': self.config
        }, filepath)
    
    def load_model(self, filepath):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        self.classifier.load_state_dict(checkpoint['classifier_state_dict'])
        self.domain_discriminator.load_state_dict(checkpoint['domain_discriminator_state_dict'])
        self.optimizer_F.load_state_dict(checkpoint['optimizer_F_state_dict'])
        self.optimizer_C.load_state_dict(checkpoint['optimizer_C_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        return checkpoint['config']

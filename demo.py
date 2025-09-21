#!/usr/bin/env python3
"""
Demo script for CyCADA: Cycle-Consistent Adversarial Domain Adaptation

This script provides a quick demonstration of the CyCADA implementation
with a smaller dataset and shorter training time for testing purposes.
"""

import torch
import os
from data import get_mnist_usps_loaders
from models import CycleGAN, FeatureExtractor, Classifier, DomainDiscriminator
from training import CycleGANTrainer, CyCADATrainer
from evaluation import evaluate_model, visualize_translations
from training.utils import set_seed


def main():
    """Run a quick demo of CyCADA."""
    print("CyCADA Demo: Cycle-Consistent Adversarial Domain Adaptation")
    print("="*60)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Get device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)
    
    # Load data with smaller batch size for demo
    print("\nLoading datasets...")
    mnist_loader, usps_loader = get_mnist_usps_loaders(
        batch_size=32,
        image_size=32,
        num_workers=2,
        cyclegan_mode=True
    )
    
    combined_loader, test_loader = get_mnist_usps_loaders(
        batch_size=32,
        image_size=32,
        num_workers=2,
        cyclegan_mode=False
    )
    
    print(f"MNIST samples: {len(mnist_loader.dataset)}")
    print(f"USPS samples: {len(usps_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create models
    print("\nCreating models...")
    cyclegan = CycleGAN(input_channels=3, output_channels=3, num_residual_blocks=3)
    feature_extractor = FeatureExtractor(input_channels=3, feature_dim=256)
    classifier = Classifier(feature_dim=256, num_classes=10)
    domain_discriminator = DomainDiscriminator(feature_dim=256, hidden_dim=128)
    
    # Demo configuration (shorter training for demo)
    cyclegan_config = {
        'lr_g': 0.0002,
        'lr_d': 0.0002,
        'lambda_cycle': 10.0,
        'lambda_identity': 5.0,
        'epochs': 5,  # Very short for demo
        'patience': 10,
        'checkpoint_dir': 'checkpoints'
    }
    
    cycada_config = {
        'feature_dim': 256,
        'num_classes': 10,
        'lr_f': 0.001,
        'lr_c': 0.001,
        'lr_d': 0.001,
        'lambda_adv': 1.0,
        'lambda_sem': 1.0,
        'pretrain_epochs': 3,  # Short pretraining
        'epochs': 10,  # Short training
        'step_size': 5,
        'eval_interval': 5,
        'patience': 10,
        'checkpoint_dir': 'checkpoints'
    }
    
    # Train CycleGAN (short demo)
    print("\n" + "="*50)
    print("Training CycleGAN (Demo - 5 epochs)")
    print("="*50)
    
    cyclegan_trainer = CycleGANTrainer(cyclegan, device, cyclegan_config)
    cyclegan_trainer.train(mnist_loader, usps_loader, mnist_loader, usps_loader)
    
    # Train CyCADA (short demo)
    print("\n" + "="*50)
    print("Training CyCADA (Demo - 10 epochs)")
    print("="*50)
    
    cycada_trainer = CyCADATrainer(
        cyclegan, feature_extractor, classifier, domain_discriminator,
        device, cycada_config
    )
    cycada_trainer.train(combined_loader, test_loader)
    
    # Evaluate model
    print("\n" + "="*50)
    print("Evaluating Model")
    print("="*50)
    
    # Create combined model for evaluation
    class CombinedModel:
        def __init__(self, feature_extractor, classifier):
            self.feature_extractor = feature_extractor
            self.classifier = classifier
        
        def __call__(self, x):
            features = self.feature_extractor(x)
            return self.classifier(features)
    
    model = CombinedModel(feature_extractor, classifier)
    
    # Evaluate on USPS (target domain)
    print("Evaluating on USPS (target domain)...")
    usps_accuracy = evaluate_model(
        model, test_loader, device,
        domain_filter=1,  # USPS domain
        save_dir='results'
    )
    
    print(f"\nDemo Results:")
    print(f"USPS Accuracy: {usps_accuracy['overall_accuracy']:.2f}%")
    print(f"Expected improvement over source-only (82.0%): {usps_accuracy['overall_accuracy'] - 82.0:.2f}%")
    
    # Create visualizations
    print("\nCreating visualizations...")
    try:
        visualize_translations(
            cyclegan, mnist_loader, usps_loader, device,
            num_samples=4,
            save_path='results/visualizations/demo_translations.png'
        )
        print("Visualizations saved to results/visualizations/")
    except Exception as e:
        print(f"Visualization failed: {e}")
    
    print("\nDemo completed!")
    print("Note: This was a short demo with limited training.")
    print("For full results, run: python main.py --epochs 100")


if __name__ == '__main__':
    main()

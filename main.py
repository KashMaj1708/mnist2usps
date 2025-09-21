#!/usr/bin/env python3
"""
Main training script for CyCADA: Cycle-Consistent Adversarial Domain Adaptation
from MNIST to USPS datasets.

This script implements the complete CyCADA pipeline:
1. Train CycleGAN for image translation
2. Train CyCADA for domain adaptation
3. Evaluate and visualize results
"""

import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader

from data import get_mnist_usps_loaders
from models import CycleGAN, FeatureExtractor, Classifier, DomainDiscriminator
from training import CycleGANTrainer, CyCADATrainer
from evaluation import evaluate_model, visualize_translations, visualize_features
from config.config import CONFIG
from training.utils import set_seed, count_parameters


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='CyCADA Training')
    
    # Data arguments
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for training')
    parser.add_argument('--image_size', type=int, default=32,
                       help='Image size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Model arguments
    parser.add_argument('--feature_dim', type=int, default=500,
                       help='Feature dimension')
    parser.add_argument('--num_residual_blocks', type=int, default=6,
                       help='Number of residual blocks in CycleGAN')
    
    # Training strategy arguments
    parser.add_argument('--pretrain_cyclegan', action='store_true',
                       help='Pretrain CycleGAN before CyCADA')
    parser.add_argument('--pretrain_epochs', type=int, default=50,
                       help='Epochs for CycleGAN pretraining')
    parser.add_argument('--resume', action='store_true',
                       help='Resume training from checkpoint')
    
    # Path arguments
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory to save results')
    
    # Evaluation arguments
    parser.add_argument('--eval_interval', type=int, default=10,
                       help='Evaluation interval')
    parser.add_argument('--save_interval', type=int, default=20,
                       help='Save interval')
    
    return parser.parse_args()


def setup_directories(args):
    """Create necessary directories."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, 'visualizations'), exist_ok=True)


def get_device(args):
    """Get the device to use."""
    if args.device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(args.device)


def create_models(args, device):
    """Create all models."""
    print("Creating models...")
    
    # CycleGAN model
    cyclegan = CycleGAN(
        input_channels=3,
        output_channels=3,
        num_residual_blocks=args.num_residual_blocks
    )
    
    # Feature extractor
    feature_extractor = FeatureExtractor(
        input_channels=3,
        feature_dim=args.feature_dim
    )
    
    # Classifier
    classifier = Classifier(
        feature_dim=args.feature_dim,
        num_classes=10
    )
    
    # Domain discriminator
    domain_discriminator = DomainDiscriminator(
        feature_dim=args.feature_dim,
        hidden_dim=256
    )
    
    print(f"CycleGAN parameters: {count_parameters(cyclegan):,}")
    print(f"Feature Extractor parameters: {count_parameters(feature_extractor):,}")
    print(f"Classifier parameters: {count_parameters(classifier):,}")
    print(f"Domain Discriminator parameters: {count_parameters(domain_discriminator):,}")
    
    return cyclegan, feature_extractor, classifier, domain_discriminator


def train_cyclegan(cyclegan, mnist_loader, usps_loader, args, device):
    """Train CycleGAN for image translation."""
    print("\n" + "="*50)
    print("Training CycleGAN for Image Translation")
    print("="*50)
    
    # Create CycleGAN trainer
    cyclegan_config = CONFIG['cyclegan'].copy()
    cyclegan_config.update({
        'lr_g': args.lr,
        'lr_d': args.lr,
        'epochs': args.pretrain_epochs,
        'checkpoint_dir': args.checkpoint_dir
    })
    
    trainer = CycleGANTrainer(cyclegan, device, cyclegan_config)
    
    # Train CycleGAN
    trainer.train(mnist_loader, usps_loader, mnist_loader, usps_loader)
    
    # Save trained CycleGAN
    cyclegan_path = os.path.join(args.checkpoint_dir, 'cyclegan_final.pth')
    trainer.save_model(cyclegan_path)
    print(f"CycleGAN saved to {cyclegan_path}")
    
    return trainer


def train_cycada(cyclegan, feature_extractor, classifier, domain_discriminator,
                combined_loader, test_loader, args, device):
    """Train CyCADA for domain adaptation."""
    print("\n" + "="*50)
    print("Training CyCADA for Domain Adaptation")
    print("="*50)
    
    # Create CyCADA trainer
    cycada_config = CONFIG['cycada'].copy()
    cycada_config.update({
        'lr_f': args.lr,
        'lr_c': args.lr,
        'lr_d': args.lr,
        'epochs': args.epochs,
        'checkpoint_dir': args.checkpoint_dir
    })
    
    trainer = CyCADATrainer(
        cyclegan, feature_extractor, classifier, domain_discriminator,
        device, cycada_config
    )
    
    # Train CyCADA
    trainer.train(combined_loader, test_loader)
    
    # Save trained CyCADA
    cycada_path = os.path.join(args.checkpoint_dir, 'cycada_final.pth')
    trainer.save_model(cycada_path)
    print(f"CyCADA saved to {cycada_path}")
    
    return trainer


def evaluate_models(feature_extractor, classifier, test_loader, args, device):
    """Evaluate all models."""
    print("\n" + "="*50)
    print("Evaluating Models")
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
    
    # Evaluate on target domain (USPS)
    print("Evaluating on USPS (target domain)...")
    usps_accuracy = evaluate_model(
        model, test_loader, device, 
        domain_filter=1,  # USPS domain
        save_dir=args.results_dir
    )
    
    # Evaluate on source domain (MNIST)
    print("Evaluating on MNIST (source domain)...")
    mnist_accuracy = evaluate_model(
        model, test_loader, device,
        domain_filter=0,  # MNIST domain
        save_dir=args.results_dir
    )
    
    return {
        'usps_accuracy': usps_accuracy['overall_accuracy'],
        'mnist_accuracy': mnist_accuracy['overall_accuracy']
    }


def visualize_results(cyclegan, feature_extractor, mnist_loader, usps_loader, 
                     combined_loader, args, device):
    """Create visualizations."""
    print("\n" + "="*50)
    print("Creating Visualizations")
    print("="*50)
    
    vis_dir = os.path.join(args.results_dir, 'visualizations')
    
    # Visualize CycleGAN translations
    print("Visualizing CycleGAN translations...")
    visualize_translations(
        cyclegan, mnist_loader, usps_loader, device,
        num_samples=8,
        save_path=os.path.join(vis_dir, 'cyclegan_translations.png')
    )
    
    # Visualize feature representations
    print("Visualizing feature representations...")
    visualize_features(
        feature_extractor, combined_loader, device,
        method='tsne',
        num_samples=1000,
        save_path=os.path.join(vis_dir, 'feature_visualization.png')
    )


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Setup directories
    setup_directories(args)
    
    # Get device
    device = get_device(args)
    print(f"Using device: {device}")
    
    # Load data
    print("Loading datasets...")
    mnist_loader, usps_loader = get_mnist_usps_loaders(
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        cyclegan_mode=True
    )
    
    combined_loader, test_loader = get_mnist_usps_loaders(
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        cyclegan_mode=False
    )
    
    print(f"MNIST train samples: {len(mnist_loader.dataset)}")
    print(f"USPS train samples: {len(usps_loader.dataset)}")
    print(f"Combined train samples: {len(combined_loader.dataset)}")
    print(f"Combined test samples: {len(test_loader.dataset)}")
    
    # Create models
    cyclegan, feature_extractor, classifier, domain_discriminator = create_models(args, device)
    
    # Train CycleGAN if requested
    if args.pretrain_cyclegan:
        cyclegan_trainer = train_cyclegan(cyclegan, mnist_loader, usps_loader, args, device)
    else:
        # Load pretrained CycleGAN if available
        cyclegan_path = os.path.join(args.checkpoint_dir, 'cyclegan_final.pth')
        if os.path.exists(cyclegan_path):
            print(f"Loading pretrained CycleGAN from {cyclegan_path}")
            checkpoint = torch.load(cyclegan_path, map_location=device)
            cyclegan.load_state_dict(checkpoint['model_state_dict'])
        else:
            print("Warning: No pretrained CycleGAN found. Training from scratch.")
            cyclegan_trainer = train_cyclegan(cyclegan, mnist_loader, usps_loader, args, device)
    
    # Train CyCADA
    cycada_trainer = train_cycada(
        cyclegan, feature_extractor, classifier, domain_discriminator,
        combined_loader, test_loader, args, device
    )
    
    # Evaluate models
    results = evaluate_models(feature_extractor, classifier, test_loader, args, device)
    
    # Print final results
    print("\n" + "="*50)
    print("Final Results")
    print("="*50)
    print(f"USPS Accuracy: {results['usps_accuracy']:.2f}%")
    print(f"MNIST Accuracy: {results['mnist_accuracy']:.2f}%")
    print(f"Domain Adaptation Improvement: {results['usps_accuracy'] - 82.0:.2f}%")
    
    # Create visualizations
    visualize_results(cyclegan, feature_extractor, mnist_loader, usps_loader, 
                     combined_loader, args, device)
    
    print("\nTraining completed successfully!")
    print(f"Results saved to: {args.results_dir}")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Evaluation script for CyCADA model.

This script loads a trained CyCADA model and evaluates it on the test set,
providing detailed metrics and visualizations.
"""

import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader

from data import get_mnist_usps_loaders
from models import FeatureExtractor, Classifier
from evaluation import evaluate_model, visualize_translations, visualize_features
from training.utils import set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='CyCADA Evaluation')
    
    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained CyCADA model')
    parser.add_argument('--cyclegan_path', type=str, default=None,
                       help='Path to trained CycleGAN model')
    
    # Data arguments
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for evaluation')
    parser.add_argument('--image_size', type=int, default=32,
                       help='Image size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Evaluation arguments
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory to save results')
    
    # Visualization arguments
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualizations')
    parser.add_argument('--num_samples', type=int, default=8,
                       help='Number of samples for visualization')
    
    return parser.parse_args()


def load_model(model_path, device):
    """Load trained CyCADA model."""
    print(f"Loading model from {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create models
    feature_extractor = FeatureExtractor(input_channels=3, feature_dim=500)
    classifier = Classifier(feature_dim=500, num_classes=10)
    
    # Load state dicts
    feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    # Move to device
    feature_extractor.to(device)
    classifier.to(device)
    
    # Set to evaluation mode
    feature_extractor.eval()
    classifier.eval()
    
    print("Model loaded successfully!")
    
    return feature_extractor, classifier


def load_cyclegan(cyclegan_path, device):
    """Load trained CycleGAN model."""
    if cyclegan_path is None or not os.path.exists(cyclegan_path):
        print("Warning: No CycleGAN model provided or file not found")
        return None
    
    print(f"Loading CycleGAN from {cyclegan_path}")
    
    from models import CycleGAN
    cyclegan = CycleGAN(input_channels=3, output_channels=3, num_residual_blocks=6)
    cyclegan.load_state_dict(torch.load(cyclegan_path, map_location=device)['model_state_dict'])
    cyclegan.to(device)
    cyclegan.eval()
    
    print("CycleGAN loaded successfully!")
    
    return cyclegan


def create_combined_model(feature_extractor, classifier):
    """Create combined model for evaluation."""
    class CombinedModel:
        def __init__(self, feature_extractor, classifier):
            self.feature_extractor = feature_extractor
            self.classifier = classifier
        
        def __call__(self, x):
            features = self.feature_extractor(x)
            return self.classifier(features)
    
    return CombinedModel(feature_extractor, classifier)


def evaluate_domains(model, test_loader, device, results_dir):
    """Evaluate model on both domains."""
    print("\nEvaluating on MNIST (source domain)...")
    mnist_results = evaluate_model(
        model, test_loader, device,
        domain_filter=0,  # MNIST domain
        save_dir=results_dir
    )
    
    print("\nEvaluating on USPS (target domain)...")
    usps_results = evaluate_model(
        model, test_loader, device,
        domain_filter=1,  # USPS domain
        save_dir=results_dir
    )
    
    return mnist_results, usps_results


def create_visualizations(cyclegan, feature_extractor, mnist_loader, usps_loader, 
                         combined_loader, args, device):
    """Create visualizations."""
    if cyclegan is None:
        print("Skipping CycleGAN visualizations (no model provided)")
        return
    
    vis_dir = os.path.join(args.results_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    print("\nCreating visualizations...")
    
    # Visualize CycleGAN translations
    print("Visualizing CycleGAN translations...")
    visualize_translations(
        cyclegan, mnist_loader, usps_loader, device,
        num_samples=args.num_samples,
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
    
    print(f"Visualizations saved to {vis_dir}")


def print_results_summary(mnist_results, usps_results):
    """Print results summary."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS SUMMARY")
    print("="*60)
    
    print(f"MNIST (Source Domain) Accuracy: {mnist_results['overall_accuracy']:.2f}%")
    print(f"USPS (Target Domain) Accuracy: {usps_results['overall_accuracy']:.2f}%")
    
    # Calculate improvement over source-only baseline
    source_only_baseline = 82.0  # As mentioned in the paper
    improvement = usps_results['overall_accuracy'] - source_only_baseline
    
    print(f"\nDomain Adaptation Results:")
    print(f"Source-only baseline: {source_only_baseline:.1f}%")
    print(f"CyCADA performance: {usps_results['overall_accuracy']:.1f}%")
    print(f"Improvement: +{improvement:.1f}%")
    
    if improvement > 10:
        print("✅ Excellent domain adaptation performance!")
    elif improvement > 5:
        print("✅ Good domain adaptation performance!")
    elif improvement > 0:
        print("✅ Positive domain adaptation performance!")
    else:
        print("❌ Domain adaptation needs improvement")
    
    print("\nPer-class Performance (USPS):")
    usps_report = usps_results['classification_report']
    for i in range(10):
        if str(i) in usps_report:
            metrics = usps_report[str(i)]
            print(f"Class {i}: Precision={metrics['precision']:.3f}, "
                  f"Recall={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}")


def main():
    """Main evaluation function."""
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Get device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)
    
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
    
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Load models
    feature_extractor, classifier = load_model(args.model_path, device)
    cyclegan = load_cyclegan(args.cyclegan_path, device)
    
    # Create combined model
    model = create_combined_model(feature_extractor, classifier)
    
    # Evaluate on both domains
    mnist_results, usps_results = evaluate_domains(model, test_loader, device, args.results_dir)
    
    # Print results summary
    print_results_summary(mnist_results, usps_results)
    
    # Create visualizations if requested
    if args.visualize:
        create_visualizations(cyclegan, feature_extractor, mnist_loader, usps_loader,
                             combined_loader, args, device)
    
    print(f"\nEvaluation completed! Results saved to {args.results_dir}")


if __name__ == '__main__':
    main()

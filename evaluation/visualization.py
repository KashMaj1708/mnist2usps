import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os


def visualize_translations(cyclegan_model, mnist_loader, usps_loader, device, 
                          num_samples=8, save_path=None):
    """
    Visualize CycleGAN translations between MNIST and USPS.
    
    Args:
        cyclegan_model: Trained CycleGAN model
        mnist_loader: MNIST DataLoader
        usps_loader: USPS DataLoader
        device: Device to run on
        num_samples: Number of samples to visualize
        save_path: Path to save the visualization
    """
    cyclegan_model.eval()
    
    # Get samples from both domains
    mnist_iter = iter(mnist_loader)
    usps_iter = iter(usps_loader)
    
    mnist_images, mnist_labels = next(mnist_iter)
    usps_images, usps_labels = next(usps_iter)
    
    mnist_images = mnist_images[:num_samples].to(device)
    usps_images = usps_images[:num_samples].to(device)
    
    with torch.no_grad():
        # Generate translations
        mnist_to_usps = cyclegan_model.generate_mnist_to_usps(mnist_images)
        usps_to_mnist = cyclegan_model.generate_usps_to_mnist(usps_images)
        
        # Reconstruct original images
        reconstructed_mnist = cyclegan_model.generate_usps_to_mnist(mnist_to_usps)
        reconstructed_usps = cyclegan_model.generate_mnist_to_usps(usps_to_mnist)
    
    # Create visualization
    fig, axes = plt.subplots(4, num_samples, figsize=(2*num_samples, 8))
    
    for i in range(num_samples):
        # Original MNIST
        axes[0, i].imshow(mnist_images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].set_title(f'MNIST {mnist_labels[i].item()}')
        axes[0, i].axis('off')
        
        # MNIST to USPS
        axes[1, i].imshow(mnist_to_usps[i].cpu().squeeze(), cmap='gray')
        axes[1, i].set_title('MNIST→USPS')
        axes[1, i].axis('off')
        
        # Original USPS
        axes[2, i].imshow(usps_images[i].cpu().squeeze(), cmap='gray')
        axes[2, i].set_title(f'USPS {usps_labels[i].item()}')
        axes[2, i].axis('off')
        
        # USPS to MNIST
        axes[3, i].imshow(usps_to_mnist[i].cpu().squeeze(), cmap='gray')
        axes[3, i].set_title('USPS→MNIST')
        axes[3, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_features(feature_extractor, data_loader, device, method='tsne', 
                      num_samples=1000, save_path=None):
    """
    Visualize feature representations using t-SNE or PCA.
    
    Args:
        feature_extractor: Trained feature extractor
        data_loader: DataLoader for visualization
        device: Device to run on
        method: 'tsne' or 'pca'
        num_samples: Number of samples to visualize
        save_path: Path to save the visualization
    """
    feature_extractor.eval()
    
    features = []
    labels = []
    domains = []
    
    with torch.no_grad():
        count = 0
        for batch in data_loader:
            if count >= num_samples:
                break
                
            images = batch['image'].to(device)
            batch_labels = batch['label'].to(device)
            batch_domains = batch['domain'].to(device)
            
            # Extract features
            batch_features = feature_extractor.get_features(images)
            
            features.append(batch_features.cpu().numpy())
            labels.append(batch_labels.cpu().numpy())
            domains.append(batch_domains.cpu().numpy())
            
            count += images.size(0)
    
    # Concatenate all features
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    domains = np.concatenate(domains, axis=0)
    
    # Apply dimensionality reduction
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
        features_2d = reducer.fit_transform(features)
    elif method == 'pca':
        reducer = PCA(n_components=2)
        features_2d = reducer.fit_transform(features)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot by domain
    colors = ['red', 'blue']
    domain_names = ['MNIST', 'USPS']
    
    for domain in [0, 1]:
        mask = domains == domain
        ax1.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=colors[domain], label=domain_names[domain], alpha=0.6)
    
    ax1.set_title(f'Feature Visualization by Domain ({method.upper()})')
    ax1.set_xlabel('Component 1')
    ax1.set_ylabel('Component 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot by class
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for class_id in range(10):
        mask = labels == class_id
        ax2.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[class_id]], label=str(class_id), alpha=0.6)
    
    ax2.set_title(f'Feature Visualization by Class ({method.upper()})')
    ax2.set_xlabel('Component 1')
    ax2.set_ylabel('Component 2')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_training_curves(metrics_history, save_path=None):
    """
    Plot training curves for various metrics.
    
    Args:
        metrics_history: Dictionary containing metrics over time
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss curves
    if 'total_loss' in metrics_history:
        axes[0, 0].plot(metrics_history['total_loss'])
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
    
    if 'gan_loss' in metrics_history:
        axes[0, 1].plot(metrics_history['gan_loss'])
        axes[0, 1].set_title('GAN Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    if 'cycle_loss' in metrics_history:
        axes[1, 0].plot(metrics_history['cycle_loss'])
        axes[1, 0].set_title('Cycle Consistency Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    if 'accuracy' in metrics_history:
        axes[1, 1].plot(metrics_history['accuracy'])
        axes[1, 1].set_title('Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_domain_adaptation(cyclegan_model, feature_extractor, data_loader, 
                               device, num_samples=16, save_path=None):
    """
    Visualize domain adaptation results.
    
    Args:
        cyclegan_model: Trained CycleGAN model
        feature_extractor: Trained feature extractor
        data_loader: DataLoader for visualization
        device: Device to run on
        num_samples: Number of samples to visualize
        save_path: Path to save the visualization
    """
    cyclegan_model.eval()
    feature_extractor.eval()
    
    # Get samples
    samples = []
    for batch in data_loader:
        samples.append(batch)
        if len(samples) * batch['image'].size(0) >= num_samples:
            break
    
    # Concatenate samples
    images = torch.cat([batch['image'] for batch in samples], dim=0)[:num_samples]
    labels = torch.cat([batch['label'] for batch in samples], dim=0)[:num_samples]
    domains = torch.cat([batch['domain'] for batch in samples], dim=0)[:num_samples]
    
    images = images.to(device)
    
    with torch.no_grad():
        # Generate translations
        mnist_mask = domains == 0
        usps_mask = domains == 1
        
        translated_images = images.clone()
        if mnist_mask.sum() > 0:
            translated_images[mnist_mask] = cyclegan_model.generate_mnist_to_usps(images[mnist_mask])
        if usps_mask.sum() > 0:
            translated_images[usps_mask] = cyclegan_model.generate_usps_to_mnist(images[usps_mask])
        
        # Extract features
        original_features = feature_extractor.get_features(images)
        translated_features = feature_extractor.get_features(translated_images)
    
    # Create visualization
    fig, axes = plt.subplots(2, num_samples, figsize=(2*num_samples, 4))
    
    for i in range(num_samples):
        # Original images
        axes[0, i].imshow(images[i].cpu().squeeze(), cmap='gray')
        domain_name = 'MNIST' if domains[i] == 0 else 'USPS'
        axes[0, i].set_title(f'{domain_name} {labels[i].item()}')
        axes[0, i].axis('off')
        
        # Translated images
        axes[1, i].imshow(translated_images[i].cpu().squeeze(), cmap='gray')
        axes[1, i].set_title('Translated')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_results_summary(results, save_path=None):
    """
    Create a summary of results.
    
    Args:
        results: Dictionary containing evaluation results
        save_path: Path to save the summary
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Accuracy comparison
    if 'source_only' in results and 'cycada' in results:
        methods = ['Source Only', 'CyCADA']
        accuracies = [results['source_only'], results['cycada']]
        
        bars = axes[0].bar(methods, accuracies, color=['red', 'green'], alpha=0.7)
        axes[0].set_title('Accuracy Comparison')
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].set_ylim(0, 100)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f'{acc:.1f}%', ha='center', va='bottom')
    
    # Confusion matrix
    if 'confusion_matrix' in results:
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
        axes[1].set_title('Confusion Matrix')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

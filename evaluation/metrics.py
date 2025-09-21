import torch
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


def compute_accuracy(model, data_loader, device, domain_filter=None):
    """
    Compute accuracy on a dataset.
    
    Args:
        model: Trained model (feature_extractor + classifier)
        data_loader: DataLoader for evaluation
        device: Device to run on
        domain_filter: Filter by domain (0 for MNIST, 1 for USPS)
    
    Returns:
        accuracy: Classification accuracy
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in data_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            domains = batch['domain'].to(device)
            
            # Filter by domain if specified
            if domain_filter is not None:
                mask = domains == domain_filter
                if mask.sum() == 0:
                    continue
                images = images[mask]
                labels = labels[mask]
            
            # Forward pass
            if hasattr(model, 'feature_extractor') and hasattr(model, 'classifier'):
                # CyCADA model
                features = model.feature_extractor(images)
                predictions = model.classifier(features)
            else:
                # Direct classifier
                predictions = model(images)
            
            # Get predicted classes
            _, predicted = torch.max(predictions.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def compute_confusion_matrix(model, data_loader, device, domain_filter=None, class_names=None):
    """
    Compute confusion matrix.
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run on
        domain_filter: Filter by domain
        class_names: List of class names
    
    Returns:
        cm: Confusion matrix
        class_names: Class names
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            domains = batch['domain'].to(device)
            
            # Filter by domain if specified
            if domain_filter is not None:
                mask = domains == domain_filter
                if mask.sum() == 0:
                    continue
                images = images[mask]
                labels = labels[mask]
            
            # Forward pass
            if hasattr(model, 'feature_extractor') and hasattr(model, 'classifier'):
                features = model.feature_extractor(images)
                predictions = model.classifier(features)
            else:
                predictions = model(images)
            
            # Get predicted classes
            _, predicted = torch.max(predictions.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    return cm, class_names


def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        title: Plot title
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def compute_classification_report(model, data_loader, device, domain_filter=None, class_names=None):
    """
    Compute detailed classification report.
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run on
        domain_filter: Filter by domain
        class_names: List of class names
    
    Returns:
        report: Classification report
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            domains = batch['domain'].to(device)
            
            # Filter by domain if specified
            if domain_filter is not None:
                mask = domains == domain_filter
                if mask.sum() == 0:
                    continue
                images = images[mask]
                labels = labels[mask]
            
            # Forward pass
            if hasattr(model, 'feature_extractor') and hasattr(model, 'classifier'):
                features = model.feature_extractor(images)
                predictions = model.classifier(features)
            else:
                predictions = model(images)
            
            # Get predicted classes
            _, predicted = torch.max(predictions.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Compute classification report
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    report = classification_report(all_labels, all_predictions, 
                                 target_names=class_names, output_dict=True)
    
    return report


def print_classification_report(report):
    """Print formatted classification report."""
    print("\nClassification Report:")
    print("=" * 50)
    
    # Print per-class metrics
    for class_name in report.keys():
        if class_name in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        
        metrics = report[class_name]
        print(f"Class {class_name}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-score:  {metrics['f1-score']:.4f}")
        print(f"  Support:   {metrics['support']}")
        print()
    
    # Print overall metrics
    print("Overall Metrics:")
    print(f"  Accuracy:  {report['accuracy']:.4f}")
    print(f"  Macro Avg: {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted Avg: {report['weighted avg']['f1-score']:.4f}")


def compute_domain_accuracy(model, data_loader, device):
    """
    Compute accuracy for both domains separately.
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run on
    
    Returns:
        dict: Accuracy for each domain
    """
    mnist_accuracy = compute_accuracy(model, data_loader, device, domain_filter=0)
    usps_accuracy = compute_accuracy(model, data_loader, device, domain_filter=1)
    
    return {
        'mnist': mnist_accuracy,
        'usps': usps_accuracy
    }


def evaluate_model(model, data_loader, device, class_names=None, save_dir=None):
    """
    Comprehensive model evaluation.
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run on
        class_names: List of class names
        save_dir: Directory to save results
    
    Returns:
        dict: Evaluation results
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    # Compute overall accuracy
    overall_accuracy = compute_accuracy(model, data_loader, device)
    
    # Compute domain-specific accuracy
    domain_accuracy = compute_domain_accuracy(model, data_loader, device)
    
    # Compute confusion matrix
    cm, _ = compute_confusion_matrix(model, data_loader, device, class_names=class_names)
    
    # Compute classification report
    report = compute_classification_report(model, data_loader, device, class_names=class_names)
    
    # Print results
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"MNIST Accuracy: {domain_accuracy['mnist']:.2f}%")
    print(f"USPS Accuracy: {domain_accuracy['usps']:.2f}%")
    
    # Print classification report
    print_classification_report(report)
    
    # Plot confusion matrix
    if save_dir:
        plot_confusion_matrix(cm, class_names, 
                            title='Confusion Matrix - CyCADA', 
                            save_path=f"{save_dir}/confusion_matrix.png")
    
    return {
        'overall_accuracy': overall_accuracy,
        'domain_accuracy': domain_accuracy,
        'confusion_matrix': cm,
        'classification_report': report
    }

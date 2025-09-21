import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image
import os
import urllib.request
import gzip
import struct
from .transforms import get_transforms, get_cyclegan_transforms


class MNISTUSPSDataset(Dataset):
    """
    Combined dataset for MNIST and USPS with domain labels.
    """
    
    def __init__(self, mnist_data, usps_data, mnist_labels, usps_labels, 
                 mnist_transforms=None, usps_transforms=None, mode='train'):
        self.mnist_data = mnist_data
        self.usps_data = usps_data
        self.mnist_labels = mnist_labels
        self.usps_labels = usps_labels
        self.mnist_transforms = mnist_transforms
        self.usps_transforms = usps_transforms
        self.mode = mode
        
        # Combine datasets
        self.total_samples = len(mnist_data) + len(usps_data)
        
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        if idx < len(self.mnist_data):
            # MNIST sample
            image = self.mnist_data[idx]
            label = self.mnist_labels[idx]
            domain = 0  # MNIST domain
            if self.mnist_transforms:
                image = self.mnist_transforms(image)
        else:
            # USPS sample
            usps_idx = idx - len(self.mnist_data)
            image = self.usps_data[usps_idx]
            label = self.usps_labels[usps_idx]
            domain = 1  # USPS domain
            if self.usps_transforms:
                image = self.usps_transforms(image)
        
        return {
            'image': image,
            'label': label,
            'domain': domain,
            'idx': idx
        }


def download_usps():
    """
    Download and extract USPS dataset.
    Returns:
        tuple: (images, labels)
    """
    # USPS dataset URLs
    train_url = 'https://raw.githubusercontent.com/mingyuliutw/CoGAN/master/cogan_pytorch/data/uspstrain.txt'
    test_url = 'https://raw.githubusercontent.com/mingyuliutw/CoGAN/master/cogan_pytorch/data/uspstest.txt'
    
    # Create data directory
    os.makedirs('data/usps', exist_ok=True)
    
    # Download if not exists
    train_path = 'data/usps/uspstrain.txt'
    test_path = 'data/usps/uspstest.txt'
    
    if not os.path.exists(train_path):
        print("Downloading USPS training data...")
        urllib.request.urlretrieve(train_url, train_path)
    
    if not os.path.exists(test_path):
        print("Downloading USPS test data...")
        urllib.request.urlretrieve(test_url, test_path)
    
    # Load USPS data
    train_images, train_labels = load_usps_data(train_path)
    test_images, test_labels = load_usps_data(test_path)
    
    # Combine train and test
    all_images = train_images + test_images
    all_labels = train_labels + test_labels
    
    return all_images, all_labels


def load_usps_data(file_path):
    """
    Load USPS data from text file.
    
    Args:
        file_path (str): Path to USPS data file
    
    Returns:
        tuple: (images, labels)
    """
    images = []
    labels = []
    
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                label = int(parts[0])
                pixel_values = [int(x) for x in parts[1:]]
                
                # Reshape to 16x16 image
                image = np.array(pixel_values).reshape(16, 16)
                # Convert to PIL Image
                image = Image.fromarray(image.astype(np.uint8))
                
                images.append(image)
                labels.append(label)
    
    return images, labels


def get_mnist_usps_loaders(batch_size=64, image_size=32, num_workers=4, 
                          cyclegan_mode=False, download=True):
    """
    Get DataLoaders for MNIST and USPS datasets.
    
    Args:
        batch_size (int): Batch size for DataLoaders
        image_size (int): Target image size
        num_workers (int): Number of worker processes
        cyclegan_mode (bool): Whether to use CycleGAN transforms
        download (bool): Whether to download datasets
    
    Returns:
        dict: Dictionary containing DataLoaders
    """
    # Get transforms
    if cyclegan_mode:
        mnist_transforms, usps_transforms = get_cyclegan_transforms(image_size)
    else:
        mnist_transforms, usps_transforms = get_transforms(image_size, is_training=True)
    
    # Load MNIST
    print("Loading MNIST dataset...")
    mnist_train = torchvision.datasets.MNIST(
        root='data', train=True, download=download, transform=mnist_transforms
    )
    mnist_test = torchvision.datasets.MNIST(
        root='data', train=False, download=download, transform=mnist_transforms
    )
    
    # Load USPS
    print("Loading USPS dataset...")
    usps_images, usps_labels = download_usps()
    
    # Split USPS into train/test (80/20 split)
    split_idx = int(0.8 * len(usps_images))
    usps_train_images = usps_images[:split_idx]
    usps_train_labels = usps_labels[:split_idx]
    usps_test_images = usps_images[split_idx:]
    usps_test_labels = usps_labels[split_idx:]
    
    # Create datasets
    if cyclegan_mode:
        # For CycleGAN, we need separate datasets
        mnist_train_dataset = torchvision.datasets.MNIST(
            root='data', train=True, download=False, transform=mnist_transforms
        )
        usps_train_dataset = USPSDataset(usps_train_images, usps_train_labels, usps_transforms)
        
        mnist_test_dataset = torchvision.datasets.MNIST(
            root='data', train=False, download=False, transform=mnist_transforms
        )
        usps_test_dataset = USPSDataset(usps_test_images, usps_test_labels, usps_transforms)
        
        # Create DataLoaders
        loaders = {
            'mnist_train': DataLoader(mnist_train_dataset, batch_size=batch_size, 
                                    shuffle=True, num_workers=num_workers),
            'usps_train': DataLoader(usps_train_dataset, batch_size=batch_size, 
                                   shuffle=True, num_workers=num_workers),
            'mnist_test': DataLoader(mnist_test_dataset, batch_size=batch_size, 
                                   shuffle=False, num_workers=num_workers),
            'usps_test': DataLoader(usps_test_dataset, batch_size=batch_size, 
                                  shuffle=False, num_workers=num_workers)
        }
    else:
        # For CyCADA, we need combined datasets
        mnist_train_data = [mnist_train[i][0] for i in range(len(mnist_train))]
        mnist_train_labels = [mnist_train[i][1] for i in range(len(mnist_train))]
        mnist_test_data = [mnist_test[i][0] for i in range(len(mnist_test))]
        mnist_test_labels = [mnist_test[i][1] for i in range(len(mnist_test))]
        
        # Create combined datasets
        train_dataset = MNISTUSPSDataset(
            mnist_train_data, usps_train_images,
            mnist_train_labels, usps_train_labels,
            mnist_transforms, usps_transforms, mode='train'
        )
        
        test_dataset = MNISTUSPSDataset(
            mnist_test_data, usps_test_images,
            mnist_test_labels, usps_test_labels,
            mnist_transforms, usps_transforms, mode='test'
        )
        
        # Create DataLoaders
        loaders = {
            'train': DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=num_workers),
            'test': DataLoader(test_dataset, batch_size=batch_size, 
                             shuffle=False, num_workers=num_workers)
        }
    
    return loaders


class USPSDataset(Dataset):
    """USPS dataset wrapper."""
    
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

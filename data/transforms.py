import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import numpy as np


def get_transforms(image_size=32, is_training=True):
    """
    Get data transforms for MNIST and USPS datasets.
    
    Args:
        image_size (int): Target image size
        is_training (bool): Whether to apply training augmentations
    
    Returns:
        tuple: (mnist_transforms, usps_transforms)
    """
    if is_training:
        # Training transforms with augmentation
        mnist_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
        ])
        
        usps_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
        ])
    else:
        # Validation/test transforms without augmentation
        mnist_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        usps_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    return mnist_transforms, usps_transforms


class ToRGB:
    """Convert grayscale to RGB by replicating channels."""
    
    def __call__(self, image):
        if image.mode == 'L':
            return image.convert('RGB')
        return image


class ResizeToSquare:
    """Resize image to square while maintaining aspect ratio."""
    
    def __init__(self, size):
        self.size = size
    
    def __call__(self, image):
        # Get the larger dimension
        w, h = image.size
        max_dim = max(w, h)
        
        # Create a square canvas
        canvas = np.zeros((max_dim, max_dim), dtype=np.uint8)
        
        # Center the image on the canvas
        start_w = (max_dim - w) // 2
        start_h = (max_dim - h) // 2
        canvas[start_h:start_h+h, start_w:start_w+w] = np.array(image)
        
        # Resize to target size
        return F.resize(F.to_pil_image(canvas), (self.size, self.size))


def get_cyclegan_transforms(image_size=32):
    """
    Get transforms specifically for CycleGAN training.
    
    Args:
        image_size (int): Target image size
    
    Returns:
        tuple: (mnist_transforms, usps_transforms)
    """
    mnist_transforms = transforms.Compose([
        ToRGB(),
        ResizeToSquare(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    usps_transforms = transforms.Compose([
        ToRGB(),
        ResizeToSquare(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    return mnist_transforms, usps_transforms

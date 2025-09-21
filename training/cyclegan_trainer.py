import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os

from models.cyclegan import CycleGAN
from losses.adversarial_loss import GANLoss
from losses.cycle_loss import CycleConsistencyLoss, IdentityLoss
from .utils import MetricsTracker, ModelCheckpoint, EarlyStopping


class CycleGANTrainer:
    """
    Trainer for CycleGAN model.
    """
    
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config
        
        # Move model to device
        self.model.to(device)
        
        # Initialize optimizers
        self.optimizer_G = optim.Adam(
            list(self.model.G_MNIST_to_USPS.parameters()) + 
            list(self.model.G_USPS_to_MNIST.parameters()),
            lr=config['lr_g'], betas=(0.5, 0.999)
        )
        
        self.optimizer_D_MNIST = optim.Adam(
            self.model.D_MNIST.parameters(),
            lr=config['lr_d'], betas=(0.5, 0.999)
        )
        
        self.optimizer_D_USPS = optim.Adam(
            self.model.D_USPS.parameters(),
            lr=config['lr_d'], betas=(0.5, 0.999)
        )
        
        # Initialize loss functions
        self.gan_loss = GANLoss()
        self.cycle_loss = CycleConsistencyLoss(lambda_=config['lambda_cycle'])
        self.identity_loss = IdentityLoss(lambda_=config['lambda_identity'])
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # Initialize checkpointing
        self.checkpoint = ModelCheckpoint(
            filepath=os.path.join(config['checkpoint_dir'], 'cyclegan_best.pth'),
            monitor='total_loss',
            mode='min',
            save_best_only=True
        )
        
        # Initialize early stopping
        self.early_stopping = EarlyStopping(patience=config['patience'])
        
        # Learning rate schedulers
        self.scheduler_G = optim.lr_scheduler.LambdaLR(
            self.optimizer_G, lr_lambda=lambda epoch: 1.0 - epoch / config['epochs']
        )
        self.scheduler_D_MNIST = optim.lr_scheduler.LambdaLR(
            self.optimizer_D_MNIST, lr_lambda=lambda epoch: 1.0 - epoch / config['epochs']
        )
        self.scheduler_D_USPS = optim.lr_scheduler.LambdaLR(
            self.optimizer_D_USPS, lr_lambda=lambda epoch: 1.0 - epoch / config['epochs']
        )
    
    def train_epoch(self, mnist_loader, usps_loader):
        """Train for one epoch."""
        self.model.train()
        
        # Create iterators
        mnist_iter = iter(mnist_loader)
        usps_iter = iter(usps_loader)
        
        total_batches = min(len(mnist_loader), len(usps_loader))
        
        for batch_idx in tqdm(range(total_batches), desc="Training CycleGAN"):
            try:
                # Get batches
                mnist_images, _ = next(mnist_iter)
                usps_images, _ = next(usps_iter)
                
                mnist_images = mnist_images.to(self.device)
                usps_images = usps_images.to(self.device)
                
                # Forward pass
                outputs = self.model(mnist_images, usps_images)
                
                # Train generators
                self.optimizer_G.zero_grad()
                
                # GAN losses
                gan_loss_mnist = self.gan_loss(outputs['d_mnist_fake'], True)
                gan_loss_usps = self.gan_loss(outputs['d_usps_fake'], True)
                gan_loss_G = gan_loss_mnist + gan_loss_usps
                
                # Cycle consistency losses
                cycle_loss_mnist = self.cycle_loss(mnist_images, outputs['reconstructed_mnist'])
                cycle_loss_usps = self.cycle_loss(usps_images, outputs['reconstructed_usps'])
                cycle_loss = cycle_loss_mnist + cycle_loss_usps
                
                # Identity losses
                identity_loss_mnist = self.identity_loss(mnist_images, outputs['fake_mnist'])
                identity_loss_usps = self.identity_loss(usps_images, outputs['fake_usps'])
                identity_loss = identity_loss_mnist + identity_loss_usps
                
                # Total generator loss
                loss_G = gan_loss_G + cycle_loss + identity_loss
                
                loss_G.backward()
                self.optimizer_G.step()
                
                # Train discriminators
                # MNIST discriminator
                self.optimizer_D_MNIST.zero_grad()
                d_mnist_real_loss = self.gan_loss(outputs['d_mnist_real'], True)
                d_mnist_fake_loss = self.gan_loss(outputs['d_mnist_fake'], False)
                d_mnist_loss = (d_mnist_real_loss + d_mnist_fake_loss) * 0.5
                d_mnist_loss.backward()
                self.optimizer_D_MNIST.step()
                
                # USPS discriminator
                self.optimizer_D_USPS.zero_grad()
                d_usps_real_loss = self.gan_loss(outputs['d_usps_real'], True)
                d_usps_fake_loss = self.gan_loss(outputs['d_usps_fake'], False)
                d_usps_loss = (d_usps_real_loss + d_usps_fake_loss) * 0.5
                d_usps_loss.backward()
                self.optimizer_D_USPS.step()
                
                # Update metrics
                self.metrics_tracker.update(
                    gan_loss_G=gan_loss_G.item(),
                    cycle_loss=cycle_loss.item(),
                    identity_loss=identity_loss.item(),
                    loss_G=loss_G.item(),
                    d_mnist_loss=d_mnist_loss.item(),
                    d_usps_loss=d_usps_loss.item(),
                    total_loss=(loss_G + d_mnist_loss + d_usps_loss).item()
                )
                
            except StopIteration:
                break
    
    def train(self, mnist_loader, usps_loader, mnist_test_loader, usps_test_loader):
        """Train the CycleGAN model."""
        print("Starting CycleGAN training...")
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            # Train one epoch
            self.train_epoch(mnist_loader, usps_loader)
            
            # Update learning rates
            self.scheduler_G.step()
            self.scheduler_D_MNIST.step()
            self.scheduler_D_USPS.step()
            
            # Get average metrics
            metrics = self.metrics_tracker.get_summary()
            print(f"Average GAN Loss: {metrics['gan_loss_G']['mean']:.4f}")
            print(f"Average Cycle Loss: {metrics['cycle_loss']['mean']:.4f}")
            print(f"Average Identity Loss: {metrics['identity_loss']['mean']:.4f}")
            print(f"Average Total Loss: {metrics['total_loss']['mean']:.4f}")
            
            # Save checkpoint
            self.checkpoint(epoch, metrics, self.model)
            
            # Early stopping
            if self.early_stopping(metrics['total_loss']['mean'], self.model):
                print("Early stopping triggered")
                break
            
            # Reset metrics for next epoch
            self.metrics_tracker.reset()
        
        print("CycleGAN training completed!")
    
    def save_model(self, filepath):
        """Save the trained model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_MNIST_state_dict': self.optimizer_D_MNIST.state_dict(),
            'optimizer_D_USPS_state_dict': self.optimizer_D_USPS.state_dict(),
            'config': self.config
        }, filepath)
    
    def load_model(self, filepath):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D_MNIST.load_state_dict(checkpoint['optimizer_D_MNIST_state_dict'])
        self.optimizer_D_USPS.load_state_dict(checkpoint['optimizer_D_USPS_state_dict'])
        return checkpoint['config']

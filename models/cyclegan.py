import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual block for the generator."""
    
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
    
    def forward(self, x):
        return x + self.conv_block(x)


class Generator(nn.Module):
    """
    Generator for CycleGAN.
    Architecture: Encoder -> Residual Blocks -> Decoder
    """
    
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=6):
        super(Generator, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        residual_blocks = []
        for _ in range(num_residual_blocks):
            residual_blocks.append(ResidualBlock(256))
        self.residual_blocks = nn.Sequential(*residual_blocks)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, output_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.Tanh()
        )
    
    def forward(self, x):
        # Encoder
        x = self.encoder(x)
        
        # Residual blocks
        x = self.residual_blocks(x)
        
        # Decoder
        x = self.decoder(x)
        
        return x


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator for CycleGAN.
    """
    
    def __init__(self, input_channels=3):
        super(Discriminator, self).__init__()
        
        def discriminator_block(in_channels, out_channels, stride=2, normalization=True):
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1)]
            if normalization:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            *discriminator_block(input_channels, 64, stride=2, normalization=False),
            *discriminator_block(64, 128, stride=2, normalization=True),
            *discriminator_block(128, 256, stride=2, normalization=True),
            *discriminator_block(256, 512, stride=1, normalization=True),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )
    
    def forward(self, x):
        return self.model(x)


class CycleGAN(nn.Module):
    """
    Complete CycleGAN model with two generators and two discriminators.
    """
    
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=6):
        super(CycleGAN, self).__init__()
        
        # Generators: MNIST -> USPS and USPS -> MNIST
        self.G_MNIST_to_USPS = Generator(input_channels, output_channels, num_residual_blocks)
        self.G_USPS_to_MNIST = Generator(input_channels, output_channels, num_residual_blocks)
        
        # Discriminators
        self.D_MNIST = Discriminator(input_channels)
        self.D_USPS = Discriminator(input_channels)
    
    def forward(self, mnist_images, usps_images):
        """
        Forward pass for CycleGAN.
        
        Args:
            mnist_images: MNIST domain images
            usps_images: USPS domain images
        
        Returns:
            dict: Dictionary containing all generated images and discriminator outputs
        """
        # Generate fake images
        fake_usps = self.G_MNIST_to_USPS(mnist_images)
        fake_mnist = self.G_USPS_to_MNIST(usps_images)
        
        # Cycle consistency: reconstruct original images
        reconstructed_mnist = self.G_USPS_to_MNIST(fake_usps)
        reconstructed_usps = self.G_MNIST_to_USPS(fake_mnist)
        
        # Discriminator outputs
        d_mnist_real = self.D_MNIST(mnist_images)
        d_mnist_fake = self.D_MNIST(fake_mnist)
        d_usps_real = self.D_USPS(usps_images)
        d_usps_fake = self.D_USPS(fake_usps)
        
        return {
            'fake_mnist': fake_mnist,
            'fake_usps': fake_usps,
            'reconstructed_mnist': reconstructed_mnist,
            'reconstructed_usps': reconstructed_usps,
            'd_mnist_real': d_mnist_real,
            'd_mnist_fake': d_mnist_fake,
            'd_usps_real': d_usps_real,
            'd_usps_fake': d_usps_fake
        }
    
    def generate_mnist_to_usps(self, mnist_images):
        """Generate USPS images from MNIST images."""
        return self.G_MNIST_to_USPS(mnist_images)
    
    def generate_usps_to_mnist(self, usps_images):
        """Generate MNIST images from USPS images."""
        return self.G_USPS_to_MNIST(usps_images)

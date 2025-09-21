"""
Configuration settings for CyCADA training.
"""

import torch

# Device configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data configuration
DATA_CONFIG = {
    'batch_size': 64,
    'image_size': 32,
    'num_workers': 4,
    'download': True
}

# CycleGAN configuration
CYCLEGAN_CONFIG = {
    'input_channels': 3,
    'output_channels': 3,
    'num_residual_blocks': 6,
    'lr_g': 0.0002,  # Learning rate for generators
    'lr_d': 0.0002,  # Learning rate for discriminators
    'lambda_cycle': 10.0,  # Cycle consistency loss weight
    'lambda_identity': 5.0,  # Identity loss weight
    'epochs': 200,
    'patience': 20
}

# CyCADA configuration
CYCADA_CONFIG = {
    'feature_dim': 500,
    'num_classes': 10,
    'lr_f': 0.001,  # Learning rate for feature extractor
    'lr_c': 0.001,  # Learning rate for classifier
    'lr_d': 0.001,  # Learning rate for domain discriminator
    'lambda_adv': 1.0,  # Adversarial loss weight
    'lambda_sem': 1.0,  # Semantic consistency loss weight
    'pretrain_epochs': 10,  # Epochs to pretrain source classifier
    'epochs': 100,
    'step_size': 30,  # Learning rate decay step
    'eval_interval': 10,  # Evaluation interval
    'patience': 15
}

# Training configuration
TRAINING_CONFIG = {
    'seed': 42,
    'checkpoint_dir': 'checkpoints',
    'results_dir': 'results',
    'log_interval': 10,
    'save_interval': 20
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'num_samples': 1000,
    'tsne_perplexity': 30,
    'tsne_iterations': 1000
}

# Model paths
MODEL_PATHS = {
    'cyclegan': 'checkpoints/cyclegan_best.pth',
    'cycada': 'checkpoints/cycada_best.pth',
    'source_only': 'checkpoints/source_only_best.pth'
}

# Visualization configuration
VISUALIZATION_CONFIG = {
    'num_samples': 8,
    'figsize': (12, 8),
    'dpi': 300
}

# Complete configuration
CONFIG = {
    'device': DEVICE,
    'data': DATA_CONFIG,
    'cyclegan': CYCLEGAN_CONFIG,
    'cycada': CYCADA_CONFIG,
    'training': TRAINING_CONFIG,
    'evaluation': EVALUATION_CONFIG,
    'model_paths': MODEL_PATHS,
    'visualization': VISUALIZATION_CONFIG
}

# Default arguments for training
DEFAULT_ARGS = {
    'batch_size': 64,
    'epochs': 100,
    'lr': 0.001,
    'device': DEVICE,
    'seed': 42,
    'checkpoint_dir': 'checkpoints',
    'results_dir': 'results',
    'resume': False,
    'pretrain_cyclegan': True,
    'pretrain_epochs': 50,
    'eval_interval': 10,
    'save_interval': 20
}

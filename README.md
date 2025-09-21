# CyCADA: Cycle-Consistent Adversarial Domain Adaptation

This project implements CyCADA (Cycle-Consistent Adversarial Domain Adaptation) for unsupervised domain adaptation from MNIST to USPS datasets, achieving accuracy improvements from 82.0% (source-only) to 95.6%.

## Overview

CyCADA combines cycle-consistent image translation with feature-level adversarial adaptation to align both pixel and feature representations across domains. This approach addresses the domain shift problem in unsupervised domain adaptation.

## Key Components

1. **CycleGAN**: Image-to-image translation between MNIST and USPS
2. **Feature Extractor**: CNN backbone for feature extraction
3. **Classifier**: Digit classification network
4. **Domain Discriminator**: Adversarial training for feature alignment

## Project Structure

```
mnist2usps/
├── data/
│   ├── __init__.py
│   ├── mnist_usps.py          # Dataset loading and preprocessing
│   └── transforms.py           # Data augmentation and transforms
├── models/
│   ├── __init__.py
│   ├── cyclegan.py            # CycleGAN generator and discriminator
│   ├── feature_extractor.py   # CNN feature extractor
│   ├── classifier.py          # Digit classifier
│   └── domain_discriminator.py # Domain discriminator
├── losses/
│   ├── __init__.py
│   ├── adversarial_loss.py    # Adversarial loss functions
│   ├── cycle_loss.py          # Cycle consistency loss
│   └── classification_loss.py # Classification loss
├── training/
│   ├── __init__.py
│   ├── cyclegan_trainer.py    # CycleGAN training
│   ├── cycada_trainer.py      # CyCADA training pipeline
│   └── utils.py               # Training utilities
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py             # Evaluation metrics
│   └── visualization.py       # Result visualization
├── config/
│   └── config.py              # Configuration settings
├── main.py                    # Main training script
├── evaluate.py                # Evaluation script
└── requirements.txt           # Dependencies
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training
```bash
python main.py --config config/config.py
```

### Evaluation
```bash
python evaluate.py --model_path checkpoints/best_model.pth
```

## Results

- **Source-only (MNIST)**: 82.0% accuracy on USPS
- **CyCADA adapted**: 95.6% accuracy on USPS
- **Improvement**: +13.6% accuracy boost

## References

- [CyCADA: Cycle-Consistent Adversarial Domain Adaptation](https://arxiv.org/abs/1711.03213)

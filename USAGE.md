# CyCADA Usage Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Demo (Quick Test)
```bash
python demo.py
```
This runs a short demo with limited training to test the implementation.

### 3. Full Training
```bash
python main.py --epochs 100 --batch_size 64
```

### 4. Evaluate Trained Model
```bash
python evaluate.py --model_path checkpoints/cycada_final.pth --visualize
```

## Command Line Options

### Main Training Script (`main.py`)
- `--batch_size`: Batch size for training (default: 64)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate (default: 0.001)
- `--device`: Device to use (auto, cpu, cuda)
- `--pretrain_cyclegan`: Pretrain CycleGAN before CyCADA
- `--pretrain_epochs`: Epochs for CycleGAN pretraining (default: 50)

### Evaluation Script (`evaluate.py`)
- `--model_path`: Path to trained CyCADA model (required)
- `--cyclegan_path`: Path to trained CycleGAN model
- `--visualize`: Create visualizations
- `--num_samples`: Number of samples for visualization

## Expected Results

Based on the original CyCADA paper:
- **Source-only baseline**: 82.0% accuracy on USPS
- **CyCADA adapted**: 95.6% accuracy on USPS
- **Improvement**: +13.6% accuracy boost

## Project Structure

```
mnist2usps/
├── data/                    # Data loading and preprocessing
├── models/                  # Neural network architectures
├── losses/                  # Loss functions
├── training/                # Training pipelines
├── evaluation/              # Evaluation and visualization
├── config/                  # Configuration settings
├── main.py                  # Main training script
├── evaluate.py              # Evaluation script
├── demo.py                  # Quick demo script
└── requirements.txt         # Dependencies
```

## Training Process

1. **CycleGAN Training**: Learn image translation between MNIST and USPS
2. **Source Classifier Pretraining**: Train classifier on MNIST only
3. **CyCADA Training**: Adversarial domain adaptation with cycle consistency
4. **Evaluation**: Test on USPS target domain

## Key Features

- **CycleGAN**: Image-to-image translation with cycle consistency
- **Feature-level Adaptation**: Adversarial training on feature representations
- **Semantic Consistency**: Maintains semantic content during translation
- **Comprehensive Evaluation**: Detailed metrics and visualizations

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
   ```bash
   python main.py --batch_size 32 --device cpu
   ```

2. **USPS Download Fails**: Check internet connection or download manually

3. **Low Accuracy**: Increase training epochs or adjust learning rates

### Performance Tips

- Use GPU for faster training
- Increase batch size if you have more memory
- Adjust learning rates based on convergence
- Monitor training curves for overfitting

## Citation

If you use this implementation, please cite the original CyCADA paper:

```bibtex
@article{hoffman2018cycada,
  title={CyCADA: Cycle-Consistent Adversarial Domain Adaptation},
  author={Hoffman, Judy and Tzeng, Eric and Park, Taesung and Zhu, Jun-Yan and Isola, Phillip and Saenko, Kate and Efros, Alexei and Darrell, Trevor},
  journal={ICML},
  year={2018}
}
```

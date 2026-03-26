# Conditional GAN (cGAN) - Text-to-Image Generation

A minimal PyTorch implementation of a Conditional Generative Adversarial Network that generates FashionMNIST images based on text class labels.

## Project Structure

```
DL_9/
├── cgan.py              # Main training and generation script
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── data/                # FashionMNIST dataset (auto-downloaded)
└── output/              # Generated images and saved models
```

## Installation & Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the training:**
   ```bash
   python cgan.py
   ```

## How It Works

### Architecture
- **Generator**: Takes random noise (100-dim) + label embedding (10-dim) → generates 28×28 images
- **Discriminator**: Classifies real/fake image-label pairs

### Training
- Trains both Generator and Discriminator for 30 epochs
- Uses FashionMNIST dataset with 10 classes
- Binary Cross Entropy loss function
- Adam optimizer for both models

### Output
- Generates 10 sample images (one per class)
- Saves visualization to `output/generated_images.png`
- Saves trained models to `output/generator_model.pth` and `output/discriminator_model.pth`

## Classes
T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot

## Hyperparameters
- **Latent Dimension**: 100
- **Embedding Dimension**: 10
- **Batch Size**: 64
- **Epochs**: 30
- **Learning Rate**: 0.0002

## Notes
- First run downloads FashionMNIST (~30MB)
- Uses GPU if available, otherwise CPU
- Training time: ~2-5 minutes (GPU) or ~10-15 minutes (CPU)

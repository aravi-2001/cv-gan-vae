# Generative Models — GAN & VAE

PyTorch implementations of two foundational deep generative models: a **Deep Convolutional GAN (DCGAN)** for adversarial image synthesis and a **Variational Autoencoder (VAE)** for learning structured latent representations.

---

## Overview

### Generative Adversarial Network (GAN)

A two-player minimax game between:
- **Generator `G`**: maps random noise `z ~ p(z)` to synthetic images
- **Discriminator `D`**: distinguishes real images from generated ones

Both networks are trained simultaneously with opposing objectives until `G` produces images indistinguishable from the real data distribution.

### Variational Autoencoder (VAE)

An encoder-decoder model that learns a continuous, structured latent space:
- **Encoder**: maps input images to a distribution `q(z|x) = N(μ, σ²)`
- **Decoder**: reconstructs images from sampled latent codes `z ~ q(z|x)`
- **ELBO loss**: reconstruction loss + KL divergence regularization

---

## GAN Architecture

### Generator
```
z (latent dim) → FC → Reshape → ConvTranspose2d ×4 → Tanh → Image
```
Each transpose convolution block uses BatchNorm + ReLU. Final layer uses Tanh to output in `[-1, 1]`.

### Discriminator
```
Image → Conv2d ×4 → Flatten → FC → Sigmoid → real/fake probability
```
Uses spectral normalization for training stability. No batch norm in discriminator.

### Training Details
- Optimizer: Adam with `lr=2e-4`, `β=(0, 0.9)` (non-default β₁ for stability)
- Scheduler: linear learning rate decay over training
- Evaluation: Fréchet Inception Distance (FID) score

---

## VAE Architecture

### Encoder
```
Image → Conv2d ×3 → FC → [μ(z), log σ²(z)]
```

### Decoder
```
z → FC → Reshape → ConvTranspose2d ×3 → Sigmoid → Reconstructed Image
```

### Loss Function
```
L = E[log p(x|z)] - β · KL(q(z|x) ‖ p(z))
```
The KL term regularizes the latent space to be approximately standard Gaussian, enabling smooth interpolation and random sampling.

---

## File Structure

```
GAN+VAE/
├── networks.py          # Generator and Discriminator architectures
├── train.py             # GAN training loop
├── utils.py             # FID score computation, latent interpolation, sampling
├── q1_3.py              # GAN training variant 1
├── q1_4.py              # GAN training variant 2
├── q1_5.py              # GAN training variant 3
├── resize_dataset.py    # Dataset preprocessing and resizing
├── run_gan.sh           # Shell script for full training run
├── __init__.py
└── vae/
    ├── model.py         # VAE encoder-decoder architecture
    ├── train.py         # VAE training loop with ELBO loss
    └── utils.py         # Sampling and reconstruction utilities
```

---

## How to Run

### GAN Training

```bash
pip install torch torchvision numpy matplotlib

# Train GAN
python train.py

# Or use the provided shell script
bash run_gan.sh
```

### VAE Training

```bash
cd vae
python train.py
```

---

## Key Hyperparameters

| Parameter | GAN | VAE |
|-----------|-----|-----|
| Latent dim | 128 | 128 |
| Learning rate | 2e-4 | 1e-3 |
| β₁ (Adam) | 0.0 | 0.9 |
| Batch size | 64 | 64 |

---

## Dependencies

- Python 3.7+
- PyTorch
- torchvision
- NumPy
- Matplotlib

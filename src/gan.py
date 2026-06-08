"""
gan.py
------
Conditional GAN (CGAN) for synthetic data augmentation of the minority class.

Why GAN over SMOTE?
- SMOTE interpolates between existing points (limited diversity)
- GAN learns the actual underlying distribution and generates new samples
- Better for tabular medical data where feature correlations matter

Architecture:
- Generator: noise(16) → 32 → 64 → n_features  [ReLU + BatchNorm]
- Discriminator: n_features → 64 → 32 → 1       [LeakyReLU + Dropout]
- Loss: Binary Cross Entropy
- Training: alternating Generator/Discriminator updates
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


NOISE_DIM = 16
HIDDEN_DIM = 64
LR = 2e-4
BATCH_SIZE = 32


class Generator(nn.Module):
    def __init__(self, noise_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, HIDDEN_DIM),
            nn.BatchNorm1d(HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, output_dim),
            # No activation at end — we're generating scaled continuous features
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # Output: probability of being real
        )

    def forward(self, x):
        return self.net(x)


def train_gan(X_minority: np.ndarray, epochs: int = 300, verbose: bool = True) -> Generator:
    """
    Train GAN on minority class samples only.
    
    Args:
        X_minority: Scaled feature array of minority class (diabetic patients)
        epochs: Training iterations
    Returns:
        Trained Generator
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features = X_minority.shape[1]

    # Convert to tensors
    X_tensor = torch.FloatTensor(X_minority).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Init models
    G = Generator(NOISE_DIM, n_features).to(device)
    D = Discriminator(n_features).to(device)

    g_opt = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    print(f"[gan] Training GAN on {len(X_minority)} minority samples for {epochs} epochs...")

    for epoch in range(epochs):
        for (real_batch,) in loader:
            bs = real_batch.size(0)
            real_labels = torch.ones(bs, 1).to(device)
            fake_labels = torch.zeros(bs, 1).to(device)

            # --- Train Discriminator ---
            d_opt.zero_grad()
            d_real = D(real_batch)
            d_loss_real = criterion(d_real, real_labels)

            z = torch.randn(bs, NOISE_DIM).to(device)
            fake_data = G(z).detach()  # detach so G doesn't get D's gradients
            d_fake = D(fake_data)
            d_loss_fake = criterion(d_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_opt.step()

            # --- Train Generator ---
            g_opt.zero_grad()
            z = torch.randn(bs, NOISE_DIM).to(device)
            fake_data = G(z)
            g_loss = criterion(D(fake_data), real_labels)  # G wants D to say these are real
            g_loss.backward()
            g_opt.step()

        if verbose and (epoch + 1) % 100 == 0:
            print(f"[gan] Epoch {epoch+1}/{epochs} | D_loss: {d_loss.item():.4f} | G_loss: {g_loss.item():.4f}")

    print("[gan] Training complete.")
    return G


def generate_synthetic_samples(G: Generator, n_samples: int, noise_dim: int = NOISE_DIM) -> np.ndarray:
    """Generate n_samples synthetic minority-class feature vectors."""
    device = next(G.parameters()).device
    G.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, noise_dim).to(device)
        synthetic = G(z).cpu().numpy()
    print(f"[gan] Generated {n_samples} synthetic samples.")
    return synthetic


def augment_training_data(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 300):
    """
    Full augmentation pipeline:
    1. Isolate minority class (diabetic = 1)
    2. Train GAN on minority samples
    3. Generate enough samples to balance the dataset
    4. Return augmented X_train, y_train
    """
    minority_mask = y_train == 1
    X_minority = X_train[minority_mask]
    n_majority = (y_train == 0).sum()
    n_minority = minority_mask.sum()
    n_to_generate = n_majority - n_minority

    print(f"[gan] Class imbalance: majority={n_majority}, minority={n_minority}")
    print(f"[gan] Will generate {n_to_generate} synthetic samples to balance.")

    G = train_gan(X_minority, epochs=epochs)
    synthetic = generate_synthetic_samples(G, n_to_generate)

    X_aug = np.vstack([X_train, synthetic])
    y_aug = np.concatenate([y_train, np.ones(n_to_generate)])

    # Shuffle
    idx = np.random.permutation(len(X_aug))
    print(f"[gan] Augmented dataset size: {len(X_aug)} (balanced)")
    return X_aug[idx], y_aug[idx]

"""PyTorch autoencoder for anomaly detection."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED


class FraudAutoencoder(nn.Module):
    """Small fully connected autoencoder: 30 -> 16 -> 8 -> 16 -> 30."""

    def __init__(self, input_dim: int = 30):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _as_float_tensor(X) -> torch.Tensor:
    arr = np.asarray(X, dtype=np.float32)
    return torch.from_numpy(arr)


def train_autoencoder(
    X_train,
    y_train,
    input_dim: int = 30,
    epochs: int = 35,
    batch_size: int = 2048,
    lr: float = 1e-3,
    validation_fraction: float = 0.15,
    patience: int = 5,
    seed: int = SEED,
) -> tuple[FraudAutoencoder, list[dict]]:
    """Train the autoencoder using only legitimate transactions."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_arr = np.asarray(y_train)
    X_legit = np.asarray(X_train, dtype=np.float32)[y_arr == 0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X_legit))
    X_legit = X_legit[order]

    val_size = max(1, int(len(X_legit) * validation_fraction))
    X_val = X_legit[:val_size]
    X_fit = X_legit[val_size:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fit)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_tensor = torch.from_numpy(X_val)

    model = FraudAutoencoder(input_dim=input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    stale_epochs = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_recon = model(val_tensor)
            val_loss = float(criterion(val_recon, val_tensor).detach().cpu())

        epoch_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
        }
        history.append(epoch_row)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def reconstruction_errors(model: FraudAutoencoder, X, batch_size: int = 4096) -> np.ndarray:
    """Return per-row mean squared reconstruction error."""
    model.eval()
    tensor = _as_float_tensor(X)
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=False)
    errors = []
    with torch.no_grad():
        for (batch,) in loader:
            recon = model(batch)
            err = torch.mean((recon - batch) ** 2, dim=1)
            errors.append(err.cpu().numpy())
    return np.concatenate(errors)

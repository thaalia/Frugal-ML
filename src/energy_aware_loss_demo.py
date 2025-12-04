import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from energy_tracking import run_with_codecarbon, print_comparison

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Weight for the energy proxy term in the loss
LAMBDA_ENERGY = 1e-6  # kept small to avoid drowning the task loss


class SimpleMLP(nn.Module):
    """
    Small MLP for tabular binary classification.
    """
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)  # output: binary logit

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # raw logits


def make_dataloaders(test_size=0.2, batch_size=64):
    """
    Load dataset, split into train/test and return DataLoaders + input dimension.
    """
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1)
    )

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        X.shape[1],
    )


def energy_proxy_l1(model: nn.Module) -> torch.Tensor:
    """
    Simple energy proxy: sum of absolute values of all parameters.
    Larger weights imply a more complex, potentially costlier model.
    Differentiable proxy we can add to the loss.
    """
    total = 0.0
    for p in model.parameters():
        total = total + p.abs().sum()
    return total


def train_model(model, train_loader, epochs=15, lr=1e-3, use_energy_regularization=False):
    """
    Basic training loop for binary classification.

    If use_energy_regularization=True, the loss is:
        loss = task_loss + lambda_energy * energy_proxy_l1(model)
    otherwise:
        loss = task_loss
    """
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()

            logits = model(X_batch)
            task_loss = criterion(logits, y_batch)

            if use_energy_regularization:
                proxy = energy_proxy_l1(model)
                loss = task_loss + LAMBDA_ENERGY * proxy
            else:
                loss = task_loss

            loss.backward()
            optimizer.step()


def evaluate_accuracy(model, data_loader):
    """
    Evaluate binary accuracy on a dataloader.
    """
    model.to(DEVICE)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(X_batch)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
    return correct / total


def main():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    train_loader, test_loader, input_dim = make_dataloaders()

    # Baseline: loss = task_loss
    baseline_model = SimpleMLP(input_dim=input_dim, hidden_dim=32)

    def run_baseline():
        train_model(
            baseline_model,
            train_loader,
            epochs=15,
            lr=1e-3,
            use_energy_regularization=False,
        )
        return evaluate_accuracy(baseline_model, test_loader)

    baseline_acc, baseline_emissions = run_with_codecarbon(
        run_baseline,
        project_name="pytorch_energy_aware_baseline",
    )

    # Energy-aware: loss = task_loss + lambda * energy_proxy
    energy_aware_model = SimpleMLP(input_dim=input_dim, hidden_dim=32)

    def run_energy_aware():
        train_model(
            energy_aware_model,
            train_loader,
            epochs=15,
            lr=1e-3,
            use_energy_regularization=True,
        )
        return evaluate_accuracy(energy_aware_model, test_loader)

    energy_aware_acc, energy_aware_emissions = run_with_codecarbon(
        run_energy_aware,
        project_name="pytorch_energy_aware_loss",
    )

    # Summary
    print_comparison(
        title="PyTorch energy-aware loss demo",
        metric_name="accuracy",
        baseline_metric=baseline_acc,
        baseline_emissions=baseline_emissions,
        frugal_metric=energy_aware_acc,
        frugal_emissions=energy_aware_emissions,
    )


if __name__ == "__main__":
    main()

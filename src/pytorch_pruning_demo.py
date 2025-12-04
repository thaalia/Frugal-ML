import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.utils.prune as prune

from energy_tracking import run_with_codecarbon, print_comparison

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRUNING_AMOUNT = 0.3  # 30% pruning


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


def train_model(model, train_loader, epochs=10, lr=1e-3):
    """
    Basic training loop for binary classification.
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
            loss = criterion(logits, y_batch)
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


def apply_pruning(model, amount=0.5):
    """
    Apply unstructured L1 pruning on the first linear layer and print sparsity.
    """
    prune.l1_unstructured(model.fc1, name="weight", amount=amount)
    mask = model.fc1.weight_mask
    sparsity = 100.0 * (mask == 0).sum().item() / mask.numel()
    print(f"Sparsity after pruning: {sparsity:.1f}%")


def main():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    train_loader, test_loader, input_dim = make_dataloaders()

    # Baseline: dense model (no pruning)
    baseline_model = SimpleMLP(input_dim=input_dim, hidden_dim=32)

    def run_baseline():
        train_model(baseline_model, train_loader, epochs=15, lr=1e-3)
        return evaluate_accuracy(baseline_model, test_loader)

    baseline_acc, baseline_emissions = run_with_codecarbon(
        run_baseline,
        project_name="pytorch_pruning_baseline",
    )

    # Frugal variant: model with pruning
    pruned_model = SimpleMLP(input_dim=input_dim, hidden_dim=32)

    def run_pruned():
        # Train from scratch
        train_model(pruned_model, train_loader, epochs=15, lr=1e-3)
        # Apply pruning
        apply_pruning(pruned_model, amount=PRUNING_AMOUNT)
        # Optional fine-tuning after pruning
        train_model(pruned_model, train_loader, epochs=5, lr=1e-3)
        return evaluate_accuracy(pruned_model, test_loader)

    pruned_acc, pruned_emissions = run_with_codecarbon(
        run_pruned,
        project_name=f"pytorch_pruned_{PRUNING_AMOUNT}",
    )

    # Summary output
    print_comparison(
        title="PyTorch pruning demo",
        metric_name="accuracy",
        baseline_metric=baseline_acc,
        baseline_emissions=baseline_emissions,
        frugal_metric=pruned_acc,
        frugal_emissions=pruned_emissions,
    )


if __name__ == "__main__":
    main()

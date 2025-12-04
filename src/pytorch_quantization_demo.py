import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.cuda"
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message="torch.ao.quantization is deprecated*",
)

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torch.quantization as tq

from energy_tracking import run_with_codecarbon, print_comparison


RANDOM_STATE = 42
DEVICE = torch.device("cpu")  # quantization here targets CPU inference

# Silence PyTorch quantization deprecation noise for this small demo
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module="torch.ao.quantization"
)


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
        return self.fc2(x)


def make_dataloaders(test_size=0.2, batch_size=64):
    """
    Load the breast cancer dataset, split into train/test,
    and return DataLoaders plus input dimension.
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


def train_model(model, train_loader, epochs=15, lr=1e-3):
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


def main():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    train_loader, test_loader, input_dim = make_dataloaders()

    # Train baseline model in FP32 (no energy tracking here: focus on inference)
    baseline_model = SimpleMLP(input_dim=input_dim, hidden_dim=32)
    train_model(baseline_model, train_loader, epochs=15, lr=1e-3)

    # Measure inference energy for baseline FP32 model
    # Repeat inference N times to make the energy signal visible on a small example.
    def run_baseline_inference():
        N = 200
        acc_sum = 0.0
        for _ in range(N):
            acc_sum += evaluate_accuracy(baseline_model, test_loader)
        return acc_sum / N

    baseline_acc, baseline_emissions = run_with_codecarbon(
        run_baseline_inference,
        project_name="pytorch_quantization_baseline",
    )

    # Create quantized model (dynamic quantization on Linear layers)
    # Uses the legacy eager quantization API
    quantized_model = tq.quantize_dynamic(
        baseline_model,      # already trained model
        {nn.Linear},         # apply to Linear layers
        dtype=torch.qint8,   # 8-bit weights
    )

    # Measure inference energy for quantized INT8 model (same N)
    def run_quantized_inference():
        N = 200
        acc_sum = 0.0
        for _ in range(N):
            acc_sum += evaluate_accuracy(quantized_model, test_loader)
        return acc_sum / N

    quantized_acc, quantized_emissions = run_with_codecarbon(
        run_quantized_inference,
        project_name="pytorch_quantization_int8",
    )

    # 5. Summary
    print_comparison(
        title="PyTorch quantization demo",
        metric_name="accuracy",
        baseline_metric=baseline_acc,
        baseline_emissions=baseline_emissions,
        frugal_metric=quantized_acc,
        frugal_emissions=quantized_emissions,
    )


if __name__ == "__main__":
    main()

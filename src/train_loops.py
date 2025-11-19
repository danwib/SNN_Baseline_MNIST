# src/train_loops.py

from typing import Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _accuracy_from_counts(
    spk_rec: torch.Tensor, targets: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Given spike trains [T, B, C], compute spike counts and accuracy."""
    # Sum across time: [B, C]
    spk_count = spk_rec.sum(dim=0)
    preds = spk_count.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return spk_count, correct


def train_epoch_snn(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_interval: int = 100,
) -> Tuple[float, float]:
    """Train one epoch of an SNN.

    Assumes model(x) -> [T, B, C] spike trains and uses spike counts as logits.
    """

    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        spk_rec = model(data)  # [T, B, C]
        spk_count, correct = _accuracy_from_counts(spk_rec, targets)
        loss = criterion(spk_count, targets)

        loss.backward()
        optimizer.step()

        batch_size = data.size(0)
        total_loss += loss.item() * batch_size
        total_correct += correct
        total_samples += batch_size

        if (batch_idx + 1) % log_interval == 0:
            print(
                f"  [SNN train] batch {batch_idx+1}/{len(train_loader)} "
                f"loss={loss.item():.4f}"
            )

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def eval_snn(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate SNN on a dataset."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, targets in data_loader:
            data = data.to(device)
            targets = targets.to(device)

            spk_rec = model(data)
            spk_count, correct = _accuracy_from_counts(spk_rec, targets)
            loss = criterion(spk_count, targets)

            batch_size = data.size(0)
            total_loss += loss.item() * batch_size
            total_correct += correct
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def train_epoch_ann(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_interval: int = 100,
) -> Tuple[float, float]:
    """Train one epoch of a standard ANN."""
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(data)  # [B, C]
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = data.size(0)
        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        total_correct += (preds == targets).sum().item()
        total_samples += batch_size

        if (batch_idx + 1) % log_interval == 0:
            print(
                f"  [ANN train] batch {batch_idx+1}/{len(train_loader)} "
                f"loss={loss.item():.4f}"
            )

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def eval_ann(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate ANN on a dataset."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, targets in data_loader:
            data = data.to(device)
            targets = targets.to(device)

            outputs = model(data)
            loss = criterion(outputs, targets)

            batch_size = data.size(0)
            total_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc

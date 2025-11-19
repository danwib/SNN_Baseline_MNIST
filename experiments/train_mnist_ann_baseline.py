# experiments/train_mnist_ann_baseline.py

import os
import sys

import torch
from torch import optim

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import get_mnist_dataloaders
from src.models import MNISTANN, count_parameters
from src.train_loops import train_epoch_ann, eval_ann


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch_size = 64
    num_epochs = 5
    lr = 1e-3

    print(f"Using device: {device}")

    train_loader, test_loader = get_mnist_dataloaders(
        batch_size=batch_size
    )

    model = MNISTANN(num_hidden=512).to(device)
    print(
        f"MNIST ANN parameters: {count_parameters(model):,d}"
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_epoch_ann(
            model, train_loader, optimizer, device, log_interval=200
        )
        test_loss, test_acc = eval_ann(model, test_loader, device)

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"train loss={train_loss:.4f}, acc={train_acc*100:.2f}% | "
            f"test loss={test_loss:.4f}, acc={test_acc*100:.2f}%"
        )

    torch.save(model.state_dict(), "mnist_ann.pt")
    print("Saved trained ANN to mnist_ann.pt")


if __name__ == "__main__":
    main()

# experiments/train_nmnist_snn.py

import os
import sys

import torch
from torch import optim

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import get_nmnist_dataloaders
from src.models import NMNISTSNN, count_parameters
from src.train_loops import train_epoch_snn, eval_snn


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # N-MNIST is heavier; keep these modest as a starting point
    batch_size = 32
    num_epochs = 5
    time_window = 1000  # microseconds per frame for ToFrame
    lr = 1e-3

    # Optional cap to avoid super long runs on CPU
    MAX_TRAIN_BATCHES = 300  # set to None to use full epoch

    print(f"Using device: {device}")
    print(f"Loading N-MNIST frames with time_window={time_window} µs")

    train_loader, test_loader = get_nmnist_dataloaders(
        batch_size=batch_size,
        time_window=time_window,
    )


    model = NMNISTSNN(beta=0.5).to(device)
    print(
        f"N-MNIST SNN parameters: {count_parameters(model):,d}"
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        # Optional cap to avoid super long runs on CPU
        if MAX_TRAIN_BATCHES is not None:
            limited_train_iter = iter(train_loader)

            def limited_loader():
                for i in range(MAX_TRAIN_BATCHES):
                    try:
                        yield next(limited_train_iter)
                    except StopIteration:
                        break

            class _Wrapper:
                def __iter__(self):
                    return limited_loader()

                def __len__(self):
                    return min(MAX_TRAIN_BATCHES, len(train_loader))

            current_train_loader = _Wrapper()
        else:
            current_train_loader = train_loader

        print(f"\n=== Epoch {epoch}/{num_epochs} ===")
        train_loss, train_acc = train_epoch_snn(
            model,
            current_train_loader,
            optimizer,
            device,
            log_interval=10,  # <--- smaller so you see frequent updates
        )
        test_loss, test_acc = eval_snn(model, test_loader, device)

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"train loss={train_loss:.4f}, acc={train_acc*100:.2f}% | "
            f"test loss={test_loss:.4f}, acc={test_acc*100:.2f}%"
        )


    torch.save(model.state_dict(), "nmnist_snn.pt")
    print("Saved trained N-MNIST SNN to nmnist_snn.pt")


if __name__ == "__main__":
    main()

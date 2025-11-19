# src/datasets.py

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from snntorch.spikevision import spikedata


def get_mnist_dataloaders(
    data_dir: str = "./data/mnist",
    batch_size: int = 64,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Return train and test dataloaders for static MNIST."""

    os.makedirs(data_dir, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [0,1]
            transforms.Normalize((0.1307,), (0.3081,)),  # standard MNIST stats
        ]
    )

    train_ds = datasets.MNIST(
        root=data_dir, train=True, transform=transform, download=True
    )
    test_ds = datasets.MNIST(
        root=data_dir, train=False, transform=transform, download=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def get_nmnist_dataloaders(
    data_dir: str = "./data/nmnist",
    batch_size: int = 32,
    num_workers: int = 2,
    time_window: int = 1000,
) -> Tuple[DataLoader, DataLoader]:
    """Return train and test dataloaders for N-MNIST using Tonic.

    - Uses Tonic to load raw N-MNIST events.
    - Applies Denoise + ToFrame to convert events into frames.
    - Wraps with DiskCachedDataset for faster reloads.
    - Pads recordings in each batch so data has shape [B, T, C, H, W].

    Follows the approach in snnTorch Tutorial 7 (Neuromorphic Datasets with Tonic). :contentReference[oaicite:1]{index=1}
    """
    import tonic
    import tonic.transforms as tonic_transforms
    from tonic import DiskCachedDataset
    from tonic import collation

    os.makedirs(data_dir, exist_ok=True)

    # N-MNIST sensor size is (channels=2, height=34, width=34)
    sensor_size = tonic.datasets.NMNIST.sensor_size

    # Convert raw events -> frames
    frame_transform = tonic_transforms.Compose(
        [
            tonic_transforms.Denoise(filter_time=10000),
            tonic_transforms.ToFrame(
                sensor_size=sensor_size,
                time_window=time_window,  # microseconds per frame
            ),
        ]
    )

    # Raw event datasets
    train_raw = tonic.datasets.NMNIST(
        save_to=data_dir, transform=frame_transform, train=True
    )
    test_raw = tonic.datasets.NMNIST(
        save_to=data_dir, transform=frame_transform, train=False
    )

    # Cache frames to disk so subsequent epochs are faster
    cache_train = os.path.join(data_dir, "cache", "train")
    cache_test = os.path.join(data_dir, "cache", "test")
    os.makedirs(cache_train, exist_ok=True)
    os.makedirs(cache_test, exist_ok=True)

    cached_train = DiskCachedDataset(train_raw, cache_path=cache_train)
    cached_test = DiskCachedDataset(test_raw, cache_path=cache_test)

    # Pad samples in a batch to same length, with batch_first=True:
    #   data shape: [B, T, 2, 34, 34]
    pad_collate = collation.PadTensors(batch_first=True)

    train_loader = DataLoader(
        cached_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=pad_collate,
    )
    test_loader = DataLoader(
        cached_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=pad_collate,
    )

    return train_loader, test_loader


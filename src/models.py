# src/models.py

from typing import Tuple

import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate
from snntorch import spikegen


# ---------- MNIST SNN (fully connected) ----------


class MNISTSNN(nn.Module):
    """Simple 2-layer SNN for static MNIST.

    Pipeline:
      - Input: [batch, 1, 28, 28]
      - Encode as spike trains with rate encoding
      - FC -> LIF -> FC -> LIF across time steps
      - Output: spike trains [T, batch, 10]
    """

    def __init__(
        self,
        num_hidden: int = 512,
        num_steps: int = 25,
        beta: float = 0.95,
    ):
        super().__init__()
        self.num_steps = num_steps

        self.num_inputs = 28 * 28
        self.num_hidden = num_hidden
        self.num_outputs = 10

        spike_grad = surrogate.atan()  # smooth surrogate gradient

        self.fc1 = nn.Linear(self.num_inputs, self.num_hidden)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(self.num_hidden, self.num_outputs)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape [batch, 1, 28, 28], static MNIST images.

        Returns:
            spk2_rec: Tensor of shape [T, batch, num_outputs] with spikes.
        """
        # Rate encode to spikes: [T, batch, 1, 28, 28]
        spk_in = spikegen.rate(x, num_steps=self.num_steps)

        T, batch_size, _, H, W = spk_in.shape
        assert T == self.num_steps

        # Flatten spatial dims to [T, batch, 784]
        spk_in = spk_in.view(T, batch_size, -1)

        # Initialize membrane potentials using snn.Leaky convenience method
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spk2_rec = []

        for t in range(self.num_steps):
            cur1 = self.fc1(spk_in[t])  # [batch, hidden]
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)  # [batch, 10]
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)

        spk2_rec = torch.stack(spk2_rec, dim=0)  # [T, batch, 10]
        return spk2_rec


# ---------- MNIST ANN baseline (MLP) ----------


class MNISTANN(nn.Module):
    """Simple MLP baseline for MNIST."""

    def __init__(self, num_hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, num_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(num_hidden, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------- N-MNIST convolutional SNN ----------


class NMNISTSNN(nn.Module):
    """Convolutional SNN for N-MNIST.

    Architecture loosely follows the Beispiel from snnTorch's neuromorphic tutorial:
      12C5-MP2-32C5-MP2-800FC10  :contentReference[oaicite:4]{index=4}

    Input from NMNIST:
      - Per-sample shape: [T, 2, 32, 32]
      - Batch: [batch, T, 2, 32, 32]
    """

    def __init__(
        self,
        beta: float = 0.5,
    ):
        super().__init__()

        spike_grad = surrogate.atan()

        # conv1: 2 input channels (on/off), 12 filters of 5x5
        self.conv1 = nn.Conv2d(2, 12, kernel_size=5, stride=1, padding=0)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.pool1 = nn.MaxPool2d(2)  # 32x32 -> 14x14 after conv+pool

        # conv2: 12 -> 32 filters
        self.conv2 = nn.Conv2d(12, 32, kernel_size=5, stride=1, padding=0)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.pool2 = nn.MaxPool2d(2)  # 14x14 -> 5x5 after conv+pool

        # 32 * 5 * 5 ~= 800 units
        self.fc = nn.Linear(32 * 5 * 5, 10)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [batch, T, 2, 32, 32]

        Returns:
            spk_out_rec: [T, batch, 10]
        """
        batch_size, T, C, H, W = x.shape
        assert C == 2

        # Make time first: [T, batch, 2, 32, 32]
        x = x.permute(1, 0, 2, 3, 4)

        # Initialise hidden states
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        spk_out_rec = []

        for t in range(T):
            cur = self.conv1(x[t])          # [batch, 12, 28, 28]
            spk1, mem1 = self.lif1(cur, mem1)
            cur = self.pool1(spk1)          # [batch, 12, 14, 14]

            cur = self.conv2(cur)           # [batch, 32, 10, 10]
            spk2, mem2 = self.lif2(cur, mem2)
            cur = self.pool2(spk2)          # [batch, 32, 5, 5]

            cur = cur.view(cur.size(0), -1)  # [batch, 32*5*5]
            cur = self.fc(cur)               # [batch, 10]
            spk3, mem3 = self.lif3(cur, mem3)

            spk_out_rec.append(spk3)

        spk_out_rec = torch.stack(spk_out_rec, dim=0)  # [T, batch, 10]
        return spk_out_rec


# ---------- small helper ----------


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

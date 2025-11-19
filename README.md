# SNN Baselines on MNIST and Neuromorphic MNIST (N-MNIST)

This repository contains small but complete baselines for:

- A **spiking neural network (SNN)** on static MNIST
- A **standard ANN (MLP) baseline** on MNIST
- A **convolutional SNN** on the neuromorphic N-MNIST dataset using the Tonic event-based toolkit

The aim is to demonstrate:

- End-to-end training of SNNs with [snnTorch](https://github.com/jeshraghian/snntorch)
- Basic comparisons between SNNs and ANNs on MNIST
- How to work with event-based data (N-MNIST) in a modern PyTorch-style pipeline

---

## 1. Repository structure

```text
snn_baselines_mnist_dvs/
├── README.md                  # You are here
├── requirements.txt
├── src
│   ├── datasets.py            # MNIST and N-MNIST dataloaders
│   ├── models.py              # SNN + ANN model definitions
│   └── train_loops.py         # Generic training / evaluation loops
└── experiments
    ├── train_mnist_snn.py         # SNN on static MNIST
    ├── train_mnist_ann_baseline.py# ANN baseline on MNIST
    └── train_nmnist_snn.py        # Conv SNN on N-MNIST (Tonic)
```

---

## 2. Installation

Create and activate a virtual environment (optional but recommended), then from the repo root:

```bash
pip install -r requirements.txt
```

The key dependencies are:

- `torch`, `torchvision` – core deep learning + MNIST
- `snntorch` – spiking neuron layers, surrogate gradients, spike encoders
- `tonic` – event-based datasets and transforms for N-MNIST
- `numpy`, `matplotlib`, `tqdm` – numerics, plotting, progress bars

If you need a specific CUDA build of PyTorch, install that first from the official instructions, then run:

```bash
pip install -r requirements.txt --no-deps
```

to install the remaining Python packages without touching your PyTorch install.

---

## 3. Datasets

### 3.1 MNIST (static)

MNIST is provided via `torchvision.datasets.MNIST`. The helper:

```python
from src.datasets import get_mnist_dataloaders
```

returns train and test `DataLoader`s with standard normalisation applied.

The dataset is downloaded automatically into `./data/mnist` the first time you run one of the MNIST experiments.

### 3.2 N-MNIST (event-based)

N-MNIST is a neuromorphic version of MNIST captured with a dynamic vision sensor (DVS).  
This repo uses **Tonic** to handle the raw events and convert them into frame sequences.

The helper:

```python
from src.datasets import get_nmnist_dataloaders
```

does the following:

- downloads N-MNIST (via `tonic.datasets.NMNIST`) into `./data/nmnist`
- applies event-based transforms:
  - `Denoise(filter_time=10000)`
  - `ToFrame(sensor_size, time_window=...)` to bin events into frames
- wraps the dataset with `DiskCachedDataset` so precomputed frames are stored on disk
- uses a padding collate function so each batch has shape:

  ```text
  [batch_size, T, 2, H, W]
  ```

where `T` is the number of frames for that sample.

This matches the expected input format for the N-MNIST SNN model in `src/models.py`.

---

## 4. Models

All models live in `src/models.py`.

### 4.1 `MNISTSNN`

- A simple **2-layer fully connected SNN** for static MNIST.
- Pipeline:
  1. Input images `[B, 1, 28, 28]` are encoded into spike trains using `spikegen.rate` (`num_steps` time steps).
  2. A fully connected layer + `snn.Leaky` (LIF) layer.
  3. A second fully connected layer + `snn.Leaky`.
  4. Spike trains `[T, B, 10]` at the output.
- For training, spike counts over time are used as logits for a cross-entropy loss.

This is a clean, minimal example of a surrogate-gradient-trained SNN.

### 4.2 `MNISTANN`

- A small **MLP baseline**:
  - `Flatten` → `Linear(784, hidden)` → `ReLU` → `Linear(hidden, 10)`
- Trained with standard cross-entropy loss.

This provides a simple reference point for the SNN’s performance and parameter count.

### 4.3 `NMNISTSNN`

- A **convolutional SNN** for N-MNIST.
- Architecture (roughly):
  - Conv → LIF → MaxPool
  - Conv → LIF → MaxPool
  - Fully connected → LIF (10 outputs)
- Expects batched input of shape `[B, T, 2, H, W]`:
  - internally permuted to `[T, B, C, H, W]`
  - processed through the network over time
- Outputs `[T, B, 10]` spike trains; again, spike counts are used as logits.

---

## 5. Training and evaluation

The training logic is centralised in `src/train_loops.py`.

### 5.1 SNN training loops

For SNNs:

- `train_epoch_snn(model, train_loader, optimizer, device, log_interval)`
- `eval_snn(model, data_loader, device)`

Assumptions:

- `model(data)` returns spike trains of shape `[T, B, C]`.
- Spike counts over time are used as logits:

  ```python
  spk_count = spk_rec.sum(dim=0)  # [B, C]
  loss = CrossEntropyLoss()(spk_count, targets)
  ```

Accuracy is computed by `argmax` over spike counts.

### 5.2 ANN training loops

For standard ANNs:

- `train_epoch_ann(model, train_loader, optimizer, device, log_interval)`
- `eval_ann(model, data_loader, device)`

Assumptions:

- `model(data)` returns logits `[B, C]`.
- Cross-entropy loss is applied directly to the logits.

---

## 6. Experiments

All experiment entry points live in `experiments/`.

### 6.1 SNN on MNIST

```bash
python experiments/train_mnist_snn.py
```

What it does:

- Loads MNIST and constructs `MNISTSNN`
- Trains for a small number of epochs (configurable in the script)
- Prints epoch-wise train/test loss and accuracy
- Saves the model to `mnist_snn.pt`

### 6.2 ANN baseline on MNIST

```bash
python experiments/train_mnist_ann_baseline.py
```

What it does:

- Same MNIST loaders as above
- Uses `MNISTANN` (MLP) as a baseline
- Trains and reports metrics in the same way
- Saves the model to `mnist_ann.pt`

Comparing the two runs gives you:

- parameter counts (printed at start)
- accuracy vs. model type
- rough training time per epoch

### 6.3 Conv SNN on N-MNIST

```bash
python experiments/train_nmnist_snn.py
```

What it does:

- Loads event-based N-MNIST via Tonic, converts to frame sequences
- Constructs `NMNISTSNN`
- Trains for a small number of epochs (configurable)
- Optionally limits the number of training batches per epoch to keep CPU runs manageable
- Saves the model to `nmnist_snn.pt`

The first run will download and preprocess N-MNIST and create disk caches, so it may take a little longer. Subsequent runs will be much faster.

---

## 7. Notes for WSL / headless environments

The training scripts do **not** call `plt.show()` and do not require an interactive display. They simply print textual logs and save trained models.

If you later add plotting scripts and run under WSL or a remote server:

- prefer saving plots to a `figures/` directory with `plt.savefig(...)`
- you can open the current directory in Windows Explorer from WSL with:

```bash
explorer.exe .
```

and view the generated PNGs on the Windows side.

---

## 8. Possible extensions

Some ideas for extending this repo (and for future work):

- Add simple **energy proxies**:
  - count spikes per layer and compare SNN vs ANN operations.
- Implement basic **continual learning** scenarios for MNIST and compare:
  - plain SNN,
  - SNN with replay or regularisation,
  - ANN baselines.
- Swap in alternative neuron models (e.g. different LIF variants, conductance-based LIF).
- Try additional neuromorphic datasets available in Tonic (e.g. DVS Gestures) with similar SNN architectures.

This repo is intended as a compact, inspectable starting point for SNN experimentation on both static and neuromorphic benchmarks.

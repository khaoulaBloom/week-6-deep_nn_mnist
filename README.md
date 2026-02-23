# Deep Neural Network on MNIST

This project trains a fully connected deep neural network (PyTorch) on the MNIST handwritten digits dataset and plots training loss/accuracy over epochs.

## Features

- Multi-layer MLP for MNIST classification
- Batch normalization and dropout in hidden layers
- Configurable hidden sizes and hyperparameters
- Weight initialization options: `same`, `xavier`, `he`
- Training metrics visualization with Matplotlib

## Project Structure

```text
.
├── main.py       # Dataset loading, model setup, training, plotting
├── model.py      # DeepNN architecture
├── train.py      # Training loop (SGD + CrossEntropyLoss)
├── utils.py      # Weight initialization helper
├── config.py     # Model/training hyperparameters
├── pyproject.toml
└── data/         # MNIST download directory
```

## Requirements

- Python 3.11+
- Dependencies:
  - `torch`
  - `torchvision`
  - `matplotlib`

## Setup

### Option 1: `uv` (recommended if installed)

```bash
uv sync
```

### Option 2: `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch torchvision matplotlib
```

## Run

```bash
python main.py
```

On first run, MNIST is downloaded to `./data`. During training, the script prints epoch loss and accuracy, then opens a plot window with:

- Training Loss vs Epoch
- Training Accuracy (%) vs Epoch

## Configuration

Edit [`config.py`](/Users/mac/Desktop/Datalumina/PythonProjects/week-6-deep_nn_mnist/config.py) to tune:

- Model: `INPUT_SIZE`, `HIDDEN_SIZES`, `OUTPUT_SIZE`, `DROPOUT_RATE`
- Training: `LEARNING_RATE`, `MOMENTUM`, `EPOCHS`, `BATCH_SIZE`
- Initialization: `INITIALIZATION` (`"same"`, `"xavier"`, `"he"`)

Current defaults:

```python
INPUT_SIZE = 28 * 28
HIDDEN_SIZES = [256, 128, 64]
OUTPUT_SIZE = 10
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.01
MOMENTUM = 0.9
EPOCHS = 5
BATCH_SIZE = 64
INITIALIZATION = "he"
```

## Notes

- This script trains on the MNIST training split only; no validation/test evaluation is included yet.
- The model expects grayscale `28x28` inputs and flattens them inside `forward()`.

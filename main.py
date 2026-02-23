
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

import config
from model import DeepNN
from utils import initialize_weights
from train import train


def plot_training_curves(losses, accuracies):
    epochs = range(1, len(losses) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, marker="o")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracies, marker="o")
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def main():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )

    model = DeepNN(
        config.INPUT_SIZE,
        config.HIDDEN_SIZES,
        config.OUTPUT_SIZE,
        config.DROPOUT_RATE
    )

    initialize_weights(model, config.INITIALIZATION)

    losses, accuracies = train(
        model,
        train_loader,
        config.LEARNING_RATE,
        config.MOMENTUM,
        config.EPOCHS
    )

    plot_training_curves(losses, accuracies)


if __name__ == "__main__":
    main()

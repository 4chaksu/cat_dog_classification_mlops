import torch

from src.data.dataset import get_dataloaders
from src.models.cnn import CatDogCNN


def main():
    train_loader, _, _ = get_dataloaders()

    images, labels = next(iter(train_loader))

    model = CatDogCNN()

    outputs = model(images)

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Outputs shape:", outputs.shape)
    print("Sample labels:", labels[:10])
    print("Sample outputs:")
    print(outputs[:3])


if __name__ == "__main__":
    main()
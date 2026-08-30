from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Dataset location
DATA_DIR = Path("data/processed/cats_dogs_5000_split")

# Image configuration
IMAGE_SIZE = 224
BATCH_SIZE = 32


def get_transforms():
    """
    Create transformations for training, validation, and testing.
    """

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


def get_dataloaders():
    """
    Create PyTorch datasets and dataloaders.
    """

    train_transform, eval_transform = get_transforms()

    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    images, labels = next(iter(train_loader))

    print("Train images shape:", images.shape)
    print("Train labels shape:", labels.shape)
    print("Classes:", train_loader.dataset.classes)
    print("Number of training images:", len(train_loader.dataset))
    print("Number of validation images:", len(val_loader.dataset))
    print("Number of test images:", len(test_loader.dataset))
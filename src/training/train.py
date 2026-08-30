from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score

from src.data.dataset import get_dataloaders
from src.models.cnn import CatDogCNN


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config():
    """Load configuration from YAML file."""
    with open("config/config.yaml", "r") as file:
        return yaml.safe_load(file)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train model for one epoch."""

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(all_labels, all_predictions)

    return epoch_loss, epoch_accuracy


def validate(model, loader, criterion, device):
    """Evaluate model on validation dataset."""

    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(all_labels, all_predictions)

    return epoch_loss, epoch_accuracy


def main():

    # --------------------------------------------------
    # Load configuration
    # --------------------------------------------------

    config = load_config()

    seed = config["seed"]
    epochs = config["training"]["epochs"]
    learning_rate = config["training"]["learning_rate"]
    weight_decay = config["training"]["weight_decay"]
    num_classes = config["model"]["num_classes"]

    set_seed(seed)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device("cpu")

    print("Device:", device)
    print("Epochs:", epochs)
    print("Learning rate:", learning_rate)

    # --------------------------------------------------
    # Data
    # --------------------------------------------------

    train_loader, val_loader, _ = get_dataloaders()

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = CatDogCNN(num_classes=num_classes)
    model.to(device)

    # --------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # --------------------------------------------------
    # Model checkpoint directory
    # --------------------------------------------------

    artifact_dir = Path(config["paths"]["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = artifact_dir / "best_model.pt"

    best_val_accuracy = 0.0

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(epochs):

        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device,
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": val_accuracy,
                    "epoch": epoch + 1,
                },
                best_model_path,
            )

            print(f"Best model saved to: {best_model_path}")

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Best model: {best_model_path}")


if __name__ == "__main__":
    main()
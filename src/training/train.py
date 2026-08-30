from pathlib import Path
import random

import mlflow
import mlflow.pytorch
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


def load_yaml(path):
    """Load a YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model for one epoch."""

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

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
    """Evaluate the model on the validation dataset."""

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

    config = load_yaml("config/config.yaml")
    mlflow_config = load_yaml("config/mlflow.yaml")

    seed = config["seed"]

    image_size = config["data"]["image_size"]
    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]

    epochs = config["training"]["epochs"]
    learning_rate = config["training"]["learning_rate"]
    weight_decay = config["training"]["weight_decay"]

    num_classes = config["model"]["num_classes"]
    dropout = config["model"]["dropout"]

    data_dir = config["paths"]["data_dir"]
    artifact_dir = Path(config["paths"]["artifact_dir"])

    set_seed(seed)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device("cpu")

    print("Device:", device)
    print("Epochs:", epochs)
    print("Learning rate:", learning_rate)

    # --------------------------------------------------
    # MLflow setup
    # --------------------------------------------------

    tracking_uri = mlflow_config["tracking_uri"]
    experiment_name = mlflow_config["experiment_name"]
    run_name = mlflow_config["run_name"]

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)

    # --------------------------------------------------
    # Start MLflow run
    # --------------------------------------------------

    with mlflow.start_run(run_name=run_name):

        # --------------------------------------------------
        # Log parameters
        # --------------------------------------------------

        mlflow.log_params(
            {
                "seed": seed,
                "image_size": image_size,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "num_classes": num_classes,
                "dropout": dropout,
                "architecture": "CNN_BatchNorm_4Conv",
                "dataset": "cats_dogs_5000",
                "train_images": 4000,
                "validation_images": 500,
                "test_images": 500,
            }
        )

        # --------------------------------------------------
        # Data
        # --------------------------------------------------

        train_loader, val_loader, _ = get_dataloaders()

        print("Training images:", len(train_loader.dataset))
        print("Validation images:", len(val_loader.dataset))

        # --------------------------------------------------
        # Model
        # --------------------------------------------------

        model = CatDogCNN(
            num_classes=num_classes,
            dropout=dropout,
        )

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
        # Checkpoint
        # --------------------------------------------------

        artifact_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        best_model_path = artifact_dir / "best_model.pt"

        best_val_accuracy = 0.0

        # --------------------------------------------------
        # Training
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

            # --------------------------------------------------
            # Log epoch metrics
            # --------------------------------------------------

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                },
                step=epoch + 1,
            )

            # --------------------------------------------------
            # Save best model
            # --------------------------------------------------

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

                print(
                    f"Best model saved to: {best_model_path}"
                )

        # --------------------------------------------------
        # Log final metric
        # --------------------------------------------------

        mlflow.log_metric(
            "best_val_accuracy",
            best_val_accuracy,
        )

        # --------------------------------------------------
        # Log model artifact
        # --------------------------------------------------

        mlflow.log_artifact(
            str(best_model_path),
            artifact_path="model",
        )

        print("\nTraining completed.")
        print(
            f"Best validation accuracy: "
            f"{best_val_accuracy:.4f}"
        )

        print(
            f"Best model: {best_model_path}"
        )


if __name__ == "__main__":
    main()
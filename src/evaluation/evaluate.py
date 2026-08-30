from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.data.dataset import get_dataloaders
from src.models.cnn import CatDogCNN


def main():
    # -----------------------------
    # Configuration
    # -----------------------------
    device = torch.device("cpu")

    model_path = Path("artifacts/best_model.pt")

    # -----------------------------
    # Load test data
    # -----------------------------
    _, _, test_loader = get_dataloaders()

    print("Test images:", len(test_loader.dataset))

    # -----------------------------
    # Load model
    # -----------------------------
    model = CatDogCNN(num_classes=2)

    checkpoint = torch.load(
        model_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    # -----------------------------
    # Predictions
    # -----------------------------
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    # -----------------------------
    # Metrics
    # -----------------------------
    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
    )

    # -----------------------------
    # Results
    # -----------------------------
    print("\nTest Results")
    print("-" * 30)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nConfusion Matrix")
    print(cm)


if __name__ == "__main__":
    main()
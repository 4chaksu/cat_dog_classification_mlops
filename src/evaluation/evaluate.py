from pathlib import Path

import mlflow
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

    tracking_uri = "sqlite:///mlflow.db"
    experiment_name = "cat_dog_classification"

    # -----------------------------
    # MLflow setup
    # -----------------------------
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # -----------------------------
    # Start evaluation run
    # -----------------------------
    with mlflow.start_run(run_name="cnn_evaluation"):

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

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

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

                predictions = torch.argmax(
                    outputs,
                    dim=1,
                )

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
        # Log parameters
        # -----------------------------
        mlflow.log_params(
            {
                "model": "CatDogCNN",
                "dataset": "cats_dogs_5000",
                "test_images": len(test_loader.dataset),
                "image_size": 224,
                "checkpoint": str(model_path),
            }
        )

        # -----------------------------
        # Log test metrics
        # -----------------------------
        mlflow.log_metrics(
            {
                "test_accuracy": accuracy,
                "test_precision": precision,
                "test_recall": recall,
                "test_f1": f1,
            }
        )

        # -----------------------------
        # Log confusion matrix
        # -----------------------------
        confusion_matrix_text = (
            "Confusion Matrix\n"
            "================\n"
            f"{cm}\n\n"
            "Class order: [Cat, Dog]\n"
        )

        mlflow.log_text(
            confusion_matrix_text,
            "evaluation/confusion_matrix.txt",
        )

        # -----------------------------
        # Log model checkpoint
        # -----------------------------
        mlflow.log_artifact(
            str(model_path),
            artifact_path="evaluation_model",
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

        print("\nMLflow evaluation run completed.")


if __name__ == "__main__":
    main()
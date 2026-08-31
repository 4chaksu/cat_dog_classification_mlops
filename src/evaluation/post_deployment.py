import json
import random
import urllib.request
import urllib.error
from pathlib import Path

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


API_URL = "http://localhost:8000/predict"

DATASET_DIR = Path("data/raw/PetImages")
OUTPUT_FILE = Path("experiments/post_deployment_metrics.json")

SAMPLES_PER_CLASS = 10
RANDOM_SEED = 42


def get_samples():
    random.seed(RANDOM_SEED)

    samples = []

    for label in ["Cat", "Dog"]:
        folder = DATASET_DIR / label

        images = [
            p for p in folder.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        selected = random.sample(
            images,
            min(SAMPLES_PER_CLASS, len(images))
        )

        for image_path in selected:
            samples.append(
                {
                    "path": image_path,
                    "true_label": label,
                }
            )

    random.shuffle(samples)

    return samples


def predict(image_path):
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"

    with open(image_path, "rb") as f:
        image_data = f.read()

    filename = image_path.name

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode()

    body += image_data
    body += f"\r\n--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        API_URL,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode())

    return result


def main():
    samples = get_samples()

    y_true = []
    y_pred = []

    results = []

    print(f"Evaluating {len(samples)} post-deployment requests...")
    print(f"API: {API_URL}")
    print()

    for sample in samples:
        image_path = sample["path"]
        true_label = sample["true_label"]

        try:
            response = predict(image_path)

            predicted_label = response["label"]

            y_true.append(true_label)
            y_pred.append(predicted_label)

            result = {
                "image": str(image_path),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "probabilities": response.get("probabilities", {}),
                "status": "success",
            }

            results.append(result)

            print(
                f"{image_path.name:25} "
                f"true={true_label:3} "
                f"predicted={predicted_label}"
            )

        except Exception as exc:
            results.append(
                {
                    "image": str(image_path),
                    "true_label": true_label,
                    "status": "failed",
                    "error": str(exc),
                }
            )

            print(
                f"{image_path.name:25} FAILED: {exc}"
            )

    if not y_true:
        raise RuntimeError("No successful predictions were collected.")

    labels = ["Cat", "Dog"]

    metrics = {
        "api_url": API_URL,
        "total_requests": len(samples),
        "successful_predictions": len(y_true),
        "failed_predictions": len(samples) - len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="binary",
            pos_label="Dog",
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="binary",
            pos_label="Dog",
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="binary",
            pos_label="Dog",
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        ).tolist(),
        "class_order": labels,
        "requests": results,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print()
    print("=" * 50)
    print("POST-DEPLOYMENT PERFORMANCE")
    print("=" * 50)
    print(f"Requests:  {metrics['total_requests']}")
    print(f"Success:   {metrics['successful_predictions']}")
    print(f"Failed:    {metrics['failed_predictions']}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print()
    print("Confusion Matrix [Cat, Dog]:")
    print(metrics["confusion_matrix"])
    print()
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
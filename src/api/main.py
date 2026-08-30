from pathlib import Path

import torch
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from torchvision import transforms

from src.models.cnn import CatDogCNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")

MODEL_PATH = Path("artifacts/best_model.pt")

CLASS_NAMES = ["Cat", "Dog"]

IMAGE_SIZE = 224


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Cat vs Dog Classification API",
    description="MLOps inference service for cat and dog classification",
    version="1.0.0",
)


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = CatDogCNN(num_classes=2)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "CatDogCNN",
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()

    # Convert image to RGB
    image = Image.open(
        __import__("io").BytesIO(image_bytes)
    ).convert("RGB")

    # Preprocess
    input_tensor = transform(image)

    # Add batch dimension
    input_tensor = input_tensor.unsqueeze(0)

    input_tensor = input_tensor.to(DEVICE)

    # Prediction
    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

    # Return result
    return {
        "label": CLASS_NAMES[predicted_class],
        "probabilities": {
            "Cat": round(
                probabilities[0].item(),
                4,
            ),
            "Dog": round(
                probabilities[1].item(),
                4,
            ),
        },
    }
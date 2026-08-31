from pathlib import Path
import logging
import time

import torch
from fastapi import FastAPI, File, UploadFile, Request
from PIL import Image
from torchvision import transforms

from src.models.cnn import CatDogCNN


# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("cat-dog-api")


# ============================================================
# Application Configuration
# ============================================================

app = FastAPI(
    title="Cat vs Dog Classification API",
    version="1.0.0",
)

IMAGE_SIZE = 224

CLASS_NAMES = {
    0: "Cat",
    1: "Dog",
}


# ============================================================
# Monitoring Metrics
# ============================================================

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_latency_seconds": 0.0,
}


# ============================================================
# Request Logging & Monitoring Middleware
# ============================================================

@app.middleware("http")
async def monitoring_middleware(
    request: Request,
    call_next,
):
    start_time = time.perf_counter()

    metrics["total_requests"] += 1

    try:
        response = await call_next(request)

        metrics["successful_requests"] += 1

        return response

    except Exception:
        metrics["failed_requests"] += 1

        logger.exception(
            "request_failed method=%s path=%s",
            request.method,
            request.url.path,
        )

        raise

    finally:
        latency = time.perf_counter() - start_time

        metrics["total_latency_seconds"] += latency

        logger.info(
            "request method=%s path=%s status=%s latency_ms=%.2f",
            request.method,
            request.url.path,
            getattr(
                locals().get("response", None),
                "status_code",
                500,
            ),
            latency * 1000,
        )


# ============================================================
# Image Preprocessing
# ============================================================

transform = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# Load Model
# ============================================================

MODEL_PATH = Path(
    "artifacts/best_model.pt"
)

model = CatDogCNN(
    num_classes=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model.eval()

logger.info(
    "model_loaded path=%s",
    MODEL_PATH,
)


# ============================================================
# Health Endpoint
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "CatDogCNN",
    }


# ============================================================
# Metrics Endpoint
# ============================================================

@app.get("/metrics")
def get_metrics():

    total_requests = metrics[
        "total_requests"
    ]

    if total_requests > 0:

        average_latency_ms = (
            metrics[
                "total_latency_seconds"
            ]
            / total_requests
            * 1000
        )

    else:

        average_latency_ms = 0.0

    return {
        "total_requests": total_requests,
        "successful_requests": metrics[
            "successful_requests"
        ],
        "failed_requests": metrics[
            "failed_requests"
        ],
        "average_latency_ms": round(
            average_latency_ms,
            2,
        ),
    }


# ============================================================
# Prediction Endpoint
# ============================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    image = Image.open(
        file.file
    ).convert("RGB")

    image_tensor = transform(
        image
    ).unsqueeze(0)

    with torch.no_grad():

        outputs = model(
            image_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

    predicted_label = CLASS_NAMES[
        predicted_class
    ]

    cat_probability = probabilities[
        0
    ].item()

    dog_probability = probabilities[
        1
    ].item()

    # --------------------------------------------------------
    # Prediction Logging
    # --------------------------------------------------------

    logger.info(
        "prediction label=%s "
        "cat_probability=%.4f "
        "dog_probability=%.4f",
        predicted_label,
        cat_probability,
        dog_probability,
    )

    return {
        "label": predicted_label,
        "probabilities": {
            "Cat": round(
                cat_probability,
                4,
            ),
            "Dog": round(
                dog_probability,
                4,
            ),
        },
    }
from io import BytesIO

from PIL import Image
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def create_test_image():
    image = Image.new("RGB", (224, 224), color="white")

    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)

    return buffer


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "CatDogCNN"


def test_predict_endpoint():
    image = create_test_image()

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.jpg",
                image,
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "label" in data
    assert "probabilities" in data

    assert data["label"] in ["Cat", "Dog"]

    assert "Cat" in data["probabilities"]
    assert "Dog" in data["probabilities"]

    probabilities = data["probabilities"]

    assert 0 <= probabilities["Cat"] <= 1
    assert 0 <= probabilities["Dog"] <= 1

import torch

from src.models.cnn import CatDogCNN


def test_model_output_shape():
    model = CatDogCNN(num_classes=2)

    images = torch.randn(4, 3, 224, 224)

    outputs = model(images)

    assert outputs.shape == (4, 2)


def test_model_output_is_tensor():
    model = CatDogCNN(num_classes=2)

    images = torch.randn(2, 3, 224, 224)

    outputs = model(images)

    assert isinstance(outputs, torch.Tensor)


def test_model_has_two_classes():
    model = CatDogCNN(num_classes=2)

    images = torch.randn(1, 3, 224, 224)

    outputs = model(images)

    assert outputs.shape[1] == 2

from PIL import Image
import torch

from src.data.dataset import get_transforms


def test_eval_transform_output_shape():
    _, eval_transform = get_transforms()

    image = Image.new("RGB", (300, 200), color="white")

    tensor = eval_transform(image)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)


def test_eval_transform_output_dtype():
    _, eval_transform = get_transforms()

    image = Image.new("RGB", (224, 224), color="white")

    tensor = eval_transform(image)

    assert tensor.dtype == torch.float32

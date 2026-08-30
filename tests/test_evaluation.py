import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def test_evaluation_metrics():
    labels = [0, 0, 1, 1]
    predictions = [0, 1, 1, 1]

    assert accuracy_score(labels, predictions) == 0.75
    assert precision_score(labels, predictions) == 2 / 3
    assert recall_score(labels, predictions) == 1.0
    assert round(f1_score(labels, predictions), 4) == 0.8


def test_confusion_matrix_shape():
    labels = [0, 0, 1, 1]
    predictions = [0, 1, 1, 1]

    cm = confusion_matrix(labels, predictions)

    assert isinstance(cm, np.ndarray)
    assert cm.shape == (2, 2)

"""Deterministic, from-scratch batch gradient descent for binary logistic regression."""

from __future__ import annotations

import math
from typing import Iterable

from app.ml.linear_regression import _standardize


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _point_log_loss(z: float, y: float) -> float:
    if z >= 0:
        return math.log1p(math.exp(-z)) + (1.0 - y) * z
    return math.log1p(math.exp(z)) - y * z


def loss_and_gradients(
    points: list[tuple[float, float, float]], w1: float, w2: float, bias: float
) -> tuple[float, float, float, float]:
    n = len(points)
    total_loss = 0.0
    dw1 = 0.0
    dw2 = 0.0
    db = 0.0
    for x, y, target in points:
        z = w1 * x + w2 * y + bias
        prob = sigmoid(z)
        error = prob - target
        total_loss += _point_log_loss(z, target)
        dw1 += error * x
        dw2 += error * y
        db += error
    return total_loss / n, dw1 / n, dw2 / n, db / n


def _snapshot(
    epoch: int,
    norm_w1: float,
    norm_w2: float,
    norm_b: float,
    x_mean: float,
    x_scale: float,
    y_mean: float,
    y_scale: float,
    points: list[tuple[float, float, float]],
    loss: float,
) -> dict:
    orig_w1 = norm_w1 / x_scale
    orig_w2 = norm_w2 / y_scale
    orig_b = norm_b - orig_w1 * x_mean - orig_w2 * y_mean
    correct = 0
    for x, y, target in points:
        z = norm_w1 * ((x - x_mean) / x_scale) + norm_w2 * ((y - y_mean) / y_scale) + norm_b
        predicted = 1.0 if sigmoid(z) >= 0.5 else 0.0
        if predicted == target:
            correct += 1
    result = {
        "epoch": epoch,
        "w1": orig_w1,
        "w2": orig_w2,
        "bias": orig_b,
        "loss": loss,
        "accuracy": correct / len(points),
        "normalized_w1": norm_w1,
        "normalized_w2": norm_w2,
        "normalized_bias": norm_b,
    }
    if not all(math.isfinite(value) for value in result.values() if isinstance(value, float)):
        raise ValueError("Training became numerically unstable for this dataset")
    return result


def train(
    points: Iterable[tuple[float, float, str]],
    learning_rate: float = 0.25,
    epochs: int = 300,
) -> dict:
    raw = [(x, y, label.strip()) for x, y, label in points]
    if not 2 <= len(raw) <= 5000:
        raise ValueError("Provide between 2 and 5,000 points")
    if learning_rate not in (0.05, 0.1, 0.25, 0.5) or epochs not in (100, 300, 500, 1000):
        raise ValueError("Unsupported training settings")
    if any(
        not math.isfinite(x)
        or not math.isfinite(y)
        or abs(x) > 1e12
        or abs(y) > 1e12
        or not label
        or len(label) > 60
        for x, y, label in raw
    ):
        raise ValueError("Points must have finite coordinates within ±1e12 and valid labels")

    classes: list[str] = []
    for _, _, label in raw:
        if label not in classes:
            classes.append(label)
    if len(classes) != 2:
        raise ValueError("Logistic regression requires exactly two distinct classes")

    if len({(x, y) for x, y, _ in raw}) < 2:
        raise ValueError("Feature pairs must not all be identical")

    xs, x_mean, x_scale = _standardize([x for x, _, _ in raw])
    ys, y_mean, y_scale = _standardize([y for _, y, _ in raw])
    eff_x_scale = x_scale or 1.0
    eff_y_scale = y_scale or 1.0

    pos_label = classes[1]
    targets = [1.0 if label == pos_label else 0.0 for _, _, label in raw]
    orig_data = [(x, y, target) for (x, y, _), target in zip(raw, targets)]
    normalized = list(zip(xs, ys, targets))

    w1 = w2 = bias = 0.0
    saved_epochs = {round(i * epochs / min(125, epochs)) for i in range(min(125, epochs) + 1)}
    snapshots = []
    for epoch in range(epochs + 1):
        loss, dw1, dw2, db = loss_and_gradients(normalized, w1, w2, bias)
        if epoch in saved_epochs:
            snapshots.append(
                _snapshot(
                    epoch,
                    w1,
                    w2,
                    bias,
                    x_mean,
                    eff_x_scale,
                    y_mean,
                    eff_y_scale,
                    orig_data,
                    loss,
                )
            )
        if epoch < epochs:
            w1 -= learning_rate * dw1
            w2 -= learning_rate * dw2
            bias -= learning_rate * db

    final = snapshots[-1]
    return {
        "settings": {"learning_rate": learning_rate, "epochs": epochs},
        "classes": classes,
        "total_epochs": epochs,
        "final_w1": final["w1"],
        "final_w2": final["w2"],
        "final_bias": final["bias"],
        "final_metrics": {"loss": final["loss"], "accuracy": final["accuracy"]},
        "snapshots": snapshots,
    }

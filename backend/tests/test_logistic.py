import json
import math
from pathlib import Path

import pytest

from app.ml.logistic_regression import loss_and_gradients, sigmoid, train


def test_sigmoid_and_gradients():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert 0.0 < sigmoid(-20.0) < 1e-8
    loss, dw1, dw2, db = loss_and_gradients([(0.0, 0.0, 0.0), (2.0, 0.0, 1.0)], 0.0, 0.0, 0.0)
    assert loss == pytest.approx(math.log(2.0))
    assert dw1 == pytest.approx(-0.5)
    assert dw2 == pytest.approx(0.0)
    assert db == pytest.approx(0.0)


def test_logistic_convergence_and_snapshots():
    points = [
        (1.0, 1.0, "Low"),
        (1.5, 1.2, "Low"),
        (2.0, 1.5, "Low"),
        (7.0, 6.0, "High"),
        (8.0, 6.5, "High"),
        (9.0, 7.0, "High"),
    ]
    result = train(points, learning_rate=0.25, epochs=300)
    assert result["classes"] == ["Low", "High"]
    assert result["total_epochs"] == 300
    assert result["final_metrics"]["accuracy"] == 1.0
    assert result["final_metrics"]["loss"] < result["snapshots"][0]["loss"]
    assert result["snapshots"][0]["epoch"] == 0
    assert result["snapshots"][0]["loss"] == pytest.approx(math.log(2.0))
    assert result["snapshots"][-1]["epoch"] == 300
    assert result == train(points, learning_rate=0.25, epochs=300)


def test_logistic_validation():
    with pytest.raises(ValueError, match="two distinct classes"):
        train([(1, 2, "Only"), (3, 4, "Only")])
    with pytest.raises(ValueError, match="two distinct classes"):
        train([(1, 2, "A"), (3, 4, "B"), (5, 6, "C")])
    with pytest.raises(ValueError, match="identical"):
        train([(1, 2, "A"), (1, 2, "B")])
    with pytest.raises(ValueError, match="finite"):
        train([(1, math.nan, "A"), (2, 3, "B")])


def test_bundled_logistic_examples_match_trainer():
    source = Path(__file__).resolve().parents[2] / "frontend" / "src" / "data" / "logistic_examples.json"
    examples = json.loads(source.read_text(encoding="utf-8"))
    assert len(examples) == 2
    for example in examples:
        assert example["training"] == train([tuple(point) for point in example["points"]])

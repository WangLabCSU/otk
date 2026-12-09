import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from otk.models.base_model import find_optimal_threshold


def _evaluation_module():
    script = Path(__file__).parents[1] / "scripts" / "evaluate_models.py"
    spec = importlib.util.spec_from_file_location("evaluate_models", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_threshold_ignores_terminal_precision_recall_endpoint():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.8, 0.9])
    assert find_optimal_threshold(labels, probabilities) == 0.8


@pytest.mark.parametrize(
    "labels, probabilities",
    [
        ([], []),
        ([0, 1], [0.2]),
        ([0, 1], [0.2, np.nan]),
        ([0, 1], [0.2, np.inf]),
    ],
)
def test_threshold_rejects_invalid_calibration_data(labels, probabilities):
    with pytest.raises(ValueError):
        find_optimal_threshold(labels, probabilities)


def test_gene_metrics_recompute_confusion_matrix():
    module = _evaluation_module()
    metrics = module.binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9], 0.65)
    assert metrics["Precision"] == pytest.approx(1 / 2)
    assert metrics["Recall"] == pytest.approx(1 / 2)
    assert (metrics["TP"], metrics["FP"], metrics["FN"], metrics["TN"]) == (1, 1, 1, 1)
    assert metrics["F1"] == pytest.approx(1 / 2)


def test_sample_metrics_use_any_gene_aggregation():
    module = _evaluation_module()
    metrics = module.sample_metrics(
        pd.Series(["S2", "S1", "S1", "S3"]),
        np.array([1, 0, 1, 0]),
        np.array([0.2, 0.9, 0.1, 0.4]),
        0.5,
    )
    assert metrics["total_samples"] == 3
    assert metrics["positive_samples"] == 2
    assert metrics["predicted_positive"] == 1
    assert (metrics["TP"], metrics["FP"], metrics["FN"], metrics["TN"]) == (1, 0, 1, 1)


@pytest.mark.parametrize("probability_dtype", [np.float32, np.float64])
def test_base_model_predictions_and_metrics_share_threshold_precision(probability_dtype):
    from otk.models.base_model import BaseEcDNAModel

    class Model(BaseEcDNAModel):
        def fit(self, *args, **kwargs):
            return self

        def predict_proba(self, features):
            return np.full(len(features), 0.7, dtype=probability_dtype)

        def save(self, path):
            pass

        def load(self, path):
            return self

    model = Model()
    model.optimal_threshold = 0.7
    features = pd.DataFrame({"x": [1, 2]})
    labels = pd.Series([1, 0])
    samples = pd.Series(["S1", "S1"], index=[10, 20])

    expected = 0 if probability_dtype is np.float32 else 1
    assert model.predict(features).tolist() == [expected, expected]
    gene_metrics = model.evaluate_gene_level(features, labels)
    assert gene_metrics["TP"] == expected
    assert gene_metrics["FN"] == 1 - expected
    sample_metrics = model.evaluate_sample_level(features, labels, samples)
    assert sample_metrics["TP"] == expected
    assert sample_metrics["FN"] == 1 - expected


def test_summary_update_uses_safe_yaml(tmp_path):
    module = _evaluation_module()
    path = tmp_path / "training_summary.yml"
    summary = {"optimal_threshold": 0.75, "gene_level": {"val": {"F1": 0.5}}}

    module.update_summary(path, summary)

    assert yaml.safe_load(path.read_text())["optimal_threshold"] == 0.75
    assert "python/object" not in path.read_text()


def test_evaluation_rejects_incomplete_split_coverage(monkeypatch, tmp_path):
    module = _evaluation_module()
    monkeypatch.setattr(module, "get_data_splits", lambda: ({"T1"}, {"T2"}, {"T3"}))

    class Predictor:
        def prepare_features(self, frame):
            return frame[["y"]].to_numpy(), ["y"]

        def predict_proba(self, features, names):
            return np.full(len(features), 0.5)

    monkeypatch.setattr(module, "UnifiedPredictor", lambda path: Predictor())
    path = tmp_path / "data.csv"
    path.write_text("sample,gene_id,y\nT1,G1,0\nUNKNOWN,G2,1\n")

    with pytest.raises(ValueError, match="outside the unified split"):
        module.evaluate_model(tmp_path / "model.pkl", path, 100)


def test_evaluation_uses_existing_checkpoint_threshold(monkeypatch, tmp_path):
    module = _evaluation_module()
    monkeypatch.setattr(module, "get_data_splits", lambda: ({"T1"}, {"T2"}, {"T3"}))

    class Predictor:
        optimal_threshold = 0.23

        def prepare_features(self, frame):
            return frame[["y"]].to_numpy(), ["y"]

        def predict_proba(self, features, names):
            return np.array([0.1, 0.4, 0.9])

    monkeypatch.setattr(module, "UnifiedPredictor", lambda path: Predictor())
    path = tmp_path / "data.csv"
    path.write_text("sample,gene_id,y\nT1,G1,0\nT2,G2,1\nT3,G3,1\n")

    _, threshold, frames = module.evaluate_model(tmp_path / "model.pkl", path, 100)

    assert threshold == 0.23
    assert module.binary_metrics(frames["val"]["y"], frames["val"]["prob"], threshold)[
        "threshold"
    ] == 0.23


def test_evaluation_rejects_missing_samples_and_duplicate_genes(monkeypatch, tmp_path):
    module = _evaluation_module()
    monkeypatch.setattr(module, "get_data_splits", lambda: ({"T1"}, {"T2"}, {"T3"}))

    class Predictor:
        def prepare_features(self, frame):
            return frame[["y"]].to_numpy(), ["y"]

        def predict_proba(self, features, names):
            return np.full(len(features), 0.5)

    monkeypatch.setattr(module, "UnifiedPredictor", lambda path: Predictor())
    path = tmp_path / "data.csv"
    path.write_text("sample,gene_id,y\nT1,G1,0\nT1,G1,0\nT2,G2,1\nT3,G3,0\n")

    with pytest.raises(ValueError, match="duplicate sample/gene"):
        module.evaluate_model(tmp_path / "model.pkl", path, 100)

    path.write_text("sample,gene_id,y\nT1,G1,0\nT2,G2,1\n")
    with pytest.raises(ValueError, match="no rows for the test split"):
        module.evaluate_model(tmp_path / "model.pkl", path, 100)


def test_contamination_status_cannot_be_cleared_by_recalculation():
    module = _evaluation_module()
    summary = {"test_metrics_valid": False, "evaluation_warning": "test leakage"}

    assert module.test_metrics_are_contaminated("xgb_tuned", summary, set())
    assert module.test_metrics_are_contaminated("xgb_new", summary, set())
    assert module.test_metrics_are_contaminated("xgb_new", {}, {"xgb_new"})
    assert not module.test_metrics_are_contaminated("xgb_new", {}, set())


def test_evaluation_rejects_duplicates_across_chunks(monkeypatch, tmp_path):
    module = _evaluation_module()
    monkeypatch.setattr(module, "get_data_splits", lambda: ({"T1"}, {"T2"}, {"T3"}))

    class Predictor:
        def prepare_features(self, frame):
            return frame[["y"]].to_numpy(), ["y"]

        def predict_proba(self, features, names):
            return np.full(len(features), 0.5)

    monkeypatch.setattr(module, "UnifiedPredictor", lambda path: Predictor())
    path = tmp_path / "data.csv"
    path.write_text(
        "sample,gene_id,y\nT1,G1,0\nT1,G1,0\nT2,G2,1\nT3,G3,0\n"
    )

    with pytest.raises(ValueError, match="across chunks"):
        module.evaluate_model(tmp_path / "model.pkl", path, 1)


def test_neural_models_share_threshold_selection():
    pytest.importorskip("torch")
    from otk.models.neural_models import EnsembleSuperModel, HybridEnsembleModel

    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.8, 0.9]
    assert EnsembleSuperModel._find_optimal_threshold(None, labels, probabilities) == 0.8
    assert HybridEnsembleModel._find_optimal_threshold(None, labels, probabilities) == 0.8

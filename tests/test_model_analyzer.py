import sys

import pytest


@pytest.fixture
def analyzer_module(monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.delitem(sys.modules, "otk_api.model_analyzer", raising=False)
    from otk_api import model_analyzer

    return model_analyzer


def test_report_excludes_contaminated_models_from_recommendations(analyzer_module):
    analyzer = analyzer_module.ModelAnalyzer.__new__(analyzer_module.ModelAnalyzer)
    contaminated = analyzer_module.ModelInfo(
        name="bad", model_type="XGB", input_dim=1, architecture_summary="x",
        is_trained=True, test_metrics_valid=False, evaluation_warning="test leakage",
    )
    contaminated.test_metrics.auPRC = 1.0
    contaminated.test_metrics.F1 = 1.0
    valid = analyzer_module.ModelInfo(
        name="good", model_type="XGB", input_dim=1, architecture_summary="x",
        is_trained=True,
    )
    valid.val_metrics.auPRC = 0.8
    valid.test_metrics.auPRC = 0.7
    analyzer.models = [valid, contaminated]

    report = analyzer.generate_sci_report()

    assert "bad (invalid)" in report
    assert "| **Best auPRC** | good | 0.7000 |" in report
    assert "| **Best F1-Score** | good | 0.0000 |" in report
    assert "contaminated" in report


def test_summary_parser_preserves_contamination_and_threshold(analyzer_module):
    parsed = analyzer_module.ModelAnalyzer.__new__(
        analyzer_module.ModelAnalyzer
    ).parse_training_summary({
        "test_metrics_valid": False,
        "evaluation_warning": "test leakage",
        "gene_level": {"val": {"auPRC": 0.8, "threshold": 0.75}},
        "sample_level": {"val": {"total_samples": 10}},
    })

    assert parsed["test_metrics_valid"] is False
    assert parsed["evaluation_warning"] == "test leakage"
    assert parsed["val_metrics"].optimal_threshold == 0.75


def test_sample_evaluation_uses_float64_threshold_precision(analyzer_module, monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd
    from otk.predict import predictor as predictor_module

    class Predictor:
        optimal_threshold = 0.7

        def __init__(self, *args, **kwargs):
            pass

        def prepare_features(self, frame):
            return frame[["x"]].to_numpy(), ["x"]

        def predict_proba(self, features, feature_names=None):
            return np.full(len(features), 0.7, dtype=np.float32)

    monkeypatch.setattr(predictor_module, "Predictor", Predictor)
    model_path = tmp_path / "best_model.pkl"
    model_path.touch()
    analyzer = analyzer_module.ModelAnalyzer.__new__(analyzer_module.ModelAnalyzer)
    analyzer.models_dir = tmp_path
    analyzer.data_df = pd.DataFrame({
        "sample": ["S1", "S1", "S2", "S2"],
        "x": [1, 2, 1, 2],
        "y": [0, 1, 0, 0],
    })
    analyzer.sample_splits = {"train": {"S1", "S2"}, "val": {"S1", "S2"}, "test": {"S1", "S2"}}
    model_info = analyzer_module.ModelInfo(
        name="model", model_type="XGB", input_dim=1, architecture_summary="x",
        is_trained=True, model_path=str(model_path),
    )

    train_metrics, _, _ = analyzer.evaluate_sample_level(model_info)

    assert train_metrics.TP == 0
    assert train_metrics.FN == 1
    assert train_metrics.TN == 1

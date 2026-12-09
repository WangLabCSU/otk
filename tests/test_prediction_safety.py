import subprocess
import time

import numpy as np
import pandas as pd
import pytest

from otk.predict.predictor import UnifiedPredictor
from otk_api.api.predictor_wrapper import fill_missing_columns
from otk_api.api.predictor_wrapper import run_prediction_job


def _predictor(feature_names):
    predictor = UnifiedPredictor.__new__(UnifiedPredictor)
    predictor.feature_names = feature_names
    predictor.config = None
    predictor.gene_freqs = {}
    return predictor


def test_model_critical_features_cannot_be_silently_defaulted():
    predictor = _predictor(["segVal", "AScore", "pLOH"])
    data = pd.DataFrame({
        "sample": ["S1"],
        "gene_id": ["G1"],
        "segVal": [3],
        "AScore": [np.nan],
    })
    with pytest.raises(ValueError, match="missing or null columns: AScore, pLOH"):
        predictor.prepare_features(data)


def test_complete_model_critical_features_are_accepted():
    predictor = _predictor(["segVal", "AScore", "pLOH"])
    data = pd.DataFrame({
        "sample": ["S1"],
        "gene_id": ["G1"],
        "segVal": [3],
        "AScore": [2],
        "pLOH": [0.1],
    })
    features, names = predictor.prepare_features(data)
    assert names == ["segVal", "AScore", "pLOH"]
    np.testing.assert_allclose(features, [[3, 2, 0.1]], atol=1e-7, rtol=0)


def test_xgboost_loader_restores_explicit_base_score(tmp_path):
    import json
    import pickle
    import xgboost as xgb

    features = pd.DataFrame({"feature": [0.0, 1.0]})
    model = xgb.train(
        {"objective": "binary:logistic", "base_score": 0.2, "max_depth": 1},
        xgb.DMatrix(features, label=[0, 1]),
        num_boost_round=2,
    )
    expected = model.predict(xgb.DMatrix(features))
    model.set_param({"base_score": 0.5})
    path = tmp_path / "xgb_new" / "best_model.pkl"
    path.parent.mkdir()
    with path.open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "feature_names": ["feature"],
                "optimal_threshold": 0.5,
                "base_score": 0.2,
                "boost_from_average": 1,
            },
            handle,
        )

    predictor = UnifiedPredictor(path)

    assert predictor.optimal_threshold == 0.5
    assert json.loads(predictor.model.save_config())["learner"]["learner_model_param"][
        "boost_from_average"
    ] == "1"
    np.testing.assert_array_equal(
        predictor.predict_proba(features.to_numpy(dtype=np.float32), ["feature"]), expected
    )


@pytest.mark.parametrize(
    "data, message",
    [
        (pd.DataFrame({"sample": ["S1"], "segVal": [3]}), "gene_id"),
        (pd.DataFrame({"gene_id": ["G1"], "segVal": [3]}), "sample"),
        (
            pd.DataFrame({"sample": ["S1"], "gene_id": ["G1"], "segVal": [np.nan]}),
            "finite numeric",
        ),
        (
            pd.DataFrame({"sample": ["S1"], "gene_id": ["G1"], "segVal": [-1]}),
            "nonnegative",
        ),
    ],
)
def test_prediction_rejects_missing_identifiers_and_invalid_total_cn(data, message):
    with pytest.raises(ValueError, match=message):
        _predictor(["segVal"]).prepare_features(data)


def test_prediction_rejects_duplicate_sample_gene_pairs():
    predictor = _predictor(["segVal"])
    data = pd.DataFrame({
        "sample": ["S1", "S1"],
        "gene_id": ["G1", "G1"],
        "segVal": [3, 4],
    })
    with pytest.raises(ValueError, match="one row per sample/gene pair"):
        predictor.prepare_features(data)


def test_prediction_csv_preserves_leading_zero_sample_ids(tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({
        "sample": ["001"], "gene_id": ["G1"], "segVal": [3], "minor_cn": [1],
        "purity": [0.8], "ploidy": [2.2], "AScore": [1], "pLOH": [0.0],
        "cna_burden": [1.0], "intersect_ratio": [1.0],
        **{f"CN{index}": [0.0] for index in range(1, 20)},
    }).to_csv(source, index=False)
    predictor = UnifiedPredictor.__new__(UnifiedPredictor)
    predictor.optimal_threshold = 0.5
    predictor.prepare_features = lambda data: (np.ones((len(data), 1), dtype=np.float32), ["feature"])
    predictor.predict_proba = lambda features, feature_names=None: np.full(len(features), 0.9)

    result = predictor.run(source)

    assert result["sample"].eq("001").all()


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_prediction_rejects_invalid_thresholds(threshold):
    from otk.predict.predictor import validate_prediction_threshold

    with pytest.raises(ValueError, match="finite number between 0 and 1"):
        validate_prediction_threshold(threshold)


def test_run_uses_explicit_threshold_without_mutating_predictor():
    predictor = UnifiedPredictor.__new__(UnifiedPredictor)
    predictor.optimal_threshold = 0.8
    predictor.prepare_features = lambda data: (np.ones((len(data), 1), dtype=np.float32), ["feature"])
    predictor.predict_proba = lambda features, feature_names=None: np.array([0.2, 0.8, 0.9])
    data = pd.DataFrame({
        "sample": ["S1", "S1", "S1"],
        "gene_id": ["G1", "G2", "G3"],
        "segVal": [2, 2, 2],
        "ploidy": [2, 2, 2],
    })

    result = predictor.run(data, threshold=0.5)

    assert result["prediction"].tolist() == [0, 1, 1]
    assert result["sample_level_prediction_label"].eq("circular").all()
    assert predictor.optimal_threshold == 0.8
    assert result["prediction_prob"].dtype == np.dtype("float64")


def test_prediction_paths_use_identical_probability_precision_at_threshold():
    predictor = UnifiedPredictor.__new__(UnifiedPredictor)
    predictor.optimal_threshold = 0.7
    predictor.prepare_features = lambda data: (
        np.ones((len(data), 1), dtype=np.float32), ["feature"]
    )
    probabilities = np.array([0.7], dtype=np.float32)
    predictor.predict_proba = lambda features, feature_names=None: probabilities
    data = pd.DataFrame({"sample": ["S1"], "gene_id": ["G1"], "segVal": [2]})

    result = predictor.run(data)
    binary = predictor.predict(np.ones((1, 1), dtype=np.float32), threshold=0.7)

    assert float(probabilities[0]) < 0.7
    assert result["prediction"].tolist() == binary.tolist() == [0]


def test_public_predict_function_forwards_threshold(monkeypatch, tmp_path):
    import importlib
    from otk.predict.predictor import predict

    predictor_module = importlib.import_module("otk.predict.predictor")
    class Predictor:
        def __init__(self, model_path, gpu):
            self.threshold = None

        def run(self, data, output_path, threshold=None):
            self.threshold = threshold
            return data

    predictor = Predictor("model", -1)
    monkeypatch.setattr(predictor_module, "UnifiedPredictor", lambda *args: predictor)
    data = pd.DataFrame({"sample": ["S1"]})

    result = predict("model", data, tmp_path, threshold=0)

    assert result is data
    assert predictor.threshold == 0


def test_sample_evaluation_validates_threshold_and_index_alignment():
    from otk.models.base_model import BaseEcDNAModel

    class Model(BaseEcDNAModel):
        def fit(self, *args, **kwargs):
            return self

        def predict_proba(self, features):
            return np.array([0.9, 0.1])

        def save(self, path):
            pass

        def load(self, path):
            return self

    model = Model()
    features = pd.DataFrame({"x": [1, 2]})
    labels = pd.Series([1, 0])
    samples = pd.Series(["S1", "S2"], index=[10, 20])

    metrics = model.evaluate_sample_level(features, labels, samples, threshold=0.5)
    assert (metrics["TP"], metrics["TN"]) == (1, 1)
    for threshold in [np.nan, 1.1]:
        with pytest.raises(ValueError, match="finite number between 0 and 1"):
            model.evaluate_sample_level(features, labels, samples, threshold=threshold)


def test_api_does_not_replace_measured_features_with_defaults(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "processed.csv"
    pd.DataFrame({
        "sample": ["S1"],
        "gene_id": ["G1"],
        "segVal": [3],
    }).to_csv(source, index=False)
    assert fill_missing_columns(str(source), str(output))
    result = pd.read_csv(output)
    assert "AScore" not in result.columns
    assert "CN1" not in result.columns
    assert "age" not in result.columns
    assert "intersect_ratio" not in result.columns


def test_frequency_derived_features_use_priors_with_nonzero_dataframe_index():
    predictor = _predictor(["freq_Circular", "has_circular", "amplicon_type_count"])
    predictor.gene_freqs = {
        "G1": {
            "freq_Linear": 0.1,
            "freq_BFB": 0,
            "freq_Circular": 0.2,
            "freq_HR": 0,
        }
    }
    data = pd.DataFrame(
        {"sample": ["S1"], "gene_id": ["G1"], "segVal": [3]},
        index=[17],
    )
    features, names = predictor.prepare_features(data)
    assert names == ["freq_Circular", "has_circular", "amplicon_type_count"]
    np.testing.assert_allclose(features, [[0.2, 1, 2]], atol=1e-7, rtol=0)


def test_prediction_worker_launch_failure_does_not_fall_back_in_process(monkeypatch, tmp_path):
    def fail_to_launch(*args, **kwargs):
        raise OSError("worker unavailable")

    monkeypatch.setattr(subprocess, "run", fail_to_launch)
    result = run_prediction_job(
        job_id="job",
        input_path=str(tmp_path / "input.csv"),
        output_dir=str(tmp_path),
        model_path=str(tmp_path / "model.pkl"),
        device_type="cpu",
        gpu_id=None,
    )
    assert result["success"] is False
    assert "Could not start isolated prediction worker" in result["error"]


def test_real_prediction_worker_preserves_input_error_type(tmp_path):
    model = tmp_path / "xgb_new" / "best_model.pkl"
    model.parent.mkdir()
    import pickle

    with model.open("wb") as handle:
        pickle.dump({"feature_names": ["AScore"], "optimal_threshold": 0.5}, handle)
    source = tmp_path / "input.csv"
    source.write_text("sample,gene_id,segVal\nS1,G1,3\n")

    result = run_prediction_job(
        "job", str(source), str(tmp_path), str(model), "cpu", None, timeout=30,
    )

    assert result["success"] is False
    assert result["error_type"] == "ValueError"
    assert "measured biological features" in result["error"]


def test_prediction_timeout_is_reported_and_forwarded(monkeypatch, tmp_path):
    from otk_api.api import predictor_wrapper

    timeouts = []

    def timeout_worker(cmd, **kwargs):
        timeouts.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout_worker)
    result = run_prediction_job(
        "job", str(tmp_path / "input.csv"), str(tmp_path), str(tmp_path / "model.pkl"),
        "cpu", None, timeout=0.05,
    )

    assert result["success"] is False
    assert result["error_type"] == "TimeoutError"
    assert timeouts == [0.05]


def test_real_prediction_subprocess_is_terminated_on_timeout(tmp_path):
    import pickle

    class SlowUnpickle:
        def __reduce__(self):
            return time.sleep, (5,)

    model = tmp_path / "xgb_new" / "best_model.pkl"
    model.parent.mkdir()
    with model.open("wb") as handle:
        pickle.dump(SlowUnpickle(), handle)
    source = tmp_path / "input.csv"
    source.write_text("sample,gene_id,segVal\nS1,G1,3\n")
    started = time.monotonic()

    result = run_prediction_job(
        "job", str(source), str(tmp_path), str(model), "cpu", None, timeout=0.2,
    )

    assert time.monotonic() - started < 3
    assert result["success"] is False
    assert result["error_type"] == "TimeoutError"

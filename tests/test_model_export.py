import importlib.util
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
import yaml


def test_model_export_preserves_exact_predictions(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "export_xgboost_models.py"
    spec = importlib.util.spec_from_file_location("export_xgboost_models", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    features = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]})
    labels = pd.Series([0, 1])
    model = xgb.train({"objective": "binary:logistic", "max_depth": 1, "base_score": 0.2},
                      xgb.DMatrix(features, label=labels), num_boost_round=2)
    checkpoint = {"model": model, "feature_names": list(features), "optimal_threshold": 0.5}
    path = tmp_path / "model.pkl"
    pd.to_pickle(checkpoint, path)
    restored, _ = module.export_checkpoint(path, features)
    np.testing.assert_array_equal(model.inplace_predict(features, validate_features=False),
                                  restored["model"].inplace_predict(features, validate_features=False))
    assert restored["base_score"] == pytest.approx(0.2)
    np.testing.assert_array_equal(
        model.inplace_predict(features, validate_features=False),
        restored["model"].inplace_predict(features, validate_features=False),
    )


@pytest.mark.parametrize("model_name", ["xgb_new", "xgb_tuned", "xgb_paper"])
def test_builtin_xgboost_checkpoints_do_not_use_legacy_serialization(model_name):
    path = Path(__file__).parents[1] / "otk_api" / "models" / model_name / "best_model.pkl"

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with path.open("rb") as handle:
            checkpoint = pickle.load(handle)

    assert isinstance(checkpoint["model"], xgb.Booster)


@pytest.mark.parametrize("model_name", ["xgb_new", "xgb_tuned", "xgb_paper"])
def test_builtin_xgboost_summary_uses_checkpoint_threshold(model_name):
    directory = Path(__file__).parents[1] / "otk_api" / "models" / model_name
    with (directory / "best_model.pkl").open("rb") as handle:
        checkpoint = pickle.load(handle)
    summary = yaml.safe_load((directory / "training_summary.yml").read_text())

    threshold = checkpoint["optimal_threshold"]
    assert np.isfinite(threshold) and 0 <= threshold <= 1
    summary_threshold = summary.get("optimal_threshold")
    if summary_threshold is None:
        summary_threshold = summary["gene_level"]["test"]["threshold"]
    assert summary_threshold == threshold
    for metrics in summary["gene_level"].values():
        assert metrics["threshold"] == threshold


@pytest.mark.parametrize(
    "model_name, expected_threshold",
    [
        ("xgb_new", 0.1640419065952301),
        ("xgb_tuned", 0.7788857221603394),
        ("xgb_paper", 0.585541307926178),
    ],
)
def test_builtin_xgboost_default_thresholds_are_unchanged(model_name, expected_threshold):
    path = Path(__file__).parents[1] / "otk_api" / "models" / model_name / "best_model.pkl"
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)

    assert checkpoint["optimal_threshold"] == expected_threshold


@pytest.mark.parametrize(
    "model_name, expected_base_score",
    [
        ("xgb_new", "[3.4913004E-3]"),
        ("xgb_tuned", "[1.9820091E-1]"),
        ("xgb_paper", "[3.4913004E-3]"),
    ],
)
def test_builtin_xgboost_base_scores_are_unchanged(model_name, expected_base_score):
    path = Path(__file__).parents[1] / "otk_api" / "models" / model_name / "best_model.pkl"
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)
    config = json.loads(checkpoint["model"].save_config())
    if "base_score" in checkpoint:
        config["learner"]["learner_model_param"]["base_score"] = [checkpoint["base_score"]]

    assert config["learner"]["learner_model_param"]["base_score"] == [
        json.loads(expected_base_score)[0]
    ]


def test_xgb_paper_training_features_match_checkpoint_order():
    from otk.models.xgb11_model import XGB11Model

    path = Path(__file__).parents[1] / "otk_api" / "models" / "xgb_paper" / "best_model.pkl"
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)

    assert XGB11Model.FEATURES == checkpoint["features"] == checkpoint["model"].feature_names
    data = pd.DataFrame({
        "total_cn": [3.0],
        "segVal": [3.0],
        "minor_cn": [1.0],
        "purity": [0.8],
        "ploidy": [2.0],
        "AScore": [1.0],
        "pLOH": [0.0],
        "cna_burden": [0.2],
        **{name: [0.1] for name in ["freq_Linear", "freq_BFB", "freq_Circular", "freq_HR"]},
    })
    assert list(XGB11Model().prepare_features(data).columns) == checkpoint["features"]

import numpy as np
import pandas as pd
import xgboost as xgb

from xgb_hyperparam_search import fit_final_model


def test_final_model_uses_validation_not_test_for_threshold(monkeypatch):
    features = pd.DataFrame({"feature": np.arange(40, dtype=float)})
    labels = pd.Series([0] * 36 + [1] * 4)
    original_train = xgb.train

    def recording_train(params, dtrain, **kwargs):
        assert len(kwargs["evals"]) == 2
        assert kwargs["evals"][0][1] == "train"
        assert kwargs["evals"][1][1] == "val"
        model = original_train(params, dtrain, num_boost_round=2, verbose_eval=False)
        model.best_iteration = 1
        model.best_score = 0.5
        return model

    monkeypatch.setattr(xgb, "train", recording_train)
    model, probabilities, threshold = fit_final_model(
        {"objective": "binary:logistic", "max_depth": 1},
        features,
        labels,
        features,
        labels,
        "cpu",
    )

    assert model.best_iteration == 1
    assert len(probabilities) == len(labels)
    assert 0 <= threshold <= 1
    assert model.num_boosted_rounds() == model.best_iteration + 1

    validation = xgb.DMatrix(features, label=labels)
    np.testing.assert_array_equal(
        model.predict(validation), model.predict(validation, iteration_range=(0, 2))
    )

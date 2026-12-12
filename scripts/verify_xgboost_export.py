"""Verify checkpoint export against original artifacts and the full modeling dataset."""

import argparse
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from otk.predict.predictor import UnifiedPredictor


def learner_parameters(model):
    config = json.loads(model.save_config())
    params = config["learner"]["learner_model_param"]
    base_score = params["base_score"]
    if isinstance(base_score, str):
        base_score = json.loads(base_score)
    params["base_score"] = float(base_score[0] if isinstance(base_score, list) else base_score)
    params["boost_from_average"] = int(params["boost_from_average"])
    return params


def verify(model_path, original_path, data_path, chunk_size):
    with model_path.open("rb") as handle:
        exported = pickle.load(handle)
    with original_path.open("rb") as handle:
        original = pickle.load(handle)["model"]
    current = exported["model"]
    if original.get_dump(dump_format="json") != current.get_dump(dump_format="json"):
        raise RuntimeError(f"Tree structure changed: {model_path}")
    original_config = json.loads(original.save_config())
    current_config = json.loads(current.save_config())
    if "base_score" in exported:
        current.set_param({
            "base_score": float(exported["base_score"]),
            "boost_from_average": int(exported.get(
                "boost_from_average",
                original_config["learner"]["learner_model_param"]["boost_from_average"],
            )),
        })
        current_config = json.loads(current.save_config())
    if learner_parameters(original) != learner_parameters(current):
        raise RuntimeError(f"Learner parameters changed: {model_path}")
    if original_config["learner"]["objective"] != current_config["learner"]["objective"]:
        raise RuntimeError(f"Objective changed: {model_path}")
    if original.attributes() != current.attributes():
        raise RuntimeError(f"Model attributes changed: {model_path}")

    original_predictor = UnifiedPredictor(original_path)
    exported_predictor = UnifiedPredictor(model_path)
    total = 0
    for chunk in pd.read_csv(data_path, dtype={"sample": str}, chunksize=chunk_size):
        original_features, original_names = original_predictor.prepare_features(chunk.copy())
        exported_features, exported_names = exported_predictor.prepare_features(chunk.copy())
        if original_names != exported_names:
            raise RuntimeError(f"Feature order changed: {model_path}")
        np.testing.assert_array_equal(exported_features, original_features)
        original_probabilities = original_predictor.predict_proba(original_features, original_names)
        exported_probabilities = exported_predictor.predict_proba(exported_features, exported_names)
        np.testing.assert_array_equal(exported_probabilities, original_probabilities)
        total += len(chunk)
    print(f"{model_path}: exact across {total} rows and identical tree JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, type=Path,
                        help="Exported checkpoint; may be repeated")
    parser.add_argument("--original", action="append", required=True, type=Path,
                        help="Original checkpoint in the same order as --model")
    parser.add_argument("--data", type=Path,
                        default=Path("src/otk/data/sorted_modeling_data.csv.gz"))
    parser.add_argument("--chunk-size", type=int, default=250_000)
    args = parser.parse_args()
    if len(args.model) != len(args.original):
        parser.error("--model and --original must have the same number of entries")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    for model_path, original_path in zip(args.model, args.original):
        verify(model_path, original_path, args.data, args.chunk_size)


if __name__ == "__main__":
    main()

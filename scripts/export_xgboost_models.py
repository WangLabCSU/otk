"""Re-export legacy XGBoost pickle checkpoints with the current binary runtime."""

import argparse
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def export_checkpoint(path, probe):
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), xgb.Booster):
        raise ValueError(f"Not an XGBoost checkpoint: {path}")
    original = checkpoint["model"]
    feature_names = checkpoint.get("feature_names", checkpoint.get("features"))
    if feature_names is not None:
        missing = set(feature_names).difference(probe.columns)
        if missing:
            raise ValueError(f"Probe is missing {sorted(missing)} for {path}")
        probe = probe.loc[:, feature_names]
    restored = xgb.Booster()
    restored.load_model(original.save_raw(raw_format="ubj"))
    expected = original.inplace_predict(probe, validate_features=False)
    actual = restored.inplace_predict(probe, validate_features=False)
    np.testing.assert_array_equal(actual, expected)
    if original.get_dump(dump_format="json") != restored.get_dump(dump_format="json"):
        raise RuntimeError(f"Tree structure changed: {path}")
    original_config = json.loads(original.save_config())
    restored_config = json.loads(restored.save_config())
    if original_config["learner"]["learner_model_param"] != restored_config["learner"]["learner_model_param"]:
        raise RuntimeError(f"Learner parameters changed: {path}")
    if original_config["learner"]["objective"] != restored_config["learner"]["objective"]:
        raise RuntimeError(f"Objective changed: {path}")
    if original.attributes() != restored.attributes():
        raise RuntimeError(f"Model attributes changed: {path}")
    base_score = original_config["learner"]["learner_model_param"]["base_score"]
    if isinstance(base_score, str):
        base_score = json.loads(base_score)
    checkpoint["base_score"] = float(base_score[0] if isinstance(base_score, list) else base_score)
    checkpoint["boost_from_average"] = int(
        original_config["learner"]["learner_model_param"]["boost_from_average"]
    )
    checkpoint["model"] = restored
    return checkpoint, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--probe", type=Path, required=True,
                        help="CSV with all feature columns used to verify exact predictions")
    parser.add_argument("--apply", action="store_true", help="Replace checkpoints after verification")
    args = parser.parse_args()
    probe = pd.read_csv(args.probe)
    for path in args.models:
        checkpoint, digest = export_checkpoint(path, probe)
        print(f"{path}: verified exact predictions; original sha256={digest}")
        if args.apply:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                with temporary.open("wb") as handle:
                    pickle.dump(checkpoint, handle, protocol=pickle.HIGHEST_PROTOCOL)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

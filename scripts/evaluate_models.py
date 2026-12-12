"""Recompute model metrics without changing checkpoints or their thresholds."""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from otk.data.data_split import get_data_splits
from otk.predict.predictor import UnifiedPredictor, validate_prediction_threshold


def binary_metrics(y_true, probabilities, threshold):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    threshold = validate_prediction_threshold(threshold)
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    tp = int(((predictions == 1) & (y_true == 1)).sum())
    fp = int(((predictions == 1) & (y_true == 0)).sum())
    fn = int(((predictions == 0) & (y_true == 1)).sum())
    tn = int(((predictions == 0) & (y_true == 0)).sum())
    return {
        "auPRC": float(auc(recall, precision)),
        "AUC": float(roc_auc_score(y_true, probabilities)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
    }


def sample_metrics(samples, y_true, probabilities, threshold):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    threshold = validate_prediction_threshold(threshold)
    frame = pd.DataFrame({"sample": samples, "y": y_true, "prob": probabilities})
    grouped = frame.groupby("sample", sort=True).agg({"y": "max", "prob": "max"})
    labels = grouped["y"].to_numpy()
    scores = grouped["prob"].to_numpy()
    predictions = (scores >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(labels, scores)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auPRC": float(auc(recall, precision)),
        "AUC": float(roc_auc_score(labels, scores)),
        "Accuracy": float(accuracy_score(labels, predictions)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "FN": fn,
        "FP": fp,
        "Precision": float(prec),
        "Recall": float(rec),
        "TN": tn,
        "TP": tp,
        "positive_samples": int(labels.sum()),
        "predicted_positive": int(predictions.sum()),
        "total_samples": int(len(labels)),
    }


def evaluate_model(model_path, data_path, chunk_size):
    predictor = UnifiedPredictor(model_path)
    train_samples, val_samples, test_samples = get_data_splits()
    split_samples = {"train": train_samples, "val": val_samples, "test": test_samples}
    overlap = (
        (set(train_samples) & set(val_samples))
        | (set(train_samples) & set(test_samples))
        | (set(val_samples) & set(test_samples))
    )
    if overlap:
        raise ValueError(f"Data splits overlap: {sorted(overlap)[:5]}")
    required_columns = {"sample", "gene_id", "y"}
    missing_columns = required_columns.difference(pd.read_csv(data_path, nrows=0).columns)
    if missing_columns:
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing_columns)}")
    assigned_samples = set()
    seen_sample_genes = set()
    collected = {name: {"sample": [], "y": [], "prob": []} for name in split_samples}
    for chunk in pd.read_csv(data_path, dtype={"sample": str}, chunksize=chunk_size):
        if chunk.empty:
            continue
        if chunk["sample"].isna().any() or chunk[["sample", "gene_id"]].duplicated().any():
            raise ValueError("Evaluation data contains missing sample IDs or duplicate sample/gene pairs")
        sample_genes = set(zip(chunk["sample"], chunk["gene_id"]))
        if seen_sample_genes.intersection(sample_genes):
            raise ValueError("Evaluation data contains duplicate sample/gene pairs across chunks")
        seen_sample_genes.update(sample_genes)
        labels = pd.to_numeric(chunk["y"], errors="coerce")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Evaluation labels must be finite binary zero/one values")
        chunk["y"] = labels.astype(int)
        unknown = set(chunk["sample"]).difference(set().union(*split_samples.values()))
        if unknown:
            raise ValueError(f"Evaluation data contains samples outside the unified split: {sorted(unknown)[:5]}")
        features, names = predictor.prepare_features(chunk)
        probabilities = np.asarray(predictor.predict_proba(features, names))
        if (
            len(probabilities) != len(chunk)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError("Model returned invalid prediction probabilities")
        assigned_samples.update(chunk["sample"])
        for name, samples in split_samples.items():
            mask = chunk["sample"].isin(samples).to_numpy()
            if mask.any():
                selected = chunk.loc[mask]
                collected[name]["sample"].append(selected["sample"].to_numpy())
                collected[name]["y"].append(selected["y"].to_numpy())
                collected[name]["prob"].append(probabilities[mask])
    frames = {}
    for name, values in collected.items():
        if not values["sample"]:
            raise ValueError(f"Evaluation data has no rows for the {name} split")
        frames[name] = {
            "sample": np.concatenate(values["sample"]),
            "y": np.concatenate(values["y"]),
            "prob": np.concatenate(values["prob"]),
        }
        missing_samples = split_samples[name].difference(set(frames[name]["sample"]))
        if missing_samples:
            raise ValueError(
                f"Evaluation data is missing {len(missing_samples)} samples from the {name} split: "
                f"{sorted(missing_samples)[:5]}"
            )
    all_samples = set().union(*split_samples.values())
    missing_total = all_samples.difference(assigned_samples)
    if missing_total:
        raise ValueError(f"Evaluation data is missing {len(missing_total)} unified-split samples")
    threshold = predictor.optimal_threshold
    return predictor, threshold, frames


def update_summary(summary_path, summary):
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    try:
        temporary.write_text(yaml.safe_dump(summary, sort_keys=False, default_flow_style=False))
        os.replace(temporary, summary_path)
    finally:
        temporary.unlink(missing_ok=True)


def test_metrics_are_contaminated(model_name, summary, marked_models):
    return model_name in marked_models or summary.get("test_metrics_valid") is False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, type=Path)
    parser.add_argument("--data", type=Path,
                        default=Path("src/otk/data/sorted_modeling_data.csv.gz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=300_000)
    parser.add_argument("--mark-test-contaminated", action="append", default=[], metavar="MODEL",
                        help="Flag a model directory's test metrics as invalid due to prior leakage")
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    contaminated_models = set(args.mark_test_contaminated)
    available_models = {path.parent.name for path in args.model}
    unknown_models = contaminated_models.difference(available_models)
    if unknown_models:
        parser.error(f"--mark-test-contaminated names models not being evaluated: {sorted(unknown_models)}")
    for model_path in args.model:
        predictor, threshold, frames = evaluate_model(
            model_path, args.data, args.chunk_size
        )
        threshold = validate_prediction_threshold(threshold)
        gene_level = {
            name: binary_metrics(frame["y"], frame["prob"], threshold)
            for name, frame in frames.items()
        }
        sample_level = {
            name: sample_metrics(frame["sample"], frame["y"], frame["prob"], threshold)
            for name, frame in frames.items()
        }
        summary_path = PROJECT_ROOT / "otk_api" / "models" / model_path.parent.name / "training_summary.yml"
        if summary_path.is_file():
            summary = yaml.safe_load(summary_path.read_text()) or {}
        else:
            summary = {"model_name": model_path.parent.name}
        contaminated = test_metrics_are_contaminated(
            model_path.parent.name, summary, contaminated_models
        )
        report[str(model_path)] = {
            "threshold": threshold,
            "gene_level": gene_level,
            "sample_level": sample_level,
            "test_metrics_valid": not contaminated,
        }
        if contaminated:
            report[str(model_path)]["evaluation_warning"] = (
                "Historical model training or selection accessed the held-out test split; "
                "reported test metrics are contaminated and cannot support release acceptance."
            )
        summary["gene_level"] = gene_level
        summary["sample_level"] = sample_level
        summary["test_metrics_valid"] = not contaminated
        if contaminated:
            summary["evaluation_warning"] = report[str(model_path)]["evaluation_warning"]
        summary_filename = f"{model_path.parent.name}_training_summary.yml"
        update_summary(args.output_dir / summary_filename, summary)
        print(json.dumps({model_path.parent.name: report[str(model_path)]}), flush=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

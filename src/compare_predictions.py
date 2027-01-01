import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.dataset import LABELS, clip_key, write_json


def read_predictions(path, expected_keys):
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Split", "Dialogue_ID", "Utterance_ID", "Prediction"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must have columns {sorted(required)}")
        for row in reader:
            key = row["Split"].strip().lower(), int(row["Dialogue_ID"]), int(row["Utterance_ID"])
            label = row["Prediction"].strip().lower()
            if key in predictions or label not in LABELS:
                raise ValueError(f"{path}: duplicate key or invalid emotion for {key}")
            predictions[key] = label
    missing = expected_keys - predictions.keys()
    extra = predictions.keys() - expected_keys
    if missing or extra:
        raise ValueError(
            f"{path}: {len(missing)} missing and {len(extra)} extra prediction keys. "
            f"First missing: {sorted(missing)[:3]}; first extra: {sorted(extra)[:3]}",
        )
    return predictions


def compare(data, split, prediction_files):
    manifest = data / f"{split}_audited.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    keys = [clip_key(entry) for entry in entries]
    expected = set(keys)
    if not keys or len(expected) != len(keys) or any(key[0] != split for key in keys):
        raise ValueError(f"{manifest}: empty manifest, duplicate key, or wrong split")
    targets = [entry["emotion"] for entry in entries]
    if any(label not in LABELS for label in targets):
        raise ValueError(f"{manifest}: unknown emotion in the reference labels")
    metrics = {}
    for name, path in prediction_files.items():
        predictions = read_predictions(path, expected)
        ordered = [predictions[key] for key in keys]
        report = classification_report(targets, ordered, labels=LABELS, output_dict=True, zero_division=0)
        metrics[name] = {
            "predictions": str(path),
            "accuracy": float(accuracy_score(targets, ordered)),
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "per_emotion": {label: report[label] for label in LABELS},
            "confusion_matrix": confusion_matrix(targets, ordered, labels=LABELS).tolist(),
        }
    return {"split": split, "manifest": str(manifest), "n": len(entries), "labels": LABELS, "models": metrics}


def main():
    parser = argparse.ArgumentParser(description="Compare MELD predictions on the exact same audited cohort.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    result = compare(args.data, args.split, {"audio": args.audio, "text": args.text, "fusion": args.fusion})
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

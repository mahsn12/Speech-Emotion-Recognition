import csv
from datetime import datetime
import json
from pathlib import Path


SAMPLE_RATE = 16_000
LABELS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
LABEL_IDS = {emotion: index for index, emotion in enumerate(LABELS)}


def clip_key(example):
    return example["split"], example["dialogue_id"], example["utterance_id"]


def read_annotations(directory, split):
    path = directory / f"{split}_sent_emo.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = {}
        for row in csv.DictReader(stream):
            dialogue_id = int(row["Dialogue_ID"])
            utterance_id = int(row["Utterance_ID"])
            filename = f"dia{dialogue_id}_utt{utterance_id}.mp4"
            emotion = row["Emotion"].strip().lower()
            if emotion not in LABEL_IDS or filename in entries:
                raise ValueError(f"Unexpected annotation in {path}: {filename}, {emotion}")
            start, end = (datetime.strptime(row[column], "%H:%M:%S,%f") for column in ("StartTime", "EndTime"))
            duration = (end - start).total_seconds()
            entries[filename] = {
                "split": split,
                "dialogue_id": dialogue_id,
                "utterance_id": utterance_id,
                "emotion": emotion,
                "label": LABEL_IDS[emotion],
                "source_id": filename,
                "duration_seconds": duration,
            }
    return entries


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

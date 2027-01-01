import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import wave

from src.dataset import SAMPLE_RATE, write_json


def audit(source):
    groups = defaultdict(list)
    manifests = {}
    excluded = []
    flagged_durations = []
    for split in ("train", "dev", "test"):
        manifest = json.loads((source / f"{split}.json").read_text(encoding="utf-8"))
        manifests[split] = []
        for item in manifest:
            path = source / item["wav"]
            with wave.open(str(path), "rb") as audio:
                pcm = audio.readframes(audio.getnframes())
            if not any(pcm):
                excluded.append({"split": split, "source_id": item["source_id"], "reason": "silent PCM"})
                continue
            actual = item["frames"] / SAMPLE_RATE
            expected = item["duration_seconds"]
            if abs(actual - expected) > max(0.5, abs(expected) * 0.1):
                flagged_durations.append({"split": split, "source_id": item["source_id"],
                                          "seconds": actual, "annotated_seconds": expected})
            manifests[split].append(item)
            groups[sha256(pcm).hexdigest()].append(item)
    duplicates = []
    drop = set()
    for fingerprint, items in groups.items():
        if len(items) == 1:
            continue
        train = [item for item in items if item["split"] == "train"]
        evaluation_match = len(train) < len(items)
        conflicting = len({item["emotion"] for item in items}) > 1
        duplicates.append({
            "pcm_sha256": fingerprint,
            "clips": [{key: item[key] for key in ("source_id", "split", "emotion")} for item in items],
            "conflicting_labels": conflicting,
        })
        dropped = train if evaluation_match else ([] if conflicting else train[1:])
        for item in dropped:
            drop.add(item["source_id"])
            excluded.append({"split": "train", "source_id": item["source_id"],
                             "reason": "matches evaluation audio" if evaluation_match else "duplicate training audio"})
    manifests["train"] = [item for item in manifests["train"] if item["source_id"] not in drop]
    counts = {}
    for split, items in manifests.items():
        if not items:
            raise ValueError(f"No usable clips in {split}")
        counts[split] = dict(Counter(item["emotion"] for item in items))
        # Place manifests beside the converted WAVs so paths remain relative to this root.
        write_json(source / f"{split}_audited.json", items)
    write_json(source / "audio_audit.json", {
        "class_counts": counts, "excluded": excluded, "duplicate_groups": duplicates,
        "duration_flags": flagged_durations,
    })
    sizes = {split: len(items) for split, items in manifests.items()}
    print(f"Usable audio after audit: {sizes}", flush=True)
    print(f"Excluded {len(excluded)} clips, found {len(duplicates)} exact duplicate groups, "
          f"flagged {len(flagged_durations)} durations", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Audit the converted MELD splits and filter training duplicates.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    args = parser.parse_args()
    audit(args.data)


if __name__ == "__main__":
    main()

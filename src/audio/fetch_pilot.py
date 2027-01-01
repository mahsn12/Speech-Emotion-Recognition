import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import Request, urlopen

from src.dataset import LABELS, read_annotations, write_json


ARCHIVES = "https://huggingface.co/datasets/zrr1999/MELD_Text_Audio/resolve/main/archive"
OFFICIAL_CSVS = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD"


def save_download(path, content):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def flac_duration(audio):
    # Read the sample rate and total sample count from the FLAC STREAMINFO block.
    if len(audio) < 42 or audio[:4] != b"fLaC" or audio[4] & 127:
        raise ValueError("Expected a FLAC STREAMINFO block")
    packed = int.from_bytes(audio[18:26], "big")
    rate = packed >> 44
    if not rate:
        raise ValueError("Invalid FLAC sample rate")
    return (packed & ((1 << 36) - 1)) / rate


def fetch(split, remote_split, output, annotations, count, seen):
    directory = output / split
    directory.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    selected = {}
    rejected = {}
    url = f"{ARCHIVES}/audios_{remote_split}.tgz?download=true"

    def keep(key, content):
        duration = flac_duration(content)
        official_duration = annotations[key]["duration_seconds"]
        if abs(duration - official_duration) > 0.25:
            rejected[key] = f"audio duration {duration:.3f}s, expected {official_duration:.3f}s"
            return False
        digest = sha256(content).digest()
        if digest in seen:
            rejected[key] = "duplicate archive audio"
            return False
        seen.add(digest)
        emotion = annotations[key]["emotion"]
        counts[emotion] += 1
        selected[key] = emotion
        print(f"{split}: {key} {emotion} ({counts[emotion]}/{count})", flush=True)
        return True

    for path in sorted(directory.glob("*.flac")):
        key = path.stem + ".mp4"
        if key not in annotations or not keep(key, path.read_bytes()):
            raise ValueError(f"Stored clip failed verification: {path}")
    if any(counts[label] < count for label in LABELS):
        with urlopen(Request(url, headers={"User-Agent": "MELD-local-pilot"}), timeout=60) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    name = PurePosixPath(member.name)
                    key = name.stem + ".mp4"
                    if (not member.isfile() or name.suffix != ".flac" or key not in annotations
                            or key in selected or counts[annotations[key]["emotion"]] >= count):
                        continue
                    stream = archive.extractfile(member)
                    content = stream.read()
                    if keep(key, content):
                        save_download(directory / name.name, content)
                    if all(counts[label] >= count for label in LABELS):
                        break
    if any(counts[label] < count for label in LABELS):
        raise ValueError(f"{split}: sample quota unmet: {dict(counts)}")
    write_json(directory / "source.json", {
        "audio_source": url, "annotation_source": OFFICIAL_CSVS,
        "clips": selected, "rejected": rejected,
    })


def main():
    parser = argparse.ArgumentParser(description="Fetch a small sample of MELD audio and official labels.")
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--output", type=Path, default=Path("data/raw_pilot"))
    parser.add_argument("--train-per-class", type=int, default=4)
    parser.add_argument("--dev-per-class", type=int, default=2)
    args = parser.parse_args()
    if min(args.train_per_class, args.dev_per_class) < 1:
        parser.error("per-class counts must be positive")
    args.annotations.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        filename = f"{split}_sent_emo.csv"
        path = args.annotations / filename
        if not path.is_file():
            with urlopen(f"{OFFICIAL_CSVS}/{filename}", timeout=45) as response:
                save_download(path, response.read())
    seen = set()
    for split, remote_split, count in (
        ("train", "train", args.train_per_class), ("dev", "validation", args.dev_per_class)
    ):
        fetch(split, remote_split, args.output, read_annotations(args.annotations, split), count, seen)


if __name__ == "__main__":
    main()

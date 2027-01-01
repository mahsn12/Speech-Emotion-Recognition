import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import subprocess
import wave

from imageio_ffmpeg import get_ffmpeg_exe

from src.dataset import LABELS, SAMPLE_RATE, read_annotations, write_json


def wav_frames(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, SAMPLE_RATE, 2):
            raise ValueError(f"{path} must be mono 16 kHz PCM16")
        frames = wav.getnframes()
        if frames < 400 or len(wav.readframes(frames)) != frames * 2:
            raise ValueError(f"{path} is too short or truncated")
        return frames


def convert(source, target, ffmpeg):
    temporary = target.with_suffix(".tmp.wav")
    try:
        subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-threads", "1", "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", str(temporary)],
            capture_output=True, text=True, check=True,
        )
        frames = wav_frames(temporary)
        temporary.replace(target)
        return frames
    finally:
        temporary.unlink(missing_ok=True)


def prepare(split, annotations, input_dir, output_dir, ffmpeg, quota, workers=1, reuse=False):
    clip_dir = output_dir / split
    clip_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for source in sorted(input_dir.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in (".mp4", ".wav", ".flac"):
            continue
        key = source.stem + ".mp4"
        if key in files:
            raise ValueError(f"Two clips match {key} in {input_dir}")
        files[key] = source
    counts = Counter()
    manifest = []
    skipped = {}
    def convert_entry(key):
        if key not in files:
            return None, "source clip missing"
        source = files[key]
        path = clip_dir / (source.stem + ".wav")
        try:
            if reuse and path.is_file():
                try:
                    frames = wav_frames(path)
                except (ValueError, wave.Error, EOFError):
                    frames = convert(source, path, ffmpeg)
                return dict(annotations[key], wav=path.relative_to(output_dir).as_posix(), frames=frames), None
            frames = convert(source, path, ffmpeg)
        except (subprocess.CalledProcessError, ValueError, wave.Error, EOFError) as error:
            return None, getattr(error, "stderr", None) or str(error)
        return dict(annotations[key], wav=path.relative_to(output_dir).as_posix(), frames=frames), None

    def record(key, result):
        item, error = result
        if item is None:
            if not quota or key in files:
                skipped[key] = error
        else:
            manifest.append(item)
            counts[item["emotion"]] += 1

    if quota:
        for key, entry in annotations.items():
            if counts[entry["emotion"]] < quota:
                record(key, convert_entry(key))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, (key, result) in enumerate(zip(annotations, executor.map(convert_entry, annotations)), 1):
                record(key, result)
                if index % 500 == 0:
                    print(f"{split}: processed {index}/{len(annotations)} annotations", flush=True)
    durations = [item["frames"] / SAMPLE_RATE for item in manifest]
    write_json(output_dir / f"{split}_preparation.json", {
        "prepared": len(manifest), "class_counts": {label: counts[label] for label in LABELS},
        "duration_seconds": ({"min": min(durations), "median": median(durations),
                              "max": max(durations)} if durations else None),
        "skipped": skipped,
    })
    if not manifest or (quota and any(counts[label] < quota for label in LABELS)):
        raise ValueError(f"{split}: insufficient usable clips for requested sample: {dict(counts)}")
    write_json(output_dir / f"{split}.json", manifest)
    print(f"{split}: verified {len(manifest)} mono 16 kHz WAVs, {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare WAVs and manifests from MELD split folders.")
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--source", type=Path, required=True, help="Root with train/, dev/, and optional test/")
    parser.add_argument("--output", type=Path, default=Path("data/pilot"))
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["train", "dev"])
    parser.add_argument("--train-per-class", type=int, default=4)
    parser.add_argument("--dev-per-class", type=int, default=2)
    parser.add_argument("--full", action="store_true", help="Use all usable clips in the requested splits")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Reuse valid WAVs from a previous conversion of the same source")
    args = parser.parse_args()
    if min(args.train_per_class, args.dev_per_class, args.workers) < 1:
        parser.error("per-class counts and workers must be positive")
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output folders must differ")
    ffmpeg = get_ffmpeg_exe()
    for split in args.splits:
        quota = None if args.full or split == "test" else (
            args.train_per_class if split == "train" else args.dev_per_class
        )
        prepare(split, read_annotations(args.annotations, split),
                args.source / split, args.output, ffmpeg, quota, args.workers, args.reuse_existing)


if __name__ == "__main__":
    main()

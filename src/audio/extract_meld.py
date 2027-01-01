import argparse
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
import tarfile

from src.dataset import read_annotations, write_json


def extract(archive, annotations, output):
    splits = {f"{name}.tar.gz": name for name in ("train", "dev", "test")}
    extracted = set()
    with tarfile.open(archive, mode="r|gz") as outer:
        for member in outer:
            split = splits.get(PurePosixPath(member.name).name)
            if split is None or not member.isfile():
                continue
            if split in extracted:
                raise ValueError(f"Duplicate split archive for {split}")
            targets = read_annotations(annotations, split)
            directory = output / split
            directory.mkdir(parents=True, exist_ok=True)
            seen = set()
            with outer.extractfile(member) as raw:
                with tarfile.open(fileobj=raw, mode="r|*") as inner:
                    for clip in inner:
                        name = PurePosixPath(clip.name).name
                        if not clip.isfile() or name not in targets:
                            continue
                        if name in seen:
                            raise ValueError(f"Duplicate archive member {split}/{name}")
                        seen.add(name)
                        path = directory / name
                        if path.is_file() and path.stat().st_size == clip.size:
                            continue
                        temporary = path.with_suffix(".tmp")
                        with inner.extractfile(clip) as payload, temporary.open("wb") as sink:
                            copyfileobj(payload, sink)
                        if temporary.stat().st_size != clip.size:
                            raise ValueError(f"Incomplete extraction of {split}/{name}")
                        temporary.replace(path)
            extracted.add(split)
            print(f"{split}: {len(seen)}/{len(targets)} CSV-matched clips extracted", flush=True)
    if extracted != set(splits.values()):
        raise ValueError(f"Missing split archives: {sorted(set(splits.values()) - extracted)}")
    write_json(output / "extraction_complete.json", {"source": str(archive), "splits": sorted(extracted)})


def main():
    parser = argparse.ArgumentParser(description="Extract official MELD MP4s into separate split folders.")
    parser.add_argument("--archive", type=Path, default=Path("data/downloads/MELD.Raw.tar.gz"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    extract(args.archive, args.annotations, args.output)


if __name__ == "__main__":
    main()

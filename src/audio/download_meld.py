import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen


SIZE = 10_878_146_150
SHA256 = "a56b4407d574195cbce470d86f9c9d72fcfea59b0e34502ecd4babee4a5c613e"
URLS = (
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz?download=true",
    "https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz",
)
CHUNK_SIZE = 8 * 1024 * 1024


def download_part(directory, start):
    end = min(start + CHUNK_SIZE, SIZE) - 1
    length = end - start + 1
    path = directory / f"{start:012d}.part"
    if path.is_file() and path.stat().st_size == length:
        return path
    temporary = path.with_suffix(".tmp")
    for attempt in range(6):
        request = Request(URLS[attempt % len(URLS)], headers={"Range": f"bytes={start}-{end}"})
        try:
            with urlopen(request, timeout=150) as response, temporary.open("wb") as output:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("The server returned the wrong byte range")
                while block := response.read(1024 * 1024):
                    output.write(block)
            if temporary.stat().st_size != length:
                raise ValueError("Incomplete range")
            temporary.replace(path)
            return path
        except (OSError, ValueError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == 5:
                raise RuntimeError(f"Download failed for bytes {start}-{end}") from error
            sleep(2 ** attempt)


def reuse_larger_ranges(old_directory, new_directory):
    old_size = 32 * 1024 * 1024
    for path in old_directory.glob("*.part"):
        start = int(path.stem)
        if start % old_size or path.stat().st_size != min(old_size, SIZE - start):
            continue
        with path.open("rb") as stream:
            for offset in range(start, min(SIZE, start + old_size), CHUNK_SIZE):
                block = stream.read(CHUNK_SIZE)
                target = new_directory / f"{offset:012d}.part"
                if not target.exists():
                    temporary = target.with_suffix(".tmp")
                    temporary.write_bytes(block)
                    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Download and verify the official MELD archive.")
    parser.add_argument("--output", type=Path, default=Path("data/downloads/MELD.Raw.tar.gz"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.output.is_file():
        with args.output.open("rb") as stream:
            if args.output.stat().st_size == SIZE and sha256_file(stream) == SHA256:
                print(f"Verified existing archive: {args.output}", flush=True)
                return
        raise ValueError(f"Existing archive does not match the official checksum: {args.output}")
    parts = args.output.with_suffix(".parts-8m")
    parts.mkdir(parents=True, exist_ok=True)
    reuse_larger_ranges(args.output.with_suffix(".parts"), parts)
    positions = range(0, SIZE, CHUNK_SIZE)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_part, parts, start): start for start in positions}
        downloaded = {}
        for count, future in enumerate(as_completed(futures), 1):
            downloaded[futures[future]] = future.result()
            if count % 32 == 0 or count == len(positions):
                print(f"Downloaded {count}/{len(positions)} ranges", flush=True)
    temporary = args.output.with_suffix(".tmp")
    digest = sha256()
    with temporary.open("wb") as output:
        for start in positions:
            with downloaded[start].open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                    output.write(block)
    if digest.hexdigest() != SHA256:
        temporary.unlink()
        raise ValueError("Downloaded archive does not match the official checksum")
    temporary.replace(args.output)
    print(f"Verified official SHA-256 and saved {args.output}", flush=True)


def sha256_file(stream):
    digest = sha256()
    while block := stream.read(1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from src.dataset import write_json


def main():
    parser = argparse.ArgumentParser(description="Prepare official MELD audio and train a fresh frozen baseline.")
    parser.add_argument("--run-name", default="full_rerun", help="New run directory under results and checkpoints")
    parser.add_argument("--await-archive", action="store_true",
                        help="Wait for the separate, verified download started by the launcher")
    args = parser.parse_args()
    if not args.run_name or not all(char.isalnum() or char in "-_" for char in args.run_name):
        parser.error("--run-name must contain letters, numbers, underscores or hyphens")
    results = Path("results") / args.run_name
    checkpoint = Path("checkpoints") / args.run_name / "audio_head.pt"
    if results.exists() or checkpoint.exists():
        parser.error(f"Run {args.run_name!r} already exists. Choose a new --run-name.")
    results.mkdir(parents=True)
    state = results / "status.json"
    archive = Path("data/downloads/MELD.Raw.tar.gz")
    environment = dict(os.environ, HF_HUB_OFFLINE="1")
    stages = [
        ("download", "src.audio.download_meld"),
        ("extract", "src.audio.extract_meld"),
        ("preprocess", "src.audio.preprocessing", "--source", "data/raw", "--output", "data/full",
         "--splits", "train", "dev", "test", "--full", "--workers", "6", "--reuse-existing"),
        ("audit", "src.audio.audit_meld"),
        ("train_and_evaluate", "src.train", "--data", "data/full", "--audited",
         "--results", str(results), "--checkpoint", str(checkpoint),
         "--epochs", "15", "--batch-size", "128", "--cache-frozen-features",
         "--feature-batch-size", "8", "--max-seconds", "20", "--seed", "42",
         "--no-encoder-attention-mask", "--test"),
    ]
    for stage, module, *arguments in stages:
        write_json(state, {"stage": stage, "state": "running"})
        print(f"Starting {stage}", flush=True)
        if stage == "download" and args.await_archive:
            while not archive.exists():
                pid = Path("results/full/download.pid").read_text().strip()
                command = (
                    f"if (Get-Process -Id {int(pid)} -ErrorAction SilentlyContinue) "
                    "{ exit 0 } else { exit 1 }"
                )
                if subprocess.run(["powershell.exe", "-NoProfile", "-Command", command]).returncode:
                    if not archive.exists():
                        print("The separate downloader exited. Resuming from saved ranges.", flush=True)
                        break
                sleep(15)
            if archive.exists():
                continue
        result = subprocess.run([sys.executable, "-u", "-m", module, *arguments], env=environment)
        if result.returncode:
            write_json(state, {"stage": stage, "state": "failed", "exit_code": result.returncode})
            raise SystemExit(result.returncode)
    write_json(state, {"stage": "complete", "state": "succeeded"})


if __name__ == "__main__":
    main()

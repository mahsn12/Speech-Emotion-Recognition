# MELD speech emotion recognition

The MELD audio branch includes the original frozen Wav2Vec2 baseline, class-imbalance and architecture experiments, and a fine-tuned checkpoint for multimodal fusion. See the [audio report](docs/AUDIO_REPORT.md) for results and the [fusion handoff](docs/AUDIO_HANDOFF.md) for the integration contract.

## Run the pilot on Windows

From the project directory in PowerShell, using the existing local environment and data:

```powershell
.\.venv\Scripts\python.exe -m src.train --epochs 2 --batch-size 4
```

The pilot uses 28 train clips and 14 dev clips. It checks the manifest against the official CSV, verifies WAV format and length, and checks for a seven-score output per clip on the GPU. Its 15-second cap covers every pilot clip in full. Reruns default to `results/pilot_rerun` and `checkpoints/pilot_rerun`. Choose fresh output paths for each run. The trainer rejects existing metrics and checkpoint files.

| Path | Contents |
| --- | --- |
| `src/audio/` | Pilot download, FFmpeg preprocessing, Wav2Vec2 encoder and emotion head |
| `src/dataset.py` | Shared MELD annotation parsing and label IDs |
| `src/train.py` | CUDA training and dev evaluation |
| `data/annotations/` | Official MELD CSVs |
| `data/raw_pilot/` | Selected audio and source records, organized by MELD split |
| `data/pilot/` | Validated mono 16 kHz PCM WAVs, manifests, and preparation reports |
| `results/pilot/metrics.json` | Per-epoch loss, accuracy, macro F1, and confusion matrices |
| `checkpoints/pilot/audio_head.pt` | Head checkpoint selected by dev macro F1 |

## Recreate the environment and pilot

Create a virtual environment with standard 64-bit CPython 3.12. The CUDA 12.8 PyTorch wheel includes the CUDA runtime. The environment uses the existing NVIDIA driver. FFmpeg comes from the `imageio-ffmpeg` package.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.audio.fetch_pilot
.\.venv\Scripts\python.exe -m src.audio.preprocessing --source data/raw_pilot
.\.venv\Scripts\python.exe -m src.train
```

The pilot streams separate train and validation FLAC archives and stops when it has enough clips. It matches each clip to the official split CSV by dialogue ID and utterance ID and checks that the audio duration agrees with the annotated timestamps within 0.25 seconds. With local copies of the original videos, point `preprocessing --source` at a directory containing `train/` and `dev/` instead. FFmpeg decodes the audio stream to PCM16 in either case. [Official MELD repository](https://github.com/declare-lab/MELD) · [Split-specific audio archives](https://huggingface.co/datasets/zrr1999/MELD_Text_Audio/tree/main/archive)

## Reproduce the original audio baseline

The full pipeline downloads and verifies the authors' raw archive, extracts clips against the official CSVs, converts audio to mono 16 kHz WAV, and audits exact PCM duplicates across the three splits. The original conversion manifests and the audited manifests are saved separately under `data/full`. Exact copies shared by training and evaluation are excluded from training. The audit also records silent clips, duration discrepancies, and label conflicts for inspection. [Official MELD archive](https://huggingface.co/datasets/declare-lab/MELD/tree/main)

Use the audited WAVs already in the workspace:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --data data/full --audited --epochs 15 --seed 42 --batch-size 128 --cache-frozen-features --feature-batch-size 8 --max-seconds 20 --no-encoder-attention-mask --results results/full_rerun --checkpoint checkpoints/full_rerun/audio_head.pt --test
```

For an end-to-end rerun from the official archive, use `python -m src.full_baseline --run-name full_rerun` in the project environment. It runs the same recipe and writes progress to that run's `status.json`.

The baseline entry point pins the pretrained revision, final-layer features, frame-masked mean pooling, a linear head with 0.1 dropout, and an AdamW learning rate of 0.001. The original encoder runs without a sample-level attention mask, while pooling still excludes padded frames. It uses unweighted cross-entropy and selects epoch by dev macro F1. The original run is archived under `results/full` and `checkpoints/full`.

For the class-weighted comparison, use `--balance-classes` and its own output paths:

```powershell
.\.venv\Scripts\python.exe -m src.train --data data/full --audited --cache-frozen-features --feature-batch-size 8 --batch-size 128 --epochs 15 --seed 42 --max-seconds 20 --no-encoder-attention-mask --balance-classes --results results/balanced_rerun --checkpoint checkpoints/balanced_rerun/audio_head.pt
```

## Evaluation and fusion

- Run `python -m src.audio.bonus_experiments` to select the frozen variant, ensemble weights, and calibration on dev. Use `--test` for the final dev-selected recipe. The earlier bonus results are archived in `results/bonus_experiments` and documented as exploratory.
- Run `python -m src.audio.check_handoff` to verify transcript alignment and audio padding against the saved Trial 3D checkpoint. See the [handoff guide](docs/AUDIO_HANDOFF.md) for transcript input and comparison instructions.
- The [EDA notebook](notebooks/audio_EDA.ipynb) uses pandas (local version 3.1.2) and a Jupyter kernel in addition to the training requirements.

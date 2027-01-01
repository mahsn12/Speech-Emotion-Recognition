import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn
from transformers import Wav2Vec2FeatureExtractor

from src.audio.audio_only import load_audio_checkpoint
from src.dataset import LABELS, SAMPLE_RATE, clip_key, write_json
from src.train import MeldAudio


def align_transcripts(examples, transcript_csv, split):
    """Join a split-scoped transcript CSV to audio in audited manifest order."""
    transcripts = {}
    with transcript_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Dialogue_ID", "Utterance_ID", "Utterance"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{transcript_csv} must have columns {sorted(required)}")
        for row in reader:
            key = split, int(row["Dialogue_ID"]), int(row["Utterance_ID"])
            if ("Split" in row and row["Split"].strip().lower() != split) or key in transcripts:
                raise ValueError(f"Wrong split or duplicate transcript key: {key}")
            transcripts[key] = row
    keys = {clip_key(example) for example in examples}
    if len(keys) != len(examples) or any(key[0] != split for key in keys):
        raise ValueError(f"Wrong split or duplicate audio key in {split} manifest")
    missing = sorted(keys - transcripts.keys())
    if missing:
        raise ValueError(f"{len(missing)} {split} clips have no transcript. First IDs: {missing[:5]}")
    aligned = []
    for example in examples:
        key = clip_key(example)
        row = transcripts[key]
        if "Emotion" in row and row["Emotion"].strip().lower() != example["emotion"]:
            raise ValueError(f"Audio and transcript emotion labels disagree for {key}")
        if not row["Utterance"].strip():
            raise ValueError(f"Empty transcript for {key}")
        aligned.append(row["Utterance"])
    return aligned, len(transcripts.keys() - keys)


@torch.inference_mode()
def check_attention_padding(features, frame_mask):
    if features.ndim != 3 or features.size(-1) != 768:
        raise ValueError(f"Expected audio embeddings with shape (B, T, 768), got {tuple(features.shape)}")
    if frame_mask.shape != features.shape[:2] or frame_mask.dtype != torch.bool:
        raise ValueError("Frame mask must be boolean and match the audio batch and frame dimensions")
    if (~frame_mask).sum().item() == 0 or not frame_mask.any(dim=1).all():
        raise ValueError("Smoke batch must have padding and at least one valid frame per clip")
    if not torch.isfinite(features).all():
        raise ValueError("Audio encoder returned non-finite frame embeddings")

    attention = nn.MultiheadAttention(768, 8, batch_first=True).to(features.device).eval()
    queries = torch.randn(features.size(0), 4, 768, device=features.device)
    ignored = ~frame_mask
    actual, weights = attention(
        queries, features, features, key_padding_mask=ignored, average_attn_weights=False,
    )
    changed = features.masked_fill(ignored.unsqueeze(-1), 25)
    changed_output, _ = attention(queries, changed, changed, key_padding_mask=ignored)
    torch.testing.assert_close(actual, changed_output)
    masked_weights = weights.masked_select(ignored[:, None, None, :])
    torch.testing.assert_close(masked_weights, torch.zeros_like(masked_weights), atol=0, rtol=0)
    return ignored.sum(dim=1).cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description="Verify transcript alignment and Trial 3D cross-attention padding.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--text-csv", type=Path, help="Split-scoped CSV; defaults to the official MELD transcript CSV")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/task3_2stage_unfreeze6_meanstd/audio_model.pt"))
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.manual_seed(42)
    device = torch.device(args.device)
    text_path = args.text_csv or args.annotations / f"{args.split}_sent_emo.csv"
    model, config = load_audio_checkpoint(args.checkpoint, args.cache, device)
    dataset = MeldAudio(args.data, args.annotations, args.split,
                        int(config["max_seconds"] * SAMPLE_RATE), audited=True)
    transcripts, text_only = align_transcripts(dataset.examples, text_path, args.split)
    ordered = sorted(range(len(dataset)), key=lambda index: dataset.examples[index]["frames"])
    if len(ordered) < 4:
        raise ValueError("Need at least four aligned examples to sample different lengths")
    indices = [ordered[len(ordered) * numerator // 4] for numerator in (1, 2, 3)]
    samples = [dataset[index][0] for index in indices]
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(config["model"], cache_dir=args.cache)
    batch = extractor(samples, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
    with torch.inference_mode():
        features, mask = model.encoder(
            batch.input_values.to(device), torch.tensor([len(sample) for sample in samples], device=device),
        )
        padded = check_attention_padding(features, mask)
    report = {
        "split": args.split,
        "transcript_csv": str(text_path),
        "checkpoint": str(args.checkpoint),
        "aligned_clips": len(transcripts),
        "text_only_rows": text_only,
        "sample_clip_keys": [clip_key(dataset.examples[index]) for index in indices],
        "audio_shape": list(features.shape),
        "frame_mask_shape": list(mask.shape),
        "padded_frames_per_clip": padded,
        "labels": LABELS,
        "device": str(device),
        "attention_check": "passed",
        "text_queries": "synthetic tensors for the attention contract check",
    }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

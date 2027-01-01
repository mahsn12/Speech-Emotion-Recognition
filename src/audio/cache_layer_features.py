import argparse
from pathlib import Path
from time import perf_counter

import torch
from transformers import Wav2Vec2FeatureExtractor

from src.audio.audio_encoder import AudioEncoder
from src.dataset import LABELS, SAMPLE_RATE
from src.train import MODEL_ID, MeldAudio


def make_dynamic_batches(dataset, max_batch_samples):
    """Sort clips by frame count and pack batches capped by total padded audio samples."""
    ordered = sorted(range(len(dataset)), key=lambda i: dataset.examples[i]["frames"])
    batches = []
    current = []
    for idx in ordered:
        length = min(dataset.examples[idx]["frames"], int(dataset.max_samples))
        max_len = length  # sorted ascending, so current item is longest so far
        if current and max_len * (len(current) + 1) > max_batch_samples:
            batches.append(current)
            current = [idx]
        else:
            current.append(idx)
        # Hard cap at 32 clips per batch to avoid oversized attention tensors on very short clips
        if len(current) >= 32:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def extract_split(encoder, dataset, extractor, device, split, max_batch_samples, use_bf16):
    batches = make_dynamic_batches(dataset, max_batch_samples)
    n = len(dataset)
    num_layers = encoder.backbone.config.num_hidden_layers + 1  # CNN projection + 12 Transformer layers
    hidden = encoder.hidden_size

    means = torch.empty((n, num_layers, hidden), dtype=torch.float16)
    stds = torch.empty((n, num_layers, hidden), dtype=torch.float16)
    labels_out = torch.empty(n, dtype=torch.long)
    source_ids = [None] * n

    t0 = perf_counter()
    done = 0
    print(f"{split}: {n} clips in {len(batches)} dynamic batches (bf16={use_bf16})", flush=True)

    with torch.no_grad():
        for b_idx, indices in enumerate(batches, 1):
            wavs = []
            lbls = []
            for idx in indices:
                w, lbl = dataset[idx]
                wavs.append(w)
                lbls.append(lbl)
                source_ids[idx] = dataset.examples[idx]["source_id"]
            lengths = torch.tensor([len(w) for w in wavs], device=device)
            encoded = extractor(wavs, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
            x = encoded.input_values.to(device, non_blocking=True)

            sample_pos = torch.arange(x.size(1), device=device)
            sample_mask = (sample_pos.unsqueeze(0) < lengths.unsqueeze(1)).long()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = encoder.backbone(x, attention_mask=sample_mask, output_hidden_states=True)
            # Stack (L, B, T, D) -> float32 for accurate mean/std
            h_stack = torch.stack(outputs.hidden_states, dim=1).float()  # (B, L, T, D)
            frame_mask = encoder.backbone._get_feature_vector_attention_mask(h_stack.size(2), sample_mask)

            mask_exp = frame_mask.unsqueeze(1).unsqueeze(-1)  # (B, 1, T, 1)
            counts = mask_exp.sum(dim=2).clamp_min(1.0)       # (B, 1, 1)
            masked_h = h_stack.masked_fill(~mask_exp, 0.0)
            b_mean = masked_h.sum(dim=2) / counts             # (B, L, D)

            diff_sq = (h_stack - b_mean.unsqueeze(2)).pow(2).masked_fill(~mask_exp, 0.0)
            b_var = diff_sq.sum(dim=2) / counts
            b_std = torch.sqrt(b_var.clamp_min(1e-8))

            if not (torch.isfinite(b_mean).all() and torch.isfinite(b_std).all()):
                raise RuntimeError(f"Non-finite features in {split} batch {b_idx}")

            b_mean_cpu = b_mean.half().cpu()
            b_std_cpu = b_std.half().cpu()
            idx_t = torch.tensor(indices, dtype=torch.long)
            means[idx_t] = b_mean_cpu
            stds[idx_t] = b_std_cpu
            labels_out[idx_t] = torch.tensor(lbls, dtype=torch.long)

            done += len(indices)
            if b_idx % 100 == 0 or b_idx == len(batches):
                print(f"{split}: {done}/{n} ({perf_counter() - t0:.1f}s)", flush=True)

    return {"mean": means, "std": stds, "labels": labels_out, "source_ids": source_ids}


def main():
    parser = argparse.ArgumentParser(description="Cache masked mean+std pooled features for all 13 Wav2Vec2 layers.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    parser.add_argument("--output", type=Path, default=Path("data/features/wav2vec2_base_all13_meanstd_20s.pt"))
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--max-batch-seconds", type=float, default=48.0,
                        help="Max total padded seconds per dynamic batch (keeps VRAM bounded)")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    use_bf16 = not args.no_bf16
    max_samples = int(args.max_seconds * SAMPLE_RATE)
    max_batch_samples = int(args.max_batch_seconds * SAMPLE_RATE)

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, cache_dir=args.cache)
    encoder = AudioEncoder(MODEL_ID, args.cache).to(device).eval()

    payload = {
        "model": MODEL_ID,
        "labels": LABELS,
        "max_seconds": args.max_seconds,
        "attention_mask": True,
        "num_layers": encoder.backbone.config.num_hidden_layers + 1,
        "bf16_extract": use_bf16,
        "splits": {},
    }

    for split in ("train", "dev", "test"):
        ds = MeldAudio(args.data, args.annotations, split, max_samples, audited=True)
        payload["splits"][split] = extract_split(encoder, ds, extractor, device, split, max_batch_samples, use_bf16)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(args.output)
    mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output} ({mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()

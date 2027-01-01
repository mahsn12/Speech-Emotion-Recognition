import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset
from transformers import Wav2Vec2FeatureExtractor

from src.audio.audio_only import AudioEmotionClassifier
from src.dataset import LABELS, SAMPLE_RATE
from src.train import MODEL_ID, MeldAudio


def extract_split(model, dataset, collate, batch_size, device, split, use_bf16):
    ordered = sorted(range(len(dataset)), key=lambda index: dataset.examples[index]["frames"])
    loader = DataLoader(
        Subset(dataset, ordered),
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=0,
    )
    features = []
    targets = []
    source_ids = []
    t0 = perf_counter()
    print(f"{split}: encoding {len(dataset)} clips (bf16={use_bf16}, batch_size={batch_size})", flush=True)
    with torch.no_grad():
        for index, (waveforms, lengths, labels, ids) in enumerate(loader, 1):
            waveforms = waveforms.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pooled = model.pooled_features(waveforms, lengths)
            pooled = pooled.float()
            if not torch.isfinite(pooled).all():
                raise RuntimeError(f"Non-finite features in {split} batch {index}")
            features.append(pooled.cpu())
            targets.append(labels)
            source_ids.extend(ids)
            if index % 100 == 0 or index == len(loader):
                done = min(index * batch_size, len(dataset))
                print(f"{split}: {done}/{len(dataset)} ({perf_counter() - t0:.1f}s)", flush=True)
    # Restore original manifest order for reproducibility
    inverse = [0] * len(ordered)
    for pos, orig_idx in enumerate(ordered):
        inverse[orig_idx] = pos
    order_t = torch.tensor(inverse, dtype=torch.long)
    feats = torch.cat(features)[order_t]
    targs = torch.cat(targets)[order_t]
    ids_restored = [source_ids[i] for i in inverse]
    return {"features": feats, "labels": targs, "source_ids": ids_restored}


def main():
    parser = argparse.ArgumentParser(description="Cache masked frozen Wav2Vec2 pooled features once to disk.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    parser.add_argument("--output", type=Path, default=Path("data/features/wav2vec2_base_masked_mean_20s.pt"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    use_bf16 = not args.no_bf16
    max_samples = int(args.max_seconds * SAMPLE_RATE)

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, cache_dir=args.cache)
    model = AudioEmotionClassifier(MODEL_ID, args.cache).to(device).eval()

    payload = {
        "model": MODEL_ID,
        "labels": LABELS,
        "max_seconds": args.max_seconds,
        "attention_mask": True,
        "pooling": "masked_mean",
        "bf16_extract": use_bf16,
        "splits": {},
    }

    for split in ("train", "dev", "test"):
        ds = MeldAudio(args.data, args.annotations, split, max_samples, audited=True)

        class WithIds(torch.utils.data.Dataset):
            def __init__(self, base):
                self.base = base
                self.examples = base.examples

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                wav, lbl = self.base[idx]
                return wav, lbl, self.base.examples[idx]["source_id"]

        def collate(examples):
            waveforms, labels, ids = zip(*examples)
            batch = extractor(list(waveforms), sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
            return batch.input_values, torch.tensor([len(w) for w in waveforms]), torch.tensor(labels), list(ids)

        payload["splits"][split] = extract_split(model, WithIds(ds), collate, args.batch_size, device, split, use_bf16)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(args.output)
    mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output} ({mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()

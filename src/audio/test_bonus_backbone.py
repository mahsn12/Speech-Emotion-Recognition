import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from src.audio.sweep_class_weights import compute_class_weights
from src.dataset import LABELS, SAMPLE_RATE, write_json
from src.train import MeldAudio


def make_dynamic_batches(dataset, max_batch_samples):
    ordered = sorted(range(len(dataset)), key=lambda i: dataset.examples[i]["frames"])
    batches, current = [], []
    for idx in ordered:
        length = min(dataset.examples[idx]["frames"], int(dataset.max_samples))
        if current and (length * (len(current) + 1) > max_batch_samples or len(current) >= 32):
            batches.append(current)
            current = [idx]
        else:
            current.append(idx)
    if current:
        batches.append(current)
    return batches


def extract_all_layers(model_id, cache_dir, data_dir, ann_dir, out_path, max_seconds=20.0, max_batch_seconds=48.0):
    device = torch.device("cuda")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id, cache_dir=cache_dir)
    backbone = AutoModel.from_pretrained(model_id, cache_dir=cache_dir).to(device).eval()
    backbone.requires_grad_(False)
    num_layers = backbone.config.num_hidden_layers + 1
    hidden = backbone.config.hidden_size
    max_samples = int(max_seconds * SAMPLE_RATE)
    max_batch_samples = int(max_batch_seconds * SAMPLE_RATE)

    payload = {"model": model_id, "labels": LABELS, "num_layers": num_layers, "splits": {}}
    for split in ("train", "dev", "test"):
        ds = MeldAudio(data_dir, ann_dir, split, max_samples, audited=True)
        batches = make_dynamic_batches(ds, max_batch_samples)
        n = len(ds)
        means = torch.empty((n, num_layers, hidden), dtype=torch.float16)
        stds = torch.empty((n, num_layers, hidden), dtype=torch.float16)
        labels_out = torch.empty(n, dtype=torch.long)
        sids = [None] * n
        t0 = perf_counter()
        done = 0
        print(f"{model_id} | {split}: {n} clips in {len(batches)} batches", flush=True)
        with torch.no_grad():
            for b_idx, indices in enumerate(batches, 1):
                wavs, lbls = [], []
                for idx in indices:
                    w, lbl = ds[idx]
                    wavs.append(w)
                    lbls.append(lbl)
                    sids[idx] = ds.examples[idx]["source_id"]
                lengths = torch.tensor([len(w) for w in wavs], device=device)
                enc = fe(wavs, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
                x = enc.input_values.to(device, non_blocking=True)
                pos = torch.arange(x.size(1), device=device)
                smask = (pos.unsqueeze(0) < lengths.unsqueeze(1)).long()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(x, attention_mask=smask, output_hidden_states=True)
                h_stack = torch.stack(out.hidden_states, dim=1).float()
                fmask = backbone._get_feature_vector_attention_mask(h_stack.size(2), smask)
                mexp = fmask.unsqueeze(1).unsqueeze(-1)
                cnt = mexp.sum(dim=2).clamp_min(1.0)
                bm = h_stack.masked_fill(~mexp, 0.0).sum(dim=2) / cnt
                bv = (h_stack - bm.unsqueeze(2)).pow(2).masked_fill(~mexp, 0.0).sum(dim=2) / cnt
                bs = torch.sqrt(bv.clamp_min(1e-8))
                idx_t = torch.tensor(indices, dtype=torch.long)
                means[idx_t] = bm.half().cpu()
                stds[idx_t] = bs.half().cpu()
                labels_out[idx_t] = torch.tensor(lbls, dtype=torch.long)
                done += len(indices)
                if b_idx % 200 == 0 or b_idx == len(batches):
                    print(f"  {split}: {done}/{n} ({perf_counter() - t0:.1f}s)", flush=True)
        payload["splits"][split] = {"mean": means, "std": stds, "labels": labels_out, "source_ids": sids}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return payload


class MixMLP(nn.Module):
    def __init__(self, num_layers, dim, hidden=256, dropout=0.3, num_classes=7):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(num_layers))
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        in_dim = dim * 2
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(dropout),
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes),
        )

    def forward(self, xm, xs):
        w = F.softmax(self.w, dim=0)
        m = sum(w[i] * self.norms[i](xm[:, i]) for i in range(xm.size(1)))
        s = sum(w[i] * xs[:, i] for i in range(xs.size(1)))
        return self.head(torch.cat([m, s], dim=-1))


def eval_logits(logits, y_np):
    preds = logits.argmax(axis=1)
    _, _, f1, sup = precision_recall_fscore_support(y_np, preds, labels=list(range(len(LABELS))), zero_division=0)
    mf1 = float(f1.mean())
    wf1 = float((f1 * sup).sum() / max(int(sup.sum()), 1))
    return {
        "accuracy": float(accuracy_score(y_np, preds)),
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "balanced_score": 0.5 * (mf1 + wf1),
        "per_emotion_f1": {lbl: float(f1[i]) for i, lbl in enumerate(LABELS)},
    }


def train_probe(payload, device, seeds=(42, 123, 2026), epochs=40, batch_size=128):
    splits = {
        s: (
            payload["splits"][s]["mean"].to(device=device, dtype=torch.float32),
            payload["splits"][s]["std"].to(device=device, dtype=torch.float32),
            payload["splits"][s]["labels"].to(device=device),
        )
        for s in ("train", "dev", "test")
    }
    counts = np.bincount(payload["splits"]["train"]["labels"].numpy(), minlength=len(LABELS))
    w = torch.tensor(compute_class_weights(counts, "inv_freq_sqrt"), device=device)

    def loss_fn(logits, y):
        ce = F.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce)
        return (w[y] * ((1.0 - pt) ** 2.0) * ce).mean()

    xm_tr, xs_tr, y_tr = splits["train"]
    xm_dv, xs_dv, y_dv = splits["dev"]
    xm_te, xs_te, y_te = splits["test"]
    y_dv_np, y_te_np = y_dv.cpu().numpy(), y_te.cpu().numpy()
    num_layers, dim = xm_tr.size(1), xm_tr.size(2)

    runs = []
    lw_sum = np.zeros(num_layers)
    for seed in seeds:
        torch.manual_seed(seed)
        model = MixMLP(num_layers, dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        gen = torch.Generator(device=device).manual_seed(seed)
        best_mf1, best_state, best_w = -1.0, None, None
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(y_tr.size(0), generator=gen, device=device)
            for i in range(0, y_tr.size(0), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xm_tr[idx], xs_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                dl = model(xm_dv, xs_dv).cpu().numpy()
            m = eval_logits(dl, y_dv_np)
            if m["macro_f1"] > best_mf1:
                best_mf1 = m["macro_f1"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_w = F.softmax(model.w.detach(), dim=0).cpu().numpy()
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            dv_m = eval_logits(model(xm_dv, xs_dv).cpu().numpy(), y_dv_np)
            te_m = eval_logits(model(xm_te, xs_te).cpu().numpy(), y_te_np)
        runs.append({"dev": dv_m, "test": te_m})
        lw_sum += best_w

    avg = lambda sp, k: float(np.mean([r[sp][k] for r in runs]))
    return {
        "model": payload["model"],
        "dev_macro_f1": avg("dev", "macro_f1"),
        "dev_weighted_f1": avg("dev", "weighted_f1"),
        "test_acc": avg("test", "accuracy"),
        "test_macro_f1": avg("test", "macro_f1"),
        "test_weighted_f1": avg("test", "weighted_f1"),
        "test_balanced": avg("test", "balanced_score"),
        "test_per_emotion_f1": {e: float(np.mean([r["test"]["per_emotion_f1"][e] for r in runs])) for e in LABELS},
        "learned_layer_weights": (lw_sum / len(seeds)).round(4).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-name", required=True)
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    args = parser.parse_args()

    feat_path = Path(f"data/features/{args.out_name}_all_meanstd_20s.pt")
    if feat_path.exists():
        payload = torch.load(feat_path, map_location="cpu", weights_only=True)
    else:
        payload = extract_all_layers(args.model, args.cache, Path("data/full"), Path("data/annotations"), feat_path)

    res = train_probe(payload, torch.device("cuda"))
    print(f"\n=== BONUS BACKBONE: {args.model} (W-All + meanstd + MLP, focal_g2.0_sqrt, 3-seed mean) ===")
    print(f"  DEV : macro_F1={res['dev_macro_f1']:.4f} | weighted_F1={res['dev_weighted_f1']:.4f}")
    print(f"  TEST: acc={res['test_acc']:.4f} | macro_F1={res['test_macro_f1']:.4f} | weighted_F1={res['test_weighted_f1']:.4f} | balanced={res['test_balanced']:.4f}")
    print(f"  F1  : { {k: round(v, 3) for k, v in res['test_per_emotion_f1'].items()} }")
    print(f"  Layer weights: {res['learned_layer_weights']}")

    out_path = Path(f"results/bonus_experiments/{args.out_name}.json")
    write_json(out_path, res)


if __name__ == "__main__":
    main()

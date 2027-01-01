import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from time import perf_counter
import wave

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

from src.audio.audio_only import AudioEmotionClassifier
from src.audio.sweep_class_weights import compute_class_weights
from src.dataset import LABELS, LABEL_IDS, SAMPLE_RATE, read_annotations, write_json

MODEL_ID = "facebook/wav2vec2-base"


class MeldFineTuneDataset:
    def __init__(self, directory, annotation_dir, split, max_samples, drop_conflicting_ids=None):
        self.directory = directory
        self.split = split
        self.max_samples = max_samples
        items = json.loads((directory / f"{split}_audited.json").read_text(encoding="utf-8"))
        annotations = read_annotations(annotation_dir, split)
        filtered = []
        for item in items:
            key = item["source_id"]
            if key not in annotations:
                raise ValueError(f"Annotation missing for {split}/{key}")
            if drop_conflicting_ids and split == "train" and key in drop_conflicting_ids:
                continue
            filtered.append(item)
        self.examples = filtered

    def __len__(self):
        return len(self.examples)

    def load_waveform(self, idx, rng=None, noise_std=0.0):
        item = self.examples[idx]
        with wave.open(str(self.directory / item["wav"]), "rb") as audio:
            n_frames = audio.getnframes()
            if n_frames > self.max_samples:
                if rng is not None:
                    start = rng.randint(0, n_frames - self.max_samples)
                    audio.setpos(start)
                read_n = self.max_samples
            else:
                read_n = n_frames
            waveform = np.frombuffer(audio.readframes(read_n), dtype="<i2").astype(np.float32) / 32768.0
        if noise_std > 0.0 and rng is not None and rng.random() < 0.5:
            # Light additive Gaussian noise scaled relative to clip RMS
            rms = float(np.sqrt(np.mean(waveform * waveform)))
            scale = max(rms, 1e-3) * noise_std
            waveform = waveform + np.random.normal(0.0, scale, size=waveform.shape).astype(np.float32)
        return waveform, item["label"]


def load_conflicting_train_ids(data_dir):
    audit = json.loads((data_dir / "audio_audit.json").read_text(encoding="utf-8"))
    ids = set()
    for g in audit["duplicate_groups"]:
        if g["conflicting_labels"]:
            for c in g["clips"]:
                if c["split"] == "train":
                    ids.add(c["source_id"])
    return ids


def make_bucketed_batches(dataset, max_batch_samples, max_batch_size, rng=None):
    """Group similar-length clips to minimize padding & GroupNorm shift, then shuffle batch order."""
    if rng is not None:
        # Add small length jitter so clips pair with different neighbors each epoch
        keys = [min(ex["frames"], dataset.max_samples) * rng.uniform(0.92, 1.08) for ex in dataset.examples]
    else:
        keys = [min(ex["frames"], dataset.max_samples) for ex in dataset.examples]
    ordered = sorted(range(len(dataset)), key=lambda i: keys[i])

    batches = []
    current = []
    cur_max = 0
    for idx in ordered:
        length = min(dataset.examples[idx]["frames"], dataset.max_samples)
        next_max = max(cur_max, length)
        if current and (next_max * (len(current) + 1) > max_batch_samples or len(current) >= max_batch_size):
            batches.append(current)
            current = [idx]
            cur_max = length
        else:
            current.append(idx)
            cur_max = next_max
    if current:
        batches.append(current)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def make_loss_fn(name, counts, device, label_smoothing=0.0):
    if name == "focal_g2.0_sqrt":
        w = torch.tensor(compute_class_weights(counts, "inv_freq_sqrt"), device=device)
        def fn(logits, y):
            ce = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
            pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
            return (w[y] * ((1.0 - pt) ** 2.0) * ce).mean()
        return fn
    if name == "inv_freq_pow0.75":
        w = torch.tensor(compute_class_weights(counts, "inv_freq_pow0.75"), device=device)
        return lambda logits, y: F.cross_entropy(logits, y, weight=w, label_smoothing=label_smoothing)
    if name == "inv_freq_sqrt":
        w = torch.tensor(compute_class_weights(counts, "inv_freq_sqrt"), device=device)
        return lambda logits, y: F.cross_entropy(logits, y, weight=w, label_smoothing=label_smoothing)
    if name == "none":
        return lambda logits, y: F.cross_entropy(logits, y, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss: {name}")


def compute_metrics(targets, predictions, loss_val):
    label_ids = list(LABEL_IDS.values())
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=label_ids, zero_division=0,
    )
    total = int(support.sum())
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * support).sum() / max(total, 1))
    return {
        "loss": float(loss_val),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_score": 0.5 * (macro_f1 + weighted_f1),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=label_ids).tolist(),
        "per_emotion": {
            emotion: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, emotion in enumerate(LABELS)
        },
    }


def run_eval(model, dataset, extractor, device, max_batch_samples, max_batch_size, use_bf16):
    model.eval()
    batches = make_bucketed_batches(dataset, max_batch_samples, max_batch_size, rng=None)
    loss_sum = 0.0
    n_total = 0
    targets = []
    predictions = []
    with torch.no_grad():
        for indices in batches:
            loaded = [dataset.load_waveform(i) for i in indices]
            wavs, lbls = zip(*loaded)
            encoded = extractor(list(wavs), sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
            x = encoded.input_values.to(device, non_blocking=True)
            lengths = torch.tensor([len(w) for w in wavs], device=device)
            y = torch.tensor(lbls, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x, lengths)
            loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
            n_total += y.numel()
            targets.extend(y.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return compute_metrics(targets, predictions, loss_sum / max(n_total, 1))


def save_plots(results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = [e["epoch"] for e in results["epochs"]]

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(epochs, [e["train"]["loss"] for e in results["epochs"]], marker="o", label="Train loss")
    axes[0].plot(epochs, [e["dev"]["loss"] for e in results["epochs"]], marker="s", label="Dev CE loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Dev Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [e["dev"]["macro_f1"] for e in results["epochs"]], marker="o", label="Dev Macro F1", color="#2563eb")
    axes[1].plot(epochs, [e["dev"]["weighted_f1"] for e in results["epochs"]], marker="s", label="Dev Weighted F1", color="#10b981")
    axes[1].plot(epochs, [e["dev"]["accuracy"] for e in results["epochs"]], marker="^", linestyle="--", label="Dev Acc", color="#f59e0b")
    axes[1].axvline(results["best_epoch"], color="#ef4444", linestyle=":", linewidth=1.3, label=f"Best ep {results['best_epoch']}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Dev Metrics Across Epochs")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Normalized test confusion matrix
    if "test" in results:
        cm = np.array(results["test"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=max(0.5, float(cm_norm.max())))
        ax.set_xticks(np.arange(len(LABELS)))
        ax.set_yticks(np.arange(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=25)
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicted Emotion")
        ax.set_ylabel("True Emotion")
        t = results["test"]
        ax.set_title(f"Test Confusion Matrix (Row-Normalized)\nAcc={t['accuracy']:.3f} | Macro F1={t['macro_f1']:.3f} | Weighted F1={t['weighted_f1']:.3f}")
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({int(cm[i, j])})",
                        ha="center", va="center", fontsize=7.5,
                        color="white" if cm_norm[i, j] > 0.35 else "black")
        fig.colorbar(im, ax=ax, label="Recall per row")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Task 3: Fine-tune Wav2Vec2 Base audio emotion classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/full"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--unfreeze-layers", type=int, default=6)
    parser.add_argument("--warmup-frozen-epochs", type=int, default=0,
                        help="Stage-1 epochs to train only layer_mix/pool/head before unfreezing the backbone")
    parser.add_argument("--stage2-head-lr", type=float, default=None,
                        help="Optional lower head LR during Stage 2 (defaults to head-lr)")
    parser.add_argument("--pooling", choices=("mean", "meanstd", "attentive_stats"), default="meanstd")
    parser.add_argument("--head-type", choices=("linear", "mlp"), default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--loss", choices=("focal_g2.0_sqrt", "inv_freq_pow0.75", "inv_freq_sqrt", "none"),
                        default="focal_g2.0_sqrt")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=16.0)
    parser.add_argument("--max-batch-seconds", type=float, default=32.0)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--select-by", choices=("macro_f1", "balanced_score", "weighted_f1"), default="macro_f1")
    parser.add_argument("--drop-conflicting-duplicates", action="store_true")
    parser.add_argument("--no-weighted-layers", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    use_bf16 = not args.no_bf16
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    drop_ids = load_conflicting_train_ids(args.data) if args.drop_conflicting_duplicates else None
    max_samples = int(args.max_seconds * SAMPLE_RATE)
    max_batch_samples = int(args.max_batch_seconds * SAMPLE_RATE)
    # Eval can use larger batches since no activations are retained for backward
    eval_batch_samples = int(args.max_batch_seconds * 2.0 * SAMPLE_RATE)

    datasets = {
        s: MeldFineTuneDataset(args.data, args.annotations, s, max_samples, drop_conflicting_ids=drop_ids)
        for s in ("train", "dev", "test")
    }
    if drop_ids:
        print(f"Dropped {len(drop_ids)} conflicting-label duplicate clips from train -> {len(datasets['train'])} clips", flush=True)

    counts = np.array([
        sum(1 for ex in datasets["train"].examples if ex["emotion"] == emo)
        for emo in LABELS
    ], dtype=np.float64)
    loss_fn = make_loss_fn(args.loss, counts, device, label_smoothing=args.label_smoothing)

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, cache_dir=args.cache)
    use_weighted = not args.no_weighted_layers
    initial_unfreeze = 0 if args.warmup_frozen_epochs > 0 else args.unfreeze_layers
    model = AudioEmotionClassifier(
        MODEL_ID,
        args.cache,
        use_weighted_layers=use_weighted,
        pooling=args.pooling,
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        unfreeze_layers=initial_unfreeze,
    ).to(device)

    est_batches = len(make_bucketed_batches(datasets["train"], max_batch_samples, args.max_batch_size, rng=None))
    steps_per_epoch = math.ceil(est_batches / args.grad_accum)

    def build_optimizer_and_scheduler(stage_epochs, stage_head_lr):
        b_params = [p for p in model.encoder.backbone.parameters() if p.requires_grad]
        h_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.backbone.")]
        groups = [{"params": h_params, "lr": stage_head_lr, "weight_decay": args.weight_decay}]
        if b_params:
            groups.insert(0, {"params": b_params, "lr": args.backbone_lr, "weight_decay": 0.01})
        opt = torch.optim.AdamW(groups)
        total_s = steps_per_epoch * max(stage_epochs, 1)
        warm_s = int(total_s * args.warmup_ratio)

        def lr_fn(step):
            if step < warm_s:
                return float(step + 1) / max(warm_s, 1)
            prog = float(step - warm_s) / max(total_s - warm_s, 1)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_fn), sum(p.numel() for p in b_params), sum(p.numel() for p in h_params)

    stage1_epochs = args.warmup_frozen_epochs if args.warmup_frozen_epochs > 0 else args.epochs
    optimizer, scheduler, n_backbone, n_head = build_optimizer_and_scheduler(stage1_epochs, args.head_lr)
    print(f"GPU: {torch.cuda.get_device_name(device)} | bf16={use_bf16} | unfreeze={args.unfreeze_layers} "
          f"(frozen_warmup={args.warmup_frozen_epochs}) | pooling={args.pooling} | head={args.head_type} | loss={args.loss}", flush=True)
    print(f"Stage 1 trainable params: backbone={n_backbone:,} | head+mix+pool={n_head:,} | total={n_backbone + n_head:,}", flush=True)

    config_dict = {
        "model": MODEL_ID,
        "labels": LABELS,
        "unfreeze_layers": args.unfreeze_layers,
        "warmup_frozen_epochs": args.warmup_frozen_epochs,
        "stage2_head_lr": args.stage2_head_lr or args.head_lr,
        "use_weighted_layers": use_weighted,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "loss": args.loss,
        "label_smoothing": args.label_smoothing,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "grad_accum": args.grad_accum,
        "max_seconds": args.max_seconds,
        "max_batch_seconds": args.max_batch_seconds,
        "noise_std": args.noise_std,
        "drop_conflicting_duplicates": args.drop_conflicting_duplicates,
        "select_by": args.select_by,
        "seed": args.seed,
        "bf16": use_bf16,
        "trainable_backbone_params": n_backbone,
        "trainable_head_params": n_head,
    }
    results = {"config": config_dict, "epochs": [], "best_epoch": 0}

    best_score = -1.0
    no_improve = 0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        if args.warmup_frozen_epochs > 0 and args.unfreeze_layers > 0 and epoch == args.warmup_frozen_epochs + 1:
            model.encoder.unfreeze_top_layers(args.unfreeze_layers)
            s2_head_lr = args.stage2_head_lr if args.stage2_head_lr is not None else args.head_lr
            optimizer, scheduler, n_backbone, n_head = build_optimizer_and_scheduler(
                args.epochs - args.warmup_frozen_epochs, s2_head_lr,
            )
            no_improve = 0
            print(f"\n--- Stage 2 (epoch {epoch}): unfroze top {args.unfreeze_layers} Transformer layers "
                  f"(backbone_lr={args.backbone_lr}, head_lr={s2_head_lr}, trainable={n_backbone + n_head:,}) ---", flush=True)
        t0 = perf_counter()
        rng = random.Random(args.seed + epoch * 1000)
        batches = make_bucketed_batches(datasets["train"], max_batch_samples, args.max_batch_size, rng=rng)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        tr_loss_sum = 0.0
        tr_n = 0
        tr_targets = []
        tr_preds = []

        for b_idx, indices in enumerate(batches, 1):
            loaded = [datasets["train"].load_waveform(i, rng=rng, noise_std=args.noise_std) for i in indices]
            wavs, lbls = zip(*loaded)
            encoded = extractor(list(wavs), sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
            x = encoded.input_values.to(device, non_blocking=True)
            lengths = torch.tensor([len(w) for w in wavs], device=device)
            y = torch.tensor(lbls, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x, lengths)
                loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {b_idx}")

            (loss / args.grad_accum).backward()
            if b_idx % args.grad_accum == 0 or b_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            tr_loss_sum += loss.item() * y.numel()
            tr_n += y.numel()
            tr_targets.extend(y.cpu().tolist())
            tr_preds.extend(logits.detach().argmax(dim=1).cpu().tolist())

        tr_metrics = compute_metrics(tr_targets, tr_preds, tr_loss_sum / max(tr_n, 1))
        dv_metrics = run_eval(model, datasets["dev"], extractor, device, eval_batch_samples, 32, use_bf16)
        elapsed = perf_counter() - t0

        layer_w = model.encoder.layer_mix.normalized_weights().detach().cpu().tolist() if use_weighted else None
        results["epochs"].append({
            "epoch": epoch,
            "seconds": round(elapsed, 1),
            "train": tr_metrics,
            "dev": dv_metrics,
            "layer_weights": layer_w,
        })
        print(
            f"Ep {epoch:02d}/{args.epochs} ({elapsed:5.1f}s) | tr_loss={tr_metrics['loss']:.4f} tr_MF1={tr_metrics['macro_f1']:.4f} | "
            f"dv_acc={dv_metrics['accuracy']:.4f} dv_MF1={dv_metrics['macro_f1']:.4f} dv_WF1={dv_metrics['weighted_f1']:.4f} "
            f"dv_bal={dv_metrics['balanced_score']:.4f}",
            flush=True,
        )

        sel = dv_metrics[args.select_by]
        if sel > best_score:
            best_score = sel
            results["best_epoch"] = epoch
            no_improve = 0
            tmp = args.checkpoint.with_suffix(".pt.tmp")
            torch.save({
                "config": config_dict,
                "epoch": epoch,
                "dev_metrics": dv_metrics,
                "state_dict": model.state_dict(),
            }, tmp)
            tmp.replace(args.checkpoint)
            print(f"  -> Saved best checkpoint (ep {epoch}, {args.select_by}={best_score:.4f})", flush=True)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)", flush=True)
                break
        write_json(args.results / "metrics.json", results)

    # Final evaluation on test using the dev-selected checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = run_eval(model, datasets["test"], extractor, device, eval_batch_samples, 32, use_bf16)
    results["test"] = test_metrics
    write_json(args.results / "metrics.json", results)
    save_plots(results, args.results)

    print(
        f"\nTEST (best ep {ckpt['epoch']}) | acc={test_metrics['accuracy']:.4f} | "
        f"macro_F1={test_metrics['macro_f1']:.4f} | weighted_F1={test_metrics['weighted_f1']:.4f} | "
        f"balanced={test_metrics['balanced_score']:.4f}",
        flush=True,
    )
    print("Per-emotion test F1:", {k: round(v["f1"], 3) for k, v in test_metrics["per_emotion"].items()}, flush=True)
    print(f"Saved checkpoint: {args.checkpoint} | results: {args.results}", flush=True)


if __name__ == "__main__":
    main()

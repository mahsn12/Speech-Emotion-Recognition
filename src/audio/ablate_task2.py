import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
import torch.nn.functional as F

from src.audio.sweep_class_weights import compute_class_weights
from src.dataset import LABELS, write_json


def make_loss_fn(name, counts, device):
    if name == "focal_g2.0_sqrt":
        w = torch.tensor(compute_class_weights(counts, "inv_freq_sqrt"), device=device)
        def fn(logits, y):
            ce = F.cross_entropy(logits, y, reduction="none")
            pt = torch.exp(-ce)
            return (w[y] * ((1.0 - pt) ** 2.0) * ce).mean()
        return fn
    if name == "inv_freq_pow0.75":
        w = torch.tensor(compute_class_weights(counts, "inv_freq_pow0.75"), device=device)
        return lambda logits, y: F.cross_entropy(logits, y, weight=w)
    if name == "none":
        return lambda logits, y: F.cross_entropy(logits, y)
    raise ValueError(f"Unknown loss: {name}")


def eval_metrics(logits, y_np):
    preds = logits.argmax(dim=1).cpu().numpy()
    label_ids = list(range(len(LABELS)))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_np, preds, labels=label_ids, zero_division=0,
    )
    tot = int(sup.sum())
    mf1 = float(f1.mean())
    wf1 = float((f1 * sup).sum() / max(tot, 1))
    return {
        "accuracy": float(accuracy_score(y_np, preds)),
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "balanced_score": 0.5 * (mf1 + wf1),
        "neutral_recall": float(rec[0]),
        "per_emotion_f1": {lbl: float(f1[i]) for i, lbl in enumerate(LABELS)},
        "per_emotion_recall": {lbl: float(rec[i]) for i, lbl in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(y_np, preds, labels=label_ids).tolist(),
    }


class LayerHeadModel(nn.Module):
    def __init__(self, mode, pooling, head_type, num_layers=13, dim=768, hidden=256, dropout=0.3, num_classes=7):
        super().__init__()
        self.mode = mode
        self.pooling = pooling
        if mode == "weighted_all":
            self.layer_weights = nn.Parameter(torch.zeros(num_layers))
            self.layer_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        elif mode == "weighted_top6":
            self.layer_weights = nn.Parameter(torch.zeros(6))
            self.layer_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(6)])
        elif mode.startswith("layer_"):
            self.layer_idx = int(mode.split("_")[1])
        in_dim = dim * 2 if pooling == "meanstd" else dim

        if head_type == "linear":
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(in_dim, num_classes))
        elif head_type == "mlp256":
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        elif head_type == "mlp256_ln":
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def mix(self, mean_x, std_x):
        if self.mode.startswith("layer_"):
            m = mean_x[:, self.layer_idx]
            s = std_x[:, self.layer_idx]
        elif self.mode == "uniform_all":
            m = mean_x.mean(dim=1)
            s = std_x.mean(dim=1)
        elif self.mode == "weighted_all":
            w = F.softmax(self.layer_weights, dim=0)
            m = sum(w[i] * self.layer_norms[i](mean_x[:, i]) for i in range(mean_x.size(1)))
            s = sum(w[i] * std_x[:, i] for i in range(std_x.size(1)))
        elif self.mode == "weighted_top6":
            w = F.softmax(self.layer_weights, dim=0)
            m = sum(w[i] * self.layer_norms[i](mean_x[:, -6 + i]) for i in range(6))
            s = sum(w[i] * std_x[:, -6 + i] for i in range(6))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return torch.cat([m, s], dim=-1) if self.pooling == "meanstd" else m

    def forward(self, mean_x, std_x):
        return self.head(self.mix(mean_x, std_x))


def train_one(cfg, splits, counts, device, seed, epochs=40, batch_size=128):
    torch.manual_seed(seed)
    loss_fn = make_loss_fn(cfg["loss"], counts, device)
    model = LayerHeadModel(
        cfg["mode"], cfg["pooling"], cfg["head"],
        hidden=cfg.get("hidden", 256), dropout=cfg.get("dropout", 0.3),
    ).to(device)
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("wd", 1e-2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    xm_tr, xs_tr, y_tr = splits["train"]
    xm_dv, xs_dv, y_dv = splits["dev"]
    xm_te, xs_te, y_te = splits["test"]
    y_dv_np = y_dv.cpu().numpy()
    y_te_np = y_te.cpu().numpy()
    n_tr = y_tr.size(0)

    best_score = -1.0
    best_ep = 0
    best_state = None
    best_layer_w = None

    gen = torch.Generator(device=device).manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xm_tr[idx], xs_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            dv_logits = model(xm_dv, xs_dv)
        dv_m = eval_metrics(dv_logits, y_dv_np)
        # Select by balanced score (mean of macro & weighted F1) or macro_f1 depending on config
        sel = dv_m[cfg.get("select_by", "macro_f1")]
        if sel > best_score:
            best_score = sel
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if hasattr(model, "layer_weights"):
                best_layer_w = F.softmax(model.layer_weights.detach(), dim=0).cpu().tolist()

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        dv_out = eval_metrics(model(xm_dv, xs_dv), y_dv_np)
        te_out = eval_metrics(model(xm_te, xs_te), y_te_np)
    return {"best_epoch": best_ep, "dev": dv_out, "test": te_out, "layer_weights": best_layer_w}


def main():
    parser = argparse.ArgumentParser(description="Task 2 ablations on cached all-13-layer Wav2Vec2 features.")
    parser.add_argument("--features", type=Path, default=Path("data/features/wav2vec2_base_all13_meanstd_20s.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/task2_ablation"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    device = torch.device("cuda")
    payload = torch.load(args.features, map_location="cpu", weights_only=True)
    # Keep tensors directly on GPU (~550 MB total -> ultra fast, zero DataLoader overhead!)
    splits = {
        s: (
            payload["splits"][s]["mean"].to(device=device, dtype=torch.float32),
            payload["splits"][s]["std"].to(device=device, dtype=torch.float32),
            payload["splits"][s]["labels"].to(device=device),
        )
        for s in ("train", "dev", "test")
    }
    counts = np.bincount(payload["splits"]["train"]["labels"].numpy(), minlength=len(LABELS))
    num_layers = payload["num_layers"]
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Layer-wise probe (0..12) using mean pooling + linear head + focal_g2.0_sqrt
    print("=== 1. Layer-wise Probe (mean, linear, focal_g2.0_sqrt, 3 seeds) ===")
    layer_probe = []
    for li in range(num_layers):
        cfg = {"name": f"layer_{li}", "mode": f"layer_{li}", "pooling": "mean", "head": "linear",
               "loss": "focal_g2.0_sqrt", "lr": 1e-3, "wd": 1e-2}
        runs = [train_one(cfg, splits, counts, device, s, epochs=args.epochs) for s in args.seeds]
        row = {
            "layer": li,
            "dev_macro_f1": float(np.mean([r["dev"]["macro_f1"] for r in runs])),
            "dev_weighted_f1": float(np.mean([r["dev"]["weighted_f1"] for r in runs])),
            "test_acc": float(np.mean([r["test"]["accuracy"] for r in runs])),
            "test_macro_f1": float(np.mean([r["test"]["macro_f1"] for r in runs])),
            "test_weighted_f1": float(np.mean([r["test"]["weighted_f1"] for r in runs])),
            "test_balanced": float(np.mean([r["test"]["balanced_score"] for r in runs])),
        }
        layer_probe.append(row)
        print(f"  L{li:02d} | dev MF1={row['dev_macro_f1']:.4f} WF1={row['dev_weighted_f1']:.4f} | "
              f"test acc={row['test_acc']:.4f} MF1={row['test_macro_f1']:.4f} WF1={row['test_weighted_f1']:.4f} bal={row['test_balanced']:.4f}", flush=True)

    # Plot layer-wise curve
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ls = [r["layer"] for r in layer_probe]
    ax.plot(ls, [r["test_macro_f1"] for r in layer_probe], marker="o", linewidth=2, label="Test Macro F1", color="#2563eb")
    ax.plot(ls, [r["test_weighted_f1"] for r in layer_probe], marker="s", linewidth=2, label="Test Weighted F1", color="#10b981")
    ax.plot(ls, [r["dev_macro_f1"] for r in layer_probe], marker="^", linestyle="--", linewidth=1.4, label="Dev Macro F1", color="#60a5fa")
    ax.set_xticks(ls)
    ax.set_xticklabels([f"CNN" if i == 0 else f"L{i}" for i in ls])
    ax.set_xlabel("Wav2Vec2 Base Layer")
    ax.set_ylabel("F1 Score")
    ax.set_title("Emotion Recognition Performance by Wav2Vec2 Layer (3-seed mean)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "layer_probe.png", bbox_inches="tight")
    plt.close(fig)

    best_single = max(layer_probe, key=lambda r: r["dev_macro_f1"])["layer"]
    print(f"  -> Best single layer on dev macro F1: L{best_single}\n")

    # 2. Pooling + Layer-mixing + Head ablations (both focal_g2.0_sqrt and inv_freq_pow0.75)
    configs = [
        # Baselines
        {"name": "L12_mean_lin",          "mode": "layer_12",      "pooling": "mean",    "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        {"name": "L12_meanstd_lin",       "mode": "layer_12",      "pooling": "meanstd", "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        {"name": f"L{best_single}_mean_lin",    "mode": f"layer_{best_single}", "pooling": "mean",    "head": "linear", "lr": 1e-3, "wd": 1e-2},
        {"name": f"L{best_single}_meanstd_lin", "mode": f"layer_{best_single}", "pooling": "meanstd", "head": "linear", "lr": 1e-3, "wd": 1e-2},
        # Layer mixing
        {"name": "unif_all_meanstd_lin",  "mode": "uniform_all",   "pooling": "meanstd", "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        {"name": "w_top6_meanstd_lin",    "mode": "weighted_top6", "pooling": "meanstd", "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        {"name": "w_all_mean_lin",        "mode": "weighted_all",  "pooling": "mean",    "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        {"name": "w_all_meanstd_lin",     "mode": "weighted_all",  "pooling": "meanstd", "head": "linear",    "lr": 1e-3, "wd": 1e-2},
        # Stronger MLP heads
        {"name": "w_all_meanstd_mlp256",  "mode": "weighted_all",  "pooling": "meanstd", "head": "mlp256",    "lr": 5e-4, "wd": 3e-2, "dropout": 0.3},
        {"name": "w_all_meanstd_mlp_ln",  "mode": "weighted_all",  "pooling": "meanstd", "head": "mlp256_ln", "lr": 5e-4, "wd": 3e-2, "dropout": 0.3},
        {"name": "w_all_meanstd_mlp_d4",  "mode": "weighted_all",  "pooling": "meanstd", "head": "mlp256_ln", "lr": 5e-4, "wd": 5e-2, "dropout": 0.4},
    ]

    summary = []
    for loss_name in ("focal_g2.0_sqrt", "inv_freq_pow0.75"):
        print(f"=== 2. Ablations with loss={loss_name} ===")
        print(f"{'Config':24s} | {'DevMF1':6s} | {'DevWF1':6s} | {'TstAcc':6s} | {'TstMF1':6s} | {'TstWF1':6s} | {'BalScr':6s} | {'NeuRec':6s}")
        print("-" * 92)
        for base in configs:
            cfg = dict(base, loss=loss_name)
            runs = [train_one(cfg, splits, counts, device, s, epochs=args.epochs) for s in args.seeds]
            lw = runs[0]["layer_weights"]
            if lw is not None:
                lw = np.mean([r["layer_weights"] for r in runs], axis=0).tolist()
            row = {
                "loss": loss_name,
                "name": cfg["name"],
                "dev_macro_f1": float(np.mean([r["dev"]["macro_f1"] for r in runs])),
                "dev_weighted_f1": float(np.mean([r["dev"]["weighted_f1"] for r in runs])),
                "test_acc": float(np.mean([r["test"]["accuracy"] for r in runs])),
                "test_macro_f1": float(np.mean([r["test"]["macro_f1"] for r in runs])),
                "test_weighted_f1": float(np.mean([r["test"]["weighted_f1"] for r in runs])),
                "test_balanced": float(np.mean([r["test"]["balanced_score"] for r in runs])),
                "test_neutral_recall": float(np.mean([r["test"]["neutral_recall"] for r in runs])),
                "test_per_emotion_f1": {
                    e: float(np.mean([r["test"]["per_emotion_f1"][e] for r in runs]))
                    for e in LABELS
                },
                "learned_layer_weights": lw,
            }
            summary.append(row)
            print(
                f"{row['name']:24s} | {row['dev_macro_f1']:.4f} | {row['dev_weighted_f1']:.4f} | "
                f"{row['test_acc']:.4f} | {row['test_macro_f1']:.4f} | {row['test_weighted_f1']:.4f} | "
                f"{row['test_balanced']:.4f} | {row['test_neutral_recall']:.4f}",
                flush=True,
            )
        print()

    # Plot learned layer weights from best weighted_all model
    w_rows = [r for r in summary if r["name"] == "w_all_meanstd_mlp_ln"]
    if w_rows:
        fig, ax = plt.subplots(figsize=(9, 4.0))
        x = np.arange(num_layers)
        width = 0.36
        for i, r in enumerate(w_rows):
            ax.bar(x + (i - 0.5) * width, r["learned_layer_weights"], width=width, label=r["loss"])
        ax.set_xticks(x)
        ax.set_xticklabels(["CNN" if i == 0 else f"L{i}" for i in x])
        ax.set_ylabel("Learned Softmax Weight")
        ax.set_title("Learned Wav2Vec2 Layer Weights (WeightedLayerSum + MLP)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / "learned_layer_weights.png", bbox_inches="tight")
        plt.close(fig)

    write_json(args.output / "results.json", {
        "features": str(args.features),
        "epochs": args.epochs,
        "seeds": args.seeds,
        "best_single_layer": best_single,
        "layer_probe": layer_probe,
        "ablations": summary,
    })
    print(f"Saved Task 2 ablation results and plots to {args.output}", flush=True)


if __name__ == "__main__":
    main()

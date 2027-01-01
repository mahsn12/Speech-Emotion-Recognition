import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.dataset import LABELS, write_json


def compute_class_weights(counts, method):
    n = counts.astype(np.float64)
    total = n.sum()
    k = len(n)
    if method == "none":
        return np.ones(k, dtype=np.float32)
    if method == "inv_freq":
        w = total / (k * n)
    elif method == "inv_freq_pow0.75":
        w = (total / (k * n)) ** 0.75
    elif method == "inv_freq_sqrt":
        w = (total / (k * n)) ** 0.5
    elif method == "inv_freq_pow0.25":
        w = (total / (k * n)) ** 0.25
    elif method.startswith("effective_num_"):
        beta = float(method.split("_")[-1])
        w = (1.0 - beta) / (1.0 - np.power(beta, n))
    elif method == "log_inv":
        w = np.log(total / n)
    else:
        raise ValueError(f"Unknown weight method: {method}")
    w = w / w.mean()
    return w.astype(np.float32)


def evaluate(model, x, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        loss = F.cross_entropy(logits, y.to(device)).item()
        preds = logits.argmax(dim=1).cpu().numpy()
    targs = y.numpy()
    label_ids = list(range(len(LABELS)))
    prec, rec, f1, sup = precision_recall_fscore_support(
        targs, preds, labels=label_ids, zero_division=0,
    )
    total = int(sup.sum())
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * sup).sum() / max(total, 1))
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(targs, preds)),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_score": 0.5 * (macro_f1 + weighted_f1),
        "neutral_recall": float(rec[0]),
        "minority_recall": float(np.mean([rec[2], rec[3], rec[5]])),  # fear, sadness, disgust
        "per_emotion_f1": {lbl: float(f1[i]) for i, lbl in enumerate(LABELS)},
        "per_emotion_recall": {lbl: float(rec[i]) for i, lbl in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(targs, preds, labels=label_ids).tolist(),
    }


def make_loss(name, counts, device):
    priors = counts / counts.sum()
    log_priors = torch.tensor(np.log(priors), dtype=torch.float32, device=device)

    if name in ("none", "inv_freq", "inv_freq_pow0.75", "inv_freq_sqrt",
                "inv_freq_pow0.25", "effective_num_0.999", "effective_num_0.9999", "log_inv"):
        weights = compute_class_weights(counts, name)
        wt = torch.tensor(weights, device=device) if name != "none" else None
        return (lambda logits, y: F.cross_entropy(logits, y, weight=wt)), weights

    if name == "focal_g1.0":
        def loss_fn(logits, y):
            ce = F.cross_entropy(logits, y, reduction="none")
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** 1.0) * ce).mean()
        return loss_fn, np.ones(len(LABELS), dtype=np.float32)

    if name == "focal_g2.0":
        def loss_fn(logits, y):
            ce = F.cross_entropy(logits, y, reduction="none")
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** 2.0) * ce).mean()
        return loss_fn, np.ones(len(LABELS), dtype=np.float32)

    if name == "focal_g2.0_sqrt":
        weights = compute_class_weights(counts, "inv_freq_sqrt")
        wt = torch.tensor(weights, device=device)
        def loss_fn(logits, y):
            ce = F.cross_entropy(logits, y, reduction="none")
            pt = torch.exp(-ce)
            return (wt[y] * ((1.0 - pt) ** 2.0) * ce).mean()
        return loss_fn, weights

    if name == "logit_adj_tau0.5":
        return (lambda logits, y: F.cross_entropy(logits + 0.5 * log_priors, y)), np.ones(len(LABELS), dtype=np.float32)

    if name == "logit_adj_tau1.0":
        return (lambda logits, y: F.cross_entropy(logits + 1.0 * log_priors, y)), np.ones(len(LABELS), dtype=np.float32)

    if name == "sampler_sqrt":
        weights = compute_class_weights(counts, "inv_freq_sqrt")
        return (lambda logits, y: F.cross_entropy(logits, y)), weights

    raise ValueError(f"Unknown method: {name}")


def run_trial(method, data, counts, device, seed, epochs=30, batch_size=128, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr, y_tr = data["train"]["features"], data["train"]["labels"]
    x_dv, y_dv = data["dev"]["features"], data["dev"]["labels"]
    x_te, y_te = data["test"]["features"], data["test"]["labels"]

    loss_fn, weights = make_loss(method, counts, device)
    ds = TensorDataset(x_tr, y_tr)
    if method == "sampler_sqrt":
        sample_w = torch.tensor(weights[y_tr.numpy()], dtype=torch.double)
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(sample_w, num_samples=len(y_tr), replacement=True, generator=gen)
        loader = DataLoader(ds, batch_size=batch_size, sampler=sampler)
    else:
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(x_tr.size(1), len(LABELS))).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)

    best_macro_state = None
    best_macro = -1.0
    best_macro_ep = 0
    best_bal_state = None
    best_bal = -1.0
    best_bal_ep = 0

    for ep in range(1, epochs + 1):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(bx), by)
            loss.backward()
            optimizer.step()
        dv = evaluate(head, x_dv, y_dv, device)
        if dv["macro_f1"] > best_macro:
            best_macro = dv["macro_f1"]
            best_macro_ep = ep
            best_macro_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if dv["balanced_score"] > best_bal:
            best_bal = dv["balanced_score"]
            best_bal_ep = ep
            best_bal_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_macro_state)
    dv_m = evaluate(head, x_dv, y_dv, device)
    te_m = evaluate(head, x_te, y_te, device)

    head.load_state_dict(best_bal_state)
    dv_b = evaluate(head, x_dv, y_dv, device)
    te_b = evaluate(head, x_te, y_te, device)

    return {
        "weights": {lbl: round(float(weights[i]), 3) for i, lbl in enumerate(LABELS)},
        "by_macro": {"best_epoch": best_macro_ep, "dev": dv_m, "test": te_m},
        "by_balanced": {"best_epoch": best_bal_ep, "dev": dv_b, "test": te_b},
    }


def make_plots(summary, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    names = [r["method"] for r in summary]
    mac_te = [r["test_macro_f1"] for r in summary]
    wf1_te = [r["test_weighted_f1"] for r in summary]
    acc_te = [r["test_acc"] for r in summary]
    bal_te = [r["test_balanced_score"] for r in summary]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Macro F1 vs Weighted F1 scatter
    sc = axes[0].scatter(wf1_te, mac_te, c=bal_te, cmap="viridis", s=110, edgecolors="black", linewidths=0.7, zorder=3)
    for name, wx, my in zip(names, wf1_te, mac_te):
        axes[0].annotate(name, (wx, my), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    axes[0].set_xlabel("Test Weighted F1")
    axes[0].set_ylabel("Test Macro F1")
    axes[0].set_title("Class-Weighting Tradeoff (Selected by Dev Macro F1)")
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("0.5 * (Macro + Weighted F1)")

    # Right: grouped bars sorted by test balanced score
    order = np.argsort(bal_te)
    y = np.arange(len(names))
    h = 0.26
    axes[1].barh(y - h, [mac_te[i] for i in order], height=h, label="Macro F1", color="#2563eb")
    axes[1].barh(y, [wf1_te[i] for i in order], height=h, label="Weighted F1", color="#10b981")
    axes[1].barh(y + h, [acc_te[i] for i in order], height=h, label="Accuracy", color="#f59e0b")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([names[i] for i in order], fontsize=8.5)
    axes[1].set_xlabel("Score (Test, 3-seed mean)")
    axes[1].set_title("Test Metrics Ranked by Balanced Score")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    # Heatmap of per-emotion test F1
    mat = np.array([[r["test_per_emotion_f1"][e] for e in LABELS] for r in summary])
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(0.65, float(mat.max())))
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=20)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if val > 0.35 else "black", fontsize=8)
    ax.set_title("Per-Emotion Test F1 by Class-Weighting Method (3-seed mean)")
    fig.colorbar(im, ax=ax, label="Test F1")
    fig.tight_layout()
    fig.savefig(out_dir / "per_emotion_f1_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sweep class-weighting and imbalance strategies on cached features.")
    parser.add_argument("--features", type=Path, default=Path("data/features/wav2vec2_base_masked_mean_20s.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/class_weight_sweep"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.features, map_location="cpu", weights_only=True)
    data = payload["splits"]
    counts = np.bincount(data["train"]["labels"].numpy(), minlength=len(LABELS))

    methods = [
        "none",
        "inv_freq",
        "inv_freq_pow0.75",
        "inv_freq_sqrt",
        "inv_freq_pow0.25",
        "effective_num_0.999",
        "effective_num_0.9999",
        "log_inv",
        "focal_g1.0",
        "focal_g2.0",
        "focal_g2.0_sqrt",
        "logit_adj_tau0.5",
        "logit_adj_tau1.0",
        "sampler_sqrt",
    ]

    all_runs = {}
    summary = []

    print(f"{'Method':22s} | {'Weights (neu..fea)':20s} | {'DevMF1':6s} | {'DevWF1':6s} | {'TstAcc':6s} | {'TstMF1':6s} | {'TstWF1':6s} | {'BalScr':6s} | {'NeuRec':6s} | {'MinRec':6s}")
    print("-" * 130)
    for m in methods:
        seed_results = [
            run_trial(m, data, counts, device, s, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
            for s in args.seeds
        ]
        all_runs[m] = seed_results
        w = seed_results[0]["weights"]
        w_span = f"{w['neutral']:.2f}..{w['fear']:.2f}"

        def avg(sel, split, key):
            return float(np.mean([r[sel][split][key] for r in seed_results]))

        row = {
            "method": m,
            "weights": w,
            "dev_macro_f1": avg("by_macro", "dev", "macro_f1"),
            "dev_weighted_f1": avg("by_macro", "dev", "weighted_f1"),
            "dev_acc": avg("by_macro", "dev", "accuracy"),
            "test_acc": avg("by_macro", "test", "accuracy"),
            "test_macro_f1": avg("by_macro", "test", "macro_f1"),
            "test_weighted_f1": avg("by_macro", "test", "weighted_f1"),
            "test_balanced_score": avg("by_macro", "test", "balanced_score"),
            "test_neutral_recall": avg("by_macro", "test", "neutral_recall"),
            "test_minority_recall": avg("by_macro", "test", "minority_recall"),
            "test_per_emotion_f1": {
                e: float(np.mean([r["by_macro"]["test"]["per_emotion_f1"][e] for r in seed_results]))
                for e in LABELS
            },
            "by_balanced_dev_macro_f1": avg("by_balanced", "dev", "macro_f1"),
            "by_balanced_dev_weighted_f1": avg("by_balanced", "dev", "weighted_f1"),
            "by_balanced_test_acc": avg("by_balanced", "test", "accuracy"),
            "by_balanced_test_macro_f1": avg("by_balanced", "test", "macro_f1"),
            "by_balanced_test_weighted_f1": avg("by_balanced", "test", "weighted_f1"),
            "by_balanced_test_score": avg("by_balanced", "test", "balanced_score"),
        }
        summary.append(row)
        print(
            f"{m:22s} | {w_span:20s} | {row['dev_macro_f1']:.4f} | {row['dev_weighted_f1']:.4f} | "
            f"{row['test_acc']:.4f} | {row['test_macro_f1']:.4f} | {row['test_weighted_f1']:.4f} | "
            f"{row['test_balanced_score']:.4f} | {row['test_neutral_recall']:.4f} | {row['test_minority_recall']:.4f}",
            flush=True,
        )

    write_json(args.output / "results.json", {
        "features": str(args.features),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seeds": args.seeds,
        "summary": summary,
        "runs": all_runs,
    })
    make_plots(summary, args.output)
    print(f"\nSaved results and plots to {args.output}", flush=True)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path
import wave

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch import nn
import torch.nn.functional as F

from src.audio.sweep_class_weights import compute_class_weights
from src.dataset import LABELS, SAMPLE_RATE, write_json


def load_conflicting_train_ids(data_dir):
    audit = json.loads((data_dir / "audio_audit.json").read_text(encoding="utf-8"))
    ids = set()
    for group in audit["duplicate_groups"]:
        train = [clip for clip in group["clips"] if clip["split"] == "train"]
        if len({clip["emotion"] for clip in train}) > 1:
            ids.update(clip["source_id"] for clip in train)
    return ids


def extract_acoustic_side_features(data_dir, source_ids_by_split):
    """Extract [rms_dbfs, peak_amp, zcr, low_energy_frac, log_duration] aligned with cached source_ids."""
    raw = {}
    for split, ids in source_ids_by_split.items():
        manifest = json.loads((data_dir / f"{split}_audited.json").read_text(encoding="utf-8"))
        lookup = {m["source_id"]: data_dir / m["wav"] for m in manifest}
        feats = np.empty((len(ids), 5), dtype=np.float32)
        for i, sid in enumerate(ids):
            with wave.open(str(lookup[sid]), "rb") as w:
                nf = min(w.getnframes(), 20 * SAMPLE_RATE)
                sig = np.frombuffer(w.readframes(nf), dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(sig * sig)))
            rms_db = 20.0 * np.log10(max(rms, 1e-8))
            peak = float(np.max(np.abs(sig)))
            zcr = float(np.mean(np.signbit(sig[1:]) != np.signbit(sig[:-1]))) if len(sig) > 1 else 0.0
            low_e = float(np.mean(np.abs(sig) < 0.01))
            log_dur = float(np.log1p(nf / SAMPLE_RATE))
            feats[i] = (rms_db, peak, zcr, low_e, log_dur)
        raw[split] = feats
    # Standardize using train statistics only
    mu = raw["train"].mean(axis=0, keepdims=True)
    sd = raw["train"].std(axis=0, keepdims=True) + 1e-6
    return {s: (arr - mu) / sd for s, arr in raw.items()}


class Task2Model(nn.Module):
    def __init__(self, num_layers=13, dim=768, extra_dim=0, hidden=256, dropout=0.3, num_classes=7):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.layer_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        in_dim = dim * 2 + extra_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, mean_x, std_x, extra_x=None):
        w = F.softmax(self.layer_weights, dim=0)
        m = sum(w[i] * self.layer_norms[i](mean_x[:, i]) for i in range(mean_x.size(1)))
        s = sum(w[i] * std_x[:, i] for i in range(std_x.size(1)))
        parts = [m, s] if extra_x is None else [m, s, extra_x]
        return self.head(torch.cat(parts, dim=-1))


def metrics_from_logits(logits_np, y_np):
    preds = logits_np.argmax(axis=1)
    label_ids = list(range(len(LABELS)))
    _, rec, f1, sup = precision_recall_fscore_support(y_np, preds, labels=label_ids, zero_division=0)
    mf1 = float(f1.mean())
    wf1 = float((f1 * sup).sum() / max(int(sup.sum()), 1))
    return {
        "accuracy": float(accuracy_score(y_np, preds)),
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "balanced_score": 0.5 * (mf1 + wf1),
        "per_emotion_f1": {lbl: float(f1[i]) for i, lbl in enumerate(LABELS)},
    }


def fit_logit_bias_on_dev(dv_logits, y_dv, counts, target_metric="macro_f1"):
    """Grid-search the prior adjustment tau on dev."""
    priors = counts / counts.sum()
    log_p = np.log(priors).astype(np.float32)

    best_score = -1.0
    best_tau = 0.0
    for tau in np.linspace(-0.3, 0.8, 111):
        adj = dv_logits - tau * log_p[None, :]
        s = metrics_from_logits(adj, y_dv)[target_metric]
        if s > best_score:
            best_score = s
            best_tau = float(tau)
    return best_tau, -best_tau * log_p


def train_on_dev(data, counts, device, seeds, drop_mask=None, use_extra=False, epochs=40, batch_size=128):
    xm_tr, xs_tr, xe_tr, y_tr = data["train"]
    xm_dv, xs_dv, xe_dv, y_dv = data["dev"]

    if drop_mask is not None:
        keep = torch.tensor(~drop_mask, device=device)
        xm_tr, xs_tr, xe_tr, y_tr = xm_tr[keep], xs_tr[keep], xe_tr[keep], y_tr[keep]
        counts = np.bincount(y_tr.cpu().numpy(), minlength=len(LABELS))

    w = torch.tensor(compute_class_weights(counts, "inv_freq_sqrt"), device=device)
    def loss_fn(logits, y):
        ce = F.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce)
        return (w[y] * ((1.0 - pt) ** 2.0) * ce).mean()

    y_dv_np = y_dv.cpu().numpy()
    extra_dim = xe_tr.size(1) if use_extra else 0

    seed_outputs = []
    dv_probs_sum = np.zeros((len(y_dv_np), len(LABELS)), dtype=np.float64)
    dv_logits_sum = np.zeros((len(y_dv_np), len(LABELS)), dtype=np.float64)
    models = []

    for seed in seeds:
        torch.manual_seed(seed)
        model = Task2Model(extra_dim=extra_dim, hidden=256, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        gen = torch.Generator(device=device).manual_seed(seed)
        n_tr = y_tr.size(0)

        best_mf1 = -1.0
        best_state = None
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                ex = xe_tr[idx] if use_extra else None
                loss = loss_fn(model(xm_tr[idx], xs_tr[idx], ex), y_tr[idx])
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                dl = model(xm_dv, xs_dv, xe_dv if use_extra else None)
            m = metrics_from_logits(dl.cpu().numpy(), y_dv_np)
            if m["macro_f1"] > best_mf1:
                best_mf1 = m["macro_f1"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            dl = model(xm_dv, xs_dv, xe_dv if use_extra else None).cpu().numpy()
        dv_logits_sum += dl
        dv_probs_sum += F.softmax(torch.tensor(dl), dim=-1).numpy()
        seed_outputs.append(metrics_from_logits(dl, y_dv_np))
        models.append(model.cpu())

    dv_logits_avg = dv_logits_sum / len(seeds)
    dv_probs_avg = dv_probs_sum / len(seeds)
    return {
        "dev": metrics_from_logits(dv_probs_avg, y_dv_np),
        "dev_per_seed": seed_outputs,
        "probabilities": dv_probs_avg,
        "logits": dv_logits_avg,
        "models": models,
        "uses_acoustic_features": use_extra,
    }


@torch.inference_mode()
def predict_frozen(models, mean, std, extra, device):
    logits = []
    for model in models:
        prediction = model.to(device)(mean, std, extra)
        logits.append(prediction.cpu())
        model.cpu()
    logits = torch.stack(logits)
    return logits.softmax(dim=-1).mean(dim=0).numpy(), logits.mean(dim=0).numpy()


def select_recipe(probabilities, logits, labels, counts, candidates):
    raw_dev = {
        name: metrics_from_logits(sum(weight * scores for weight, scores in zip(weights, probabilities)), labels)
        for name, weights in candidates.items()
    }
    name = max(raw_dev, key=lambda candidate: raw_dev[candidate]["balanced_score"])
    combined = sum(weight * scores for weight, scores in zip(candidates[name], logits))
    tau, bias = fit_logit_bias_on_dev(combined, labels, counts, "balanced_score")
    calibrated = metrics_from_logits(combined + bias, labels)
    use_calibration = calibrated["balanced_score"] > raw_dev[name]["balanced_score"]
    return name, use_calibration, tau, bias, raw_dev, calibrated


def main():
    parser = argparse.ArgumentParser(description="Select audio ensemble variants on MELD dev.")
    parser.add_argument("--output", type=Path, default=Path("results/bonus_dev_selected"))
    parser.add_argument("--test", action="store_true", help="Score only the final dev-selected recipe on test")
    args = parser.parse_args()
    out_path = args.output / "quick_wins.json"
    if out_path.exists():
        parser.error(f"Output already exists: {out_path}. Choose a new --output directory.")

    from src.audio.audio_only import load_audio_checkpoint
    from src.audio.finetune import MeldFineTuneDataset, make_bucketed_batches
    from transformers import Wav2Vec2FeatureExtractor

    device = torch.device("cuda")
    data_dir = Path("data/full")
    feature_path = Path("data/features/wav2vec2_base_all13_meanstd_20s.pt")
    splits = torch.load(feature_path, map_location="cpu", weights_only=True)["splits"]
    ids = {split: splits[split]["source_ids"] for split in ("train", "dev")}
    extra = extract_acoustic_side_features(data_dir, ids)
    gpu_data = {
        split: tuple(splits[split][key].to(device=device, dtype=torch.float32) for key in ("mean", "std"))
        + (torch.as_tensor(extra[split], device=device), splits[split]["labels"].to(device))
        for split in ids
    }
    counts = np.bincount(splits["train"]["labels"].numpy(), minlength=len(LABELS))
    conflicts = load_conflicting_train_ids(data_dir)
    drop_mask = np.array([source_id in conflicts for source_id in ids["train"]], dtype=bool)
    configs = [
        ("baseline_task2", None, False),
        ("drop_conflicts", drop_mask, False),
        ("add_acoustic_feats", None, True),
        ("drop_plus_acoustic", drop_mask, True),
    ]

    variants = {}
    for name, drops, acoustic in configs:
        variants[name] = train_on_dev(
            gpu_data, counts, device, [42, 123, 2026], drop_mask=drops, use_extra=acoustic,
        )
        print(f"{name}: dev balanced score {variants[name]['dev']['balanced_score']:.4f}", flush=True)
    best_name = max(variants, key=lambda name: variants[name]["dev"]["balanced_score"])
    frozen = variants[best_name]
    dev_variants = {name: {key: variant[key] for key in ("dev", "dev_per_seed")}
                    for name, variant in variants.items()}
    del variants, gpu_data

    def checkpoint_logits(path, split):
        cache = ".runtime/huggingface"
        model, config = load_audio_checkpoint(path, cache, device)
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(config["model"], cache_dir=cache)
        dataset = MeldFineTuneDataset(
            data_dir, Path("data/annotations"), split, int(config["max_seconds"] * SAMPLE_RATE),
        )
        source_ids = splits[split]["source_ids"]
        positions = {source_id: index for index, source_id in enumerate(source_ids)}
        if len(positions) != len(source_ids) or set(positions) != {item["source_id"] for item in dataset.examples}:
            raise ValueError(f"Cached {split} clip IDs differ from the checkpoint evaluation data")
        result = np.empty((len(source_ids), len(LABELS)), dtype=np.float32)
        batches = make_bucketed_batches(dataset, 64 * SAMPLE_RATE, 32, rng=None)
        with torch.inference_mode():
            for indices in batches:
                waveforms = [dataset.load_waveform(index)[0] for index in indices]
                encoded = extractor(waveforms, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
                lengths = torch.tensor([len(waveform) for waveform in waveforms], device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    scores = model(encoded.input_values.to(device), lengths).float().cpu().numpy()
                for index, row in zip(indices, scores):
                    result[positions[dataset.examples[index]["source_id"]]] = row
        return result

    ckpt_3d = "checkpoints/task3_2stage_unfreeze6_meanstd/audio_model.pt"
    ckpt_3b = "checkpoints/task3_unfreeze6_meanstd/audio_model.pt"
    print("Encoding dev with Trials 3D and 3B", flush=True)
    dev_logits = (frozen["logits"], checkpoint_logits(ckpt_3d, "dev"), checkpoint_logits(ckpt_3b, "dev"))
    dev_probs = (frozen["probabilities"], *(torch.from_numpy(logits).softmax(dim=-1).numpy()
                                           for logits in dev_logits[1:]))
    candidates = {
        "frozen_only": (1.0, 0.0, 0.0),
        "trial_3d_only": (0.0, 1.0, 0.0),
        "trial_3b_only": (0.0, 0.0, 1.0),
        "frozen_50_3d_50": (0.5, 0.5, 0.0),
        "frozen_40_3d_30_3b_30": (0.4, 0.3, 0.3),
        "frozen_50_3d_25_3b_25": (0.5, 0.25, 0.25),
    }
    name, calibrated, tau, bias, raw_dev, calibrated_dev = select_recipe(
        dev_probs, dev_logits, splits["dev"]["labels"].numpy(), counts, candidates,
    )
    wf, w3d, w3b = candidates[name]
    output = {
        "selection_split": "dev",
        "selection_metric": "balanced_score",
        "best_frozen_variant": best_name,
        "frozen_experiments": dev_variants,
        "raw_candidates_dev": raw_dev,
        "calibration_dev": {"tau": tau, "metrics": calibrated_dev},
        "selected": {
            "ensemble": name,
            "weights": {"frozen": wf, "trial_3d": w3d, "trial_3b": w3b},
            "aggregation": "calibrated_logits" if calibrated else "mean_probabilities",
            "tau": tau if calibrated else None,
            "dev": calibrated_dev if calibrated else raw_dev[name],
        },
    }
    write_json(out_path, output)
    print(f"Saved dev selection: {out_path}", flush=True)

    if args.test:
        test = splits["test"]
        scores = np.zeros((len(test["labels"]), len(LABELS)), dtype=np.float64)
        if wf:
            test_extra = None
            if frozen["uses_acoustic_features"]:
                side = extract_acoustic_side_features(
                    data_dir, {"train": ids["train"], "test": test["source_ids"]},
                )["test"]
                test_extra = torch.as_tensor(side, device=device)
            probabilities, logits = predict_frozen(
                frozen["models"], test["mean"].to(device=device, dtype=torch.float32),
                test["std"].to(device=device, dtype=torch.float32), test_extra, device,
            )
            scores += wf * (logits if calibrated else probabilities)
        for weight, path in ((w3d, ckpt_3d), (w3b, ckpt_3b)):
            if weight:
                logits = checkpoint_logits(path, "test")
                scores += weight * (logits if calibrated else torch.from_numpy(logits).softmax(dim=-1).numpy())
        if calibrated:
            scores += bias
        output["test"] = metrics_from_logits(scores, test["labels"].numpy())
        write_json(out_path, output)
        print(f"Test macro F1 for dev-selected recipe: {output['test']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()

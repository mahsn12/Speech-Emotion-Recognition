import argparse
from collections import Counter
import json
from pathlib import Path
import wave

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from transformers import Wav2Vec2FeatureExtractor

from src.audio.audio_only import AudioEmotionClassifier
from src.dataset import LABELS, LABEL_IDS, SAMPLE_RATE, read_annotations, write_json


MODEL_ID = "facebook/wav2vec2-base"
BASELINE_REVISION = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
BASELINE_LEARNING_RATE = 1e-3


def baseline_model_config(use_encoder_attention_mask=False):
    return {
        "use_weighted_layers": False,
        "pooling": "mean",
        "head_type": "linear",
        "dropout": 0.1,
        "unfreeze_layers": 0,
        "use_encoder_attention_mask": use_encoder_attention_mask,
        "revision": BASELINE_REVISION,
    }


class MeldAudio(Dataset):
    def __init__(self, directory, annotation_dir, split, max_samples, audited=False):
        self.directory = directory
        self.max_samples = max_samples
        name = f"{split}_audited.json" if audited else f"{split}.json"
        self.examples = json.loads((directory / name).read_text(encoding="utf-8"))
        annotations = read_annotations(annotation_dir, split)
        seen = set()
        for example in self.examples:
            key = example["source_id"]
            expected_wav = (Path(split) / Path(key).with_suffix(".wav")).as_posix()
            expected = annotations.get(key)
            if (expected is None or key in seen or example["wav"] != expected_wav
                    or any(example.get(field) != value for field, value in expected.items())):
                raise ValueError(f"Invalid manifest match for {split}/{key}")
            seen.add(key)
        if not self.examples:
            raise ValueError(f"Empty {split} manifest")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        item = self.examples[index]
        with wave.open(str(self.directory / item["wav"]), "rb") as audio:
            if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, SAMPLE_RATE, 2):
                raise ValueError(f"Unexpected WAV format: {item['wav']}")
            if audio.getnframes() != item["frames"]:
                raise ValueError(f"WAV duration differs from manifest: {item['wav']}")
            samples = min(audio.getnframes(), self.max_samples)
            waveform = np.frombuffer(audio.readframes(samples), dtype="<i2").astype(np.float32) / 32768
            if len(waveform) != samples or samples < 400:
                raise ValueError(f"Short or truncated WAV: {item['wav']}")
        return waveform, item["label"]


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    loss_weight = 0.0
    targets = []
    predictions = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            *inputs, labels = (tensor.to(device) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            expected_shape = (labels.numel(), len(LABELS))
            if logits.shape != expected_shape:
                raise RuntimeError(f"Expected {expected_shape} logits, received {tuple(logits.shape)}")
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            batch_weight = labels.numel() if loss_fn.weight is None else loss_fn.weight[labels].sum().item()
            loss_sum += loss.item() * batch_weight
            loss_weight += batch_weight
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    label_ids = list(LABEL_IDS.values())
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=label_ids, zero_division=0,
    )
    total_support = int(support.sum())
    weighted_f1 = float((f1 * support).sum() / total_support) if total_support else 0.0
    return {
        "loss": loss_sum / loss_weight,
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": float(f1.mean()),
        "weighted_f1": weighted_f1,
        "confusion_matrix": confusion_matrix(targets, predictions, labels=label_ids).tolist(),
        "per_emotion": {
            emotion: {"precision": float(precision[index]), "recall": float(recall[index]),
                      "f1": float(f1[index]), "support": int(support[index])}
            for index, emotion in enumerate(LABELS)
        },
    }


def encode_split(model, dataset, collate, batch_size, device, split):
    ordered = sorted(range(len(dataset)), key=lambda index: dataset.examples[index]["frames"])
    loader = DataLoader(Subset(dataset, ordered), batch_size=batch_size, collate_fn=collate)
    features = []
    targets = []
    print(f"{split}: encoding {len(dataset)} clips with frozen Wav2Vec2 on {device}", flush=True)
    with torch.no_grad():
        for index, (waveforms, lengths, labels) in enumerate(loader, 1):
            pooled = model.pooled_features(waveforms.to(device), lengths.to(device))
            if not torch.isfinite(pooled).all():
                raise RuntimeError(f"Non-finite frozen features in {split} batch {index}")
            features.append(pooled.cpu())
            targets.append(labels)
            if index % 50 == 0 or index == len(loader):
                print(f"{split}: encoded {min(index * batch_size, len(dataset))}/{len(dataset)} clips", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(targets))


def main():
    parser = argparse.ArgumentParser(description="Train the original frozen MELD audio baseline on a GPU.")
    parser.add_argument("--data", type=Path, default=Path("data/pilot"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--cache", type=Path, default=Path(".runtime/huggingface"))
    parser.add_argument("--results", type=Path, default=Path("results/pilot_rerun"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pilot_rerun/audio_head.pt"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audited", action="store_true", help="Use the split manifests from the audio audit")
    parser.add_argument("--cache-frozen-features", action="store_true",
                        help="Encode each clip once and train the head on its pooled features")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--encoder-attention-mask", action=argparse.BooleanOptionalAction, default=False,
                        help="Pass the sample mask to Wav2Vec2 (off for the original baseline)")
    parser.add_argument("--test", action="store_true", help="Evaluate the dev-selected checkpoint on test")
    parser.add_argument("--balance-classes", action="store_true",
                        help="Weight training loss inversely to class frequencies in the training split")
    args = parser.parse_args()
    if min(args.batch_size, args.feature_batch_size, args.epochs) < 1 or not (0.025 <= args.max_seconds < float("inf")):
        parser.error("Require a positive batch size and epoch count, and finite audio limit of at least 0.025 seconds")
    metrics_path = args.results / "metrics.json"
    for path in (metrics_path, args.checkpoint):
        if path.exists():
            parser.error(f"Output already exists: {path}. Choose a new run path.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install the CUDA PyTorch build in README.md.")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}", flush=True)
    torch.manual_seed(args.seed)
    max_samples = int(args.max_seconds * SAMPLE_RATE)
    splits = ("train", "dev", "test") if args.test else ("train", "dev")
    datasets = {
        split: MeldAudio(args.data, args.annotations, split, max_samples, audited=args.audited)
        for split in splits
    }
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        MODEL_ID, cache_dir=args.cache, revision=BASELINE_REVISION,
    )

    def collate(examples):
        waveforms, labels = zip(*examples)
        batch = extractor(list(waveforms), sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
        return batch.input_values, torch.tensor([len(waveform) for waveform in waveforms]), torch.tensor(labels)

    model_config = baseline_model_config(args.encoder_attention_mask)
    model = AudioEmotionClassifier(MODEL_ID, args.cache, **model_config).to(device)

    def make_loader(split):
        dataset = datasets[split]
        if args.cache_frozen_features:
            dataset = encode_split(model, dataset, collate, args.feature_batch_size, device, split)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=(split == "train"),
                          collate_fn=None if args.cache_frozen_features else collate)

    loaders = {split: make_loader(split) for split in ("train", "dev")}
    predictor = model.head if args.cache_frozen_features else model
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=BASELINE_LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    class_weights = None
    if args.balance_classes:
        train_counts = Counter(item["emotion"] for item in datasets["train"].examples)
        missing = [emotion for emotion in LABELS if not train_counts[emotion]]
        if missing:
            raise ValueError(f"Cannot balance classes absent from the training split: {missing}")
        class_weights = {
            emotion: len(datasets["train"]) / (len(LABELS) * train_counts[emotion])
            for emotion in LABELS
        }
    training_loss = nn.CrossEntropyLoss(
        weight=None if class_weights is None else torch.tensor(list(class_weights.values()), device=device),
    )
    results = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "labels": LABELS,
        "logits_per_clip": len(LABELS),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_audio_seconds": args.max_seconds,
        "encoder_frozen": True,
        "attention_mask": args.encoder_attention_mask,
        "model_config": model_config,
        "learning_rate": BASELINE_LEARNING_RATE,
        "feature_batch_size": args.feature_batch_size,
        "cached_pooled_features": args.cache_frozen_features,
        "training_class_weights": class_weights,
        "class_counts": {
            split: dict(Counter(item["emotion"] for item in dataset.examples))
            for split, dataset in datasets.items()
        },
        "clips_truncated": {
            split: sum(item["frames"] > max_samples for item in dataset.examples)
            for split, dataset in datasets.items()
        },
        "epochs": [],
    }
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(predictor, loaders["train"], training_loss, device, optimizer)
        dev = run_epoch(predictor, loaders["dev"], loss_fn, device)
        results["epochs"].append({"epoch": epoch, "train": train, "dev": dev})
        print(f"Epoch {epoch} | train loss {train['loss']:.4f} | dev loss {dev['loss']:.4f} "
              f"| dev acc {dev['accuracy']:.4f} | dev macro F1 {dev['macro_f1']:.4f} "
              f"| dev weighted F1 {dev['weighted_f1']:.4f}", flush=True)
        if dev["macro_f1"] > best:
            best = dev["macro_f1"]
            results["best_epoch"] = epoch
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.checkpoint.with_suffix(".tmp")
            torch.save({"base_model": MODEL_ID, "model_config": model_config, "labels": LABELS,
                        "head": model.head.state_dict(), "epoch": epoch}, temporary)
            temporary.replace(args.checkpoint)
        write_json(metrics_path, results)
    if args.test:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.head.load_state_dict(checkpoint["head"])
        test = run_epoch(predictor, make_loader("test"), loss_fn, device)
        results["test"] = test
        write_json(metrics_path, results)
        print(f"Test (epoch {checkpoint['epoch']}) | acc {test['accuracy']:.4f} "
              f"| macro F1 {test['macro_f1']:.4f} | weighted F1 {test['weighted_f1']:.4f}", flush=True)
    print(f"Checked {len(LABELS)} logits per clip on {device}. "
          f"Metrics: {metrics_path}. Checkpoint: {args.checkpoint}", flush=True)


if __name__ == "__main__":
    main()

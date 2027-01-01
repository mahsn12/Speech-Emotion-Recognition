import torch
from torch import nn
import torch.nn.functional as F

from src.audio.audio_encoder import AudioEncoder
from src.dataset import LABELS


def masked_mean_pool(features, frame_mask):
    mask = frame_mask.unsqueeze(-1)
    masked = features.masked_fill(~mask, 0.0)
    return masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def masked_meanstd_pool(features, frame_mask):
    mask = frame_mask.unsqueeze(-1)
    counts = mask.sum(dim=1).clamp_min(1)
    mean = features.masked_fill(~mask, 0.0).sum(dim=1) / counts
    var = (features - mean.unsqueeze(1)).pow(2).masked_fill(~mask, 0.0).sum(dim=1) / counts
    std = torch.sqrt(var.clamp_min(1e-8))
    return torch.cat([mean, std], dim=-1)


class AttentiveStatisticsPooling(nn.Module):
    """Learns masked per-frame attention weights and outputs concatenated weighted mean and std."""

    def __init__(self, hidden_size, bottleneck=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.Tanh(),
            nn.Linear(bottleneck, 1),
        )

    def forward(self, features, frame_mask):
        scores = self.attention(features).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~frame_mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        mean = (weights * features).sum(dim=1)
        var = (weights * (features - mean.unsqueeze(1)).pow(2)).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-8))
        return torch.cat([mean, std], dim=-1)


class AudioEmotionClassifier(nn.Module):
    """Wav2Vec2 audio-only emotion classifier with configurable layer mixing, pooling, and head."""

    def __init__(
        self,
        model_id,
        cache_dir,
        num_classes=len(LABELS),
        use_weighted_layers=True,
        pooling="meanstd",
        head_type="mlp",
        hidden_dim=256,
        dropout=0.3,
        unfreeze_layers=0,
        use_encoder_attention_mask=True,
        revision=None,
    ):
        super().__init__()
        self.encoder = AudioEncoder(
            model_id,
            cache_dir,
            use_weighted_layers=use_weighted_layers,
            unfreeze_layers=unfreeze_layers,
            use_encoder_attention_mask=use_encoder_attention_mask,
            revision=revision,
        )
        self.pooling_type = pooling
        dim = self.encoder.hidden_size
        if pooling == "mean":
            self.pool = None
            in_dim = dim
        elif pooling == "meanstd":
            self.pool = None
            in_dim = dim * 2
        elif pooling == "attentive_stats":
            self.pool = AttentiveStatisticsPooling(dim)
            in_dim = dim * 2
        else:
            raise ValueError(f"Unknown pooling mode: {pooling}")

        if head_type == "linear":
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_classes))
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def pool_frames(self, features, frame_mask):
        if self.pooling_type == "mean":
            return masked_mean_pool(features, frame_mask)
        if self.pooling_type == "meanstd":
            return masked_meanstd_pool(features, frame_mask)
        return self.pool(features, frame_mask)

    def pooled_features(self, waveforms, sample_lengths):
        features, frame_mask = self.encoder(waveforms, sample_lengths)
        return self.pool_frames(features, frame_mask)

    def forward(self, waveforms, sample_lengths):
        return self.head(self.pooled_features(waveforms, sample_lengths))


def load_audio_checkpoint(path, cache_dir, device):
    """Restore a complete fine-tuned audio model for evaluation or fusion."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if tuple(config["labels"]) != LABELS:
        raise ValueError("Checkpoint label order does not match the MELD label contract")
    architecture = {key: config[key] for key in (
        "use_weighted_layers", "pooling", "head_type", "hidden_dim", "dropout",
    )}
    model = AudioEmotionClassifier(
        config["model"], cache_dir, **architecture,
        use_encoder_attention_mask=config.get("use_encoder_attention_mask", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config

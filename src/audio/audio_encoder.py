import torch
from torch import nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model


class WeightedLayerSum(nn.Module):
    """Learnable softmax-weighted sum across all hidden states with per-layer LayerNorm."""

    def __init__(self, num_layers, hidden_size):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(num_layers))
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])

    def normalized_weights(self):
        return F.softmax(self.weights, dim=0)

    def forward(self, hidden_states):
        # hidden_states: tuple/list of L tensors, each (B, T, D)
        w = self.normalized_weights()
        return sum(w[i] * self.norms[i](h) for i, h in enumerate(hidden_states))


class AudioEncoder(nn.Module):
    """Wav2Vec2 encoder returning masked frame embeddings (B, T, 768) and bool valid mask (B, T)."""

    def __init__(self, model_id, cache_dir, use_weighted_layers=True, unfreeze_layers=0,
                 use_encoder_attention_mask=True, revision=None):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(
            model_id, cache_dir=cache_dir, revision=revision, use_safetensors=False, weights_only=True,
        )
        self.hidden_size = self.backbone.config.hidden_size
        self.num_layers = self.backbone.config.num_hidden_layers + 1
        self.use_weighted_layers = use_weighted_layers
        self.use_encoder_attention_mask = use_encoder_attention_mask
        self.layer_mix = WeightedLayerSum(self.num_layers, self.hidden_size) if use_weighted_layers else None
        self.freeze_backbone()
        self._unfrozen_layers = 0
        if unfreeze_layers > 0:
            self.unfreeze_top_layers(unfreeze_layers)

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)
        self._has_trainable_backbone = False
        self._unfrozen_layers = 0

    def unfreeze_top_layers(self, num_layers):
        """Keep the CNN feature extractor frozen and unfreeze the last `num_layers` Transformer blocks."""
        self.freeze_backbone()
        if num_layers <= 0:
            return
        layers = self.backbone.encoder.layers
        if num_layers > len(layers):
            raise ValueError(f"Requested {num_layers} layers, backbone only has {len(layers)}")
        for layer in layers[-num_layers:]:
            layer.requires_grad_(True)
        # Also allow final encoder LayerNorm to adapt
        if hasattr(self.backbone.encoder, "layer_norm"):
            self.backbone.encoder.layer_norm.requires_grad_(True)
        self._has_trainable_backbone = True
        self._unfrozen_layers = num_layers

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen backbone components deterministic (no random dropout / SpecAugment on frozen layers).
        if not self._has_trainable_backbone:
            self.backbone.eval()
        else:
            if hasattr(self.backbone, "feature_extractor"):
                self.backbone.feature_extractor.eval()
            if hasattr(self.backbone, "feature_projection"):
                self.backbone.feature_projection.eval()
            layers = self.backbone.encoder.layers
            for layer in layers[:-self._unfrozen_layers]:
                layer.eval()
        return self

    def forward(self, waveforms, sample_lengths):
        sample_positions = torch.arange(waveforms.size(1), device=waveforms.device)
        sample_mask = (sample_positions.unsqueeze(0) < sample_lengths.to(waveforms.device).unsqueeze(1)).long()
        encoder_mask = sample_mask if self.use_encoder_attention_mask else None
        if not self._has_trainable_backbone:
            self.backbone.eval()
            with torch.no_grad():
                outputs = self.backbone(
                    waveforms,
                    attention_mask=encoder_mask,
                    output_hidden_states=self.use_weighted_layers,
                )
        else:
            # Wav2Vec2's SpecAugment crashes when sequence_length <= mask_time_length (very short MELD clips).
            orig_spec = self.backbone.config.apply_spec_augment
            if waveforms.size(1) < 4000:
                self.backbone.config.apply_spec_augment = False
            try:
                outputs = self.backbone(
                    waveforms,
                    attention_mask=encoder_mask,
                    output_hidden_states=self.use_weighted_layers,
                )
            finally:
                self.backbone.config.apply_spec_augment = orig_spec

        if self.use_weighted_layers:
            features = self.layer_mix(outputs.hidden_states)
        else:
            features = outputs.last_hidden_state
        frame_mask = self.backbone._get_feature_vector_attention_mask(features.size(1), sample_mask)
        return features, frame_mask

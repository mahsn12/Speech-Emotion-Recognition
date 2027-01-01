# Audio Branch Handoff Guide (for Multimodal Fusion)

This document describes the exact interface, dataset splits, checkpoints, and empirical findings for **Mawada Eissa's Audio Emotion Recognition branch (`src/audio/`)** so **Jana** (text) and **Mahmoud** (multimodal fusion) can integrate cleanly.

## 1. Shared Dataset & Label Contract

- **Dataset:** Official **MELD** audited splits (`data/full/{train,dev,test}_audited.json`)
  - `train`: **9,976** clips (12 excluded by PCM leakage/duplicate audit; 1 corrupted MP4 skipped)
  - `dev`: **1,108** clips (1 missing from official archive)
  - `test`: **2,610** clips (100% official split intact — do **not** drop/filter eval clips)
- **Classes (`7` emotions, fixed ID order from `src/dataset.py`):**
  `("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")` → logits shape **`(B, 7)`** (not `(B, 4)` from the initial IEMOCAP plan).
- **Audio format:** Mono, 16 kHz, 16-bit PCM WAV (`SAMPLE_RATE = 16_000`), normalized via `Wav2Vec2FeatureExtractor` (`do_normalize=True`).
- **Join key:** `(split, dialogue_id, utterance_id)`. Join by key before batching and preserve audited manifest order across models. The same numeric IDs can refer to different clips in different splits. Compare the labels for matched rows.
- **Transcript export:** Use one CSV per split with columns `Dialogue_ID`, `Utterance_ID`, and `Utterance`. The optional `Split` and `Emotion` columns are validated when present. Include the split explicitly in team exports. The checker rejects duplicate or missing transcript keys and counts extra text rows outside the audited audio cohort.
- **Known MELD test-split quirk (for Jana's Whisper branch):** 113 test clips (and 2 train / 0 dev) have longer audio than their CSV `StartTime`/`EndTime`, and 2 test clips are multi-minute subtitle outliers (`dia38_utt4.mp4`: 305 s, `dia220_utt0.mp4`: 235 s). Always cap audio length (e.g., `16–20 s`) during encoding.

## 2. Trial 3D and Cross-Attention Contract

```python
from src.audio.audio_only import load_audio_checkpoint

audio_model, config = load_audio_checkpoint(
    "checkpoints/task3_2stage_unfreeze6_meanstd/audio_model.pt",
    cache_dir=".runtime/huggingface",
    device="cuda",
)
encoder = audio_model.encoder.requires_grad_(False).eval()
audio_embeddings, frame_mask = encoder(waveforms, sample_lengths)
fused, _ = cross_attention(
    text_embeddings, audio_embeddings, audio_embeddings,
    key_padding_mask=~frame_mask, need_weights=False,
)
```

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `waveforms` (input) | `(B, S)` | `float32` | Zero-padded normalized 16 kHz waveforms (`Wav2Vec2FeatureExtractor`) |
| `sample_lengths` (input) | `(B,)` | `int64` | True unpadded sample count per clip |
| `audio_embeddings` (output) | **`(B, T, 768)`** | Floating point | Frame embeddings from the trained layer mixture. Use the mask to ignore padding |
| `frame_mask` (output) | **`(B, T)`** | `torch.bool` | **`True` = valid frame, `False` = padding** |

For the first comparison, keep the encoder in evaluation mode to reuse the saved features and match the intended checkpoint. If the fusion model enters training mode, reapply `encoder.eval()` after calling `fusion_model.train()`. Cross-attention uses text as queries, audio as keys and values, and `True` in `key_padding_mask` to ignore an audio frame. Use the text attention mask when pooling the text-side outputs. Use the checkpoint's `max_seconds` setting for waveform inputs.

## 3. Audio-Only Checkpoints

Full checkpoints (containing `encoder.backbone`, `encoder.layer_mix`, `pool`, and `head` weights plus config metadata) are saved under `checkpoints/`:

| Checkpoint | Notes | Test Acc | Test Macro F1 | Test Weighted F1 |
| --- | --- | --- | --- | --- |
| `checkpoints/task3_2stage_unfreeze6_meanstd/audio_model.pt` | **Fusion handoff** (Trial 3D, two-stage, lowest dev CE loss of these trials) | **0.4793** | **0.2877** | **0.4690** |
| `checkpoints/task3_unfreeze6_meanstd/audio_model.pt` | `unfreeze=6` (`2e-5`), best `joy` (`0.337`), `sadness` (`0.309`), `surprise` (`0.344`) | 0.4670 | 0.2905 | 0.4632 |
| `checkpoints/task3_2stage_unfreeze6_attn/audio_model.pt` | `2-stage`, `attentive_stats` pooling | 0.4843 | 0.2563 | 0.4569 |

## 4. Check Alignment and Padding

From the project folder:

```powershell
.\.venv\Scripts\python.exe -m src.audio.check_handoff --split dev
.\.venv\Scripts\python.exe -m src.audio.check_handoff --split dev --text-csv path/to/dev_transcripts.csv
```

The first check uses official MELD text. The second accepts the text branch's export. Both join all audited rows in the requested split, load Trial 3D, and verify on a three-clip batch that changing padded audio frames leaves the attention output unchanged. The queries are synthetic tensors with BERT's expected width. The saved CUDA check matched **1,108 dev clips**, with one extra transcript for the missing dev video. The batch produced `(3, 196, 768)` embeddings and a `(3, 196)` padding mask. [Saved local check](../results/handoff/contract_check.json)

## 5. Team Comparison

1. Use the audited clip keys for all three runs. Keep transcript source and preprocessing fixed between text-only and fusion.
2. Evaluate the saved audio-only checkpoint, a text-only model, and audio + text. Fit or select changes on train and dev respectively. Use dev macro F1 for model selection.
3. Report accuracy, macro F1, weighted F1, and per-emotion recall on the shared test cohort after choosing each configuration. Record which text source was used and any alignment failures. Trial 3D identified **0/50 fear clips** and **1/68 disgust clips** on the test split, so include those rows when comparing fusion.

Export each model's predictions with columns `Split,Dialogue_ID,Utterance_ID,Prediction`. Use MELD emotion names in `Prediction`. The comparison command reorders by clip key and rejects missing, extra, and duplicate prediction rows.

```powershell
.\.venv\Scripts\python.exe -m src.compare_predictions --split dev --audio audio_dev.csv --text text_dev.csv --fusion fusion_dev.csv --output results/fusion_dev_comparison.json
```

See the [audio report](AUDIO_REPORT.md) for the frozen ablations and exploratory ensemble results.

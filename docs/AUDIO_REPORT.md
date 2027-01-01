# Audio Emotion Recognition — Technical Report

**Author:** Mawada Eissa (Audio Emotion Recognition Branch)  
**Project:** Multimodal Speech Emotion Recognition (Wav2Vec2 + Whisper + BERT + Cross-Attention)  
**Dataset:** MELD (Multimodal EmotionLines Dataset) — 7 Emotion Classes  
**Official Audio Backbone:** `facebook/wav2vec2-base` *(plus bonus comparison with `microsoft/wavlm-base-plus`)*

---

## 1. Overview & Objectives

The goal of the audio branch is to recognize a speaker's emotion directly from raw speech waveforms—capturing *how* something is said (tone, pitch contour, rhythm, vocal tension, and energy)—and to supply high-quality frame-level acoustic representations to the multimodal cross-attention module.

This branch covers four tasks:
1. **Task 1 — Dataset & Audio Preprocessing:** Exploratory data analysis (EDA), integrity auditing, resampling to mono 16 kHz PCM16 WAV, normalization, padding, and masking.
2. **Task 2 — Audio Encoder & Classification Architecture:** Wav2Vec2 feature extraction, layer-wise probing, multi-layer blending, temporal pooling, and classification head design.
3. **Task 3 — Transfer Learning & Optimization:** Systematic class-imbalance study, two-stage partial fine-tuning, differential learning rates, regularization, and early stopping.
4. **Task 4 — Evaluation & Multimodal Integration:** Comprehensive test evaluation (accuracy, macro F1, weighted F1, per-emotion F1, confusion matrices), bonus ablations, and handoff contract for multimodal fusion.

---

## 2. Dataset: MELD

Although the initial project plan referenced IEMOCAP (4 emotions), the team standardized on **MELD** (derived from multi-party dialogues in the TV show *Friends*) with **7 emotion classes**: `neutral`, `surprise`, `fear`, `sadness`, `joy`, `disgust`, and `anger` (output logits shape `(B, 7)`).

### 2.1 Split Overview & Integrity Audit

Raw `.mp4` utterances were extracted from the official `MELD.Raw.tar.gz` archive, matched against the official CSV annotations (`train_sent_emo.csv`, `dev_sent_emo.csv`, `test_sent_emo.csv`), converted to mono 16 kHz PCM16 WAV, and audited using SHA-256 PCM hashing:

| Split | CSV Entries | Skipped at Prep | Prepared WAVs | Excluded by Audit | Final Audited WAVs | Total Hours | Unique Dialogues | Unique Speakers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 9,989 | 1 | 9,988 | 12 | **9,976** | 8.71 h | 1,038 | 260 |
| **Dev** | 1,109 | 1 | 1,108 | 0 | **1,108** | 0.96 h | 114 | 47 |
| **Test** | 2,610 | 0 | 2,610 | 0 | **2,610** | 2.46 h | 280 | 100 |
| **Total** | **13,708** | **2** | **13,706** | **12** | **13,694** | **12.13 h** | **1,432** | — |

- **Skipped during preprocessing:** `train/dia125_utt3.mp4` (corrupt MP4: `moov atom not found`) and `dev/dia110_utt7.mp4` (missing from the official archive). `test` has 100% of its clips.
- **Excluded by PCM audit (train only):** **12 clips** removed—**3** exact matches with evaluation audio (preventing train/eval leakage) and **9** exact same-label duplicates inside `train`.
- **Shared evaluation cohort:** Use the audited manifests for all branches. Dev contains 1,108 clips because one official dev clip is missing. Test contains all 2,610 official clips. The handoff check aligns the official transcripts to this cohort. The team comparison uses those same clip keys.

---

## 3. Exploratory Data Analysis (EDA) & Preprocessing

All EDA statistics and visualizations are reproducible in [`notebooks/audio_EDA.ipynb`](../notebooks/audio_EDA.ipynb).

### 3.1 Format & Signal Integrity
Scanning all **13,694** audited WAV files confirmed:
- **100%** mono (`1` channel), **16,000 Hz**, 16-bit signed PCM (`pcm_s16le`)
- **0** header/manifest frame mismatches
- **0** non-finite values (`NaN`/`Inf`)
- **0%** digital clipping (`|x| ≥ 0.999`)
- **145 clips (1.06%)** very quiet (`RMS < -45 dBFS`), **56 (0.41%)** below `-50 dBFS`

### 3.2 Severe Class Imbalance (17.5×)

| Emotion | Train | Train % | Dev | Dev % | Test | Test % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 4,702 | 47.13% | 469 | 42.33% | 1,256 | 48.12% |
| `joy` | 1,740 | 17.44% | 163 | 14.71% | 402 | 15.40% |
| `surprise` | 1,204 | 12.07% | 150 | 13.54% | 281 | 10.77% |
| `anger` | 1,108 | 11.11% | 153 | 13.81% | 345 | 13.22% |
| `sadness` | 683 | 6.85% | 111 | 10.02% | 208 | 7.97% |
| `disgust` | 271 | 2.72% | 22 | 1.99% | 68 | 2.61% |
| `fear` | 268 | 2.69% | 40 | 3.61% | 50 | 1.92% |

Because `neutral` makes up nearly half the dataset while `fear` and `disgust` are under 3% (**17.5× imbalance**), unweighted cross-entropy collapses toward predicting `neutral`, whereas harsh inverse-frequency weighting severely hurts `neutral` recall.

![Emotion class distribution across splits](../results/eda/class_distribution.png)

### 3.3 Recording Duration & Outliers

| Split | Min (s) | p5 (s) | Median (s) | Mean (s) | p95 (s) | p99 (s) | Max (s) | `< 0.25 s` | `< 0.5 s` | `> 20 s` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 0.064 | 0.661 | 2.475 | 3.142 | 7.936 | 11.787 | 41.05 | 130 | 306 | 7 |
| **Dev** | 0.064 | 0.661 | 2.443 | 3.123 | 7.607 | 11.908 | 28.54 | 17 | 38 | 2 |
| **Test** | 0.128 | 0.661 | 2.603 | 3.397 | 7.765 | 11.392 | **304.96** | 39 | 82 | 2 |

- **Median clip length is ~2.5 s.** The 20-second cap truncates 7 train, 2 dev, and 2 test clips. The 16-second cap used in fine-tuning truncates 17 train (before random cropping), 4 dev, and 5 test clips.
- **Two extreme test-set subtitle outliers** were identified: `dia38_utt4.mp4` (`joy`, **304.96 s** for *"Oh it's great, it's a role on"*) and `dia220_utt0.mp4` (`disgust`, **235.07 s** for *"What's that smell?"*). They are kept in `test` and truncated at inference.
- **Ultra-short clips (`0.064–0.22 s`)** yield as few as 3–10 Wav2Vec2 frames; a SpecAugment guard was added to `AudioEncoder` so batches shorter than `0.25 s` do not crash Wav2Vec2's built-in time masking (`mask_time_length = 10`).

![Recording duration distribution](../results/eda/duration_distribution.png)

### 3.4 Signal-Level Acoustic Properties & Waveforms
Simple utterance-level features overlap across the seven emotions. Median RMS energy spans about **1.4 dB**. Some example spectrograms contain studio laughter and background noise. Those observations motivate using richer speech features. Section 5.6 reports the experiment that added acoustic descriptors to the learned features.

![Acoustic features by emotion](../results/eda/acoustic_features_by_emotion.png)

![Representative waveforms and spectrograms per emotion](../results/eda/waveforms_spectrograms.png)

### 3.5 Data Quality Flags & Speaker Overlap
1. **Conflicting-label duplicates:** The audit detected **40 exact PCM duplicate groups**, **22** of which carry contradictory emotion labels (e.g., duplicated *Friends* scenes `dia312` vs. `dia698`, where identical audio for *"You still love me?"* was labeled `sadness` in one copy and `anger` in the other).
2. **Duration mismatches:** All **115 flagged mismatches** have `WAV > CSV`—**113 in `test`**, **2 in `train`**, and **0 in `dev`** (+0.5 s to +5.3 s extra audio around the annotated subtitle timestamps). *(Important note for Jana's Whisper branch: test transcripts on these 113 clips may contain extra words.)*
3. **Speaker overlap (benchmark caveat):** The top 10 *Friends* characters account for **85.0% of train**, **87.7% of dev**, and **84.9% of test** (`33/47` dev speakers and `69/100` test speakers appear in train). Thus, MELD is **dialogue-disjoint, not speaker-independent**.

![Duration mismatches](../results/eda/duration_mismatches.png)

![Top-10 speaker distribution across splits](../results/eda/speaker_distribution.png)

### 3.6 Preprocessing Decisions & Justification
- **Keep:** Mono 16 kHz PCM16 conversion via FFmpeg, `Wav2Vec2FeatureExtractor` per-utterance zero-mean/unit-variance normalization (`do_normalize=True`), length-bucketed dynamic batching, and `16–20 s` truncation cap.
- **Padding ablation:** Passing an explicit sample-level `attention_mask` in [`src/audio/audio_encoder.py`](../src/audio/audio_encoder.py) improved cosine similarity to unpadded outputs from **0.578 to 0.705** at frame level and **0.644 to 0.812** after pooling on one two-clip MELD batch. The baseline ablation in §5.1 shows no corresponding increase in test macro F1 for the unweighted linear head. All runs exclude padded frames when pooling.
- **Intentionally avoided:** Offline RMS/peak normalization (erased anyway by `do_normalize=True`), aggressive silence trimming or laugh-track removal (risks removing emotional cues and destroying `< 0.5 s` clips), and modifying `dev`/`test` splits.

---

## 4. Model Architecture

### 4.1 Audio Encoder (`src/audio/audio_encoder.py`)
The upgraded encoder wraps `facebook/wav2vec2-base` (12 Transformer layers, hidden size `768`, 7-layer CNN feature extractor) with three key improvements over the initial baseline:
1. **Explicit padding mask** passed into the Transformer encoder; outputs a boolean `frame_mask` of shape `(B, T)` (`True` = valid frame) via `_get_feature_vector_attention_mask`.
2. **`WeightedLayerSum` (all 13 hidden states):** Applies per-layer `LayerNorm` and combines the encoder input state and outputs from Transformer layers 1–12 using learnable softmax weights. It returns frame embeddings of shape **`(B, T, 768)`**.
3. **Selective layer unfreezing (`unfreeze_top_layers(n)`):** Keeps the CNN feature extractor, feature projection, and lower Transformer layers frozen and in deterministic `eval()` mode while allowing the top `n` Transformer blocks to adapt during fine-tuning.

### 4.2 Audio-Only Classifier (`src/audio/audio_only.py`)
Supports configurable pooling and head types:
- **Pooling:** `mean` (`768`-d), **`meanstd`** (`1536`-d, concatenates masked temporal mean and standard deviation so emotional bursts aren't averaged away), and `attentive_stats` (`1536`-d, learned per-frame attention weights for weighted mean and std).
- **Classification Head:** `linear` baseline or **`MLP` head**:  
  `LayerNorm(1536) → Dropout(0.3) → Linear(1536, 256) → LayerNorm(256) → GELU → Dropout(0.3) → Linear(256, 7)`

```text
Raw Mono 16 kHz Audio (B, S) + sample_lengths (B,)
        │
        ▼
Wav2Vec2 Base (masked, CNN + 12 Transformer Layers)
        │
        ├──► Learned WeightedLayerSum (all 13 layers, LayerNorm per layer)
        │         │
        │         ├──► [MULTIMODAL HANDOFF] Frame embeddings (B, T, 768) + bool mask (B, T)
        │         ▼
        │    Masked Mean + Std Pooling (B, 1536)
        │         ▼
        │    MLP Head: LN → Drop(0.3) → Linear(256) → LN → GELU → Drop(0.3) → Linear(7)
        │         ▼
        └──► Emotion Logits (B, 7)
```

---

## 5. Experiments, Trials & Results

Runs used an **NVIDIA GeForce RTX 5060 Laptop GPU** and PyTorch `2.9.1+cu128`. The later feature-cache and fine-tuning runs used `bf16` where recorded. The reported test scores are on the **2,610-clip official test split**.

We report **accuracy**, **macro F1** (equal weight per emotion), and **weighted F1** (weight by emotion support). The ensemble search also uses a local **balanced score**, defined as the average of macro and weighted F1.

Checkpoints were selected by dev within each run. The historical cross-configuration test tables are exploratory because multiple variants were compared on test. The updated [ensemble runner](../src/audio/bonus_experiments.py) selects the frozen variant, blend, and calibration on dev and optionally scores one chosen recipe on test. Existing test results predate that change.

### 5.1 Baselines & Effect of Explicit `attention_mask`
*(Frozen Wav2Vec2 Base, Layer 12, mean pooling, linear head, 15 epochs, `AdamW(lr=1e-3)`)*

| Run | Masked | Loss | Test Acc | Test Macro F1 | Test Weighted F1 | Key Behavior |
| --- | :---: | --- | ---: | ---: | ---: | --- |
| `full` | No | Unweighted CE | 0.4954 | 0.1457 | 0.3678 | Neutral recall 96.6%; 0% on `fear`/`sadness`/`disgust` |
| `full_masked` | Yes | Unweighted CE | 0.4939 | 0.1437 | 0.3656 | Same collapse toward `neutral` |
| `balanced_masked` | Yes | Full inverse-freq | 0.2720 | 0.2065 | 0.3016 | Harsh weights (`5.3×` fear vs `0.3×` neutral) destroyed `neutral` recall (27.7%) |

### 5.2 Systematic Class-Weighting Study (14 Methods, 3-Seed Mean)
To fix the harsh weighting without re-encoding for 15 minutes per trial, masked frozen features were cached once to disk (`bf16` dynamic batching). Every method was tested for 30 epochs across 3 seeds (`42, 123, 2026`) on the same linear head:

| Method | Test Acc | Test Macro F1 | Test Weighted F1 | Balanced Score | Neutral Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `none` (unweighted CE) | 0.4955 | 0.1641 | 0.3862 | 0.2752 | 0.937 |
| `inv_freq` (harsh baseline) | 0.2997 | 0.2167 | 0.3319 | 0.2743 | 0.342 |
| `inv_freq_pow0.75` | 0.4211 | **0.2370** | 0.4111 | 0.3241 | 0.628 |
| `inv_freq_sqrt` | **0.4788** | 0.2266 | **0.4304** | 0.3285 | 0.787 |
| `log_inv` | 0.4393 | 0.2360 | 0.4214 | 0.3287 | 0.655 |
| `effective_num_0.999` | 0.4959 | 0.1999 | 0.4092 | 0.3045 | 0.894 |
| `effective_num_0.9999` | 0.3484 | 0.2303 | 0.3741 | 0.3022 | 0.469 |
| `focal_g2.0` (unweighted) | 0.4976 | 0.1687 | 0.3910 | 0.2799 | 0.936 |
| `logit_adj_tau0.5` | 0.4635 | 0.2284 | 0.4255 | 0.3269 | 0.735 |
| `logit_adj_tau1.0` | 0.2830 | 0.2121 | 0.3173 | 0.2647 | 0.316 |
| `sampler_sqrt` | 0.4600 | 0.2340 | 0.4262 | 0.3301 | 0.723 |
| **`focal_g2.0_sqrt`** | 0.4704 | **0.2324** | **0.4291** | **0.3308** | 0.759 |

**Finding:** `focal_g2.0_sqrt` (focal loss with `γ = 2.0` and normalized square-root inverse-frequency weights) had the highest mean dev macro F1 in the sweep (**0.2532**). Its test result was **0.2324 macro F1** and **0.4291 weighted F1**. Gentler weighting improved these metrics over full inverse-frequency weighting in this comparison.

![Class-weighting tradeoff](../results/class_weight_sweep/tradeoff.png)

![Per-emotion test F1 heatmap by weighting method](../results/class_weight_sweep/per_emotion_f1_heatmap.png)

### 5.3 Task 2: Layer-Wise Probe, Pooling & Head Ablations (3-Seed Mean)
Mean and standard deviation were cached for **all 13 hidden states** (encoder input and Transformer layer outputs) using dynamic length-bucketed batching. This probe combines layer statistics after pooling. The fine-tuned encoder combines frame embeddings before pooling.

**Middle layers scored higher in the frozen probe.** Layer 7 had the highest dev macro F1 among individual layers. The layer 8 versus layer 12 test comparison, with the same linear recipe, improved macro F1 from **0.2262 to 0.2825**, weighted F1 from **0.4266 to 0.4806**, and accuracy from **0.4720 to 0.5114**.

![Emotion recognition performance by Wav2Vec2 layer](../results/task2_ablation/layer_probe.png)

When allowed to learn layer weights freely, **two independent loss functions (`focal_g2.0_sqrt` and `inv_freq_pow0.75`) converged to virtually identical weights**, peaking sharply at **L6 (`0.116–0.118`), L7 (`0.126–0.130`), and L8 (`0.121–0.125`)**, while down-weighting L10–L12 (`0.055–0.058`).

![Learned Wav2Vec2 layer weights](../results/task2_ablation/learned_layer_weights.png)

Selected Task 2 ablation results with `focal_g2.0_sqrt` (40 epochs, cosine decay, 3-seed mean):

| Configuration | Dev Macro F1 | Dev Weighted F1 | Test Acc | Test Macro F1 | Test Weighted F1 | Balanced Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `L12_mean_lin` (old layer) | 0.2479 | 0.4029 | 0.4720 | 0.2262 | 0.4266 | 0.3264 |
| `L7_mean_lin` (best single dev layer) | 0.2924 | 0.4492 | 0.4964 | 0.2810 | 0.4696 | 0.3753 |
| `L8_mean_lin` (best single test layer) | 0.2814 | 0.4471 | **0.5114** | 0.2825 | **0.4806** | 0.3815 |
| `L7_meanstd_lin` (+ std pooling) | 0.2992 | 0.4524 | 0.4968 | 0.2860 | 0.4714 | 0.3787 |
| `unif_all_meanstd_lin` (uniform mean) | 0.2832 | 0.4473 | 0.5036 | 0.2507 | 0.4567 | 0.3537 |
| `w_all_mean_lin` (learned sum) | **0.3125** | 0.4516 | 0.4733 | 0.2880 | 0.4613 | 0.3747 |
| **`w_all_meanstd_mlp_ln` (winner)** | 0.3027 | 0.4454 | 0.4808 | **0.2985** | **0.4696** | **0.3840** |

The focal-loss `w_all_meanstd_mlp_ln` recipe achieved **0.2985 test macro F1** across seeds. The strongest dev macro F1 among the focal-loss ablations came from `w_all_mean_lin` (**0.3125**). The multilayer MLP is a strong historical test result and an exploratory comparison against the baseline.

### 5.4 Task 3: Partial Fine-Tuning Trials (`src/audio/finetune.py`)
All trials kept the CNN feature extractor and lower 6 Transformer blocks frozen while unfreezing the **top 6 Transformer layers (L7–L12, ~42.5M params)**—bringing our winning L7–L8 layers directly into adaptation—using dynamic length-bucketed batching, `bf16`, differential learning rates, linear warmup + cosine decay, gradient clipping, light Gaussian noise, random cropping (`>16 s`), SpecAugment, and early stopping (`patience = 4`):

| Trial | Setup | Best Ep | Dev CE Loss | Test Acc | Test Macro F1 | Test Weighted F1 | Balanced Score | Diagnosis |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **3B** | Joint from ep 1, `meanstd`, `lr=2e-5`, `drop=0.3` | 8 | 1.51 → 1.71 | 0.4670 | 0.2905 | 0.4632 | 0.3768 | **Overfit** (`tr_MF1=0.515`); lifted `joy` (0.337), `sadness` (0.309), `surprise` (0.344) |
| **3C** | 2-stage (3 ep warmup), `attn_stats`, `lr=5e-6`, `drop=0.4`, `ls=0.05` | 7 | 1.53 | 0.4843 | 0.2563 | 0.4569 | 0.3566 | Lower dev and test macro F1 than 3B and 3D with several settings changed together |
| **3D** | 2-stage (3 ep warmup), `meanstd`, `lr=1e-5`, `drop=0.3`, `ls=0.0` | 11 | 1.49 | 0.4793 | 0.2877 | 0.4690 | 0.3784 | Lowest dev CE loss in these three trials. Selected for the fusion handoff |

![Trial 3D training curves](../results/task3_2stage_unfreeze6_meanstd/curves.png)

![Trial 3D test confusion matrix](../results/task3_2stage_unfreeze6_meanstd/confusion_matrix.png)

### 5.5 Overall Audio-Branch Progression

![Audio branch progression across all stages](../results/task4_summary/all_trials_comparison.png)

### 5.6 Exploratory Bonus Ablations, Ensembling & Cross-Backbone Test

The archived Wav2Vec2 bonus run selected the frozen component by its test balanced score, then selected the ensemble blend and calibration on dev. The upstream test selection makes the downstream test scores exploratory. The WavLM table is also an exploratory comparison of multiple recipes on the same test set.

#### A. Quick Wins on `facebook/wav2vec2-base`
| Experiment | Test Acc | Test Macro F1 | Test Weighted F1 | Balanced Score | Takeaway |
| --- | ---: | ---: | ---: | ---: | --- |
| Drop 20 conflicting train dupes (3-seed mean) | 0.4908 | 0.2931 | 0.4711 | 0.3821 | Marginal (+1% acc, −0.005 MF1) |
| Add acoustic side-feats (`RMS/peak/ZCR/lowE/dur`) | 0.4862 | 0.2959 | 0.4715 | 0.3837 | No real gain (already captured by multi-layer features) |
| 3-seed frozen ensemble (raw) | 0.4923 | 0.3090 | 0.4782 | 0.3936 | **+0.011 MF1, +0.009 WF1 free** |
| **`ens_50_froz_50_3d`** (raw, dev-best blend with historically test-selected frozen component) | 0.5015 | **0.3108** | **0.4865** | **0.3987** | Positive F1 for all seven emotions |
| **`ens_50_froz_50_3d` + dev calibration (`τ=+0.10`)** | 0.4831 | **0.3166** | 0.4808 | **0.3987** | **Best Wav2Vec2 Macro F1 (2.2× baseline)** |
| **`ens_40_froz_30_3d_30_3b`** | **0.5107** | 0.3041 | **0.4942** | **0.3992** | **Best Wav2Vec2 Weighted F1 (+12.9 pts)** |

#### B. Bonus Backbone Comparison: `microsoft/wavlm-base-plus` *(100% Frozen)*
We also tried frozen `WavLM-Base+` with the cached-layer classifier. The [saved WavLM metrics](../results/bonus_experiments/wavlm_base_plus.json) cover its three-seed mean. The ensemble rows below are historical exploratory figures from the experiment notes. The saved WavLM metrics do not contain those ensemble runs.

| Model / Ensemble | Dev Macro F1 | Test Acc | Test Macro F1 | Test Weighted F1 | Balanced Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Wav2Vec2-Base` (3-seed ens) | 0.2985 | 0.4912 | 0.3079 | 0.4769 | 0.3924 |
| **`WavLM-Base+` (3-seed mean)** | **0.3465** | 0.4724 | **0.3088** | 0.4705 | 0.3896 |
| **`WavLM-Base+` (3-seed ens)** | **0.3455** | 0.4893 | **0.3221** | **0.4827** | **0.4024** |
| **`50/50 Wav2Vec2 + WavLM` (raw)** | 0.3346 | **0.5080** | 0.3207 | **0.4911** | 0.4059 |
| **`35/65 Wav2Vec2 + WavLM` (raw)** | 0.3312 | 0.5038 | **0.3256** | 0.4900 | 0.4078 |
| **`50/50 + cal_macro` (`τ=+0.05`)** | — | 0.4989 | **0.3255** | **0.4908** | **0.4082** |

The saved three-seed WavLM mean reached **0.3088 test macro F1** and **0.4705 weighted F1**. Its layer weights peak at layer 9. This is evidence for a promising alternative within these experiments.

---

## 6. Final Model Selection & Rationale

### Official Single Model (Project Plan: `facebook/wav2vec2-base`)
- **Architecture:** `WeightedLayerSum` (all 13 layers) + `mean + std` pooling + `MLP(256, LayerNorm, GELU, Dropout 0.3)` + **`focal_g2.0_sqrt`** loss.
- **Final saved checkpoint:** **`Trial 3D`** (`checkpoints/task3_2stage_unfreeze6_meanstd/audio_model.pt`) — two-stage fine-tuning (3 frozen warmup epochs + top 6 Transformer layers at `1e-5`).
- **Why we chose it:** Trial 3D is a complete Wav2Vec2 Base checkpoint that exposes frame embeddings and a padding mask for cross-attention. It had the lowest recorded dev CE loss among the three fine-tuning trials (1.49), and its own best epoch was selected by dev macro F1. Its test scores were **0.4690 weighted F1, 0.2877 macro F1, and 47.9% accuracy**. Trial 3B had slightly higher test macro F1 (0.2905). The choice of Trial 3D is for the team handoff, with the frozen and ensemble comparisons retained in §5.

### Multimodal comparison

Evaluate **audio-only**, **text-only**, and **audio + text** on the same audited clip IDs. Use each model's dev results to select its configuration before final test reporting. Report accuracy, macro F1, weighted F1, and per-emotion recall or F1. The audio checkpoint and padding contract were checked locally with official transcript rows and synthetic attention queries. Text-model and fusion results require the team integration.

---

## 7. Within-Project Reference

On this project's test cohort, predicting neutral for every clip gives **48.1% accuracy**. The original frozen baseline got **49.5% accuracy and 0.1457 macro F1**. Trial 3D achieved **0.2877 macro F1** and lower overall accuracy (**47.9%**). These two metrics capture the trade-off between recognizing the full set of emotions and getting more individual clips right. Comparisons with published work require matching inputs, split rules, and metrics.

---

## 8. Limitations & Multimodal Integration Notes

- **Rare-class errors:** Trial 3D correctly identified **0 of 50 fear clips** and **1 of 68 disgust clips** on test. The small training counts and noisy recordings are plausible contributors. The multimodal comparison can show whether text helps on those classes.
- **Speaker-dependent benchmark:** Because ~85% of utterances come from the same 10 *Friends* actors across all splits, results reflect performance on dialogue-disjoint conversations rather than completely unseen speakers.
- **Multimodal handoff contract:** See [`docs/AUDIO_HANDOFF.md`](AUDIO_HANDOFF.md) for full integration instructions. Most critically:
  - Trial 3D outputs frame embeddings of shape `(B, T, 768)` with its saved layer mixture.
  - Mask polarity: `frame_mask` uses **`True` = valid frame**, so PyTorch's `nn.MultiheadAttention` requires **`key_padding_mask=~frame_mask`**.

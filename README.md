<div align="center">

# MiniGenie

**A small-scale PyTorch reimplementation of the Genie world-model pipeline: an FSQ video tokenizer, an unsupervised latent action model and a MaskGIT dynamics model, trained on 64×64 retro-game footage.**

![Python](https://img.shields.io/badge/python-%E2%89%A53.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-experimental-orange)

Inspired by [*Genie: Generative Interactive Environments*](https://arxiv.org/abs/2402.15391) (Bruce et al., 2024) · data and defaults derived from [TinyWorlds](https://github.com/AlmondGod/tinyworlds)

</div>

> **Status: research prototype.** All three stages train end to end, and checkpoints exist for two datasets. An action-conditioned rollout runs on a laptop CPU. No quantitative generation metrics exist yet. The 16 discovered latent actions have not been mapped to game controls. See [Results](#experimental-results) and [Limitations](#limitations-and-known-issues) before drawing conclusions.

<p align="center"><img src="rollout.gif" width="256" alt="Headless rollout produced by scripts/simulate_rollout.py"></p>

---

## Contents

1. [Overview](#overview)
2. [Research background](#research-background)
3. [Current capabilities](#current-capabilities)
4. [Architecture](#architecture)
5. [Model internals](#model-internals)
6. [Data pipeline](#data-pipeline)
7. [Training workflow](#training-workflow)
8. [Inference and generation](#inference-and-generation)
9. [Experimental results](#experimental-results)
10. [Hardware and performance](#hardware-and-performance)
11. [Setup](#setup)
12. [Project structure](#project-structure)
13. [Technology stack](#technology-stack)
14. [Reproducibility](#reproducibility)
15. [Limitations and known issues](#limitations-and-known-issues)
16. [References](#references)

---

## Overview

MiniGenie reproduces the **three-component structure** of DeepMind's Genie at a scale that trains on a single consumer GPU:

| Genie component | MiniGenie implementation | Params (current config) |
|---|---|---|
| Video tokenizer (ST-ViViT VQ-VAE) | `VideoTokenizer`: Space-Time Transformer encoder/decoder with an FSQ bottleneck | 805,221 |
| Latent action model (LAM) | `LatentActionModel`: infers one of 16 discrete actions per frame transition, with no action labels | 565,666 |
| Dynamics model (MaskGIT) | `DynamicsModel`: masked-token transformer that predicts next-frame tokens, FiLM-conditioned on the latent action | 468,093 |

The total is **≈1.84 M parameters**. Genie's largest model has 11 B. This is a **simplified reimplementation, not a faithful reproduction**. It keeps the decomposition and training order: tokenizer, then LAM, then dynamics. It also keeps the key idea that the controls are learned from unlabeled video. Many details differ; see [Differences from Genie](#differences-from-genie).

**What the code demonstrates today:**

- A video tokenizer that compresses 64×64 frames into a 16×16 grid of tokens from a 1,024-entry codebook, with visually close reconstructions.
- A LAM that assigns discrete codes (0–15) to frame transitions from pixels alone.
- A dynamics model that predicts the next frame's tokens from the context frames plus a chosen action index. A rollout loop feeds those predictions back in autoregressively, and pygame, Gradio and headless-GIF front ends drive it.

**What it does not yet demonstrate:** that the latent actions correspond to consistent, human-meaningful controls (such as steer left or right), or any measured rollout quality.

### Video generation vs. world model vs. interactive environment

- A **video generation model** samples future frames from past frames alone. The user cannot steer it.
- A **world model** learns the transition `p(x_{t+1} | x_{≤t}, a_t)`, so outputs depend on an action.
- An **interactive generative environment** (Genie's term) is a world model whose action space was *learned* from unlabeled video and is exposed to a user step by step.

MiniGenie implements the third pipeline structurally. Its dynamics model does respond to the action input: with the same context, different action indices change 11–52% of the predicted tokens (measured below). Whether those responses form a coherent control scheme has not been established.

---

## Research background

Genie trains three models in sequence on unlabeled video:

1. **Video tokenizer.** It maps each frame to discrete tokens, so later stages work on a compact discrete space instead of pixels.
2. **Latent action model.** An encoder sees frames `x_{1:t}` and `x_{t+1}` and outputs a small discrete code `a_t`. A decoder must reconstruct `x_{t+1}` from history plus `a_t`. The bottleneck is tiny (Genie uses 8 codes), so `a_t` is forced to capture *what changed* rather than the frame contents. At inference the encoder is discarded and a user picks `a_t` directly.
3. **Dynamics model.** A MaskGIT-style bidirectional-within-frame, causal-across-time transformer predicts the tokens of `x_{t+1}` from past tokens and `a_t`.

All three Genie models share a **Space-Time (ST) Transformer** backbone. Each block applies spatial attention within a frame, then causal temporal attention at each patch position, then a feed-forward layer. That costs `O(T·P² + P·T²)` instead of `O((T·P)²)`. MiniGenie uses this backbone in every component.

Other techniques used directly by the code:

- **FSQ** (Finite Scalar Quantization, Mentzer et al., 2023) instead of VQ-VAE codebooks.
- **MaskGIT** (Chang et al., 2022) for masked training and iterative confidence-based decoding.
- **FiLM** (Perez et al., 2018) for action conditioning.
- **RMSNorm** and **SwiGLU** feed-forward layers.

---

## Current capabilities

| Capability | Status | Evidence |
|---|---|---|
| Loading cached frame datasets (`.h5`) with temporal subsampling and train/val split | **Implemented** | [`datasets/loaders/base_dataset.py`](datasets/loaders/base_dataset.py) |
| Downloading prebuilt `.h5` caches from Hugging Face | **Implemented** | [`scripts/download_data.py`](scripts/download_data.py) |
| Raw video → frame cache conversion | **Not implemented** (relies on prebuilt caches) | none |
| Space-Time Transformer (spatial + causal temporal attention) | **Implemented** | [`tokenizer/st_transformer.py`](tokenizer/st_transformer.py) |
| FSQ video tokenizer (encode / quantize / decode) | **Implemented, trained** | `checkpoints/video_tokenizer/` |
| Unsupervised latent action model (16 codes) | **Implemented, trained** | `checkpoints/action_tokenizer/` |
| Anti-collapse variance penalty for LAM | **Implemented** | `lam/latent_action_model.py` |
| Anti-collapse entropy penalty for LAM | **Implemented but has no effect on training** (no gradient path; see [issues](#limitations-and-known-issues)) | verified by probe |
| MaskGIT dynamics model with action FiLM conditioning | **Implemented, trained** | `checkpoints/dynamics/` |
| Single-step next-frame generation (iterative MaskGIT decoding) | **Implemented** | `DynamicsModel.generate` |
| Autoregressive multi-step rollout with sliding context | **Implemented** | [`inference/rollout.py`](inference/rollout.py) |
| Interactive play (pygame / Gradio / headless GIF) | **Implemented** (actions not mapped to controls) | `scripts/play*.py`, `scripts/simulate_rollout.py` |
| Semantic mapping of latent actions to controls | **Not done** (key maps are labelled placeholders) | `scripts/play.py` |
| Diagnostic scripts (action usage, motion magnitude, tokenizer motion preservation) | **Implemented** | `tests/inspect_*.py` |
| Quantitative evaluation (PSNR/SSIM/FVD, controllability Δ-PSNR) | **Planned / absent** | none |
| Mixed precision, grad accumulation, distributed training | **Not implemented** | none |

---

## Architecture

```mermaid
flowchart LR
    subgraph Data
        H5["frames.h5<br/>uint8 [N,64,64,3]"] --> DS["FrameCacheDataset<br/>skip=8, T=6, scale to [-1,1]"]
    end
    DS -->|"x: [B,6,3,64,64]"| ENC

    subgraph VT["Video Tokenizer (stage 1)"]
        ENC["Encoder<br/>PatchEmbed 4x4 + PE + STT x6<br/>to latent_dim=5"] --> FSQ["FSQ<br/>4 levels x 5 dims<br/>1024 codes"]
        FSQ --> DEC["Decoder<br/>Linear + PE + STT x6<br/>PixelShuffle head"]
    end

    FSQ -->|"z_q: [B,6,256,5]"| EMB["VT decoder.latent_embed<br/>[B,6,256,64]"]

    subgraph LAM["Latent Action Model (stage 2)"]
        EMB --> AENC["Action encoder<br/>STT x4 over (t,t+1) pairs<br/>mean-pool, Linear to 2"]
        AENC --> AFSQ["FSQ 4 levels x 2 dims<br/>16 actions"]
        AFSQ --> ADEC["Action decoder (train only)<br/>first frame + MASK tokens<br/>FiLM-STT x4"]
    end

    subgraph DYN["Dynamics Model (stage 3)"]
        DIN["MaskGIT input<br/>z_q with masked tokens"] --> DST["Linear + PE<br/>FiLM-STT x6"]
        DST --> HEAD["LayerNorm + Linear<br/>logits over 1024 codes"]
    end

    FSQ -->|"z_q"| DIN
    AFSQ -->|"a_q: [B,5,2], null-padded to [B,6,2]"| DST
    HEAD -->|"predicted tokens to FSQ centres"| DEC
    DEC -->|"x_hat: [B,T,3,64,64]"| OUT["Frame / GIF / UI"]
```

| Component | Responsibility | Input → Output | Source |
|---|---|---|---|
| `FrameCacheDataset` | Slice overlapping, frame-skipped clips from an `.h5` cache | `.h5` → `[T,3,64,64]` in `[-1,1]` | `datasets/loaders/` |
| `VideoTokenizer` | Learn a discrete per-patch representation of frames | `[B,T,3,64,64]` ↔ `[B,T,256,5]` / tokens `[B,T,256]` | `tokenizer/video_tokenizer.py` |
| `LatentActionModel` | Infer a discrete action per transition, without labels | `[B,T,256,64]` → actions `[B,T-1,2]` (index ∈ [0,16)) | `lam/latent_action_model.py` |
| `DynamicsModel` | Predict next-frame tokens given past tokens and actions | `[B,T,256,5]` + `[B,T,2]` → logits `[B,T,256,1024]` | `dynamics/dynamics_model.py` |
| `RolloutState` | Sliding-window autoregressive stepping | action index → next frame `[B,3,64,64]` | `inference/rollout.py` |
| `load_pretrained_models` | Build all three models from YAML and load the frozen `best.pt` checkpoints | config path → models + index→latent helpers | `inference/model_loader.py` |

The VT decoder is reused at inference to render predicted tokens. Only the LAM **encoder** and **quantizer** are used after stage 2: during dynamics training they label transitions. At play time the user supplies the action index directly, and the LAM is not consulted.

---

## Model internals

Notation follows the code: `B` batch, `T` frames, `P = (64/4)² = 256` patches, `E` embed dim, `L` latent dim, `A` action dim.

### Shared backbone: `STTransformer`

[`tokenizer/st_transformer.py`](tokenizer/st_transformer.py) stacks `num_blocks` blocks operating on `[B,T,P,E]`:

```
x = x + SpatialAttn(RMSNorm(x))     # reshape (B·T, P): full attention among the 256 patches of a frame
x = x + TemporalAttn(RMSNorm(x))    # reshape (B·P, T): causal (upper-triangular -inf mask) across frames
x = x + SwiGLU(Norm(x))             # Norm = RMSNorm, or FiLM-RMSNorm when a condition is given
```

- Attention uses explicit `softmax(QKᵀ/√d)V` (no fused or Flash kernel), with no dropout and no attention bias.
- **Temporal attention is causal in every model**, including the tokenizer encoder and decoder. Each frame's tokens depend only on the current and earlier frames. `tests/test_dynamics.py` verifies this numerically: perturbing frames 2+ leaves logits for frames 0–1 unchanged.
- SwiGLU hidden width is `⌊2·hidden_dim/3⌋` (170 for `hidden_dim=256`).
- **FiLM conditioning** ([`tokenizer/norms.py`](tokenizer/norms.py)) is applied **only to the FFN norm**: `FiLM(x, c) = RMSNorm₀(x)·(1+γ(c)) + β(c)`, where `[γ, β] = W c` is zero-initialised (identity at init). The condition `c` is per-frame `[B,T,·]` and broadcasts over patches.
- Positional encodings are fixed sinusoids: a 2-D spatial encoding (half the channels for rows, half for columns), `[1,P,E]`, plus a 1-D temporal encoding `[1,T,1,E]` of length `max_frames=16`.

### Stage 1: Video tokenizer

[`tokenizer/video_tokenizer.py`](tokenizer/video_tokenizer.py), config [`configs/video_tokenizer.yaml`](configs/video_tokenizer.yaml) (`E=64, heads=8, hidden=256, blocks=6, L=5, bins=4`).

```
x [B,T,3,64,64] ─Conv2d(3→64, k=4, s=4)→ [B,T,256,64] ─+PE─ STT×6 ─RMSNorm─Linear(64→5)→ z [B,T,256,5]
z ─FSQ→ ẑ [B,T,256,5]
ẑ ─Linear(5→64)─+PE─ STT×6 ─Linear(64→3·4·4)─pixel-shuffle→ x̂ [B,T,3,64,64]
```

**FSQ** ([`tokenizer/fsq.py`](tokenizer/fsq.py)) with `K = num_bins = 4`:

$$
\tilde z = \tanh(z),\quad
i_d = \min\!\Big(\big\lfloor \tfrac{\tilde z_d+1}{2}K \big\rfloor,\ K-1\Big),\quad
\hat z_d = \frac{2(i_d+0.5)}{K} - 1 \in \{-0.75,-0.25,0.25,0.75\}
$$

The forward pass returns `z̃ + sg(ẑ − z̃)` (straight-through estimator). The token index is `Σ_d i_d·K^d ∈ [0, 1024)`. The inverse mapping (`build_index_to_latents_fn`, duplicated in `scripts/train_dynamics.py` and `inference/model_loader.py`) decomposes the index back into bin centres. `tests/test_rollout.py` checks the round trip.

**Loss:** `L_VT = MSE(x̂, x)` on `[-1,1]`-scaled pixels. There is no perceptual, adversarial or commitment term (FSQ needs none).

### Stage 2: Latent action model

[`lam/latent_action_model.py`](lam/latent_action_model.py), config [`configs/action_tokenizer.yaml`](configs/action_tokenizer.yaml) (`E=64, blocks=4, A=2, bins=4` → 16 actions).

**Input:** the LAM does not see pixels. It receives the frozen tokenizer's quantized latents lifted back to `E` dimensions by the **VT decoder's** first layer: `z_emb = VT.decoder.latent_embed(ẑ)  # [B,T,256,64]`.

**Encoder.** For each adjacent pair `(t, t+1)`, it runs `[B·(T−1), 2, 256, 64]` through an STT×4. It then mean-pools over patches to `[·,2,64]`, flattens to `[·,128]` and applies `Linear → 2`. The result is `a [B,T−1,2]`, followed by FSQ (4 levels, 2 dims) → `â`.

**Decoder (training only).** The sequence is `[z_emb₁, MASK, …, MASK]` (`[B,T,256,64]`), with a learned mask token. The per-frame condition is `[0, Linear(â₁), …, Linear(â_{T−1})]` (`[B,T,64]`), and the decoder is an FiLM-STT×4. Because only frame 1 is given, every later frame must be reconstructed from the first frame plus the chain of actions.

**Loss:**

$$
\mathcal L_{LAM} = \underbrace{\text{MSE}(\hat z_{2:T}, z_{2:T})}_{\text{recon}}
+ \lambda_{var}\,\text{ReLU}\big(\tau - \overline{\text{Var}_{batch}(a)}\big)
+ \lambda_H\big(\log 16 - H(\hat p)\big)
$$

The config values are `λ_var = 500`, `τ = 0.05` (variance computed on the *pre-tanh* encoder output) and `λ_H = 10`. `p̂` is the empirical histogram of action indices in the batch. **That histogram is built with `floor`/`scatter_add` and is not differentiable**, so the entropy term adds a constant to the reported loss and no gradient (see [issues](#limitations-and-known-issues)).

### Stage 3: Dynamics model

[`dynamics/dynamics_model.py`](dynamics/dynamics_model.py), config [`configs/dynamics.yaml`](configs/dynamics.yaml) (`E=64, blocks=6, max_frames=16`).

**Inputs.** FSQ latent vectors `ẑ [B,T,256,5]` (floats, not indices) and the action conditioning `c [B,T,2]`. `c` is the LAM's quantized action vector with a zero "null" action prepended for frame 0, so frame `t` is conditioned on the action that led into it. `c` drives FiLM directly (`condition_dim = A = 2`).

**Training (MaskGIT).**

1. Sample `r ~ U(0.5, 1.0)` once per batch and mask each `(b,t,p)` independently with probability `r`.
2. Force one random unmasked "anchor" frame per `(b,p)` column, so temporal attention always sees at least one real token.
3. Replace masked positions with a learned mask vector in latent space, `[1,1,1,5]`.
4. Compute `Linear(5→64) + PE → FiLM-STT×6 → LayerNorm → Linear(64→1024)`.
5. Take cross-entropy against the tokenizer's indices, **averaged over masked positions only**.

Masking covers all `T` frames, not just the last one. Causal temporal attention keeps predictions for frame `t` from depending on later frames.

**Inference (`generate`).** This method appends `horizon` fully masked frames (always `horizon=1` in this repo). Each of `S = 12` steps does the following:

- Run a full forward pass.
- Take each position's max-probability token: argmax, or categorical sampling if `temperature > 0`.
- Commit the most confident still-masked positions, up to a cumulative target of `N·(e^{k s/S}−1)/(e^k−1)` with `k = 5` and `N = 256`. Each step commits at least `N/16 = 16`, and the last step commits the rest.
- Convert committed indices back to FSQ bin centres and write them into the input.

Committed tokens are never re-masked.

---

## Data pipeline

```
HF dataset AlmondGod/tinyworlds  ─download_data.py→  datasets/<name>/<name>_frames.h5   ('frames': uint8 [N,H,W,3])
   → FrameCacheDataset.__init__: drop first load_start_index frames, split 90/10 by time, load split into RAM
   → __getitem__(i): frames[i : i+T·skip : skip] → float [T,3,H,W] → bilinear resize to 64 if needed → x/127.5 − 1
   → DataLoader(batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True) → [B,T,3,64,64]
```

| Setting ([`configs/data.yaml`](configs/data.yaml)) | Value | Notes |
|---|---|---|
| `dataset` | `pole_position` | Also supported: `zelda`, `sonic` (loader classes exist). `download_data.py` also lists `pong`/`picodoom`, which have no loader. |
| `seq_len` | 6 | frames per clip |
| `frame_skip` | 8 | each clip spans 48 raw frames. The native FPS of the cache is unknown (the config comment says so). |
| `frame_size` / `patch_size` | 64 / 4 | 16×16 patch grid |
| `load_start_index` | zelda 1000, sonic 100, pole_position 100 | skips intro frames |
| `train_frac` | 0.9 | **contiguous temporal split**: the last 10% of frames form the validation set |
| `batch_size` (data.yaml) | 32 | used only by `visualize_batch.py`; training uses the per-stage `batch_size` (16) |

**Facts about the local Pole Position cache** (checked against the file): `datasets/pole_position/pole_position_frames.h5` holds `frames` of shape `(5385, 64, 64, 3)` uint8, already 64×64, with no attributes. It is committed to the repository (17 MB) even though `.gitignore` lists `*.h5`. With the settings above this gives **4,708 training clips and 481 validation clips**. Clips start at every frame offset (stride 1), so they overlap heavily: the number of *distinct* frames is about 4.7 k train and 0.5 k val.

There is **no action-label data and no augmentation**. Raw-video decoding is not part of this repo: the loader consumes prebuilt caches only. The data-loading code does not set a random seed.

`scripts/visualize_batch.py --dataset <name>` is a sanity-check step. It asserts shape and range and writes `batch_check_<name>.png`; the committed `batch_check_zelda.png` came from an earlier Zelda run.

---

## Training workflow

Training runs in three **separate stages**, each with a frozen predecessor:

```mermaid
flowchart TD
    A["scripts/train_video_tokenizer.py"] -->|"checkpoints/video_tokenizer/best.pt"| B["scripts/train_action_tokenizer.py<br/>(VT frozen)"]
    B -->|"checkpoints/action_tokenizer/best.pt"| C["scripts/train_dynamics.py<br/>(VT + LAM frozen)"]

    subgraph ITER["One iteration (each stage)"]
        L1["DataLoader: x [16,6,3,64,64] on device"] --> L2["Frozen predecessors under no_grad:<br/>VT encode + FSQ, LAM encoder + FSQ"]
        L2 --> L3["Forward the trainable model, compute loss"]
        L3 --> L4["zero_grad, backward,<br/>clip_grad_norm 1.0"]
        L4 --> L5["AdamW step, LambdaLR step<br/>(500 warmup steps, then cosine to 0)"]
        L5 --> L6["tqdm postfix every log_every=50 steps"]
    end

    ITER --> E["End of epoch: full validation pass"]
    E --> V["Every vis_every epochs: PNG in checkpoint_dir/visualizations/"]
    E --> S["Every save_every=5 epochs: epoch_NNNN.pt<br/>(model, optimizer, scheduler, losses, config)"]
    E --> BEST["If val loss improved: best.pt<br/>(model, epoch, val_loss, config)"]
```

### Shared training settings (all three stage configs)

| Setting | Value |
|---|---|
| Optimizer | AdamW, `lr = 3e-4`, `weight_decay = 0.01` (applied to all parameters, including norms) |
| Schedule | Linear warmup over 500 steps, then cosine decay to 0 over `epochs × len(train_loader)` steps |
| Batch / clip | 16 clips × 6 frames |
| Epochs | 40 |
| Gradient clipping | global L2 norm 1.0 |
| Precision | FP32 only: no AMP, no `torch.compile` |
| Gradient accumulation | none |
| Device | single device: `cuda` if available, else `cpu`. No DDP/FSDP. |
| Seeds | **not set** in any training script |

Per-stage specifics:

- **VT:** loss = pixel MSE. Each epoch it logs train/val loss and **codebook usage** (unique tokens in 4 val clips out of 1,024).
- **LAM:** logs total/recon/var/entropy losses and the **number of distinct action codes** used over the full validation set. Visualizations decode the LAM's predicted embeddings through the VT decoder.
- **Dynamics:** logs masked-token CE and accuracy. Accuracy needs an extra unmasked forward pass per step. Validation also applies random masking (`training=True`), so val loss is stochastic. Every 10 epochs it generates frame `t=2` from 2 context frames.

### Commands

All scripts add the repository root to `sys.path`; run them from the repository root, because config paths are relative.

```bash
# 0. sanity-check data (writes batch_check_pole_position.png)
python scripts/visualize_batch.py --dataset pole_position

# 1-3. train in order
python scripts/train_video_tokenizer.py   [--config configs/video_tokenizer.yaml] [--dataset D] [--epochs N] [--batch_size B] [--lr LR] [--resume PATH]
python scripts/train_action_tokenizer.py  [--config configs/action_tokenizer.yaml] [same overrides]
python scripts/train_dynamics.py          [--config configs/dynamics.yaml]         [same overrides]
```

- Checkpoints go to `checkpoint_dir` from each stage config (`checkpoints/{video_tokenizer,action_tokenizer,dynamics}/`).
- **Resume** with `--resume checkpoints/<stage>/epoch_NNNN.pt`. It restores model, optimizer, scheduler and epoch. `best.pt` does **not** contain optimizer or scheduler state and cannot be used with `--resume`.
- `--dataset` changes only the training data. The downstream configs still point at `checkpoints/...` paths, so to train on another game, edit `checkpoint_dir` and the `*_ckpt` paths too.
- If a predecessor checkpoint fails to load, stages 2 and 3 print `WARNING ... Using random weights` and **continue training**. Check the log for that line.

Logging goes to stdout and tqdm only. There is no TensorBoard, W&B or CSV log. The per-epoch losses that survive are those stored inside the checkpoints.

---

## Inference and generation

### Lifecycle

```mermaid
sequenceDiagram
    participant U as User / script
    participant ML as model_loader
    participant DS as Val dataset
    participant R as RolloutState
    participant VT as VideoTokenizer
    participant D as DynamicsModel

    U->>ML: load_pretrained_models("configs/rollout.yaml")
    ML-->>U: VT, LAM, Dynamics (eval, frozen) + index-to-latent fns
    U->>DS: val_ds[clip_idx], [1,6,3,64,64]
    U->>R: reset(clip)
    R->>VT: encoder + FSQ
    VT-->>R: latent_buffer [1,6,256,5], action_buffer = zeros [1,5,2]
    loop each user action a in 0..15
        U->>R: step(a)
        R->>R: a to FSQ centres [1,1,2], cond = [0, action_buffer, a] [1,7,2]
        R->>D: generate(latent_buffer, cond, steps=12, horizon=1)
        loop 12 MaskGIT steps
            D->>D: forward, take confident tokens, write their FSQ centres
        end
        D-->>R: [1,7,256,5]
        R->>R: slide windows (keep last 6 frames, last 5 actions)
        R->>VT: decoder(new frame only, T=1)
        VT-->>U: frame [1,3,64,64] and HxWx3 numpy in [0,1]
    end
```

Key properties:

- **Seeding:** generation always starts from a real validation clip encoded by the VT, not from a text prompt or an image outside the dataset.
- **Action input:** an integer 0–15, converted to the 2-D FSQ bin-centre vector the LAM would have produced. The LAM network itself is not used.
- **Autoregressive:** each generated frame's latents enter the 6-frame context for the next step. `temperature: 0.0` (the default in `configs/rollout.yaml`) makes rollouts deterministic for a given seed clip and action sequence.
- **Frame prediction vs. video generation:** the model only ever predicts *one* next frame per call (`horizon=1`). Multi-frame video comes from repeated stepping.

### Front ends

| Command | What it does | Requirements |
|---|---|---|
| `python scripts/simulate_rollout.py --actions 9 9 14 14 --output demo.gif --fps 10` | Headless: decodes the 6 context frames, applies the action list and writes a GIF. Defaults: actions `9 9 9 14 14 14`, `rollout.gif`, 10 fps. | matplotlib (Pillow writer) |
| `python scripts/play.py [--config ...] [--cpu]` | pygame window (64×64 upscaled ×8). W/A/S/D/Space → actions 0/1/2/3/4, R = next seed clip, Esc/Q = quit. Steps only on key press. | `pygame`, a display |
| `python scripts/play_web.py` | Gradio UI with Left/Right/Up/Down/Idle buttons → actions 0/1/2/3/**0**. Launches with `share=True`, which creates a **public** Gradio link, bound to `0.0.0.0`. | `gradio` (not in requirements) |

All key and button mappings are **placeholders**. The source says so explicitly, because the LAM's codes have no predefined meaning. Run `python tests/inspect_actions.py` (or `tests/inspect_actions_extended.py`) to see which transitions each code was assigned to. Those scripts write PNGs under `checkpoints/action_inspection*/`.

All three front ends require the three `best.pt` checkpoints from `configs/rollout.yaml`. **Checkpoints are not committed to git** (`*.pt` is ignored), so a fresh clone must train first.

---

## Experimental results

Everything below was read directly from checkpoint files and visualizations in the working tree. No training logs or evaluation reports exist beyond these.

### Runs present

| Directory | Dataset | Model config | Epochs |
|---|---|---|---|
| `checkpoints/` (current) | Pole Position | VT E=64/6 blocks · LAM E=64/4 blocks, entropy term · Dyn E=64/6 blocks · batch 16 | 40 / 40 / 40 |
| `checkpoints_zelda/` (= `checkpoints_backup/checkpoints/`, identical metrics) | Zelda | VT E=32/4 blocks (139 k params) · LAM E=32/2 blocks (72 k) · Dyn E=32/4 blocks (102 k) · batch 32 | 25 / 20 / 20 |

The `.h5` cache for the Zelda run is not present locally. The data settings for either run (`seq_len`, `frame_skip`) were **not saved** in the checkpoints. Only the stage config was saved.

### Recorded losses (Pole Position, current config)

| Stage | Metric | Epoch 5 | Epoch 20 | Epoch 40 | `best.pt` |
|---|---|---|---|---|---|
| Video tokenizer | val pixel MSE (`[-1,1]` scale) | 0.0140 | 0.0073 | 0.0063 | 0.00633 (ep 40) |
| LAM | val total loss (includes constant-like entropy term) | 34.56 | 19.91 | 18.02 | 17.93 (ep 38) |
| LAM | train total loss | 13.94 | 7.28 | 6.63 | n/a |
| Dynamics | val masked-token CE (nats) | 2.284 | 1.869 | 1.820 | 1.816 (ep 32) |
| Dynamics | train masked-token CE | 2.092 | 1.367 | 1.265 | n/a |

How to read these:

- A tokenizer val MSE of 0.0063 on the `[-1,1]` scale corresponds to about 0.0016 MSE on the `[0,1]` scale (≈ 28 dB PSNR if computed per pixel). That figure is **derived, not measured**: no PSNR is computed anywhere in the code.
- The dynamics val CE of 1.82 nats compares with `ln 1024 ≈ 6.93` for a uniform guess. The train–val gap (1.26 vs 1.82) is consistent with the small, heavily overlapping dataset. Validation masking is random, so val CE is noisy.
- LAM losses mix the reconstruction MSE with variance and entropy penalties, so they cannot be compared with the Zelda run (which had no entropy term). The recon/entropy split per epoch was not stored.

### Qualitative observations (inspected, not measured)

- **Tokenizer** (`checkpoints/video_tokenizer/visualizations/recon_epoch_0040.png`): road layout, HUD, player car and kerbs are reconstructed closely. Small, distant objects (opponent cars, roadside signs) come out blurred or partly lost, especially in later frames of a clip.
- **LAM** (`.../action_tokenizer/visualizations/lam_recon_epoch_0040.png`): the decoded predictions for frames 2–6 recover the coarse scene (sky, track shape) but are blocky. They miss small moving objects and drift towards a generic track layout. Frame 1 of each row is noise, which is expected: frame 1 is excluded from the LAM loss.
- **Dynamics** (`.../dynamics/visualizations/dynamics_gen_epoch_0040.png`): from 2 context frames, the generated third frame keeps the scene structure, car and HUD. It loses some lane markings and shows small artifacts near the cloud and horizon.
- **Action usage:** the Pole Position inspection output (`checkpoints/action_inspection_extended/`) contains example sheets for codes 4, 5, 6 and 8–15. Codes 0–3 and 7 have none, which suggests that 11 of 16 codes were used on the sampled validation clips. The console distribution itself was not saved.

### Action sensitivity probe (run while writing this README)

With `checkpoints/*/best.pt`, CPU, temperature 0, and the same 6-frame seed context, I generated the next frame for each action 1–15 and compared it with action 0:

| Seed clip (val index) | Tokens differing from action 0 | Mean abs. pixel diff (`[0,1]`) |
|---|---|---|
| 0 | 23.8% – 52.3% | 0.018 – 0.039 |
| 200 | 11.3% – 38.7% | 0.006 – 0.032 |

The dynamics model is therefore **measurably action-conditioned**. The differences grow roughly with action index, which is consistent with the ordered FSQ embedding of actions. This probe says nothing about whether a given action has a *consistent semantic effect*, such as always steering left.

### Not yet evaluated

The following have not been evaluated: frame-level PSNR/SSIM or FVD for reconstructions and rollouts, long-horizon rollout stability, Genie's controllability metric (ΔₜPSNR), per-action semantic consistency, and comparison with a no-action baseline.

---

## Hardware and performance

**Model size and checkpoint size** (measured):

| Model | Params | `best.pt` | `epoch_*.pt` (with AdamW state) |
|---|---|---|---|
| Video tokenizer | 805,221 | 3.3 MB | 10.0 MB |
| LAM | 565,666 | 2.3 MB | 7.1 MB |
| Dynamics | 468,093 | 1.9 MB | 5.8 MB |

**Where the memory goes (theoretical).** The parameters are tiny; activation memory dominates. It comes from the explicit spatial attention over `P = 256` patches.

- One FP32 attention-weight tensor per spatial layer is `B·T·heads·P²·4 B = 16·6·8·256²·4 ≈ 201 MB`. That tensor, plus the score tensor, is kept for backward in each of the 12 STT blocks of the tokenizer.
- Temporal attention is cheap by comparison (`T = 6`).
- So the tokenizer and dynamics model at batch 16 need **several GB of GPU memory**. The configs halved batch size from 32 to 16 "for VRAM headroom", but no peak-memory figure was recorded.
- Larger frames scale this quadratically in `P`, i.e. with the fourth power of the side length.

**Measured on this machine (4-core CPU, no CUDA):** all three checkpoints load, and `simulate_rollout.py` with 4 actions completes in about 12 s wall time, including model and data loading.

The only reference to T4 timing is a comment in `scripts/play.py` ("Expect ~0.5–3 seconds per frame on a T4 GPU"). It is an expectation, not a recorded benchmark. Lightning AI Studio is mentioned as the intended headless environment. The checkpoints carry no record of the hardware that trained them.

**Constraint-driven design choices visible in the code:**

- 64×64 frames, `T = 6`, and a ≈2 M-parameter total.
- Factorized ST attention instead of full spatiotemporal attention.
- Precomputed `.h5` caches loaded fully into RAM, so there is no video decoding in the data loader.
- Stages trained separately with frozen predecessors, so only one model's optimizer state is resident at a time.
- Batch size reduced to 16.

**Not implemented:** AMP/bf16, gradient checkpointing, gradient accumulation, fused or Flash attention (`F.scaled_dot_product_attention`), multi-GPU. These are the obvious next levers if memory is the bottleneck.

**Inference cost:** each generated frame costs 12 full dynamics forward passes over `T_ctx + 1 = 7` frames, plus one VT decode. Generation is step-on-demand, not real-time. With batch size 1 the per-sample Python loop in `generate` is negligible.

---

## Setup

### 1. Clone

```bash
git clone https://github.com/CherukuriPavanKumar/GENIE.git
cd GENIE
```

The clone includes the Pole Position frame cache (`datasets/pole_position/pole_position_frames.h5`) but **no model checkpoints**.

### 2. Environment

`pyproject.toml` declares `requires-python = ">=3.14"`, and `.python-version` pins `3.14`. The code uses no 3.14-specific features, but only 3.14 has been exercised: the existing environment was built with CPython 3.14 and torch 2.12.1. The dependency declarations are split and incomplete:

| File | Declares |
|---|---|
| `requirements.txt` | torch, torchvision, h5py, numpy, matplotlib, omegaconf, huggingface_hub, tqdm |
| `pyproject.toml` / `uv.lock` | only omegaconf and scipy (the lock does **not** include torch) |
| *undeclared* | `pygame` (`scripts/play.py`), `gradio` (`scripts/play_web.py`); `scipy` is needed by `tests/inspect_tokenizer_motion_preservation.py` and appears only in pyproject |

So `uv sync` alone is **not** sufficient. A working sequence, using uv as the project does:

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install -r requirements.txt scipy
uv pip install pygame      # optional: local interactive play (may need SDL2 dev headers)
uv pip install gradio      # optional: web play
```

Install the PyTorch build matching your CUDA version if the default wheel does not fit; see pytorch.org.

### 3. Verify PyTorch and CUDA

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Everything falls back to CPU automatically. CPU is fine for inference and tests but impractically slow for training.

### 4. Data

```bash
# already present in the repo for pole_position; to (re)download or get other games:
python scripts/download_data.py --dataset pole_position   # default is zelda; choices: zelda sonic pong picodoom pole_position
python scripts/visualize_batch.py --dataset pole_position
```

`download_data.py` fetches `<name>_frames.h5` from the Hugging Face dataset repo `AlmondGod/tinyworlds`. The script's own message warns that the download is multi-GB. I did not re-run the download while writing this README. Only `zelda`, `sonic` and `pole_position` have loader classes and `paths` entries in `configs/data.yaml`.

### 5. Configure

Edit `configs/data.yaml` (dataset, `seq_len`, `frame_skip`) and the per-stage YAMLs. Three constraints:

- `configs/rollout.yaml: context_length` should equal `data.yaml: seq_len`.
- Model dimensions in the stage YAMLs must match the checkpoints you load, because there is no automatic config recovery from checkpoints.
- `seq_len + 1 ≤ max_frames` (16).

### 6. Train → 7. Generate

See [Training workflow](#training-workflow) and [Inference and generation](#inference-and-generation).

### 8. Tests

The tests are plain scripts, not pytest suites. They use randomly initialised small models and need no data or checkpoints:

```bash
python tests/test_video_tokenizer.py   # shapes, token range, STE gradient flow           → passes
python tests/test_dynamics.py          # shapes, mask integrity, causal no-leakage, determinism → passes
python tests/test_rollout.py           # rollout shapes, sliding window, FSQ index roundtrip  → passes
python tests/test_lam.py               # → currently FAILS: unpacks 4 return values, model returns 5
```

The diagnostic scripts (`tests/inspect_actions.py`, `inspect_actions_extended.py`, `inspect_motion_magnitude.py`, `inspect_tokenizer_motion_preservation.py`) need the dataset. All but `inspect_motion_magnitude.py` also need trained checkpoints. They write into `checkpoints/action_inspection*/`.

---

## Project structure

```
GENIE/
├── configs/
│   ├── data.yaml                 # dataset paths, seq_len, frame_skip, split
│   ├── video_tokenizer.yaml      # stage 1 model + training
│   ├── action_tokenizer.yaml     # stage 2 (LAM) model + training
│   ├── dynamics.yaml             # stage 3 model + MaskGIT + training
│   └── rollout.yaml              # inference: checkpoints, context length, decoding
├── tokenizer/                    # shared building blocks + video tokenizer
│   ├── attention.py              # SpatialAttention, causal TemporalAttention
│   ├── st_transformer.py         # STTransformerBlock / STTransformer (+ FiLM path)
│   ├── norms.py                  # RMSNorm, FiLMRMSNorm
│   ├── ffn.py                    # SwiGLU FFN
│   ├── fsq.py                    # FiniteScalarQuantizer
│   ├── patch_embed.py, positional_encoding.py
│   └── video_tokenizer.py        # encoder / decoder / VideoTokenizer
├── lam/latent_action_model.py    # ActionEncoder, ActionDecoder, LatentActionModel
├── dynamics/dynamics_model.py    # DynamicsModel (masked training + MaskGIT generate)
├── datasets/
│   ├── loaders/                  # FrameCacheDataset + Zelda/Sonic/PolePosition subclasses
│   └── pole_position/pole_position_frames.h5
├── inference/
│   ├── model_loader.py           # build + load frozen models, index→FSQ-latent helpers
│   └── rollout.py                # RolloutState (sliding-window stepping)
├── scripts/
│   ├── download_data.py, visualize_batch.py
│   ├── train_video_tokenizer.py, train_action_tokenizer.py, train_dynamics.py
│   └── play.py, play_web.py, simulate_rollout.py
├── tests/                        # test_*.py smoke tests, inspect_*.py diagnostics
├── rollout.gif, linkedin_rollout.gif, batch_check_zelda.png   # sample outputs
└── main.py                       # uv template placeholder (prints a greeting)
```

Untracked local artifacts (ignored by git): `checkpoints/`, `checkpoints_zelda/` and `checkpoints_backup/`, each with `*.pt` files and `visualizations/`.

---

## Technology stack

| Dependency | Role here |
|---|---|
| PyTorch | All models, training loops, inference. `torch.nn` only, no Lightning. |
| torchvision | Listed in `requirements.txt`; not imported by the code |
| h5py | Reading frame caches |
| NumPy | Frame arrays, diagnostics |
| OmegaConf | YAML config loading |
| huggingface_hub | `hf_hub_download` for datasets |
| matplotlib | Reconstruction and generation grids, GIF export (Pillow writer) |
| tqdm | Progress bars and running loss |
| SciPy | Pearson correlation in one diagnostic script |
| pygame *(undeclared)* | Local interactive window |
| Gradio *(undeclared)* | Browser UI for headless servers |
| uv | Environment management (`uv.lock`, `.python-version`) |

---

## Reproducibility

| Aspect | State |
|---|---|
| Configs | YAML per stage; a copy of the **stage** config is stored in every checkpoint. `data.yaml` values are **not** stored, so the `seq_len` and `frame_skip` of past runs cannot be recovered from checkpoints. |
| Seeds | None in training or data loading. Only the test scripts call `torch.manual_seed`. Dynamics masking and validation are stochastic. |
| Data | The Pole Position cache is committed; other caches come from a third-party HF repo with no pinned revision. |
| Dependencies | Split across `requirements.txt` and `pyproject.toml`, with lower bounds only. `uv.lock` does not cover torch. Two runtime deps are undeclared. |
| Checkpoints | Saved every 5 epochs plus `best.pt` (selected on val loss). Not versioned in git. |
| Logs | stdout only; nothing persisted except per-epoch losses inside checkpoints. |
| Comment drift | Some config comments disagree with values: `rollout.yaml` mentions `seq_len=4` (actual 6), `data.yaml` mentions skip 4 (actual 8), and the `PolePositionDataset` default `frame_skip=2` is overridden by config. Trust the values, not the comments. |

---

## Limitations and known issues

### Differences from Genie

| Aspect | Genie (paper) | MiniGenie |
|---|---|---|
| Scale | up to 11 B params, 30 k h of video, 160×90 | ~1.8 M params, ~5 k frames (Pole Position), 64×64 |
| Tokenizer quantizer | VQ-VAE codebook | FSQ (4⁵ = 1,024 implicit codes) |
| LAM input | raw pixels | quantized tokenizer latents embedded by the VT decoder's `latent_embed` |
| LAM encoder context | all past frames + next frame | only the adjacent pair `(t, t+1)` |
| LAM decoder | past frames + action → next frame | **first frame only** + chain of actions → all later frames |
| Action vocabulary | 8 (VQ) | 16 (FSQ 4×4), passed to dynamics as a continuous 2-D vector |
| Action injection | additive embeddings | FiLM on the FFN norm of every block |
| Rollout context | long history | fixed 6-frame sliding window |

### Confirmed implementation issues (found while documenting; not fixed)

1. **The LAM entropy regulariser has no effect on training.** `entropy_loss` is computed from a histogram of `floor`-derived integer indices, so it has `requires_grad=False` (verified). It shifts the reported LAM loss by a near-constant and influences which epoch becomes `best.pt`, but sends no gradient. Only the variance penalty actually counters action collapse.
2. **`tests/test_lam.py` fails.** It expects 4 return values from `LatentActionModel.forward`, which now returns 5.
3. **Rollout conditioning differs from training.** In training only frame 0 gets the zero null action. In `RolloutState.reset` all 5 context transitions get zero, which is out of distribution for the dynamics model.
4. **Rollout decodes each new frame in isolation** (`decoder(new_z_q)`, `T=1`). Training decodes 6-frame sequences through a causally temporal decoder, so per-frame decoding may differ from in-context decoding.
5. **`play_web.py` maps "Idle" to action 0**, the same as "Left". It also launches a public share link by default.
6. **`--resume best.pt` crashes** (`KeyError: 'optimizer'`); only `epoch_*.pt` files are resumable.
7. **Silent random-weight fallback.** Stages 2 and 3 continue with random predecessor weights if checkpoint loading fails.
8. **Package-name collision risk.** The top-level `datasets/` folder has no `__init__.py`. If the Hugging Face `datasets` library is installed in the same environment, `import datasets.loaders` may resolve to it.
9. `main.py` is a template placeholder, and `torchvision` is declared but unused.

### Open research gaps

- Latent actions are not shown to be semantically consistent, and the play key maps are guesses.
- Small single-game dataset with overlapping clips; the dynamics model shows a train–val CE gap.
- No quantitative evaluation of reconstructions, rollouts or controllability.
- Long-horizon stability of rollouts is unmeasured.
- Fine detail (distant cars, signs) is lost at the tokenizer, which caps what dynamics can predict.

---

## References

- J. Bruce et al., *Genie: Generative Interactive Environments*, ICML 2024. [arXiv:2402.15391](https://arxiv.org/abs/2402.15391)
- H. Chang et al., *MaskGIT: Masked Generative Image Transformer*, CVPR 2022. [arXiv:2202.04200](https://arxiv.org/abs/2202.04200)
- F. Mentzer et al., *Finite Scalar Quantization: VQ-VAE Made Simple*, ICLR 2024. [arXiv:2309.15505](https://arxiv.org/abs/2309.15505)
- E. Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018. [arXiv:1709.07871](https://arxiv.org/abs/1709.07871)
- B. Zhang & R. Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- N. Shazeer, *GLU Variants Improve Transformer*, 2020. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- [AlmondGod/tinyworlds](https://github.com/AlmondGod/tinyworlds): architectural reference and default hyperparameters (cited throughout `configs/data.yaml`), and source of the prebuilt `.h5` frame caches (Hugging Face dataset `AlmondGod/tinyworlds`).

No license file is present in this repository. The game footage in the datasets belongs to its respective rights holders.

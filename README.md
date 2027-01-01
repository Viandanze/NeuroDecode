# NeuroDecode - EEG Motor Imagery Decoding System

[![Tests](https://github.com/Viandanze/NeuroDecode/actions/workflows/tests.yml/badge.svg)](https://github.com/Viandanze/NeuroDecode/actions/workflows/tests.yml)

Live collaborative-reasoning dashboard (EEG stream -> intent decoding -> LLM candidates), served by the demo at `http://127.0.0.1:8080`:

![Dashboard](assets/dashboard.png)

A comprehensive toolkit for EEG-based Motor Imagery classification, implementing deep learning, classical ML, and ensemble approaches with real-time BrainFlow streaming support.

**Status: feature-complete.** All planned modules are implemented and validated (253 tests green on GitHub Actions CI); no further phases are planned.

##  Project Overview

This project provides complete implementations of:
- **EEGNet v2** - Compact CNN for EEG classification (Lawhern et al. 2018)
- **Conformer** - Transformer-based EEG classifier
- **TCN** - Temporal Convolutional Network for time-series EEG
- **CSP** - Common Spatial Pattern (classical BCI approach)
- **Riemannian MDM** - Covariance-based classification using Riemannian geometry
- **Ensemble** - Voting & Stacking with tangent space features
- **BrainFlow Real-Time Pipeline** - Streaming via BrainFlow; tested on the synthetic board, real board IDs pluggable

### Standard 2-class MI Benchmark (strict within-subject CV)

Left vs. right hand motor imagery on 10 subjects of the PhysioNet eegmmidb dataset (64 ch, 160 Hz).
One protocol, applied identically to every model and every subject:

- **Data**: runs 4/8/12 only (45 trials/subject, 22 vs 23); `T0` rest annotations are dropped.
- **Preprocessing**: 8-30 Hz FIR bandpass -> common average reference -> 0.5-3.0 s epochs (401 samples)
  -> per-epoch per-channel z-score.
- **Evaluation**: stratified 5-fold CV repeated over seeds [42, 7, 2024]; standardization statistics come
  from the training fold only; no inner validation split, no test-fold model selection.
- **Training**: fixed budget of 30 epochs, AdamW, lr 2e-3, weight decay 1e-4, batch size 16; the last
  epoch is scored, there is no early stopping. Epochs and lr were picked by watching convergence on the
  **training** fold only: a probe that records training-fold accuracy at 15/30/45/60/75/90 epochs
  (`scripts/epoch_budget_probe.py`, `outputs/epoch_budget_probe.json`) already reaches 97.8% at 15 and
  100.0% from 30 on, so the 30-epoch budget is saturated and more epochs buy nothing.
- **Augmentation**: sliding windows (win=320, stride=20 -> 5 windows per trial) built from the training
  fold; at inference the predicted probabilities of all windows are averaged.
- **EEGNet**: canonical EEGNet (Lawhern et al., 2018), F1=8, D=2, kernel 64, dropout 0.5, BatchNorm after
  every conv block (2826 parameters). The BatchNorm switch is worth +1.8 points on the same 8 subjects
  (53.2% -> 55.0%); without it the tiny net cannot absorb per-subject amplitude scale. The separable block
  is depthwise -> pointwise -> one BatchNorm -> one ELU; an earlier version applied `bn3` twice (with an
  ELU in between), which cost 17.8 points on the looser MVP protocol and nothing here (54.9% -> 54.7%,
  see Reading notes).
- **Metric**: accuracy and Cohen's kappa, mean +/- std over the 3 seeds, per subject.

| Model | Grand Mean Acc | Std | Kappa |
|-------|---------------|-----|-------|
| Riemannian (tangent space + SVM) | 58.4% | 16.9% | 0.168 |
| Ensemble (soft vote) | 58.4% | 17.7% | 0.165 |
| CSP + SVM | 56.6% | 13.0% | 0.123 |
| ShallowConvNet | 56.4% | 13.4% | 0.122 |
| EEGNet (BatchNorm) | 54.7% | 12.8% | 0.091 |
| TCN | 51.0% | 3.9% | 0.020 |
| EEGConformer | 48.8% | 5.5% | -0.023 |

Per-subject mean accuracy over the 3 seeds:

| Subject | Riemannian | Ensemble | CSP+SVM | ShallowConvNet | EEGNet | TCN | EEGConformer |
|---|---|---|---|---|---|---|---|
| S001 | 65.2% | 69.6% | 67.4% | 70.4% | 59.3% | 56.3% | 52.6% |
| S002 | 87.4% | 94.1% | 83.0% | 83.7% | 82.2% | 43.7% | 48.1% |
| S003 | 57.0% | 50.4% | 51.1% | 56.3% | 43.7% | 47.4% | 44.4% |
| S004 | 57.0% | 48.1% | 51.9% | 43.7% | 48.9% | 51.9% | 50.4% |
| S005 | 44.4% | 45.9% | 46.7% | 46.7% | 40.0% | 46.7% | 39.3% |
| S006 | 40.0% | 43.7% | 45.2% | 56.3% | 47.4% | 54.1% | 57.0% |
| S007 | 85.9% | 83.7% | 72.6% | 71.1% | 68.1% | 51.9% | 51.9% |
| S008 | 41.5% | 56.3% | 57.0% | 46.7% | 43.0% | 51.9% | 45.2% |
| S009 | 40.0% | 34.8% | 38.5% | 41.5% | 49.6% | 49.6% | 43.0% |
| S010 | 65.9% | 57.8% | 52.6% | 48.1% | 64.4% | 56.3% | 56.3% |

Reading notes:

- With 45 trials per subject, a single-subject accuracy carries a standard error of about +/-9 points.
  A label-permutation check (CSP+LDA, 20 permutations) found no subject significantly above its own null
  distribution, so the grand mean across subjects is the only number worth quoting, and it rests on 10
  subjects. S009 is below chance for both classic baselines (38.5% / 40.0%) and drags the grand mean
  down by ~3 points; it is kept in the table rather than dropped.
- EEGNet was re-run on 2027-01-01 after fixing the separable block (old code normalised twice, see
  above). The fix is neutral here: 54.9% -> 54.7%, with the per-subject spread widening from 6.4% to
  12.8% (the buggy net sat near collapse, so every subject looked alike). A control-variable study on
  the looser MVP protocol (0-4 s epochs, 17 windows per trial) put the same bug at -17.8 points
  (NeuroDecode_MVP README, section 5.2): it bites when a trial supplies enough windows to train on, and
  under this strict protocol the ceiling is set by the 0.5-3.0 s window (5 windows per trial) and the
  per-trial z-score, not by the network.
- ShallowConvNet (56.4%) lands level with CSP+SVM; EEGConformer (48.8%, kappa -0.02) sits at chance on
  almost every subject - with 45 x 5 = 225 training windows per fold there is nothing for a transformer
  to fit.
- TCN (51.0%, kappa 0.02) is the flattest row in the table: the per-subject spread is only 3.9%,
  i.e. it sits just above chance on every subject rather than being good on some. The dilated
  causal stack runs over the flattened channel x time axis (64 x 320 = 20480 steps, 62k
  parameters), which is far more capacity than 225 training windows per fold can feed; it also
  costs several times the GPU time of EEGNet or ShallowConvNet.
- Ensemble (58.4%, kappa 0.165) is soft voting over CSP, Riemannian MDM, EEGNet and
  ShallowConvNet (per-trial probabilities averaged; every member trained exactly as in its own
  row). It ties Riemannian MDM at the grand-mean level and is the best row on S002 (94.1% vs
  87.4% for the best single model), but it is also the worst row on S009 (34.8%) - when all
  four members are wrong on a fold, voting cannot repair it. Member choice is post-hoc:
  EEGConformer (48.8%) and TCN (51.0%) are left out because both are at chance on their own.
- CSP and Riemannian reproduce bit-for-bit across runs (deterministic fits); the deep models carry the
  seed spread.
- An earlier version of this table (ShallowConvNet 69.3%, EEGConformer 69.1%, EEGNet 60.4%, Riemannian
  60.2%, CSP+LDA 58.2%) is **withdrawn**: that script kept the epoch with the best *test-fold* accuracy,
  which inflated every number.

Reproduce (resumable):

```
# 1) classical baselines + EEGNet (CPU, ~1 h)
python scripts/benchmark_lr.py --paradigm lr412 --subjects 1 2 3 4 5 6 7 8 9 10 --models csp riemann eegnet --outdir outputs --out_name mi_lr412_strict_v4_classic

# 2) deep extras (GPU, ~2.5 h)
python scripts/benchmark_lr.py --paradigm lr412 --subjects 1 2 3 4 5 6 7 8 9 10 --models shallow conformer --outdir outputs --out_name mi_lr412_strict_v4_deep

# 3) TCN (GPU, ~1.5 h) and the soft-vote ensemble (GPU, ~50 min)
python scripts/benchmark_lr.py --paradigm lr412 --subjects 1 2 3 4 5 6 7 8 9 10 --models tcn --outdir outputs --out_name mi_lr412_strict_v4_tcn
python scripts/benchmark_lr.py --paradigm lr412 --subjects 1 2 3 4 5 6 7 8 9 10 --models ensemble --outdir outputs --out_name mi_lr412_strict_v4_ens

# 4) merge the runs into the published table
python scripts/merge_benchmark.py --out outputs/mi_lr412_strict_v4 outputs/mi_lr412_strict_v4_classic/benchmark.json outputs/mi_lr412_strict_v4_deep/benchmark.json outputs/mi_lr412_strict_v4_tcn/benchmark.json outputs/mi_lr412_strict_v4_ens/benchmark.json

# 5) charts
python visualizations/generate_charts_en.py
```

Results are written to `outputs/mi_lr412_strict_v4/` (benchmark.json + benchmark.md). `benchmark_lr.py`
keeps only the models named on its command line, hence the merge step; the published directory is
merged from `mi_lr412_strict_v3` (csp, riemann), `mi_lr412_strict_v3_eegnet_fixed` (eegnet after the
separable-block fix), `mi_lr412_strict_v3_gpu` (shallow, conformer), `mi_lr412_strict_v4_tcn` (tcn) and
`mi_lr412_strict_v4_ens` (ensemble).


##  System Architecture

```mermaid
flowchart LR
    subgraph ACQ["Data Acquisition"]
        BF["BrainFlow Board - synthetic tested"] --> SM["EEGStreamManager - rolling 200 ms windows"]
    end
    SM --> MD["MockDecoder"]
    SM --> RD["RealDecoder - lazy-loaded EEGNet"]
    MD --> IE["IntentEncoder - MI intent to cognitive mode"]
    RD --> IE
    IE --> CM["ContextManager - state machine + dialogue context"]
    CM --> LC["LLMClient"]
    subgraph LLM["LLM Backends pluggable"]
        LC --> OL["Ollama local"]
        LC --> DS["OpenAI-compatible API - DeepSeek with off-peak scheduler"]
        LC --> MK["Mock"]
    end
    LC --> AF["AudioFeedback - cross-platform TTS"]
    LC --> VF["VisualFeedback - SSE dashboard - pre-serialized and downsampled"]
    VF --> BR["Browser - real-time EEG and chat"]
```

##  Project Structure

```
NeuroDecode/
├── src/                          # Core package
│   ├── config.py                 # Configuration management (YAML + defaults)
│   ├── data/                     # Data loading and preprocessing
│   │   ├── loader.py             # PhysioNet dataset loader
│   │   └── preprocessing.py      # EEG preprocessing pipeline
│   ├── models/                   # ML models
│   │   ├── eegnet.py             # EEGNet v2 implementation
│   │   ├── advanced.py           # ShallowConvNet + EEGConformer + TCN
│   │   ├── csp.py                # CSP classifier
│   │   └── riemann_mdm.py        # Riemannian MDM classifier
│   ├── acquisition/              # Data acquisition (BrainFlow streaming)
│   │   ├── brainflow_acquisition.py  # BrainFlow board wrapper (synthetic default)
│   │   └── eeg_stream_manager.py     # Rolling-window EEG stream manager (200ms batch push)
│   ├── decoders/                 # EEG decoders
│   │   ├── mock_decoder.py       # Mock decoder for testing
│   │   └── real_decoder.py       # EEGNet-based real decoder with auto-architecture inference
│   ├── training/                 # Training utilities
│   │   ├── trainer.py            # Unified training loop
│   │   ├── augment.py            # Data augmentation (6 methods)
│   │   ├── ensemble.py           # Voting & Stacking ensembles
│   │   └── transfer.py           # Transfer learning
│   ├── inference/                # Real-time inference
│   │   └── pipeline.py           # StreamingBuffer + RealTimePipeline
│   ├── evaluation/               # Metrics & evaluation protocols
│   │   ├── metrics.py            # Comprehensive evaluation metrics
│   │   ├── protocol.py           # Strict within-subject CV protocol (sliding-window aug, fixed budget)
│   │   └── cross_subject.py      # Cross-subject evaluation module
│   ├── intent/                   # Intent encoding
│   │   ├── intent_encoder.py     # MI to cognitive mode mapping
│   │   └── context_manager.py    # State machine + dialogue context
│   ├── llm_bridge/               # LLM integration
│   │   ├── llm_client.py         # Ollama/API/Coze/Mock pluggable backend
│   │   ├── async_bridge.py       # Non-blocking wrapper around sync LLM clients
│   │   └── deepseek_scheduler.py  # Off-peak cost-aware model switching
│   ├── feedback/                 # Feedback channels
│   │   ├── visual_feedback.py    # Flask+SSE real-time web UI
│   │   ├── audio_feedback.py     # Audio cues for interaction events
│   │   └── templates/            # Dashboard HTML
│   └── utils/                    # Utilities
│       └── config.py             # Configuration management
├── tests/                        # 253 tests across 13 test modules
├── scripts/                      # Executable scripts
│   ├── benchmark_lr.py           # Standard 2-class MI benchmark (runs 4/8/12 recipe)
│   ├── epoch_budget_probe.py    # Train-fold-only convergence probe (epoch budget evidence)
│   ├── merge_benchmark.py        # Merge benchmark.json files from several runs
│   ├── download_eegbci.py        # PhysioNet S3 mirror downloader (atomic .part rename)
│   ├── train_eegnet.py           # EEGNet training (with anti-collapse measures)
│   ├── train_csp.py              # CSP training
│   ├── train_riemann.py          # Riemannian MDM training
│   ├── train_advanced.py         # ShallowConvNet / EEGConformer / TCN training
│   ├── train_ensemble.py         # Ensemble training
│   ├── tune_eegnet.py            # Hyperparameter tuning
│   ├── compare_models.py         # Model comparison
│   ├── transfer_learn.py         # Transfer learning experiments
│   ├── realtime_demo.py          # Real-time pipeline demo - mock stream or trained model
│   ├── bench_feedback.py         # Feedback-path performance benchmark
│   ├── visualize_results.py     # Result charts
│   └── collaborative_reasoning_demo.py  # BCI x LLM collaborative demo
├── visualizations/               # Charts (EN)
├── configs/                      # Configuration files
│   ├── default.yaml              # Default training configuration
│   └── demo.yaml                 # Collaborative reasoning runtime config
├── outputs/                      # Results and checkpoints (git-ignored)
├── README.md                     # This file
└── requirements.txt              # Python dependencies
```

## 🔧 Installation

### Prerequisites

```bash
# Create conda environment (if not already done)
conda create -n bci_dev python=3.10
conda activate bci_dev

# Install PyTorch
pip install torch>=2.0.0

# Install MNE and dependencies
pip install mne>=1.0.0 scipy>=1.7.0 numpy>=1.21.0

# Install scikit-learn
pip install scikit-learn>=1.0.0

# Install pyRiemann (for Riemannian classifiers)
pip install pyriemann>=0.3.0

# Install other utilities
pip install pyyaml matplotlib tqdm
```

### Quick Install

```bash
cd NeuroDecode
pip install -r requirements.txt
```

##  Quick Start

### 1. Download PhysioNet Dataset

The first time you run a script, MNE will attempt to download the PhysioNet Motor Movement/Imagery dataset. This requires internet access.

```bash
python scripts/train_eegnet.py --subjects 1 2 3
```

### 2. Train EEGNet

```bash
# Basic training (with anti-collapse measures enabled by default)
python scripts/train_eegnet.py --subjects 1 2 3 --epochs 100

# Disable augmentation
python scripts/train_eegnet.py --subjects 1 2 --no_augment --epochs 100

# With cross-validation
python scripts/train_eegnet.py --subjects 1 --cv_folds 5
```

### 3. Train CSP

```bash
python scripts/train_csp.py --subjects 1 2 3 --n_components 4
```

### 4. Train Riemannian MDM

```bash
python scripts/train_riemann.py --subjects 1 2 --metric riemann
```

### 5. Compare Models

```bash
python scripts/compare_models.py --subjects 1 2 3 --quick
```

### 6. Hyperparameter Tuning

```bash
# Run all strategies
python scripts/tune_eegnet.py --all --subjects 1 2

# Run specific strategy
python scripts/tune_eegnet.py --strategy A --augmentations gaussian_noise mixup
python scripts/tune_eegnet.py --strategy B --full_search
python scripts/tune_eegnet.py --strategy C --improvements batchnorm
```

### 7. Real-Time Inference Demo

```bash
# Simulated streaming data, no hardware needed
python scripts/realtime_demo.py --mock --duration 60

# Real-time predictions with a trained model
python scripts/realtime_demo.py --model_path models/eegnet.pt --duration 120
```

For hardware acquisition, `BrainFlowAcquisition` accepts a BrainFlow board ID
(defaults to the synthetic board; real boards such as Ganglion/Cyton can be
selected programmatically once the device is connected).

Supports 8 channels at 250Hz, sliding window inference (4s window, 0.5s step). Switch hardware by changing `--board` parameter only.

##  EEGNet Tuning Strategies

### Strategy A: Data Augmentation
Systematically test augmentation methods:
- Gaussian Noise
- Temporal Masking
- Channel Masking
- Time Shifting
- Band Perturbation
- Mixup

### Strategy B: Hyperparameter Grid Search
Search over key parameters:
- F1 (temporal filters): [4, 8, 16]
- D (depth multiplier): [1, 2, 4]
- Dropout: [0.3, 0.5, 0.7]
- Kernel length: [32, 64, 128]

### Strategy C: Architecture Improvements
Test architectural modifications:
- Batch Normalization
- Label Smoothing
- SE Attention
- Combined approaches

### Anti-Collapse Measures

The training script includes built-in measures to prevent prediction collapse:

| Measure | Default | Flag to Disable |
|---------|---------|-----------------|
| Class weighting (balanced) | ON | `--no_class_weighting` |
| Cosine annealing LR scheduler | ON | `--scheduler none` |
| Data augmentation | ON | `--no_augment` |
| Label smoothing (0.1) | ON | `--label_smoothing 0.0` |

These measures work together to ensure balanced predictions across all MI classes.

##  Collaborative Reasoning Module (BCI x LLM)

NeuroDecode bridges BCI motor imagery decoding with LLM-powered collaborative reasoning. Instead of treating BCI as a keyboard (one label = one character), we map MI classes to high-level **cognitive modes**, leveraging the human brain's strength in rapid intuitive selection.

### Architecture

```
EEG Signal -> BrainFlow -> EEGNet Decoder -> IntentEncoder -> ContextManager
                                                              |
                                                    LLM Bridge (Ollama/API/Coze/Mock)
                                                              |
                                                    3 Candidate Responses
                                                              |
                                                    User BCI Selection (2nd round)
                                                              |
                                                    Expand -> Visual Feedback (Flask+SSE)
```

### Cognitive Mode Mapping

| Motor Imagery Class | Cognitive Mode | Description |
|---------------------|---------------|-------------|
| Left Hand | QUERY | Search for knowledge / factual lookup |
| Right Hand | REASON | Logical deduction / calculation / analysis |
| Feet | CREATE | Generate solutions / creative ideas |
| Tongue | REVIEW | Summarize / synthesize current context |

### Quick Start (Mock Mode - No Ollama Required)

```bash
# Install collaborative-reasoning dependencies
pip install -r requirements.txt

# Run collaborative reasoning demo with mock LLM
python scripts/collaborative_reasoning_demo.py --backend mock

# With trained EEGNet decoder
python scripts/collaborative_reasoning_demo.py --backend mock --real-decoder

# With custom config file
python scripts/collaborative_reasoning_demo.py --config configs/demo.yaml

# Open browser to http://127.0.0.1:8080
```

### Configuration

All runtime parameters are externalized to `configs/demo.yaml`. CLI arguments override config values.

| Section | Parameters | Description |
|---------|-----------|-------------|
| `acquisition` | sample_rate, window_size, window_overlap | BrainFlow board settings |
| `eeg_stream` | window_seconds, push_interval, display_channels | Rolling-window EEG display |
| `bci` | debounce_frames, confidence_threshold, selection_timeout | Intent decoding parameters |
| `decoder` | model_sample_rate, bandpass_low/high, n_classes | EEGNet preprocessing config |
| `llm` | default_backend, ollama/api settings | LLM backend configuration (mock/ollama/api/coze) |
| `feedback` | host, port | Web UI server settings |

Edit the YAML file directly, no code changes needed.

### Connecting a Real LLM (Pick a Backend)

The demo works out of the box with canned responses (`--backend mock`).
For real generation, pick **one** of the backends below — they all implement
the same `LLMClient` interface, so switching is a one-flag change.

| Backend | Setup | Cost | Runs locally? | Best for |
|---------|-------|------|---------------|----------|
| `mock` | none | free | — | 30-second trial, CI, no LLM at all |
| `ollama` | install Ollama + pull a model | free | yes | privacy, offline use, no API key, own GPU |
| `api` | get an API key | pay-per-token | no (cloud) | best quality, no GPU needed |
| `coze` | deploy a Coze agent + token | per plan | no (cloud) | Coze users, agent-side prompt control |

If the chosen backend is unavailable at startup, the demo **automatically
falls back to mock responses** instead of crashing. Check the terminal banner
and the UI badge to see which backend is actually live (see
[Verify which backend is live](#verify-which-backend-is-live)).

#### Option 1 — Ollama (local, free, private)

1. Install Ollama from <https://ollama.com/download> (Windows / macOS / Linux).
2. Pull a model that fits your RAM / VRAM:

   | Model | Download size | Suggested when |
   |-------|---------------|----------------|
   | `qwen2.5:3b` | ~2 GB | 8 GB RAM, laptops |
   | `qwen2.5:7b` | ~4.7 GB | 16 GB RAM (project default) |
   | `llama3.1:8b` | ~4.9 GB | alternative at the same size |

   ```bash
   ollama pull qwen2.5:7b
   ```

3. Ollama serves on `http://localhost:11434` by default. The desktop app
   starts the server automatically; on a headless server run `ollama serve`.
4. Run the demo:

   ```bash
   python scripts/collaborative_reasoning_demo.py --backend ollama --real-decoder
   ```

   Use `--model` and `--host` to override the model name and server URL.

#### Option 2 — Any OpenAI-compatible API (DeepSeek, OpenAI, Moonshot, vLLM, ...)

Works with every endpoint that implements `/chat/completions`.

1. Create an API key at your provider (e.g. <https://platform.deepseek.com>).
2. Either pass flags directly:

   ```bash
   python scripts/collaborative_reasoning_demo.py \
     --backend api --real-decoder \
     --api-url https://api.deepseek.com/v1 \
     --api-key YOUR_KEY \
     --api-model deepseek-chat
   ```

   ...or keep the key out of your shell history: copy `.env.example` to `.env`
   and fill in the values — the demo loads `.env` automatically.

   ```bash
   cp .env.example .env   # then edit .env
   python scripts/collaborative_reasoning_demo.py --backend api --real-decoder
   ```

   Common endpoints:

   | Provider | `--api-url` | `--api-model` |
   |----------|-------------|---------------|
   | DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
   | OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
   | Moonshot Kimi | `https://api.moonshot.cn/v1` | `moonshot-v1-8k` |
   | Local vLLM | `http://localhost:8000/v1` | your served model |

#### Option 3 — Coze agent (relay through a deployed Coze agent)

Instead of calling a raw model endpoint, NeuroDecode can relay prompts to an
agent deployed on Coze (coze.cn / coze.com). The agent forwards the prompt to
its underlying model and returns the answer.

1. Deploy an agent on Coze with a plain LLM-relay prompt.
2. Collect three values: the agent service domain (`https://xxxx.coze.site`),
   the project id, and a personal access token (PAT) or project API token.
3. Copy `.env.example` to `.env` and fill in `COZE_AGENT_DOMAIN`,
   `COZE_PROJECT_ID`, `COZE_API_TOKEN`.
4. Run:

   ```bash
   python scripts/collaborative_reasoning_demo.py --backend coze --real-decoder
   ```

Notes:

- The agent sandbox may sleep after ~1 h of inactivity; the first request
  after an idle period can take noticeably longer (cold start). If you hit
  the LLM wait timeout, add `--llm-wait-timeout 60`.
- Tokens stay in `.env`, which is git-ignored. Never commit real keys.

#### Verify which backend is live

- Terminal banner at startup: `LLM backend: CozeClient OK`
  (or `OllamaClient` / `APIClient` / `MockLLMClient`). A warning line means
  the backend was unreachable and mock fallback is active.
- Web UI: the Pipeline Stats badge and the footer show the live backend
  (COZE / OLLAMA / API / MOCK).

#### Environment variables reference

| Variable | Used by backend | Meaning |
|----------|-----------------|---------|
| `LLM_API_URL` | `api` | OpenAI-compatible endpoint |
| `LLM_API_KEY` | `api` | API key |
| `LLM_API_MODEL` | `api` | Model name |
| `COZE_AGENT_DOMAIN` | `coze` | Agent service domain |
| `COZE_PROJECT_ID` | `coze` | Numeric project id |
| `COZE_API_TOKEN` | `coze` | PAT or project API token |

Precedence: CLI flags > real environment variables > `.env` values.
All secrets live in `.env` (git-ignored); `.env.example` documents every key.

### Running Tests

```bash
pytest tests/ -v
```

The suite covers intent encoder, context manager, LLM client, config, EEG stream manager, and decoder modules (253 tests passing).

### Modules

| Module | File | Description |
|--------|------|-------------|
| Config | `src/config.py` | YAML + defaults deep-merge configuration management |
| BrainFlowAcquisition | `src/acquisition/brainflow_acquisition.py` | BrainFlow board wrapper (synthetic default, pluggable board IDs) |
| EEGStreamManager | `src/acquisition/eeg_stream_manager.py` | Rolling-window EEG stream manager (200ms batch push, OOP design) |
| MockDecoder | `src/decoders/mock_decoder.py` | Mock EEG decoder for testing without trained model |
| RealDecoder | `src/decoders/real_decoder.py` | EEGNet-based decoder with auto-architecture inference + 5-step preprocessing |
| IntentEncoder | `src/intent/intent_encoder.py` | MI classification to cognitive mode mapping with debounce + confidence threshold |
| ContextManager | `src/intent/context_manager.py` | Thread-safe state machine + dialogue context window |
| LLMClient | `src/llm_bridge/llm_client.py` | Pluggable LLM backend: Ollama / OpenAI-compatible API / Coze agent / Mock |
| VisualFeedback | `src/feedback/visual_feedback.py` | Flask + SSE real-time web UI with EEG waveform + candidate cards |
| Demo | `scripts/collaborative_reasoning_demo.py` | Main entry point, orchestrates full collaborative reasoning pipeline |

---

## Performance

Measured on the real code path (`VisualFeedback.update_eeg`) with
`scripts/bench_feedback.py` — Windows 11, i7-14650HX, 2026-08-19.

**EEG batch producer throughput** (8-channel windows):

| Window size | Downsample ×1 | Downsample ×4 | Speedup |
|---|---|---|---|
| 32 × 8ch | 18,369 ev/s | 59,195 ev/s | 3.2× |
| 256 × 8ch | 2,508 ev/s | 9,673 ev/s | 3.9× |
| 512 × 8ch | 1,251 ev/s | 4,962 ev/s | 4.0× |

**SSE payload serialization** (256-sample window, per event):

| Concurrent clients | Naive (serialize per client) | Pre-serialized (serialize once) | Speedup |
|---|---|---|---|
| 1 | 403.3 µs | 408.8 µs | ~1.0× |
| 2 | 788.7 µs | 394.1 µs | 2.0× |
| 5 | 1,968.5 µs | 394.5 µs | 5.0× |

**Network payload**: downsample ×4 shrinks each EEG batch event by **74.9%**
(17,287 B → 4,343 B for a 256-sample window).

Reproduce with: `python scripts/bench_feedback.py`

---

## Key Features

### Data Augmentation (6+ Methods)
```python
from src.training.augment import EEGAugmentor, AugmentationConfig

config = AugmentationConfig(
    enabled=True,
    temporal_mask={'enabled': True, 'prob': 0.3},
    channel_mask={'enabled': True, 'prob': 0.2},
    gaussian_noise={'enabled': True, 'prob': 0.3, 'snr_db': 10},
    time_shift={'enabled': True, 'prob': 0.2},
    band_perturbation={'enabled': True, 'prob': 0.2},
    mixup={'enabled': True, 'prob': 0.3, 'alpha': 0.2},
)

augmentor = EEGAugmentor(config, sfreq=128)
X_aug = augmentor.augment(X)
```

### Preprocessing Pipeline
```python
from src.data.preprocessing import PreprocessingPipeline, PreprocessingConfig

config = PreprocessingConfig(
    bandpass_low=4,
    bandpass_high=38,
    tmin=-1.0,
    tmax=4.0,
    baseline=(-1.0, 0.0),
    normalize=True,
    resample_freq=128,
)

pipeline = PreprocessingPipeline(config)
epochs = pipeline.process_raw(raw)
```

## Experiment Results

See [Standard 2-class MI Benchmark](#standard-2-class-mi-benchmark-strict-within-subject-cv) above for the
current, re-run numbers. The 4-class / ensemble table that used to live here is withdrawn for the same
reason (it predates the label fix and used a test-set-selected checkpoint).

## Configuration

### YAML Configuration

```yaml
# configs/default.yaml
data:
  dataset_path: "./NeuroDecode/data/"
  subjects: [1, 2, 3, 4, 5, 6, 7, 8]
  runs: [4, 8, 12]

preprocessing:
  bandpass_low: 4
  bandpass_high: 38
  normalize: true

eegnet:
  F1: 8
  D: 2
  kernel_length: 64
  dropout_rate: 0.5
  epochs: 100
  batch_size: 64
  learning_rate: 0.001

augmentation:
  enabled: true
  probability: 0.5
  temporal_mask:
    enabled: true
    prob: 0.3
```

## Troubleshooting

### Dataset Download Issues
If the PhysioNet dataset fails to download:
```bash
# Try setting a proxy if behind firewall
# Use synthetic data for testing: scripts will auto-generate if download fails
```

### Out of Memory
```bash
# Reduce batch size
python scripts/train_eegnet.py --subjects 1 --batch_size 32

# Use CPU if GPU memory is limited
python scripts/train_eegnet.py --subjects 1 --device cpu
```

### Import Errors
```bash
# Make sure you're in the project root
cd NeuroDecode
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Or run scripts directly
python scripts/train_eegnet.py
```

## References

1. Lawhern, V. J., et al. (2018). EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*.

2. Blankertz, B., et al. (2008). The BCI competition III: Validating alternative approaches to actual EEG problems. *IEEE TNSRE*.

3. Barachant, A., et al. (2012). Classification of covariance matrices using a Riemannian-based kernel for BCI applications. *NeuroImage*.

## License

MIT. This project is for educational and research purposes.

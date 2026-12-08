# RooM Voice AI 🎙️: Real-Time Multimodal Voice AI Assistant for Enterprise Meetings (v1.1)

[![Version](https://img.shields.io/badge/Release-v1.1-blueviolet.svg)](https://github.com/sh1kaku59/room-voice-ai/tree/release/v1.1)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22761612.svg)](https://doi.org/10.5281/zenodo.22761612)
[![Paper](https://img.shields.io/badge/Paper-Zenodo_Preprint-orange.svg)](https://zenodo.org/records/22761612)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-v1.29-005ced.svg)](https://onnxruntime.ai/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow.svg)](https://huggingface.co/sh1kaku/room-voice-ai)
[![Test Suite](https://img.shields.io/badge/PyTest-125%2F125%20Passed-brightgreen.svg)]()
[![Code Quality](https://img.shields.io/badge/Ruff_Linter-Passing-success.svg)]()
[![Type Checker](https://img.shields.io/badge/Pyrefly-0_Errors-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](../LICENSE)

> **RooM Voice AI (v1.1)** is an intelligent, real-time multimodal voice assistant architecture engineered for enterprise virtual meetings (Google Meet, Microsoft Teams, Zoom), running **100% Offline (On-Premise / Edge Computing)**. It optimally orchestrates **multi-threaded CPU AVX2 execution** and **constrained GPU VRAM ($\le 4.0\text{ GB}$, e.g., NVIDIA GeForce RTX 3050 Laptop GPU — consuming $\sim 3.20\text{ GB}$ peak VRAM with an $800\text{ MB}$ safety margin)**. The system comprises **7 decoupled specialized modules** interacting over a high-throughput, non-blocking asynchronous publish/subscribe pipeline powered by an in-memory EventBus.

---

## 🚀 What's New in Release `v1.1` (Production Neural Pipeline Upgrade)
- **Module 1 (Audio Preprocessing):** Clarified two-mode echo prevention — **Half-Duplex Playback Lock + Audio Gate** by default (`ref=None`, zero AEC overhead) with optional **Full-Duplex Barge-in** (`ref!=None` using NLMS AEC + lossless 10 ms ring-buffered WebRTC APM), fast-attack/slow-release Smoothed EMA AGC (`-18 dBFS`), `DeepFilterNet3` 48 kHz buffered ($9.860\text{ ms/frame}$, within the $32\text{ ms}$ real-time budget), and `Silero VAD v5` ONNX ($0.220\text{ ms/frame}$ with DeepFilter off, $0\text{ MB}$ VRAM).
- **Module 2 (Wake-Word KWS):** Upgraded acoustic frontend to an **80-band Log-Mel STFT Spectrogram** ($\mathbb{R}^{1 \times 129 \times 80}$, right-aligned `log_mel[-129:]`, $25\text{ ms}$ window, $10\text{ ms}$ hop, $[0, 8000]\text{ Hz}$ bandwidth) paired with fine-tuned `ai_star_light_openwakeword.onnx` INT8 ($0.63\text{ MB}$, real + synthetic voice training: $99.68\%$ val acc, $0/16$ real negative stream FP) and **$K=6$ temporal moving-average smoothing ($192\text{ ms}$)** on CPU ($2.067\text{ ms/frame}$, $0\text{ MB}$ VRAM).
- **Module 3 (Streaming ASR):** Bundled verified **`tokenizer.json`** ($2.48\text{ MB}$, 51,865 tokens) directly inside `models/phowhisper-small-ct2/` with `local_files_only=True` for **100% zero-network offline startup** (`PhoWhisper-small` CTranslate2 `float16`, $922.27\text{ MB}$), growing-buffer partial (`beam=1`) + full-utterance final (`beam=3`), **Automatic End-of-Speech Finalization** after **$32$ consecutive post-speech silence frames ($1,024\text{ ms}$, $\sim 1.28\text{ s}$ with VAD hangover)**, domain `INITIAL_PROMPT` + prompt-echo & noise utterance filtering, and expanded Vietnamese-English IT code-switching normalization ($\text{RTF} = 0.0483$ partial / $0.0561$ final on CUDA `float16`).
- **Module 4 (Meeting NLU):** Retrained 8-epoch **PhoBERT-Joint ONNX INT8** (`phobert_joint_meeting_nlu.onnx`, $128.99\text{ MB}$; Epoch 6 best checkpoint: `IntentAcc=100%`, `SlotAcc=97.55%`, `EntityBIOAcc=95.27%` including `B-TOOL`/`I-TOOL` templates) with pure-Python `PhoBERTBPETokenizer` (`vocab.txt` + `bpe.codes`), `INTENT_TEMPERATURE=1.0`, `SLOT_O_PRIOR_BIAS=0.0`, `Speaker_N` & Vietnamese month deadline ISO-8601 canonicalization, and `route_to_ai_brain` noise gating ($10.614\text{ ms}$ avg CPU latency, $0\text{ MB}$ VRAM).
- **Module 5 (Context Manager):** Added automatic SQLite session restoration in `load(restore_from_db=True)` (restoring `working_context`, `archival_decisions`, `rolling_summaries`, `speaker_profiles`, and `current_topic` on CLI restart), short-chitchat topic-shift guard, and `route_to_ai_brain=False` gating ($0.100\text{ ms}$ CPU assembly).
- **Module 6 (AI Brain & Hybrid RAG):**
  - Strictly pinned `BAAI/bge-m3` ($2.16\text{ GB}$) dense embeddings to **CPU (`device="cpu"`, $0\text{ MB}$ VRAM)** with persisted FAISS index (`data/vector_store/`, `RAG_TOP_K=5`), Okapi BM25 + RRF ($k=60$), and non-blocking `run_in_executor()` retrieval.
  - Activated hardware-accelerated `qwen2.5-3b-instruct-q4_k_m.gguf` ($2.01\text{ GB}$, CUDA 12.4, with cross-platform case-insensitive GGUF path resolution for Linux/Docker), **non-blocking executor streaming** (`_llm_lock` + `asyncio.Queue`), short-chitchat token cap (`max_tokens=160`), and **`LlamaGrammar.from_json_schema()`** constrained decoding ($100\%$ valid JSON tool calls, $\text{TTFT} = 218.28\text{ ms}$, $62.2\text{ tokens/s}$, $\le 2,250\text{ MB}$ VRAM).
- **Module 7 (Multimodal Output & Neural TTS):** Integrated **Piper VITS Vietnamese ONNX** (`vi_VN-vais1000-medium`, $60.27\text{ MB}$, deployed at backward-compatible path `models/kokoro_tts/kokoro-82m-vi.onnx`, `TTS_LENGTH_SCALE=1.50`) with a 256-symbol Vietnamese IPA G2P & 6-Tone Converter, decoupled per-session async TTS worker (`16,384`-byte streaming chunks, real `tts_ttfs_ms`), and 24 kHz PCM output on CPU AVX2 ($\text{TTFS} = 80.96\text{ ms}$, $0\text{ MB}$ VRAM).
- **Local Web Demo & Provisioning:** Added the FastAPI local Web Demo app (`room_voice_demo/` with live WebSocket telemetry, local mic/speaker I/O, meeting history SQLite DB, and 4 automated tests), [`room_voice_ai/scripts/setup_production_models.py`](room_voice_ai/scripts/setup_production_models.py) (`--check`, `--all`), and `--real-models` benchmarking mode in `verify_module1.py` and `verify_module3.py`.

---

## 📑 Table of Contents
- [1. System Architecture](#1-system-architecture)
- [2. 7 Decoupled Specialized Modules](#2-7-decoupled-specialized-modules)
- [3. Training Methodology & Model Export](#3-training-methodology--model-export)
- [4. Inter-Module Communication (In-Memory Async EventBus)](#4-inter-module-communication-in-memory-async-eventbus)
- [5. Project Directory Structure](#5-project-directory-structure)
- [6. Benchmark Evaluation & KPI Validation](#6-benchmark-evaluation--kpi-validation)
- [7. Installation & Quickstart Guide](#7-installation--quickstart-guide)
- [8. Scientific Publication & Academic Citation](#8-scientific-publication--academic-citation)
- [9. References](#9-references)
- [License](#-license--copyright)

---

## 1. System Architecture

The system is designed as a real-time streaming dataflow with **dual concurrent delivery paths**: **Path 1 (Structured Markdown Chat Stream)** and **Path 2 (Neural Synthesized 24 kHz Voice Stream)**:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true, 'background': 'transparent', 'mainBkg': '#1e293b', 'nodeBorder': '#38bdf8', 'lineColor': '#60a5fa', 'textColor': '#f8fafc' }}}%%
flowchart TD
    MIC(["🎙️ Microphone Input<br/>(16kHz 16-bit PCM Stream)"])
    
    M1["<b>MODULE 1 · Audio Preprocessor (CPU · 0 MB VRAM)</b><br/>• Butterworth HPF 80Hz + Smoothed EMA AGC (-18 dBFS)<br/>• Half-Duplex Playback Lock (Optional Full-Duplex NLMS AEC)<br/>• DeepFilterNet3 (48kHz Buffered) Noise Suppressor<br/>• Silero VAD v5 + Ramirez 256ms Hangover"]

    BUS{{"⚡ In-Memory Async EventBus (asyncio.Queue) ⚡"}}

    M2["<b>MODULE 2 · Wake-Word (CPU · 0 MB VRAM)</b><br/>• Circular Audio RingBuffer (1.5s / 24k samples)<br/>• 80-Mel STFT [0-8kHz] + openWakeWord ONNX INT8<br/>• Temporal Moving Average (K=6 / 192ms)<br/>• Threshold 0.75 + 2.0s Cooldown Lockout"]

    M3["<b>MODULE 3 · Streaming ASR (CUDA · ~950 MB VRAM)</b><br/>• PhoWhisper-small (CTranslate2 float16, 100% Offline)<br/>• Context Overlap (150ms) + Growing Buffer + Initial Prompt<br/>• LCP Local Agreement + Auto End-of-Speech (32 frames)<br/>• Hallucination/Noise Filter & IT Code-Switching"]

    M4["<b>MODULE 4 · Meeting NLU (CPU · 0 MB VRAM)</b><br/>• Vietnamese Compound Segmentation + PhoBERT BPE<br/>• PhoBERT-Joint Multi-Task ONNX INT8 (128.99 MB)<br/>• 6 Core Meeting Intents + 11 BIO Slot Tags (incl. TOOL)<br/>• Speaker_N & ISO-8601 Temporal Canonicalization"]

    M5["<b>MODULE 5 · Context Manager (CPU · 0 MB VRAM)</b><br/>• Short-Term Working FIFO (12 turns)<br/>• Pressure Eviction (>=70%) Rolling Summary<br/>• Persistent SQLite Archival + Auto RAM Restore<br/>• Cosine Topic Shift (<0.42) & Knapsack (3000 tok)"]

    M6["<b>MODULE 6 · AI Brain & Hybrid RAG (CUDA ~2.25 GB + CPU)</b><br/>• Qwen2.5-3B-Instruct (GGUF Q4_K_M on RTX 3050 CUDA)<br/>• Async Non-Blocking Streaming + CPU BGE-M3 (FAISS/BM25)<br/>• Reciprocal Rank Fusion (RRF, k=60, Top-K=5)<br/>• LlamaGrammar.from_json_schema() Constrained Decoding"]

    M7["<b>MODULE 7 · Multimodal Output (CPU · 0 MB VRAM)</b><br/>• Path 1: Chat Markdown Formatter + Jira Action Table<br/>• Path 2: Decoupled Async Worker + Piper VITS ONNX (24kHz)<br/>• Vietnamese IPA G2P & 6-Tone Normalizer (vi_VN-vais1000)<br/>• Async WebSocket Hub (ws://0.0.0.0:8765)"]

    MIC --> M1
    M1 -->|AudioChunkPayload| BUS
    BUS -->|AUDIO_CHUNK| M2
    BUS -->|AUDIO_CHUNK| M3
    M2 -->|WAKE_WORD| M3
    M3 -->|TRANSCRIPT| M4
    M4 -->|NLU_OUTPUT| M5
    M5 -->|CONTEXT_READY| M6
    M6 -->|BRAIN_RESPONSE| M7

    classDef audio fill:#0c4a6e,stroke:#38bdf8,stroke-width:2px,color:#f0f9ff;
    classDef bus fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#e0e7ff;
    classDef speech fill:#4c1d95,stroke:#c084fc,stroke-width:2px,color:#faf5ff;
    classDef asr fill:#14532d,stroke:#4ade80,stroke-width:2px,color:#f0fdf4;
    classDef nlu fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ecfdf5;
    classDef ctx fill:#713f12,stroke:#facc15,stroke-width:2px,color:#fefce8;
    classDef brain fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#fff7ed;
    classDef out fill:#881337,stroke:#fb7185,stroke-width:2px,color:#fff1f2;

    class MIC,M1 audio;
    class BUS bus;
    class M2 speech;
    class M3 asr;
    class M4 nlu;
    class M5 ctx;
    class M6 brain;
    class M7 out;
```

---

## 2. 7 Decoupled Specialized Modules

### Module 1: Audio Preprocessor & Adaptive Hangover Gating (CPU · 0 MB VRAM)
- **Signal Standard:** 16,000 Hz Mono Float32 PCM, 32 ms frame step (512 samples / frame).
- **High-Pass Filter (HPF):** 2nd-order IIR Butterworth filter with cutoff frequency $f_c = 80\text{ Hz}$ to eliminate microphone handling rumble and DC bias:

$$\displaystyle H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}$$

- **Tier 1 Echo Control & Adaptive Gain:** Operates cleanly in **Half-Duplex mode** by default via Playback Lock + `EventChannel.AUDIO_GATE_CONTROL` (`far_end_ref=None`, zero AEC overhead). When `far_end_ref` is supplied (optional Full-Duplex barge-in), executes NLMS adaptive AEC followed by lossless 10 ms ring-buffered WebRTC APM.
- **Tier 2 Deep Complex Filtering:** DeepFilterNet3 (48 kHz buffered with 128 ms context + lookahead guard, STFT ERB filterbank + deep complex CRN; togglable via `AUDIO_ENABLE_DEEPFILTER`).
- **Voice Activity Detection (VAD):** Silero VAD v5 ONNX running on CPU coupled with a Ramirez (2005) finite-state hangover scheme:
  - Speech onset trigger threshold: $\theta_{\text{start}} = 0.50$
  - Speech continuation threshold: $\theta_{\text{end}} = 0.35$
  - Hangover duration: 8 frames = 256 ms ($T_{\text{hangover}} = 8 \times 32\text{ ms}$) to prevent clipping trailing unvoiced Vietnamese consonants (`/t/`, `/p/`, `/k/`).
- **Automatic Gain Control (AGC):** Fast-attack (`0.55`) / slow-release (`0.08–0.20`) Smoothed EMA AGC targeting $-18.0\text{ dBFS}$ with weak-noise gain cap (`max_gain=2.0` when `rms < 0.012`) and clip guard (`0.35`).

### Module 2: Streaming Wake-Word Verification (CPU · 0 MB VRAM)
- **Model Architecture:** Custom `openWakeWord` (`models/ai_star_light_openwakeword.onnx`, Depthwise Separable CNN + Global Pool in ONNX INT8, $0.63\text{ MB}$) fine-tuned on synthetic + real Vietnamese voice samples (`"AI Star Light"`, `"Hey Star Light"`, `"Star Light ơi"`), achieving **$99.68\%$ validation accuracy** and **$0/16$ real negative stream false alarms**.
- **Sliding Buffer:** Circular Audio RingBuffer holding 24,000 samples (1.5 seconds of audio @ 16 kHz Mono).
- **Acoustic Feature Extraction:** **80-channel Log-Mel STFT Spectrogram** ($\mathbb{R}^{1 \times 129 \times 80}$, right-aligned `log_mel[-129:]`, 25 ms Hann window / 400 samples, 10 ms hop / 160 samples, 512-point FFT across **$[0\text{ Hz}, 8000\text{ Hz}]$**).
- **Temporal Posterior Smoothing:** Moving Average Filter over **$K=6$ consecutive frames ($192\text{ ms}$)** to eliminate transient spike noise while keeping activation snappy:

$$\displaystyle P_{\mathrm{smooth}}(t) = \frac{1}{6} \sum_{i=0}^{5} P_{\mathrm{raw}}(t-i)$$

- **Hysteresis & Refractory Lockout:**
  - $\theta_{\mathrm{wake}} = 0.75$ (Trigger threshold emitting `EventChannel.WAKE_WORD`)
  - Refractory debounce lockout: $2.0\text{ s}$ ($N_{\mathrm{debounce}} = 62\text{ frames}$ @ 32 ms) preventing repetitive activations.
  - Ultra-lightweight CPU latency: **$2.067\text{ ms / frame}$** ($\le 3.5\text{ ms}$, raw ONNX inference $0.616\text{ ms}$, $0\text{ MB}$ GPU VRAM).

### Module 3: Streaming Vietnamese ASR & Local Agreement (CUDA · ~950 MB VRAM)
- **Model Architecture:** `PhoWhisper-small` (`models/phowhisper-small-ct2/model.bin`, $922.27\text{ MB}$) with bundled **`tokenizer.json`** ($2.48\text{ MB}$, 51,865 tokens) and `local_files_only=True` for **100% offline startup**, optimized via CTranslate2 (**`float16`** on CUDA Tensor Cores).
- **Rolling Context Buffer & Growing-Window Decode:** Supports both chunk-overlap streaming (**150 ms acoustic context overlap** / 2,400 samples + Word-level LCP) and EventBus growing-window decoding (partial `beam=1`, full-utterance final `beam=3`) guided by a domain `INITIAL_PROMPT` with automatic prompt-echo & noise utterance filtering.
- **Text Stability Committer:** Word-level Longest Common Prefix (LCP) Local Agreement algorithm comparing consecutive decoding hypotheses:

$$\displaystyle \mathrm{LCP}(T_k, T_{k+1}) \implies \text{Commit to Confirmed Prefix}$$

- **Automatic End-of-Speech Finalization (v1.1):** Automatically invokes `await self.finalize()` after detecting `END_OF_SPEECH_SILENCE_FRAMES = 32` consecutive non-speech frames ($1,024\text{ ms}$, $\sim 1.28\text{ s}$ after Module 1's 256 ms VAD hangover), flushing the full utterance into `TranscriptPayload(is_final=True)` while discarding short meaningless filler/noise bursts.
- **Linguistic Normalization:** Automatic Vietnamese capitalization/whitespace restoration and expanded phonetic IT code-switching normalization (`đì-ploi` $\to$ `deploy`, `áp-bi-ai` $\to$ `API`, `o gi o bi xi` $\to$ `gRPC`, `mê rô xô việt` $\to$ `Microservices`, `rét lai` $\to$ `deadline`, `sticker i` $\to$ `Speaker 2`, `giắc` $\to$ `Jira`).

### Module 4: Meeting NLU & Joint Multi-Task Intent/Slot (CPU · 0 MB VRAM)
- **Model Architecture:** `PhoBERT-base-v2` Joint Multi-Task ONNX INT8 (`models/phobert_joint_meeting_nlu.onnx`, **$128.99\text{ MB}$**, retrained 8 epochs on 3,000 synthetic samples covering `B-TOOL`/`I-TOOL` with Epoch 6 best checkpoint: `IntentAcc=100%`, `SlotAcc=97.55%`, `EntityBIOAcc=95.27%`) paired with pure-Python `PhoBERTBPETokenizer` (`models/phobert_nlu/tokenizer/vocab.txt` + `bpe.codes`), executed purely on CPU via ONNX Runtime (**$10.614\text{ ms}$** average latency).
- **Multi-Task Joint Loss:**

$$\displaystyle \mathcal{L}_{\mathrm{joint}} = \alpha \cdot \mathcal{L}_{\mathrm{intent}} + (1-\alpha) \cdot \mathcal{L}_{\mathrm{slot}}, \quad \alpha = 0.5$$

- **6 Core Meeting Intents & 11 BIO Slot Tags (`O`, `PER`, `TIME`, `TASK`, `TOPIC`, `TOOL`):**
  1. `Summarize_Meeting` (Meeting Minutes Summarization)
  2. `Query_Project_Knowledge` (Project Documentation & Architecture Lookup)
  3. `Assign_Action_Item` (Action Item Assignment / Task Delegation)
  4. `Schedule_Followup` (Follow-up Meeting Scheduling)
  5. `Explain_Technical_Concept` (Technical Terminology Explanation)
  6. `Chitchat_Clarification` (General Greeting & Clarification, with `route_to_ai_brain` noise gating)
- **Entity Canonicalization:** Supports speaker IDs (`Speaker_1/2/3`), guarded person extraction, and relative Vietnamese temporal expressions (e.g., *"5h chiều nay"*, *"ngày mai"*, *"15 phút nữa"*, *"đầu/giữa/cuối tháng mười hai năm nay"*) resolved into strict ISO-8601 timestamps (`Absolute_Deadline`).

### Module 5: Dynamic Context Management & Session Memory (CPU · 0 MB VRAM)
- **Working Memory:** FIFO Queue maintaining the 12 most recent dialogue turns.
- **Rolling Summarization:** Triggered when memory pressure reaches $\ge 70\%$ capacity, evicting the oldest unsummarized turns into a compressed rolling summary buffer.
- **Archival Memory & CLI Session Restore:** Persistent SQLite storage (`data/archival_memory.db`) of dialogue turns, Action Items, Architectural Decisions, and Speaker Profiles, with automatic RAM state restoration via `load(restore_from_db=True)` across CLI restarts.
- **Topic Shift Detection:** Lightweight 128-dim CPU CRC32 hashing vectorizer tracking cosine similarity ($\text{sim} < 0.42 \implies \text{Topic Shift Event}$), shielded against short filler/chitchat utterances.
- **Greedy Knapsack Context Pruning:** Compiles 4 prompt blocks (System Directives, Rolling Summary, Archival Decisions, Working Turns) within a strict $3,000\text{ tokens}$ budget in **$0.100\text{ ms}$**.

### Module 6: Core AI Brain & Dense-Sparse Hybrid RAG (CUDA ~2.25 GB + CPU)
- **Generative LLM Backbone:** `Qwen2.5-3B-Instruct` quantized in GGUF `Q4_K_M` (`models/qwen2.5/qwen2.5-3b-instruct-q4_k_m.gguf`, $2,007.42\text{ MB}$, resolved case-insensitively across Windows/Linux/Docker), offloaded to GPU via `llama-cpp-python` CUDA 12.4 (`n_gpu_layers=-1`, `n_batch=1024`, `flash_attn=True`, consuming $\sim 2,250\text{ MB} \le 2,500\text{ MB}$ VRAM) with non-blocking executor streaming (`_llm_lock` + `asyncio.Queue`) and short-chitchat cap (`max_tokens=160`).
- **Dense-Sparse Hybrid RAG Engine (0 MB GPU VRAM):**
  - **Dense Vector:** `BAAI/bge-m3` ($2,165.93\text{ MB}$) **strictly pinned to CPU (`device="cpu"`)** + persisted FAISS inner-product index (`data/vector_store/`, `dim=1024`, executed asynchronously via `run_in_executor()`).
  - **Sparse Lexical:** Okapi BM25 ($k_1=1.5, b=0.75$) matching exact technical keywords and error codes.
  - **Reciprocal Rank Fusion (RRF, $k=60$, `RAG_TOP_K=5`):**

$$\displaystyle S_{\mathrm{RRF}}(d) = \sum_{m \in \{\mathrm{dense}, \mathrm{sparse}\}} \frac{1}{60 + r_m(d)}$$

- **Constrained Grammar Decoding:** Enforces $100\%$ valid JSON tool calls via `LlamaGrammar.from_json_schema()` (`ConstrainedJSONGrammar`) for enterprise actions (`create_jira_task`, `schedule_meeting`, `search_project_docs`).

### Module 7: Multimodal Output Generation & Real-Time Delivery (CPU · 0 MB VRAM)
- **Path 1 (Text Stream):** Automatic Markdown formatting (`**[AI Star Light]**` badges, structured Jira Action Item tables, and meeting schedule cards) broadcast over WebSockets.
- **Path 2 (Streaming Vietnamese Neural TTS ONNX):**
  - **Deployed Production Weight:** **Piper VITS Vietnamese ONNX (`vi_VN-vais1000-medium`)**, $60.27\text{ MB}$, deployed at backward-compatible path `models/kokoro_tts/kokoro-82m-vi.onnx` + 256-symbol phoneme map `kokoro-82m-vi.onnx.json` (`TTS_LENGTH_SCALE=1.50`), running on `CPUExecutionProvider` AVX2 ($0\text{ MB}$ VRAM).
  - **Decoupled Async Per-Session TTS Worker & Clause Splitter (`r'([^,.:;?!]+[,.:;?!]*)'`):** Synthesizes audio clause-by-clause in a dedicated worker thread (`run_in_executor`, `16,384`-byte PCM chunks) without blocking LLM token streaming, achieving First-Clause Time-to-First-Speech **$\text{TTFS} = 80.96\text{ ms}$** ($\le 120.0\text{ ms}$).
  - **Vietnamese Acronym & IPA G2P Normalizer:** Normalizes IT acronyms (`API` $\to$ `A P I`, `gRPC` $\to$ `G R P C`, `Jira` $\to$ `Di ra`, `17h00` $\to$ `mười bảy giờ`, `100%` $\to$ `một trăm phần trăm`), decomposes Unicode `NFD` Vietnamese tone marks into 6 tone IDs (`1..6`), maps Vietnamese digraphs/vowels to IPA symbols, and resamples output waveform to **24,000 Hz Mono Float32/Int16 PCM**.
- **WebSocket Gateway:** Broadcasts real-time text and audio chunks at `ws://0.0.0.0:8765`.

---

## 3. Training Methodology & Model Export

### 1. Module 2: Wake-Word Model Training ([`train_module2_openwakeword.py`](room_voice_ai/scripts/training/train_module2_openwakeword.py) & [`record_wakeword_samples.py`](room_voice_ai/scripts/training/record_wakeword_samples.py))
- **Feature Pipeline:** 80-channel Log-Mel STFT Spectrogram ($\mathbb{R}^{1 \times 129 \times 80}$, right-aligned `log_mel[-129:]`, $[0, 8000]\text{ Hz}$) extracted from 1.5 s audio windows (24,000 samples @ 16 kHz) with $z$-score instance normalization.
- **Architecture & Export:** Depthwise Separable CNN trained on synthetic + user-recorded voice samples and exported to ONNX INT8 (`models/ai_star_light_openwakeword.onnx`, $0.63\text{ MB}$), achieving **$99.68\%$ validation accuracy**, **$0/16$ real negative stream false positives**, and **$2.067\text{ ms/frame}$** end-to-end CPU latency ($0.616\text{ ms}$ raw ONNX).

### 2. Module 4: PhoBERT-Joint Multi-Task Fine-Tuning ([`train_module4_phobert_joint.py`](room_voice_ai/scripts/training/train_module4_phobert_joint.py))
- **Architecture:** `vinai/phobert-base-v2` shared 12-layer RoBERTa Encoder + 2 task heads (6-class Intent Head + 11-tag BIO Slot Head including `B-TOOL`/`I-TOOL`) tokenized via `PhoBERTBPETokenizer` (`vocab.txt` + `bpe.codes`), trained with length-bucketed dynamic padding and joint `(IntentAcc, EntityBIOAcc, -ValLoss)` checkpointing (Epoch 6 best: `IntentAcc=100%`, `SlotAcc=97.55%`, `EntityBIOAcc=95.27%`).
- **Quantization:** Single-file TorchScript ONNX export + dynamic INT8 quantization via `onnxruntime.quantization` (`models/phobert_joint_meeting_nlu.onnx`, **$128.99\text{ MB}$**), achieving **$10.614\text{ ms}$** end-to-end CPU inference latency ($9.25\text{ ms}$ raw ONNX).

---

## 4. Inter-Module Communication (In-Memory Async EventBus)

The system communicates through an **Asynchronous Pub/Sub EventBus** ([`room_voice_ai/src/common/event_bus.py`](room_voice_ai/src/common/event_bus.py)), enforcing complete architectural decoupling between modules:

```python
# EventBus Pub/Sub workflow across the 7 modules:
event_bus = EventBus.get_instance()

# 1. Module 1 emits enhanced 32ms audio frames with VAD speech flags
await event_bus.publish(EventChannel.AUDIO_CHUNK, AudioChunkPayload(...))

# 2. Module 2 detects wake-word ("AI Star Light") and activates Module 3
await event_bus.publish(EventChannel.WAKE_WORD, WakeWordPayload(...))

# 3. Module 3 auto-finalizes after 32 silence frames and emits Vietnamese transcript
await event_bus.publish(EventChannel.TRANSCRIPT, TranscriptPayload(is_final=True, ...))

# 4. Module 4 extracts joint intent and canonicalized ISO-8601 slot entities
await event_bus.publish(EventChannel.NLU_OUTPUT, NLUOutputPayload(...))

# 5. Module 5 logs archival decisions to SQLite and compiles 3000-token context
await event_bus.publish(EventChannel.CONTEXT_READY, ContextPayload(...))

# 6. Module 6 streams Qwen2.5 tokens & LlamaGrammar JSON tool calls
await event_bus.publish(EventChannel.BRAIN_RESPONSE, BrainResponsePayload(...))

# 7. Module 7 synthesizes 24kHz Piper VITS ONNX speech & broadcasts OutputPayload
await event_bus.publish(EventChannel.FINAL_OUTPUT, OutputPayload(...))
```

---

## 5. Project Directory Structure

```text
Source Code - Voice Call Meeting AI/
├── Doc/                                    # Academic Specifications & Engineering Blueprints
│   ├── architecture_blueprint.md           # Master 7-Module Architecture Blueprint
│   ├── module1_specification.md            # Detailed Specification for Module 1 (Audio)
│   ├── module2_specification.md            # Detailed Specification for Module 2 (Wake-Word)
│   ├── module3_specification.md            # Detailed Specification for Module 3 (ASR)
│   ├── module4_specification.md            # Detailed Specification for Module 4 (NLU)
│   ├── module5_specification.md            # Detailed Specification for Module 5 (Context)
│   ├── module6_specification.md            # Detailed Specification for Module 6 (Brain)
│   └── module7_specification.md            # Detailed Specification for Module 7 (Output)
├── room_voice_ai/
│   ├── configs/
│   │   ├── __init__.py
│   │   └── settings.py                     # System-wide Configuration & 4.0 GB VRAM Budget
│   ├── models/                             # Production Neural Weights Directory
│   │   ├── ai_star_light_openwakeword.onnx # Module 2: 80-Mel KWS ONNX INT8 (0.63 MB)
│   │   ├── phowhisper-small-ct2/           # Module 3: PhoWhisper-small CTranslate2 + tokenizer.json (922.27 MB)
│   │   ├── phobert_joint_meeting_nlu.onnx  # Module 4: PhoBERT-Joint ONNX INT8 (128.99 MB)
│   │   ├── phobert_nlu/tokenizer/          # Module 4: PhoBERT BPE vocab.txt & bpe.codes
│   │   ├── qwen2.5/                        # Module 6: qwen2.5-3b-instruct-q4_k_m.gguf (2.01 GB)
│   │   └── kokoro_tts/                     # Module 7: Piper VITS ONNX vi_VN-vais1000-medium (60.27 MB, legacy filename kokoro-82m-vi.onnx)
│   ├── src/
│   │   ├── common/
│   │   │   ├── event_bus.py                # Async Pub/Sub In-Memory Event Broker
│   │   │   └── payloads.py                 # Type-Safe Dataclass Payload Schemas
│   │   ├── module1_audio/
│   │   │   ├── enhancer.py                 # Pipeline: HPF + Smoothed AGC + DeepFilterNet3 + Silero VAD (+ Optional NLMS AEC)
│   │   │   └── utils.py                    # Audio DSP Helper Functions & Stream Generator
│   │   ├── module2_wakeword/
│   │   │   └── detector.py                 # 80-Mel STFT [0-8kHz] RingBuffer + K=6 Smoothing (192ms) + Cooldown
│   │   ├── module3_asr/
│   │   │   └── transcriber.py              # PhoWhisper CTranslate2 Offline + Initial Prompt + Auto EOS (32 frames)
│   │   ├── module4_nlu/
│   │   │   └── interpreter.py              # PhoBERTBPETokenizer + PhoBERT-Joint ONNX + Speaker_N & ISO-8601
│   │   ├── module5_context/
│   │   │   └── manager.py                  # Working FIFO + Rolling Summary + SQLite Archival & Auto RAM Restore
│   │   ├── module6_brain/
│   │   │   ├── brain.py                    # Qwen2.5 CUDA GGUF Async Streaming + LlamaGrammar JSON Schema
│   │   │   └── rag_engine.py               # CPU-Pinned BGE-M3 (FAISS) + Sparse BM25 + RRF (Top-K=5)
│   │   └── module7_output/
│   │       └── generator.py                # Markdown Formatter + Async Worker Piper VITS ONNX TTS (24kHz)
│   ├── scripts/
│   │   ├── setup_production_models.py      # Automated Production Model Downloader & VRAM Auditor
│   │   ├── training/
│   │   │   ├── record_wakeword_samples.py      # Interactive Real-Voice Wake-Word Sample Recorder
│   │   │   ├── train_module2_openwakeword.py   # Training Script for 80-Mel Wake-Word ONNX
│   │   │   └── train_module4_phobert_joint.py  # Fine-Tuning Script for PhoBERT-Joint ONNX INT8
│   │   └── verification/
│   │       ├── verify_module1.py           # Standalone Verification (Fast Fallback & --real-models)
│   │       ├── verify_module2.py           # Standalone KPI Benchmark Verification for Module 2
│   │       ├── verify_module3.py           # Standalone Verification (Fast Mock & --real-models CUDA/CPU)
│   │       ├── verify_module4.py           # Standalone KPI Benchmark Verification for Module 4
│   │       ├── verify_module5.py           # Standalone KPI Benchmark Verification for Module 5
│   │       ├── verify_module6.py           # Standalone KPI Benchmark Verification for Module 6
│   │       └── verify_module7.py           # Standalone KPI Benchmark Verification for Module 7
│   ├── tests/                              # Core PyTest Suite (121 Test Cases)
│   │   ├── test_module1.py
│   │   ├── test_module2.py
│   │   ├── test_module3.py
│   │   ├── test_module4.py
│   │   ├── test_module5.py
│   │   ├── test_module6.py
│   │   └── test_module7.py
│   ├── main_pipeline.py                    # System Orchestrator & State Machine Entry Point
│   └── requirements.txt                    # Core Dependencies
├── room_voice_demo/                        # Local Interactive Web Demo Application (FastAPI + WebSocket)
│   ├── app.py                              # FastAPI HTTP/WebSocket Server & REST API
│   ├── audio_io.py                         # Local Microphone Capture & Speaker Playback (sounddevice)
│   ├── bridge.py                           # Pipeline-to-UI Bridge, Telemetry & Playback Lock
│   ├── database.py                         # SQLite Meeting & Action Items Store
│   ├── static/                             # Responsive Frontend UI (index.html, app.js, styles.css)
│   ├── tests/test_demo_app.py              # Demo Integration Tests (4 Test Cases)
│   └── requirements_demo.txt               # Web Demo Dependencies
├── pyproject.toml                          # Workspace Linter (Ruff) & Tooling Configuration
├── pyrightconfig.json                      # Pyright Type-Checking Configuration
└── README.md
```

---

## 6. Benchmark Evaluation & KPI Validation (Real Production Weights)

Empirical benchmark evaluations conducted on real production weights using local edge hardware (**Intel Core i7-12650H CPU**, **NVIDIA GeForce RTX 3050 Laptop GPU 4.0 GB VRAM**, Windows 11, Python 3.12, CUDA 12.4):

| Module | Production Model & Execution Device | Designed KPI Target | Empirical Benchmark Result (`v1.1`) | Verification Status |
| :--- | :--- | :--- | :--- | :---: |
| **Module 1 (Audio)** | Butterworth HPF 80 Hz + Smoothed EMA AGC + `DeepFilterNet3` + `Silero VAD v5`<br/>**CPU (`0 MB VRAM`)** | • Real-Time Frame Budget $\le 32.0\text{ ms}$ ($\le 5.0\text{ ms}$ w/o DF3)<br/>• Silence Drop $\ge 90\%$<br/>• Hangover Gating $256\text{ ms}$ | • **Silero VAD v5** (DF3 off): **$0.220\text{ ms}$** (Max $0.60\text{ ms}$)<br/>• **DeepFilterNet3 + Silero VAD v5**: **$9.860\text{ ms}$** (P95 $11.295\text{ ms}$)<br/>• Fast fallback (no neural): $0.034\text{ ms}$ · **$100\%$** silence drop · Exact $256\text{ ms}$ | ✅ **PASSED (100%)** |
| **Module 2 (Wake-Word)** | `ai_star_light_openwakeword.onnx` ($0.63\text{ MB}$)<br/>80-Mel STFT $[0, 8000]\text{ Hz}$ · **CPU (`0 MB VRAM`)** | • CPU Latency $\le 3.5\text{ ms/frame}$<br/>• Spike Noise Rejection ($K=6 / 192\text{ ms}$)<br/>• Cooldown Lockout $2.0\text{ s}$ | **$2.067\text{ ms}$** (Max $2.829\text{ ms}$; raw ONNX $0.616\text{ ms}$)<br/>Val Acc **$99.68\%$** · Real Neg Stream FP **$0/16$**<br/>Exact $62\text{ frames}$ ($2.0\text{ s}$) lockout | ✅ **PASSED (100%)** |
| **Module 3 (ASR)** | `PhoWhisper-small` CTranslate2 ($922.27\text{ MB}$ + `tokenizer.json`, 100% Offline)<br/>**CUDA `float16` (`~950 MB VRAM`)** | • Real-Time Factor $\text{RTF} \le 0.12$<br/>• Auto End-of-Speech ($32\text{ frames}$)<br/>• $150\text{ ms}$ overlap + LCP | • **Real CUDA `float16`** ($5.42\text{ s}$ Vietnamese speech): Partial (`beam=1`) **$262.06\text{ ms}$ ($\text{RTF} = 0.0483$)** · Final (`beam=3`) **$304.07\text{ ms}$ ($\text{RTF} = 0.0561$)**<br/>• Mock logic overhead: $0.071\text{ ms}$ · Auto-EOS $1,024\text{ ms}$ | ✅ **PASSED (100%)** |
| **Module 4 (NLU)** | `phobert_joint_meeting_nlu.onnx` ($128.99\text{ MB}$, Epoch 6 retrained)<br/>`PhoBERTBPETokenizer` · **CPU (`0 MB VRAM`)** | • CPU Latency $\le 35.0\text{ ms}$<br/>• 6 Core Intents + 11 BIO Slots (`TOOL`)<br/>• ISO-8601 Canonicalization | **$10.614\text{ ms}$** ($\text{P95} = 11.330\text{ ms}$; raw ONNX $9.25\text{ ms}$)<br/>Val `IntentAcc=100%` · `SlotAcc=97.55%` · `EntityBIOAcc=95.27%`<br/>$100\%$ valid ISO-8601 (`5h chiều`, `đầu tháng 12`) | ✅ **PASSED (100%)** |
| **Module 5 (Context)** | MemGPT Hierarchical Memory + SQLite Auto-Restore<br/>**CPU (`0 MB VRAM`)** | • Assembly Latency $\le 15.0\text{ ms}$<br/>• Token Budget $\le 3000\text{ tokens}$<br/>• Pressure Eviction $\ge 70\%$ | **$0.100\text{ ms}$** (Max $0.214\text{ ms}$)<br/>$414 / 3000\text{ tokens}$ Knapsack assembly<br/>Persistent SQLite Archival + RAM Restore verified | ✅ **PASSED (100%)** |
| **Module 6 (Brain & RAG)** | `qwen2.5-3b-instruct-q4_k_m.gguf` ($2.01\text{ GB}$ **CUDA**)<br/>+ `BAAI/bge-m3` ($2.16\text{ GB}$ **CPU Pinned, `0 MB VRAM`**) | • TTFT Latency $\le 350.0\text{ ms}$<br/>• Generation Speed $\ge 25.0\text{ tok/s}$<br/>• GPU VRAM $\le 2500\text{ MB}$<br/>• `LlamaGrammar` JSON $100\%$ | **$\text{TTFT} = 218.28\text{ ms}$** ($159.9 – 218.3\text{ ms}$)<br/>**$62.2\text{ tokens/s}$** ($62.2 – 70.1\text{ tok/s}$)<br/>**$2250\text{ MB VRAM}$** on RTX 3050<br/>$100\%$ valid JSON tool calls + Async Streaming | ✅ **PASSED (100%)** |
| **Module 7 (Output TTS)** | Piper VITS `vi_VN-vais1000-medium` ($60.27\text{ MB}$, `kokoro-82m-vi.onnx`)<br/>Vietnamese IPA G2P · **CPU AVX2 (`0 MB VRAM`)** | • First-Clause TTFS $\le 120.0\text{ ms}$<br/>• 24,000 Hz Mono Float32 PCM<br/>• GPU VRAM Consumption: $0\text{ MB}$ | **$\text{TTFS} = 80.96\text{ ms}$** ($46.5 – 81.0\text{ ms}$)<br/>Decoupled async worker · 24 kHz Vietnamese speech<br/>**$0\text{ MB VRAM}$** (Pure CPU AVX2) | ✅ **PASSED (100%)** |

### Hardware VRAM Budget Summary (NVIDIA GeForce RTX 3050 4.0 GB)
- **GPU Resident Models:** Module 3 (`PhoWhisper-small` CTranslate2 `float16`: $\sim 950\text{ MB}$) + Module 6 (`qwen2.5-3b-instruct-q4_k_m.gguf`: $\sim 2,250\text{ MB}$) = **$3,200\text{ MB} / 4,000\text{ MB}$** (**$800\text{ MB}$ safe VRAM margin**).
- **CPU Resident Models (`0 MB VRAM`):** Module 1 (`DeepFilterNet3` + `Silero VAD v5`), Module 2 (`openWakeWord` ONNX INT8), Module 4 (`PhoBERT-Joint` ONNX INT8), Module 5 (`MemGPT` + SQLite), Module 6 RAG (`BAAI/bge-m3` + `FAISS` + `BM25`), and Module 7 (`Piper VITS vi_VN-vais1000-medium` ONNX).

### Software Quality & Test Suite Summary
- **PyTest Suite:** **`125 / 125 tests PASSED (100%)`** (`121` core tests across all 7 modules + `4` FastAPI Web Demo integration tests).
- **Pyrefly & Pyright Type Checkers:** **`0 errors, 0 warnings`** (100% Type-Safe).
- **Ruff Code Linter:** **`All checks passed!`** (100% PEP 8 and Clean Code compliant).

---

## 7. Installation & Quickstart Guide

### 1. Initialize Python Environment
```bash
# Python 3.12 (64-bit) recommended
python -m venv .venv

# Activate the virtual environment:
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

### 2. Install Project Dependencies
```bash
pip install --upgrade pip
pip install -r room_voice_ai/requirements.txt
# Optional: install dependencies for the local FastAPI Web Demo UI:
pip install -r room_voice_demo/requirements_demo.txt
```

### 3. Download & Verify Production Neural Models (`v1.1`)
```bash
# Automatically download Qwen2.5-3B GGUF, CPU-pinned BAAI/bge-m3, and Vietnamese Piper VITS ONNX TTS:
python room_voice_ai/scripts/setup_production_models.py --all

# Audit model inventory and 4.0 GB VRAM budget at any time:
python room_voice_ai/scripts/setup_production_models.py --check
```

### 4. Run the Comprehensive Test Suite (PyTest)
```bash
# Execute all 125 automated unit and integration tests (121 core + 4 Web Demo):
python -m pytest room_voice_ai/tests/ room_voice_demo/tests/ -v
```

### 5. Run Standalone Module Verification Scripts
```bash
# Fast mode (logic + KPI checks):
python room_voice_ai/scripts/verification/verify_module1.py
python room_voice_ai/scripts/verification/verify_module2.py
python room_voice_ai/scripts/verification/verify_module3.py
python room_voice_ai/scripts/verification/verify_module4.py
python room_voice_ai/scripts/verification/verify_module5.py
python room_voice_ai/scripts/verification/verify_module6.py
python room_voice_ai/scripts/verification/verify_module7.py

# Real neural weights benchmark mode for Module 1 & Module 3:
python room_voice_ai/scripts/verification/verify_module1.py --real-models
python room_voice_ai/scripts/verification/verify_module1.py --real-models --disable-deepfilter
python room_voice_ai/scripts/verification/verify_module3.py --real-models --device cuda --compute-type float16
```

### 6. Launch the Real-Time Pipeline (CLI or Local Web Demo)
```bash
# Headless CLI Pipeline:
python room_voice_ai/main_pipeline.py

# Local Interactive Web Demo (http://127.0.0.1:8000):
uvicorn room_voice_demo.app:app --host 127.0.0.1 --port 8000
```

---

## 8. Scientific Publication & Academic Citation

The foundational research and architecture of **RooM Voice AI** are officially published as an Open Access preprint on **Zenodo**:

* **Paper Title:** *RooM: Real-Time Event-Driven Streaming Architecture for Vietnamese Voice Call Meeting AI*
* **Author:** Vu, Ngoc Minh (Researcher) (*Independent AI Researcher, Ho Chi Minh City, Vietnam*)
* **DOI:** [10.5281/zenodo.22761612](https://doi.org/10.5281/zenodo.22761612)
* **Zenodo Record URL:** [https://zenodo.org/records/22761612](https://zenodo.org/records/22761612)
* **Academic License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

### BibTeX Citation:
```bibtex
@article{vu2026room,
  title={RooM: Real-Time Event-Driven Streaming Architecture for Vietnamese Voice Call Meeting AI},
  author={Vu, Ngoc Minh},
  journal={Zenodo},
  version={v1.1},
  year={2026},
  month={September},
  doi={10.5281/zenodo.22761612},
  url={https://doi.org/10.5281/zenodo.22761612}
}
```

### APA Citation:
> Vu, N. M. (2026). *RooM: Real-Time Event-Driven Streaming Architecture for Vietnamese Voice Call Meeting AI* (Version v1.1). Zenodo. https://doi.org/10.5281/zenodo.22761612

---

## 9. References

1. **[DeepFilterNet3]** H. Schröter, A. N. Rosenkranz, A. H. Maier, *"DeepFilterNet: Low Complexity Speech Enhancement Framework for Full-Band Audio using Deep Filtering"*, Interspeech 2023. arXiv:[2305.08227](https://arxiv.org/abs/2305.08227).
2. **[Silero VAD]** Silero Team, *"Silero VAD: Pre-trained Enterprise-grade Voice Activity Detector"*, GitHub snakers4/silero-vad, 2024.
3. **[Hangover Scheme]** J. Ramirez, J. M. Segura, C. Benitez, A. de la Torre, A. Rubio, *"Statistical Voice Activity Detection Using a Multiple Hangover Scheme"*, IEEE Signal Processing Letters, Vol. 12, No. 4, 2005.
4. **[PhoWhisper]** Linh The Nguyen, Dat Quoc Nguyen, *"PhoWhisper: A Vietnamese Speech Recognition Model Family"*, Interspeech 2023.
5. **[PhoBERT]** Dat Quoc Nguyen, Anh Tuan Nguyen, *"PhoBERT: Pre-trained language models for Vietnamese"*, Findings of EMNLP 2020.
6. **[MemGPT]** Charles Packer, Vivian Fang, Shishir G. Patil, Kevin Lin, Sarah Wooders, Joseph E. Gonzalez, *"MemGPT: Towards LLMs as Operating Systems"*, arXiv:[2310.08560](https://arxiv.org/abs/2310.08560).
7. **[Okapi BM25 & RRF]** Gordon V. Cormack, Charles L. A. Clarke, Stefan Buettcher, *"Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods"*, ACM SIGIR 2009.
8. **[Qwen2.5]** Qwen Team, *"Qwen2.5: A Party of Foundation and Instruct Models"*, Alibaba Cloud, 2024.

---

## 📜 License & Copyright
Distributed under the **MIT License**. Free for academic research, commercial prototyping, and open-source voice AI development.

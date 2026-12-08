"""
configs/settings.py
===================
Toàn bộ cấu hình hệ thống RooM Voice AI (100% Local Offline).
Bao gồm: VRAM budget, đường dẫn model, ngưỡng threshold và cấu hình logging.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Đường dẫn gốc dự án
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# VRAM / Tài nguyên phần cứng
# ---------------------------------------------------------------------------
# Phần cứng thực nghiệm: Intel Core i7-12650H | RTX 3050 Laptop 4GB | RAM 8GB
# Chiến lược: Hybrid Edge (CPU-first), GPU chỉ dành cho ASR + LLM
VRAM_BUDGET_GB = 4.0          # RTX 3050 Laptop tổng VRAM 4GB
VRAM_ASR_MB    = 950           # Module 3 ASR chiếm tối đa ~950 MB
VRAM_LLM_MB    = 2500          # Module 6 LLM chiếm tối đa ~2.5 GB
CPU_THREADS    = 8             # i7-12650H có 10 cores, để 8 cho pipeline

# ---------------------------------------------------------------------------
# Module 1 – Audio Preprocessing & Signal Enhancement (CPU-only, 0 MB VRAM)
# Đặc tả: module1_specification.md, Mục 6
# ---------------------------------------------------------------------------
AUDIO_SAMPLE_RATE      = 16_000  # Hz (Mono Float32 PCM – tương thích Whisper)
AUDIO_CHUNK_MS         = 32      # ms mỗi frame (512 / 16000 * 1000)
# VAD Hysteresis thresholds (Mục 3.3 – chống nuốt âm /t/, /p/, /k/ tiếng Việt)
VAD_THETA_START        = 0.50    # Ngưỡng mở cổng (P_start)
VAD_THETA_END          = 0.35    # Ngưỡng đóng cổng (P_end)
AGC_TARGET_DBFS        = -18.0   # Mức RMS mục tiêu sau AGC (dBFS)
HPF_CUTOFF_HZ          = 80.0    # High-pass filter cutoff (Hz)
AUDIO_ENABLE_DEEPFILTER = True   # Bật DeepFilterNet3 (48kHz buffered) cho khử ồn sâu

# ---------------------------------------------------------------------------
# Module 2 – Wake-word Detector (CPU, ONNX int8, <3.5ms/frame)
# Đặc tả: blueprint Mục 6, TPR ≥ 96.2%, FAR < 0.5/h
# ---------------------------------------------------------------------------
WAKEWORD_MODEL_PATH    = str(BASE_DIR / "models" / "ai_star_light_openwakeword.onnx")
WAKEWORD_THRESHOLD     = 0.75    # θ_wake ≥ 0.75 theo blueprint Mục 4.1
WAKEWORD_HYSTERESIS_MS = 192     # Cửa sổ làm mượt Hysteresis (6 frames × 32ms = 192ms)

# ---------------------------------------------------------------------------
# Module 3 – Streaming ASR (GPU, ~900MB VRAM)
# Model: PhoWhisper-small weights qua Faster-Whisper / CTranslate2
# Đặc tả: blueprint Mục 6 – WER ≤ 9.5%, VRAM ~850-950 MB
# ---------------------------------------------------------------------------
ASR_MODEL_PATH         = str(BASE_DIR / "models" / "phowhisper-small-ct2")

# ---------------------------------------------------------------------------
# Module 4 – NLU (PhoBERT-Joint ONNX)
# ---------------------------------------------------------------------------
NLU_MODEL_PATH         = str(BASE_DIR / "models" / "phobert_joint_meeting_nlu.onnx")
NLU_TOKENIZER_PATH     = str(BASE_DIR / "models" / "phobert_nlu" / "tokenizer")

# ---------------------------------------------------------------------------
# Module 5 – Context Manager (MemGPT-style Hierarchical Memory, CPU, 0 MB VRAM)
# Đặc tả: module5_specification.md, Mục 2, 3, 6
# ---------------------------------------------------------------------------
CONTEXT_MAX_WORKING_TURNS       = 12     # Giới hạn số lượt thoại ngắn hạn (FIFO: 10-15 turns)
CONTEXT_MAX_TOKEN_BUDGET        = 3000   # Token budget tối đa (Knapsack constraint B_max = 3000)
CONTEXT_MEMORY_PRESSURE_RATIO   = 0.70   # Ngưỡng kích hoạt Eviction (>= 70% capacity)
CONTEXT_TOPIC_SHIFT_THRESHOLD   = 0.42   # Ngưỡng phát hiện chuyển đổi chủ đề (Cosine sim < 0.42)
CONTEXT_EXPONENTIAL_DECAY_GAMMA = 0.2    # Hệ số suy giảm mũ theo thời gian gamma = 0.2
CONTEXT_HYBRID_ALPHA            = 0.5    # Trọng số tương đồng ngữ nghĩa (alpha = 0.5)
CONTEXT_HYBRID_BETA             = 0.3    # Trọng số có mặt thực thể (beta = 0.3)
CONTEXT_HYBRID_DELTA            = 0.2    # Trọng số độ tươi thời gian (delta = 0.2)
CONTEXT_ARCHIVAL_PATH           = str(BASE_DIR / "data" / "archival_memory.db")

# ---------------------------------------------------------------------------
# Module 6 – Brain / LLM (GPU, ~2.2 GB VRAM)
# Model: Qwen2.5-3B-Instruct GGUF int4 qua llama-cpp-python
# Đặc tả: blueprint Mục 6 – VMLU 62.5pts, TTFT ≤ 350ms trên RTX 3050
# ---------------------------------------------------------------------------
LLM_MODEL_PATH          = str(BASE_DIR / "models" / "qwen2.5")
LLM_MODEL_NAME          = "Qwen2.5-3B-Instruct"    # KHÔNG dùng 7B – vượt VRAM 4GB
LLM_MODEL_FILE          = "qwen2.5-3b-instruct-q4_k_m.gguf"  # GGUF int4 ~2.2 GB (khớp tên chữ thường chuẩn Linux/Docker)
LLM_MAX_NEW_TOKENS      = 512
LLM_TEMPERATURE         = 0.7
LLM_TOP_P               = 0.9
LLM_GPU_LAYERS          = -1     # -1 = toàn bộ layer lên GPU (CUDA)
LLM_GRAMMAR_MASKING     = True   # Enforce JSON Function Calling output format
LLM_CONTEXT_WINDOW      = 4096   # Context window Qwen2.5-3B

# RAG Engine (Dense BGE-M3 + Sparse BM25 + RRF)
RAG_VECTOR_DB_PATH      = str(BASE_DIR / "data" / "vector_store")
RAG_DENSE_MODEL         = "BAAI/bge-m3"   # Dense embedding (blueprint Mục 6)
RAG_TOP_K               = 5              # K trong Hit Rate@K=3 KPI

# ---------------------------------------------------------------------------
# Module 7 – Output Generator (CPU, 0 MB VRAM)
# TTS: Kokoro-82M / VITS Vietnamese ONNX + Punctuation Splitter
# Đặc tả: blueprint Mục 6 – MOS ≥ 4.18, TTFS < 100ms trên CPU
# ---------------------------------------------------------------------------
TTS_MODEL_PATH          = str(BASE_DIR / "models" / "kokoro_tts" / "kokoro-82m-vi.onnx")
TTS_LENGTH_SCALE        = 1.50   # Làm chậm tốc độ đọc (~1.5x duration) cho âm tiết tiếng Việt rõ chữ
WEBSOCKET_HOST          = "0.0.0.0"
WEBSOCKET_PORT          = 8765

# ---------------------------------------------------------------------------
# Pipeline Orchestrator & Playback Lock (Giai đoạn 1)
# ---------------------------------------------------------------------------
PIPELINE_LISTEN_TIMEOUT_SEC     = 12.0  # Timeout chờ người dùng nói sau wake-word
PIPELINE_PROCESSING_TIMEOUT_SEC = 35.0  # Timeout chống treo khi đang xử lý NLU/RAG/LLM
AUDIO_POST_TTS_COOLDOWN_MS      = 250   # Khoảng xả vang sau khi phát hết TTS audio (ms)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL               = "INFO"   # DEBUG | INFO | WARNING | ERROR
LOG_DIR                 = str(BASE_DIR / "logs")


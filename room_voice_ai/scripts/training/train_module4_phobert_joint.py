"""
scripts/training/train_module4_phobert_joint.py
================================================
TRAIN SCRIPT: PhoBERT-Joint Intent+Slot NLU cho Module 4
Theo đặc tả: Doc/module4_specification.md

Pipeline:
  1. Download vinai/phobert-base-v2 (base model)
  2. Xây dựng synthetic Vietnamese meeting dataset (~3000 mẫu)
  3. Fine-tune dual-head joint model (Intent + BIO Slot Tagging)
     - Loss: L_joint = 0.5 * L_intent + 0.5 * L_slot
  4. Export PyTorch → ONNX
  5. Quantize ONNX float32 → int8 (~115MB)
  6. Validate: latency ≤ 35ms trên CPU

Chạy:
  cd room_voice_ai
  python scripts/training/train_module4_phobert_joint.py
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent.parent  # room_voice_ai/
MODEL_DIR     = BASE_DIR / "models" / "phobert_nlu"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"
ONNX_PATH     = BASE_DIR / "models" / "phobert_joint_meeting_nlu.onnx"
ONNX_INT8     = BASE_DIR / "models" / "phobert_joint_meeting_nlu_int8.onnx"
DATA_DIR      = BASE_DIR / "data" / "nlu_training"
CHECKPOINT    = MODEL_DIR / "checkpoint_joint.pt"

# ─────────────────────────────────────────────────────────────────────────────
# Label spaces (theo module4_specification.md §6)
# ─────────────────────────────────────────────────────────────────────────────
INTENT_LABELS = [
    "Summarize_Meeting",
    "Query_Project_Knowledge",
    "Assign_Action_Item",
    "Schedule_Followup",
    "Explain_Technical_Concept",
    "Chitchat_Clarification",
]

SLOT_LABELS = [
    "O",
    "B-PER", "I-PER",
    "B-TIME", "I-TIME",
    "B-TASK", "I-TASK",
    "B-TOPIC", "I-TOPIC",
    "B-TOOL", "I-TOOL",
]

INTENT2ID = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}
SLOT2ID   = {lbl: i for i, lbl in enumerate(SLOT_LABELS)}
ID2INTENT = {i: lbl for lbl, i in INTENT2ID.items()}
ID2SLOT   = {i: lbl for lbl, i in SLOT2ID.items()}

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Synthetic Dataset Generation
# ─────────────────────────────────────────────────────────────────────────────

# Template database tiếng Việt cho từng Intent
TEMPLATES = {
    "Assign_Action_Item": [
        ("Giao cho {PER} {TASK} trước {TIME}", ["PER", "TASK", "TIME"]),
        ("Nhờ {PER} {TASK} vào {TIME}", ["PER", "TASK", "TIME"]),
        ("Anh {PER} phụ trách {TASK} hạn {TIME}", ["PER", "TASK", "TIME"]),
        ("{PER} ơi làm {TASK} trước {TIME} nhé", ["PER", "TASK", "TIME"]),
        ("Giao {PER} xử lý {TASK}", ["PER", "TASK"]),
        ("Task cho {PER}: {TASK}", ["PER", "TASK"]),
        ("Nhờ anh {PER} kiểm tra {TASK} ngay hôm nay", ["PER", "TASK"]),
        ("Bạn {PER} viết báo cáo {TASK} trước {TIME}", ["PER", "TASK", "TIME"]),
        ("Chị {PER} deploy {TASK} trước {TIME}", ["PER", "TASK", "TIME"]),
        ("Action item: {PER} phải hoàn thành {TASK} vào {TIME}", ["PER", "TASK", "TIME"]),
        ("Tạo ticket trên {TOOL} giao cho {PER} {TASK} trước {TIME}", ["TOOL", "PER", "TASK", "TIME"]),
        ("Giao cho {PER} cập nhật {TASK} trên {TOOL} vào {TIME}", ["PER", "TASK", "TOOL", "TIME"]),
        ("Nhờ {PER} mở issue {TASK} trên {TOOL}", ["PER", "TASK", "TOOL"]),
        ("Giao dự án {TASK} cho {PER} hoàn thiện trước {TIME}", ["TASK", "PER", "TIME"]),
    ],
    "Summarize_Meeting": [
        ("Tóm tắt lại những gì đã bàn", []),
        ("Tổng hợp cuộc họp hôm nay", []),
        ("Cho tôi nghe kết luận của buổi họp", []),
        ("Liệt kê các điểm chính đã thống nhất", []),
        ("Recap lại nội dung họp từ đầu", []),
        ("Tóm tắt tiến độ dự án {TOPIC}", ["TOPIC"]),
        ("Kết luận cuộc thảo luận về {TOPIC}", ["TOPIC"]),
        ("Tổng hợp quyết định liên quan đến {TOPIC}", ["TOPIC"]),
        ("Tóm gọn những gì đã bàn về {TOPIC} hôm nay", ["TOPIC"]),
        ("Highlight các action items vừa được đề ra", []),
        ("Gửi tóm tắt cuộc họp qua {TOOL}", ["TOOL"]),
        ("Tổng hợp nội dung về {TOPIC} và lưu lên {TOOL}", ["TOPIC", "TOOL"]),
    ],
    "Query_Project_Knowledge": [
        ("Tìm tài liệu về {TOPIC}", ["TOPIC"]),
        ("Tra cứu thông tin liên quan đến {TOPIC}", ["TOPIC"]),
        ("Hồ sơ thiết kế {TOPIC} ở đâu", ["TOPIC"]),
        ("Cho tôi xem tài liệu kỹ thuật {TOPIC}", ["TOPIC"]),
        ("Lấy thông tin về {TOPIC} từ cơ sở tri thức", ["TOPIC"]),
        ("Kiến thức về {TOPIC} là gì", ["TOPIC"]),
        ("Có tài liệu nào về {TOPIC} không", ["TOPIC"]),
        ("Tra cứu {TOPIC} trong hệ thống", ["TOPIC"]),
        ("Tìm kiếm {TOPIC} trong kho tài liệu", ["TOPIC"]),
        ("Tài liệu về {TOPIC} đã được cập nhật chưa", ["TOPIC"]),
        ("Tìm tài liệu về {TOPIC} trên {TOOL}", ["TOPIC", "TOOL"]),
        ("Tra cứu hồ sơ {TOPIC} trong {TOOL}", ["TOPIC", "TOOL"]),
    ],
    "Schedule_Followup": [
        ("Lên lịch họp tiếp theo vào {TIME}", ["TIME"]),
        ("Đặt lịch cuộc họp {TIME}", ["TIME"]),
        ("Hẹn gặp lại vào {TIME}", ["TIME"]),
        ("Chốt lịch họp cho {TIME}", ["TIME"]),
        ("Thêm cuộc họp vào lịch ngày {TIME}", ["TIME"]),
        ("Book phòng họp lúc {TIME}", ["TIME"]),
        ("Nhắc nhở họp vào {TIME}", ["TIME"]),
        ("Tạo cuộc họp follow-up vào {TIME}", ["TIME"]),
        ("Lên lịch review sprint vào {TIME}", ["TIME"]),
        ("Meeting tiếp theo đặt vào {TIME} nhé", ["TIME"]),
        ("Đặt lịch cuộc họp trên {TOOL} vào {TIME}", ["TOOL", "TIME"]),
        ("Lên lịch review sprint qua {TOOL} lúc {TIME}", ["TOOL", "TIME"]),
    ],
    "Explain_Technical_Concept": [
        ("Giải thích {TOPIC} là gì", ["TOPIC"]),
        ("Kiến trúc {TOPIC} hoạt động thế nào", ["TOPIC"]),
        ("{TOPIC} là gì và dùng để làm gì", ["TOPIC"]),
        ("Cho tôi hiểu về {TOPIC}", ["TOPIC"]),
        ("Giải thích khái niệm {TOPIC} đơn giản", ["TOPIC"]),
        ("Tại sao chúng ta dùng {TOPIC}", ["TOPIC"]),
        ("So sánh {TOPIC} với các giải pháp khác", ["TOPIC"]),
        ("Cách implement {TOPIC} trong dự án", ["TOPIC"]),
        ("Ưu điểm của {TOPIC} là gì", ["TOPIC"]),
        ("Hướng dẫn sử dụng {TOPIC}", ["TOPIC"]),
        ("Hướng dẫn tích hợp {TOPIC} với {TOOL}", ["TOPIC", "TOOL"]),
    ],
    "Chitchat_Clarification": [
        ("Bạn có hiểu không", []),
        ("Ý tôi là gì bạn có nắm không", []),
        ("Đã rõ chưa", []),
        ("Mọi người đồng ý không", []),
        ("Ai có câu hỏi không", []),
        ("Tiếp theo chúng ta làm gì", []),
        ("Cảm ơn mọi người", []),
        ("Cuộc họp kết thúc", []),
        ("Không có vấn đề gì", []),
        ("Oke vậy nhé", []),
    ],
}

# Danh sách fill-in values cho slots
SLOT_VALUES = {
    "PER": [
        "Tuấn", "Minh", "Lan", "Hùng", "Phương", "Đức", "Thu",
        "Hải", "Quân", "Linh", "Nam", "Hoa", "Bình", "Dũng", "Trang",
        "Khoa", "Thành", "Cường", "Nga", "Hiếu",
    ],
    "TASK": [
        "kiểm tra lỗi API", "viết unit test", "review code", "deploy backend",
        "sửa bug login", "thiết kế database", "viết tài liệu", "fix lỗi frontend",
        "tối ưu query", "cập nhật README", "deploy staging", "merge pull request",
        "refactor module auth", "viết script migration", "kiểm tra bảo mật",
        "implement OAuth", "test API endpoint", "build docker image",
        "cấu hình CI/CD", "debug websocket",
    ],
    "TIME": [
        "5h chiều nay", "3h chiều nay", "trưa nay", "tối nay",
        "sáng mai", "chiều mai", "ngày mai", "thứ Hai tuần sau",
        "cuối tuần này", "trước 17h", "trước 12h", "15 phút nữa",
        "30 phút nữa", "1 tiếng nữa", "ngày 15", "tuần sau",
        "đầu tháng 12 năm nay", "cuối tháng mười hai",
    ],
    "TOPIC": [
        "gRPC", "REST API", "WebSocket", "Docker", "Kubernetes",
        "microservices", "authentication", "JWT", "database schema",
        "CI/CD pipeline", "React frontend", "FastAPI backend", "Redis cache",
        "PostgreSQL", "MongoDB", "NGINX", "load balancing",
        "OAuth 2.0", "message queue", "Kafka",
    ],
    "TOOL": [
        "Jira", "Slack", "GitHub", "GitLab", "Confluence",
        "Notion", "Trello", "Zoom", "Teams", "Google Meet",
    ],
}


def fill_template(template: str, slot_types: list[str]) -> tuple[str, dict[str, str]]:
    """Điền giá trị vào template và trả về câu + slot dict."""
    filled = template
    slots: dict[str, str] = {}
    for slot_type in slot_types:
        value = random.choice(SLOT_VALUES.get(slot_type, ["unknown"]))
        placeholder = "{" + slot_type + "}"
        filled = filled.replace(placeholder, value, 1)
        slots[slot_type] = value
    return filled, slots


def text_to_bio_labels(
    text: str,
    slots: dict[str, str],
) -> tuple[list[str], list[str]]:
    """
    Chuyển text + slot dict → tokens + BIO labels.
    Sử dụng word-level tokenization đơn giản và bóc dấu câu ở biên từ (vd: '{PER}:').
    """
    words = text.lower().split()
    clean_words = [w.strip(" ,.;:!?\"'()") for w in words]
    labels = ["O"] * len(words)

    for slot_type, slot_value in slots.items():
        slot_words = [w.strip(" ,.;:!?\"'()") for w in slot_value.lower().split()]
        # Tìm vị trí slot trong clean_words
        for i in range(len(clean_words) - len(slot_words) + 1):
            if clean_words[i:i + len(slot_words)] == slot_words:
                labels[i] = f"B-{slot_type}"
                for j in range(1, len(slot_words)):
                    if i + j < len(labels):
                        labels[i + j] = f"I-{slot_type}"
                break

    return words, labels


def generate_dataset(n_per_intent: int = 500) -> list[dict]:
    """Sinh synthetic dataset cho NLU training."""
    dataset = []

    for intent, templates in TEMPLATES.items():
        intent_id = INTENT2ID[intent]
        count = 0
        while count < n_per_intent:
            template, slot_types = random.choice(templates)
            text, slots = fill_template(template, slot_types)
            words, bio_labels = text_to_bio_labels(text, slots)

            dataset.append({
                "text": text,
                "intent": intent,
                "intent_id": intent_id,
                "words": words,
                "bio_labels": bio_labels,
                "slot_ids": [SLOT2ID.get(lbl, 0) for lbl in bio_labels],
                "slots": slots,
            })
            count += 1

    random.shuffle(dataset)
    logger.info(f"[Dataset] Generated {len(dataset)} samples across {len(INTENT_LABELS)} intents.")
    return dataset


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: PhoBERT-Joint Model Definition
# ─────────────────────────────────────────────────────────────────────────────

def build_joint_model(num_intents: int = 6, num_slots: int = 11):
    """
    Xây dựng PhoBERT-Joint với Dual Task Heads.
    Theo spec module4_specification.md §2.2:
      - Shared Encoder: 12-layer RoBERTa (PhoBERT-base-v2)
      - Intent Head: Linear(768, 6) + Softmax trên [CLS]
      - Slot Head: Linear(768, 11) BIO sequence tagger
    """
    import transformers as _transformers
    from torch import nn

    transformers_mod: Any = _transformers
    AutoModel: Any = transformers_mod.AutoModel

    class PhoBERTJointModel(nn.Module):
        """PhoBERT-base-v2 + Dual Task Heads cho Joint NLU."""

        def __init__(self, model_name: str, num_intents: int = num_intents, num_slots: int = num_slots):
            super().__init__()
            # Shared encoder (ưu tiên nạp offline từ HF cache nếu đã tải sẵn)
            try:
                self.bert = AutoModel.from_pretrained(model_name, local_files_only=True)
            except Exception:
                self.bert = AutoModel.from_pretrained(model_name)
            hidden_size = self.bert.config.hidden_size  # 768 cho phobert-base-v2

            # Intent classification head – dùng [CLS] token
            self.intent_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(hidden_size, num_intents),
            )

            # Slot tagging head – dùng toàn bộ token sequence
            self.slot_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(hidden_size, num_slots),
            )

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any,
            token_type_ids: Any | None = None,
        ):
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            sequence_output = outputs.last_hidden_state  # (B, L, 768)
            cls_output      = sequence_output[:, 0, :]   # (B, 768)

            intent_logits = self.intent_head(cls_output)        # (B, 6)
            slot_logits   = self.slot_head(sequence_output)     # (B, L, 11)

            return intent_logits, slot_logits

    return PhoBERTJointModel


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def _preencode_samples(
    samples: list[dict],
    tokenizer: Any,
    max_length: int = 64,
) -> list[dict]:
    """Mã hóa sẵn input_ids & attention_mask một lần duy nhất để tăng tốc vòng lặp epoch."""
    encoded_list: list[dict] = []
    for sample in samples:
        enc = tokenizer(
            sample["text"],
            max_length=max_length,
            padding=False,
            truncation=True,
        )
        token_ids: list[int] = list(enc["input_ids"])
        attn_mask: list[int] = list(enc["attention_mask"])
        raw_slot_ids: list[int] = sample["slot_ids"]
        aligned_slots: list[int] = [0, *raw_slot_ids[: max_length - 2], 0]
        encoded_list.append(
            {
                "input_ids": token_ids,
                "attention_mask": attn_mask,
                "intent_id": sample["intent_id"],
                "aligned_slots": aligned_slots,
                "seq_len": max(len(token_ids), len(aligned_slots)),
            }
        )
    return encoded_list


def collate_batch(
    samples: list[dict],
    tokenizer: Any,
    max_length: int = 64,
) -> dict:
    """Tạo batch tensors với dynamic padding theo độ dài lớn nhất trong batch (giữ nguyên gióng hàng BIO)."""
    import torch as _torch

    torch: Any = _torch
    pad_id = tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 1

    encoded = samples if (samples and "input_ids" in samples[0]) else _preencode_samples(samples, tokenizer, max_length)
    batch_len = min(max_length, max(item["seq_len"] for item in encoded))

    all_input_ids = []
    all_attn_mask = []
    all_intent_ids = []
    all_slot_ids = []

    for item in encoded:
        ids = item["input_ids"][:batch_len]
        mask = item["attention_mask"][:batch_len]
        slots = item["aligned_slots"][:batch_len]

        if len(ids) < batch_len:
            ids = ids + [pad_id] * (batch_len - len(ids))
            mask = mask + [0] * (batch_len - len(mask))
        if len(slots) < batch_len:
            slots = slots + [-100] * (batch_len - len(slots))

        all_input_ids.append(torch.tensor(ids, dtype=torch.long))
        all_attn_mask.append(torch.tensor(mask, dtype=torch.long))
        all_intent_ids.append(item["intent_id"])
        all_slot_ids.append(torch.tensor(slots, dtype=torch.long))

    return {
        "input_ids": torch.stack(all_input_ids),
        "attention_mask": torch.stack(all_attn_mask),
        "intent_ids": torch.tensor(all_intent_ids, dtype=torch.long),
        "slot_ids": torch.stack(all_slot_ids),
    }


def _make_length_bucketed_batches(encoded_data: list[dict], batch_size: int) -> list[list[dict]]:
    """Tạo các batch có độ dài tương đồng (length bucketing) rồi xáo trộn thứ tự batch để giảm padding thừa."""
    shuffled = list(encoded_data)
    random.shuffle(shuffled)
    bucket_size = batch_size * 8
    batches: list[list[dict]] = []
    for start in range(0, len(shuffled), bucket_size):
        bucket = sorted(shuffled[start : start + bucket_size], key=lambda item: item["seq_len"])
        for i in range(0, len(bucket), batch_size):
            batches.append(bucket[i : i + batch_size])
    random.shuffle(batches)
    return batches


def train_joint_model(
    dataset: list[dict],
    model_name: str = "vinai/phobert-base-v2",
    num_epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3e-5,
    alpha: float = 0.5,  # Joint loss weight (spec §3.4)
):
    """
    Fine-tune PhoBERT-Joint với Joint Multi-Task Loss.
    L_joint = α * L_intent + (1-α) * L_slot   (α=0.5 theo spec)
    Lưu checkpoint tốt nhất theo đồng thời (Val Intent Acc, Val Entity BIO Acc, -Val Joint Loss).
    """
    import torch as _torch
    import transformers as _transformers
    from torch import nn
    from torch.optim import AdamW

    torch: Any = _torch
    transformers_mod: Any = _transformers
    AutoTokenizer: Any = transformers_mod.AutoTokenizer
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[Train] Device: {device} (batch_size={batch_size}, lr={lr}, epochs={num_epochs})")

    # Load tokenizer (ưu tiên thư mục cục bộ nếu đã tồn tại)
    if TOKENIZER_DIR.exists() and (TOKENIZER_DIR / "vocab.txt").exists():
        logger.info(f"[Train] Loading local tokenizer from {TOKENIZER_DIR}...")
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=False)
    else:
        logger.info(f"[Train] Loading tokenizer from {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    # Build model
    logger.info("[Train] Building PhoBERT-Joint model...")
    PhoBERTJoint = build_joint_model(
        num_intents=len(INTENT_LABELS),
        num_slots=len(SLOT_LABELS),
    )
    model = PhoBERTJoint(
        model_name=model_name,
        num_intents=len(INTENT_LABELS),
        num_slots=len(SLOT_LABELS),
    ).to(device)

    # Split train/val (90/10) và pre-encode một lần
    split = int(len(dataset) * 0.9)
    train_data = _preencode_samples(dataset[:split], tokenizer)
    val_data = _preencode_samples(dataset[split:], tokenizer)
    logger.info(f"[Train] Train: {len(train_data)} | Val: {len(val_data)}")

    # Optimizer & Linear decay schedule
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Loss functions
    intent_loss_fn = nn.CrossEntropyLoss()
    slot_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_score: tuple[float, float, float] = (-1.0, -1.0, float("-inf"))
    val_batches = [val_data[j : j + batch_size] for j in range(0, len(val_data), batch_size)]

    for epoch in range(num_epochs):
        t_epoch = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        train_batches = _make_length_bucketed_batches(train_data, batch_size)

        for batch_samples in train_batches:
            batch = collate_batch(batch_samples, tokenizer)

            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            intent_ids = batch["intent_ids"].to(device)
            slot_ids = batch["slot_ids"].to(device)

            # Forward pass
            intent_logits, slot_logits = model(input_ids, attn_mask)

            # Joint Multi-Task Loss (spec §3.4): L = α*L_intent + (1-α)*L_slot
            l_intent = intent_loss_fn(intent_logits, intent_ids)
            l_slot = slot_loss_fn(
                slot_logits.view(-1, len(SLOT_LABELS)),
                slot_ids.view(-1),
            )
            loss = alpha * l_intent + (1 - alpha) * l_slot

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        # Validation (đánh giá cả Intent Acc, Slot Acc, Entity BIO Acc và Val Joint Loss)
        model.eval()
        correct_intent = 0
        total_intents = 0
        correct_slots = 0
        total_slots = 0
        correct_entities = 0
        total_entities = 0
        val_loss_sum = 0.0

        with torch.no_grad():
            for v_samples in val_batches:
                vbatch = collate_batch(v_samples, tokenizer)
                v_in = vbatch["input_ids"].to(device)
                v_mask = vbatch["attention_mask"].to(device)
                v_intent = vbatch["intent_ids"].to(device)
                v_slot = vbatch["slot_ids"].to(device)

                vi_logits, vs_logits = model(v_in, v_mask)
                vl_intent = intent_loss_fn(vi_logits, v_intent)
                vl_slot = slot_loss_fn(vs_logits.view(-1, len(SLOT_LABELS)), v_slot.view(-1))
                val_loss_sum += (alpha * vl_intent + (1 - alpha) * vl_slot).item()

                intent_preds = vi_logits.argmax(dim=-1)
                correct_intent += (intent_preds == v_intent).sum().item()
                total_intents += len(v_intent)

                slot_preds = vs_logits.argmax(dim=-1)
                valid_mask = v_slot != -100
                correct_slots += ((slot_preds == v_slot) & valid_mask).sum().item()
                total_slots += valid_mask.sum().item()

                entity_mask = v_slot > 0
                correct_entities += ((slot_preds == v_slot) & entity_mask).sum().item()
                total_entities += entity_mask.sum().item()

        val_intent_acc = correct_intent / max(total_intents, 1)
        val_slot_acc = correct_slots / max(total_slots, 1)
        val_entity_acc = correct_entities / max(total_entities, 1)
        val_loss = val_loss_sum / max(len(val_batches), 1)
        avg_loss = epoch_loss / max(len(train_batches), 1)
        elapsed_s = time.perf_counter() - t_epoch

        logger.info(
            f"[Epoch {epoch+1:02d}/{num_epochs}] ({elapsed_s:.1f}s) "
            f"TrainLoss={avg_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"IntentAcc={val_intent_acc:.4f} | SlotAcc={val_slot_acc:.4f} | EntityBIOAcc={val_entity_acc:.4f}"
        )

        # Save best checkpoint theo (IntentAcc, EntityBIOAcc, -ValLoss) để tiếp tục tối ưu Slot Head khi Intent đạt 100%
        score = (round(val_intent_acc, 4), round(val_entity_acc, 4), -val_loss)
        if score > best_score:
            best_score = score
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT)
            logger.info(
                f"  → Saved best checkpoint (Intent={val_intent_acc:.4f}, "
                f"EntityBIO={val_entity_acc:.4f}, ValLoss={val_loss:.4f})"
            )

    logger.info(
        f"[Train] ✅ Training complete. Best Intent={best_score[0]:.4f}, "
        f"EntityBIO={best_score[1]:.4f}, ValLoss={-best_score[2]:.4f}"
    )

    # Load best model trên CPU sẵn sàng cho Export ONNX
    model.cpu()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    if tokenizer is not None:
        tokenizer.save_pretrained(TOKENIZER_DIR)
        logger.info(f"[Train] Tokenizer saved → {TOKENIZER_DIR}")

    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Export to ONNX
# ─────────────────────────────────────────────────────────────────────────────

def export_to_onnx(model, tokenizer, onnx_path: Path):
    """Export PyTorch model → ONNX float32 đơn tệp (tương thích opset 14 + dynamic_axes)."""
    import torch as _torch

    torch: Any = _torch
    model.cpu().eval()
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Xóa tệp dữ liệu rời cũ (nếu có từ các lần export dynamo cũ) để tránh nhầm lẫn khi quantize
    for stale_path in (
        onnx_path.with_name(onnx_path.name + ".data"),
        onnx_path.with_name(onnx_path.stem + "-inferred.onnx"),
    ):
        if stale_path.exists():
            stale_path.unlink()

    # Dummy input
    dummy_text = "Giao cho anh Tuấn kiểm tra lỗi API"
    enc = tokenizer(dummy_text, return_tensors="pt", max_length=64,
                    padding="max_length", truncation=True)
    dummy_input_ids = enc["input_ids"]
    dummy_attn_mask = enc["attention_mask"]

    logger.info(f"[ONNX] Exporting model → {onnx_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attn_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["intent_logits", "slot_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "intent_logits": {0: "batch"},
                "slot_logits": {0: "batch", 1: "seq_len"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
    logger.info(f"[ONNX] ✅ Exported → {onnx_path}")


def quantize_onnx_int8(onnx_fp32: Path, onnx_int8: Path):
    """Quantize ONNX float32 → int8 (~130MB), an toàn với đường dẫn Unicode trên Windows."""
    import shutil
    import tempfile

    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

    logger.info(f"[ONNX-INT8] Quantizing {onnx_fp32.name} → {onnx_int8.name} ...")
    # onnx.shape_inference.infer_shapes_path (C++) không ghi được tệp trên đường dẫn chứa ký tự Unicode Windows
    # nên thực hiện lượng tử hóa trong thư mục tạm ASCII rồi sao chép kết quả về đích.
    with tempfile.TemporaryDirectory(prefix="room_nlu_quant_") as tmp_dir:
        tmp_in = Path(tmp_dir) / "model_fp32.onnx"
        tmp_out = Path(tmp_dir) / "model_int8.onnx"
        shutil.copy2(onnx_fp32, tmp_in)
        quantize_dynamic(
            model_input=str(tmp_in),
            model_output=str(tmp_out),
            weight_type=QuantType.QInt8,
        )
        onnx_int8.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_out, onnx_int8)
    size_mb = onnx_int8.stat().st_size / (1024 * 1024)
    logger.info(f"[ONNX-INT8] ✅ Quantized → {onnx_int8} ({size_mb:.1f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Validate ONNX Inference
# ─────────────────────────────────────────────────────────────────────────────

def validate_onnx_inference(onnx_path: Path, tokenizer):
    """Kiểm tra ONNX inference latency và output correctness."""
    import onnxruntime as ort  # type: ignore

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    test_cases = [
        ("Giao cho anh Tuấn kiểm tra lỗi API trước 5h chiều", "Assign_Action_Item"),
        ("Tạo ticket trên Jira giao cho Minh sửa bug login trước 5h chiều nay", "Assign_Action_Item"),
        ("Tóm tắt cuộc họp hôm nay", "Summarize_Meeting"),
        ("Tìm tài liệu về gRPC trong hệ thống", "Query_Project_Knowledge"),
        ("Tìm tài liệu về microservices trên Confluence", "Query_Project_Knowledge"),
        ("Lên lịch họp vào chiều mai", "Schedule_Followup"),
        ("Đặt lịch cuộc họp trên Google Meet vào sáng mai", "Schedule_Followup"),
        ("Giải thích WebSocket là gì", "Explain_Technical_Concept"),
        ("Mọi người có câu hỏi không", "Chitchat_Clarification"),
    ]

    # Warmup 1 lượt để không tính cold-start vào latency trung bình
    warmup_enc = tokenizer(test_cases[0][0], return_tensors="np", max_length=64, truncation=True)
    session.run(
        None,
        {
            "input_ids": warmup_enc["input_ids"].astype(np.int64),
            "attention_mask": warmup_enc["attention_mask"].astype(np.int64),
        },
    )

    logger.info("\n[Validate] === ONNX INFERENCE VALIDATION ===")
    latencies = []
    correct = 0

    for text, expected_intent in test_cases:
        enc = tokenizer(text, return_tensors="np", max_length=64, truncation=True)
        input_feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }

        t0 = time.perf_counter()
        raw_outs: Any = session.run(None, input_feed)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        intent_arr: np.ndarray = np.asarray(raw_outs[0])
        slot_arr: np.ndarray = np.asarray(raw_outs[1])[0]
        pred_intent_id = int(np.argmax(intent_arr[0]))
        pred_intent = ID2INTENT[pred_intent_id]
        is_correct = pred_intent == expected_intent
        if is_correct:
            correct += 1

        words = text.split()
        bio_tags = [
            f"{w}:{ID2SLOT[int(np.argmax(slot_arr[idx + 1]))]}"
            for idx, w in enumerate(words)
            if idx + 1 < len(slot_arr) and int(np.argmax(slot_arr[idx + 1])) != 0
        ]

        status = "✅" if is_correct else "❌"
        logger.info(
            f"  {status} [{latency_ms:5.1f}ms] '{text[:50]}'\n"
            f"       Pred: {pred_intent} | Expected: {expected_intent} | Neural BIO: {bio_tags}"
        )

    avg_lat = float(np.mean(latencies))
    acc = correct / len(test_cases)
    kpi_lat = avg_lat <= 35.0

    logger.info("\n[Validate] === KẾT QUẢ ===")
    logger.info(f"  Intent Accuracy : {acc:.2%} ({correct}/{len(test_cases)})")
    logger.info(f"  Avg Latency     : {avg_lat:.2f} ms  (KPI ≤ 35ms)")
    logger.info(f"  Latency KPI     : {'✅ ĐẠT' if kpi_lat else '❌ KHÔNG ĐẠT'}")

    # Deploy int8 model sang primary ONNX path và dọn tệp tạm trung gian
    import shutil

    if ONNX_INT8.exists():
        shutil.copy2(ONNX_INT8, ONNX_PATH)
        ONNX_INT8.unlink()
        logger.info(f"\n[Deploy] ✅ Deployed int8 model → {ONNX_PATH}")
    return kpi_lat, avg_lat, acc


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train PhoBERT-Joint NLU cho Module 4.")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Huấn luyện lại từ đầu và export lại ONNX ngay cả khi đã có checkpoint cũ.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Số epoch fine-tune PhoBERT-Joint (mặc định: 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size huấn luyện (mặc định: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-5,
        help="Learning rate AdamW (mặc định: 3e-5).",
    )
    parser.add_argument(
        "--n-per-intent",
        type=int,
        default=500,
        help="Số mẫu synthetic sinh ra cho mỗi Intent (mặc định: 500).",
    )
    args = parser.parse_args(argv)

    logger.info("=" * 65)
    logger.info("  TRAIN MODULE 4: PhoBERT-Joint NLU")
    logger.info("  Theo đặc tả: Doc/module4_specification.md")
    logger.info("=" * 65)

    start_total = time.time()

    # STEP 1: Generate dataset
    logger.info("\n[Step 1] Tạo synthetic Vietnamese meeting dataset...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    dataset = generate_dataset(n_per_intent=args.n_per_intent)  # mặc định 500 × 6 = 3,000 mẫu
    slot_counts = {
        lbl: sum(sample["bio_labels"].count(lbl) for sample in dataset)
        for lbl in SLOT_LABELS
        if lbl.startswith("B-")
    }

    # Save dataset
    dataset_path = DATA_DIR / "meeting_nlu_dataset.json"
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    logger.info(
        f"[Step 1] ✅ Dataset saved → {dataset_path} ({len(dataset)} samples | B-slots={slot_counts})"
    )

    # STEP 2: Fine-tune or load checkpoint
    if CHECKPOINT.exists() and TOKENIZER_DIR.exists() and not args.force_retrain:
        logger.info(f"\n[Step 2] ✅ Đã tìm thấy checkpoint đã train hoàn tất → {CHECKPOINT}")
        logger.info("  Nạp checkpoint và tokenizer để tiến hành Export ONNX (dùng --force-retrain để train lại)...")
        import torch as _torch
        import transformers as _transformers

        torch_mod: Any = _torch
        transformers_mod: Any = _transformers
        AutoTokenizer: Any = transformers_mod.AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=False)
        PhoBERTJoint = build_joint_model(num_intents=len(INTENT_LABELS), num_slots=len(SLOT_LABELS))
        model = PhoBERTJoint(model_name="vinai/phobert-base-v2", num_intents=len(INTENT_LABELS), num_slots=len(SLOT_LABELS))
        model.load_state_dict(torch_mod.load(CHECKPOINT, map_location="cpu"))
    else:
        logger.info(
            f"\n[Step 2] Fine-tuning PhoBERT-Joint ({args.epochs} epochs, batch_size={args.batch_size}, lr={args.lr})..."
        )
        model, tokenizer = train_joint_model(
            dataset=dataset,
            model_name="vinai/phobert-base-v2",
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            alpha=0.5,  # Joint loss α = 0.5 theo spec §3.4
        )

    # STEP 3: Export ONNX float32
    onnx_fp32 = MODEL_DIR / "phobert_joint_fp32.onnx"
    if not onnx_fp32.exists() or args.force_retrain:
        logger.info("\n[Step 3] Export ONNX float32...")
        export_to_onnx(model, tokenizer, onnx_fp32)
    else:
        logger.info(f"\n[Step 3] ✅ Đã tìm thấy ONNX float32 → {onnx_fp32}")

    # STEP 4: Quantize to int8
    logger.info("\n[Step 4] Quantize → ONNX int8 (~115MB)...")
    quantize_onnx_int8(onnx_fp32, ONNX_INT8)

    # STEP 5: Validate
    logger.info("\n[Step 5] Validate ONNX inference (latency KPI ≤ 35ms)...")
    kpi_ok, avg_lat, acc = validate_onnx_inference(ONNX_INT8, tokenizer)

    total_time = time.time() - start_total
    logger.info("\n" + "=" * 65)
    logger.info("  ✅ TRAIN MODULE 4 HOÀN TẤT")
    logger.info(f"  Model: {ONNX_PATH}")
    logger.info(f"  Intent Accuracy: {acc:.2%}")
    logger.info(f"  Avg Latency: {avg_lat:.2f} ms  ({'✅ ĐẠT KPI' if kpi_ok else '❌ KHÔNG ĐẠT KPI'})")
    logger.info(f"  Tổng thời gian: {total_time/60:.1f} phút")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()

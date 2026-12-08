# Đặc tả Yêu cầu Chức năng: `room_voice_demo` (Local AI Meeting Web App)

> **Phạm vi tài liệu**: Tài liệu này chốt bộ chức năng chuẩn mặc định cho ứng dụng phòng họp AI thử nghiệm cục bộ (`room_voice_demo`), thiết kế tối ưu cho bài toán **1 người tự kiểm thử ở local Windows** trên phần cứng **8 GB RAM / RTX 3050 4 GB VRAM**, kết nối trực tiếp với **7 module AI** của `room_voice_ai/` (`RooM Voice AI v1.1`).

---

## 1. Kiến trúc & Công nghệ Nền tảng Đã Chốt

| Thành phần | Lựa chọn đã chốt | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Nền tảng** | Local Web App (`http://127.0.0.1:8000`) | Giao diện 1 trang thoáng gọn kèm các Modal Window điều hướng phụ |
| **Backend** | **100% Python** (`FastAPI` + `Uvicorn` + `asyncio`) | Chạy chung tiến trình & `EventBus` với `RooMPipeline` |
| **Frontend** | `HTML + CSS + Vanilla JS` tĩnh | Không cần Node.js, không `npm build`, nhẹ RAM |
| **Database** | **`SQLite` cục bộ** (`room_voice_demo/data/demo_meetings.db`) | 5 bảng: `meetings`, `utterances`, `assistant_messages`, `action_items`, `schedules` |
| **Audio I/O** | `sounddevice` (Mic `16 kHz / 512 mẫu` & Loa `24 kHz`) | Hỗ trợ kèm tùy chọn phát loa trình duyệt (Web Audio API) |
| **RAG & Memory** | Kế thừa `FAISS (BGE-M3 CPU) + BM25 + RRF` & `ContextManager` | Gắn WebSocket ảo vào `Module 7` & đọc `EventBus` |

---

## 2. Bảng Danh sách 13 Chức năng Đầy đủ

**Tổng số: `13 chức năng`** — gồm **8 Bắt buộc (Core)**, **4 Rất nên có (High Value)** và **1 Bổ trợ nghiên cứu (Research Telemetry)**. *(Trong đó có 3 chức năng thiết yếu được bổ sung thêm để thành app cuộc họp hoàn chỉnh khi test 1 mình: `F1`, `F4`, `F13`.)*

| Mã | Nhóm | Tên chức năng | Mô tả chi tiết | Module AI thể hiện | Độ cần thiết |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **F1** | Phòng họp & Phiên họp | **Quản lý Phiên họp & Lịch sử** | Tạo phiên họp mới (tên họp, người tham gia), Kết thúc phiên, chuyển/xem lại toàn bộ nội dung các phiên họp cũ lưu trong `SQLite`. | Toàn Pipeline + `SQLite` | **Bắt buộc** |
| **F2** | Âm thanh & Thiết bị | **Chọn Micro/Loa, Mute & Giả lập Người nói** | Chọn thiết bị Micro/Loa Windows (`sounddevice`), nút Mute Mic nhanh, và chọn vai người phát biểu (`Speaker_1 / Speaker_2`) khi test 1 mình. | Module 1 + Module 5 | **Bắt buộc** |
| **F3** | Trạng thái & Tín hiệu | **Đèn Trạng thái 4 Pha, Mức VAD & Wake-Word** | Thanh đo năng lượng dBFS, chỉ báo `P(Speech)`, điểm kích hoạt `"AI Star Light"` và trạng thái `IDLE / LISTENING / PROCESSING / RESPONDING`. | Module 1 & Module 2 | **Bắt buộc** |
| **F4** | Công cụ Test nhanh | **Giả lập Wake-Word & Nhập Lệnh Text** | Nút 1-click bật `LISTENING` không cần gọi miệng, và ô gõ chữ gửi thẳng vào Module 4 để test nhanh NLU/RAG/LLM/TTS ban đêm hoặc khi ồn. | Pipeline + Module 4 $\to$ 7 | **Rất nên có** |
| **F5** | Nhận diện Giọng nói | **Phụ đề Cuộc họp Thời gian thực (Live ASR)** | Hiện chữ chạy `partial` $\to$ `final` theo thời gian thực, chuẩn hóa code-switching IT (`gRPC`, `API`, `Jira`, `deploy`) và lưu lịch sử hội thoại. | Module 3 | **Bắt buộc** |
| **F6** | Hiểu Ngôn ngữ | **Phân tích Ý định & Thực thể (NLU Inspector)** | Tự động gắn nhãn Intent (6 loại) + trích xuất Slots (`PER`, `TASK`, `TIME`, `Absolute_Deadline` ISO-8601, `TOPIC`, `TOOL`) dưới mỗi câu nói. | Module 4 | **Bắt buộc** |
| **F7** | Trí tuệ & Hỏi đáp | **Chat Trợ lý AI & Trích dẫn RAG** | Stream từng chữ câu trả lời Markdown từ `Qwen2.5-3B` kèm thẻ nguồn tài liệu RAG (`KB-01..`, thứ hạng RRF) vừa tra cứu. | Module 6 | **Bắt buộc** |
| **F8** | Phản hồi Giọng nói | **Phát Giọng nói Tiếng Việt 24kHz Thời gian thực** | Phát âm thanh TTS từng mệnh đề (`Piper VITS`, đọc chuẩn `"mười bảy giờ"`, `"một trăm phần trăm"`), có nút Tắt tiếng AI / Dừng đọc khẩn cấp. | Module 7 | **Bắt buộc** |
| **F9** | Trí nhớ Phiên họp | **Giám sát Bộ nhớ MemGPT & Rolling Summary** | Hiển thị Chủ đề hiện tại (Topic Shift), các đoạn Rolling Summary khi vượt 70%, và thanh Token Budget (`.../3000`). | Module 5 | **Rất nên có** |
| **F10** | Đầu việc Cuộc họp | **Bảng Action Items (Jira) & Lịch họp Follow-up** | Tự động thu nhận JSON Tool Call (`create_jira_task`, `schedule_meeting`, `send_summary_email`, `export_minutes`), hiển thị bảng đầu việc/lịch họp, tick hoàn thành `OPEN/DONE` lưu `SQLite`. | Module 4 & Module 6 | **Bắt buộc** |
| **F11** | Tri thức Tùy biến | **Nạp Nhanh Tài liệu Tri thức cho RAG** | Dán text hoặc chọn file `.txt`/`.md` trực tiếp trên web $\to$ đánh chỉ mục lại `FAISS (BGE-M3 CPU)` + `BM25` tức thì để hỏi đáp ngay. | Module 6 (`RAG`) | **Rất nên có** |
| **F12** | Biên bản Cuộc họp | **Xuất Biên bản Cuộc họp (`.md`)** | Xuất toàn bộ Transcript, Rolling Summary, Action Items và Lịch họp của phiên thành file Markdown tải về máy. | Module 5, 6, 7 + `SQLite` | **Rất nên có** |
| **F13** | Đánh giá Nghiên cứu | **Thanh Thông số Hiệu năng (Latency & VRAM)** | Hiện số đo thời gian xử lý từng lượt (ASR, NLU ms, LLM TTFT / tok/s, TTS TTFS ms) và mức VRAM RTX 3050 đang chiếm. | Toàn hệ thống | **Bổ trợ nghiên cứu** |

---

## 3. Đánh giá Độ Đầy đủ & Giới hạn Phạm vi (Scope Boundary)

Bộ **13 chức năng** trên là **vừa vặn và đầy đủ nhất** cho mục tiêu demo & kiểm chứng nghiên cứu trên máy cá nhân:

1. **Đủ chuẩn một App Cuộc họp mặc định**: Bao phủ trọn vẹn vòng đời một buổi họp thực tế (*Tạo phiên $\to$ Chọn thiết bị mic/loa $\to$ Phụ đề trực tiếp $\to$ Hỏi đáp trợ lý AI $\to$ Theo dõi đầu việc/Lịch họp $\to$ Xuất biên bản `.md` $\to$ Xem lại lịch sử*).
2. **Phô diễn trực quan cả 7 mô hình AI**: Mỗi module trong pipeline (`Audio DSP/VAD`, `OpenWakeWord`, `PhoWhisper`, `PhoBERT-Joint`, `MemGPT Context`, `Hybrid RAG + Qwen2.5`, `Piper VITS TTS`) đều có chỉ báo hoặc thành phần giao diện tương ứng để kiểm chứng kết quả ngay trên màn hình.
3. **Thuận tiện tối đa khi tự test một mình**: Hỗ trợ giả lập Wake-Word / nhập lệnh Text (`F4`), đổi vai người nói giả lập (`F2`), và đo trực tiếp Latency / VRAM (`F13`) nhằm phát hiện sớm hiện tượng chạm trần 4 GB VRAM trên RTX 3050.
4. **Cố ý loại trừ ngoài phạm vi demo**: Không đưa vào hệ thống đăng nhập/Auth phức tạp, WebRTC truyền video đa người qua Internet, hoặc tích hợp OAuth Jira/Google Calendar cloud thật để giữ 100% tính **Local Offline** và nhẹ RAM/VRAM.

---

## 4. Bố cục Giao diện (Single-Page Thưa thoáng + Modal Điều hướng)

Để tránh dồn ép 13 chức năng lên 1 màn hình gây chật chội, giao diện chia làm **1 Màn hình Họp Chính (2 cột thưa thoáng)** kết hợp **4 Modal Window nhỏ điều hướng** trên thanh Top Bar:

- **Màn hình Họp Chính (Luôn hiển thị)**:
  - *Top Bar*: Tên phiên hiện tại + nút Bắt đầu/Kết thúc họp + Đèn trạng thái 4 pha (`IDLE / LISTENING / PROCESSING / RESPONDING`) + Pill chỉ số nhanh (`VRAM`, `tok/s`) + các nút mở Modal (`Phiên họp & Lịch sử`, `Cài đặt Âm thanh`, `Tri thức RAG`, `Chi tiết Hiệu năng`) + nút `Xuất .md`.
  - *Cột Trái (Voice Stage, Phụ đề & NLU)*: Thanh VAD / Wake-Word gọn, danh sách câu nói kèm thẻ Intent/Slots, thanh công cụ dưới cùng (`Chọn Speaker`, `Mute`, `Giả lập Wake-Word`, `Ô nhập Text`).
  - *Cột Phải (AI Copilot & Nghiệp vụ Họp)*: Nửa trên là Chat Assistant streaming + nguồn RAG + nút Stop TTS; nửa dưới có tab chuyển gọn giữa **Action Items & Lịch họp (`F10`)** và **Rolling Summary & Token (`F9`)**.
- **4 Modal Window nhỏ (Bật khi cần, đóng bằng `ESC`/nút đóng)**:
  1. **Modal Phiên họp & Lịch sử (`F1`)**: Tạo cuộc họp mới, đóng phiên, duyệt & mở lại các phiên họp cũ từ `SQLite`.
  2. **Modal Cài đặt Âm thanh (`F2`)**: Chọn Micro, chọn Loa (`sounddevice` vs Web Browser playback), kiểm tra mức mic trước khi họp.
  3. **Modal Tri thức RAG (`F11`)**: Xem các tài liệu hiện có trong Vector Store và nạp thêm `.txt/.md` hoặc đoạn text mới.
  4. **Modal Thông số Hiệu năng (`F13`)**: Bảng chi tiết Latency từng module (ASR, NLU, Context, LLM TTFT/tok-s, TTS TTFS) và theo dõi VRAM GPU/RAM.

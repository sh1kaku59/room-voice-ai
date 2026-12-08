const appState = {
  meetingId: null,
  micActive: false,
  micMuted: false,
  pipelineState: "IDLE",
  streamingChatCard: null,
  ws: null,
  audioCtx: null,
  nextPlayTime: 0,
  activeAudioSources: [],
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const box = $("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function formatTime(tsSec) {
  if (!tsSec) return "";
  return new Date(tsSec * 1000).toLocaleTimeString("vi-VN", { hour12: false });
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json();
}

// ------------------------------------------------------------------
// Pipeline State & Telemetry UI
// ------------------------------------------------------------------
function setPipelineState(stateName) {
  appState.pipelineState = stateName || "IDLE";
  ["IDLE", "LISTENING", "PROCESSING", "RESPONDING"].forEach((s) => {
    const el = $(`state-${s}`);
    if (el) el.classList.toggle("active", s === appState.pipelineState);
  });
  $("tts-status-badge").textContent =
    appState.pipelineState === "RESPONDING" ? "🔊 Đang phát 24kHz..." : "TTS Sẵn sàng";
  $("tts-status-badge").className =
    appState.pipelineState === "RESPONDING" ? "badge badge-live" : "badge badge-muted";
}

function updateTelemetry(tel) {
  if (!tel) return;
  const vUsed = Number(tel.vram_used_mb || 0);
  const vTotal = Math.max(1, Number(tel.vram_total_mb || 4096));
  const speed = Number(tel.llm_tok_per_sec || 0);

  $("pill-vram").textContent = `VRAM ${(vUsed / 1024).toFixed(2)}/${(vTotal / 1024).toFixed(1)} GB`;
  $("pill-speed").textContent = `${speed.toFixed(1)} tok/s`;

  $("tel-gpu").textContent = tel.gpu_name || "RTX 3050";
  $("tel-vram").textContent = `${vUsed.toFixed(0)} / ${vTotal.toFixed(0)} MB`;
  $("tel-nlu").textContent = `${tel.nlu_ms || 0} ms`;
  $("tel-ctx").textContent = `${tel.context_ms || 0} ms`;
  if ($("tel-rag")) $("tel-rag").textContent = `${tel.rag_ms || 0} ms`;
  if ($("tel-wake")) $("tel-wake").textContent = Number(tel.last_wake_confidence || 0).toFixed(2);
  $("tel-ttft").textContent = `${tel.llm_ttft_ms || 0} ms`;
  $("tel-speed").textContent = `${speed.toFixed(1)} tok/s`;
  $("tel-ttfs").textContent = `${tel.tts_ttfs_ms || 0} ms`;
  $("tel-total").textContent = `${tel.total_turn_ms || 0} ms`;
  $("tel-asr-type").textContent = tel.asr_compute_type || "float16";

  const pct = Math.min(100, Math.round((vUsed / vTotal) * 100));
  $("vram-bar-fill").style.width = `${pct}%`;
  $("vram-bar-fill").style.background = pct > 88 ? "#ef4444" : "#3b82f6";
}

function updateMicButtons() {
  const micBtn = $("btn-mic-toggle");
  const muteBtn = $("btn-mute");
  micBtn.textContent = appState.micActive ? "⏹ Tắt Micro" : "🎙️ Bật Micro";
  micBtn.className = appState.micActive ? "btn btn-danger-sm" : "btn btn-primary";
  muteBtn.disabled = !appState.micActive;
  muteBtn.textContent = appState.micMuted ? "🔊 Unmute" : "🔇 Mute";
}

// ------------------------------------------------------------------
// Render Transcript, Chat, Deliverables & Memory
// ------------------------------------------------------------------
function appendUtteranceCard(utt, clearHint = true) {
  const feed = $("transcript-feed");
  if (clearHint && feed.querySelector(".empty-hint")) feed.innerHTML = "";

  const slotsHtml = Object.entries(utt.slots || {})
    .map(([k, v]) => `<span class="badge badge-slot">${escapeHtml(k)}: ${escapeHtml(v)}</span>`)
    .join("");

  const card = document.createElement("div");
  card.className = "utt-card";
  card.innerHTML = `
    <div class="card-meta">
      <span class="speaker-tag">${escapeHtml(utt.speaker_id || "Speaker_1")}</span>
      <span>${formatTime(utt.created_at)}</span>
    </div>
    <div class="card-body">${escapeHtml(utt.raw_text)}</div>
    <div class="nlu-row">
      ${utt.intent ? `<span class="badge badge-intent">${escapeHtml(utt.intent)} (${Number(utt.intent_confidence || 0).toFixed(2)})</span>` : ""}
      ${slotsHtml}
    </div>
  `;
  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;
}

function appendAssistantCard(msg, clearHint = true) {
  const feed = $("chat-feed");
  if (clearHint && feed.querySelector(".empty-hint")) feed.innerHTML = "";

  if (appState.streamingChatCard) {
    appState.streamingChatCard.remove();
    appState.streamingChatCard = null;
  }

  const ragHtml = (msg.rag_sources || [])
    .map((s) => `<span class="badge badge-rag">[${escapeHtml(s.id)}] ${escapeHtml(s.title)} (RRF #${s.rrf_rank})</span>`)
    .join("");

  const card = document.createElement("div");
  card.className = "chat-card";
  card.innerHTML = `
    <div class="card-meta">
      <span class="speaker-tag">🤖 AI Star Light</span>
      <span>${formatTime(msg.created_at)} · ${Number(msg.latency_ms || 0).toFixed(0)} ms</span>
    </div>
    <div class="card-body">${escapeHtml(msg.markdown_text)}</div>
    ${ragHtml ? `<div class="rag-row">${ragHtml}</div>` : ""}
  `;
  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;
}

function updateStreamingChat(markdownText) {
  const feed = $("chat-feed");
  if (feed.querySelector(".empty-hint")) feed.innerHTML = "";
  if (!appState.streamingChatCard) {
    const card = document.createElement("div");
    card.className = "chat-card streaming";
    card.innerHTML = `
      <div class="card-meta"><span class="speaker-tag">🤖 AI Star Light</span><span>Đang suy luận...</span></div>
      <div class="card-body"></div>
    `;
    feed.appendChild(card);
    appState.streamingChatCard = card;
  }
  appState.streamingChatCard.querySelector(".card-body").textContent = markdownText;
  feed.scrollTop = feed.scrollHeight;
}

function renderActionItems(items) {
  const box = $("action-list");
  $("count-actions").textContent = String((items || []).length);
  if (!items || items.length === 0) {
    box.innerHTML = `<div class="empty-hint-sm">Chưa có công việc nào được giao.</div>`;
    return;
  }
  box.innerHTML = "";
  items.forEach((a) => {
    const row = document.createElement("div");
    row.className = `action-row ${a.status === "DONE" ? "done" : ""}`;
    row.innerHTML = `
      <input type="checkbox" ${a.status === "DONE" ? "checked" : ""} />
      <div>
        <div class="action-title">${escapeHtml(a.task_title)}</div>
        <div class="action-sub">${escapeHtml(a.assignee)} · Hạn: ${escapeHtml(a.deadline || "Chưa rõ")} · <code>${escapeHtml(a.priority)}</code></div>
      </div>
    `;
    row.querySelector("input").addEventListener("change", async (e) => {
      const nextStatus = e.target.checked ? "DONE" : "OPEN";
      await api(`/api/actions/${a.id}`, {
        method: "PATCH",
        body: JSON.stringify({ status: nextStatus }),
      });
      a.status = nextStatus;
      row.classList.toggle("done", nextStatus === "DONE");
    });
    box.appendChild(row);
  });
}

function renderSchedules(schedules) {
  const box = $("schedule-list");
  if (!schedules || schedules.length === 0) {
    box.innerHTML = `<div class="empty-hint-sm">Chưa có lịch họp nào được đặt.</div>`;
    return;
  }
  box.innerHTML = schedules
    .map(
      (s) => `
    <div class="action-row">
      <div>
        <div class="action-title">📅 ${escapeHtml(s.meeting_title)}</div>
        <div class="action-sub">${escapeHtml(s.start_time)} · ${s.duration_minutes} phút</div>
      </div>
    </div>`
    )
    .join("");
}

function renderMemory(mem) {
  if (!mem) return;
  $("mem-topic").textContent = mem.current_topic || "General Technical Discussion";
  const used = Number(mem.estimated_tokens || 0);
  const maxB = Math.max(1, Number(mem.max_token_budget || 3000));
  $("token-count-text").textContent = `${used} / ${maxB}`;
  $("token-bar-fill").style.width = `${Math.min(100, Math.round((used / maxB) * 100))}%`;

  const profiles = mem.speaker_profiles || {};
  $("speaker-profiles-chips").innerHTML = Object.entries(profiles)
    .map(([spk, info]) => `<span class="badge badge-info">${escapeHtml(spk)} (${info.turn_count || 0} lượt)</span>`)
    .join("");

  const summaries = mem.rolling_summaries || [];
  $("rolling-summary-list").innerHTML = summaries.length
    ? summaries.map((s) => `<div class="utt-card"><div class="card-body">${escapeHtml(s)}</div></div>`).join("")
    : `<div class="empty-hint-sm">Chưa kích hoạt tóm tắt trung hạn.</div>`;
}

function renderMeetingDetail(meeting) {
  if (!meeting) return;
  appState.meetingId = meeting.id;
  $("meeting-title-pill").textContent = meeting.title || "Cuộc họp";

  const feed = $("transcript-feed");
  feed.innerHTML = "";
  if ((meeting.utterances || []).length === 0) {
    feed.innerHTML = `<div class="empty-hint">Chưa có phát ngôn nào. Bấm <b>Bật Micro</b> hoặc nhập lệnh test ở dưới.</div>`;
  } else {
    meeting.utterances.forEach((u) => appendUtteranceCard(u, false));
  }

  const chatFeed = $("chat-feed");
  chatFeed.innerHTML = "";
  if ((meeting.assistant_messages || []).length === 0) {
    chatFeed.innerHTML = `<div class="empty-hint">Câu trả lời của <b>AI Star Light</b> kèm nguồn RAG sẽ hiển thị tại đây.</div>`;
  } else {
    meeting.assistant_messages.forEach((m) => appendAssistantCard(m, false));
  }

  renderActionItems(meeting.action_items || []);
  renderSchedules(meeting.schedules || []);
  renderMemory({
    current_topic: meeting.current_topic,
    estimated_tokens: meeting.estimated_tokens,
    max_token_budget: 3000,
    rolling_summaries: meeting.rolling_summary ? meeting.rolling_summary.split("\n").filter(Boolean) : [],
  });
}

// ------------------------------------------------------------------
// Browser Web Audio API (chỉ chạy khi chọn chế độ loa trình duyệt)
// ------------------------------------------------------------------
async function ensureAudioContext(sampleRate = 24000) {
  if (!appState.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    appState.audioCtx = new Ctx({ sampleRate });
    appState.nextPlayTime = appState.audioCtx.currentTime;
  }
  if (appState.audioCtx.state === "suspended") {
    try {
      await appState.audioCtx.resume();
    } catch (_) {
      /* Bỏ qua nếu trình duyệt chặn ngoài user gesture */
    }
  }
  return appState.audioCtx;
}

function stopBrowserAudio() {
  (appState.activeAudioSources || []).forEach((src) => {
    try {
      src.stop();
    } catch (_) {
      /* Đã dừng */
    }
  });
  appState.activeAudioSources = [];
  if (appState.audioCtx) {
    appState.nextPlayTime = appState.audioCtx.currentTime;
  }
}

async function playBrowserPCM24k(b64Data, sampleRate = 24000) {
  if (!b64Data) return;
  const ctx = await ensureAudioContext(sampleRate);
  if (!ctx) return;
  const binary = atob(b64Data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  const i16 = new Int16Array(bytes.buffer);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i += 1) f32[i] = i16[i] / 32768.0;

  const buffer = ctx.createBuffer(1, f32.length, sampleRate);
  buffer.copyToChannel(f32, 0);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  const startAt = Math.max(ctx.currentTime, appState.nextPlayTime);
  appState.activeAudioSources.push(src);
  src.onended = () => {
    appState.activeAudioSources = appState.activeAudioSources.filter((s) => s !== src);
  };
  src.start(startAt);
  appState.nextPlayTime = startAt + buffer.duration;
}

// ------------------------------------------------------------------
// WebSocket Real-time Connection
// ------------------------------------------------------------------
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  appState.ws = ws;

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    switch (msg.type) {
      case "snapshot": {
        const d = msg.data;
        appState.micActive = Boolean(d.mic_active);
        appState.micMuted = Boolean(d.mic_muted);
        updateMicButtons();
        setPipelineState(d.pipeline_state);
        updateTelemetry(d.telemetry);
        $("speaker-select").value = d.active_speaker_id || "Speaker_1";
        renderMeetingDetail(d.active_meeting);
        break;
      }
      case "vad_level": {
        const db = Number(msg.rms_db ?? -60);
        const pct = Math.max(0, Math.min(100, Math.round(((db + 60) / 55) * 100)));
        $("vad-meter-fill").style.width = `${pct}%`;
        $("rms-label").textContent = `${db.toFixed(1)} dBFS`;
        $("vad-badge").textContent = msg.is_speech ? "Đang nói" : "Im lặng";
        $("vad-badge").className = msg.is_speech ? "badge badge-live" : "badge badge-muted";
        break;
      }
      case "wake_word": {
        $("wake-badge").textContent = `Wake: ${Number(msg.confidence || 0).toFixed(2)}`;
        $("wake-badge").classList.remove("hidden");
        showToast(`Đã nhận từ khóa: ${msg.keyword}`);
        break;
      }
      case "pipeline_state":
        setPipelineState(msg.state);
        if (msg.state === "IDLE") {
          $("partial-transcript-bar").classList.add("hidden");
          if (appState.streamingChatCard) {
            appState.streamingChatCard.remove();
            appState.streamingChatCard = null;
          }
        }
        break;
      case "transcript_partial":
        $("partial-speaker").textContent = msg.speaker_id || "Speaker_1";
        $("partial-text").textContent = msg.text || "...";
        $("partial-transcript-bar").classList.remove("hidden");
        break;
      case "transcript_final":
        $("partial-transcript-bar").classList.add("hidden");
        break;
      case "utterance_saved":
        appendUtteranceCard(msg.utterance);
        break;
      case "memory_update":
        renderMemory(msg);
        break;
      case "brain_stream":
        if (!msg.done) updateStreamingChat(msg.markdown || msg.token);
        break;
      case "assistant_message":
        appendAssistantCard(msg.message);
        updateTelemetry(msg.telemetry);
        break;
      case "action_item_added":
      case "schedule_added":
        refreshActiveMeetingDeliverables();
        break;
      case "audio_chunk":
        playBrowserPCM24k(msg.data_b64, msg.sample_rate || 24000);
        break;
      case "tts_stopped":
        stopBrowserAudio();
        break;
      case "mic_status":
        appState.micActive = Boolean(msg.mic_active);
        appState.micMuted = Boolean(msg.mic_muted);
        updateMicButtons();
        break;
      case "system_error":
        showToast(`Lỗi hệ thống: ${msg.error}`);
        break;
      default:
        break;
    }
  };

  ws.onclose = () => {
    setTimeout(connectWebSocket, 1500);
  };
}

async function refreshActiveMeetingDeliverables() {
  if (!appState.meetingId) return;
  const res = await api(`/api/meetings/${appState.meetingId}`);
  if (res.meeting) {
    renderActionItems(res.meeting.action_items || []);
    renderSchedules(res.meeting.schedules || []);
  }
}

// ------------------------------------------------------------------
// Modals Data Loaders (F1, F2, F11, F13)
// ------------------------------------------------------------------
async function loadMeetingsModal() {
  const data = await api("/api/meetings");
  const list = $("meetings-history-list");
  list.innerHTML = data.meetings
    .map(
      (m) => `
    <div class="history-item">
      <div>
        <strong>${escapeHtml(m.title)}</strong> ${m.id === data.active_meeting_id ? '<span class="badge badge-live">Đang mở</span>' : ""}
        <div class="action-sub">${formatTime(m.created_at)} · ${m.utterance_count} câu · ${m.action_count} việc · ${escapeHtml(m.status)}</div>
      </div>
      <button class="btn btn-ghost" onclick="openMeeting('${m.id}')">Mở</button>
    </div>`
    )
    .join("");
}

window.openMeeting = async (meetingId) => {
  const data = await api(`/api/meetings/${meetingId}?activate=true`);
  renderMeetingDetail(data.meeting);
  $("modal-meetings").classList.add("hidden");
  showToast(`Đã chuyển sang phiên: ${data.meeting.title}`);
};

async function loadAudioModal() {
  const [devs, status] = await Promise.all([api("/api/audio/devices"), api("/api/status")]);
  const inSel = $("audio-input-select");
  const outSel = $("audio-output-select");
  inSel.innerHTML = `<option value="">Micro Mặc định Windows</option>` +
    devs.inputs.map((d) => `<option value="${d.id}">${escapeHtml(d.name)}</option>`).join("");
  outSel.innerHTML = `<option value="">Loa Mặc định Windows</option>` +
    devs.outputs.map((d) => `<option value="${d.id}">${escapeHtml(d.name)}</option>`).join("");
  if (status.mic_device_id !== null && status.mic_device_id !== undefined) inSel.value = String(status.mic_device_id);
  if (status.output_device_id !== null && status.output_device_id !== undefined) outSel.value = String(status.output_device_id);
  $("audio-mode-select").value = status.audio_output_mode || "local";
  $("audio-deepfilter-toggle").checked = status.enable_deepfilter !== false;
  const wakeVal = Number(status.wakeword_threshold ?? 0.75).toFixed(2);
  $("audio-wake-threshold").value = wakeVal;
  $("audio-wake-val").textContent = wakeVal;
  const ttsSpd = Number(status.tts_speed ?? 1.0).toFixed(2);
  $("audio-tts-speed").value = ttsSpd;
  $("audio-tts-speed-val").textContent = `${ttsSpd}x`;
}

async function loadRagModal() {
  const data = await api("/api/rag/docs");
  $("rag-docs-list").innerHTML = data.documents
    .map(
      (d) => `
    <div class="utt-card">
      <div class="card-meta"><span class="badge badge-rag">${escapeHtml(d.id)}</span><span>${escapeHtml(d.title)}</span></div>
      <div class="card-body">${escapeHtml(d.content)}</div>
    </div>`
    )
    .join("");
}

async function loadTelemetryModal() {
  const status = await api("/api/status");
  updateTelemetry(status.telemetry);
}

// ------------------------------------------------------------------
// Event Listeners
// ------------------------------------------------------------------
function initUI() {
  // Modal Triggers
  document.querySelectorAll("[data-modal]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.getAttribute("data-modal");
      $(target).classList.remove("hidden");
      if (target === "modal-meetings") await loadMeetingsModal();
      if (target === "modal-audio") await loadAudioModal();
      if (target === "modal-rag") await loadRagModal();
      if (target === "modal-telemetry") await loadTelemetryModal();
    });
  });

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => $(btn.getAttribute("data-close")).classList.add("hidden"));
  });

  document.querySelectorAll(".modal-backdrop").forEach((bg) => {
    bg.addEventListener("click", (e) => {
      if (e.target === bg) bg.classList.add("hidden");
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
    }
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.getAttribute("data-tab")).classList.add("active");
    });
  });

  // Mic & Mute & Speaker Switch & Manual Wake & Text Command
  $("btn-mic-toggle").addEventListener("click", async () => {
    try {
      await ensureAudioContext();
      if (appState.micActive) {
        await api("/api/meeting/stop", { method: "POST" });
        appState.micActive = false;
      } else {
        await api("/api/meeting/start", { method: "POST", body: JSON.stringify({}) });
        appState.micActive = true;
      }
      updateMicButtons();
    } catch (err) {
      showToast(`Không thể bật/tắt Micro: ${err.message || err}`);
    }
  });

  $("btn-mute").addEventListener("click", async () => {
    const res = await api("/api/meeting/mute", {
      method: "POST",
      body: JSON.stringify({ muted: !appState.micMuted }),
    });
    appState.micMuted = res.mic_muted;
    updateMicButtons();
  });

  $("speaker-select").addEventListener("change", async (e) => {
    await api("/api/speaker", { method: "POST", body: JSON.stringify({ speaker_id: e.target.value }) });
    showToast(`Đã đổi người nói sang ${e.target.value}`);
  });

  $("btn-manual-wake").addEventListener("click", async () => {
    await ensureAudioContext();
    const res = await api("/api/test/wakeword", { method: "POST" });
    if (res.status !== "TRIGGERED") showToast(res.reason || "Không thể kích hoạt lúc này");
  });

  $("text-command-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await ensureAudioContext();
    const inp = $("text-command-input");
    const txt = inp.value.trim();
    if (!txt) return;
    inp.value = "";
    try {
      await api("/api/test/text", {
        method: "POST",
        body: JSON.stringify({ text: txt, speaker_id: $("speaker-select").value }),
      });
    } catch (err) {
      showToast(`Lỗi gửi lệnh: ${err.message || err}`);
    }
  });

  $("btn-stop-tts").addEventListener("click", async () => {
    stopBrowserAudio();
    await api("/api/tts/stop", { method: "POST" });
    showToast("Đã dừng phát giọng nói AI");
  });

  $("btn-export-md").addEventListener("click", () => {
    if (!appState.meetingId) return;
    window.open(`/api/meetings/${appState.meetingId}/export`, "_blank");
  });

  // Modals actions
  $("new-meeting-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = $("new-meeting-title").value.trim() || "Cuộc họp mới";
    const parts = $("new-meeting-participants").value.split(",").map((s) => s.trim()).filter(Boolean);
    const res = await api("/api/meetings", {
      method: "POST",
      body: JSON.stringify({ title, participants: parts }),
    });
    renderMeetingDetail(res.meeting);
    $("new-meeting-title").value = "";
    $("modal-meetings").classList.add("hidden");
    showToast(`Đã tạo phiên họp: ${title}`);
  });

  $("btn-end-current-meeting").addEventListener("click", async () => {
    if (!appState.meetingId) return;
    await api(`/api/meetings/${appState.meetingId}/end`, { method: "POST" });
    await loadMeetingsModal();
    showToast("Đã kết thúc phiên họp hiện tại.");
  });

  $("audio-wake-threshold").addEventListener("input", (e) => {
    $("audio-wake-val").textContent = Number(e.target.value).toFixed(2);
  });

  $("audio-tts-speed").addEventListener("input", (e) => {
    $("audio-tts-speed-val").textContent = `${Number(e.target.value).toFixed(2)}x`;
  });

  async function saveAudioSettingsPayload() {
    const inVal = $("audio-input-select").value;
    const outVal = $("audio-output-select").value;
    return api("/api/audio/settings", {
      method: "POST",
      body: JSON.stringify({
        input_device_id: inVal !== "" ? Number(inVal) : null,
        output_device_id: outVal !== "" ? Number(outVal) : null,
        output_mode: $("audio-mode-select").value,
        enable_deepfilter: $("audio-deepfilter-toggle").checked,
        wakeword_threshold: Number($("audio-wake-threshold").value),
        tts_speed: Number($("audio-tts-speed").value),
      }),
    });
  }

  $("btn-save-audio").addEventListener("click", async () => {
    await ensureAudioContext();
    await saveAudioSettingsPayload();
    $("modal-audio").classList.add("hidden");
    showToast("Đã lưu cài đặt âm thanh");
  });

  $("btn-test-speaker").addEventListener("click", async () => {
    await ensureAudioContext();
    await saveAudioSettingsPayload();
    const res = await api("/api/audio/test-speaker", { method: "POST" });
    showToast(
      res.status === "MUTED"
        ? "Đang ở chế độ Tắt tiếng AI."
        : "Đang phát âm thanh thử ra loa đã chọn..."
    );
  });

  $("btn-refresh-audio").addEventListener("click", loadAudioModal);

  $("rag-file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (!$("rag-doc-title").value.trim()) $("rag-doc-title").value = file.name;
      $("rag-doc-content").value = String(reader.result || "");
    };
    reader.readAsText(file, "utf-8");
  });

  $("rag-upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = $("rag-doc-title").value.trim();
    const content = $("rag-doc-content").value.trim();
    if (!content) return;
    try {
      await api("/api/rag/docs", {
        method: "POST",
        body: JSON.stringify({ title, content, source_name: "web_ui" }),
      });
      $("rag-doc-title").value = "";
      $("rag-doc-content").value = "";
      await loadRagModal();
      showToast("Đã nạp tài liệu vào FAISS + BM25 thành công!");
    } catch (err) {
      showToast(`Lỗi nạp tài liệu RAG: ${err.message || err}`);
    }
  });

  connectWebSocket();
}

window.addEventListener("DOMContentLoaded", initUI);

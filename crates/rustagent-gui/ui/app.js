// RustAgent desktop frontend (Tauri single-window webview).
// All agent logic lives in the Rust core; this file renders streamed events and
// collects user input (including pasted/dropped images).

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);

const transcriptEl = $("transcript");
const welcomeEl = $("welcome");
const inputEl = $("input");
const sendBtn = $("send-btn");
const stopBtn = $("stop-btn");
const attachBtn = $("attach-btn");
const fileInput = $("file-input");
const attachmentsEl = $("attachments");
const dropOverlay = $("drop-overlay");
const endpointSelect = $("endpoint-select");
const modelSelect = $("model-select");
const thinkSelect = $("think-select");
const modeBtn = $("mode-btn");
const newChatBtn = $("new-chat-btn");
const modal = $("modal");
const modalQuestion = $("modal-question");
const modalSubject = $("modal-subject");
const approveBtn = $("approve-btn");
const denyBtn = $("deny-btn");
const toastEl = $("toast");

let state = null;
let busy = false;
let pendingImages = []; // { mime, dataBase64, previewUrl, name }
let currentRound = null;
let lastToolCard = null;
let currentSummaryEl = null;
let lastModelsKey = "";
let autoScroll = true;
let lastStatus = { elapsedMs: 0, at: 0, activity: "", rate: null };
let lastLiveRate = null;
let lastAssistantRaw = "";
let toastTimer = null;

// ---------- helpers ----------

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function inlineMarkdown(escaped) {
  const codes = [];
  let text = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,;:!?)]|$)/g, "$1<em>$2</em>");
  // Links render as styled text only: the single-window webview must not navigate away.
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<span class="link">$1</span>');
  text = text.replace(/\u0000(\d+)\u0000/g, (_, index) => `<code>${codes[Number(index)]}</code>`);
  return text;
}

function textBlockToHtml(text) {
  const lines = text.split("\n");
  let html = "";
  let list = null;
  const closeList = () => {
    if (list) {
      html += `</${list}>`;
      list = null;
    }
  };
  for (const rawLine of lines) {
    const line = rawLine;
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      closeList();
      const level = Math.min(heading[1].length, 4);
      html += `<h${level}>${inlineMarkdown(escapeHtml(heading[2]))}</h${level}>`;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      if (list !== "ul") {
        closeList();
        html += "<ul>";
        list = "ul";
      }
      html += `<li>${inlineMarkdown(escapeHtml(line.replace(/^\s*[-*]\s+/, "")))}</li>`;
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      if (list !== "ol") {
        closeList();
        html += "<ol>";
        list = "ol";
      }
      html += `<li>${inlineMarkdown(escapeHtml(line.replace(/^\s*\d+\.\s+/, "")))}</li>`;
      continue;
    }
    if (/^\s*>\s?/.test(line)) {
      closeList();
      html += `<blockquote>${inlineMarkdown(escapeHtml(line.replace(/^\s*>\s?/, "")))}</blockquote>`;
      continue;
    }
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      closeList();
      html += "<hr/>";
      continue;
    }
    if (line.trim() === "") {
      closeList();
      html += '<div class="gap"></div>';
      continue;
    }
    closeList();
    html += `<p>${inlineMarkdown(escapeHtml(line))}</p>`;
  }
  closeList();
  return html;
}

function renderMarkdown(source) {
  let text = source;
  // Close an in-progress code fence while streaming so it renders as code.
  const fences = (text.match(/```/g) || []).length;
  if (fences % 2 === 1) text += "\n```";
  const fence = /```([\w+-]*)\n?([\s\S]*?)```/g;
  const parts = [];
  let last = 0;
  let match;
  while ((match = fence.exec(text))) {
    if (match.index > last) {
      parts.push({ type: "text", text: text.slice(last, match.index) });
    }
    parts.push({ type: "code", lang: match[1] || "", text: match[2] });
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push({ type: "text", text: text.slice(last) });
  return parts
    .map((part) => {
      if (part.type === "code") {
        const lang = part.lang || "code";
        return `<div class="code-block"><div class="code-head"><span>${escapeHtml(
          lang,
        )}</span><button class="code-copy" type="button" title="Copy code">Copy</button></div><pre><code>${escapeHtml(part.text.replace(/\n$/, ""))}</code></pre></div>`;
      }
      return textBlockToHtml(part.text);
    })
    .join("");
}

function nearBottom() {
  return transcriptEl.scrollHeight - transcriptEl.scrollTop - transcriptEl.clientHeight < 160;
}

transcriptEl.addEventListener("scroll", () => {
  autoScroll = nearBottom();
});

function scrollToBottom() {
  if (autoScroll) transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function removeWelcome() {
  if (welcomeEl && welcomeEl.parentNode) welcomeEl.remove();
}

function showToast(text, ms = 2600) {
  toastEl.textContent = text;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.hidden = true;
  }, ms);
}

async function copyText(text, label = "Copied") {
  if (!text) {
    showToast("Nothing to copy");
    return;
  }
  try {
    const backend = await invoke("copy_to_clipboard", { text });
    showToast(`${label} (${backend})`);
  } catch (error) {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch (_) {
      showToast(`Could not copy: ${error}`);
    }
  }
}

// ---------- transcript rendering ----------

function appendNotice(level, text, extraClass = "") {
  removeWelcome();
  const div = document.createElement("div");
  div.className = `notice ${level}${extraClass ? ` ${extraClass}` : ""}`;
  div.textContent = text;
  transcriptEl.appendChild(div);
  scrollToBottom();
  return div;
}

function appendUserMessage(text, images) {
  removeWelcome();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  if (images.length > 0) {
    const gallery = document.createElement("div");
    gallery.className = "bubble-images";
    for (const image of images) {
      const img = document.createElement("img");
      img.src = image.previewUrl;
      img.alt = image.name || "attachment";
      gallery.appendChild(img);
    }
    wrap.appendChild(gallery);
  }
  if (text) {
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
  }
  transcriptEl.appendChild(wrap);
  scrollToBottom();
}

function flushRound(round) {
  if (!round || !round.pendingRender) return;
  round.pendingRender = false;
  const html = renderMarkdown(round.raw);
  // Keep the code blocks from the previous render stable: simple full replace.
  round.contentEl.innerHTML = html;
  scrollToBottom();
}

function scheduleRoundRender(round) {
  round.pendingRender = true;
  if (round.raf) return;
  round.raf = requestAnimationFrame(() => {
    round.raf = null;
    flushRound(round);
  });
}

function startRound(model) {
  removeWelcome();
  const root = document.createElement("div");
  root.className = "msg assistant";
  const head = document.createElement("div");
  head.className = "assistant-head";
  const label = document.createElement("span");
  label.textContent = `Model · ${model}`;
  const status = document.createElement("span");
  status.className = "round-status";
  status.textContent = "streaming…";
  const copyBtn = document.createElement("button");
  copyBtn.className = "copy-btn";
  copyBtn.type = "button";
  copyBtn.textContent = "Copy";
  copyBtn.title = "Copy this response to the clipboard";
  head.appendChild(label);
  head.appendChild(status);
  head.appendChild(copyBtn);
  const contentEl = document.createElement("div");
  contentEl.className = "assistant-content";
  const round = {
    root,
    head,
    statusEl: status,
    contentEl,
    reasoningEl: null,
    reasoningBody: null,
    raw: "",
    pendingRender: false,
    raf: null,
  };
  copyBtn.addEventListener("click", () => copyText(round.raw, "Response copied"));
  root.appendChild(head);
  root.appendChild(contentEl);
  transcriptEl.appendChild(root);
  currentRound = round;
  scrollToBottom();
  return round;
}

function appendReasoning(round, text) {
  if (!round.reasoningEl) {
    const details = document.createElement("details");
    details.className = "reasoning";
    const summary = document.createElement("summary");
    summary.textContent = "Thinking";
    const pre = document.createElement("pre");
    details.appendChild(summary);
    details.appendChild(pre);
    round.root.insertBefore(details, round.contentEl);
    round.reasoningEl = details;
    round.reasoningBody = pre;
  }
  round.reasoningBody.textContent += text;
  if (autoScroll) {
    round.reasoningBody.scrollTop = round.reasoningBody.scrollHeight;
  }
  scrollToBottom();
}

function appendToolCall(name, args) {
  removeWelcome();
  const card = document.createElement("div");
  card.className = "msg tool";
  const head = document.createElement("div");
  head.className = "tool-head";
  head.textContent = `⚙ ${name}`;
  card.appendChild(head);
  if (args) {
    let shown = args;
    try {
      shown = JSON.stringify(JSON.parse(args), null, 2);
    } catch (_) {
      // keep raw text
    }
    if (shown.length > 1400) shown = shown.slice(0, 1400) + "\n…";
    const pre = document.createElement("pre");
    pre.className = "tool-args";
    pre.textContent = shown;
    card.appendChild(pre);
  }
  transcriptEl.appendChild(card);
  lastToolCard = card;
  scrollToBottom();
}

function appendToolResult(summary) {
  if (!lastToolCard) {
    lastToolCard = document.createElement("div");
    lastToolCard.className = "msg tool";
    transcriptEl.appendChild(lastToolCard);
  }
  const div = document.createElement("div");
  div.className = "tool-result";
  const shown = summary.length > 1600 ? summary.slice(0, 1600) + "…" : summary;
  div.textContent = shown;
  lastToolCard.appendChild(div);
  scrollToBottom();
}

// ---------- state / status ----------

function formatElapsed(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  if (minutes < 60) return `${minutes}m${String(total % 60).padStart(2, "0")}s`;
  return `${Math.floor(minutes / 60)}h${String(minutes % 60).padStart(2, "0")}m`;
}

function formatTokens(value) {
  return Number(value || 0).toLocaleString("en-US");
}

function formatRate(rate) {
  return typeof rate === "number" && isFinite(rate) ? `${rate.toFixed(1)} t/s` : "";
}

function renderModels(models) {
  const current = state ? state.model : "";
  const list = Array.isArray(models) ? models.slice() : [];
  if (current && !list.some((model) => model.id === current)) {
    list.unshift({ id: current, context: null });
  }
  const key = JSON.stringify(list);
  if (key === lastModelsKey && modelSelect.options.length > 0) {
    if (current) modelSelect.value = current;
    return;
  }
  lastModelsKey = key;
  modelSelect.innerHTML = "";
  for (const model of list) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.context ? `${model.id}  (~${formatTokens(model.context)} ctx)` : model.id;
    modelSelect.appendChild(option);
  }
  if (current) modelSelect.value = current;
}

function renderEndpointOptions(state) {
  const options = Array.isArray(state.endpoint_options) ? state.endpoint_options : [];
  const current = state.endpoint;
  const existing = Array.from(endpointSelect.options).map((opt) => opt.value);
  const wanted = options.map((opt) => opt.id);
  if (wanted.includes(current) && !wanted.includes("__current__") && !existing.includes(current)) {
    wanted.unshift(current);
    options.unshift({ id: current, base_url: "", model: state.model || "" });
  }
  if (JSON.stringify(existing) !== JSON.stringify(wanted)) {
    endpointSelect.innerHTML = "";
    for (const option of options) {
      const el = document.createElement("option");
      el.value = option.id;
      el.textContent = option.id;
      el.title = `${option.base_url} · model: ${option.model}`;
      endpointSelect.appendChild(el);
    }
  }
  if (current) endpointSelect.value = current;
  const active = options.find((opt) => opt.id === current);
  endpointSelect.title = active
    ? `${active.base_url} · model: ${active.model}`
    : "Endpoint profile";
  endpointSelect.disabled = Boolean(state.busy);
}

function renderState() {
  if (!state) return;
  $("workspace").textContent = `${state.workspace} · ${state.endpoint} · v${state.version}`;
  renderEndpointOptions(state);
  renderModels(state.models || []);
  if (state.model) modelSelect.value = state.model;
  const thinkValue = state.think === "auto" ? "auto" : state.think === "off" ? "off" : state.think === "on" ? "on" : state.think;
  if (![...thinkSelect.options].some((opt) => opt.value === thinkValue)) {
    const extra = document.createElement("option");
    extra.value = thinkValue;
    extra.textContent = thinkValue;
    thinkSelect.appendChild(extra);
  }
  thinkSelect.value = thinkValue;
  modeBtn.textContent = state.mode;
  modeBtn.classList.toggle("plan", state.mode === "Plan");

  const hasVision = (state.input_modalities || []).includes("image");
  const tag = $("status-input");
  tag.hidden = false;
  tag.textContent = hasVision ? "vision" : "text only";
  tag.className = `tag ${hasVision ? "vision" : "text-only"}`;
  tag.title = hasVision
    ? "This model accepts image attachments (paste, drop or attach)."
    : "This model declares text-only input; attach a vision model to send images.";

  modelSelect.disabled = state.busy;
  thinkSelect.disabled = state.busy;

  const queue = $("status-queue");
  if (state.queued > 0) {
    queue.hidden = false;
    queue.textContent = `${state.queued} queued`;
  } else {
    queue.hidden = true;
  }
  $("status-model").textContent = state.model;
  if (typeof state.busy === "boolean") setBusy(state.busy);
}

function updateStatus(e) {
  const activity = e.activity || "Ready";
  const activityEl = $("status-activity");
  activityEl.textContent = activity;
  activityEl.className = `status-activity${activity === "Ready" ? " ready" : ""}${
    activity === "Approval needed" ? " approval" : ""
  }`;
  $("status-model").textContent = e.model || "";
  $("status-context").textContent = `${formatTokens(e.usedTokens)} / ${formatTokens(e.windowTokens)} tokens`;
  const pct = Math.max(0, Math.min(100, e.percent || 0));
  const fill = $("meter-fill");
  fill.style.width = `${pct}%`;
  fill.style.background = pct >= 90 ? "var(--error)" : pct >= 75 ? "var(--warning)" : "var(--cyan)";
  $("status-percent").textContent = `${pct.toFixed(1)}%`;
  $("status-timer").textContent = `proc ${formatElapsed(e.elapsedMs)}`;
  lastLiveRate = e.rate;
  $("status-rate").textContent = formatRate(e.rate);
  lastStatus = { elapsedMs: e.elapsedMs, at: performance.now(), activity, rate: e.rate };
}

setInterval(() => {
  if (!busy || !lastStatus.at || lastStatus.activity === "Ready") return;
  const elapsed = lastStatus.elapsedMs + (performance.now() - lastStatus.at);
  $("status-timer").textContent = `proc ${formatElapsed(elapsed)}`;
}, 500);

function setBusy(value) {
  busy = Boolean(value);
  $("status-activity").textContent = busy ? ($("status-activity").textContent || "Working") : "Ready";
  sendBtn.hidden = busy;
  stopBtn.hidden = !busy;
  if (!busy) {
    sendBtn.disabled = false;
    requestAnimationFrame(() => inputEl.focus());
  }
}

// ---------- events from the Rust core ----------

function handleEvent(e) {
  switch (e.kind) {
    case "state":
      state = e.state;
      renderState();
      break;
    case "ready":
      $("status-activity").textContent = "Ready";
      $("status-activity").className = "status-activity ready";
      break;
    case "round_start":
      lastToolCard = null;
      startRound(e.model);
      break;
    case "reasoning_delta":
      if (!currentRound) startRound(state ? state.model : "");
      appendReasoning(currentRound, e.text);
      break;
    case "text_delta":
      if (!currentRound) startRound(state ? state.model : "");
      currentRound.raw += e.text;
      scheduleRoundRender(currentRound);
      break;
    case "round_end":
      if (currentRound) {
        flushRound(currentRound);
        currentRound.statusEl.textContent = e.status === "complete" ? "complete" : e.status;
        if (e.status !== "complete") {
          currentRound.root.classList.add("incomplete");
        }
        if (currentRound.raw) lastAssistantRaw = currentRound.raw;
        currentRound = null;
      }
      break;
    case "tool_call":
      appendToolCall(e.name, e.arguments);
      break;
    case "tool_result":
      appendToolResult(e.summary);
      break;
    case "notice":
      appendNotice(e.level || "info", e.text || "");
      break;
    case "summary_delta": {
      if (!currentSummaryEl) {
        currentSummaryEl = appendNotice("info", "", "summary");
      }
      currentSummaryEl.textContent += e.text;
      scrollToBottom();
      break;
    }
    case "summary_end":
      if (currentSummaryEl) {
        currentSummaryEl.classList.remove("summary");
        currentSummaryEl = null;
      }
      break;
    case "status":
      updateStatus(e);
      break;
    case "live_rate":
      lastLiveRate = e.rate;
      $("status-rate").textContent = formatRate(e.rate);
      break;
    case "queued": {
      const queue = $("status-queue");
      queue.hidden = e.count <= 0;
      queue.textContent = `${e.count} queued`;
      break;
    }
    case "turn_start":
      setBusy(true);
      break;
    case "turn_finished":
      setBusy(false);
      if (!e.ok && e.error) {
        // Already surfaced as a notice by the backend.
        autoScroll = true;
        scrollToBottom();
      }
      break;
    case "approval_request":
      modalQuestion.textContent = e.question || "Allow this action?";
      modalSubject.textContent = e.subject || "";
      modal.hidden = false;
      denyBtn.focus();
      break;
    case "approval_closed":
      modal.hidden = true;
      break;
    case "chat_reset":
      transcriptEl.innerHTML = "";
      transcriptEl.appendChild(welcomeEl);
      currentRound = null;
      currentSummaryEl = null;
      lastToolCard = null;
      lastAssistantRaw = "";
      break;
    default:
      break;
  }
}

// ---------- image attachments ----------

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error || new Error("Could not read image"));
    reader.readAsDataURL(file);
  });
}

async function downscaleImage(file, maxDim = 2048) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  if (scale === 1 && file.size <= 3.5 * 1024 * 1024) {
    bitmap.close?.();
    return null;
  }
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close?.();
  const mime = file.type === "image/png" ? "image/png" : "image/jpeg";
  const dataUrl = canvas.toDataURL(mime, 0.9);
  return { mime, dataUrl };
}

const MAX_IMAGE_BYTES = 15 * 1024 * 1024;

async function addImageFile(file, sourceName = "") {
  if (!file || !file.type || !file.type.startsWith("image/")) return;
  if (file.size > MAX_IMAGE_BYTES) {
    showToast("Image is too large (max 15 MB)");
    appendNotice("warning", "· Image skipped: larger than 15 MB.");
    return;
  }
  try {
    let dataUrl = await readFileAsDataUrl(file);
    let mime = file.type || "image/png";
    let base64 = dataUrl.split(",")[1] || "";
    if (file.size > 3.5 * 1024 * 1024) {
      try {
        const scaled = await downscaleImage(file);
        if (scaled) {
          dataUrl = scaled.dataUrl;
          mime = scaled.mime;
          base64 = dataUrl.split(",")[1] || "";
        }
      } catch (_) {
        // Keep the original if the canvas path fails.
      }
    }
    if (base64.length * 0.75 > MAX_IMAGE_BYTES) {
      showToast("Image is too large after encoding");
      return;
    }
    pendingImages.push({
      mime,
      dataBase64: base64,
      previewUrl: dataUrl,
      name: file.name || sourceName || "image",
    });
    renderAttachments();
    inputEl.focus();
  } catch (error) {
    showToast(`Could not read image: ${error}`);
  }
}

function renderAttachments() {
  attachmentsEl.innerHTML = "";
  attachmentsEl.hidden = pendingImages.length === 0;
  pendingImages.forEach((image, index) => {
    const tile = document.createElement("div");
    tile.className = "attachment";
    const img = document.createElement("img");
    img.src = image.previewUrl;
    img.alt = image.name;
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.textContent = "×";
    remove.title = "Remove image";
    remove.addEventListener("click", () => {
      pendingImages.splice(index, 1);
      renderAttachments();
    });
    tile.appendChild(img);
    tile.appendChild(remove);
    attachmentsEl.appendChild(tile);
  });
}

function addFiles(files, sourceName) {
  for (const file of Array.from(files || [])) {
    if (file.type && file.type.startsWith("image/")) {
      addImageFile(file, sourceName);
    }
  }
}

// Clipboard paste. WebKitGTK on X11 does not expose clipboard images through
// the web paste event, so Ctrl+V reads the clipboard through the Rust backend
// (wl-paste/xclip) and also inserts text at the caret. Right-click Paste /
// middle-click still arrive here through the normal paste event.
let lastShortcutPasteAt = 0;

function insertTextAtCursor(text) {
  inputEl.focus();
  const start = inputEl.selectionStart ?? inputEl.value.length;
  const end = inputEl.selectionEnd ?? inputEl.value.length;
  inputEl.setRangeText(text, start, end, "end");
  autosize();
}

async function pasteFromClipboard() {
  try {
    const clip = await invoke("read_clipboard");
    if (!clip) return;
    if (clip.kind === "image" && clip.dataBase64) {
      const mime = clip.mime || "image/png";
      pendingImages.push({
        mime,
        dataBase64: clip.dataBase64,
        previewUrl: `data:${mime};base64,${clip.dataBase64}`,
        name: "clipboard-image",
      });
      renderAttachments();
      inputEl.focus();
      return;
    }
    if (clip.kind === "text" && typeof clip.text === "string") {
      insertTextAtCursor(clip.text);
    }
  } catch (error) {
    showToast(`Clipboard: ${error}`);
  }
}

document.addEventListener("paste", (event) => {
  if (performance.now() - lastShortcutPasteAt < 400) return;
  const data = event.clipboardData;
  const items = data ? Array.from(data.items || []) : [];
  const types = data ? Array.from(data.types || []) : [];
  const files = data ? Array.from(data.files || []) : [];
  const imageItems = items.filter((item) => item.kind === "file" && item.type.startsWith("image/"));
  const imageFiles = files.filter((file) => file.type.startsWith("image/"));
  if (imageItems.length > 0 || imageFiles.length > 0) {
    event.preventDefault();
    for (const item of imageItems) {
      const file = item.getAsFile();
      if (file) addImageFile(file, "pasted-image");
    }
    for (const file of imageFiles) addImageFile(file, "pasted-image");
    return;
  }
  // No text and no visible image types: the clipboard may hold an image the
  // webview cannot see. Ask the backend before letting the default paste run.
  if (types.length === 0) {
    event.preventDefault();
    pasteFromClipboard();
  }
});

// Drag & drop images anywhere in the window.
let dragDepth = 0;
window.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer || !Array.from(event.dataTransfer.types || []).includes("Files")) return;
  event.preventDefault();
  dragDepth += 1;
  dropOverlay.hidden = false;
});
window.addEventListener("dragover", (event) => {
  if (event.dataTransfer && Array.from(event.dataTransfer.types || []).includes("Files")) {
    event.preventDefault();
  }
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.hidden = true;
});
window.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropOverlay.hidden = true;
  if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length > 0) {
    addFiles(event.dataTransfer.files, "dropped-image");
  }
});

attachBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files, "image");
  fileInput.value = "";
});

// ---------- composer ----------

function autosize() {
  inputEl.style.height = "auto";
  inputEl.style.height = `${Math.min(inputEl.scrollHeight, 190)}px`;
}

inputEl.addEventListener("input", autosize);

async function submit() {
  const text = inputEl.value.trim();
  if (!text && pendingImages.length === 0) return;
  const imagesForSend = pendingImages.slice();
  const imagesPayload = imagesForSend.map((image) => ({
    mime: image.mime,
    dataBase64: image.dataBase64,
  }));
  appendUserMessage(text, imagesForSend);
  inputEl.value = "";
  autosize();
  pendingImages = [];
  renderAttachments();
  try {
    await invoke("send_message", { text, images: imagesPayload });
  } catch (error) {
    appendNotice("error", `Could not send: ${error}`);
  }
}

sendBtn.addEventListener("click", submit);
stopBtn.addEventListener("click", () => {
  invoke("stop").catch(() => {});
});

inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submit();
  }
});

transcriptEl.addEventListener("click", (event) => {
  const button = event.target.closest(".code-copy");
  if (!button) return;
  const block = button.closest(".code-block");
  const code = block ? block.querySelector("pre code") : null;
  copyText(code ? code.textContent : "", "Code copied");
});

document.addEventListener("keydown", (event) => {
  if (event.ctrlKey && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "v") {
    event.preventDefault();
    lastShortcutPasteAt = performance.now();
    pasteFromClipboard();
    return;
  }
  if (event.key === "Escape") {
    if (!modal.hidden) {
      denyBtn.click();
      return;
    }
    if (busy) {
      event.preventDefault();
      invoke("stop").catch(() => {});
    }
  } else if (event.ctrlKey && !event.shiftKey && event.key.toLowerCase() === "y") {
    event.preventDefault();
    const latest = currentRound && currentRound.raw ? currentRound.raw : lastAssistantRaw;
    copyText(latest, "Response copied");
  } else if (event.ctrlKey && !event.shiftKey && event.key.toLowerCase() === "t") {
    event.preventDefault();
    invoke("cycle_think").catch(() => {});
  }
});

// ---------- top bar controls ----------

endpointSelect.addEventListener("change", () => {
  const id = endpointSelect.value;
  if (id) invoke("switch_endpoint", { id }).catch((error) => showToast(String(error)));
});

modelSelect.addEventListener("change", () => {
  const id = modelSelect.value;
  if (id) invoke("switch_model", { id }).catch((error) => showToast(String(error)));
});

thinkSelect.addEventListener("change", () => {
  const value = thinkSelect.value;
  const level = value === "auto" ? null : value === "off" ? "false" : value;
  invoke("set_think", { level }).catch((error) => showToast(String(error)));
});

modeBtn.addEventListener("click", () => {
  invoke("toggle_mode").catch((error) => showToast(String(error)));
});

newChatBtn.addEventListener("click", () => {
  autoScroll = true;
  invoke("new_chat").catch((error) => showToast(String(error)));
});

approveBtn.addEventListener("click", () => {
  modal.hidden = true;
  invoke("respond_approval", { approve: true }).catch(() => {});
});
denyBtn.addEventListener("click", () => {
  modal.hidden = true;
  invoke("respond_approval", { approve: false }).catch(() => {});
});

// ---------- boot ----------

async function boot() {
  await listen("agent-event", (event) => handleEvent(event.payload));
  try {
    state = await invoke("get_state");
    renderState();
  } catch (error) {
    appendNotice("error", `Could not read state: ${error}`);
  }
  // Events emitted before the listener was attached (initial status/model
  // catalog) are recovered by asking the backend to re-emit them.
  try {
    await invoke("sync_state");
  } catch (_) {
    // The backend is still starting; the upcoming state/status events fill in.
  }
  inputEl.focus();
}

boot();

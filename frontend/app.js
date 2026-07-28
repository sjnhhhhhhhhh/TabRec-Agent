const API_ENDPOINT = "/api/ask";
const STREAM_ENDPOINT = "/api/ask/stream";
const HEALTH_ENDPOINT = "/api/health";

const state = {
  mode: "react",
  conversations: [],
  activeConversationId: null,
  isStreaming: false,
};

const els = {
  form: document.querySelector("#questionForm"),
  input: document.querySelector("#questionInput"),
  submit: document.querySelector("#submitButton"),
  stream: document.querySelector("#messageStream"),
  empty: document.querySelector("#emptyState"),
  conversationList: document.querySelector("#conversationList"),
  artifactStack: document.querySelector("#artifactStack"),
  clearInspector: document.querySelector("#clearInspectorButton"),
  newChat: document.querySelector("#newChatButton"),
  progress: [...document.querySelectorAll(".progress-step")],
  progressStatus: document.querySelector("#progressStatus"),
  modeButtons: [...document.querySelectorAll(".mode")],
  backendStatus: document.querySelector("#backendStatus"),
  statusDot: document.querySelector(".status-dot"),
  template: document.querySelector("#messageTemplate"),
};

function makeId(prefix) {
  return `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

function loadConversations() {
  try {
    state.conversations = JSON.parse(localStorage.getItem("tabrec_conversations") || "[]");
  } catch {
    state.conversations = [];
  }
}

function saveConversations() {
  localStorage.setItem("tabrec_conversations", JSON.stringify(state.conversations.slice(0, 12)));
}

function renderConversationList() {
  els.conversationList.innerHTML = "";

  if (!state.conversations.length) {
    const item = document.createElement("div");
    item.className = "conversation-item";
    item.innerHTML = "<strong>暂无历史问题</strong><span>发送后会自动保存</span>";
    els.conversationList.appendChild(item);
    return;
  }

  state.conversations.forEach((conversation) => {
    const button = document.createElement("button");
    button.className = `conversation-item ${
      conversation.id === state.activeConversationId ? "active" : ""
    }`;
    button.type = "button";
    button.innerHTML = `
      <strong>${escapeHtml(conversation.title)}</strong>
      <span>${conversation.mode} · ${conversation.createdAt}</span>
    `;
    button.addEventListener("click", () => restoreConversation(conversation.id));
    els.conversationList.appendChild(button);
  });
}

function restoreConversation(id) {
  const conversation = state.conversations.find((item) => item.id === id);
  if (!conversation) return;
  state.activeConversationId = id;
  els.empty.hidden = true;
  els.stream.innerHTML = "";
  addMessage("user", conversation.question, "用户问题");
  addMessage("assistant", conversation.answer, "TabRec Agent");
  renderArtifacts(conversation.artifacts || []);
  renderConversationList();
}

function addMessage(role, content, label) {
  els.empty.hidden = true;
  const node = els.template.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".message-meta").textContent = label;
  const contentNode = node.querySelector(".message-content");
  if (role === "assistant") {
    contentNode.innerHTML = renderMarkdown(content);
  } else {
    contentNode.textContent = content;
  }
  els.stream.appendChild(node);
  els.stream.scrollTop = els.stream.scrollHeight;
  return contentNode;
}

function addStreamingMessage() {
  const content = addMessage("assistant", "", "TabRec Agent · 流式输出");
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  content.appendChild(cursor);
  return { content, cursor };
}

function setProgress(index, detail = "", elapsedMs = null, node = "") {
  els.progress.forEach((step, stepIndex) => {
    step.classList.toggle("done", stepIndex < index);
    step.classList.toggle("active", stepIndex === index);
    step.classList.toggle("pending", stepIndex === index);
    const status = step.querySelector("small");
    if (!status) return;
    if (stepIndex < index) status.textContent = "已完成";
    else if (stepIndex === index) status.textContent = "运行中";
    else status.textContent = "等待";
  });

  const elapsed = Number.isFinite(elapsedMs) ? ` · ${(elapsedMs / 1000).toFixed(1)}s` : "";
  const nodeLabel = node ? ` [${node}]` : "";
  els.progressStatus.textContent = `${detail || "任务运行中"}${nodeLabel}${elapsed}`;
}

function resetProgress() {
  els.progress.forEach((step) => {
    step.classList.remove("done", "active", "pending");
    const status = step.querySelector("small");
    if (status) status.textContent = "等待";
  });
  els.progressStatus.textContent = "等待任务";
}

function clearArtifacts() {
  els.artifactStack.innerHTML = `
    <div class="hint-card">
      <strong>等待一次提问</strong>
      <p>右侧会展示召回表格、证据行、Agent 生成图表和引用位置。</p>
    </div>
  `;
  resetProgress();
}

function renderArtifacts(artifacts) {
  els.artifactStack.innerHTML = "";
  if (!artifacts.length) {
    clearArtifacts();
    return;
  }

  artifacts.forEach((artifact) => {
    if (artifact.type === "performance") renderPerformance(artifact);
    if (artifact.type === "retrieval") renderRetrievalCard(artifact);
    if (artifact.type === "evidence_table") renderEvidenceTable(artifact);
    if (artifact.type === "chart") renderChart(artifact);
    if (artifact.type === "citations") renderCitations(artifact);
  });
}

function renderPerformance(artifact) {
  const card = document.createElement("section");
  card.className = "artifact-card performance-card";
  const maxPhaseMs = Math.max(
    1,
    ...artifact.phases.map((phase) => Number(phase.elapsedMs) || 0),
  );
  const phases = artifact.phases
    .map(
      (phase) => `
        <div class="phase-metric">
          <div><span>${escapeHtml(phase.label)}</span><strong>${formatDuration(phase.elapsedMs)}</strong></div>
          <span class="phase-track"><i style="width:${Math.max(
            2,
            ((Number(phase.elapsedMs) || 0) / maxPhaseMs) * 100,
          ).toFixed(1)}%"></i></span>
        </div>
      `,
    )
    .join("");
  const calls = artifact.calls.length
    ? artifact.calls
        .map(
          (call) => `
            <tr>
              <td>${escapeHtml(formatPurpose(call.purpose))}</td>
              <td>${escapeHtml(call.model || "unknown")}</td>
              <td>${formatInteger(call.total_tokens)}</td>
              <td>${formatDuration(call.elapsed_ms)}</td>
            </tr>
          `,
        )
        .join("")
    : '<tr><td colspan="4">本次未调用生成模型</td></tr>';

  card.innerHTML = `
    <h4>性能统计</h4>
    <div class="metric-summary">
      <div><strong>${formatDuration(artifact.totalElapsedMs)}</strong><span>总耗时</span></div>
      <div><strong>${formatInteger(artifact.totalTokens)}</strong><span>总 token</span></div>
      <div><strong>${formatInteger(artifact.callCount)}</strong><span>LLM 调用</span></div>
    </div>
    <div class="phase-metrics">${phases}</div>
    <details class="metric-details">
      <summary>模型调用明细</summary>
      <div class="metric-table-wrap">
        <table>
          <thead><tr><th>用途</th><th>模型</th><th>token</th><th>耗时</th></tr></thead>
          <tbody>${calls}</tbody>
        </table>
      </div>
      <p>输入 ${formatInteger(artifact.promptTokens)} / 输出 ${formatInteger(
        artifact.completionTokens,
      )} token。召回 embedding 与 reranker 不计入 token。</p>
    </details>
  `;
  els.artifactStack.appendChild(card);
}

function renderRetrievalCard(artifact) {
  const card = document.createElement("section");
  card.className = "artifact-card";
  card.innerHTML = `
    <h4>召回表格</h4>
    <p>${escapeHtml(artifact.title)} · score ${artifact.score}</p>
    <div class="citation-list">
      <span class="citation">${escapeHtml(artifact.workbook)}</span>
      <span class="citation">${escapeHtml(artifact.sheet)}</span>
      <span class="citation">${escapeHtml(artifact.range)}</span>
    </div>
  `;
  els.artifactStack.appendChild(card);
}

function renderEvidenceTable(artifact) {
  const card = document.createElement("section");
  card.className = "artifact-card";
  const headers = artifact.columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("");
  const rows = artifact.rows
    .map(
      (row) =>
        `<tr>${artifact.columns
          .map((column) => `<td>${escapeHtml(String(row[column] ?? ""))}</td>`)
          .join("")}</tr>`,
    )
    .join("");
  card.innerHTML = `
    <h4>证据表预览</h4>
    <p>${escapeHtml(artifact.caption)}</p>
    <div class="table-preview">
      <table>
        <thead><tr>${headers}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
  els.artifactStack.appendChild(card);
}

function renderChart(artifact) {
  const card = document.createElement("section");
  card.className = "artifact-card";
  if (artifact.html) {
    card.innerHTML = `
      <h4>Agent 生成图表</h4>
      <p>${escapeHtml(artifact.caption)}</p>
      <iframe class="chart-frame" title="${escapeHtml(artifact.alt)}" sandbox="allow-scripts" srcdoc="${escapeHtml(artifact.html)}"></iframe>
    `;
  } else {
    card.innerHTML = `
      <h4>Agent 生成图表</h4>
      <p>${escapeHtml(artifact.caption)}</p>
      <div class="chart-preview">
        <img src="${artifact.src}" alt="${escapeHtml(artifact.alt)}" />
      </div>
    `;
  }
  els.artifactStack.appendChild(card);
}

function renderCitations(artifact) {
  const card = document.createElement("section");
  card.className = "artifact-card";
  card.innerHTML = `
    <h4>引用单元格</h4>
    <div class="citation-list">
      ${artifact.items.map((item) => `<span class="citation">${escapeHtml(item)}</span>`).join("")}
    </div>
  `;
  els.artifactStack.appendChild(card);
}

function createMockChartImage() {
  const canvas = document.createElement("canvas");
  canvas.width = 760;
  canvas.height = 420;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#f8fbff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#172033";
  ctx.font = "700 28px sans-serif";
  ctx.fillText("Revenue Trend", 40, 56);
  ctx.fillStyle = "#667085";
  ctx.font = "18px sans-serif";
  ctx.fillText("mock chart · replace with Python-generated image URL/base64", 40, 86);

  const chart = { x: 70, y: 125, w: 610, h: 230 };
  ctx.strokeStyle = "#c5cfdb";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(chart.x, chart.y);
  ctx.lineTo(chart.x, chart.y + chart.h);
  ctx.lineTo(chart.x + chart.w, chart.y + chart.h);
  ctx.stroke();

  const points = [
    [chart.x + 40, chart.y + 170],
    [chart.x + 220, chart.y + 130],
    [chart.x + 400, chart.y + 80],
    [chart.x + 570, chart.y + 55],
  ];

  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 5;
  ctx.beginPath();
  points.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  points.forEach(([x, y], index) => {
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#172033";
    ctx.font = "16px sans-serif";
    ctx.fillText(["2021", "2022", "2023", "2024"][index], x - 18, chart.y + chart.h + 32);
  });

  return canvas.toDataURL("image/png");
}

async function sendQuestion(question) {
  if (STREAM_ENDPOINT) {
    return sendQuestionViaSse(question);
  }
  if (API_ENDPOINT) {
    return sendQuestionViaApi(question);
  }
  return sendQuestionWithMock(question);
}

async function* sendQuestionViaApi(question) {
  yield { type: "progress", index: 0 };
  const response = await fetch(API_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode: state.mode }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.error) {
    throw new Error(data.error || `后端返回 ${response.status}`);
  }

  const answer = buildAnswerMarkdown(data);
  const artifacts = buildArtifacts(data);
  yield { type: "progress", index: 1 };
  await wait(220);
  yield { type: "progress", index: 2 };
  await wait(220);
  yield { type: "progress", index: 3 };

  for (const chunk of splitForStreaming(answer)) {
    await wait(70);
    yield { type: "delta", text: chunk };
  }

  yield { type: "artifacts", artifacts };
  yield { type: "done" };
}

async function* sendQuestionViaSse(question) {
  const response = await fetch(STREAM_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode: state.mode }),
  });

  if (!response.ok) {
    throw new Error(`后端返回 ${response.status}`);
  }
  if (!response.body) {
    throw new Error("后端没有返回可读取的流。");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let sawDone = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() || "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line === "data: [DONE]") continue;

      const payload = line.startsWith("data:") ? line.slice(5).trim() : line;
      let event;
      try {
        event = JSON.parse(payload);
      } catch {
        yield { type: "delta", text: payload };
        continue;
      }
      if (event.type === "done") sawDone = true;
      for (const normalized of normalizeBackendEvent(event)) {
        yield normalized;
      }
    }
  }

  if (buffer.trim()) {
    const payload = buffer.trim().startsWith("data:")
      ? buffer.trim().slice(5).trim()
      : buffer.trim();
    if (payload && payload !== "[DONE]") {
      let event;
      try {
        event = JSON.parse(payload);
      } catch {
        yield { type: "delta", text: payload };
        event = null;
      }
      if (event) {
        if (event.type === "done") sawDone = true;
        for (const normalized of normalizeBackendEvent(event)) {
          yield normalized;
        }
      }
    }
  }

  if (!sawDone) yield { type: "done" };
}

function normalizeBackendEvent(event) {
  if (event.type === "result") {
    const data = event.data || {};
    return [
      { type: "delta", text: buildAnswerMarkdown(data) },
      { type: "artifacts", artifacts: buildArtifacts(data) },
    ];
  }
  if (event.type === "error") {
    throw new Error(event.message || "后端流式任务失败");
  }
  return [event];
}

function buildAnswerMarkdown(data) {
  const result = data.result || {};
  const lines = [result.answer || "后端没有返回答案。"];

  lines.push("");
  lines.push("---");
  lines.push(`- 执行模式：\`${data.mode || "unknown"}\``);
  lines.push(`- 任务类型：\`${data.operation || "unknown"}\``);

  if (data.selected_table) {
    const selected = data.selected_table;
    lines.push(
      `- 使用表格：\`${displayWorkbookName(selected.workbook || selected.workbook_path)} / ${selected.sheet || ""} / rows ${(selected.row_range || []).join("-")}\``,
    );
  }

  const performance = data.performance || {};
  const llm = performance.llm || {};
  if (Number.isFinite(performance.total_elapsed_ms)) {
    lines.push(
      `- 性能：\`${formatDuration(performance.total_elapsed_ms)} · ${formatInteger(
        llm.call_count || 0,
      )} 次 LLM · ${formatInteger(llm.total_tokens || 0)} token\``,
    );
  }

  if (data.planner_error) {
    lines.push(`- Planner 回退原因：\`${data.planner_error}\``);
  }
  if (data.synthesis_error) {
    lines.push(`- 答案润色回退原因：\`${data.synthesis_error}\``);
  }

  return `${lines.join("\n")}\n`;
}

function buildArtifacts(data) {
  const artifacts = [];
  const performance = performanceToArtifact(data.performance);
  if (performance) artifacts.push(performance);
  artifacts.push(...retrievalToArtifacts(data.retrieval));

  const evidence = extractEvidenceTable(data);
  if (evidence) artifacts.push(evidence);

  const visualizationHtml = data.result?.visualization_html;
  if (visualizationHtml) {
    artifacts.push({
      type: "chart",
      caption: "后端执行器生成的可视化结果。",
      html: visualizationHtml,
      alt: "Agent generated visualization",
    });
  }

  const citations = buildCitations(data);
  if (citations.length) {
    artifacts.push({ type: "citations", items: citations });
  }

  return artifacts;
}

function performanceToArtifact(performance) {
  if (!performance || !Number.isFinite(performance.total_elapsed_ms)) return null;
  const phaseElapsed = performance.phase_elapsed_ms || {};
  const llm = performance.llm || {};
  const labels = {
    retrieval: "检索表格",
    planning: "理解与规划",
    execution: "执行与探索",
    synthesis: "生成与审查",
  };
  return {
    type: "performance",
    totalElapsedMs: performance.total_elapsed_ms,
    totalTokens: llm.total_tokens || 0,
    promptTokens: llm.prompt_tokens || 0,
    completionTokens: llm.completion_tokens || 0,
    callCount: llm.call_count || 0,
    calls: Array.isArray(llm.calls) ? llm.calls : [],
    phases: Object.entries(labels).map(([key, label]) => ({
      key,
      label,
      elapsedMs: phaseElapsed[key] || 0,
    })),
  };
}

function retrievalToArtifacts(retrieval) {
  const workbooks = retrieval?.workbooks || [];
  const artifacts = [];
  workbooks.slice(0, 4).forEach((workbook, workbookIndex) => {
    (workbook.sheets || []).slice(0, 2).forEach((sheet) => {
      (sheet.chunks || []).slice(0, 2).forEach((chunk) => {
        artifacts.push({
          type: "retrieval",
          title: `Top ${workbookIndex + 1} · ${displayWorkbookName(workbook.workbook_name || workbook.workbook_path) || "Workbook"}`,
          score: formatScore(chunk.score ?? sheet.score ?? workbook.score),
          workbook: displayWorkbookName(workbook.workbook_name || workbook.workbook_path),
          sheet: sheet.sheet_name || chunk.sheet_name || "",
          range: `Rows ${chunk.row_start ?? "?"}-${chunk.row_end ?? "?"}`,
        });
      });
    });
  });
  return artifacts;
}

function extractEvidenceTable(data) {
  const details = data.result?.details || {};
  const selectedColumns = data.selected_table?.columns || [];
  const candidates = [
    details.rows,
    details.matches,
    details.evidence_rows,
    details.summary?.preview_rows,
    details.preview_rows,
  ];
  const rawRows = candidates.find((value) => Array.isArray(value) && value.length);
  if (!rawRows) return null;

  const rows = normalizeRows(rawRows, selectedColumns);
  if (!rows.length) return null;
  const columns = Array.from(new Set(rows.flatMap((row) => Object.keys(row)))).slice(0, 16);
  return {
    type: "evidence_table",
    caption: "后端返回的证据行 / 执行明细预览。",
    columns,
    rows: rows.slice(0, 30),
  };
}

function normalizeRows(rawRows, fallbackColumns = []) {
  return rawRows
    .map((item) => {
      const row = item?.row || item;
      if (Array.isArray(row)) {
        return Object.fromEntries(
          row.map((value, index) => [fallbackColumns[index] || `column_${index + 1}`, value]),
        );
      }
      if (row && typeof row === "object") return row;
      return null;
    })
    .filter(Boolean);
}

function buildCitations(data) {
  const citations = [];
  if (data.selected_table) {
    const selected = data.selected_table;
    citations.push(
      `${displayWorkbookName(selected.workbook || selected.workbook_path) || "workbook"} / ${selected.sheet || "sheet"} / rows ${(selected.row_range || []).join("-")}`,
    );
  }
  (data.retrieval?.workbooks || []).slice(0, 3).forEach((workbook) => {
    (workbook.sheets || []).slice(0, 1).forEach((sheet) => {
      (sheet.chunks || []).slice(0, 2).forEach((chunk) => {
        if (chunk.chunk_id) citations.push(`chunk=${chunk.chunk_id} rows=${chunk.row_start}-${chunk.row_end}`);
      });
    });
  });
  return Array.from(new Set(citations)).slice(0, 8);
}

function splitForStreaming(text) {
  const chunks = text.match(/[\s\S]{1,120}/g) || [text];
  return chunks;
}

function formatScore(value) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(3) : "unknown";
}

function formatDuration(value) {
  const milliseconds = Number(value) || 0;
  if (milliseconds < 1000) return `${Math.round(milliseconds)}ms`;
  return `${(milliseconds / 1000).toFixed(milliseconds < 10000 ? 2 : 1)}s`;
}

function formatInteger(value) {
  return Math.max(0, Number(value) || 0).toLocaleString("zh-CN");
}

function formatPurpose(value) {
  return (
    {
      planner: "任务规划",
      react_action: "动作决策",
      answer_synthesis: "答案生成",
      output_review: "结果审查",
    }[value] || value || "其他"
  );
}

function basename(path) {
  return String(path || "").split(/[\\/]/).pop() || "";
}

function displayWorkbookName(value) {
  return basename(value);
}

async function* sendQuestionWithMock(question) {
  const artifacts = [
    {
      type: "retrieval",
      title: "Annual Revenue",
      score: "0.92",
      workbook: "workbook_mock.xlsx",
      sheet: "Revenue",
      range: "A1:B3",
    },
    {
      type: "evidence_table",
      caption: "用于计算同比增长率的证据行。",
      columns: ["year", "revenue", "source"],
      rows: [
        { year: "2023", revenue: "100", source: "Revenue!B2" },
        { year: "2024", revenue: "130", source: "Revenue!B3" },
      ],
    },
    {
      type: "chart",
      caption: "后端可返回 Python 脚本生成的图片 URL 或 base64。",
      src: createMockChartImage(),
      alt: "Revenue trend chart",
    },
    {
      type: "citations",
      items: ["table_revenue_001 row=1 column=revenue", "table_revenue_001 row=0 column=revenue"],
    },
  ];

  const chunks = [
    "我先从 Excel 知识库中检索到了收入相关表格，并定位到 `Revenue!A1:B3`。\n\n",
    "**证据行：**\n\n| year | revenue | source |\n| --- | ---: | --- |\n| 2023 | 100 | Revenue!B2 |\n| 2024 | 130 | Revenue!B3 |\n\n",
    "因此同比增长率为：\n\n```text\n(130 - 100) / 100 = 30%\n```\n\n",
    "- 当前为 **LangGraph ReAct V2**：主 Agent 负责路由、工具调用、观察结果和校验。\n- 右侧列出了召回表、证据行、图表和引用单元格。",
  ];

  for (const [index, chunk] of chunks.entries()) {
    await wait(420 + index * 120);
    yield { type: "progress", index: Math.min(index + 1, 3) };
    yield { type: "delta", text: chunk };
  }

  await wait(180);
  yield { type: "artifacts", artifacts };
  yield { type: "done" };
}

async function handleQuestion(question) {
  if (!question.trim() || state.isStreaming) return;

  state.isStreaming = true;
  els.submit.disabled = true;
  els.input.value = "";
  autosizeInput();
  clearArtifacts();
  addMessage("user", question, "用户问题");

  const { content, cursor } = addStreamingMessage();
  let answer = "";
  let artifacts = [];

  try {
    const events = await sendQuestion(question);
    for await (const event of events) {
      if (event.type === "progress") {
        setProgress(event.index, event.detail, event.elapsed_ms, event.node);
      }
      if (event.type === "delta") {
        answer += event.text;
        content.innerHTML = renderMarkdown(answer);
        content.appendChild(cursor);
        els.stream.scrollTop = els.stream.scrollHeight;
      }
      if (event.type === "artifacts") {
        artifacts = event.artifacts;
        renderArtifacts(artifacts);
      }
      if (event.type === "done") {
        setProgress(4, "任务完成", event.elapsed_ms, "complete");
      }
    }
  } catch (error) {
    answer = `接口暂不可用：${error.message}`;
    content.innerHTML = renderMarkdown(answer);
  } finally {
    cursor.remove();
    state.isStreaming = false;
    els.submit.disabled = false;
    saveConversation(question, answer, artifacts);
  }
}

function saveConversation(question, answer, artifacts) {
  const item = {
    id: makeId("conv"),
    title: question.length > 26 ? `${question.slice(0, 26)}...` : question,
    question,
    answer,
    artifacts,
    mode: state.mode,
    createdAt: new Date().toLocaleTimeString("zh-CN", {
      hour: "2-digit",
      minute: "2-digit",
    }),
  };
  state.activeConversationId = item.id;
  state.conversations = [item, ...state.conversations].slice(0, 12);
  saveConversations();
  renderConversationList();
}

function autosizeInput() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 140)}px`;
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function renderMarkdown(source) {
  source = normalizeMarkdownSource(source);
  const codeBlocks = [];
  let text = source.replace(/```([a-zA-Z0-9_-]+)?\n?([\s\S]*?)```/g, (_, _lang, code) => {
    const token = `@@CODE_BLOCK_${codeBlocks.length}@@`;
    codeBlocks.push(`<pre><code>${escapeHtml(code.trim())}</code></pre>`);
    return `\n${token}\n`;
  });

  text = escapeHtml(text);
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noreferrer">$1</a>',
  );
  text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  const lines = text.split(/\n/);
  const html = [];

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const trimmed = line.trim();

    if (!trimmed) continue;

    const codeMatch = trimmed.match(/^@@CODE_BLOCK_(\d+)@@$/);
    if (codeMatch) {
      html.push(codeBlocks[Number(codeMatch[1])]);
      continue;
    }

    if (/^\|.+\|$/.test(trimmed) && lines[index + 1]?.trim().match(/^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/)) {
      const headers = splitMarkdownRow(trimmed);
      index += 2;
      const rows = [];
      while (index < lines.length && /^\|.+\|$/.test(lines[index].trim())) {
        rows.push(splitMarkdownRow(lines[index].trim()));
        index += 1;
      }
      index -= 1;
      html.push(
        `<div class="markdown-table"><table><thead><tr>${headers
          .map((cell) => `<th>${cell}</th>`)
          .join("")}</tr></thead><tbody>${rows
          .map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
          .join("")}</tbody></table></div>`,
      );
      continue;
    }

    if (/^#{1,3}\s+/.test(trimmed)) {
      const level = Math.min(trimmed.match(/^#+/)?.[0].length || 3, 3);
      html.push(`<h${level}>${trimmed.replace(/^#{1,3}\s+/, "")}</h${level}>`);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, ""));
        index += 1;
      }
      index -= 1;
      html.push(`<ul>${items.map((item) => `<li>${item}</li>`).join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*\d+\.\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*\d+\.\s+/, ""));
        index += 1;
      }
      index -= 1;
      html.push(`<ol>${items.map((item) => `<li>${item}</li>`).join("")}</ol>`);
      continue;
    }

    html.push(`<p>${line}</p>`);
  }

  return html.join("");
}

function normalizeMarkdownSource(source) {
  return String(source ?? "").replaceAll("\\r\\n", "\n").replaceAll("\\n", "\n");
}

function splitMarkdownRow(row) {
  return row
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function escapeHtml(value) {
  value = String(value ?? "");
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function loadBackendStatus() {
  if (!HEALTH_ENDPOINT) return;
  try {
    const response = await fetch(HEALTH_ENDPOINT);
    const data = await response.json();
    const retrievalReady = data.retrieval === "available";
    els.backendStatus.textContent = retrievalReady
      ? `后端已连接 · ${data.llm || "llm unknown"}`
      : "后端已连接 · 索引缺失";
    els.statusDot?.classList.toggle("online", retrievalReady);
  } catch {
    els.backendStatus.textContent = "后端未连接";
    els.statusDot?.classList.remove("online");
  }
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  handleQuestion(els.input.value);
});

els.input.addEventListener("input", autosizeInput);
els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});

els.newChat.addEventListener("click", () => {
  state.activeConversationId = null;
  els.stream.innerHTML = "";
  els.stream.appendChild(els.empty);
  els.empty.hidden = false;
  clearArtifacts();
  renderConversationList();
  els.input.focus();
});

els.clearInspector.addEventListener("click", clearArtifacts);

els.modeButtons.forEach((button) => {
  button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    els.modeButtons.forEach((item) => item.classList.toggle("active", item === button));
  });
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    els.input.value = button.dataset.prompt;
    autosizeInput();
    els.input.focus();
  });
});

loadConversations();
renderConversationList();
clearArtifacts();
loadBackendStatus();

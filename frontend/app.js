const API_ENDPOINT = "/api/ask";
const STREAM_ENDPOINT = "/api/ask/stream";
const HEALTH_ENDPOINT = "/api/health";
const KNOWLEDGE_ENDPOINT = "/api/knowledge";
const KNOWLEDGE_UPLOAD_ENDPOINT = "/api/knowledge/upload";
const DEFAULT_REACT_ENGINE = "langchain";

function loadReactEngine() {
  const stored = localStorage.getItem("tabrec_react_engine");
  return stored === "legacy" ? "legacy" : DEFAULT_REACT_ENGINE;
}

const state = {
  mode: "react",
  reactEngine: loadReactEngine(),
  conversations: [],
  activeConversationId: null,
  isStreaming: false,
  tasks: new Map(),
  conversationSaveTimer: null,
  view: "home",
  selectedWorkbook: null,
  knowledgeLanguage: "chinese",
  knowledgeStatus: null,
  jobPollTimer: null,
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
  homeButton: document.querySelector("#homeButton"),
  knowledgeButton: document.querySelector("#knowledgeButton"),
  homeTopButton: document.querySelector("#homeTopButton"),
  chatViewButton: document.querySelector("#chatViewButton"),
  knowledgeTopButton: document.querySelector("#knowledgeTopButton"),
  mainPanel: document.querySelector(".main-panel"),
  homeView: document.querySelector("#homeView"),
  workspace: document.querySelector(".workspace"),
  knowledgeView: document.querySelector("#knowledgeView"),
  topbarEyebrow: document.querySelector("#topbarEyebrow"),
  topbarTitle: document.querySelector("#topbarTitle"),
  progress: [...document.querySelectorAll(".progress-step")],
  progressStatus: document.querySelector("#progressStatus"),
  planPanel: document.querySelector("#planPanel"),
  planSummary: document.querySelector("#planSummary"),
  planContract: document.querySelector("#planContract"),
  planSteps: document.querySelector("#planSteps"),
  modeButtons: [...document.querySelectorAll(".mode")],
  engineControl: document.querySelector("#engineControl"),
  engineOptions: [...document.querySelectorAll(".engine-option")],
  backendStatus: document.querySelector("#backendStatus"),
  statusDot: document.querySelector(".status-dot"),
  template: document.querySelector("#messageTemplate"),
  refreshKnowledge: document.querySelector("#refreshKnowledgeButton"),
  knowledgeSummary: document.querySelector("#knowledgeSummary"),
  knowledgePath: document.querySelector("#knowledgePath"),
  indexBadge: document.querySelector("#indexBadge"),
  documentCount: document.querySelector("#documentCount"),
  documentList: document.querySelector("#documentList"),
  languageOptions: [...document.querySelectorAll(".language-option")],
  uploadDropzone: document.querySelector("#uploadDropzone"),
  workbookInput: document.querySelector("#workbookInput"),
  selectedFile: document.querySelector("#selectedFile"),
  selectedFileName: document.querySelector("#selectedFileName"),
  selectedFileSize: document.querySelector("#selectedFileSize"),
  removeSelectedFile: document.querySelector("#removeSelectedFile"),
  replaceExisting: document.querySelector("#replaceExisting"),
  uploadWorkbook: document.querySelector("#uploadWorkbookButton"),
  ingestionJob: document.querySelector("#ingestionJob"),
  jobTitle: document.querySelector("#jobTitle"),
  jobStatus: document.querySelector("#jobStatus"),
  jobMessage: document.querySelector("#jobMessage"),
  jobMeta: document.querySelector("#jobMeta"),
  homeAsk: document.querySelector("#homeAskButton"),
  homeIngest: document.querySelector("#homeIngestButton"),
  homeBrowseKnowledge: document.querySelector("#homeBrowseKnowledgeButton"),
  quickAsk: document.querySelector("#quickAskButton"),
  quickUpload: document.querySelector("#quickUploadButton"),
  dashboardLibraryCount: document.querySelector("#dashboardLibraryCount"),
  dashboardLibraryMeta: document.querySelector("#dashboardLibraryMeta"),
  dashboardWorkbookCount: document.querySelector("#dashboardWorkbookCount"),
  dashboardWorkbookMeta: document.querySelector("#dashboardWorkbookMeta"),
  dashboardChunkCount: document.querySelector("#dashboardChunkCount"),
  dashboardQueryCount: document.querySelector("#dashboardQueryCount"),
  dashboardQueryMeta: document.querySelector("#dashboardQueryMeta"),
  heroStatusText: document.querySelector("#heroStatusText"),
  heroStatusDetail: document.querySelector("#heroStatusDetail"),
  heroStatusDot: document.querySelector(".hero-status-dot"),
  activityTotal: document.querySelector("#activityTotal"),
  activityCaption: document.querySelector("#activityCaption"),
  activityHeatmap: document.querySelector("#activityHeatmap"),
  heatmapMonths: document.querySelector("#heatmapMonths"),
  popularWorkbookList: document.querySelector("#popularWorkbookList"),
  popularDataBadge: document.querySelector("#popularDataBadge"),
  dashboardIndexHealth: document.querySelector("#dashboardIndexHealth"),
  libraryTotalFiles: document.querySelector("#libraryTotalFiles"),
  libraryComposition: document.querySelector("#libraryComposition"),
  chineseLibraryCount: document.querySelector("#chineseLibraryCount"),
  englishLibraryCount: document.querySelector("#englishLibraryCount"),
  loginDemo: document.querySelector("#loginDemoButton"),
  supportDemo: document.querySelector("#supportDemoButton"),
  demoToast: document.querySelector("#demoToast"),
};

function makeId(prefix) {
  return `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

function loadConversations() {
  try {
    const stored = JSON.parse(localStorage.getItem("tabrec_conversations") || "[]");
    state.conversations = Array.isArray(stored)
      ? stored.map(normalizeConversation).filter(Boolean)
      : [];
  } catch {
    state.conversations = [];
  }
}

function normalizeConversation(conversation) {
  if (!conversation || typeof conversation !== "object") return null;
  let turns = Array.isArray(conversation.turns) ? conversation.turns : [];
  if (!turns.length && conversation.question) {
    turns = [
      {
        id: makeId("turn"),
        question: conversation.question,
        answer: conversation.answer || "",
        artifacts: conversation.artifacts || [],
        createdDate: conversation.createdDate || new Date().toISOString(),
      },
    ];
  }
  turns = turns
    .filter((turn) => turn?.question)
    .map((turn) => ({
      ...turn,
      id: turn.id || makeId("turn"),
      answer: turn.answer || "",
      artifacts: Array.isArray(turn.artifacts) ? turn.artifacts : [],
      status: turn.status === "running" ? "interrupted" : turn.status || "completed",
      progress: turn.progress || null,
      plan: turn.plan || null,
    }));
  if (!turns.length) return null;
  return {
    ...conversation,
    id: conversation.id || makeId("conv"),
    title: conversation.title || turns[0].question,
    turns,
  };
}

function saveConversations() {
  localStorage.setItem("tabrec_conversations", JSON.stringify(state.conversations.slice(0, 12)));
}

function scheduleConversationSave() {
  window.clearTimeout(state.conversationSaveTimer);
  state.conversationSaveTimer = window.setTimeout(saveConversations, 250);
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
    const running = conversation.turns.some((turn) =>
      ["running", "awaiting_selection"].includes(turn.status),
    );
    const button = document.createElement("button");
    button.className = `conversation-item ${
      conversation.id === state.activeConversationId ? "active" : ""
    }`;
    button.type = "button";
    button.innerHTML = `
      <strong>${escapeHtml(conversation.title)}</strong>
      <span>${running ? "运行中 · " : ""}${conversation.mode} · ${conversation.createdAt}</span>
    `;
    button.addEventListener("click", () => restoreConversation(conversation.id));
    els.conversationList.appendChild(button);
  });
}

function restoreConversation(id) {
  const conversation = state.conversations.find((item) => item.id === id);
  if (!conversation) return;
  showView("chat");
  state.activeConversationId = id;
  els.empty.hidden = true;
  els.stream.innerHTML = "";
  conversation.turns.forEach((turn) => {
    addMessage("user", turn.question, "用户问题", `${turn.id}-user`);
    const label = turn.status === "running" ? "TabRec Agent · 流式输出" : "TabRec Agent";
    const content = addMessage("assistant", turn.answer, label, turn.id);
    if (turn.status === "running") appendCursor(content);
    if (turn.status === "interrupted" && !turn.answer) {
      content.innerHTML = renderMarkdown("任务因页面刷新而中断，请重新发送。 ");
    }
    renderArtifacts(turn.artifacts || [], content);
  });
  restoreConversationProgress(conversation);
  renderPlan(conversation.turns.at(-1)?.plan || null);
  renderConversationList();
  renderPendingSelection(id);
  els.stream.scrollTop = els.stream.scrollHeight;
}

function addMessage(role, content, label, turnId = null) {
  els.empty.hidden = true;
  const node = els.template.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  if (turnId) node.dataset.turnId = turnId;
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

function appendCursor(content) {
  content.querySelector(".cursor")?.remove();
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  content.appendChild(cursor);
  return cursor;
}

function turnContent(turnId) {
  const node = [...els.stream.querySelectorAll(".message")].find(
    (item) => item.dataset.turnId === turnId,
  );
  return node?.querySelector(".message-content") || null;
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

function renderPlan(plan) {
  if (!els.planPanel || !els.planSteps) return;
  const steps = Array.isArray(plan?.steps) ? plan.steps : [];
  if (!steps.length) {
    els.planPanel.hidden = true;
    els.planSteps.innerHTML = "";
    if (els.planContract) els.planContract.textContent = "";
    if (els.planSummary) els.planSummary.textContent = "";
    return;
  }

  const completed = steps.filter((step) => step.status === "completed").length;
  els.planPanel.hidden = false;
  els.planSummary.textContent = `${completed}/${steps.length}`;
  els.planContract.textContent = plan.result_contract || plan.goal || "";
  els.planSteps.innerHTML = steps
    .map((step, index) => {
      const status = ["pending", "in_progress", "completed", "blocked"].includes(step.status)
        ? step.status
        : "pending";
      const icon = status === "completed" ? "✓" : status === "blocked" ? "!" : index + 1;
      const statusLabel = {
        pending: "等待执行",
        in_progress: "执行中",
        completed: "已完成",
        blocked: "等待修复",
      }[status];
      return `
        <li class="plan-step ${status}">
          <span class="plan-step-marker" aria-hidden="true">${icon}</span>
          <div class="plan-step-copy">
            <strong>${escapeHtml(step.description || `阶段 ${index + 1}`)}</strong>
            <small>${escapeHtml(statusLabel)}</small>
          </div>
        </li>
      `;
    })
    .join("");
}

function restoreConversationProgress(conversation) {
  const latestTurn = conversation.turns.at(-1);
  if (!latestTurn?.progress) {
    resetProgress();
    return;
  }
  if (latestTurn.status === "completed") {
    setProgress(4, "任务完成", latestTurn.progress.elapsedMs, "complete");
    return;
  }
  if (latestTurn.status === "error" || latestTurn.status === "interrupted") {
    resetProgress();
    els.progressStatus.textContent = latestTurn.status === "error" ? "任务失败" : "任务已中断";
    return;
  }
  setProgress(
    latestTurn.progress.index ?? 0,
    latestTurn.progress.detail,
    latestTurn.progress.elapsedMs,
    latestTurn.progress.node,
  );
}

function findConversation(conversationId) {
  return state.conversations.find((conversation) => conversation.id === conversationId) || null;
}

function findTurn(conversationId, turnId) {
  return findConversation(conversationId)?.turns.find((turn) => turn.id === turnId) || null;
}

function updateTurn(conversationId, turnId, patch) {
  const turn = findTurn(conversationId, turnId);
  if (!turn) return null;
  Object.assign(turn, patch);
  const conversation = findConversation(conversationId);
  if (conversation) conversation.updatedDate = new Date().toISOString();
  scheduleConversationSave();
  return turn;
}

function activeTurnContent(conversationId, turnId) {
  if (state.activeConversationId !== conversationId) return null;
  return turnContent(turnId);
}

function beginConversationTurn(question) {
  const now = new Date();
  const sourceConversation = findConversation(state.activeConversationId);
  const history = conversationHistory(sourceConversation);
  const contexts = conversationContexts(sourceConversation);
  const turn = {
    id: makeId("turn"),
    question,
    answer: "",
    artifacts: [],
    context: null,
    status: "running",
    progress: { index: 0, detail: "正在提交问题", elapsedMs: null, node: "start" },
    plan: null,
    createdDate: now.toISOString(),
  };

  let conversation;
  if (sourceConversation) {
    sourceConversation.turns.push(turn);
    sourceConversation.mode = state.mode;
    sourceConversation.createdAt = now.toLocaleTimeString("zh-CN", {
      hour: "2-digit",
      minute: "2-digit",
    });
    sourceConversation.updatedDate = now.toISOString();
    state.conversations = [
      sourceConversation,
      ...state.conversations.filter((item) => item.id !== sourceConversation.id),
    ].slice(0, 12);
    conversation = sourceConversation;
  } else {
    conversation = {
      id: makeId("conv"),
      title: question.length > 26 ? `${question.slice(0, 26)}...` : question,
      turns: [turn],
      mode: state.mode,
      createdAt: now.toLocaleTimeString("zh-CN", {
        hour: "2-digit",
        minute: "2-digit",
      }),
      createdDate: now.toISOString(),
      updatedDate: now.toISOString(),
    };
    state.conversations = [conversation, ...state.conversations].slice(0, 12);
  }

  state.activeConversationId = conversation.id;
  saveConversations();
  renderConversationList();
  return { conversationId: conversation.id, turnId: turn.id, history, contexts };
}

function clearArtifacts() {
  if (els.artifactStack) {
    els.artifactStack.innerHTML = `
      <div class="hint-card">
        <strong>等待一次提问</strong>
        <p>右侧会展示召回候选、证据行、引用位置和执行信息。</p>
      </div>
    `;
  }
  renderPlan(null);
  resetProgress();
}

function renderArtifactPlaceholder() {
  if (!els.artifactStack) return;
  els.artifactStack.innerHTML = `
    <div class="hint-card">
      <strong>暂无溯源信息</strong>
      <p>本轮暂未返回召回候选、证据行或引用位置。</p>
    </div>
  `;
}

function renderArtifacts(artifacts, contentNode) {
  if (els.artifactStack) {
    els.artifactStack.innerHTML = "";
    const provenance = artifacts.filter((artifact) => artifact.type !== "chart");
    provenance.forEach((artifact) => {
      if (artifact.type === "performance") renderPerformance(artifact, els.artifactStack);
      if (artifact.type === "retrieval") renderRetrievalCard(artifact, els.artifactStack);
      if (artifact.type === "evidence_table") renderEvidenceTable(artifact, els.artifactStack);
      if (artifact.type === "citations") renderCitations(artifact, els.artifactStack);
    });
    if (!provenance.length) renderArtifactPlaceholder();
  }

  const bubble = contentNode?.closest(".bubble");
  if (!bubble) return;
  bubble.querySelector(".message-results")?.remove();
  const charts = artifacts.filter((artifact) => artifact.type === "chart");
  if (!charts.length) return;
  const target = document.createElement("div");
  target.className = "message-results";
  charts.forEach((artifact) => renderChart(artifact, target));
  bubble.appendChild(target);
  els.stream.scrollTop = els.stream.scrollHeight;
}

function renderPerformance(artifact, target) {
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
  target.appendChild(card);
}

function renderRetrievalCard(artifact, target) {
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
  target.appendChild(card);
}

function renderEvidenceTable(artifact, target) {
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
  target.appendChild(card);
}

function renderChart(artifact, target) {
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
  target.appendChild(card);
}

function renderCitations(artifact, target) {
  const card = document.createElement("section");
  card.className = "artifact-card";
  card.innerHTML = `
    <h4>引用单元格</h4>
    <div class="citation-list">
      ${artifact.items.map((item) => `<span class="citation">${escapeHtml(item)}</span>`).join("")}
    </div>
  `;
  target.appendChild(card);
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

async function sendQuestion(question, continuation = null, conversation = null) {
  if (STREAM_ENDPOINT) {
    return sendQuestionViaSse(question, continuation, conversation);
  }
  if (API_ENDPOINT) {
    return sendQuestionViaApi(question, continuation, conversation);
  }
  return sendQuestionWithMock(question);
}

function questionRequestBody(question, continuation, conversation) {
  if (continuation) {
    return {
      request_id: continuation.requestId,
      selected_table_id: continuation.selectedTableId,
      react_engine: state.reactEngine,
    };
  }
  return {
    question,
    mode: state.mode,
    react_engine: state.reactEngine,
    conversation_id: conversation?.id || null,
    history: conversation?.history || [],
    turn_contexts: conversation?.contexts || [],
  };
}

async function* sendQuestionViaApi(question, continuation = null, conversation = null) {
  yield { type: "progress", index: 0 };
  const response = await fetch(API_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(questionRequestBody(question, continuation, conversation)),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.error) {
    throw new Error(data.error || `后端返回 ${response.status}`);
  }
  if (data.status === "awaiting_selection") {
    yield { type: "clarification", ...data };
    yield { type: "done", status: "awaiting_selection" };
    return;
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

  yield { type: "turn_context", context: data.turn_context || null };
  yield { type: "artifacts", artifacts };
  yield { type: "done" };
}

async function* sendQuestionViaSse(question, continuation = null, conversation = null) {
  const response = await fetch(STREAM_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(questionRequestBody(question, continuation, conversation)),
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
      { type: "turn_context", context: data.turn_context || null },
      { type: "plan", plan: data.task_plan || null },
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
  const visualizationHtml = data.result?.visualization_html;
  if (visualizationHtml) {
    artifacts.push({
      type: "chart",
      caption: "后端执行器生成的可视化结果。",
      html: visualizationHtml,
      alt: "Agent generated visualization",
    });
  }

  const evidence = extractEvidenceTable(data);
  if (evidence) artifacts.push(evidence);

  const citations = buildCitations(data);
  if (citations.length) {
    artifacts.push({ type: "citations", items: citations });
  }

  artifacts.push(...retrievalToArtifacts(data.retrieval));
  const performance = performanceToArtifact(data.performance);
  if (performance) artifacts.push(performance);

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
    caption: "来自原始 Excel 的证据行，不包含聚合结果。",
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
  // Verified row-level provenance from the agent. Prefer it over the guesses
  // below, which are derived from retrieval chunks rather than executed rows.
  if (Array.isArray(data.citations) && data.citations.length) {
    return Array.from(
      new Set(
        data.citations.map((item) => {
          const where = [item.workbook, item.sheet].filter(Boolean).join(" / ");
          const cell = [
            item.row != null ? `第 ${item.row} 行` : "",
            item.column || "",
          ]
            .filter(Boolean)
            .join(" ");
          return [where, cell].filter(Boolean).join(" · ") || item.table_id;
        }),
      ),
    ).slice(0, 8);
  }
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

  const job = beginConversationTurn(question);
  state.isStreaming = true;
  els.submit.disabled = true;
  els.engineOptions.forEach((button) => {
    button.disabled = true;
  });
  els.input.value = "";
  autosizeInput();
  restoreConversation(job.conversationId);
  let answer = "";
  let artifacts = [];
  let turnContext = null;
  let continuation = null;
  const conversation = {
    id: job.conversationId,
    history: job.history,
    contexts: job.contexts,
  };
  const task = { ...job, pendingSelection: null };
  state.tasks.set(job.conversationId, task);

  try {
    while (true) {
      let clarification = null;
      const events = await sendQuestion(question, continuation, conversation);
      for await (const event of events) {
        if (event.type === "progress") {
          const progress = {
            index: event.index,
            detail: event.detail || "任务运行中",
            elapsedMs: event.elapsed_ms ?? null,
            node: event.node || "",
          };
          const patch = { progress, status: "running" };
          if (event.task_plan) patch.plan = event.task_plan;
          updateTurn(job.conversationId, job.turnId, patch);
          if (state.activeConversationId === job.conversationId) {
            setProgress(progress.index, progress.detail, progress.elapsedMs, progress.node);
            if (event.task_plan) renderPlan(event.task_plan);
          }
        }
        if (event.type === "plan") {
          updateTurn(job.conversationId, job.turnId, { plan: event.plan || null });
          if (state.activeConversationId === job.conversationId) {
            renderPlan(event.plan || null);
          }
        }
        if (event.type === "delta") {
          answer += event.text;
          updateTurn(job.conversationId, job.turnId, { answer });
          const content = activeTurnContent(job.conversationId, job.turnId);
          if (content) {
            content.innerHTML = renderMarkdown(answer);
            appendCursor(content);
            els.stream.scrollTop = els.stream.scrollHeight;
          }
        }
        if (event.type === "artifacts") {
          artifacts = event.artifacts;
          updateTurn(job.conversationId, job.turnId, { artifacts });
          const content = activeTurnContent(job.conversationId, job.turnId);
          if (content) renderArtifacts(artifacts, content);
        }
        if (event.type === "turn_context") {
          turnContext = event.context;
          updateTurn(job.conversationId, job.turnId, { context: turnContext });
        }
        if (event.type === "clarification") {
          clarification = event;
          artifacts = retrievalToArtifacts(event.retrieval);
          updateTurn(job.conversationId, job.turnId, {
            artifacts,
            status: "awaiting_selection",
          });
          const content = activeTurnContent(job.conversationId, job.turnId);
          if (content) renderArtifacts(artifacts, content);
        }
        if (event.type === "done" && event.status !== "awaiting_selection") {
          const progress = {
            index: 4,
            detail: "任务完成",
            elapsedMs: event.elapsed_ms ?? null,
            node: "complete",
          };
          updateTurn(job.conversationId, job.turnId, { progress });
          if (state.activeConversationId === job.conversationId) {
            setProgress(4, "任务完成", event.elapsed_ms, "complete");
          }
        }
      }

      if (!clarification) break;
      const selection = await waitForTableSelection(task, clarification);
      continuation = {
        requestId: clarification.request_id,
        selectedTableId: selection.tableId,
      };
      updateTurn(job.conversationId, job.turnId, { status: "running" });
      const content = activeTurnContent(job.conversationId, job.turnId);
      if (content) {
        content.innerHTML = selectionConfirmationMarkup(selection);
        appendCursor(content);
        setProgress(1, "已确认数据来源，正在继续理解与规划", null, "resume");
      }
    }
  } catch (error) {
    answer = `接口暂不可用：${error.message}`;
    updateTurn(job.conversationId, job.turnId, { answer, status: "error" });
    const content = activeTurnContent(job.conversationId, job.turnId);
    if (content) content.innerHTML = renderMarkdown(answer);
  } finally {
    const currentTurn = findTurn(job.conversationId, job.turnId);
    const finalStatus = currentTurn?.status === "error" ? "error" : "completed";
    updateTurn(job.conversationId, job.turnId, {
      answer,
      artifacts,
      context: turnContext,
      status: finalStatus,
    });
    activeTurnContent(job.conversationId, job.turnId)?.querySelector(".cursor")?.remove();
    state.tasks.delete(job.conversationId);
    state.isStreaming = false;
    els.submit.disabled = false;
    els.engineOptions.forEach((button) => {
      button.disabled = false;
    });
    saveConversations();
    renderConversationList();
    els.input.focus();
  }
}

function selectionConfirmationMarkup(selection) {
  return `
    <div class="selection-confirmed">
      <span>已选择</span>
      <strong>${escapeHtml(selection.label)}</strong>
      <small>从已暂停的位置继续，不会重新检索。</small>
    </div>
  `;
}

function waitForTableSelection(task, clarification) {
  return new Promise((resolve) => {
    task.pendingSelection = { clarification, resolve, settled: false };
    renderPendingSelection(task.conversationId);
  });
}

function renderPendingSelection(conversationId) {
  const task = state.tasks.get(conversationId);
  const pending = task?.pendingSelection;
  if (!pending || pending.settled || state.activeConversationId !== conversationId) return;
  const content = activeTurnContent(conversationId, task.turnId);
  if (!content) return;
  renderTableDisambiguation(content, pending.clarification, (selection) => {
    if (pending.settled) return;
    pending.settled = true;
    task.pendingSelection = null;
    pending.resolve(selection);
  });
}

function renderTableDisambiguation(content, clarification, onSelect) {
  const candidates = Array.isArray(clarification.candidates)
    ? clarification.candidates
    : [];
  content.innerHTML = "";

  const panel = document.createElement("section");
  panel.className = "table-disambiguation";
  panel.innerHTML = `
    <div class="table-choice-heading">
      <span>${clarification.decision_source === "planner" ? "Agent 请求确认" : "需要你确认一下"}</span>
      <h3>${escapeHtml(clarification.question || "这次问题应该使用哪张表？")}</h3>
      <p>${escapeHtml(clarification.reason || "多个候选表格都可能影响答案。")}</p>
    </div>
    <div class="table-choice-list"></div>
  `;
  const list = panel.querySelector(".table-choice-list");

  const choose = (tableId, label) => {
    panel.querySelectorAll("button").forEach((button) => {
      button.disabled = true;
    });
    onSelect({ tableId, label });
  };

  candidates.forEach((candidate, index) => {
      const workbook = displayWorkbookName(candidate.workbook_id) || "未命名工作簿";
      const sheet = candidate.sheet_name || "未命名 Sheet";
      const columns = (candidate.columns || []).slice(0, 6).join(" · ");
      const button = document.createElement("button");
      button.className = "table-choice-option";
      button.type = "button";
      button.innerHTML = `
        <span class="choice-rank">${index + 1}</span>
        <span class="choice-copy">
          <strong>${escapeHtml(workbook)}</strong>
          <small>${escapeHtml(sheet)} · score ${formatScore(candidate.score)}</small>
          <em>${escapeHtml(candidate.summary || candidate.title || "暂无摘要")}</em>
          ${columns ? `<i>${escapeHtml(columns)}</i>` : ""}
        </span>
        <span class="choice-arrow">→</span>
      `;
      button.addEventListener("click", () => {
        choose(candidate.table_id, `${workbook} / ${sheet}`);
      });
      list.appendChild(button);
  });

  if (clarification.allow_agent_continue !== false) {
      const automatic = document.createElement("button");
      automatic.className = "table-choice-auto";
      automatic.type = "button";
      automatic.innerHTML = `
        <strong>我也不确定，让 Agent 继续判断</strong>
        <small>可能需要逐表探索，耗时会更长。</small>
      `;
      automatic.addEventListener("click", () => {
        choose("__agent_continue__", "让 Agent 继续判断");
      });
      list.appendChild(automatic);
  }

  content.appendChild(panel);
  els.stream.scrollTop = els.stream.scrollHeight;
}

function conversationHistory(conversation) {
  if (!conversation) return [];
  return conversation.turns
    .filter((turn) => turn.status === "completed")
    .flatMap((turn) => [
      { role: "user", content: turn.question },
      { role: "assistant", content: turn.answer },
    ])
    .slice(-8);
}

function conversationContexts(conversation) {
  if (!conversation) return [];
  return conversation.turns
    .map((turn) => turn.context)
    .filter((context) => context && context.workbook_path)
    .slice(-3);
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

function showView(view) {
  state.view = view;
  const home = view === "home";
  const chat = view === "chat";
  const knowledge = view === "knowledge";
  els.homeView.hidden = !home;
  els.mainPanel.classList.toggle("home-active", home);
  els.workspace.hidden = !chat;
  els.engineControl.hidden = !chat;
  els.knowledgeView.hidden = !knowledge;
  els.homeButton.classList.toggle("active", home);
  els.knowledgeButton.classList.toggle("active", knowledge);
  els.homeTopButton.classList.toggle("active", home);
  els.chatViewButton.classList.toggle("active", chat);
  els.knowledgeTopButton.classList.toggle("active", knowledge);
  const headings = {
    home: ["Workspace Overview", "组织 Excel 知识库工作台"],
    chat: ["Table Retrieval + Agent Analysis", "牛马知识库，你的专属excel处理助手"],
    knowledge: ["Knowledge Base Ingestion", "Excel 知识库入库与索引状态"],
  };
  [els.topbarEyebrow.textContent, els.topbarTitle.textContent] = headings[view] || headings.home;
  if (home) loadDashboard();
  if (knowledge) loadKnowledgeStatus();
}

async function loadDashboard() {
  renderDashboardActivity();
  renderPopularWorkbooks();
  try {
    const response = await fetch(KNOWLEDGE_ENDPOINT, { cache: "no-store" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "知识库状态读取失败");
    state.knowledgeStatus = data;
    renderDashboardKnowledge(data);
  } catch (error) {
    renderDashboardKnowledge({
      available: false,
      workbook_count: 126,
      chunk_count: 1842,
      documents: [],
      demo: true,
      error: error.message,
    });
  }
}

function renderDashboardKnowledge(data) {
  const documents = Array.isArray(data.documents) ? data.documents : [];
  const workbookCount = Number(data.workbook_count) || documents.length || 0;
  const chunkCount = Number(data.chunk_count) || 0;
  let chineseCount = documents.filter((item) => item.language !== "english").length;
  let englishCount = documents.filter((item) => item.language === "english").length;

  if (!documents.length && workbookCount) {
    chineseCount = Math.round(workbookCount * 0.58);
    englishCount = workbookCount - chineseCount;
  }
  const libraryCount = [chineseCount, englishCount].filter((count) => count > 0).length || 2;
  const total = Math.max(chineseCount + englishCount, 1);
  const chinesePercent = (chineseCount / total) * 100;

  els.dashboardLibraryCount.textContent = formatInteger(libraryCount);
  els.dashboardLibraryMeta.textContent = `${chineseCount ? "中文库" : ""}${
    chineseCount && englishCount ? " · " : ""
  }${englishCount ? "英文库" : ""}` || "中文库 · 英文库";
  els.dashboardWorkbookCount.textContent = formatInteger(workbookCount);
  els.dashboardWorkbookMeta.textContent = data.demo
    ? "Demo 展示数据"
    : `${formatInteger(data.indexed_workbook_count || workbookCount)} 个已索引`;
  els.dashboardChunkCount.textContent = formatInteger(chunkCount);
  els.libraryTotalFiles.textContent = formatInteger(workbookCount);
  els.chineseLibraryCount.textContent = formatInteger(chineseCount);
  els.englishLibraryCount.textContent = formatInteger(englishCount);
  els.libraryComposition.innerHTML = `<span class="library-cn" style="width:${chinesePercent}%"></span><span class="library-en" style="width:${100 - chinesePercent}%"></span>`;

  const ready = Boolean(data.available);
  els.dashboardIndexHealth.textContent = ready ? "索引可用" : data.demo ? "Demo 模式" : "索引待检查";
  els.dashboardIndexHealth.className = `index-health ${ready ? "ready" : ""}`;
  els.heroStatusText.textContent = ready ? "知识库在线" : data.demo ? "Demo 数据已就绪" : "知识库待连接";
  els.heroStatusDetail.textContent = ready
    ? `${formatInteger(workbookCount)} 个工作簿 · ${formatInteger(chunkCount)} 个 Chunk`
    : data.error || "可继续体验页面交互";
  els.heroStatusDot.classList.toggle("online", ready || data.demo);
}

function renderDashboardActivity() {
  const days = [];
  const now = new Date();
  now.setHours(12, 0, 0, 0);
  const start = new Date(now);
  const weekday = (now.getDay() + 6) % 7;
  start.setDate(now.getDate() - weekday - 13 * 7);

  for (let index = 0; index < 98; index += 1) {
    const date = new Date(start);
    date.setDate(start.getDate() + index);
    const demoSignal = (index * 17 + index * index * 3 + 11) % 19;
    const demoCount = demoSignal > 14 ? 4 : demoSignal > 10 ? 2 : demoSignal > 7 ? 1 : 0;
    days.push({ date, count: date > now ? 0 : demoCount });
  }

  const realCount = state.conversations.length;
  state.conversations.forEach((conversation, index) => {
    const rawDate = conversation.createdDate ? new Date(conversation.createdDate) : new Date(now);
    const key = localDateKey(rawDate);
    const item = days.find((day) => localDateKey(day.date) === key);
    if (item) item.count += 1 + (index === 0 ? 1 : 0);
  });

  const isDemo = realCount < 6;
  if (!isDemo) {
    days.forEach((day) => {
      const hasConversation = state.conversations.some(
        (conversation) =>
          conversation.createdDate &&
          localDateKey(new Date(conversation.createdDate)) === localDateKey(day.date),
      );
      if (!hasConversation) day.count = 0;
    });
  }

  els.activityHeatmap.innerHTML = "";
  days.forEach((item) => {
    const cell = document.createElement("span");
    const level = item.count === 0 ? 0 : item.count === 1 ? 1 : item.count <= 3 ? 2 : item.count <= 5 ? 3 : 4;
    cell.className = `heat-cell level-${level}`;
    cell.title = `${item.date.toLocaleDateString("zh-CN")} · ${item.count} 次提问${isDemo ? "（含演示）" : ""}`;
    els.activityHeatmap.appendChild(cell);
  });

  els.heatmapMonths.innerHTML = "";
  for (let week = 0; week < 14; week += 1) {
    const labelDate = days[week * 7].date;
    const label = document.createElement("span");
    label.textContent = week === 0 || labelDate.getDate() <= 7 ? `${labelDate.getMonth() + 1}月` : "";
    els.heatmapMonths.appendChild(label);
  }

  const displayedTotal = realCount || days.reduce((sum, item) => sum + item.count, 0);
  els.activityTotal.textContent = formatInteger(displayedTotal);
  els.activityCaption.textContent = isDemo
    ? `演示活跃度 · 已叠加本机 ${realCount} 条真实对话`
    : "最近 14 周的本机知识库使用记录";
  els.dashboardQueryCount.textContent = formatInteger(realCount);
  els.dashboardQueryMeta.textContent = realCount ? "本机保存的对话记录" : "发送问题后自动记录";
}

function renderPopularWorkbooks() {
  const counts = new Map();
  state.conversations.forEach((conversation) => {
    const names = new Set(
      conversation.turns
        .flatMap((turn) => turn.artifacts || [])
        .filter((artifact) => artifact.type === "retrieval" && artifact.workbook)
        .map((artifact) => basename(artifact.workbook)),
    );
    names.forEach((name) => counts.set(name, (counts.get(name) || 0) + 1));
  });
  let items = [...counts.entries()]
    .map(([name, count]) => ({ name, count }))
    .sort((left, right) => right.count - left.count)
    .slice(0, 4);
  const isDemo = items.length < 2;
  if (isDemo) {
    items = [
      { name: "年度经营分析表1.xlsx", count: 18 },
      { name: "田径运动会积分表1.xlsx", count: 14 },
      { name: "国内超高层建筑列表.xlsx", count: 11 },
      { name: "钢材建筑容量汇总.xlsx", count: 7 },
    ];
  }
  const maxCount = Math.max(...items.map((item) => item.count), 1);
  els.popularWorkbookList.innerHTML = items
    .map(
      (item) => `<div class="popular-item">
        <strong title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</strong>
        <small>${formatInteger(item.count)} 次</small>
        <div class="popular-track"><span data-width="${Math.max(12, (item.count / maxCount) * 100)}%"></span></div>
      </div>`,
    )
    .join("");
  els.popularDataBadge.textContent = isDemo ? "演示" : "本机记录";
  els.popularDataBadge.className = `demo-badge ${isDemo ? "" : "real"}`;
  requestAnimationFrame(() => {
    els.popularWorkbookList.querySelectorAll("[data-width]").forEach((bar) => {
      bar.style.width = bar.dataset.width;
    });
  });
}

function localDateKey(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

let demoToastTimer = null;

function showDemoToast(message) {
  if (!els.demoToast) return;
  els.demoToast.textContent = message;
  els.demoToast.classList.add("visible");
  if (demoToastTimer) clearTimeout(demoToastTimer);
  demoToastTimer = setTimeout(() => els.demoToast.classList.remove("visible"), 2200);
}

async function loadKnowledgeStatus() {
  els.knowledgeSummary.textContent = "正在读取知识库状态";
  try {
    const response = await fetch(KNOWLEDGE_ENDPOINT, { cache: "no-store" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "知识库状态读取失败");
    state.knowledgeStatus = data;
    renderKnowledgeStatus(data);
    if (data.active_job) pollIngestionJob(data.active_job.job_id);
  } catch (error) {
    els.knowledgeSummary.textContent = error.message;
    els.indexBadge.textContent = "不可用";
    els.indexBadge.className = "index-badge";
  }
}

function renderKnowledgeStatus(data) {
  els.knowledgeSummary.textContent = `${data.workbook_count || 0} 个 Excel · ${
    data.chunk_count || 0
  } 个检索 Chunk`;
  els.knowledgePath.textContent = data.root || "未配置 TABREC_MIMO_ROOT";
  els.indexBadge.textContent = data.active_job
    ? "正在重建"
    : data.available
      ? "索引可用"
      : "索引缺失";
  els.indexBadge.className = `index-badge ${
    data.active_job ? "busy" : data.available ? "ready" : ""
  }`;
  els.documentCount.textContent = `${data.workbook_count || 0} 个`;
  renderDocuments(data.documents || []);
}

function renderDocuments(documents) {
  els.documentList.innerHTML = "";
  if (!documents.length) {
    els.documentList.innerHTML = '<div class="document-empty">暂无可显示的 Excel 文件</div>';
    return;
  }
  documents.slice(0, 200).forEach((item) => {
    const row = window.document.createElement("div");
    row.className = "document-row";
    row.innerHTML = `
      <div>
        <strong title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</strong>
        <small>${item.language === "english" ? "英文库" : "中文库"} · ${formatFileSize(
          item.size,
        )}</small>
      </div>
      <span class="document-state ${item.indexed ? "ready" : "pending"}">
        ${item.indexed ? "已索引" : "待索引"}
      </span>
    `;
    els.documentList.appendChild(row);
  });
}

function selectWorkbook(file) {
  const maxBytes = Number(state.knowledgeStatus?.max_upload_mb || 30) * 1024 * 1024;
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".xlsx")) {
    showIngestionError("当前仅支持 .xlsx 文件。");
    return;
  }
  if (file.size > maxBytes) {
    showIngestionError(`文件超过 ${state.knowledgeStatus?.max_upload_mb || 30} MB 限制。`);
    return;
  }
  state.selectedWorkbook = file;
  els.selectedFile.hidden = false;
  els.selectedFileName.textContent = file.name;
  els.selectedFileSize.textContent = formatFileSize(file.size);
  els.uploadWorkbook.disabled = false;
  els.ingestionJob.hidden = true;
}

function clearSelectedWorkbook() {
  state.selectedWorkbook = null;
  els.workbookInput.value = "";
  els.selectedFile.hidden = true;
  els.uploadWorkbook.disabled = true;
}

async function uploadSelectedWorkbook() {
  const file = state.selectedWorkbook;
  if (!file) return;
  els.uploadWorkbook.disabled = true;
  els.uploadWorkbook.textContent = "正在上传";
  const params = new URLSearchParams({
    filename: file.name,
    language: state.knowledgeLanguage,
    replace: String(els.replaceExisting.checked),
  });
  try {
    const response = await fetch(`${KNOWLEDGE_UPLOAD_ENDPOINT}?${params}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
      },
      body: file,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "上传失败");
    renderIngestionJob(data);
    clearSelectedWorkbook();
    pollIngestionJob(data.job_id);
  } catch (error) {
    showIngestionError(error.message);
    els.uploadWorkbook.disabled = false;
  } finally {
    els.uploadWorkbook.textContent = "上传并开始入库";
  }
}

function renderIngestionJob(job) {
  els.ingestionJob.hidden = false;
  els.ingestionJob.className = `ingestion-job ${job.status || ""}`;
  els.jobTitle.textContent = job.filename || "知识库索引重建";
  els.jobStatus.textContent = jobStatusLabel(job.status);
  els.jobMessage.textContent = job.error
    ? `${job.message}：${job.error}`
    : job.message || "正在处理";
  const metrics = job.result?.chunks
    ? ` · 复用 ${job.result.reused_chunks || 0} · 新嵌入 ${job.result.embedded_chunks || 0}`
    : "";
  els.jobMeta.textContent = `任务 ${job.job_id} · ${stageLabel(job.stage)}${metrics}`;
}

function showIngestionError(message) {
  renderIngestionJob({
    job_id: "未创建",
    status: "failed",
    stage: "failed",
    filename: state.selectedWorkbook?.name || "入库失败",
    message,
  });
}

function pollIngestionJob(jobId) {
  if (!jobId) return;
  if (state.jobPollTimer) clearTimeout(state.jobPollTimer);
  const poll = async () => {
    try {
      const response = await fetch(`${KNOWLEDGE_ENDPOINT}/jobs/${encodeURIComponent(jobId)}`, {
        cache: "no-store",
      });
      const job = await response.json();
      if (!response.ok) throw new Error(job.error || "任务状态读取失败");
      renderIngestionJob(job);
      if (["queued", "running"].includes(job.status)) {
        state.jobPollTimer = setTimeout(poll, 1500);
      } else {
        state.jobPollTimer = null;
        await loadKnowledgeStatus();
      }
    } catch (error) {
      showIngestionError(error.message);
      state.jobPollTimer = null;
    }
  };
  poll();
}

function jobStatusLabel(status) {
  return {
    queued: "等待中",
    running: "运行中",
    succeeded: "已完成",
    failed: "失败",
  }[status] || "未知";
}

function stageLabel(stage) {
  return {
    queued: "等待后台任务",
    building_index: "构建检索索引",
    activating_index: "切换新索引",
    complete: "已生效",
    failed: "已回滚",
  }[stage] || stage || "等待";
}

function formatFileSize(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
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
  showView("chat");
  state.activeConversationId = null;
  els.stream.innerHTML = "";
  els.stream.appendChild(els.empty);
  els.empty.hidden = false;
  clearArtifacts();
  renderConversationList();
  els.input.focus();
});

els.homeButton.addEventListener("click", () => showView("home"));
els.homeTopButton.addEventListener("click", () => showView("home"));
els.chatViewButton.addEventListener("click", () => showView("chat"));
els.knowledgeTopButton.addEventListener("click", () => showView("knowledge"));
els.knowledgeButton.addEventListener("click", () => showView("knowledge"));
els.homeAsk.addEventListener("click", () => els.newChat.click());
els.quickAsk.addEventListener("click", () => els.newChat.click());
els.homeIngest.addEventListener("click", () => showView("knowledge"));
els.homeBrowseKnowledge.addEventListener("click", () => showView("knowledge"));
els.quickUpload.addEventListener("click", () => showView("knowledge"));
els.loginDemo.addEventListener("click", () => showDemoToast("Demo 暂未接入组织账号登录。"));
els.supportDemo.addEventListener("click", () => showDemoToast("谢谢支持，结题以后请给小马加鸡腿。"));
els.refreshKnowledge.addEventListener("click", loadKnowledgeStatus);
els.clearInspector?.addEventListener("click", clearArtifacts);

els.engineOptions.forEach((button) => {
  const selected = button.dataset.engine === state.reactEngine;
  button.classList.toggle("active", selected);
  button.setAttribute("aria-pressed", String(selected));
  button.addEventListener("click", () => {
    if (state.isStreaming) return;
    state.reactEngine = button.dataset.engine === "legacy" ? "legacy" : "langchain";
    localStorage.setItem("tabrec_react_engine", state.reactEngine);
    els.engineOptions.forEach((item) => {
      const isSelected = item.dataset.engine === state.reactEngine;
      item.classList.toggle("active", isSelected);
      item.setAttribute("aria-pressed", String(isSelected));
    });
  });
});

els.languageOptions.forEach((button) => {
  button.addEventListener("click", () => {
    state.knowledgeLanguage = button.dataset.language;
    els.languageOptions.forEach((item) =>
      item.classList.toggle("active", item === button),
    );
  });
});

els.uploadDropzone.addEventListener("click", () => els.workbookInput.click());
els.workbookInput.addEventListener("change", () => selectWorkbook(els.workbookInput.files[0]));
els.removeSelectedFile.addEventListener("click", clearSelectedWorkbook);
els.uploadWorkbook.addEventListener("click", uploadSelectedWorkbook);

["dragenter", "dragover"].forEach((eventName) => {
  els.uploadDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.uploadDropzone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  els.uploadDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.uploadDropzone.classList.remove("dragging");
  });
});

els.uploadDropzone.addEventListener("drop", (event) => {
  selectWorkbook(event.dataTransfer.files[0]);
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
showView("home");

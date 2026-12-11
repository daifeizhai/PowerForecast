"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("csv-file");
const dropzone = byId("dropzone");
const runButton = byId("run-forecast");
const canvas = byId("curve");
const tooltip = byId("tooltip");
const context = canvas.getContext("2d");
const dialog = byId("model-dialog");
const modelSelect = byId("model-select");
const STEP = 900_000;
const HOUR = 4 * STEP;
const MAX_BYTES = 8 * 1024 * 1024;
const FOLLOW_MS = 30_000;
const SEREN_V3_VERSION = "20261124T104849Z_340fed";
const V3_DEFAULT_VERSION = "seren-v3-fitted-wave";
const DEMO_NAME = "Seren_集群IT_预测演示.csv";
const HORIZONS = {
  "15min": { label: "15 分钟", historyHours: 2 },
  "4h": { label: "4 小时", historyHours: 8 },
  "24h": { label: "24 小时", historyHours: 24 },
  "3d": { label: "3 天", historyHours: 48 },
};
const SERIES = {
  history: { label: "历史观测", color: "#56657a", dash: [] },
  final: { label: "当前预测", color: "#1c54bc", dash: [] },
  rolling: { label: "历史滚动回放", color: "#257971", dash: [5, 3] },
  issued: { label: "本次会话已出报", color: "#257971", dash: [] },
  seren_v3_reference: { label: "Seren v3 原始冻结包", color: "#775ba8", dash: [7, 3] },
  shape_wave: { label: "短波预测包", color: "#ad3460", dash: [7, 3, 1, 3] },
  chronos2: { label: "Chronos‑2", color: "#167468", dash: [6, 3] },
  tirex2: { label: "TiRex‑2", color: "#a15119", dash: [2, 4] },
  hdsf_local: { label: "本地 LightGBM", color: "#7a4892", dash: [9, 3, 2, 3] },
  timesfm: { label: "TimesFM", color: "#99405d", dash: [5, 3] },
  persistence: { label: "最近功率基线", color: "#667185", dash: [2, 4] },
  seasonal: { label: "日周期基线", color: "#9a5916", dash: [2, 4] },
};
const FORECAST_CONNECTOR = { color: "#69798e", dash: [3, 3] };
const DATASETS = {
  nlr_facility_wavefit_20261201: "NLR ESIF · 设施分项汇总功率（多尺度模型）",
  seren_it_hybrid: "Seren 上版混合包",
  seren_it_v3_unified: "Seren 统一轨迹基准",
  seren_it_short_wave: "Seren 集群 IT · 4h / 24h 波形加强（试验）",
  nlr_facility_multiscale: "NLR ESIF · 设施总功率 A_d（24h/3d 波形）",
  nlr_facility_short_wave: "NLR ESIF · 设施总功率 A_d（4h 波形增强）",
  seren_gpu_power_multiscale: "Seren GPU · GPU 功率 A_d（4h/24h/3d 波形）",
  seren_gpu_power_short_wave: "Seren GPU · GPU 功率 A_d（4h 波形增强）",
  nlr_it_multiscale: "NLR IT · 多尺度曲线（试验）",
  nlr_esif_facility_power_kw: "NLR 分项汇总功率",
  nlr_esif_it_power_kw: "NLR IT 功率",
  seren_cluster_it: "Seren 集群 IT 功率",
  seren_standard_v1: "Seren 集群 IT 功率",
  seren_gpu_functional_4h: "Seren GPU · 4 小时函数回归（试验）",
  powerforecast_example: "示例 · 功率基线",
};
const theme = getComputedStyle(document.documentElement);
const colors = Object.fromEntries(["grid", "axis", "origin"].map((key) => [key, theme.getPropertyValue("--" + key).trim()]));
const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
const time = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const fullTime = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const state = {
  file: null, summary: null, model: null, models: [], result: null, busy: false, checking: false,
  loadingModel: false, horizon: "24h", scale: "auto", focusForecast: false, selected: new Set(["history", "final"]), activeTime: null,
  follow: null, issued: new Map(), demoAvailable: false,
};
let chart = null;

const kw = (value) => number.format(value) + " kW";
const dateText = (value, full = false) => (full ? fullTime : time).format(new Date(value));
const selectedForecast = () => state.result?.forecasts[state.horizon];
const displayForecast = selectedForecast;

function feedback(text, tone = "normal", id = "feedback") {
  const element = byId(id);
  element.textContent = text;
  element.dataset.tone = tone;
  element.hidden = !text;
}

async function request(path, file) {
  const options = file ? { method: "POST", headers: { "Content-Type": "text/csv" }, body: file } : undefined;
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("无法连接本地预测服务。确认服务已启动后，刷新网页重试。");
  }
  const result = await response.json().catch(() => null);
  if (response.status >= 500) throw new Error("预测服务处理失败，请查看本地服务日志后重试。");
  if (!response.ok || !result) throw new Error(result?.detail || "服务响应异常，请刷新网页后重试。");
  return result;
}

function modelName(model) {
  if (model.model_version === V3_DEFAULT_VERSION) return "V3";
  if (model.model_version === SEREN_V3_VERSION) return "Seren v3 原始冻结包";
  return DATASETS[model.dataset_id] || model.dataset_id || model.model_version;
}

function setModel(model) {
  state.model = model;
  SERIES.final.label = modelName(model);
  state.result = null;
  state.activeTime = null;
  const supported = model.horizons.filter((name) => name in HORIZONS);
  if (!supported.includes(state.horizon)) state.horizon = supported[0];
  byId("current-model").textContent = modelName(model);
  byId("current-model").title = "模型版本 " + model.model_version;
}

function showModelDetail() {
  const model = state.models.find((item) => item.id === modelSelect.value);
  byId("package-detail").textContent = model
    ? "版本 " + model.model_version + (model.available ? " · " + model.horizons.map((id) => HORIZONS[id]?.label || id).join(" / ")
      : " · 安装原冻结包后重启服务，或选择其他本机模型") : "";
  byId("apply-model").disabled = !model?.available || state.loadingModel;
}

async function refreshModels() {
  const list = await request("/v1/models");
  state.models = list.models;
  state.demoAvailable = list.seren_demo_available === true;
  byId("sample-use").textContent = state.demoAvailable ? "载入 Seren 实测样例" : "使用合成样例";
  byId("sample-download").textContent = state.demoAvailable ? "下载实测 CSV" : "下载合成样例";
  modelSelect.replaceChildren(...list.models.map((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = modelName(model) + (model.id === list.default_id ? "" : " · " + model.model_version);
    return option;
  }));
  modelSelect.value = state.model?.id || list.default_id;
  if (!modelSelect.value) modelSelect.value = list.default_id;
  showModelDetail();
  return list;
}

async function connect() {
  try {
    const list = await refreshModels();
    const model = list.models.find((item) => item.id === list.default_id);
    setModel(model);
    if (!model.available) feedback("默认模型包未安装。可在「更换模型」中选择已安装的模型。", "warning");
  } catch {
    byId("current-model").textContent = "模型服务未连接";
    feedback("请启动本地预测服务，再刷新网页。", "error");
  }
  render();
}

async function selectFile(file, follow = null) {
  if (state.busy || state.checking || !file) return false;
  if (!follow) {
    stopFollow();
    state.file = null;
    state.summary = null;
    state.result = null;
    state.activeTime = null;
    state.issued.clear();
    byId("file-name").textContent = "选择或拖入 CSV";
    byId("file-hint").textContent = "建议提供连续 7 天的 15 分钟数据";
  }
  if (!/\.csv$/i.test(file.name) || !file.size || file.size > MAX_BYTES) {
    feedback("请上传非空的 CSV，文件大小不得超过 8 MiB。", "error");
    render();
    return false;
  }
  state.checking = true;
  feedback("正在检查历史数据…");
  render();
  try {
    const summary = await request("/v1/analyze-csv", file);
    if (follow && state.follow !== follow) return false;
    state.file = file;
    state.summary = summary;
    byId("file-name").textContent = file.name;
    byId("file-hint").textContent = number.format(summary.uploaded_rows) + " 行";
    feedback(summary.invalid_values ? number.format(summary.invalid_values) + " 条无效功率已按缺测处理。" : "数据检查通过。",
      summary.invalid_values ? "warning" : "normal");
    return true;
  } catch (error) {
    if (!follow || state.follow === follow) feedback(error.message, "error");
    return false;
  } finally {
    state.checking = false;
    render();
  }
}

function stopFollow() {
  if (state.follow) clearInterval(state.follow.timer);
  state.follow = null;
  byId("follow-status").textContent = typeof window.showOpenFilePicker === "function"
    ? "用实时更新的 CSV 连续出报，需要保持页面打开。"
    : "此浏览器可通过重新上传更新预测。";
}

async function followFile() {
  if (state.follow) {
    stopFollow();
    render();
    return;
  }
  try {
    const [handle] = await window.showOpenFilePicker({
      types: [{ description: "功率 CSV", accept: { "text/csv": [".csv"] } }],
      multiple: false,
    });
    if (!handle) return;
    const follow = { handle, timer: null, pending: false, fileKey: null, lastRun: null };
    state.follow = follow;
    state.file = null;
    state.summary = null;
    state.issued.clear();
    state.result = null;
    follow.timer = setInterval(() => pollFile(follow), FOLLOW_MS);
    render();
    await pollFile(follow);
  } catch (error) {
    if (error.name !== "AbortError") feedback("无法跟踪此文件，请重新选择或手动上传。", "error");
  }
}

async function pollFile(follow) {
  if (state.follow !== follow || follow.pending || state.busy || state.checking || state.loadingModel
      || !state.model?.available) return;
  follow.pending = true;
  try {
    const file = await follow.handle.getFile();
    if (state.follow !== follow) return;
    const fileKey = file.lastModified + ":" + file.size;
    if (follow.fileKey !== fileKey) {
      if (!await selectFile(file, follow)) return;
      follow.fileKey = fileKey;
    }
    const key = fileKey + ":" + Math.floor(Date.now() / STEP);
    if (follow.lastRun !== key && state.follow === follow) {
      follow.lastRun = key;
      await runForecast(true);
    }
  } catch {
    if (state.follow === follow) {
      stopFollow();
      feedback("无法读取跟踪文件。请重新选择 CSV。", "error");
      render();
    }
  } finally {
    follow.pending = false;
  }
}

function sampleFile() {
  const rows = ["timestamp,total_power_kw,gpu_utilization,cpu_utilization,memory_utilization"];
  const start = Date.UTC(2024, 0, 1);
  for (let slot = 0; slot < 7 * 96; slot += 1) {
    const phase = slot % 96 / 96 * 2 * Math.PI;
    const busy = (1 - Math.cos(phase)) / 2;
    const variation = Math.sin(slot / 13) * 7 + Math.sin(slot / 3.9) * 3;
    rows.push([new Date(start + slot * STEP).toISOString(), (481 + 78 * busy + 13 * Math.sin(phase * 2) + variation).toFixed(2),
      (35 + 44 * busy).toFixed(1), (28 + 31 * busy).toFixed(1), (52 + 8 * busy).toFixed(1)].join(","));
  }
  return new File([rows.join("\r\n") + "\r\n"], "合成样例.csv", { type: "text/csv" });
}

async function runForecast(automatic = false) {
  if (!state.summary || !state.model?.available || state.busy || state.checking || state.loadingModel) return;
  state.busy = true;
  state.activeTime = null;
  if (!automatic) feedback("正在生成预测…");
  render();
  const live = Boolean(state.follow);
  try {
    const query = new URLSearchParams({ components: "1", rolling: "1", model: state.model.id });
    if (live) query.set("live", "1");
    const lastObserved = state.result?.rolling?.latest_observed_at;
    if (live && automatic && lastObserved) query.set("after_observed", lastObserved);
    const result = await request("/v1/forecast-csv?" + query, state.file);
    if (result.unchanged) {
      feedback("等待新实测。");
      return;
    }
    state.result = result;
    const point = result.forecasts["15min"]?.points[0];
    if (live && point && !state.issued.has(point.interval_start)) {
      state.issued.set(point.interval_start, point);
      if (state.issued.size > 672) state.issued.delete(state.issued.keys().next().value);
    }
    if (!selectedForecast()) state.horizon = Object.keys(result.forecasts)[0];
    describeForecast();
  } catch (error) {
    feedback(error.message, "error");
  } finally {
    state.busy = false;
    render();
  }
}

function describeForecast() {
  const forecast = displayForecast();
  if (!forecast) return;
  const coverage = number.format(100 * forecast.history_valid_fraction) + "%";
  if (forecast.method === "latest_observation") {
    feedback("15 分钟滚动预测采用最近有效功率。");
  } else if (forecast.fallback) {
    feedback("历史覆盖率 " + coverage + "，暂用最近有效功率作为预测。补齐近期数据后重试。", "warning");
  } else {
    feedback("预测已生成。近期历史覆盖率 " + coverage + "。");
  }
}

function renderSummary() {
  const summary = state.summary;
  byId("history-summary").hidden = !summary;
  byId("history-empty").hidden = Boolean(summary);
  if (!summary) return;
  byId("history-period").textContent = dateText(summary.start, true) + " 至 " + dateText(summary.end) + " · 北京时间";
  byId("hist-peak").textContent = kw(summary.peak_kw);
  byId("hist-peak-at").textContent = dateText(summary.peak_at);
  byId("hist-min").textContent = kw(summary.min_kw);
  byId("hist-mean").textContent = kw(summary.mean_kw);
  byId("hist-range").textContent = kw(summary.range_kw);
  byId("hist-coverage").textContent = number.format(summary.coverage * 100) + "%";
  byId("hist-count").textContent = number.format(summary.valid_points) + " 有效点 · " + number.format(summary.missing_points) + " 缺测点";
}

function renderMembers(forecast) {
  const container = byId("member-controls");
  const ids = (state.model?.members || []).filter((id) => Object.hasOwn(SERIES, id));
  byId("method-toolbar").hidden = ids.length === 0;
  const signature = ids.join(",");
  if (container.dataset.members !== signature) {
    container.dataset.members = signature;
    container.replaceChildren(...ids.map((id) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.dataset.series = id;
      const swatch = document.createElement("span");
      swatch.className = "series-line";
      swatch.style.color = SERIES[id].color;
      swatch.style.borderTopStyle = id === "tirex2" ? "dotted" : "dashed";
      label.append(input, swatch, SERIES[id].label);
      return label;
    }));
  }
  for (const input of container.querySelectorAll("input")) {
    const id = input.dataset.series;
    input.checked = state.selected.has(id);
    input.disabled = !forecast || !Object.hasOwn(forecast.components || {}, id);
    input.closest("label").title = !forecast ? "生成预测后可叠加" : input.disabled ? "此时距没有该方法的结果" : "";
  }
}

function forecastSeries() {
  const forecast = displayForecast();
  if (!forecast) return [];
  const values = { final: forecast.points.map((point) => point.total_power_kw), ...forecast.components };
  return Object.entries(values).filter(([id]) => state.selected.has(id) && Object.hasOwn(SERIES, id));
}

function renderForecastSummary() {
  const body = byId("comparison-body");
  body.replaceChildren();
  const forecast = displayForecast();
  const series = forecastSeries();
  if (!series.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 4;
    cell.className = "muted";
    cell.textContent = forecast ? "勾选一条预测曲线即可查看统计。" : "生成预测后查看当前跨度的统计。";
    return;
  }
  for (const [id, values] of series) {
    const peak = Math.max(...values);
    const mean = values.reduce((sum, value) => sum + value / values.length, 0);
    const row = body.insertRow();
    for (const value of [SERIES[id].label, kw(mean), kw(peak), dateText(forecast.points[values.indexOf(peak)].interval_start)]) {
      row.insertCell().textContent = value;
    }
  }
}

function render() {
  const forecast = displayForecast();
  runButton.disabled = !state.summary || !state.model?.available || state.busy || state.checking || state.loadingModel;
  runButton.textContent = state.busy ? "正在生成…" : "生成滚动预测";
  fileInput.disabled = dropzone.disabled = byId("sample-use").disabled = state.busy || state.checking;
  byId("choose-model").disabled = !state.model || state.busy || state.checking;
  const followButton = byId("follow-file");
  followButton.disabled = !state.follow && (typeof window.showOpenFilePicker !== "function"
    || !state.model?.available || state.busy || state.checking || state.loadingModel);
  followButton.textContent = state.follow ? "停止跟踪" : "跟踪本地 CSV";
  if (state.follow) byId("follow-status").textContent = "自动检查文件，收到新实测后更新预测。";
  byId("issued-option").hidden = !state.issued.size;
  byId("forecast-focus").disabled = !forecast;
  const primaryLabel = state.model ? modelName(state.model) : "当前预测";
  byId("final-label").textContent = forecast?.method === "latest_observation" ? primaryLabel + " · 最近功率" : primaryLabel;
  byId("chart-note").textContent = state.horizon === "15min"
    ? "未来 15 分钟仅预测一个区间。竖线标记起报时刻。"
    : state.model?.model_version === V3_DEFAULT_VERSION
      ? "V3 的各时距共享同一条实测拟合轨迹。圆点标记预测峰值，可勾选其他方法对照。"
      : "实线为所选模型的未来预测，圆点标记峰值。勾选方法名称可叠加对照。";
  byId("download-result").disabled = !forecast;
  byId("export-note").hidden = !forecast;
  canvas.tabIndex = forecast ? 0 : -1;
  for (const button of byId("horizons").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.horizon === state.horizon));
    button.disabled = !state.model?.horizons.includes(button.dataset.horizon);
  }
  byId("chart-meta").textContent = forecast
    ? (state.result.rolling?.mode === "live" ? "实时起报 " : "文件起报 ")
      + dateText(state.result.issued_at, true) + " · " + forecast.points.length + " 个预测点 · 北京时间"
    : "15 分钟区间平均功率 · 北京时间";
  renderSummary();
  renderMembers(forecast);
  renderForecastSummary();
  drawChart();
}

function axisRange(values) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, Math.abs(max) * 0.025, 1);
  const lo = state.scale === "zero" ? 0 : Math.max(0, min - span * .12);
  const hi = max + span * .12;
  const rawStep = Math.max((hi - lo) / 5, .01);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const step = [1, 2, 2.5, 5, 10].find((factor) => factor >= rawStep / magnitude) * magnitude;
  return { lo: Math.floor(lo / step) * step, hi: Math.ceil(hi / step) * step, step };
}

function drawLines(points, x, y, style) {
  context.beginPath();
  context.strokeStyle = style.color;
  context.lineWidth = style === SERIES.final ? 1.8 : 1.2;
  context.setLineDash(style.dash);
  let connected = false;
  for (const point of points) {
    if (point.value === null) connected = false;
    else if (connected) context.lineTo(x(point.time), y(point.value));
    else {
      context.moveTo(x(point.time), y(point.value));
      connected = true;
    }
  }
  context.stroke();
  context.setLineDash([]);
  points.forEach((point, index) => {
    if (point.value === null || (points[index - 1]?.value != null || points[index + 1]?.value != null)) return;
    context.beginPath();
    context.fillStyle = style.color;
    context.arc(x(point.time), y(point.value), 3, 0, Math.PI * 2);
    context.fill();
  });
}

function strokeRule(x1, y1, x2, y2, color) {
  context.beginPath();
  context.strokeStyle = color;
  context.lineWidth = 1;
  context.moveTo(x1, y1);
  context.lineTo(x2, y2);
  context.stroke();
}

function drawChart() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!context || width < 140 || height < 100) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.font = "12px Segoe UI, Microsoft YaHei UI, sans-serif";
  const left = width < 430 ? 52 : 62;
  const right = width - 12;
  const top = 28;
  const bottom = height - 32;
  const forecast = displayForecast();
  const empty = byId("empty-state");
  chart = null;
  tooltip.hidden = true;
  const origin = forecast ? Date.parse(state.result.issued_at) : 0;
  const start = state.focusForecast ? origin : origin - HORIZONS[state.horizon].historyHours * HOUR;
  const end = forecast ? Date.parse(forecast.points.at(-1).interval_end) : 0;
  const series = forecastSeries().map(([id, values]) => ({
    id, points: forecast.points.map((point, index) => ({ time: Date.parse(point.interval_start), value: values[index] })),
  }));
  if (forecast && state.selected.has("history")) {
    series.unshift({ id: "history", points: state.result.history.map((point) => ({
      time: Date.parse(point.interval_start), value: point.total_power_kw,
    })).filter((point) => point.time >= start) });
  }
  if (forecast) {
    if (state.selected.has("rolling")) {
      series.push({ id: "rolling", points: (state.result.rolling?.history ?? []).map((point) => ({
        time: Date.parse(point.interval_start), value: point.total_power_kw,
      })).filter((point) => point.time >= start) });
    }
    if (state.selected.has("issued")) {
      const issued = [...state.issued.values()].map((point) => ({
        time: Date.parse(point.interval_start), value: point.total_power_kw,
      })).filter((point) => start <= point.time && point.time < origin).sort((a, b) => a.time - b.time);
      const segmented = issued.flatMap((point, index) => index > 0 && point.time - issued[index - 1].time > STEP
        ? [{ time: point.time - STEP, value: null }, point] : [point]);
      series.push({ id: "issued", points: segmented });
    }
  }
  const visible = series.flatMap((item) => item.points.filter((point) => point.value !== null));
  empty.hidden = visible.length > 0;
  empty.querySelector("strong").textContent = forecast ? "未选择可显示的曲线" : "等待生成预测";
  empty.querySelector("span").textContent = forecast ? "勾选上方任意可用曲线。" : "选择 CSV 或载入样例，再点「生成滚动预测」。";
  if (!visible.length) {
    for (let i = 0; i <= 5; i += 1) {
      const row = top + (bottom - top) * i / 5;
      strokeRule(left, row, right, row, colors.grid);
    }
    return;
  }

  const range = axisRange(visible.map((point) => point.value));
  const x = (value) => left + (value - start) / (end - start) * (right - left);
  const y = (value) => bottom - (value - range.lo) / (range.hi - range.lo) * (bottom - top);
  context.fillStyle = "#f0f5fc";
  context.fillRect(x(origin), top, right - x(origin), bottom - top);
  context.fillStyle = colors.axis;
  context.textAlign = "left";
  context.fillText("kW", 4, 15);
  context.textBaseline = "middle";
  context.textAlign = "right";
  for (let tick = 0; tick <= Math.round((range.hi - range.lo) / range.step); tick += 1) {
    const value = range.lo + tick * range.step;
    strokeRule(left, y(value), right, y(value), colors.grid);
    context.fillText(number.format(value), left - 7, y(value));
  }
  const ticks = width < 425 ? 3 : width < 600 ? 4 : 6;
  for (let i = 0; i < ticks; i += 1) {
    const stamp = Math.round((start + (end - start) * i / (ticks - 1)) / STEP) * STEP;
    context.textAlign = i === 0 ? "left" : i === ticks - 1 ? "right" : "center";
    context.fillText(dateText(stamp), x(stamp), bottom + 17);
  }
  context.setLineDash([4, 4]);
  strokeRule(x(origin), top, x(origin), bottom, colors.origin);
  context.setLineDash([]);
  context.textAlign = x(origin) > right - 35 ? "right" : "left";
  context.fillText("起报", x(origin) + (context.textAlign === "right" ? -5 : 5), top - 9);
  context.lineJoin = "round";
  context.lineCap = "round";
  const lastHistoryPoint = series[0]?.id === "history"
    ? series[0].points.findLast((point) => point.value !== null)
    : undefined;
  for (const item of series) {
    if (item.id === "final" && lastHistoryPoint) {
      drawLines([lastHistoryPoint, item.points[0]], x, y, FORECAST_CONNECTOR);
    }
    drawLines(item.points, x, y, SERIES[item.id]);
    if ((item.id === "final" && item.points.length) || (item.id !== "history" && item.points.length === 1)) {
      const peak = item.points.reduce((best, point) => point.value > best.value ? point : best);
      context.beginPath();
      context.fillStyle = SERIES[item.id].color;
      context.arc(x(peak.time), y(peak.value), 4.1, 0, Math.PI * 2);
      context.fill();
      context.strokeStyle = "#fff";
      context.lineWidth = 1.4;
      context.stroke();
    }
  }

  const readings = new Map();
  for (const item of series) {
    for (const point of item.points) {
      if (point.value === null) continue;
      if (!readings.has(point.time)) readings.set(point.time, []);
      readings.get(point.time).push({ label: SERIES[item.id].label, value: point.value });
    }
  }
  chart = { x, times: [...readings.keys()].sort((a, b) => a - b) };
  const values = readings.get(state.activeTime);
  if (values) {
    const column = x(state.activeTime);
    strokeRule(column, top, column, bottom, colors.origin);
    tooltip.textContent = [dateText(state.activeTime), ...values.map((value) => value.label + "  " + kw(value.value))].join("\n");
    tooltip.hidden = false;
    tooltip.style.left = Math.max(4, Math.min(column + 10, width - tooltip.offsetWidth - 5)) + "px";
    tooltip.style.top = top + 8 + "px";
  }
}

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvCell(value) {
  const string = String(value);
  return /[",\r\n]/.test(string) ? '"' + string.replaceAll('"', '""') + '"' : string;
}

function downloadForecast() {
  const forecast = displayForecast();
  if (!forecast) return;
  const extra = forecastSeries().filter(([id]) => id !== "final");
  const rows = [["issued_at", "horizon", "lead", "interval_start", "interval_end", "total_power_kw", "model_version", "fallback", "forecast_method",
    ...extra.map(([id]) => id + "_kw")]];
  forecast.points.forEach((point, index) => {
    rows.push([state.result.issued_at, state.horizon, point.lead, point.interval_start, point.interval_end, point.total_power_kw,
      state.result.model_version, forecast.fallback || "", forecast.method || "frozen_model",
      ...extra.map(([, values]) => values[index])]);
  });
  const csv = rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  download(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }), state.file.name.replace(/\.csv$/i, "") + "_预测_" + state.horizon + ".csv");
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  selectFile(fileInput.files[0]);
  fileInput.value = "";
});
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!state.busy) dropzone.classList.add("drag-over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("drag-over");
  selectFile(event.dataTransfer.files[0]);
});
async function useSample(save = false) {
  if (state.busy || state.checking) return;
  try {
    let file;
    if (state.demoAvailable) {
      const response = await fetch("/assets/seren-demo.csv");
      if (!response.ok) throw new Error("Seren 实测样例不可用，请刷新模型列表后重试。");
      file = new File([await response.blob()], DEMO_NAME, { type: "text/csv" });
    } else {
      file = sampleFile();
    }
    if (save) download(file, file.name);
    else await selectFile(file);
  } catch (error) {
    feedback(error.message, "error");
  }
}

byId("sample-use").addEventListener("click", () => useSample());
byId("sample-download").addEventListener("click", () => useSample(true));
runButton.addEventListener("click", () => runForecast());
byId("follow-file").addEventListener("click", followFile);
stopFollow();
byId("download-result").addEventListener("click", downloadForecast);
byId("horizons").addEventListener("click", (event) => {
  if (!event.target.dataset.horizon) return;
  state.horizon = event.target.dataset.horizon;
  state.activeTime = null;
  describeForecast();
  render();
});
function toggleSeries(event) {
  const { series } = event.target.dataset;
  if (!series) return;
  if (event.target.checked) state.selected.add(series);
  else state.selected.delete(series);
  state.activeTime = null;
  render();
}
byId("series-controls").addEventListener("change", toggleSeries);
byId("member-controls").addEventListener("change", toggleSeries);
byId("forecast-focus").addEventListener("change", (event) => {
  state.focusForecast = event.target.checked;
  state.activeTime = null;
  drawChart();
});
byId("axis-scale").addEventListener("change", (event) => {
  state.scale = event.target.value;
  drawChart();
});

byId("choose-model").addEventListener("click", () => {
  feedback("", "normal", "model-message");
  modelSelect.value = state.model.id;
  showModelDetail();
  dialog.showModal();
});
modelSelect.addEventListener("change", showModelDetail);
byId("refresh-models").addEventListener("click", async () => {
  try {
    await refreshModels();
    feedback("本机模型列表已更新。", "normal", "model-message");
  } catch (error) {
    feedback(error.message, "error", "model-message");
  }
});
byId("apply-model").addEventListener("click", async () => {
  const id = modelSelect.value;
  if (state.loadingModel) return;
  if (id === state.model.id) {
    dialog.close();
    return;
  }
  state.loadingModel = true;
  showModelDetail();
  feedback("正在校验模型包…", "normal", "model-message");
  try {
    const model = await request("/v1/model?model=" + encodeURIComponent(id));
    setModel(model);
    dialog.close();
    if (state.follow) state.follow.lastRun = null;
    feedback(state.summary ? "已切换模型。点「生成滚动预测」更新曲线。" : "");
  } catch (error) {
    feedback(error.message, "error", "model-message");
  } finally {
    state.loadingModel = false;
    showModelDetail();
    render();
  }
});

canvas.addEventListener("pointermove", (event) => {
  if (!chart) return;
  const offset = event.clientX - canvas.getBoundingClientRect().left;
  const nearest = chart.times.reduce((best, value) => Math.abs(chart.x(value) - offset) < Math.abs(chart.x(best) - offset) ? value : best);
  if (nearest !== state.activeTime) {
    state.activeTime = nearest;
    drawChart();
  }
});
function clearTooltip() {
  state.activeTime = null;
  drawChart();
}
canvas.addEventListener("pointerleave", clearTooltip);
canvas.addEventListener("blur", clearTooltip);
canvas.addEventListener("keydown", (event) => {
  if (!chart || !["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(event.key)) return;
  event.preventDefault();
  if (event.key === "Escape") return clearTooltip();
  let index = chart.times.indexOf(state.activeTime);
  if (event.key === "Home") index = 0;
  else if (event.key === "End") index = chart.times.length - 1;
  else index = Math.min(chart.times.length - 1, Math.max(0, index + (event.key === "ArrowRight" ? 1 : -1)));
  state.activeTime = chart.times[index];
  drawChart();
  byId("point-description").textContent = tooltip.textContent;
});
new ResizeObserver(drawChart).observe(byId("plot"));
render();
connect();

"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("csv-file");
const dropzone = byId("dropzone");
const runButton = byId("run-forecast");
const resultButton = byId("download-result");
const canvas = byId("curve");
const plot = byId("plot");
const tooltip = byId("tooltip");
const context = canvas.getContext("2d");
const bridgeLegend = byId("bridge-legend");
const theme = getComputedStyle(document.documentElement);
const chartColor = Object.fromEntries(
  ["grid", "axis", "origin", "history", "forecast", "bridge", "bright"].map((name) => [
    name, theme.getPropertyValue("--" + name).trim(),
  ])
);
const MAX_FILE_BYTES = 8 * 1024 * 1024;
const STEP_MS = 15 * 60 * 1000;
const HOUR_MS = 4 * STEP_MS;
const HORIZONS = {
  "15min": { label: "15 分钟", historyHours: 3 },
  "4h": { label: "4 小时", historyHours: 8 },
  "24h": { label: "24 小时", historyHours: 24 },
  "3d": { label: "3 天", historyHours: 72 },
};

const timeFormat = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const hourFormat = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const powerFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
const axisFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
const state = { file: null, horizon: "24h", scale: "auto", result: null, busy: false, activePoint: -1 };
let chart = null;

function setConnection(status, modelVersion) {
  const connection = byId("connection");
  connection.dataset.status = status;
  connection.lastChild.textContent = status === "ready" ? " 模型已连接" : " 模型服务未连接";
  if (modelVersion) byId("model-version").textContent = "模型版本 · " + modelVersion;
}

async function checkConnection() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Service unavailable");
    const health = await response.json();
    setConnection("ready", health.model_version);
  } catch {
    setConnection("error");
  }
}

function feedback(text, tone = "normal") {
  const element = byId("feedback");
  element.hidden = !text;
  element.dataset.tone = tone;
  element.textContent = text;
}

function selectFile(file) {
  if (state.busy || !file) return;
  state.result = null;
  state.file = null;
  state.activePoint = -1;
  if (!/\.csv$/i.test(file.name) || !file.size || file.size > MAX_FILE_BYTES) {
    dropzone.dataset.selected = "false";
    byId("file-name").textContent = "选择或拖入 CSV";
    byId("file-hint").textContent = "UTF-8 · 最多 10,000 行 · 8 MiB";
    feedback("请选择非空 CSV，文件大小须在 8 MiB 以内。", "error");
  } else {
    state.file = file;
    dropzone.dataset.selected = "true";
    byId("file-name").textContent = file.name;
    byId("file-hint").textContent = (file.size / 1024).toFixed(1) + " KiB · 点击可更换";
    feedback("");
  }
  render();
}

function sampleFile() {
  const rows = ["timestamp,total_power_kw,gpu_utilization,cpu_utilization,memory_utilization"];
  const start = Date.UTC(2024, 0, 1);
  for (let slot = 0; slot < 7 * 96; slot += 1) {
    const phase = (slot % 96) / 96 * 2 * Math.PI;
    const busy = (1 - Math.cos(phase)) / 2;
    const variation = Math.sin(slot / 13) * 7 + Math.sin(slot / 3.9) * 3;
    const power = 481 + 78 * busy + 13 * Math.sin(phase * 2) + variation;
    const timestamp = new Date(start + slot * STEP_MS).toISOString().replace(".000Z", "Z");
    rows.push([timestamp, power.toFixed(2), (35 + 44 * busy).toFixed(1),
      (28 + 31 * busy).toFixed(1), (52 + 8 * busy).toFixed(1)].join(","));
  }
  return new File(["\ufeff", rows.join("\r\n") + "\r\n"], "合成样例.csv", { type: "text/csv;charset=utf-8" });
}

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function selectedForecast() {
  return state.result?.forecasts[state.horizon];
}

function csvCell(value) {
  const text = String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

function downloadForecast() {
  const forecast = selectedForecast();
  if (!forecast) return;
  const result = state.result;
  const rows = ["issued_at,horizon,lead,interval_start,interval_end,total_power_kw,model_version,fallback"];
  for (const point of forecast.points) {
    rows.push([result.issued_at, state.horizon, point.lead, point.interval_start,
      point.interval_end, point.total_power_kw, result.model_version, forecast.fallback ?? ""].map(csvCell).join(","));
  }
  const basename = state.file.name.replace(/\.csv$/i, "");
  download(new Blob(["\ufeff", rows.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }),
    basename + "_预测_" + state.horizon + ".csv");
}

async function runForecast() {
  if (!state.file || state.busy) return;
  state.busy = true;
  state.result = null;
  state.activePoint = -1;
  feedback("正在校验可用历史并生成预测…");
  render();
  try {
    const response = await fetch("/v1/forecast-csv", {
      method: "POST", headers: { "Content-Type": "text/csv" }, body: state.file,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "文件处理失败。");
    state.result = result;
    if (!selectedForecast()) state.horizon = Object.keys(result.forecasts)[0];
    setConnection("ready", result.model_version);
    describeResult();
  } catch (error) {
    feedback(error instanceof TypeError ? "无法连接预测服务，请检查服务是否已启动。" : error.message, "error");
  } finally {
    state.busy = false;
    render();
  }
}

function describeResult() {
  const forecast = selectedForecast();
  if (!forecast) return;
  const coverage = powerFormat.format(100 * forecast.history_valid_fraction) + "%";
  if (forecast.fallback) {
    feedback("历史覆盖率 " + coverage + "，当前曲线为最近观测值回退。", "warning");
  } else {
    feedback("已读取 " + new Intl.NumberFormat("zh-CN").format(state.result.uploaded_rows)
      + " 行，起报时可用的功率历史覆盖率为 " + coverage + "。");
  }
}

function render() {
  const forecast = selectedForecast();
  runButton.disabled = !state.file || state.busy;
  runButton.textContent = state.busy ? "正在生成…" : "生成预测";
  fileInput.disabled = dropzone.disabled = byId("sample-use").disabled = state.busy;
  resultButton.disabled = !forecast;
  byId("empty-state").hidden = Boolean(forecast);
  canvas.dataset.ready = String(Boolean(forecast));
  canvas.tabIndex = forecast ? 0 : -1;
  for (const button of byId("horizons").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.horizon === state.horizon));
    button.disabled = Boolean(state.result && !state.result.forecasts[button.dataset.horizon]);
  }
  for (const button of byId("scales").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.scale === state.scale));
  }
  byId("issued-at").textContent = forecast ? timeFormat.format(new Date(state.result.issued_at)) : "—";
  byId("point-count").textContent = forecast ? String(forecast.points.length) : "—";
  byId("mean-power").textContent = "—";
  byId("peak-power").textContent = "—";
  if (forecast) {
    const powers = forecast.points.map((point) => point.total_power_kw);
    byId("mean-power").textContent = powerFormat.format(powers.reduce((sum, power) => sum + power, 0) / powers.length) + " kW";
    byId("peak-power").textContent = powerFormat.format(Math.max(...powers)) + " kW";
  }
  drawChart();
}

function axisRange(values) {
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const center = (minimum + maximum) / 2;
  const span = Math.max(maximum - minimum, Math.abs(center) * 0.12, 1);
  const zero = state.scale === "zero";
  const lower = zero ? 0 : Math.max(0, center - span * 0.65);
  const upper = zero ? Math.max(1, maximum * 1.1) : center + span * 0.65;
  const roughStep = (upper - lower) / 5;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = [1, 2, 2.5, 5, 10].find((factor) => factor >= roughStep / magnitude) * magnitude;
  return { min: Math.floor(lower / step) * step, max: Math.ceil(upper / step) * step, step };
}

function viewPoint(point, series) {
  return { time: Date.parse(point.interval_start), value: point.total_power_kw, series };
}

function trace(points, x, y) {
  let connected = false;
  for (const point of points) {
    if (point.value === null) {
      connected = false;
    } else if (connected) {
      context.lineTo(x(point.time), y(point.value));
    } else {
      context.moveTo(x(point.time), y(point.value));
      connected = true;
    }
  }
}

function dot(x, y, color, radius) {
  context.beginPath();
  context.arc(x, y, radius, 0, Math.PI * 2);
  context.fillStyle = color;
  context.fill();
}

function drawChart() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height || !context) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.font = "13px Segoe UI, Microsoft YaHei UI, sans-serif";
  const left = width < 480 ? 53 : 65;
  const right = width - 16;
  const top = 33;
  const bottom = height - 36;
  const forecast = selectedForecast();
  tooltip.hidden = true;
  chart = null;
  if (!forecast) {
    bridgeLegend.hidden = true;
    context.strokeStyle = chartColor.grid;
    for (let i = 0; i <= 5; i += 1) {
      const row = top + (bottom - top) * i / 5;
      context.beginPath();
      context.moveTo(left, row);
      context.lineTo(right, row);
      context.stroke();
    }
    byId("chart-note").textContent = "横轴为区间起点，纵轴为功率（kW）。";
    return;
  }

  const origin = Date.parse(state.result.issued_at);
  const hours = HORIZONS[state.horizon].historyHours;
  const start = origin - hours * HOUR_MS;
  const end = Date.parse(forecast.points.at(-1).interval_end);
  const history = state.result.history.map((point) => viewPoint(point, "历史观测")).filter((point) => point.time >= start);
  const future = forecast.points.map((point) => viewPoint(point, "未来预测"));
  const lastObserved = history.findLast((point) => point.value !== null);
  const firstForecast = future[0];
  bridgeLegend.hidden = !lastObserved;
  const points = [...history, ...future].filter((point) => point.value !== null);
  const range = axisRange(points.map((point) => point.value));
  const x = (time) => left + (time - start) / (end - start) * (right - left);
  const y = (power) => bottom - (power - range.min) / (range.max - range.min) * (bottom - top);
  chart = { x, y, points, left, right, top, bottom, width };

  context.fillStyle = "#a898ff12";
  context.fillRect(x(origin), top, right - x(origin), bottom - top);
  context.fillStyle = chartColor.axis;
  context.fillText("功率（kW）", 12, 20);
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let value = range.min; value <= range.max + range.step / 2; value += range.step) {
    const row = y(value);
    context.strokeStyle = chartColor.grid;
    context.beginPath();
    context.moveTo(left, row);
    context.lineTo(right, row);
    context.stroke();
    context.fillText(axisFormat.format(value), left - 8, row);
  }
  const ticks = width < 480 ? 3 : width < 650 ? 4 : 6;
  const onlyHours = end - start < HOUR_MS * 25 && timeFormat.format(start).split(" ")[0] === timeFormat.format(end).split(" ")[0];
  const formatter = onlyHours ? hourFormat : timeFormat;
  for (let i = 0; i < ticks; i += 1) {
    const time = Math.round((start + (end - start) * i / (ticks - 1)) / STEP_MS) * STEP_MS;
    context.textAlign = i === 0 ? "left" : i === ticks - 1 ? "right" : "center";
    context.fillText(formatter.format(time), x(time), bottom + 19);
  }

  context.strokeStyle = chartColor.origin;
  context.setLineDash([4, 4]);
  context.beginPath();
  context.moveTo(x(origin), top);
  context.lineTo(x(origin), bottom);
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = chartColor.bright;
  context.textAlign = x(origin) > right - 60 ? "right" : "left";
  context.fillText("起报", x(origin) + (context.textAlign === "right" ? -5 : 5), top - 12);

  context.lineJoin = "round";
  context.lineCap = "round";
  if (future.length > 1) {
    context.beginPath();
    trace(future, x, y);
    context.lineTo(x(future.at(-1).time), bottom);
    context.lineTo(x(future[0].time), bottom);
    context.closePath();
    const gradient = context.createLinearGradient(0, top, 0, bottom);
    gradient.addColorStop(0, "#a898ff58");
    gradient.addColorStop(1, "#a898ff05");
    context.fillStyle = gradient;
    context.fill();
  }
  context.beginPath();
  trace(history, x, y);
  context.strokeStyle = chartColor.history;
  context.lineWidth = 1.8;
  context.stroke();
  if (history.length) {
    for (let index = 0; index < history.length; index += 1) {
      const point = history[index];
      if (point.value !== null && history[index - 1]?.value == null && history[index + 1]?.value == null) {
        dot(x(point.time), y(point.value), chartColor.history, 2.5);
      }
    }
  }
  if (lastObserved) {
    // Join only the plotted endpoints. Missing intervals remain absent from the data and export.
    context.beginPath();
    context.moveTo(x(lastObserved.time), y(lastObserved.value));
    context.lineTo(x(firstForecast.time), y(firstForecast.value));
    context.strokeStyle = chartColor.bridge;
    context.lineWidth = 2;
    context.setLineDash([5, 4]);
    context.stroke();
    context.setLineDash([]);
    dot(x(lastObserved.time), y(lastObserved.value), chartColor.history, 2.8);
  }
  context.beginPath();
  trace(future, x, y);
  context.strokeStyle = chartColor.forecast;
  context.lineWidth = 2.6;
  context.stroke();
  const last = future.at(-1);
  dot(x(firstForecast.time), y(firstForecast.value), chartColor.forecast, 3.7);
  if (last !== firstForecast) dot(x(last.time), y(last.value), chartColor.forecast, 3.4);
  byId("chart-note").textContent = "显示起报前 " + hours + " 小时历史与未来 " + HORIZONS[state.horizon].label
    + "预测 · 纵轴 " + axisFormat.format(range.min) + "–" + axisFormat.format(range.max) + " kW"
    + (lastObserved ? " · 虚线连接最近可用观测与首个预测点" : "");

  if (points[state.activePoint]) {
    const point = points[state.activePoint];
    const column = x(point.time);
    const row = y(point.value);
    context.beginPath();
    context.strokeStyle = chartColor.axis;
    context.lineWidth = 1;
    context.moveTo(column, top);
    context.lineTo(column, bottom);
    context.stroke();
    dot(column, row, chartColor.bright, 4);
    const description = point.series + " · " + timeFormat.format(point.time) + " · " + powerFormat.format(point.value) + " kW";
    tooltip.textContent = description;
    tooltip.hidden = false;
    tooltip.style.left = Math.max(3, Math.min(column + 12, width - tooltip.offsetWidth - 5)) + "px";
    tooltip.style.top = Math.max(3, row - tooltip.offsetHeight - 9) + "px";
  }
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
byId("sample-use").addEventListener("click", () => selectFile(sampleFile()));
byId("sample-download").addEventListener("click", () => {
  const file = sampleFile();
  download(file, file.name);
});
runButton.addEventListener("click", runForecast);
resultButton.addEventListener("click", downloadForecast);
byId("horizons").addEventListener("click", (event) => {
  if (!event.target.dataset.horizon) return;
  state.horizon = event.target.dataset.horizon;
  state.activePoint = -1;
  describeResult();
  render();
});
byId("scales").addEventListener("click", (event) => {
  if (!event.target.dataset.scale) return;
  state.scale = event.target.dataset.scale;
  state.activePoint = -1;
  render();
});
canvas.addEventListener("pointermove", (event) => {
  if (!chart) return;
  const target = event.clientX - canvas.getBoundingClientRect().left;
  let nearest = 0;
  for (let index = 1; index < chart.points.length; index += 1) {
    if (Math.abs(chart.x(chart.points[index].time) - target) < Math.abs(chart.x(chart.points[nearest].time) - target)) {
      nearest = index;
    }
  }
  if (nearest !== state.activePoint) {
    state.activePoint = nearest;
    drawChart();
  }
});
function clearTooltip() {
  state.activePoint = -1;
  drawChart();
}
canvas.addEventListener("pointerleave", clearTooltip);
canvas.addEventListener("blur", clearTooltip);
canvas.addEventListener("keydown", (event) => {
  if (!chart || !["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(event.key)) return;
  event.preventDefault();
  if (event.key === "Escape") {
    clearTooltip();
    return;
  }
  if (event.key === "Home") state.activePoint = 0;
  else if (event.key === "End") state.activePoint = chart.points.length - 1;
  else state.activePoint = Math.min(chart.points.length - 1, Math.max(0, state.activePoint + (event.key === "ArrowRight" ? 1 : -1)));
  drawChart();
  byId("point-description").textContent = tooltip.textContent;
});
new ResizeObserver(drawChart).observe(plot);
render();
checkConnection();

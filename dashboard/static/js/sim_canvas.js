(() => {
  "use strict";

  const gridSelect = document.getElementById("gridSelect");
  const scenarioSelect = document.getElementById("scenarioSelect");
  const agentSelect = document.getElementById("agentSelect");
  const durationSelect = document.getElementById("durationSelect");
  const speedGroup = document.getElementById("speedGroup");
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const ckptBadges = document.getElementById("ckptBadges");

  const statusDot = document.getElementById("statusDot");
  const hudStatus = document.getElementById("hudStatus");
  const hudTime = document.getElementById("hudTime");
  const hudVehicles = document.getElementById("hudVehicles");
  const hudThroughput = document.getElementById("hudThroughput");
  const hudWait = document.getElementById("hudWait");

  const kpiWait = document.getElementById("kpiWait");
  const kpiQueue = document.getElementById("kpiQueue");
  const kpiThroughput = document.getElementById("kpiThroughput");
  const kpiSwitches = document.getElementById("kpiSwitches");

  const canvasViewport = document.getElementById("canvasViewport");
  const canvas = document.getElementById("simCanvas");
  const ctx = canvas.getContext("2d");

  const focusJunctionSelect = document.getElementById("focusJunctionSelect");
  const zoomOutBtn = document.getElementById("zoomOutBtn");
  const zoomInBtn = document.getElementById("zoomInBtn");
  const zoomFitBtn = document.getElementById("zoomFitBtn");
  const zoomBadge = document.getElementById("zoomBadge");

  const benchGridSelect = document.getElementById("benchGridSelect");
  const benchTableBody = document.querySelector("#benchTable tbody");

  let metaCache = { scenarios: {}, checkpoints: [], benchmarks: {} };
  let geometry = null;
  let lastFrame = null;
  let eventSource = null;
  let selectedSpeed = 2;

  let cssWidth = 960;
  let cssHeight = 580;
  let dpr = window.devicePixelRatio || 1;

  const camera = {
    scale: 1,
    offsetX: 0,
    offsetY: 0,
  };

  let isDragging = false;
  let dragLastX = 0;
  let dragLastY = 0;

  let liveChart = null;
  let benchWaitChart = null;
  let benchQueueChart = null;

  const AGENTS_BY_GRID = {
    "1x1": [
      "Fixed-Time",
      "Max-Pressure",
      "Tabular Q",
      "DQN",
      "PPO",
      "Genders-2016 (DTSE-2D-CNN-DQN)",
      "Ours Improved (DTSE-1D-CNN-PPO)",
    ],
    "2x2": ["Fixed-Time", "Max-Pressure", "IPPO", "MAPPO"],
    "4x4": ["Fixed-Time", "Max-Pressure", "IPPO", "MAPPO"],
  };

  // ------------------------------------------------------------------
  // Tabs & Speed Segmented Control
  // ------------------------------------------------------------------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  speedGroup.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      speedGroup.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedSpeed = Number(btn.dataset.speed) || 2;
    });
  });

  // ------------------------------------------------------------------
  // HiDPI ResizeObserver
  // ------------------------------------------------------------------
  function syncCanvasSize() {
    const rect = canvasViewport.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    dpr = window.devicePixelRatio || 1;
    cssWidth = rect.width;
    cssHeight = rect.height;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    drawScene(lastFrame);
  }

  const resizeObserver = new ResizeObserver(() => syncCanvasSize());
  resizeObserver.observe(canvasViewport);

  // ------------------------------------------------------------------
  // Camera & Coordinate Projection
  // ------------------------------------------------------------------
  function getProjection() {
    if (!geometry || !geometry.bounds) return null;
    const [minX, minY, maxX, maxY] = geometry.bounds;
    const pad = 38;
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const baseScale = Math.min(
      Math.max(0.1, (cssWidth - pad * 2) / spanX),
      Math.max(0.1, (cssHeight - pad * 2) / spanY)
    );
    const worldCenterX = (minX + maxX) / 2;
    const worldCenterY = (minY + maxY) / 2;
    const effScale = baseScale * camera.scale;

    return {
      baseScale,
      effScale,
      worldCenterX,
      worldCenterY,
      toPx: (wx, wy) => [
        cssWidth / 2 + camera.offsetX + (wx - worldCenterX) * effScale,
        cssHeight / 2 + camera.offsetY - (wy - worldCenterY) * effScale,
      ],
      toWorld: (px, py) => [
        worldCenterX + (px - cssWidth / 2 - camera.offsetX) / effScale,
        worldCenterY - (py - cssHeight / 2 - camera.offsetY) / effScale,
      ],
    };
  }

  function updateZoomBadge() {
    zoomBadge.textContent = `${Math.round(camera.scale * 100)}%`;
  }

  function resetCamera() {
    camera.scale = 1;
    camera.offsetX = 0;
    camera.offsetY = 0;
    focusJunctionSelect.value = "";
    updateZoomBadge();
    drawScene(lastFrame);
  }

  function zoomAtPoint(factor, px, py) {
    const proj = getProjection();
    if (!proj) return;
    const [wx, wy] = proj.toWorld(px, py);
    const nextScale = Math.min(8.0, Math.max(0.5, camera.scale * factor));
    camera.scale = nextScale;
    const newEffScale = proj.baseScale * camera.scale;
    camera.offsetX = px - cssWidth / 2 - (wx - proj.worldCenterX) * newEffScale;
    camera.offsetY = py - cssHeight / 2 + (wy - proj.worldCenterY) * newEffScale;
    updateZoomBadge();
    drawScene(lastFrame);
  }

  function focusOnJunction(jid) {
    if (!jid || !geometry) {
      resetCamera();
      return;
    }
    const junc = (geometry.junctions || []).find((j) => j.id === jid);
    const proj = getProjection();
    if (!junc || !proj) return;

    camera.scale = 2.8;
    const newEffScale = proj.baseScale * camera.scale;
    camera.offsetX = -(junc.x - proj.worldCenterX) * newEffScale;
    camera.offsetY = (junc.y - proj.worldCenterY) * newEffScale;
    updateZoomBadge();
    drawScene(lastFrame);
  }

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      zoomAtPoint(factor, px, py);
    },
    { passive: false }
  );

  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    isDragging = true;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    canvas.classList.add("grabbing");
  });

  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const dx = e.clientX - dragLastX;
    const dy = e.clientY - dragLastY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    camera.offsetX += dx;
    camera.offsetY += dy;
    drawScene(lastFrame);
  });

  window.addEventListener("mouseup", () => {
    if (!isDragging) return;
    isDragging = false;
    canvas.classList.remove("grabbing");
  });

  canvas.addEventListener("dblclick", (e) => {
    const rect = canvas.getBoundingClientRect();
    zoomAtPoint(2.0, e.clientX - rect.left, e.clientY - rect.top);
  });

  zoomInBtn.addEventListener("click", () => zoomAtPoint(1.25, cssWidth / 2, cssHeight / 2));
  zoomOutBtn.addEventListener("click", () => zoomAtPoint(1 / 1.25, cssWidth / 2, cssHeight / 2));
  zoomFitBtn.addEventListener("click", resetCamera);
  focusJunctionSelect.addEventListener("change", () => focusOnJunction(focusJunctionSelect.value));

  // ------------------------------------------------------------------
  // High-Detail HiDPI Canvas Renderer
  // ------------------------------------------------------------------
  function drawRoundedRect(x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }

  function drawEngineeringGrid(proj) {
    const [wxMin, wyMax] = proj.toWorld(0, 0);
    const [wxMax, wyMin] = proj.toWorld(cssWidth, cssHeight);
    const step = proj.effScale > 1.8 ? 25 : 50;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.05)";
    ctx.lineWidth = 1;
    ctx.beginPath();

    const startX = Math.floor(wxMin / step) * step;
    for (let x = startX; x <= wxMax; x += step) {
      const [px] = proj.toPx(x, 0);
      ctx.moveTo(px, 0);
      ctx.lineTo(px, cssHeight);
    }

    const startY = Math.floor(wyMin / step) * step;
    for (let y = startY; y <= wyMax; y += step) {
      const [, py] = proj.toPx(0, y);
      ctx.moveTo(0, py);
      ctx.lineTo(cssWidth, py);
    }
    ctx.stroke();
  }

  function drawScene(frame) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#080c14";
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    const proj = getProjection();
    if (!proj) return;

    const { effScale, toPx } = proj;
    drawEngineeringGrid(proj);

    // 1. Multi-lane roadbeds & outer shoulders
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const lane of geometry.lanes) {
      if (lane.shape.length < 2) continue;
      ctx.beginPath();
      const [x0, y0] = toPx(lane.shape[0][0], lane.shape[0][1]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < lane.shape.length; i++) {
        const [xi, yi] = toPx(lane.shape[i][0], lane.shape[i][1]);
        ctx.lineTo(xi, yi);
      }
      const roadW = Math.max(2.5, lane.width * effScale * 1.15);
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = roadW + 1.4;
      ctx.stroke();

      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = roadW;
      ctx.stroke();
    }

    // 2. Dashed lane dividers
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.22)";
    ctx.lineWidth = 1;
    for (const lane of geometry.lanes) {
      if (lane.shape.length < 2) continue;
      ctx.beginPath();
      const [x0, y0] = toPx(lane.shape[0][0], lane.shape[0][1]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < lane.shape.length; i++) {
        const [xi, yi] = toPx(lane.shape[i][0], lane.shape[i][1]);
        ctx.lineTo(xi, yi);
      }
      ctx.stroke();
    }
    ctx.restore();

    // 3. Intersections
    for (const junc of geometry.junctions) {
      const [jx, jy] = toPx(junc.x, junc.y);
      const r = Math.max(4, 8.5 * effScale);
      ctx.fillStyle = junc.is_tls ? "#1e293b" : "#151e2e";
      ctx.beginPath();
      ctx.arc(jx, jy, r, 0, Math.PI * 2);
      ctx.fill();

      if (junc.is_tls && effScale > 0.7) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // 4. Stop bars, zebra crosswalks & crisp traffic signal beacons
    const signals = (frame && frame.signals) || {};
    for (const [tid, heads] of Object.entries(geometry.tls_signals || {})) {
      const ryg = signals[tid] || "";
      for (const h of heads) {
        const [sx, sy] = toPx(h.x, h.y);
        const rad = (-h.angle * Math.PI) / 180;

        // Solid white stop bar + subtle crosswalk stripe when zoomed
        if (effScale > 0.55) {
          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(rad);
          const barHalf = Math.max(2, 1.5 * effScale);
          ctx.strokeStyle = "rgba(241, 245, 249, 0.75)";
          ctx.lineWidth = Math.max(1.2, 0.45 * effScale);
          ctx.beginPath();
          ctx.moveTo(0, -barHalf);
          ctx.lineTo(0, barHalf);
          ctx.stroke();

          if (effScale > 1.3) {
            ctx.fillStyle = "rgba(241, 245, 249, 0.22)";
            ctx.fillRect(1.5 * effScale, -barHalf, 1.8 * effScale, barHalf * 2);
          }
          ctx.restore();
        }

        // Signal beacon
        const ch = ryg[h.link_idx] || "r";
        let sigColor = "#ef4444";
        let glow = "rgba(239, 68, 68, 0.45)";
        if (ch === "G" || ch === "g") {
          sigColor = "#22c55e";
          glow = "rgba(34, 197, 94, 0.65)";
        } else if (ch === "y" || ch === "Y") {
          sigColor = "#eab308";
          glow = "rgba(234, 179, 8, 0.65)";
        }

        const beaconR = Math.max(2.6, Math.min(6.5, 2.0 * effScale));
        ctx.save();
        ctx.shadowColor = glow;
        ctx.shadowBlur = 8;
        ctx.fillStyle = sigColor;
        ctx.beginPath();
        ctx.arc(sx, sy, beaconR, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // 5. Detailed oriented vehicles
    const vehicles = (frame && frame.vehicles) || [];
    const vehLen = Math.max(7, 4.7 * effScale);
    const vehWid = Math.max(3.6, 2.1 * effScale);

    for (const v of vehicles) {
      const [vx, vy] = toPx(v.x, v.y);
      const rad = ((v.angle - 90) * Math.PI) / 180;

      ctx.save();
      ctx.translate(vx, vy);
      ctx.rotate(rad);

      if (v.halted) {
        ctx.shadowColor = "rgba(249, 115, 22, 0.55)";
        ctx.shadowBlur = 6;
        ctx.fillStyle = "#f97316";
      } else {
        ctx.fillStyle = "#10b981";
      }

      drawRoundedRect(-vehLen / 2, -vehWid / 2, vehLen, vehWid, Math.max(1.2, vehWid * 0.28));
      ctx.fill();

      // Headlight / windshield accent on front (+X) and brake light on rear (-X)
      ctx.shadowBlur = 0;
      ctx.fillStyle = v.halted ? "#ef4444" : "#38bdf8";
      const accentW = Math.max(1.2, vehLen * 0.18);
      if (v.halted) {
        ctx.fillRect(-vehLen / 2, -vehWid * 0.38, accentW, vehWid * 0.76);
      } else {
        ctx.fillRect(vehLen / 2 - accentW, -vehWid * 0.35, accentW, vehWid * 0.7);
      }
      ctx.restore();
    }
  }

  // ------------------------------------------------------------------
  // Live Chart.js Telemetry
  // ------------------------------------------------------------------
  function initLiveChart() {
    const chartCtx = document.getElementById("liveChart").getContext("2d");

    const qGrad = chartCtx.createLinearGradient(0, 0, 0, 220);
    qGrad.addColorStop(0, "rgba(249, 115, 22, 0.32)");
    qGrad.addColorStop(1, "rgba(249, 115, 22, 0.0)");

    const tGrad = chartCtx.createLinearGradient(0, 0, 0, 220);
    tGrad.addColorStop(0, "rgba(56, 189, 248, 0.28)");
    tGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");

    liveChart = new Chart(chartCtx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: "Avg Queue Length (veh)",
            data: [],
            borderColor: "#f97316",
            backgroundColor: qGrad,
            fill: true,
            borderWidth: 2,
            tension: 0.3,
            pointRadius: 0,
            yAxisID: "y",
          },
          {
            label: "Cumulative Throughput (veh)",
            data: [],
            borderColor: "#38bdf8",
            backgroundColor: tGrad,
            fill: true,
            borderWidth: 2,
            tension: 0.3,
            pointRadius: 0,
            yAxisID: "y1",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { color: "#cbd5e1", font: { family: "Inter" } } },
        },
        scales: {
          x: {
            ticks: { color: "#94a3b8", maxTicksLimit: 10, font: { family: "JetBrains Mono" } },
            grid: { color: "rgba(148, 163, 184, 0.08)" },
          },
          y: {
            type: "linear",
            position: "left",
            ticks: { color: "#fb923c", font: { family: "JetBrains Mono" } },
            grid: { color: "rgba(148, 163, 184, 0.08)" },
          },
          y1: {
            type: "linear",
            position: "right",
            ticks: { color: "#38bdf8", font: { family: "JetBrains Mono" } },
            grid: { drawOnChartArea: false },
          },
        },
      },
    });
  }

  function resetLiveChart() {
    if (!liveChart) return;
    liveChart.data.labels = [];
    liveChart.data.datasets[0].data = [];
    liveChart.data.datasets[1].data = [];
    liveChart.update("none");
  }

  // ------------------------------------------------------------------
  // Controls, SSE Streaming & Benchmark Explorer
  // ------------------------------------------------------------------
  function updateDropdowns() {
    const grid = gridSelect.value;
    const scenarios = (metaCache.scenarios && metaCache.scenarios[grid]) || ["uniform", "rush_hour"];
    scenarioSelect.innerHTML = "";
    scenarios.forEach((sc) => {
      const opt = document.createElement("option");
      opt.value = sc;
      opt.textContent =
        sc === "weibull_burr"
          ? "Weibull-Burr (Paper 2016)"
          : sc.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
      scenarioSelect.appendChild(opt);
    });

    const agents =
      (metaCache.agents && metaCache.agents[grid]) ||
      AGENTS_BY_GRID[grid] ||
      ["Fixed-Time", "Max-Pressure"];
    agentSelect.innerHTML = "";
    agents.forEach((ag) => {
      const opt = document.createElement("option");
      opt.value = ag;
      opt.textContent = ag;
      agentSelect.appendChild(opt);
    });
  }

  function populateFocusJunctions() {
    focusJunctionSelect.innerHTML = '<option value="">Focus Junction…</option>';
    if (!geometry || !geometry.junctions) return;
    const tlsJuncs = geometry.junctions.filter((j) => j.is_tls);
    tlsJuncs.forEach((j) => {
      const opt = document.createElement("option");
      opt.value = j.id;
      opt.textContent = `Junction ${j.id}`;
      focusJunctionSelect.appendChild(opt);
    });
  }

  async function loadGeometry(grid) {
    try {
      const resp = await fetch(`/api/geometry/${grid}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      geometry = await resp.json();
      lastFrame = null;
      populateFocusJunctions();
      resetCamera();
    } catch (err) {
      hudStatus.textContent = `Geometry error: ${err.message}`;
      statusDot.className = "status-dot error";
    }
  }

  function stopStream() {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    fetch("/api/stop", { method: "POST" }).catch(() => {});
    startBtn.disabled = false;
    stopBtn.disabled = true;
    if (hudStatus.textContent === "Running") {
      hudStatus.textContent = "Stopped";
      statusDot.className = "status-dot idle";
    }
  }

  function startStream() {
    stopStream();
    resetLiveChart();

    const params = new URLSearchParams({
      grid: gridSelect.value,
      scenario: scenarioSelect.value,
      agent: agentSelect.value,
      max_steps: durationSelect.value,
      speed: String(selectedSpeed),
    });

    hudStatus.textContent = "Running";
    statusDot.className = "status-dot running";
    startBtn.disabled = true;
    stopBtn.disabled = false;

    eventSource = new EventSource(`/api/stream?${params.toString()}`);

    eventSource.onmessage = (evt) => {
      const frame = JSON.parse(evt.data);
      if (frame.error) {
        hudStatus.textContent = `Error: ${frame.error}`;
        statusDot.className = "status-dot error";
        stopStream();
        return;
      }

      lastFrame = frame;
      drawScene(frame);

      hudTime.textContent = `${frame.step}s`;
      hudVehicles.textContent = String(frame.vehicles.length);
      hudThroughput.textContent = String(frame.metrics.total_throughput);
      hudWait.textContent = `${frame.metrics.avg_waiting_time.toFixed(2)}s`;

      kpiWait.innerHTML = `${frame.metrics.avg_waiting_time.toFixed(2)}<span class="unit">s</span>`;
      kpiQueue.innerHTML = `${frame.metrics.avg_queue_length.toFixed(2)}<span class="unit">veh</span>`;
      kpiThroughput.innerHTML = `${frame.metrics.total_throughput}<span class="unit">veh</span>`;
      kpiSwitches.textContent = String(frame.metrics.phase_switches);

      if (liveChart && (frame.step % 2 === 0 || frame.done)) {
        liveChart.data.labels.push(`${frame.step}s`);
        liveChart.data.datasets[0].data.push(frame.metrics.avg_queue_length);
        liveChart.data.datasets[1].data.push(frame.metrics.total_throughput);
        if (liveChart.data.labels.length > 300) {
          liveChart.data.labels.shift();
          liveChart.data.datasets[0].data.shift();
          liveChart.data.datasets[1].data.shift();
        }
        liveChart.update("none");
      }

      if (frame.done) {
        hudStatus.textContent = "Completed";
        statusDot.className = "status-dot idle";
        eventSource.close();
        eventSource = null;
        startBtn.disabled = false;
        stopBtn.disabled = true;
      }
    };

    eventSource.onerror = () => {
      if (hudStatus.textContent === "Running") {
        hudStatus.textContent = "Disconnected";
        statusDot.className = "status-dot error";
      }
      stopStream();
    };
  }

  function renderBenchmarks(grid) {
    const rows = (metaCache.benchmarks && metaCache.benchmarks[grid]) || [];
    benchTableBody.innerHTML = "";

    const scenarios = [...new Set(rows.map((r) => r["Scenario"]))];
    const bestPerScenario = {};
    scenarios.forEach((sc) => {
      const sub = rows.filter((r) => r["Scenario"] === sc);
      bestPerScenario[sc] = {
        wait: Math.min(...sub.map((r) => Number(r["Avg Waiting Time (s)"]))),
        queue: Math.min(...sub.map((r) => Number(r["Avg Queue Length (veh)"]))),
        throughput: Math.max(...sub.map((r) => Number(r["Total Throughput (veh)"]))),
        travel: Math.min(...sub.map((r) => Number(r["Avg Travel Time (s)"]))),
      };
    });

    rows.forEach((r) => {
      const best = bestPerScenario[r["Scenario"]] || {};
      const waitVal = Number(r["Avg Waiting Time (s)"]);
      const queueVal = Number(r["Avg Queue Length (veh)"]);
      const thrVal = Number(r["Total Throughput (veh)"]);
      const ttVal = Number(r["Avg Travel Time (s)"]);

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r["Scenario"]}</td>
        <td><strong>${r["Agent"]}</strong></td>
        <td class="mono ${waitVal === best.wait ? "best-cell" : ""}">${waitVal.toFixed(2)}</td>
        <td class="mono ${queueVal === best.queue ? "best-cell" : ""}">${queueVal.toFixed(2)}</td>
        <td class="mono ${thrVal === best.throughput ? "best-cell" : ""}">${thrVal}</td>
        <td class="mono ${ttVal === best.travel ? "best-cell" : ""}">${ttVal.toFixed(2)}</td>
        <td class="mono">${r["Phase Switches"]}</td>
      `;
      benchTableBody.appendChild(tr);
    });

    const agents = [...new Set(rows.map((r) => r["Agent"]))];
    const palette = ["#64748b", "#38bdf8", "#f97316", "#818cf8", "#ef4444", "#10b981"];

    function buildDatasets(metricKey) {
      return agents.map((ag, idx) => ({
        label: ag,
        backgroundColor: palette[idx % palette.length],
        borderRadius: 4,
        data: scenarios.map((sc) => {
          const match = rows.find((r) => r["Scenario"] === sc && r["Agent"] === ag);
          return match ? Number(match[metricKey]) : 0;
        }),
      }));
    }

    if (benchWaitChart) benchWaitChart.destroy();
    if (benchQueueChart) benchQueueChart.destroy();

    const commonOpts = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { family: "Inter" } } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: {
          ticks: { color: "#94a3b8", font: { family: "JetBrains Mono" } },
          grid: { color: "rgba(148,163,184,0.08)" },
        },
      },
    };

    benchWaitChart = new Chart(document.getElementById("benchWaitChart").getContext("2d"), {
      type: "bar",
      data: { labels: scenarios, datasets: buildDatasets("Avg Waiting Time (s)") },
      options: commonOpts,
    });

    benchQueueChart = new Chart(document.getElementById("benchQueueChart").getContext("2d"), {
      type: "bar",
      data: { labels: scenarios, datasets: buildDatasets("Avg Queue Length (veh)") },
      options: commonOpts,
    });
  }

  function renderCheckpointBadges(checkpoints) {
    const known = [
      ["Tabular Q", "tabular_q_single.npz"],
      ["DQN", "dqn_single.zip"],
      ["PPO", "ppo_single.zip"],
      ["Genders-2016", "genders_dqn_single.pt"],
      ["DTSE-PPO", "dtse_ppo_single.zip"],
      ["IPPO 2x2", "ippo_2x2.pt"],
      ["MAPPO 2x2", "mappo_2x2.pt"],
      ["IPPO 4x4", "ippo_4x4.pt"],
      ["MAPPO 4x4", "mappo_4x4.pt"],
    ];
    ckptBadges.innerHTML = "";
    known.forEach(([label, file]) => {
      const exists = checkpoints.includes(file);
      const span = document.createElement("span");
      span.className = `ckpt-badge ${exists ? "" : "missing"}`;
      span.textContent = label;
      span.title = exists ? `Loaded: ${file}` : `Missing: ${file}`;
      ckptBadges.appendChild(span);
    });
  }

  async function bootstrap() {
    initLiveChart();
    syncCanvasSize();
    const resp = await fetch("/api/meta");
    metaCache = await resp.json();

    renderCheckpointBadges(metaCache.checkpoints || []);
    updateDropdowns();
    await loadGeometry(gridSelect.value);
    renderBenchmarks(benchGridSelect.value);
  }

  gridSelect.addEventListener("change", () => {
    stopStream();
    updateDropdowns();
    loadGeometry(gridSelect.value);
  });

  benchGridSelect.addEventListener("change", () => {
    renderBenchmarks(benchGridSelect.value);
  });

  startBtn.addEventListener("click", startStream);
  stopBtn.addEventListener("click", stopStream);

  bootstrap();
})();

/* PulseForge Studio — Zero-CDN Offline Interactive Quantum Pulse IDE */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    meta: null,
    lastRun: null,
    lastGrape: null,
    customGrape: null,
    activeExport: "ir_text",
    activeSubview: "latency",
    blochYaw: -0.65,
    blochPitch: 0.42,
    draggingBloch: false,
    dragX: 0,
    dragY: 0,
    timelineHoverX: null,
    debounceTimer: null,
  };

  function setupCanvas(canvas, cssHeight) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width || canvas.parentElement.clientWidth - 28));
    const h = cssHeight || parseInt(canvas.getAttribute("height"), 10) || 220;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fmtDurNs(ns) {
    if (ns >= 1000) return `${(ns / 1000).toFixed(2)} µs`;
    if (ns >= 10) return `${ns.toFixed(1)} ns`;
    return `${ns.toFixed(2)} ns`;
  }

  function syncSliderLabels() {
    $("outDuration").textContent = `${$("inDuration").value} ns`;
    $("outAmp").textContent = Number($("inAmp").value).toFixed(3);
    $("outSigma").textContent = `${$("inSigma").value} ns`;
    $("outBeta").textContent = `${Number($("inBeta").value).toFixed(2)} ns`;
    $("outPhase").textContent = `${$("inPhase").value}°`;
    $("outDetuning").textContent = `${Number($("inDetuning").value).toFixed(1)} MHz`;
    $("outWait").textContent = `${$("inWait").value} ns`;
    $("outDecLat").textContent = `${$("inDecLat").value} ns`;
    $("outLinkLat").textContent = `${$("inLinkLat").value} ns`;
    $("outBudget").textContent = `${$("inBudget").value} ns`;
    const mode = $("modeSelect").value;
    $("waitField").style.display = mode === "ramsey" || mode === "pair" ? "flex" : "none";
    $("latencyControls").style.display = mode === "qec_feedback" ? "flex" : "none";
  }

  function applyPreset(key) {
    const p = state.meta.presets[key];
    if (!p) return;
    $("systemSelect").value = p.system;
    $("modeSelect").value = p.mode;
    $("shapeSelect").value = p.shape;
    $("inDuration").value = p.duration_ns;
    $("inAmp").value = p.amplitude;
    $("inSigma").value = p.sigma_ns;
    $("inBeta").value = p.beta_ns;
    $("inPhase").value = p.phase_deg;
    $("inDetuning").value = p.detuning_mhz;
    $("inNoise").checked = Boolean(p.noise);
    if (p.wait_ns !== undefined) $("inWait").value = p.wait_ns;
    if (p.decoder_latency_ns !== undefined) $("inDecLat").value = p.decoder_latency_ns;
    if (p.link_latency_ns !== undefined) $("inLinkLat").value = p.link_latency_ns;
    if (p.budget_ns !== undefined) $("inBudget").value = p.budget_ns;
    state.customGrape = null;
    syncSliderLabels();
    runSimulation();
  }

  function buildPayload() {
    const shapeVal = $("shapeSelect").value;
    const payload = {
      system: $("systemSelect").value,
      mode: $("modeSelect").value,
      shape: state.customGrape ? "custom_samples" : shapeVal,
      duration_ns: Number($("inDuration").value),
      amplitude: Number($("inAmp").value),
      sigma_ns: Number($("inSigma").value),
      beta_ns: Number($("inBeta").value),
      phase_deg: Number($("inPhase").value),
      detuning_mhz: Number($("inDetuning").value),
      wait_ns: Number($("inWait").value),
      noise: $("inNoise").checked,
      decoder_latency_ns: Number($("inDecLat").value),
      link_latency_ns: Number($("inLinkLat").value),
      budget_ns: Number($("inBudget").value),
      include_shots: true,
    };
    if (state.customGrape) {
      payload.custom_samples_i = state.customGrape.samples_i;
      payload.custom_samples_q = state.customGrape.samples_q;
      payload.duration_ns = state.customGrape.duration_ns;
    }
    return payload;
  }

  function setStatus(text, kind) {
    const el = $("engineStatus");
    el.textContent = text;
    el.className = `status-pill ${kind || ""}`;
  }

  async function runSimulation() {
    setStatus("SIMULATING...", "warn");
    try {
      const resp = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || resp.statusText);
      }
      const data = await resp.json();
      state.lastRun = data;
      renderAll();
      const latOk = data.compiled.latency.passed;
      setStatus(latOk ? `OK · ${data.server_elapsed_ms} ms` : "LATENCY VIOLATION", latOk ? "ok" : "err");
    } catch (e) {
      setStatus("ERROR", "err");
      console.error(e);
    }
  }

  function scheduleRun() {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(runSimulation, 140);
  }

  function renderAll() {
    const d = state.lastRun;
    if (!d) return;
    const comp = d.compiled;
    const sim = d.simulation;
    const q0 = sim.qudit_ids[0];
    const pops = sim.final_populations[q0] || [];
    const leak = sim.leakage[q0] || 0;
    const lat = comp.latency;

    $("kpiDuration").textContent = comp.duration_str;
    $("kpiOps").textContent = `${comp.num_ops} IR ops · ${comp.passes_run.length} passes`;
    $("kpiPops").textContent = `${(pops[0] ?? 0).toFixed(3)} / ${(pops[1] ?? 0).toFixed(3)}`;
    $("kpiLeak").textContent = pops.length > 2 ? `|2⟩ leak: ${(leak * 100).toFixed(2)}%` : `qudit: ${q0}`;
    $("kpiPurity").textContent = sim.purity.toFixed(4);
    $("kpiBw").textContent = `99% BW: ${d.waveform_metrics.bandwidth_99_mhz} MHz`;

    const latEl = $("kpiLatency");
    latEl.textContent = lat.passed ? "PASS" : "FAIL";
    latEl.className = `kpi-value ${lat.passed ? "ok" : "err"}`;
    $("kpiSlack").textContent = lat.min_slack_str ? `min slack: ${lat.min_slack_str}` : "no feedback edges";

    $("kpiCompile").textContent = `${comp.compile_time_ms.toFixed(2)} ms`;
    const cOk = d.exports.sequencer_valid;
    $("kpiSeqContract").textContent = cOk ? "sequencer: VALID" : `errors: ${d.exports.sequencer_errors.length}`;

    const cb = $("contractBadge");
    cb.textContent = cOk ? "CONTRACT: VALID" : "CONTRACT: ERRORS";
    cb.className = `status-pill ${cOk ? "ok" : "err"}`;

    drawTimeline();
    drawBloch();
    drawPopulations();
    drawLatencyGantt();
    drawIQShots();
    renderExport();
  }

  /* ------------------------------------------------------------------ */
  /* 1. Multi-Track Pulse Timeline                                      */
  /* ------------------------------------------------------------------ */
  function drawTimeline() {
    const d = state.lastRun;
    if (!d) return;
    const canvas = $("timelineCanvas");
    const { ctx, w, h } = setupCanvas(canvas, 230);
    const padL = 56, padR = 36, padT = 18, padB = 28;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const ops = d.compiled.ops;
    const durS = Math.max(d.compiled.duration, 1e-9);
    const durNs = durS * 1e9;

    // Background grid
    ctx.strokeStyle = "#182230";
    ctx.lineWidth = 1;
    const midY = padT + ph * 0.42;
    const waveH = ph * 0.36;
    for (let i = 0; i <= 6; i++) {
      const x = padL + (pw * i) / 6;
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
      ctx.fillStyle = "#6c7f96";
      ctx.font = "10.5px Cascadia Code, Consolas, monospace";
      ctx.textAlign = i === 0 ? "left" : (i === 6 ? "right" : "center");
      ctx.fillText(fmtDurNs((durNs * i) / 6), x, h - 8);
    }

    // Zero baseline for drive waveform
    ctx.strokeStyle = "#29384c";
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(padL + pw, midY); ctx.stroke();

    // Determine vertical scale
    let maxAmp = 0.2;
    ops.forEach((op) => {
      if (op.waveform && op.waveform.preview) {
        op.waveform.preview.i.forEach((v) => { maxAmp = Math.max(maxAmp, Math.abs(v)); });
        op.waveform.preview.q.forEach((v) => { maxAmp = Math.max(maxAmp, Math.abs(v)); });
      }
    });
    maxAmp *= 1.15;

    ctx.fillStyle = "#6c7f96";
    ctx.font = "10px Cascadia Code, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`+${maxAmp.toFixed(2)}`, padL - 6, midY - waveH + 4);
    ctx.fillText("0.00", padL - 6, midY + 3);
    ctx.fillText(`-${maxAmp.toFixed(2)}`, padL - 6, midY + waveH + 2);

    // Draw schedule blocks for readout / acquire / call / sync
    const trackY = padT + ph * 0.80;
    const trackH = ph * 0.16;
    ctx.fillStyle = "rgba(15,22,32,0.85)";
    ctx.fillRect(padL, trackY, pw, trackH);
    ctx.fillStyle = "#5f7289";
    ctx.font = "9.5px Cascadia Code, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.fillText("CTRL", padL - 6, trackY + trackH * 0.68);

    ops.forEach((op) => {
      const x0 = padL + (op.start_time / durS) * pw;
      const x1 = padL + (op.end_time / durS) * pw;
      const bw = Math.max(2, x1 - x0);

      if (op.waveform && op.waveform.preview && op.duration > 0) {
        const pi = op.waveform.preview.i;
        const pq = op.waveform.preview.q;
        const n = pi.length;
        const colorI = op.kind === "readout" ? "#10b981" : "#22d3ee";
        const colorQ = "#f59e0b";

        // Envelope fill
        ctx.beginPath();
        ctx.moveTo(x0, midY);
        for (let i = 0; i < n; i++) {
          const x = x0 + ((i + 0.5) / n) * (x1 - x0);
          const mag = Math.hypot(pi[i], pq[i]);
          ctx.lineTo(x, midY - (mag / maxAmp) * waveH);
        }
        ctx.lineTo(x1, midY);
        ctx.closePath();
        ctx.fillStyle = op.kind === "readout" ? "rgba(16,185,129,0.10)" : "rgba(34,211,238,0.12)";
        ctx.fill();

        // Q trace
        ctx.beginPath();
        ctx.strokeStyle = colorQ;
        ctx.lineWidth = 1.6;
        for (let i = 0; i < n; i++) {
          const x = x0 + ((i + 0.5) / n) * (x1 - x0);
          const y = midY - (pq[i] / maxAmp) * waveH;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // I trace
        ctx.beginPath();
        ctx.strokeStyle = colorI;
        ctx.lineWidth = 2.0;
        for (let i = 0; i < n; i++) {
          const x = x0 + ((i + 0.5) / n) * (x1 - x0);
          const y = midY - (pi[i] / maxAmp) * waveH;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Subtle label
        if (bw > 34) {
          ctx.fillStyle = colorI;
          ctx.font = "9.5px Cascadia Code, Consolas, monospace";
          ctx.textAlign = "left";
          ctx.fillText(op.label || op.waveform.kind, x0 + 4, padT + 11);
        }
      }

      if (op.kind === "acquire") {
        ctx.fillStyle = "rgba(16,185,129,0.32)";
        ctx.fillRect(x0, trackY + 2, bw, trackH - 4);
        ctx.strokeStyle = "#10b981";
        ctx.strokeRect(x0, trackY + 2, bw, trackH - 4);
        if (bw > 40) { ctx.fillStyle = "#d1fae5"; ctx.textAlign = "left"; ctx.fillText("acquire", x0 + 4, trackY + trackH * 0.68); }
      } else if (op.kind === "call") {
        ctx.fillStyle = "rgba(167,139,250,0.32)";
        ctx.fillRect(x0, trackY + 2, bw, trackH - 4);
        ctx.strokeStyle = "#a78bfa";
        ctx.strokeRect(x0, trackY + 2, bw, trackH - 4);
        if (bw > 48) { ctx.fillStyle = "#ede9fe"; ctx.textAlign = "left"; ctx.fillText(op.params.name || "decode", x0 + 4, trackY + trackH * 0.68); }
      } else if (op.kind === "sync") {
        ctx.strokeStyle = "#f43f5e";
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x0, padT); ctx.lineTo(x0, trackY + trackH); ctx.stroke();
        ctx.setLineDash([]);
      } else if (op.kind === "shift_phase" || op.kind === "set_phase") {
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.moveTo(x0, trackY + 2);
        ctx.lineTo(x0 + 5, trackY + trackH * 0.5);
        ctx.lineTo(x0, trackY + trackH - 2);
        ctx.lineTo(x0 - 5, trackY + trackH * 0.5);
        ctx.closePath();
        ctx.fill();
      }
    });

    // Hover crosshair
    if (state.timelineHoverX !== null && state.timelineHoverX >= padL && state.timelineHoverX <= padL + pw) {
      const hx = state.timelineHoverX;
      ctx.strokeStyle = "rgba(230,237,245,0.45)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + ph); ctx.stroke();
      ctx.setLineDash([]);
      const frac = (hx - padL) / pw;
      const tNs = frac * durNs;
      let hitText = `t = ${fmtDurNs(tNs)}`;
      const sim = d.simulation;
      if (sim.time_ns && sim.time_ns.length > 1) {
        const lid = Object.keys(sim.waveforms || {})[0];
        if (lid) {
          const arr = sim.waveforms[lid];
          const idx = Math.min(arr.i.length - 1, Math.max(0, Math.floor(frac * arr.i.length)));
          const iv = arr.i[idx] ?? 0;
          const qv = arr.q[idx] ?? 0;
          hitText = `t = ${fmtDurNs(tNs)}  |  I = ${iv.toFixed(3)}  Q = ${qv.toFixed(3)}  |Ω| = ${Math.hypot(iv, qv).toFixed(3)}`;
        }
      }
      $("timelineReadout").textContent = hitText;
    }

    $("timelineMeta").textContent = `${d.compiled.system_name} · shape=${d.waveform_metrics.shape} · peak=${d.waveform_metrics.peak_amplitude} · area=${d.waveform_metrics.area_re_rad.toFixed(2)} rad`;
  }

  /* ------------------------------------------------------------------ */
  /* 2. Interactive 3D Bloch Sphere                                     */
  /* ------------------------------------------------------------------ */
  function projectBloch(x, y, z, cx, cy, r) {
    const cyaw = Math.cos(state.blochYaw), syaw = Math.sin(state.blochYaw);
    const cp = Math.cos(state.blochPitch), sp = Math.sin(state.blochPitch);
    // Rotate around Z (yaw), then X (pitch)
    const x1 = x * cyaw - y * syaw;
    const y1 = x * syaw + y * cyaw;
    const z1 = z;
    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;
    const persp = 3.2 / (3.2 - y2 * 0.65);
    return { sx: cx + x1 * r * persp, sy: cy - z2 * r * persp, depth: y2 };
  }

  function drawBloch() {
    const d = state.lastRun;
    if (!d) return;
    const canvas = $("blochCanvas");
    const { ctx, w, h } = setupCanvas(canvas, 260);
    const cx = w * 0.5, cy = h * 0.51;
    const r = Math.min(w, h) * 0.37;

    // Outer sphere halo
    const grad = ctx.createRadialGradient(cx - r * 0.25, cy - r * 0.25, r * 0.1, cx, cy, r * 1.05);
    grad.addColorStop(0, "rgba(34,211,238,0.09)");
    grad.addColorStop(1, "rgba(10,15,22,0.0)");
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#263445";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();

    // Wireframe circles
    const drawCircle = (fn, color) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.9;
      for (let i = 0; i <= 72; i++) {
        const a = (i / 72) * Math.PI * 2;
        const [x, y, z] = fn(a);
        const p = projectBloch(x, y, z, cx, cy, r);
        if (i === 0) ctx.moveTo(p.sx, p.sy); else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
    };
    drawCircle((a) => [Math.cos(a), Math.sin(a), 0], "rgba(139,155,176,0.28)");
    drawCircle((a) => [Math.cos(a), 0, Math.sin(a)], "rgba(139,155,176,0.16)");
    drawCircle((a) => [0, Math.cos(a), Math.sin(a)], "rgba(139,155,176,0.16)");

    // Axes & labels
    const axes = [
      [[0, 0, 1], "|0⟩"], [[0, 0, -1], "|1⟩"],
      [[1, 0, 0], "+X"], [[-1, 0, 0], "-X"],
      [[0, 1, 0], "+Y"], [[0, -1, 0], "-Y"],
    ];
    ctx.font = "10.5px Cascadia Code, Consolas, monospace";
    ctx.textAlign = "center";
    axes.forEach(([vec, lbl]) => {
      const p0 = projectBloch(0, 0, 0, cx, cy, r);
      const p1 = projectBloch(vec[0], vec[1], vec[2], cx, cy, r);
      const pl = projectBloch(vec[0] * 1.18, vec[1] * 1.18, vec[2] * 1.18, cx, cy, r);
      ctx.strokeStyle = "rgba(139,155,176,0.24)";
      ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
      ctx.fillStyle = lbl === "|0⟩" || lbl === "|1⟩" ? "#e6edf5" : "#7b8fa8";
      ctx.fillText(lbl, pl.sx, pl.sy + 3);
    });

    // Trajectory
    const q0 = d.simulation.qudit_ids[0];
    const traj = d.simulation.bloch_history[q0] || [[0, 0, 1]];
    for (let i = 1; i < traj.length; i++) {
      const a = projectBloch(traj[i - 1][0], traj[i - 1][1], traj[i - 1][2], cx, cy, r);
      const b = projectBloch(traj[i][0], traj[i][1], traj[i][2], cx, cy, r);
      const t = i / traj.length;
      ctx.strokeStyle = `rgba(${Math.round(34 + 133 * t)}, ${Math.round(211 - 72 * t)}, ${Math.round(238 + 12 * t)}, ${0.35 + 0.65 * t})`;
      ctx.lineWidth = 2.1;
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
    }

    // Final vector
    const end = traj[traj.length - 1];
    const o = projectBloch(0, 0, 0, cx, cy, r);
    const e = projectBloch(end[0], end[1], end[2], cx, cy, r);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(o.sx, o.sy); ctx.lineTo(e.sx, e.sy); ctx.stroke();
    ctx.fillStyle = "#10b981";
    ctx.beginPath(); ctx.arc(e.sx, e.sy, 4.8, 0, Math.PI * 2); ctx.fill();
    $("blochReadout").textContent = `(${end[0].toFixed(2)}, ${end[1].toFixed(2)}, ${end[2].toFixed(2)})`;
  }

  /* ------------------------------------------------------------------ */
  /* 3. Level Populations & Leakage Dynamics                            */
  /* ------------------------------------------------------------------ */
  function drawPopulations() {
    const d = state.lastRun;
    if (!d) return;
    const canvas = $("popCanvas");
    const { ctx, w, h } = setupCanvas(canvas, 260);
    const padL = 44, padR = 36, padT = 24, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const sim = d.simulation;
    const times = sim.time_ns;
    const tMax = Math.max(times[times.length - 1] || 1, 1e-6);

    // Grid
    ctx.strokeStyle = "#182230";
    ctx.font = "10px Cascadia Code, Consolas, monospace";
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      ctx.fillStyle = "#6c7f96";
      ctx.textAlign = "right";
      ctx.fillText((1 - i * 0.25).toFixed(2), padL - 6, y + 3);
    }
    for (let i = 0; i <= 4; i++) {
      const x = padL + (pw * i) / 4;
      ctx.fillStyle = "#6c7f96";
      ctx.textAlign = i === 0 ? "left" : (i === 4 ? "right" : "center");
      ctx.fillText(fmtDurNs((tMax * i) / 4), x, h - 8);
    }

    const q0 = sim.qudit_ids[0];
    const hist = sim.population_history[q0] || [];
    const series = [];
    const colors = ["#22d3ee", "#10b981", "#a78bfa", "#f59e0b"];
    const maxLevels = Math.min(3, (hist[0] || []).length);
    for (let lv = 0; lv < maxLevels; lv++) {
      series.push({ label: `${q0}:|${lv}⟩`, color: colors[lv], get: (i) => hist[i][lv] });
    }
    if (sim.qudit_ids.length >= 2) {
      const q1 = sim.qudit_ids[1];
      const h1 = sim.population_history[q1];
      series.push({ label: `${q1}:|1⟩`, color: "#f59e0b", get: (i) => h1[i][1] ?? 0, dash: [5, 3] });
    }

    series.forEach((s, si) => {
      ctx.beginPath();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.0;
      ctx.setLineDash(s.dash || []);
      for (let i = 0; i < times.length; i++) {
        const x = padL + (times[i] / tMax) * pw;
        const y = padT + (1 - Math.max(0, Math.min(1, s.get(i)))) * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Legend chip
      const lx = padL + si * 76;
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 8, 10, 3);
      ctx.fillStyle = "#cfe0f5";
      ctx.textAlign = "left";
      ctx.fillText(s.label, lx + 14, 13);
    });

    $("popMeta").textContent = sim.noisy ? "Lindblad open-system (T₁ / T₂)" : "Exact unitary eigh evolution";
  }

  /* ------------------------------------------------------------------ */
  /* 4. Critical-Path Latency Gantt                                     */
  /* ------------------------------------------------------------------ */
  function drawLatencyGantt() {
    const d = state.lastRun;
    if (!d) return;
    const canvas = $("latencyCanvas");
    const { ctx, w, h } = setupCanvas(canvas, 165);
    const padL = 135, padR = 36, padT = 18, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    const ops = d.compiled.ops;
    const durS = Math.max(d.compiled.duration, 1e-9);
    const durNs = durS * 1e9;

    const lanes = [];
    const laneIdx = {};
    ops.forEach((op) => {
      const key = op.kind === "call" ? "decoder_call" : (op.line_id || "global");
      if (!(key in laneIdx)) {
        laneIdx[key] = lanes.length;
        lanes.push(key);
      }
    });

    const laneH = Math.min(28, ph / Math.max(lanes.length, 1));
    ctx.font = "10.5px Cascadia Code, Consolas, monospace";

    for (let i = 0; i <= 5; i++) {
      const x = padL + (pw * i) / 5;
      ctx.strokeStyle = "#182230";
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
      ctx.fillStyle = "#6c7f96";
      ctx.textAlign = i === 0 ? "left" : (i === 5 ? "right" : "center");
      ctx.fillText(fmtDurNs((durNs * i) / 5), x, h - 7);
    }

    lanes.forEach((name, i) => {
      const y = padT + i * laneH;
      ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.015)" : "transparent";
      ctx.fillRect(padL, y, pw, laneH - 2);
      ctx.fillStyle = "#95a7bd";
      ctx.textAlign = "right";
      ctx.fillText(name, padL - 8, y + laneH * 0.62);
    });

    const colorMap = {
      drive: "#22d3ee",
      readout: "#10b981",
      acquire: "#059669",
      call: "#a78bfa",
      wait: "#475569",
      sync: "#f43f5e",
      shift_phase: "#f59e0b",
      set_phase: "#f59e0b",
    };

    const crit = new Set(d.compiled.latency.critical_path_op_ids || []);
    ops.forEach((op) => {
      const key = op.kind === "call" ? "decoder_call" : (op.line_id || "global");
      const li = laneIdx[key];
      const y = padT + li * laneH + 3;
      const bh = Math.max(8, laneH - 8);
      const x0 = padL + (op.start_time / durS) * pw;
      const bw = Math.max(3, ((op.end_time - op.start_time) / durS) * pw);
      const base = colorMap[op.kind] || "#64748b";
      ctx.fillStyle = base + "55";
      ctx.fillRect(x0, y, bw, bh);
      ctx.strokeStyle = crit.has(op.op_id) && !d.compiled.latency.passed ? "#f43f5e" : base;
      ctx.lineWidth = crit.has(op.op_id) ? 1.8 : 1.0;
      ctx.strokeRect(x0, y, bw, bh);
      if (bw > 44) {
        ctx.fillStyle = "#e6edf5";
        ctx.textAlign = "left";
        ctx.fillText(op.kind === "call" ? (op.params.name || "call") : op.kind, x0 + 4, y + bh * 0.72);
      }
    });

    // Diagnostics list
    const list = $("diagList");
    list.innerHTML = "";
    const lat = d.compiled.latency;
    if (lat.checks.length === 0) {
      const div = document.createElement("div");
      div.className = "diag-item";
      div.textContent = "No real-time feedback edges in this kernel. Switch to 'QEC Surface-17 Feedback' preset to inspect live decoder slack & budget verification.";
      list.appendChild(div);
    } else {
      lat.checks.forEach((c) => {
        const div = document.createElement("div");
        div.className = `diag-item ${c.passed ? "" : "err"}`;
        div.innerHTML = `<strong>${c.passed ? "PASS" : "VIOLATION"}</strong> · %${c.producer_op_id}(${c.producer_label}) → %${c.consumer_op_id}(${c.consumer_label}) · ready=${fmtDurNs(c.earliest_ready_s * 1e9)} · deadline=${fmtDurNs(c.actual_start_s * 1e9)} · slack=${fmtDurNs(c.slack_s * 1e9)}`
          + (c.fix_hint && !c.passed ? `<div class="diag-hint">Fix: ${c.fix_hint}</div>` : "");
        list.appendChild(div);
      });
    }
    d.compiled.diagnostics.forEach((dg) => {
      if (dg.code === "LATENCY_BUDGET_EXCEEDED" || dg.code === "FEEDBACK_DEADLINE_MISSED") return;
      const div = document.createElement("div");
      div.className = `diag-item ${dg.severity === "error" ? "err" : "warn"}`;
      div.innerHTML = `<strong>${dg.severity.toUpperCase()} ${dg.code}</strong>: ${dg.message}` + (dg.hint ? `<div class="diag-hint">Hint: ${dg.hint}</div>` : "");
      list.appendChild(div);
    });
  }

  /* ------------------------------------------------------------------ */
  /* 5. Simulated IQ Readout Shots                                      */
  /* ------------------------------------------------------------------ */
  function drawIQShots() {
    const d = state.lastRun;
    if (!d || !d.shots || !d.shots.iq) return;
    const canvas = $("iqCanvas");
    const { ctx, w, h } = setupCanvas(canvas, 210);
    const iq = d.shots.iq;
    const cx = w * 0.5, cy = h * 0.55;
    const scale = Math.min(w, h) * 0.23;

    ctx.strokeStyle = "#182230";
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();

    const colors = { 0: "#22d3ee", 1: "#10b981", 2: "#a78bfa" };
    for (let k = 0; k < iq.i.length; k++) {
      const px = cx + iq.i[k] * scale;
      const py = cy - iq.q[k] * scale;
      ctx.fillStyle = (colors[iq.labels[k]] || "#f59e0b") + "aa";
      ctx.beginPath(); ctx.arc(px, py, 2.3, 0, Math.PI * 2); ctx.fill();
    }

    const counts = d.shots.counts;
    const total = d.shots.num_shots;
    $("shotStats").innerHTML =
      `<div style="color:#8b9bb0;font-size:10.5px;letter-spacing:0.06em;text-transform:uppercase;">Readout Counts (${total} shots, q=${d.shots.qudit})</div>` +
      Object.entries(counts).map(([k, v]) => {
        const pct = ((v / total) * 100).toFixed(1);
        const col = colors[k] || "#f59e0b";
        return `<div><span style="color:${col};font-weight:700;">|${k}⟩</span>  ${String(v).padStart(4, " ")}  (${pct}%)</div>`;
      }).join("") +
      `<div style="color:#6c7f96;font-size:10.5px;margin-top:auto;">Includes asymmetric readout confusion matrix (e₀₁=1.5%, e₁₀=2.5%)</div>`;
  }

  /* ------------------------------------------------------------------ */
  /* 6. GRAPE Optimal Control                                           */
  /* ------------------------------------------------------------------ */
  async function runGrape() {
    const btn = $("runGrapeBtn");
    btn.disabled = true;
    $("grapeBadge").textContent = "Optimizing with exact Fréchet derivatives...";
    try {
      const resp = await fetch("/api/grape", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          system: $("systemSelect").value,
          gate: $("grapeGate").value,
          duration_ns: Number($("grapeDur").value),
          num_slices: Number($("grapeSlices").value),
          max_amplitude: Number($("grapeAmp").value),
          smoothness: Number($("grapeSmooth").value),
          iterations: Number($("grapeIters").value),
        }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const res = await resp.json();
      state.lastGrape = res;
      $("loadGrapeBtn").disabled = false;
      $("grapeBadge").textContent = `Done in ${res.elapsed_ms} ms · F = ${(res.fidelity * 100).toFixed(4)}% · leakage = ${(res.leakage * 100).toFixed(3)}% · iters = ${res.iterations}`;
      $("grapeFidReadout").textContent = `F = ${res.fidelity.toFixed(6)}`;
      $("grapeBwReadout").textContent = `99% BW: ${res.bandwidth_mhz} MHz`;
      $("grapeSnippet").textContent = res.python_snippet;
      drawGrapeCharts();
    } catch (e) {
      $("grapeBadge").textContent = `Error: ${e.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function drawGrapeCharts() {
    const r = state.lastGrape;
    if (!r) return;
    // Convergence
    {
      const { ctx, w, h } = setupCanvas($("grapeConvCanvas"), 240);
      const padL = 48, padR = 14, padT = 18, padB = 26;
      const pw = w - padL - padR, ph = h - padT - padB;
      const hist = r.fidelity_history;
      ctx.strokeStyle = "#182230";
      ctx.font = "10px Cascadia Code, Consolas, monospace";
      for (let i = 0; i <= 4; i++) {
        const y = padT + (ph * i) / 4;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
        ctx.fillStyle = "#6c7f96";
        ctx.textAlign = "right";
        ctx.fillText((1 - i * 0.25).toFixed(2), padL - 6, y + 3);
      }
      ctx.beginPath();
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.2;
      hist.forEach((f, i) => {
        const x = padL + (i / Math.max(hist.length - 1, 1)) * pw;
        const y = padT + (1 - Math.max(0, Math.min(1, f))) * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = "#6c7f96";
      ctx.textAlign = "center";
      ctx.fillText(`iterations (1 .. ${hist.length})`, padL + pw * 0.5, h - 7);
    }

    // Optimal I/Q waveform
    {
      const { ctx, w, h } = setupCanvas($("grapeWaveCanvas"), 240);
      const padL = 48, padR = 14, padT = 18, padB = 26;
      const pw = w - padL - padR, ph = h - padT - padB;
      const midY = padT + ph * 0.5;
      const lim = Math.max(r.amplitude_limit, 0.2);
      ctx.strokeStyle = "#263445";
      ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(padL + pw, midY); ctx.stroke();
      const si = r.samples_i, sq = r.samples_q;
      const drawStep = (arr, color) => {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.0;
        arr.forEach((v, i) => {
          const x0 = padL + (i / arr.length) * pw;
          const x1 = padL + ((i + 1) / arr.length) * pw;
          const y = midY - (v / lim) * (ph * 0.44);
          if (i === 0) ctx.moveTo(x0, y); else ctx.lineTo(x0, y);
          ctx.lineTo(x1, y);
        });
        ctx.stroke();
      };
      drawStep(sq, "#f59e0b");
      drawStep(si, "#22d3ee");
      ctx.fillStyle = "#6c7f96";
      ctx.font = "10px Cascadia Code, Consolas, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`+${lim.toFixed(2)}`, padL - 6, padT + 10);
      ctx.fillText(`-${lim.toFixed(2)}`, padL - 6, padT + ph - 4);
      ctx.textAlign = "center";
      ctx.fillText(`I (cyan) · Q (amber) · 0 .. ${fmtDurNs(r.duration_ns)}`, padL + pw * 0.5, h - 7);
    }
  }

  /* ------------------------------------------------------------------ */
  /* 7. Exports & Scaling Benchmark                                     */
  /* ------------------------------------------------------------------ */
  function renderExport() {
    const d = state.lastRun;
    if (!d) return;
    if (state.activeExport === "ir_json") {
      $("exportCode").textContent = JSON.stringify(d.compiled, null, 2);
    } else {
      $("exportCode").textContent = d.exports[state.activeExport] || "";
    }
  }

  async function runBench() {
    const btn = $("runBenchBtn");
    btn.disabled = true;
    btn.textContent = "Benchmarking...";
    try {
      const resp = await fetch("/api/bench", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ distances: [3, 7, 15, 21, 31] }),
      });
      const data = await resp.json();
      const rows = data.results;
      const tbody = $("benchTable").querySelector("tbody");
      tbody.innerHTML = rows.map((r) => `
        <tr>
          <td>d=${r.distance}</td>
          <td>${r.qudits}</td>
          <td>${r.ancilla_readouts}</td>
          <td>${r.controllers}</td>
          <td>${r.ir_ops}</td>
          <td>${r.cycle_duration}</td>
          <td style="color:#22d3ee;font-weight:700;">${r.compile_ms.toFixed(2)} ms</td>
          <td style="color:${r.latency_passed ? "#10b981" : "#f43f5e"};">${r.latency_passed ? "PASS" : "FAIL"}</td>
        </tr>`).join("");
      drawBenchChart(rows);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Live Benchmark (d=3..31)";
    }
  }

  function drawBenchChart(rows) {
    const { ctx, w, h } = setupCanvas($("benchCanvas"), 230);
    const padL = 62, padR = 20, padT = 24, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxMs = Math.max(...rows.map((r) => r.compile_ms), 10) * 1.25;
    const slotW = pw / rows.length;

    ctx.strokeStyle = "#182230";
    ctx.font = "10.5px Cascadia Code, Consolas, monospace";
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      ctx.fillStyle = "#6c7f96";
      ctx.textAlign = "right";
      ctx.fillText(`${(maxMs * (1 - i / 4)).toFixed(0)} ms`, padL - 8, y + 3);
    }

    rows.forEach((r, i) => {
      const bh = (r.compile_ms / maxMs) * ph;
      const bw = Math.min(64, slotW * 0.56);
      const x = padL + i * slotW + (slotW - bw) * 0.5;
      const y = padT + ph - bh;
      const grad = ctx.createLinearGradient(0, y, 0, padT + ph);
      grad.addColorStop(0, "#22d3ee");
      grad.addColorStop(1, "rgba(34,211,238,0.2)");
      ctx.fillStyle = grad;
      ctx.fillRect(x, y, bw, bh);
      ctx.fillStyle = "#e6edf5";
      ctx.textAlign = "center";
      ctx.fillText(`${r.compile_ms.toFixed(1)} ms`, x + bw * 0.5, y - 6);
      ctx.fillStyle = "#8b9bb0";
      ctx.fillText(`d=${r.distance} (${r.qudits}q)`, x + bw * 0.5, h - 11);
    });
  }

  /* ------------------------------------------------------------------ */
  /* Initialization & Event Wiring                                      */
  /* ------------------------------------------------------------------ */
  async function init() {
    const resp = await fetch("/api/meta");
    state.meta = await resp.json();

    const presetSel = $("presetSelect");
    Object.entries(state.meta.presets).forEach(([k, p]) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = p.title;
      presetSel.appendChild(opt);
    });
    presetSel.addEventListener("change", (e) => applyPreset(e.target.value));

    const sysSel = $("systemSelect");
    state.meta.systems.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.name;
      opt.textContent = `${s.name} (${s.num_qudits}q · ${s.modality})`;
      sysSel.appendChild(opt);
    });

    const shSel = $("shapeSelect");
    state.meta.waveforms.forEach((wf) => {
      const opt = document.createElement("option");
      opt.value = wf;
      opt.textContent = wf;
      shSel.appendChild(opt);
    });

    // Controls wiring
    ["inDuration", "inAmp", "inSigma", "inBeta", "inPhase", "inDetuning", "inWait", "inDecLat", "inLinkLat", "inBudget"].forEach((id) => {
      $(id).addEventListener("input", () => {
        state.customGrape = null;
        syncSliderLabels();
        scheduleRun();
      });
    });
    ["systemSelect", "modeSelect", "shapeSelect", "inNoise"].forEach((id) => {
      $(id).addEventListener("change", () => {
        state.customGrape = null;
        syncSliderLabels();
        runSimulation();
      });
    });
    $("runBtn").addEventListener("click", runSimulation);

    // Tabs
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
        if (btn.dataset.tab === "grape" && state.lastGrape) drawGrapeCharts();
        if (btn.dataset.tab === "workbench" && state.lastRun) renderAll();
      });
    });

    // Subview toggle (Latency / IQ)
    document.querySelectorAll("[data-subview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-subview]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeSubview = btn.dataset.subview;
        $("subview-latency").style.display = state.activeSubview === "latency" ? "block" : "none";
        $("subview-iq").style.display = state.activeSubview === "iq" ? "block" : "none";
        if (state.activeSubview === "iq") drawIQShots(); else drawLatencyGantt();
      });
    });

    // Export tabs
    document.querySelectorAll("[data-export]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-export]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeExport = btn.dataset.export;
        renderExport();
      });
    });
    $("copyExportBtn").addEventListener("click", () => navigator.clipboard?.writeText($("exportCode").textContent));
    $("copyGrapeCode").addEventListener("click", () => navigator.clipboard?.writeText($("grapeSnippet").textContent));

    // GRAPE buttons
    $("runGrapeBtn").addEventListener("click", runGrape);
    $("loadGrapeBtn").addEventListener("click", () => {
      if (!state.lastGrape) return;
      state.customGrape = state.lastGrape;
      $("modeSelect").value = "single";
      $("inDuration").value = Math.round(state.lastGrape.duration_ns);
      syncSliderLabels();
      document.querySelector('[data-tab="workbench"]').click();
      runSimulation();
    });

    // Bench button
    $("runBenchBtn").addEventListener("click", runBench);

    // Interactive Bloch sphere orbit
    const bc = $("blochCanvas");
    bc.addEventListener("pointerdown", (e) => { state.draggingBloch = true; state.dragX = e.clientX; state.dragY = e.clientY; bc.setPointerCapture(e.pointerId); });
    bc.addEventListener("pointermove", (e) => {
      if (!state.draggingBloch) return;
      state.blochYaw += (e.clientX - state.dragX) * 0.012;
      state.blochPitch = Math.max(-1.45, Math.min(1.45, state.blochPitch + (e.clientY - state.dragY) * 0.012));
      state.dragX = e.clientX; state.dragY = e.clientY;
      drawBloch();
    });
    bc.addEventListener("pointerup", () => { state.draggingBloch = false; });

    // Timeline hover inspect
    const tc = $("timelineCanvas");
    tc.addEventListener("pointermove", (e) => {
      const rect = tc.getBoundingClientRect();
      state.timelineHoverX = e.clientX - rect.left;
      drawTimeline();
    });
    tc.addEventListener("pointerleave", () => {
      state.timelineHoverX = null;
      $("timelineReadout").textContent = "Hover waveform to inspect";
      drawTimeline();
    });

    window.addEventListener("resize", () => { if (state.lastRun) renderAll(); if (state.lastGrape) drawGrapeCharts(); });

    applyPreset("rabi_pi");
  }

  document.addEventListener("DOMContentLoaded", init);
})();

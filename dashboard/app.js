// ─── PREDIX-AI | Predictive Maintenance Dashboard ───────────
// app.js

// ── Global state ──────────────────────────────────────────────
let G = { df: [], machineStats: {}, selectedMachine: null };
let sensorChart, failprobChart, heatmapChart, healthDistChart;
const logLines = [];

// ── Logging ───────────────────────────────────────────────────
function log(msg, type = 'info') {
  const t = new Date().toLocaleTimeString();
  logLines.unshift(`<span class="log-${type}">[${t}] ${msg}</span>`);
  if (logLines.length > 30) logLines.pop();
  const el = document.getElementById('log-box');
  if (el) el.innerHTML = logLines.map(l => `<div class="log-entry">${l}</div>`).join('');
}

// ── File upload ───────────────────────────────────────────────
document.getElementById('csv-input').addEventListener('change', function (e) {
  const f = e.target.files[0];
  if (!f) return;
  document.getElementById('file-name-show').textContent = f.name + ' (' + (f.size / 1024).toFixed(1) + ' KB)';
  document.getElementById('file-info').style.display = 'block';
  document.getElementById('analyse-btn').disabled = false;
  window._pendingFile = f;
});

// Drag & Drop
const dz = document.getElementById('drop-zone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('drag');
  const f = e.dataTransfer.files[0];
  if (f && f.name.endsWith('.csv')) {
    document.getElementById('file-name-show').textContent = f.name;
    document.getElementById('file-info').style.display = 'block';
    document.getElementById('analyse-btn').disabled = false;
    window._pendingFile = f;
  }
});

function startAnalysis() {
  if (window._pendingFile) {
    showProgress();
    Papa.parse(window._pendingFile, {
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: r => processData(r.data)
    });
  }
}

// ── Sample data generator ─────────────────────────────────────
function loadSampleData() {
  showProgress();
  const rows = [];
  const N = 200;
  for (let i = 0; i < N; i++) {
    const mid  = Math.floor(i / 10) + 1;
    const risk = mid <= 5 ? 'low' : mid <= 15 ? 'med' : 'high';
    const spike  = Math.random() > .92;
    const base_t = risk === 'low' ? 60 : risk === 'med' ? 75 : 90;
    const base_v = risk === 'low' ? .25 : risk === 'med' ? .48 : .72;
    rows.push({
      Machine_ID:       mid,
      Temperature:      +(base_t + (Math.random() - 0.5) * 8  + (spike ? 18 : 0)).toFixed(2),
      Vibration:        +(base_v + (Math.random() - 0.5) * .06 + (spike ? .2  : 0)).toFixed(4),
      Pressure:         +(4.5    + (Math.random() - 0.5) * 1   + (risk === 'high' ? 2 : 0)).toFixed(3),
      RPM:              +(1500   + (Math.random() - 0.5) * 200).toFixed(1),
      Voltage:          +(220    + (Math.random() - 0.5) * 6).toFixed(2),
      Current:          +(12     + (Math.random() - 0.5) * 2   + (risk === 'high' ? 3 : 0)).toFixed(3),
      Operating_Hours:  +(3000   + mid * 150 + i * 2).toFixed(1),
      Load:             +(0.4    + Math.random() * .5).toFixed(3),
      Humidity:         +(55     + Math.random() * 20 - 10).toFixed(2),
      Failure_Label:    ((risk === 'high' && Math.random() > .55) || (spike && Math.random() > .5)) ? 1 : 0
    });
  }
  processData(rows);
}

// ── Progress bar ──────────────────────────────────────────────
function showProgress() {
  document.getElementById('progress-overlay').style.display = 'flex';
  animateProgress();
}

function animateProgress() {
  const steps = [
    'Parsing CSV...', 'Cleaning data...', 'Engineering features...',
    'Running ML models...', 'Detecting anomalies...', 'Calculating health scores...',
    'Generating recommendations...', 'Building dashboard...'
  ];
  let i = 0;
  const fill = document.getElementById('progress-fill');
  const step = document.getElementById('progress-step');
  const iv = setInterval(() => {
    if (i >= steps.length) { clearInterval(iv); return; }
    fill.style.width = ((i + 1) / steps.length * 100) + '%';
    step.textContent = steps[i];
    i++;
  }, 220);
}

// ── ML logic (browser simulation) ────────────────────────────
function calcFailProb(row) {
  const tp = Math.max(0, (row.Temperature - 70) / 60) * 0.38;
  const vp = Math.max(0, (row.Vibration   - 0.5) / 1.5) * 0.35;
  const pp = Math.max(0, (row.Pressure    - 5.5) / 6)   * 0.15;
  const cp = Math.max(0, (row.Current     - 16)  / 9)   * 0.12;
  return Math.min(1, tp + vp + pp + cp + (Math.random() - .5) * .06);
}

function calcAnomaly(row) {
  const z  = (row.Temperature - 68) / 15;
  const zv = (row.Vibration   - 0.38) / .25;
  return Math.min(1, Math.max(0, (Math.abs(z) + Math.abs(zv)) / 4 + Math.random() * .1));
}

function calcHealth(fp, temp, vib, pres, anom) {
  const tp  = Math.max(0, (temp - 80) / 50);
  const vp  = Math.max(0, (vib  - 0.65) / 1.35);
  const pp  = Math.max(0, (pres - 6) / 6);
  const deg = fp * .45 + tp * .2 + vp * .2 + pp * .1 + anom * .05;
  return Math.max(0, Math.round(100 - deg * 100));
}

function getStatus(h) {
  return h >= 70 ? 'Healthy' : h >= 40 ? 'Warning' : 'Critical';
}

function getRecommendations(s) {
  const recs = [];
  if (s.failProb >= .8)  recs.push({ p:'URGENT', icon:'🔴', title:'Immediate shutdown required',    detail:`Failure risk ${(s.failProb*100).toFixed(0)}% — initiate full inspection now`, cls:'rec-urgent' });
  if (s.temp    >= 100)  recs.push({ p:'URGENT', icon:'🔴', title:'Cooling system inspection',       detail:`Critical temperature ${s.temp.toFixed(1)}°C — check coolant`, cls:'rec-urgent' });
  if (s.vib     >= .9)   recs.push({ p:'HIGH',   icon:'🟠', title:'Replace motor bearings',          detail:`Severe vibration ${s.vib.toFixed(3)} — schedule within 48h`, cls:'rec-high' });
  else if (s.vib >= .65) recs.push({ p:'HIGH',   icon:'🟠', title:'Lubricate bearings',              detail:`Elevated vibration ${s.vib.toFixed(3)} — inspect for wear`, cls:'rec-high' });
  if (s.temp    >= 80 && s.temp < 100) recs.push({ p:'HIGH', icon:'🟠', title:'Check coolant levels', detail:`High temp ${s.temp.toFixed(1)}°C — clean air filters`, cls:'rec-high' });
  if (s.pres    >= 8.5)  recs.push({ p:'URGENT', icon:'🔴', title:'Pressure relief valve check',     detail:`Critical pressure ${s.pres.toFixed(2)} bar`, cls:'rec-urgent' });
  else if (s.pres >= 6)  recs.push({ p:'MEDIUM', icon:'🟡', title:'Inspect control valves',          detail:`Elevated pressure ${s.pres.toFixed(2)} bar`, cls:'rec-medium' });
  if (s.opHours >= 7500) recs.push({ p:'MEDIUM', icon:'🟡', title:'Schedule 7500-hour overhaul',     detail:`Operating hours: ${s.opHours.toFixed(0)}h`, cls:'rec-medium' });
  if (s.anom    >= .7)   recs.push({ p:'HIGH',   icon:'🟠', title:'Run full diagnostic cycle',       detail:`Anomaly score: ${s.anom.toFixed(2)} — unusual sensor pattern`, cls:'rec-high' });
  if (!recs.length)      recs.push({ p:'LOW',    icon:'🟢', title:'Continue routine monitoring',     detail:`Health ${s.health}% — next check in 7 days`, cls:'rec-low' });
  const order = { URGENT:0, HIGH:1, MEDIUM:2, LOW:3 };
  return recs.sort((a, b) => order[a.p] - order[b.p]).slice(0, 4);
}

// ── Process CSV ───────────────────────────────────────────────
function processData(rows) {
  setTimeout(() => {
    G.df = rows.filter(r => r.Machine_ID && r.Temperature);
    const machines = {};

    G.df.forEach(row => {
      const mid = row.Machine_ID;
      if (!machines[mid]) machines[mid] = { id: mid, temps:[], vibs:[], press:[], rpms:[], fps:[], anoms:[], healths:[], rows:[] };
      const fp = calcFailProb(row);
      const an = calcAnomaly(row);
      const h  = calcHealth(fp, row.Temperature, row.Vibration, row.Pressure, an);
      row._fp = fp; row._an = an; row._h = h;
      const m = machines[mid];
      m.temps.push(row.Temperature); m.vibs.push(row.Vibration);
      m.press.push(row.Pressure);    m.rpms.push(row.RPM || 1500);
      m.fps.push(fp); m.anoms.push(an); m.healths.push(h); m.rows.push(row);
    });

    const avg = a => a.reduce((s, v) => s + v, 0) / a.length;
    Object.values(machines).forEach(m => {
      m.avgTemp = avg(m.temps); m.avgVib  = avg(m.vibs);
      m.avgPres = avg(m.press); m.avgFP   = avg(m.fps);
      m.avgAnom = avg(m.anoms); m.health  = Math.round(avg(m.healths));
      m.status  = getStatus(m.health);
      m.opHours = m.rows[0].Operating_Hours || 4000;
    });

    G.machineStats = machines;
    const allMachines = Object.values(machines).sort((a, b) => a.health - b.health);
    const alerts = allMachines.filter(m => m.health < 50).length;

    document.getElementById('tb-machines').textContent = allMachines.length;
    document.getElementById('tb-records').textContent  = G.df.length;
    document.getElementById('tb-alerts').textContent   = alerts;

    log(`Loaded ${G.df.length} records across ${allMachines.length} machines`, 'info');
    log(`${alerts} machine(s) with health < 50% — check alerts`, alerts > 0 ? 'crit' : 'ok');
    allMachines.filter(m => m.avgFP > .7).forEach(m => log(`Machine ${m.id}: Fail risk ${(m.avgFP * 100).toFixed(0)}%`, 'crit'));

    renderDashboard(allMachines);

    document.getElementById('progress-overlay').style.display = 'none';
    document.getElementById('upload-section').style.display   = 'none';
    document.getElementById('dashboard').style.display        = 'flex';
    document.getElementById('back-btn').style.display         = 'flex';
  }, 1800);
}

// ── Render dashboard ──────────────────────────────────────────
function renderDashboard(machines) {
  const avg       = a => a.reduce((s, v) => s + v, 0) / a.length;
  const avgHealth = Math.round(avg(machines.map(m => m.health)));
  const avgFP     = avg(machines.map(m => m.avgFP));
  const critical  = machines.filter(m => m.status === 'Critical').length;
  const warning   = machines.filter(m => m.status === 'Warning').length;
  const healthy   = machines.filter(m => m.status === 'Healthy').length;
  const highAnom  = machines.filter(m => m.avgAnom >= .6).length;

  // KPIs
  document.getElementById('kpi-row').innerHTML = `
    <div class="kpi" style="--kpi-color:var(--cyan)"><div class="kpi-label">Fleet Health</div><div class="kpi-val">${avgHealth}%</div><div class="kpi-sub">avg across all machines</div></div>
    <div class="kpi" style="--kpi-color:var(--red)"><div class="kpi-label">Avg Fail Prob</div><div class="kpi-val">${(avgFP*100).toFixed(1)}%</div><div class="kpi-sub">fleet-wide risk</div></div>
    <div class="kpi" style="--kpi-color:var(--red)"><div class="kpi-label">Critical</div><div class="kpi-val">${critical}</div><div class="kpi-sub">machines below 40%</div></div>
    <div class="kpi" style="--kpi-color:var(--amber)"><div class="kpi-label">Warning</div><div class="kpi-val">${warning}</div><div class="kpi-sub">machines 40–70%</div></div>
    <div class="kpi" style="--kpi-color:var(--green)"><div class="kpi-label">Healthy</div><div class="kpi-val">${healthy}</div><div class="kpi-sub">machines above 70%</div></div>
    <div class="kpi" style="--kpi-color:var(--amber)"><div class="kpi-label">Anomalies</div><div class="kpi-val">${highAnom}</div><div class="kpi-sub">score ≥ 0.60</div></div>
  `;

  // Machine selector buttons
  const sel = document.getElementById('machine-selector');
  sel.innerHTML = machines.slice(0, 12).map(m =>
    `<button class="msel-btn${G.selectedMachine === m.id ? ' active' : ''}" onclick="selectMachine(${m.id})">${m.id}</button>`
  ).join('');

  G.selectedMachine = G.selectedMachine || machines[0].id;
  renderMachineDetail(G.selectedMachine);

  // Failure prob bar chart
  const sorted = [...machines].sort((a, b) => b.avgFP - a.avgFP).slice(0, 12);
  if (failprobChart) failprobChart.destroy();
  failprobChart = new Chart(document.getElementById('failprob-chart'), {
    type: 'bar',
    data: {
      labels: sorted.map(m => `M${m.id}`),
      datasets: [{
        label: 'Failure Probability %',
        data:            sorted.map(m => +(m.avgFP * 100).toFixed(1)),
        backgroundColor: sorted.map(m => m.avgFP > .6 ? 'rgba(255,59,92,.7)'  : m.avgFP > .35 ? 'rgba(255,184,0,.7)' : 'rgba(0,255,157,.5)'),
        borderColor:     sorted.map(m => m.avgFP > .6 ? '#ff3b5c' : m.avgFP > .35 ? '#ffb800' : '#00ff9d'),
        borderWidth: 1, borderRadius: 4
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#5b7a99', font: { size: 10 } }, grid: { color: '#1a2d47' } },
        y: { min: 0, max: 100, ticks: { color: '#5b7a99', font: { size: 10 }, callback: v => v + '%' }, grid: { color: '#1a2d47' } }
      }
    }
  });

  // Anomaly heatmap (bubble)
  const hmData = machines.map(m => ({ x: m.avgAnom, y: m.health, r: Math.max(5, m.avgFP * 25) }));
  if (heatmapChart) heatmapChart.destroy();
  heatmapChart = new Chart(document.getElementById('heatmap-chart'), {
    type: 'bubble',
    data: { datasets: [{
      label: 'Machines',
      data:            hmData,
      backgroundColor: machines.map(m => m.avgFP > .6 ? 'rgba(255,59,92,.6)'  : m.avgFP > .35 ? 'rgba(255,184,0,.6)' : 'rgba(0,255,157,.5)'),
      borderColor:     machines.map(m => m.avgFP > .6 ? '#ff3b5c' : m.avgFP > .35 ? '#ffb800' : '#00ff9d'),
      borderWidth: 1
    }] },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `M${machines[c.dataIndex].id} | Health:${c.raw.y}% Anom:${c.raw.x.toFixed(2)}` } } },
      scales: {
        x: { title: { display: true, text: 'Anomaly Score', color: '#5b7a99', font: { size: 10 } }, min: 0, max: 1, ticks: { color: '#5b7a99', font: { size: 9 } }, grid: { color: '#1a2d47' } },
        y: { title: { display: true, text: 'Health %',      color: '#5b7a99', font: { size: 10 } }, min: 0, max: 100, ticks: { color: '#5b7a99', font: { size: 9 } }, grid: { color: '#1a2d47' } }
      }
    }
  });

  // Health distribution donut
  const buckets = [0, 0, 0, 0, 0];
  machines.forEach(m => { buckets[Math.min(4, Math.floor(m.health / 20))]++; });
  if (healthDistChart) healthDistChart.destroy();
  healthDistChart = new Chart(document.getElementById('health-dist-chart'), {
    type: 'doughnut',
    data: {
      labels: ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%'],
      datasets: [{ data: buckets, backgroundColor: ['#ff3b5c', '#ff7a3c', '#ffb800', '#3b82f6', '#00ff9d'], borderWidth: 0, hoverOffset: 4 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false, cutout: '68%',
      plugins: { legend: { position: 'right', labels: { color: '#5b7a99', font: { size: 10 }, boxWidth: 10, padding: 8 } } }
    }
  });

  // Machine ranking table
  const tbody = document.getElementById('machine-tbody');
  tbody.innerHTML = machines.slice(0, 20).map(m => {
    const badgeCls = m.status === 'Healthy' ? 'badge-green' : m.status === 'Warning' ? 'badge-amber' : 'badge-red';
    const barColor = m.health >= 70 ? 'var(--green)' : m.health >= 40 ? 'var(--amber)' : 'var(--red)';
    return `<tr onclick="selectMachine(${m.id})" style="cursor:pointer">
      <td style="font-family:var(--mono);color:var(--cyan)">M${m.id}</td>
      <td>
        <span style="font-family:var(--mono);font-size:13px">${m.health}%</span>
        <div class="hbar-wrap" style="margin-left:6px"><div class="hbar" style="width:${m.health}%;background:${barColor}"></div></div>
      </td>
      <td style="font-family:var(--mono);color:${m.avgFP>.6?'var(--red)':m.avgFP>.35?'var(--amber)':'var(--green)'}">${(m.avgFP*100).toFixed(1)}%</td>
      <td style="font-family:var(--mono);color:${m.avgAnom>=.6?'var(--red)':m.avgAnom>=.35?'var(--amber)':'var(--muted)'}">${m.avgAnom.toFixed(2)}</td>
      <td style="font-family:var(--mono)">${m.avgTemp.toFixed(1)}</td>
      <td style="font-family:var(--mono)">${m.avgVib.toFixed(3)}</td>
      <td style="font-family:var(--mono)">${m.avgPres.toFixed(2)}</td>
      <td><span class="badge ${badgeCls}">${m.status}</span></td>
    </tr>`;
  }).join('');

  // Alerts
  const alertPanel     = document.getElementById('alerts-panel');
  const alertMachines  = machines.filter(m => m.health < 50);
  alertPanel.innerHTML = !alertMachines.length
    ? '<div style="color:var(--green);font-size:12px;padding:6px 0">✓ No critical alerts — all machines healthy</div>'
    : alertMachines.map(m => `
        <div class="alert-row">
          <div class="alert-title-row">⚠ Machine ${m.id} — Health: ${m.health}%</div>
          <div style="color:var(--muted)">Fail risk: ${(m.avgFP*100).toFixed(0)}% · Temp: ${m.avgTemp.toFixed(1)}°C · Vib: ${m.avgVib.toFixed(3)}</div>
        </div>`).join('');
}

// ── Machine detail ────────────────────────────────────────────
function selectMachine(id) {
  G.selectedMachine = id;
  document.querySelectorAll('.msel-btn').forEach(b => {
    b.classList.toggle('active', parseInt(b.textContent) === id);
  });
  renderMachineDetail(id);
}

function renderMachineDetail(id) {
  const m = G.machineStats[id];
  if (!m) return;
  document.getElementById('chart-machine-label').textContent = `M${id}`;

  const h      = m.health;
  const gColor = h >= 70 ? '#00ff9d' : h >= 40 ? '#ffb800' : '#ff3b5c';

  drawGauge(h, gColor);
  document.getElementById('gauge-num').textContent  = h + '%';
  document.getElementById('gauge-num').style.color  = gColor;
  const badgeCls = m.status === 'Healthy' ? 'badge-green' : m.status === 'Warning' ? 'badge-amber' : 'badge-red';
  document.getElementById('gauge-badge').innerHTML  = `<span class="badge ${badgeCls}" style="font-size:13px">${m.status.toUpperCase()}</span>`;
  document.getElementById('detail-fp').textContent  = (m.avgFP * 100).toFixed(1) + '%';
  document.getElementById('detail-an').textContent  = m.avgAnom.toFixed(2);

  // Sensor trend chart
  const rows   = m.rows.slice(0, 30);
  const labels = rows.map((_, i) => `R${i + 1}`);
  if (sensorChart) sensorChart.destroy();
  sensorChart = new Chart(document.getElementById('sensor-chart'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Temperature (°C)', data: rows.map(r => +r.Temperature.toFixed(1)),      borderColor: '#00d4ff', backgroundColor: 'rgba(0,212,255,.06)', tension: .4, pointRadius: 0, borderWidth: 1.5, yAxisID: 'y'  },
        { label: 'Vibration ×100',   data: rows.map(r => +(r.Vibration * 100).toFixed(2)), borderColor: '#a855f7', backgroundColor: 'rgba(168,85,247,.06)', tension: .4, pointRadius: 0, borderWidth: 1.5, yAxisID: 'y'  },
        { label: 'Fail Prob %',      data: rows.map(r => +(r._fp * 100).toFixed(1)),        borderColor: '#ff3b5c', backgroundColor: 'rgba(255,59,92,.06)',   tension: .4, pointRadius: 0, borderWidth: 1.5, yAxisID: 'y2' },
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { color: '#5b7a99', font: { size: 10 }, boxWidth: 10 } } },
      scales: {
        x:  { ticks: { color: '#5b7a99', font: { size: 9 }, maxTicksLimit: 8 }, grid: { color: '#1a2d47' } },
        y:  { ticks: { color: '#5b7a99', font: { size: 9 } }, grid: { color: '#1a2d47' }, position: 'left' },
        y2: { ticks: { color: '#5b7a99', font: { size: 9 }, callback: v => v + '%' }, grid: { display: false }, position: 'right', min: 0, max: 100 }
      }
    }
  });

  // Recommendations
  const recs = getRecommendations({ failProb: m.avgFP, temp: m.avgTemp, vib: m.avgVib, pres: m.avgPres, anom: m.avgAnom, health: m.health, opHours: m.opHours });
  document.getElementById('rec-list').innerHTML = recs.map(r => `
    <div class="rec-item ${r.cls}">
      <div class="rec-icon">${r.icon}</div>
      <div class="rec-body">
        <div class="rec-title" style="color:${r.p==='URGENT'?'var(--red)':r.p==='HIGH'?'var(--amber)':r.p==='MEDIUM'?'var(--blue)':'var(--green)'}">[${r.p}] ${r.title}</div>
        <div class="rec-detail">${r.detail}</div>
      </div>
    </div>`).join('');

  log(`Selected Machine ${id}: Health ${h}% | Fail ${(m.avgFP * 100).toFixed(0)}% | ${m.status}`, m.status === 'Critical' ? 'crit' : m.status === 'Warning' ? 'warn' : 'ok');
}

// ── Gauge canvas ──────────────────────────────────────────────
function drawGauge(score, color) {
  const canvas = document.getElementById('gauge-chart');
  const ctx    = canvas.getContext('2d');
  const W = 200, H = 120;
  ctx.clearRect(0, 0, W, H);
  const cx = 100, cy = 108, r = 82, lw = 14;
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, 0);
  ctx.lineWidth = lw; ctx.strokeStyle = '#132238'; ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, Math.PI * (1 + score / 100));
  ctx.lineWidth = lw; ctx.strokeStyle = color; ctx.lineCap = 'round'; ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, r - 20, Math.PI, Math.PI * (1 + score / 100));
  ctx.lineWidth = 4; ctx.strokeStyle = color; ctx.globalAlpha = .2; ctx.stroke();
  ctx.globalAlpha = 1;
}

// ── Back button ───────────────────────────────────────────────
function goBack() {
  document.getElementById('upload-section').style.display = 'flex';
  document.getElementById('dashboard').style.display      = 'none';
  document.getElementById('back-btn').style.display       = 'none';
  document.getElementById('file-info').style.display      = 'none';
  document.getElementById('analyse-btn').disabled         = true;
  window._pendingFile = null;
  G = { df: [], machineStats: {}, selectedMachine: null };
}

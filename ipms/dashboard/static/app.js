(() => {
'use strict';
/* IPMS dashboard - vanilla JS. All server-provided strings pass through esc() before reaching the DOM. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const VIT = {
  hr:{label:'Heart rate',unit:'bpm',dec:0}, spo2:{label:'SpO₂',unit:'%',dec:0},
  sbp:{label:'Systolic BP',unit:'mmHg',dec:0}, dbp:{label:'Diastolic BP',unit:'mmHg',dec:0},
  temp:{label:'Temperature',unit:'°C',dec:1}, glucose:{label:'Glucose',unit:'mg/dL',dec:0}};
const ORDER = {Critical:0, Warning:1, 'No signal':2, 'Insufficient data':2, Normal:3};
const store = {
  get(k){ try { return sessionStorage.getItem(k); } catch { return null; } },
  set(k,v){ try { sessionStorage.setItem(k,v); } catch {} },
  del(k){ try { sessionStorage.removeItem(k); } catch {} },
  pget(k){ try { return localStorage.getItem(k); } catch { return null; } },
  pset(k,v){ try { localStorage.setItem(k,v); } catch {} }
};
const S = {token:null, user:null, patients:[], alerts:[], sel:null, hours:6, detail:null, charts:{}, table:false,
           timer:null, railSig:'', seenCrit:new Set(), sound:false, busy:false};

/* ---------- helpers ---------- */
const fmtT = ms => new Date(ms).toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit'});
const fmtTS = iso => iso ? new Date(iso).toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit',second:'2-digit'}) : '–';
const fmtDT = iso => iso ? new Date(iso).toLocaleString('en-GB',{day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit',second:'2-digit'}) : '–';
const num = (x, d=0) => (x === null || x === undefined || Number.isNaN(x)) ? '–' : Number(x).toFixed(d);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const statusKey = s => (s === 'No signal' || s === 'Insufficient data') ? 'nosig' : s;
const glyph = s => `<span class="glyph ${esc(statusKey(s) === 'nosig' ? 'nosig' : s)}" aria-hidden="true"></span>`;
const badge = s => `<span class="badge ${esc(statusKey(s))}">${glyph(s)}${esc(s)}</span>`;
function levelFor(v, x, th) {
  if (x === null || x === undefined || !th) return null;
  const t = th[v]; if (!t) return null;
  if ((t.crit_low != null && x <= t.crit_low) || (t.crit_high != null && x >= t.crit_high)) return 'Critical';
  if ((t.warn_low != null && x <= t.warn_low) || (t.warn_high != null && x >= t.warn_high)) return 'Warning';
  return 'Normal';
}

async function api(path, opt = {}) {
  const h = {...(opt.headers || {})};
  if (S.token) h.Authorization = 'Bearer ' + S.token;
  const o = {...opt, headers: h};
  if (opt.json !== undefined) { h['Content-Type'] = 'application/json'; o.body = JSON.stringify(opt.json); delete o.json; }
  const r = await fetch('/api' + path, o);
  if (r.status === 401 && S.token) { logout('Your session has ended. Sign in again.'); throw new Error('Session ended'); }
  const data = await r.json().catch(() => null);
  if (!r.ok) {
    const d = data && data.detail;
    const e = new Error(typeof d === 'string' ? d : (d && d.message) || 'Request failed');
    e.status = r.status; e.problems = d && d.problems; throw e;
  }
  return data;
}

/* ---------- theme, sound, dialogs ---------- */
function applyTheme(t) {
  document.documentElement.dataset.theme = t; store.pset('ipms-theme', t);
  $('#themeBtn').textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
  if (S.user && S.user.role === 'clinician' && S.detail) { destroyCharts(); buildDetailShell(); updateDetail(); }
  if (S.user && S.user.role === 'patient') pollPatient();
}
function beep() {
  if (!S.sound) return;
  try {
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    [0, .28].forEach(t => { const o = ac.createOscillator(), g = ac.createGain(); o.frequency.value = 880; o.connect(g); g.connect(ac.destination);
      g.gain.setValueAtTime(.12, ac.currentTime + t); g.gain.exponentialRampToValueAtTime(.0001, ac.currentTime + t + .22); o.start(ac.currentTime + t); o.stop(ac.currentTime + t + .24); });
  } catch {}
}
function openDialog(title, bodyHtml, footHtml = '') {
  const d = $('#dlg');
  d.innerHTML = `<div class="dh"><h3>${esc(title)}</h3><button class="btn small" id="dlgClose" aria-label="Close dialog">Close</button></div><div class="db">${bodyHtml}</div>${footHtml ? `<div class="df">${footHtml}</div>` : ''}`;
  $('#dlgClose', d).onclick = () => d.close();
  if (!d.open) d.showModal();
  return d;
}

/* ---------- auth ---------- */
async function login(username, password) {
  const body = new URLSearchParams({username, password});
  const r = await fetch('/api/auth/login', {method:'POST', body});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Sign-in failed');
  S.token = data.access_token; store.set('ipms-token', S.token); S.user = data.user; start();
}
function logout(msg) {
  clearInterval(S.timer); S.timer = null; destroyCharts();
  S.token = null; S.user = null; S.sel = null; S.detail = null; S.patients = []; S.railSig = ''; store.del('ipms-token');
  $('#app').classList.add('hidden'); $('#login').classList.remove('hidden');
  $('#loginErr').textContent = msg || ''; $('#p').value = '';
}
$('#loginForm').addEventListener('submit', async e => {
  e.preventDefault(); $('#loginErr').textContent = '';
  try { await login($('#u').value.trim(), $('#p').value); } catch (err) { $('#loginErr').textContent = err.message; }
});
$$('[data-demo]').forEach(b => b.addEventListener('click', () => { $('#u').value = b.dataset.demo; $('#p').value = 'Demo-Passw0rd!'; $('#p').focus(); }));
$('#logoutBtn').onclick = () => logout();
$('#themeBtn').onclick = () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
$('#soundBtn').onclick = () => { S.sound = !S.sound; $('#soundBtn').setAttribute('aria-pressed', S.sound); $('#soundBtn').textContent = 'Alert tone: ' + (S.sound ? 'on' : 'off'); if (S.sound) beep(); };
$('#modelBtn').onclick = showModelCard;

function start() {
  $('#login').classList.add('hidden'); $('#app').classList.remove('hidden');
  const u = S.user;
  $('#who').textContent = `${u.display_name || u.username}`;
  $('#roleLabel').textContent = u.role === 'clinician' ? 'Clinician' : u.role === 'admin' ? 'Administration' : 'My health';
  $('#modelBtn').classList.toggle('hidden', u.role === 'patient');
  if (u.role === 'clinician') clinicianInit(); else if (u.role === 'admin') adminInit(); else patientInit();
}

/* =====================================================================================
   CLINICIAN
   ===================================================================================== */
function clinicianInit() {
  $('#view').innerHTML = `<div class="shell"><aside class="rail" id="rail" aria-label="Your patients"></aside>
    <main class="main"><div id="alertbar" class="alertbar" aria-label="Open alerts"></div><div id="detail"></div></main></div>`;
  pollClinician(true);
  S.timer = setInterval(() => pollClinician(false), 3000);
}
async function pollClinician(first) {
  if (S.busy) return; S.busy = true;
  try {
    const [patients, alerts] = await Promise.all([api('/patients'), api('/alerts?status=open')]);
    S.patients = patients.sort((a, b) => (ORDER[a.status] - ORDER[b.status]) || a.patient_id.localeCompare(b.patient_id));
    S.alerts = alerts; $('#who').textContent = S.user.display_name || S.user.username;
    renderRail(); renderAlertBar(); notifyNewCritical(alerts);
    if (first && !S.sel && S.patients.length) { S.busy = false; await selectPatient(S.patients[0].patient_id); return; }
    if (S.sel) await loadDetail(false);
  } catch (e) {
    if (e.message !== 'Session ended') $('#who').textContent = 'Connection lost – showing last data, retrying…';
  } finally { S.busy = false; }
}
function notifyNewCritical(alerts) {
  let fresh = false;
  alerts.filter(a => a.kind === 'CRITICAL').forEach(a => {
    if (!S.seenCrit.has(a.id)) { if (S.seenCrit.size || S.firstDone) { fresh = true; $('#live').textContent = `Critical alert for patient ${a.patient_id}`; } S.seenCrit.add(a.id); }
  });
  S.firstDone = true; if (fresh) beep();
}
function renderRail() {
  const sig = JSON.stringify(S.patients.map(p => [p.patient_id, p.status, p.last_seen, p.open_alerts, p.latest && p.latest.id])) + S.sel;
  if (sig === S.railSig) return; S.railSig = sig;
  const c = {Critical:0, Warning:0, Normal:0, none:0};
  S.patients.forEach(p => { if (p.status === 'Critical') c.Critical++; else if (p.status === 'Warning') c.Warning++; else if (p.status === 'Normal') c.Normal++; else c.none++; });
  const rows = S.patients.map(p => {
    const l = p.latest || {};
    const bp = l.sbp != null ? `${num(l.sbp)}/${num(l.dbp)}` : '–';
    return `<button class="prow s-${esc(statusKey(p.status))}" data-pid="${esc(p.patient_id)}" ${p.patient_id === S.sel ? 'aria-current="true"' : ''}>
      ${glyph(p.status)}<span class="id">${esc(p.patient_id)} <span class="muted" style="font-weight:400;font-size:13px">${esc(p.status)}</span></span><span class="when">${p.last_seen ? fmtTS(p.last_seen) : 'no data'}</span>
      <span class="meta"><span class="chip ${esc(p.risk)}">${esc(p.risk)} risk</span><span class="vals">HR <b>${num(l.hr)}</b></span><span class="vals">SpO₂ <b>${num(l.spo2)}</b></span><span class="vals">BP <b>${bp}</b></span><span class="vals">T <b>${num(l.temp,1)}</b></span></span></button>`;
  }).join('');
  $('#rail').innerHTML = `<h3>Your patients (${S.patients.length})</h3>
    <div class="counts"><span class="count crit">${c.Critical} critical</span><span class="count warn">${c.Warning} warning</span><span class="count none">${c.none} no signal</span><span class="count ok">${c.Normal} normal</span></div>${rows || '<div class="empty" style="margin:12px">No patients are assigned to you.</div>'}`;
  $$('.prow').forEach(b => b.onclick = () => selectPatient(b.dataset.pid));
}
function renderAlertBar() {
  const list = S.alerts.slice(0, 6);
  const more = S.alerts.length - list.length;
  $('#alertbar').innerHTML = list.map(a => {
    const v = Object.entries(a.vitals || {}).filter(([k]) => ['hr','spo2','sbp','dbp','temp','glucose'].includes(k)).map(([k, x]) => `${(VIT[k].label)} ${num(x, VIT[k].dec)}`).join(' · ');
    const title = a.kind === 'CRITICAL' ? 'CRITICAL' : a.kind === 'WARNING' ? 'Warning' : a.kind === 'SENSOR_FAULT' ? 'Sensor fault' : 'Signal lost';
    return `<div class="alert ${esc(a.severity)}" role="${a.severity === 'critical' ? 'alert' : 'status'}">
      ${glyph(a.severity === 'critical' ? 'Critical' : a.severity === 'warning' ? 'Warning' : 'No signal')}
      <div><span class="vit">${esc(a.patient_id)} – ${title}</span> <span class="muted">at ${fmtTS(a.ts)}${a.delayed ? ' (delivered late)' : ''}${a.repeat_count > 1 ? ` · ${a.repeat_count} readings` : ''}</span><br>
      ${v ? `<span>${esc(v)}</span><br>` : `<span>${esc(a.message)}</span><br>`}
      ${(a.reasons || []).slice(0, 2).map(r => `<span class="muted">${esc(r)}</span>`).join('<br>')}</div>
      <div class="actions"><button class="btn small" data-open="${esc(a.patient_id)}">Open patient</button><button class="btn small primary" data-ack="${a.id}">Acknowledge</button></div></div>`;
  }).join('') + (more > 0 ? `<div class="muted">and ${more} more open notice${more > 1 ? 's' : ''}</div>` : '');
  $$('[data-open]').forEach(b => b.onclick = () => selectPatient(b.dataset.open));
  $$('[data-ack]').forEach(b => b.onclick = async () => { b.disabled = true; try { await api(`/alerts/${b.dataset.ack}/ack`, {method:'POST'}); S.railSig = ''; pollClinician(false); } catch (e) { alert(e.message); b.disabled = false; } });
}

async function selectPatient(pid) {
  S.sel = pid; S.railSig = ''; S.detail = null; destroyCharts(); renderRail();
  $('#detail').innerHTML = '<div class="empty">Loading patient…</div>';
  await loadDetail(true);
  const el = $('#detail'); if (window.innerWidth < 900) el.scrollIntoView({behavior:'smooth'});
}
async function loadDetail(first) {
  const pid = S.sel; if (!pid) return;
  const [sum, rd, al] = await Promise.all([api(`/patients/${pid}/summary`), api(`/patients/${pid}/readings?hours=${S.hours}`), api(`/patients/${pid}/alerts?limit=40`)]);
  if (pid !== S.sel) return;
  S.detail = {sum, rd, al};
  if (first || !$('#d-charts')) buildDetailShell();
  updateDetail();
}

const CHARTS = [
  {key:'hr', title:'Heart rate (bpm)', series:['hr']},
  {key:'spo2', title:'Blood oxygen SpO₂ (%)', series:['spo2']},
  {key:'bp', title:'Blood pressure (mmHg)', series:['sbp','dbp'], bands:'sbp'},
  {key:'temp', title:'Temperature (°C)', series:['temp']},
  {key:'glucose', title:'Blood glucose (mg/dL)', series:['glucose'], diabeticOnly:true}];

function buildDetailShell() {
  const sum = S.detail.sum;
  const defs = CHARTS.filter(c => !c.diabeticOnly || sum.diabetic);
  $('#detail').innerHTML = `
    <div class="phead" id="d-head"></div>
    <div id="d-why"></div>
    <div class="tiles" id="d-tiles"></div>
    <div class="toolbar" role="group" aria-label="Chart options">
      <strong>Trend window</strong>
      ${[1,6,12,24].map(h => `<button class="btn small" data-h="${h}" aria-pressed="${h === S.hours}">${h} h</button>`).join('')}
      <span class="spacer"></span>
      <button class="btn small" id="tblBtn" aria-pressed="${S.table}">Data table</button>
      <button class="btn small" id="thrBtn">Alert thresholds…</button>
    </div>
    <div class="charts" id="d-charts" ${S.table ? 'hidden' : ''}>${defs.map(d => `<div class="chartcard"><h3>${d.title}</h3>
      <div class="legend">${d.series.length > 1 ? '<span>Systolic</span><span class="dia">Diastolic</span>' : ''}<span class="zw">Warning zone</span><span class="zc">Critical zone</span></div>
      <div class="chartwrap"><canvas id="c-${d.key}" role="img" aria-label="${esc(d.title)} trend chart"></canvas></div></div>`).join('')}</div>
    <p class="muted" id="d-note" ${S.table ? 'hidden' : ''} style="margin:-6px 0 16px;font-size:13px">Gaps in a line mean the sensor sent no valid data (never assumed normal). Hollow red markers are values held back as possible artefacts. Dashed red lines mark critical alerts.</p>
    <div id="d-table" ${S.table ? '' : 'hidden'}></div>
    <div class="panel"><h3 style="margin-bottom:8px">Alert history</h3><div id="d-alerts"></div></div>`;
  $$('[data-h]').forEach(b => b.onclick = () => { S.hours = +b.dataset.h; $$('[data-h]').forEach(x => x.setAttribute('aria-pressed', +x.dataset.h === S.hours)); loadDetail(false); });
  $('#tblBtn').onclick = () => { S.table = !S.table; $('#tblBtn').setAttribute('aria-pressed', S.table); $('#d-charts').hidden = S.table; $('#d-note').hidden = S.table; $('#d-table').hidden = !S.table; updateDetail(); };
  $('#thrBtn').onclick = openThresholds;
  defs.forEach(buildChart);
}
function destroyCharts() { Object.values(S.charts).forEach(c => { try { c.destroy(); } catch {} }); S.charts = {}; }

const bandsPlugin = {id:'bands', beforeDatasetsDraw(chart, _a, opt) {
  const th = opt && opt.th; if (!th) return;
  const {ctx, chartArea:A, scales:{y}} = chart; if (!A) return;
  const px = v => Math.max(A.top, Math.min(A.bottom, y.getPixelForValue(v)));
  const fill = (v1, v2, col) => { const a = px(v1), b = px(v2); ctx.fillStyle = col; ctx.fillRect(A.left, Math.min(a, b), A.right - A.left, Math.abs(a - b)); };
  const W = css('--band-warn'), C = css('--band-crit'), lo = y.min, hi = y.max;
  ctx.save();
  if (th.crit_low != null) fill(lo, th.crit_low, C);
  if (th.crit_low != null && th.warn_low != null) fill(th.crit_low, th.warn_low, W); else if (th.warn_low != null) fill(lo, th.warn_low, W);
  if (th.crit_high != null) fill(th.crit_high, hi, C);
  if (th.crit_high != null && th.warn_high != null) fill(th.warn_high, th.crit_high, W); else if (th.warn_high != null) fill(th.warn_high, hi, W);
  ctx.restore();
}};
const alertMarkPlugin = {id:'alertmarks', afterDatasetsDraw(chart, _a, opt) {
  const t = (opt && opt.times) || []; const {ctx, chartArea:A, scales:{x}} = chart; if (!A) return;
  ctx.save(); ctx.strokeStyle = css('--crit'); ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
  t.forEach(ms => { const px = x.getPixelForValue(ms); if (px >= A.left && px <= A.right) { ctx.beginPath(); ctx.moveTo(px, A.top); ctx.lineTo(px, A.bottom); ctx.stroke(); } });
  ctx.restore();
}};
function buildChart(def) {
  const series = css('--series'), ink2 = css('--ink2'), grid = css('--grid');
  const ds = def.series.map((k, i) => ({label: VIT[k].label, data: [], parsing: false, borderColor: series, backgroundColor: series, borderWidth: i ? 1.6 : 2.2,
    borderDash: i ? [5, 4] : [], tension: 0, spanGaps: false, pointRadius: c => c.raw && c.raw.f ? 5 : 0, pointHoverRadius: 5,
    pointBackgroundColor: c => c.raw && c.raw.f ? 'transparent' : series, pointBorderColor: c => c.raw && c.raw.f ? css('--crit') : series, pointBorderWidth: 2}));
  S.charts[def.key] = new Chart($('#c-' + def.key).getContext('2d'), {type:'line', data:{datasets: ds}, plugins:[bandsPlugin, alertMarkPlugin],
    options:{animation:false, responsive:true, maintainAspectRatio:false, interaction:{mode:'index', intersect:false},
      scales:{x:{type:'linear', ticks:{callback: v => fmtT(v), maxTicksLimit:7, color: ink2}, grid:{color: grid}},
              y:{ticks:{color: ink2}, grid:{color: grid}}},
      plugins:{legend:{display:false}, bands:{}, alertmarks:{},
        tooltip:{callbacks:{title: it => fmtDT(new Date(it[0].parsed.x).toISOString()),
          label: c => { const f = c.raw && c.raw.f ? `  (${c.raw.f})` : ''; return `${c.dataset.label}: ${c.parsed.y == null ? 'no data' : c.parsed.y}${f}`; }}}}}});
}
function updateDetail() {
  const {sum, rd, al} = S.detail; const th = sum.thresholds; const latest = sum.latest;
  /* header */
  $('#d-head').innerHTML = `<h2>${esc(sum.patient_id)}</h2>${badge(sum.status)}<span class="chip ${esc(sum.risk)}">${esc(sum.risk)} risk</span>
    <span class="chip">Age ${esc(sum.age_band)}</span>${sum.conditions.map(c => `<span class="chip">${esc(c)}</span>`).join('')}
    ${sum.custom_thresholds ? '<span class="chip" style="border-color:var(--accent);color:var(--accent)">Personalised thresholds</span>' : ''}
    <span class="spacer"></span><span class="muted">Last reading ${sum.last_seen ? fmtDT(sum.last_seen) : 'none'}</span>`;
  /* why flagged */
  const reasons = (latest && latest.reasons) || [];
  const pr = latest && latest.proba ? `<div class="muted" style="margin-top:6px">Model confidence – Normal ${(latest.proba[0]*100).toFixed(0)}% · Warning ${(latest.proba[1]*100).toFixed(0)}% · Critical ${(latest.proba[2]*100).toFixed(0)}%</div>` : '';
  $('#d-why').innerHTML = `<div class="panel why"><h3>${sum.status === 'Normal' ? 'Latest reading: no concerns' : sum.status === 'No signal' ? 'No recent data – patient is not assumed normal' : 'Why this status'}</h3>
    ${reasons.length ? `<ul>${reasons.map(r => `<li>${esc(r)}</li>`).join('')}</ul>` : '<span class="muted">Nothing to report on the latest reading.</span>'}${pr}</div>`;
  /* tiles */
  const L = latest || {}; const fl = L.flags || {}; const st = sum.stats_24h || {};
  const spark = (k) => {
    const v = rd.slice(-72).map(r => r[k]).filter(x => x != null);
    if (v.length < 3) return '';
    const lo = Math.min(...v), hi = Math.max(...v), rg = (hi - lo) || 1;
    const P = v.map((y, i) => [(i / (v.length - 1)) * 84, 4 + (1 - (y - lo) / rg) * 26]);
    const last = P[P.length - 1];
    return `<svg class="spark" viewBox="0 0 84 34" aria-hidden="true"><polyline points="${P.map(q => q[0].toFixed(1) + ',' + q[1].toFixed(1)).join(' ')}"/><circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="2.6"/></svg>`;
  };
  const tile = (v, val, unitOverride) => {
    const bad = fl[v] === 'suspect' || fl[v] === 'invalid' || fl[v] === 'missing' || val == null;
    const lvl = bad ? null : levelFor(v === 'bp' ? 'sbp' : v, val, th);
    const slope = st[v] && st[v].slope_per_hour_6h != null ? st[v].slope_per_hour_6h : null;
    const tr = bad ? `<span>${fl[v] ? esc(fl[v]) : 'no data'}</span>` : slope != null ? `${slope > 0 ? '▲' : '▼'} ${slope > 0 ? '+' : ''}${slope.toFixed(VIT[v].dec ? 2 : 1)} ${VIT[v].unit}/h (6 h)` : '';
    return `<div class="tile ${bad ? 'miss' : lvl || ''}">${bad ? '' : spark(v)}<div class="k">${VIT[v].label}</div><div class="v">${bad ? '–' : num(val, VIT[v].dec)}<small>${VIT[v].unit}</small></div><div class="tr">${tr}</div></div>`;
  };
  const bpBad = L.sbp == null; const bpL = bpBad ? null : levelFor('sbp', L.sbp, th) === 'Critical' || levelFor('dbp', L.dbp, th) === 'Critical' ? 'Critical' : (levelFor('sbp', L.sbp, th) === 'Warning' || levelFor('dbp', L.dbp, th) === 'Warning') ? 'Warning' : 'Normal';
  $('#d-tiles').innerHTML = tile('hr', L.hr) + tile('spo2', L.spo2) +
    `<div class="tile ${bpBad ? 'miss' : bpL}">${bpBad ? '' : spark('sbp')}<div class="k">Blood pressure</div><div class="v">${bpBad ? '–' : num(L.sbp) + '/' + num(L.dbp)}<small>mmHg</small></div><div class="tr">${bpBad ? 'no data' : (st.sbp && st.sbp.slope_per_hour_6h != null ? `${st.sbp.slope_per_hour_6h > 0 ? '▲' : '▼'} ${st.sbp.slope_per_hour_6h.toFixed(1)} mmHg/h (6 h)` : '')}</div></div>` +
    tile('temp', L.temp) + (sum.diabetic ? tile('glucose', L.glucose) : '');
  /* charts */
  /* a long silence is drawn as a break in the line, never interpolated as if the patient were stable */
  const dts = rd.slice(1).map((r, i) => Date.parse(r.ts) - Date.parse(rd[i].ts)).filter(d => d > 0).sort((a, b) => a - b);
  const gapMs = dts.length ? Math.max(dts[Math.floor(dts.length / 2)] * 4, 1000) : Infinity;
  const pts = (k) => { const out = [];
    rd.forEach((r, i) => { const x = Date.parse(r.ts);
      if (i && x - Date.parse(rd[i - 1].ts) > gapMs) out.push({x: x - 1, y: null, f: null});
      out.push({x, y: r[k], f: (r.flags && (r.flags[k] === 'suspect' || r.flags[k] === 'confirmed')) ? r.flags[k] : null}); });
    return out; };
  const critTimes = al.filter(a => a.kind === 'CRITICAL').map(a => Date.parse(a.ts));
  const xmax = rd.length ? Date.parse(rd[rd.length - 1].ts) : Date.now(), xmin = xmax - S.hours * 3600e3;
  CHARTS.forEach(def => {
    const ch = S.charts[def.key]; if (!ch) return;
    def.series.forEach((k, i) => { ch.data.datasets[i].data = pts(k); });
    const bk = def.bands || def.series[0]; const t = th[bk];
    const vals = def.series.flatMap(k => rd.map(r => r[k])).filter(v => v != null);
    const tvals = t ? [t.crit_low, t.warn_low, t.warn_high, t.crit_high].filter(v => v != null) : [];
    const all = vals.concat(tvals); let lo = Math.min(...all), hi = Math.max(...all);
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (def.key === 'spo2') hi = Math.max(hi, 100);
    const pad = (hi - lo) * .06 || 1; ch.options.scales.y.min = lo - pad; ch.options.scales.y.max = Math.min(def.key === 'spo2' ? 101 : Infinity, hi + pad);
    ch.options.scales.x.min = xmin; ch.options.scales.x.max = xmax;
    ch.options.plugins.bands.th = t; ch.options.plugins.alertmarks.times = critTimes; ch.update('none');
  });
  /* table view */
  if (S.table) {
    const rows = rd.slice(-60).reverse().map(r => `<tr><td>${fmtTS(r.ts)}</td><td class="${r.flags.hr ? 'flag' : ''}">${num(r.hr)}</td><td class="${r.flags.spo2 ? 'flag' : ''}">${num(r.spo2)}</td>
      <td class="${r.flags.sbp ? 'flag' : ''}">${num(r.sbp)}/${num(r.dbp)}</td><td class="${r.flags.temp ? 'flag' : ''}">${num(r.temp, 1)}</td>${sum.diabetic ? `<td>${num(r.glucose)}</td>` : ''}
      <td>${esc(r.status)}${r.late ? ' (late)' : ''}</td><td class="flag">${esc(Object.entries(r.flags).map(([k, v]) => k + ':' + v).join(' '))}</td></tr>`).join('');
    $('#d-table').innerHTML = `<div class="tablewrap" style="margin-bottom:16px"><table><caption class="sr">Most recent readings</caption><thead><tr><th>Time</th><th>HR</th><th>SpO₂</th><th>BP</th><th>Temp</th>${sum.diabetic ? '<th>Glucose</th>' : ''}<th>Status</th><th>Data quality</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }
  /* alert history */
  $('#d-alerts').innerHTML = al.length ? `<div class="tablewrap"><table><thead><tr><th>Time</th><th>Type</th><th>Detail</th><th>Status</th></tr></thead><tbody>${al.map(a => `<tr>
    <td>${fmtDT(a.ts)}</td><td class="sev-${esc(a.severity)}">${esc(a.kind.replace('_', ' ').toLowerCase())}</td>
    <td>${esc(a.message)}${a.delayed ? ' <em>(delivered late)</em>' : ''}</td><td>${esc(a.status)}${a.ack_by ? ' by ' + esc(a.ack_by) : ''}</td></tr>`).join('')}</tbody></table></div>`
    : '<span class="muted">No alerts recorded for this patient yet.</span>';
}

/* ---------- threshold editor (requirement 10) ---------- */
async function openThresholds() {
  const pid = S.sel; const sum = S.detail.sum;
  let t; try { t = await api(`/patients/${pid}/thresholds`); } catch (e) { alert(e.message); return; }
  const vs = ['hr', 'spo2', 'sbp', 'dbp', 'temp', 'glucose'].filter(v => v !== 'glucose' || sum.diabetic);
  const F = ['crit_low', 'warn_low', 'warn_high', 'crit_high'];
  const head = `<tr><th>Vital</th><th>Critical low</th><th>Warning low</th><th>Warning high</th><th>Critical high</th></tr>`;
  const rows = vs.map(v => `<tr class="thr"><td class="name">${VIT[v].label}<div class="hint">${VIT[v].unit}; allowed ${t.envelope[v][0]}–${t.envelope[v][1]}</div></td>
    ${F.map(f => `<td><input type="number" step="any" data-v="${v}" data-f="${f}" value="${t.effective[v][f] ?? ''}" aria-label="${VIT[v].label} ${f.replace('_', ' ')}"><div class="hint">default ${t.defaults[v][f] ?? 'none'}</div></td>`).join('')}</tr>`).join('');
  const d = openDialog(`Alert thresholds – ${pid}`, `<p class="muted" style="margin-top:0">Personalise limits only where clinically appropriate (for example a COPD target of 88–92% SpO₂). Values must stay inside the safe envelope; every change is recorded with your reason.</p>
    <div class="tablewrap"><table class="thr"><thead>${head}</thead><tbody>${rows}</tbody></table></div>
    <div class="field" style="margin-top:14px"><label for="thrReason">Clinical reason (required, at least 10 characters)</label><textarea id="thrReason" rows="2"></textarea></div>
    <div id="thrErr" class="err" role="alert"></div>`,
    `<button class="btn" id="thrReset">Reset all to defaults</button><button class="btn primary" id="thrSave">Save thresholds</button>`);
  $('#thrReset', d).onclick = async () => { try { for (const v of vs) await api(`/patients/${pid}/thresholds/${v}`, {method:'DELETE'}); d.close(); await loadDetail(false); } catch (e) { $('#thrErr', d).textContent = e.message; } };
  $('#thrSave', d).onclick = async () => {
    const changes = {};
    vs.forEach(v => { const o = {}; let ch = false; F.forEach(f => { const el = $(`[data-v="${v}"][data-f="${f}"]`, d); const nv = el.value === '' ? null : Number(el.value); if (nv !== (t.effective[v][f] ?? null)) { o[f] = nv; ch = true; } }); if (ch) changes[v] = o; });
    if (!Object.keys(changes).length) { $('#thrErr', d).textContent = 'Nothing has changed.'; return; }
    try { await api(`/patients/${pid}/thresholds`, {method:'PUT', json:{thresholds: changes, reason: $('#thrReason', d).value.trim()}}); d.close(); S.railSig = ''; await loadDetail(false); }
    catch (e) { $('#thrErr', d).innerHTML = esc(e.message) + (e.problems ? '<ul>' + e.problems.map(p => `<li>${esc(p)}</li>`).join('') + '</ul>' : ''); }
  };
}

/* ---------- model card ---------- */
async function showModelCard() {
  try {
    const m = await api('/model/info'); const c = m.card || {}; const r = c.results || {};
    const rows = Object.entries(r).map(([n, x]) => { const k = x.test.per_class.Critical;
      return `<tr${n === c.chosen ? ' style="font-weight:700"' : ''}><td>${esc(n)}${n === c.chosen ? ' (deployed)' : ''}</td><td>${x.test.accuracy.toFixed(3)}</td><td>${x.test.macro_f1.toFixed(3)}</td><td>${k.precision.toFixed(2)}</td><td>${k.recall.toFixed(2)}</td><td>${x.alert.episode_sensitivity.toFixed(2)}</td><td>${x.alert.false_alerts_per_patient_day.toFixed(2)}</td></tr>`; }).join('');
    const cm = c.chosen && r[c.chosen] ? r[c.chosen].test.confusion_matrix : null; const N = ['Normal', 'Warning', 'Critical'];
    openDialog('Model card', `<p><strong>${esc(m.name)}</strong> v${esc(m.version)} · ${m.available ? 'active' : 'UNAVAILABLE – running on threshold rules only'}</p>
      <p class="muted">${esc(c.intended_use || '')}</p>
      <h3 style="margin:14px 0 6px">Held-out performance (unseen synthetic patients)</h3>
      <div class="tablewrap"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Critical precision</th><th>Critical recall</th><th>Episode sensitivity</th><th>False alerts / patient-day</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${cm ? `<h3 style="margin:14px 0 6px">Confusion matrix (rows = actual)</h3><div class="cm"><div></div>${N.map(n => `<div class="h">${n}</div>`).join('')}${cm.map((row, i) => `<div class="h">${N[i]}</div>${row.map(x => `<div style="background:var(--panel2)">${x}</div>`).join('')}`).join('')}</div>` : ''}
      <h3 style="margin:14px 0 6px">Known limitations</h3><ul>${(c.limitations || []).map(l => `<li>${esc(l)}</li>`).join('')}</ul>`);
  } catch (e) { alert(e.message); }
}

/* =====================================================================================
   ADMIN  (administrative metadata only - no vital signs)
   ===================================================================================== */
function adminInit() {
  $('#view').innerHTML = `<div class="main" style="max-width:1100px;margin:0 auto"><h2 style="margin-bottom:12px">Administration</h2>
    <div class="tabs" role="tablist">${[['ov','Overview'],['us','Users'],['as','Assignments'],['au','Audit log'],['dr','Data rights']].map(([k, n], i) => `<button role="tab" data-tab="${k}" aria-selected="${i === 0}">${n}</button>`).join('')}</div><div id="tab"></div></div>`;
  $$('[data-tab]').forEach(b => b.onclick = () => { $$('[data-tab]').forEach(x => x.setAttribute('aria-selected', x === b)); adminTab(b.dataset.tab); });
  adminTab('ov');
}
async function adminTab(k) {
  const el = $('#tab'); el.innerHTML = '<div class="empty">Loading…</div>';
  try {
    if (k === 'ov') {
      const o = await api('/admin/overview');
      el.innerHTML = `<div class="grid2"><div class="panel"><div class="muted">Patients</div><div class="stat">${o.patients}</div></div><div class="panel"><div class="muted">Stored readings</div><div class="stat">${o.readings.toLocaleString()}</div></div>
        <div class="panel"><div class="muted">Open critical alerts</div><div class="stat">${o.open_critical_alerts}</div></div><div class="panel"><div class="muted">ML model</div><div class="stat" style="font-size:20px">${esc(o.model.name)} v${esc(o.model.version)}</div><span class="muted">${o.model.available ? 'active' : 'unavailable – rules only'}</span></div></div>
        <div class="panel"><h3>Unassigned patients</h3>${o.unassigned_patients.length ? `<p class="err">${o.unassigned_patients.map(esc).join(', ')} have no clinician – critical alerts cannot be delivered. Assign them now.</p>` : '<p class="muted">Every patient has an assigned clinician.</p>'}</div>
        <p class="muted">Administrators manage accounts, assignments and retention. By design they cannot see patients’ vital signs (data minimisation).</p>`;
    } else if (k === 'us') {
      const u = await api('/admin/users');
      el.innerHTML = `<div class="grid2"><div class="panel"><h3>Accounts</h3><div class="tablewrap"><table><thead><tr><th>User</th><th>Role</th><th>Patient</th></tr></thead><tbody>${u.map(x => `<tr><td>${esc(x.username)}</td><td>${esc(x.role)}</td><td>${esc(x.patient_id || '')}</td></tr>`).join('')}</tbody></table></div></div>
        <form class="panel" id="newUser"><h3 style="margin-bottom:10px">Add account</h3>
        <div class="field"><label for="nu">Username</label><input id="nu" required pattern="[a-z0-9._\\-]{3,32}"></div>
        <div class="field"><label for="np">Password (10+ characters, mixed case, a digit)</label><input id="np" type="password" required></div>
        <div class="field"><label for="nr">Role</label><select id="nr"><option>clinician</option><option>patient</option><option>admin</option></select></div>
        <div class="field"><label for="npid">Patient ID (patient accounts only)</label><input id="npid" placeholder="P-0001"></div>
        <div id="nerr" class="err" role="alert"></div><button class="btn primary">Create account</button></form></div>`;
      $('#newUser').onsubmit = async e => { e.preventDefault(); try { await api('/admin/users', {method:'POST', json:{username: $('#nu').value, password: $('#np').value, role: $('#nr').value, patient_id: $('#npid').value || null}}); adminTab('us'); } catch (er) { $('#nerr').innerHTML = esc(er.message) + (er.problems ? '<ul>' + er.problems.map(p => `<li>${esc(p)}</li>`).join('') + '</ul>' : ''); } };
    } else if (k === 'as') {
      const p = await api('/patients'); const u = (await api('/admin/users')).filter(x => x.role === 'clinician');
      el.innerHTML = `<div class="panel"><div class="tablewrap"><table><thead><tr><th>Patient</th><th>Risk</th><th>Assigned clinician(s)</th><th></th></tr></thead><tbody>${p.map(x => `<tr><td>${esc(x.patient_id)}</td><td>${esc(x.risk)}</td><td>${x.clinicians.map(c => `${esc(c)} <button class="btn small" data-rm="${esc(x.patient_id)}|${esc(c)}" aria-label="Remove ${esc(c)} from ${esc(x.patient_id)}">Remove</button>`).join(' ') || '<span class="err">none</span>'}</td>
        <td><select data-sel="${esc(x.patient_id)}" aria-label="Clinician for ${esc(x.patient_id)}">${u.map(c => `<option>${esc(c.username)}</option>`).join('')}</select> <button class="btn small primary" data-add="${esc(x.patient_id)}">Assign</button></td></tr>`).join('')}</tbody></table></div></div>`;
      $$('[data-rm]').forEach(b => b.onclick = async () => { const [pid, c] = b.dataset.rm.split('|'); await api(`/admin/assignments/${pid}/${c}`, {method:'DELETE'}); adminTab('as'); });
      $$('[data-add]').forEach(b => b.onclick = async () => { const pid = b.dataset.add; await api('/admin/assignments', {method:'POST', json:{patient_id: pid, clinician: $(`[data-sel="${pid}"]`).value, is_primary: true}}); adminTab('as'); });
    } else if (k === 'au') {
      const a = await api('/admin/audit?limit=300');
      el.innerHTML = `<div class="panel"><p class="muted" style="margin-top:0">Every access to patient data, failed sign-in, permission refusal and configuration change is recorded.</p><div class="tablewrap" style="max-height:60vh"><table><thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Patient</th><th>Detail</th></tr></thead><tbody>${a.map(x => `<tr><td>${fmtDT(x.ts)}</td><td>${esc(x.actor)} <span class="muted">${esc(x.role || '')}</span></td><td class="${/DENIED|FAILED|LOCKED/.test(x.action) ? 'bad' : ''}">${esc(x.action)}</td><td>${esc(x.patient_id || '')}</td><td>${esc(x.detail || '')}</td></tr>`).join('')}</tbody></table></div></div>`;
    } else if (k === 'dr') {
      const p = await api('/patients');
      el.innerHTML = `<div class="grid2"><div class="panel"><h3 style="margin-bottom:8px">Subject access and erasure</h3><p class="muted" style="margin-top:0">UK GDPR Articles 15 and 17.</p>
        <div class="field"><label for="dp">Patient</label><select id="dp">${p.map(x => `<option>${esc(x.patient_id)}</option>`).join('')}</select></div>
        <button class="btn" id="dexp">Export data (JSON)</button> <button class="btn danger" id="dera">Erase all data…</button><div id="dmsg" class="err" role="status"></div></div>
        <div class="panel"><h3 style="margin-bottom:8px">Retention</h3><p class="muted" style="margin-top:0">Delete readings and closed alerts older than the retention period (storage limitation).</p>
        <div class="field"><label for="days">Keep data for (days)</label><input id="days" type="number" min="0" value="365"></div><button class="btn" id="purge">Run retention purge</button><div id="pmsg" role="status" style="margin-top:8px"></div></div></div>`;
      $('#dexp').onclick = async () => { const d = await api(`/admin/patients/${$('#dp').value}/export`); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(d, null, 2)], {type:'application/json'})); a.download = `${$('#dp').value}-export.json`; a.click(); };
      $('#dera').onclick = () => { const pid = $('#dp').value; const d = openDialog('Erase patient data?', `<p>This permanently deletes every reading, alert, threshold and account for <strong>${esc(pid)}</strong>. It cannot be undone.</p>`, `<button class="btn" id="cn">Cancel</button><button class="btn danger" id="cy">Erase ${esc(pid)}</button>`); $('#cn', d).onclick = () => d.close(); $('#cy', d).onclick = async () => { await api(`/admin/patients/${pid}`, {method:'DELETE'}); d.close(); adminTab('dr'); }; };
      $('#purge').onclick = async () => { const r = await api(`/admin/purge?days=${+$('#days').value}`, {method:'POST'}); $('#pmsg').textContent = `Deleted ${r.readings_deleted} readings and ${r.alerts_deleted} closed alerts.`; };
    }
  } catch (e) { el.innerHTML = `<div class="empty err">${esc(e.message)}</div>`; }
}

/* =====================================================================================
   PATIENT PORTAL  (own data only)
   ===================================================================================== */
function patientInit() {
  $('#view').innerHTML = `<div class="portal"><h2 id="pt-h">My readings</h2><div id="pt-msg" class="bigmsg" role="status"></div><div class="tiles" id="pt-tiles"></div>
    <div class="charts"><div class="chartcard"><h3>Heart rate (bpm)</h3><div class="chartwrap"><canvas id="pc-hr" role="img" aria-label="Heart rate over the last day"></canvas></div></div>
    <div class="chartcard"><h3>Blood oxygen (%)</h3><div class="chartwrap"><canvas id="pc-spo2" role="img" aria-label="Oxygen level over the last day"></canvas></div></div></div>
    <p class="muted">This page shows only your own readings. It does not replace medical advice – if you feel unwell call your clinic or 999.</p></div>`;
  pollPatient(); S.timer = setInterval(pollPatient, 5000);
}
async function pollPatient() {
  try {
    const d = await api('/me/patient'); $('#pt-h').textContent = `My readings (${d.patient_id})`; $('#pt-msg').textContent = d.message;
    const L = d.latest || {};
    $('#pt-tiles').innerHTML = [['hr', L.hr], ['spo2', L.spo2], ['temp', L.temp]].map(([v, x]) => `<div class="tile ${x == null ? 'miss' : 'Normal'}"><div class="k">${VIT[v].label}</div><div class="v">${num(x, VIT[v].dec)}<small>${VIT[v].unit}</small></div></div>`).join('') +
      `<div class="tile"><div class="k">Blood pressure</div><div class="v">${L.sbp != null ? num(L.sbp) + '/' + num(L.dbp) : '–'}<small>mmHg</small></div></div>`;
    ['hr', 'spo2'].forEach(k => {
      const data = d.readings.map(r => ({x: Date.parse(r.ts), y: r[k]}));
      if (!S.charts[k]) S.charts[k] = new Chart($('#pc-' + k).getContext('2d'), {type:'line', data:{datasets:[{data, parsing:false, borderColor:css('--series'), borderWidth:2.2, pointRadius:0, spanGaps:false}]},
        options:{animation:false, responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}}, scales:{x:{type:'linear', ticks:{callback:v => fmtT(v), maxTicksLimit:6, color:css('--ink2')}, grid:{color:css('--grid')}}, y:{ticks:{color:css('--ink2')}, grid:{color:css('--grid')}}}}});
      else { S.charts[k].data.datasets[0].data = data; S.charts[k].update('none'); }
    });
  } catch (e) { /* keep last view */ }
}

/* ---------- boot ---------- */
applyThemeInit();
function applyThemeInit() { const t = store.pget('ipms-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'); document.documentElement.dataset.theme = t; $('#themeBtn').textContent = t === 'dark' ? 'Light mode' : 'Dark mode'; }
(async () => {
  const tok = store.get('ipms-token'); if (!tok) return;
  S.token = tok;
  try { S.user = await api('/me'); start(); } catch { logout(); }
})();
})();

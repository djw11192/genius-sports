'use strict';

// ── State ──────────────────────────────────────────────────────────────────
const state = {
  events: [],
  reviewItems: {},
  insights: [],
  metrics: null,
  ws: null,
  reconnectTimer: null,
  audioHistory: [],      // last N rms values for bar chart
  MAX_AUDIO_BARS: 48,
  MAX_EVENTS: 40,
  MAX_INSIGHTS: 40,
  MAX_VISION_TAGS: 16,
  scoreHome: null,
  scoreAway: null,
  clock: null,
  quarter: null,
};

// ── WebSocket connection ───────────────────────────────────────────────────
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;

  ws.onopen = () => {
    clearTimeout(state.reconnectTimer);
    setStatus('live', 'Live');
  };

  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    handleMessage(msg);
  };

  ws.onerror = () => setStatus('error', 'Error');

  ws.onclose = () => {
    setStatus('connecting', 'Reconnecting…');
    state.reconnectTimer = setTimeout(connect, 2500);
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case 'signal_audio':      onAudioSignal(msg.data); break;
    case 'signal_vision':     onVisionSignal(msg.data); break;
    case 'event':             onEvent(msg.data); break;
    case 'insight':           onInsight(msg.data); break;
    case 'metrics':           onMetrics(msg.data); break;
    case 'recent_events':     msg.data.forEach(onEvent); break;
    case 'reset':             clearDashboard(); break;
    case 'ping':              break;
  }
}

// Clear all streamed state — fired on seek/loop so the dashboard re-syncs to the video.
function clearDashboard() {
  state.events = [];
  state.reviewItems = {};
  state.insights = [];
  state.audioHistory = [];
  state.scoreHome = state.scoreAway = state.clock = state.quarter = null;

  el('scoreHome').textContent = '—';
  el('scoreAway').textContent = '—';
  el('scoreClock').textContent = '—:——';
  el('scoreQuarter').textContent = '—';
  el('audioStatus').textContent = '—';
  el('visionStatus').textContent = '—';
  el('audioBarChart').innerHTML = '';
  el('visionReads').innerHTML = '<span style="color:var(--text-dim);font-size:11px;">Awaiting frames…</span>';

  renderEvents();
  renderReview();
  renderInsights();
  updateBadge('evtBadge', 0);
  updateBadge('reviewBadge', 0);
}

// ── Signal handlers ────────────────────────────────────────────────────────
function onAudioSignal(sig) {
  state.audioHistory.push({ rms: sig.rms, spike: sig.is_spike, z: sig.zscore });
  if (state.audioHistory.length > state.MAX_AUDIO_BARS)
    state.audioHistory.shift();

  renderAudioBars();
  const status = sig.is_spike
    ? `🔴 SPIKE z=${sig.zscore.toFixed(2)} conf=${(sig.confidence*100).toFixed(0)}%`
    : `z=${sig.zscore.toFixed(2)}`;
  el('audioStatus').textContent = status;
}

function onVisionSignal(sig) {
  // Video is the master clock — visuals follow playback, not the other way around.
  const sb = sig.scoreboard || {};

  // Update scoreboard
  if (sb.home_score != null) { state.scoreHome = sb.home_score; el('scoreHome').textContent = sb.home_score; }
  if (sb.away_score != null) { state.scoreAway = sb.away_score; el('scoreAway').textContent = sb.away_score; }
  if (sb.clock)    { state.clock = sb.clock; el('scoreClock').textContent = sb.clock; }
  if (sb.quarter)  { state.quarter = sb.quarter; el('scoreQuarter').textContent = `Q${sb.quarter}`; }

  // Vision tag
  const container = el('visionReads');
  // clear placeholder text on first real read
  if (container.querySelector('span')) container.innerHTML = '';

  const tag = document.createElement('div');
  tag.className = 'vision-tag';
  const isAction = sig.action && sig.action !== 'UNKNOWN';
  const isScored = sb.score_changed;
  if (isScored) tag.classList.add('scored');
  else if (isAction) tag.classList.add('action');

  const label = isScored
    ? `+${sb.score_delta} ${sig.team !== 'UNKNOWN' ? sig.team : ''}`
    : (isAction ? `${sig.action.replace('_',' ')}` : sig.action);
  tag.textContent = label + (sig.mock ? ' ✦' : '');
  tag.title = `Frame ${sig.frame_index} @${sig.clip_ts.toFixed(1)}s | conf=${(sig.confidence*100).toFixed(0)}%`;

  container.prepend(tag);
  // keep only last N tags
  while (container.children.length > state.MAX_VISION_TAGS)
    container.removeChild(container.lastChild);

  el('visionStatus').textContent = `conf=${(sig.confidence*100).toFixed(0)}% frame#${sig.frame_index}${sig.mock ? ' [mock]' : ''}`;
}

function onEvent(ev) {
  // Deduplicate by event_id
  if (state.events.find(e => e.event_id === ev.event_id)) return;
  state.events.unshift(ev);
  if (state.events.length > state.MAX_EVENTS) state.events.pop();

  renderEvents();
  updateBadge('evtBadge', state.events.length);

  // Auto-add to review tab if needs_review
  if (ev.needs_review && !state.reviewItems[ev.event_id]) {
    state.reviewItems[ev.event_id] = ev;
    renderReview();
  }
}

function onInsight(ins) {
  state.insights.unshift(ins);
  if (state.insights.length > state.MAX_INSIGHTS) state.insights.pop();
  renderInsights();
}

function onMetrics(m) {
  state.metrics = m;
  el('mEvents').textContent = m.events_total ?? 0;
  el('mSpikes').textContent = m.audio_spikes_total ?? 0;
  el('mLatP50').textContent = (m.latency_p50_ms ?? 0).toFixed(0) + 'ms';
  el('mLatP95').textContent = (m.latency_p95_ms ?? 0).toFixed(0) + 'ms';
  el('replaySpeed').textContent = m.replay_speed ?? '—';

  const health = m.health || {};
  const isMock = !settings_has_api_key() && m.mock_mode;
  const isDegraded = health.degraded;

  if (isMock) setStatus('mock', 'Mock Mode');
  else if (isDegraded) setStatus('degraded', 'Degraded');
  else if (state.ws && state.ws.readyState === WebSocket.OPEN) setStatus('live', 'Live');

  el('degradedBanner').classList.toggle('visible', isMock || isDegraded);

  el('confThresholds').textContent = `auto ≥ ${(settings_auto_thresh()).toFixed(0)}% | review ≥ ${(settings_review_thresh()).toFixed(0)}%`;

  renderMetricsDetail(m);

  // If no media prepared, show overlay
  if (m.events_total === 0 && !m.pipeline_running) {
    el('noMediaOverlay').style.display = '';
  } else {
    el('noMediaOverlay').style.display = 'none';
  }
}

// Defaults — overridden by first metrics message
let _auto = 75, _review = 40;
function settings_has_api_key() { return !state.metrics?.mock_mode; }
function settings_auto_thresh() { return _auto; }
function settings_review_thresh() { return _review; }

// ── Renderers ──────────────────────────────────────────────────────────────
function renderAudioBars() {
  const chart = el('audioBarChart');
  const maxRms = Math.max(...state.audioHistory.map(h => h.rms), 0.001);
  chart.innerHTML = '';
  state.audioHistory.forEach(h => {
    const bar = document.createElement('div');
    bar.className = 'bar' + (h.spike ? ' spike' : '');
    bar.style.height = `${Math.max(4, (h.rms / maxRms) * 42)}px`;
    bar.title = `rms=${h.rms.toFixed(4)} z=${h.z.toFixed(2)}`;
    chart.appendChild(bar);
  });
}

function renderEvents() {
  const container = el('tab-events');
  const empty = el('eventsEmpty');
  empty.style.display = state.events.length ? 'none' : '';

  // Remove old cards (keep empty state if no events)
  Array.from(container.querySelectorAll('.event-card')).forEach(c => c.remove());

  state.events.slice(0, 30).forEach(ev => {
    container.appendChild(buildEventCard(ev, false));
  });
}

function renderReview() {
  const container = el('tab-review');
  const empty = el('reviewEmpty');
  const items = Object.values(state.reviewItems);
  empty.style.display = items.length ? 'none' : '';

  Array.from(container.querySelectorAll('.event-card.review')).forEach(c => c.remove());

  items.forEach(ev => {
    container.appendChild(buildEventCard(ev, true));
  });

  updateBadge('reviewBadge', items.length);
}

function renderInsights() {
  const container = el('tab-insights');
  const empty = el('insightsEmpty');
  empty.style.display = state.insights.length ? 'none' : '';

  Array.from(container.querySelectorAll('.insight-card')).forEach(c => c.remove());

  state.insights.slice(0, 30).forEach(ins => {
    const card = document.createElement('div');
    card.className = 'insight-card';
    card.innerHTML = `
      <div>${escHtml(ins.text)}</div>
      <div class="insight-meta">
        Event #${ins.event_id}
        ${ins.mock ? '<span class="insight-mock-badge">[mock]</span>' : ''}
      </div>`;
    container.appendChild(card);
  });
}

function renderMetricsDetail(m) {
  const h = m.health || {};
  el('metricsDetail').innerHTML = [
    `events_total        ${m.events_total ?? 0}`,
    `events_auto         ${m.events_auto ?? 0}`,
    `events_review       ${m.events_review ?? 0}`,
    `events_rejected     ${m.events_rejected ?? 0}`,
    `audio_spikes        ${m.audio_spikes_total ?? 0}`,
    `vision_reads        ${m.vision_reads_total ?? 0}`,
    `insights            ${m.insights_total ?? 0}`,
    `latency_p50         ${(m.latency_p50_ms ?? 0).toFixed(1)}ms`,
    `latency_p95         ${(m.latency_p95_ms ?? 0).toFixed(1)}ms`,
    `vision_latency_p50  ${(m.vision_latency_p50_ms ?? 0).toFixed(1)}ms`,
    `confidence_mean     ${((m.confidence_mean ?? 0)*100).toFixed(1)}%`,
    `audio_ok            ${h.audio_ok ? '✓' : '✗'}`,
    `vision_ok           ${h.vision_ok ? '✓' : '✗'}`,
    `commentary_ok       ${h.commentary_ok ? '✓' : '✗'}`,
    `mock_mode           ${h.mock_mode ? 'YES ⚠' : 'no'}`,
    `pipeline_running    ${m.pipeline_running ? 'yes' : 'NO'}`,
  ].map(l => `<div>${escHtml(l)}</div>`).join('');
}

function buildEventCard(ev, isReview) {
  const card = document.createElement('div');
  card.className = 'event-card ' + (isReview ? 'review' : 'auto');
  card.dataset.eventId = ev.event_id;

  const conf = ev.confidence;
  const confClass = conf >= 0.75 ? 'conf-high' : conf >= 0.40 ? 'conf-mid' : 'conf-low';
  const confColor = conf >= 0.75 ? 'var(--conf-high)' : conf >= 0.40 ? 'var(--conf-mid)' : 'var(--conf-low)';

  const sigs = [];
  if (ev.audio_evidence)      sigs.push('<span class="sig-badge audio">Audio</span>');
  if (ev.vision_evidence)     sigs.push('<span class="sig-badge vision">Vision</span>');

  const sb = ev.scoreboard || {};
  const scoreStr = (sb.home_score != null) ? `${sb.home_score}–${sb.away_score}` : '—';
  const clockStr = sb.clock ? `${sb.clock} Q${sb.quarter || '?'}` : `@${(ev.clip_ts||0).toFixed(1)}s`;

  card.innerHTML = `
    <div class="event-top">
      <span class="event-type">${escHtml(ev.event_type.replace('_',' '))}</span>
      <span class="event-team ${ev.team}">${escHtml(ev.team)}</span>
    </div>
    <div class="conf-bar-wrap">
      <div class="conf-bar-bg">
        <div class="conf-bar-fill" style="width:${(conf*100).toFixed(1)}%;background:${confColor}"></div>
      </div>
      <span class="conf-label ${confClass}">${(conf*100).toFixed(0)}%</span>
    </div>
    <div class="event-meta">
      <span>${clockStr} · Score: ${scoreStr}</span>
      <div class="event-signals">${sigs.join('')}</div>
    </div>
    ${isReview ? `
    <div class="review-actions">
      <button class="btn-confirm" onclick="decideReview('${ev.event_id}','confirmed')">✓ Confirm</button>
      <button class="btn-reject" onclick="decideReview('${ev.event_id}','rejected')">✗ Reject</button>
    </div>` : ''}
  `;
  return card;
}

// ── HITL actions ───────────────────────────────────────────────────────────
async function decideReview(eventId, decision) {
  try {
    await fetch(`/api/review/${eventId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision }),
    });
    delete state.reviewItems[eventId];
    renderReview();
    // Move confirmed event to events tab as confirmed
    const ev = state.events.find(e => e.event_id === eventId);
    if (ev && decision === 'confirmed') {
      ev.auto_accepted = true;
      ev.needs_review = false;
      renderEvents();
    }
  } catch (err) {
    console.error('review decision failed', err);
  }
}

// ── Tab switching ──────────────────────────────────────────────────────────
function switchTab(name, btn) {
  document.querySelectorAll('.panel-section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  el('tab-' + name).classList.add('active');
  btn.classList.add('active');

  // Clear badge when viewing the tab
  if (name === 'events') updateBadge('evtBadge', 0);
  if (name === 'review') updateBadge('reviewBadge', 0);
}

// ── Status ─────────────────────────────────────────────────────────────────
function setStatus(type, text) {
  const pill = el('statusPill');
  pill.className = 'status-pill ' + type;
  el('statusText').textContent = text;
}

// ── Helpers ────────────────────────────────────────────────────────────────
function el(id) { return document.getElementById(id); }
function escHtml(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function updateBadge(id, count) {
  const b = el(id);
  if (count > 0) { b.textContent = count; b.style.display = ''; }
  else { b.style.display = 'none'; }
}

// ── Video clock reporter ─────────────────────────────────────────────────────
// The video is the master clock: report currentTime to the server, which streams
// cached signals/events as playback crosses each timestamp. Nothing streams until
// the video plays; pausing holds position; seeking/looping re-syncs.
function startClockReporter(video) {
  let timer = null;
  const send = () => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN)
      state.ws.send(JSON.stringify({ type: 'clock', t: video.currentTime }));
  };
  video.addEventListener('play', () => { send(); clearInterval(timer); timer = setInterval(send, 150); });
  video.addEventListener('pause', () => { clearInterval(timer); send(); });
  video.addEventListener('seeking', send);
  video.addEventListener('seeked', send);
  video.addEventListener('ended', () => clearInterval(timer));
}

// ── Boot ───────────────────────────────────────────────────────────────────
connect();

window.addEventListener('load', () => {
  const video = el('clipVideo');
  if (!video) return;
  startClockReporter(video);

  // Click-to-start overlay: plays with audio and kicks off the synced stream in
  // one gesture (satisfies the browser autoplay/audio policy).
  const overlay = el('startOverlay');
  if (overlay) {
    overlay.addEventListener('click', () => {
      video.muted = false;
      video.play().catch(() => {});
      overlay.style.display = 'none';
    });
  }
});

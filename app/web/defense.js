'use strict';

// Second-Spectrum-style defensive telestration: a real-coordinate tactical court rendered
// as a broadcast graphic, driven by the source video's currentTime. Premium court, comet
// trails, animated matchup tethers, an inferred ball-handler spotlight, and per-breakdown
// telestration (drive arrows / measured open gaps / targeting reticles).

const PLAYER_COLORS = {
  red: '#ef4444', blue: '#3b82f6', pink: '#ec4899',
  black: '#cbd5e1', orange: '#f59e0b', yellow: '#eab308',
};
const TYPE_LABEL = { open_man: 'OPEN MAN', blow_by: 'BLOW-BY' };
const ACCENT = { blow_by: '#f87171', open_man: '#38bdf8' };
const HANDLER = '#f59e0b';
const D = { data: null, fps: 25, ct: null, activeIdx: -1 };

async function init() {
  const res = await fetch('/api/defense/data');
  if (!res.ok) { document.body.innerHTML = '<p style="padding:40px">Run <code>make defense</code> first.</p>'; return; }
  D.data = await res.json();
  D.fps = D.data.fps || 25;
  D.ct = D.data.court_template;

  document.getElementById('defCount').textContent = D.data.events.length;
  const cand = document.getElementById('defCand');
  if (cand) cand.textContent = `${D.data.events.length} surfaced from ${D.data.candidate_count} candidates · ${(D.data.possessions || []).length} possessions`;
  renderFeed();

  const video = document.getElementById('defVideo');
  video.play().catch(() => {});
  requestAnimationFrame(() => loop(video));
}

// ── helpers ──────────────────────────────────────────────────────────────────
const ease = t => t * t * (3 - 2 * t);                       // smoothstep
const clamp01 = v => Math.max(0, Math.min(1, v));
function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function lighten(hex, amt) {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.min(255, ((n >> 16) & 255) + amt), g = Math.min(255, ((n >> 8) & 255) + amt), b = Math.min(255, (n & 255) + amt);
  return `rgb(${r},${g},${b})`;
}
function frameIndex(t) { return Math.max(0, Math.min(D.data.frames.length - 1, Math.round(t * D.fps))); }
function playerAt(idx, id) { const f = D.data.frames[idx]; return f && f.players.find(p => p.id === id); }
function gather(id, from, to) {
  const out = [];
  for (let j = Math.max(0, from); j <= Math.min(D.data.frames.length - 1, to); j++) {
    const p = playerAt(j, id); if (p) out.push(p.court);
  }
  return out;
}
function activeEvent(t) {
  let hit = null;
  for (const e of D.data.events) if (t >= e.ts - 0.15 && t <= e.ts + 1.6) hit = e;
  return hit;
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

// court → canvas (basket at bottom, vertical half-court)
function fit(W, H) {
  const pad = 28, cw = D.ct.width_ft, cl = D.ct.length_ft, hw = D.ct.half_width_ft;
  const scale = Math.min((W - 2 * pad) / cw, (H - 2 * pad) / cl);
  const left = (W - cw * scale) / 2, top = (H - cl * scale) / 2;
  return { scale, map: (cx, cy) => [left + (cx + hw) * scale, top + (cl - cy) * scale] };
}

// ── main loop ────────────────────────────────────────────────────────────────
function loop(video) {
  const canvas = document.getElementById('courtCanvas');
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, Math.round(rect.width)), ch = Math.max(1, Math.round(rect.height));
  if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) { canvas.width = cw * dpr; canvas.height = ch * dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  const t = video.currentTime;
  const idx = frameIndex(t);
  const frame = D.data.frames[idx];
  const g = fit(cw, ch);
  const ev = activeEvent(t);

  drawFloor(ctx, g, cw, ch);
  if (frame) {
    drawHandlerGlow(ctx, g, frame, t);
    drawTrails(ctx, g, frame, idx);
    drawMatchups(ctx, g, frame, t);
    if (ev) drawTelestration(ctx, g, frame, idx, ev, t);
    drawPlayers(ctx, g, frame, ev, t);
  }
  drawVignette(ctx, cw, ch);

  const clock = document.getElementById('courtClock');
  if (clock) clock.textContent = t.toFixed(1) + 's';
  updateActive(t);
  requestAnimationFrame(() => loop(video));
}

// ── premium court ──────────────────────────────────────────────────────────
function drawFloor(ctx, g) {
  const hw = D.ct.half_width_ft, L = D.ct.length_ft;
  const c0 = g.map(-hw, 0), c1 = g.map(hw, 0), c2 = g.map(hw, L), c3 = g.map(-hw, L);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(...c0); ctx.lineTo(...c1); ctx.lineTo(...c2); ctx.lineTo(...c3); ctx.closePath();
  const floor = ctx.createLinearGradient(0, c2[1], 0, c0[1]);
  floor.addColorStop(0, '#0c2a22'); floor.addColorStop(0.55, '#0e3127'); floor.addColorStop(1, '#0a2019');
  ctx.fillStyle = floor; ctx.fill();
  ctx.clip();

  // faint floorboards
  ctx.strokeStyle = 'rgba(255,255,255,0.028)'; ctx.lineWidth = 1;
  for (let x = -hw; x <= hw; x += 2) { const a = g.map(x, 0), b = g.map(x, L); ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); }

  // centre-court wordmark
  const mid = g.map(0, L * 0.62);
  ctx.font = `800 ${Math.round(g.scale * 7)}px 'Inter', sans-serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(120,170,150,0.06)';
  ctx.fillText('CV', mid[0], mid[1]);
  ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
  ctx.restore();

  // painted key fill (lines[4] = paint polyline)
  const paint = D.ct.lines[4];
  if (paint) {
    ctx.save();
    ctx.beginPath();
    const base = g.map(paint[0][0], 0);
    ctx.moveTo(...base);
    paint.forEach(([x, y], i) => { const p = g.map(x, y); i ? ctx.lineTo(...p) : ctx.lineTo(...p); });
    ctx.closePath();
    const k = g.map(0, 0), kt = g.map(0, D.ct.ft_line_y || 19);
    const pg = ctx.createLinearGradient(0, k[1], 0, kt[1]);
    pg.addColorStop(0, 'rgba(56,189,248,0.14)'); pg.addColorStop(1, 'rgba(56,189,248,0.03)');
    ctx.fillStyle = pg; ctx.fill();
    ctx.restore();
  }

  // glowing court lines
  ctx.save();
  ctx.shadowColor = 'rgba(56,189,248,0.65)'; ctx.shadowBlur = 9;
  ctx.strokeStyle = 'rgba(191,233,253,0.7)'; ctx.lineWidth = 2; ctx.lineJoin = 'round';
  for (const line of D.ct.lines) {
    ctx.beginPath();
    line.forEach(([x, y], i) => { const p = g.map(x, y); i ? ctx.lineTo(...p) : ctx.moveTo(...p); });
    ctx.stroke();
  }
  ctx.restore();

  // rim + backboard
  const [bx, by] = g.map(D.ct.basket[0], D.ct.basket[1]);
  const bb = g.scale * 3;
  ctx.save();
  ctx.strokeStyle = 'rgba(226,232,240,0.55)'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(bx - bb, by + g.scale * 1.2); ctx.lineTo(bx + bb, by + g.scale * 1.2); ctx.stroke();
  ctx.shadowColor = '#fb923c'; ctx.shadowBlur = 18;
  ctx.strokeStyle = '#fb923c'; ctx.lineWidth = 2.6;
  ctx.beginPath(); ctx.arc(bx, by, Math.max(5, g.scale * 0.75), 0, Math.PI * 2); ctx.stroke();
  ctx.restore();
}

// soft cinematic light pooled under the ball-handler
function drawHandlerGlow(ctx, g, frame) {
  const h = frame.handler && frame.players.find(p => p.id === frame.handler);
  if (!h) return;
  const [x, y] = g.map(...h.court);
  const r = g.scale * 7;
  const grd = ctx.createRadialGradient(x, y, 0, x, y, r);
  grd.addColorStop(0, hexA(HANDLER, 0.16)); grd.addColorStop(1, hexA(HANDLER, 0));
  ctx.save(); ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.restore();
}

function drawTrails(ctx, g, frame, idx) {
  const N = 16;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.lineCap = 'round';
  for (const p of frame.players) {
    const pts = gather(p.id, idx - N, idx);
    if (pts.length < 2) continue;
    const col = PLAYER_COLORS[p.color] || '#94a3b8';
    for (let i = 1; i < pts.length; i++) {
      const f = i / (pts.length - 1);
      const a = g.map(...pts[i - 1]), b = g.map(...pts[i]);
      ctx.strokeStyle = hexA(col, 0.04 + 0.26 * f);
      ctx.lineWidth = 1 + 5 * f;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
  }
  ctx.restore();
}

function drawMatchups(ctx, g, frame, t) {
  const byId = {}; frame.players.forEach(p => byId[p.id] = p);
  ctx.save();
  ctx.setLineDash([5, 6]);
  ctx.lineDashOffset = -(t * 22) % 11;
  ctx.strokeStyle = 'rgba(148,163,184,0.32)';
  ctx.lineWidth = 1.2;
  for (const [d, o] of Object.entries(frame.matchups || {})) {
    if (byId[d] && byId[o]) {
      const a = g.map(...byId[d].court), b = g.map(...byId[o].court);
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
  }
  ctx.restore();
}

// ── player chips ─────────────────────────────────────────────────────────────
function drawPlayers(ctx, g, frame, ev, t) {
  const r = Math.max(7, g.scale * 0.95);
  for (const p of frame.players) {
    const [x, y] = g.map(...p.court);
    const col = PLAYER_COLORS[p.color] || '#94a3b8';

    if (p.id === frame.handler) {                       // on-ball: steady amber ring + ball glyph
      ctx.save(); ctx.shadowColor = HANDLER; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(x, y, r + 4, 0, Math.PI * 2);
      ctx.strokeStyle = HANDLER; ctx.lineWidth = 2.2; ctx.stroke(); ctx.restore();
    }

    // glossy chip with depth
    ctx.save();
    ctx.shadowColor = 'rgba(0,0,0,0.55)'; ctx.shadowBlur = 8; ctx.shadowOffsetY = 3;
    const grad = ctx.createRadialGradient(x - r * 0.3, y - r * 0.4, r * 0.15, x, y, r);
    grad.addColorStop(0, lighten(col, 75)); grad.addColorStop(1, col);
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = grad; ctx.fill();
    ctx.restore();

    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = p.role === 'D' ? 'rgba(8,15,25,0.92)' : 'rgba(255,255,255,0.95)';
    ctx.stroke();

    // id label
    ctx.font = `700 ${Math.max(9, Math.round(g.scale * 0.85))}px 'JetBrains Mono', monospace`;
    ctx.fillStyle = 'rgba(15,23,42,0.92)'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(p.id, x, y + 0.5);
    ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
  }
}

// ── per-breakdown telestration ────────────────────────────────────────────────
function drawTelestration(ctx, g, frame, idx, e, t) {
  const col = ACCENT[e.type] || '#f87171';
  const intro = ease(clamp01((t - e.ts + 0.15) / 0.5));
  const out = 1 - ease(clamp01((t - (e.ts + 1.2)) / 0.4));
  const alpha = intro * out;
  if (alpha <= 0.01) return;

  const blame = frame.players.find(p => p.id === e.blame_player);
  const subj = frame.players.find(p => p.id === e.subject_player);

  if (blame) spotlight(ctx, g.map(...blame.court), col, t, alpha, g);

  if (e.type === 'blow_by' && subj) {
    // drive arrow along the handler's path into the rim
    const ei = frameIndex(e.ts);
    const path = gather(e.subject_player, ei - 12, ei + 6).map(c => g.map(...c));
    driveArrow(ctx, path, intro, col, alpha, g);
    const lp = g.map(...subj.court);
    label(ctx, lp[0], lp[1] - g.scale * 1.6, `${e.detail.match(/\d+ ft\/s/) ? e.detail.match(/\d+ ft\/s/)[0].toUpperCase() : 'BEATEN'}`, col, alpha);
  }

  if (e.type === 'open_man' && subj && blame) {
    const a = g.map(...subj.court), b = g.map(...blame.court);
    ctx.save(); ctx.globalAlpha = alpha;
    ctx.setLineDash([7, 5]); ctx.lineDashOffset = -(t * 30) % 12;
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.shadowColor = col; ctx.shadowBlur = 8;
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    ctx.restore();
    reticle(ctx, a, col, t, alpha, g);
    const ft = e.distance_ft != null ? `OPEN · ${Math.round(e.distance_ft)} FT` : 'OPEN';
    label(ctx, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, ft, col, alpha);
  }
}

function spotlight(ctx, [x, y], col, t, alpha, g) {
  const r = g.scale * 1.9 + Math.sin(t * 6) * g.scale * 0.25;
  ctx.save(); ctx.globalAlpha = alpha;
  const grd = ctx.createRadialGradient(x, y, r * 0.2, x, y, r * 1.7);
  grd.addColorStop(0, hexA(col, 0.28)); grd.addColorStop(1, hexA(col, 0));
  ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(x, y, r * 1.7, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.shadowColor = col; ctx.shadowBlur = 12;
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();
}

function driveArrow(ctx, pts, reveal, col, alpha, g) {
  if (pts.length < 2) return;
  const segs = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); segs.push(d); total += d; }
  const target = total * reveal;
  ctx.save(); ctx.globalAlpha = alpha; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.shadowColor = col; ctx.shadowBlur = 12; ctx.strokeStyle = col; ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(...pts[0]);
  let acc = 0, head = pts[0], prev = pts[0];
  for (let i = 1; i < pts.length; i++) {
    if (acc + segs[i - 1] <= target) { ctx.lineTo(...pts[i]); prev = pts[i]; head = pts[i]; acc += segs[i - 1]; }
    else { const f = (target - acc) / segs[i - 1]; head = [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f]; ctx.lineTo(...head); prev = pts[i - 1]; break; }
  }
  ctx.stroke();
  // arrowhead
  const ang = Math.atan2(head[1] - prev[1], head[0] - prev[0]);
  const ah = g.scale * 1.4;
  ctx.beginPath();
  ctx.moveTo(head[0], head[1]);
  ctx.lineTo(head[0] - ah * Math.cos(ang - 0.4), head[1] - ah * Math.sin(ang - 0.4));
  ctx.lineTo(head[0] - ah * Math.cos(ang + 0.4), head[1] - ah * Math.sin(ang + 0.4));
  ctx.closePath(); ctx.fillStyle = col; ctx.fill();
  ctx.restore();
}

function reticle(ctx, [x, y], col, t, alpha, g) {
  const r = g.scale * 1.5;
  ctx.save(); ctx.globalAlpha = alpha; ctx.translate(x, y); ctx.rotate(t * 1.4);
  ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.shadowColor = col; ctx.shadowBlur = 8;
  for (let i = 0; i < 4; i++) {
    ctx.beginPath(); ctx.arc(0, 0, r, i * Math.PI / 2 + 0.3, i * Math.PI / 2 + Math.PI / 2 - 0.3); ctx.stroke();
  }
  ctx.restore();
}

function label(ctx, x, y, text, col, alpha) {
  ctx.save(); ctx.globalAlpha = alpha;
  ctx.font = "700 11px 'JetBrains Mono', monospace";
  const w = ctx.measureText(text).width + 16, h = 19;
  roundRect(ctx, x - w / 2, y - h / 2, w, h, 5);
  ctx.fillStyle = 'rgba(6,14,20,0.9)'; ctx.fill();
  ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.stroke();
  ctx.fillStyle = '#f1f5f9'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y + 0.5);
  ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
  ctx.restore();
}

function drawVignette(ctx, W, H) {
  const grd = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.max(W, H) * 0.75);
  grd.addColorStop(0, 'rgba(0,0,0,0)'); grd.addColorStop(1, 'rgba(0,0,0,0.45)');
  ctx.save(); ctx.fillStyle = grd; ctx.fillRect(0, 0, W, H); ctx.restore();
}

// ── breakdown feed + lower-third ──────────────────────────────────────────────
function renderFeed() {
  const feed = document.getElementById('breakdownFeed');
  feed.innerHTML = '';
  D.data.events.forEach((e, i) => {
    const card = document.createElement('div');
    card.className = 'bd-card reliable';
    card.dataset.i = i;
    const subj = e.subject_player ? `<span class="bd-subj">vs ${e.subject_player}</span>` : '';
    card.innerHTML = `
      <div class="bd-top">
        <span class="bd-type">${TYPE_LABEL[e.type] || e.type}</span>
        <span class="bd-time">${e.possession_label || ''} · ${e.ts.toFixed(1)}s</span>
      </div>
      <div class="bd-detail"><span class="bd-blame">${e.blame_player}</span> ${escapeHtml(e.detail)} ${subj}</div>`;
    card.addEventListener('click', () => { document.getElementById('defVideo').currentTime = Math.max(0, e.ts - 0.4); });
    feed.appendChild(card);
  });
}

function updateActive(t) {
  let active = -1;
  D.data.events.forEach((e, i) => { if (t >= e.ts - 0.2 && t <= e.ts + 1.4) active = i; });
  if (active === D.activeIdx) return;
  D.activeIdx = active;

  document.querySelectorAll('.bd-card').forEach(c => {
    const on = Number(c.dataset.i) === active;
    c.classList.toggle('active', on);
    if (on) c.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });

  const bar = document.getElementById('teleBar');
  if (active < 0) { bar.classList.remove('on'); return; }
  const e = D.data.events[active];
  bar.className = 'tele-bar on ' + e.type;
  document.getElementById('teleKicker').textContent = e.type === 'blow_by' ? 'Blow-By · Beaten to Rim' : 'Open Man · Late Closeout';
  document.getElementById('teleType').textContent = `${e.blame_player} — ${TYPE_LABEL[e.type] || e.type}`;
  document.getElementById('teleBlame').textContent = e.blame_player;
  document.getElementById('teleDetail').textContent = e.detail + (e.subject_player ? ` · vs ${e.subject_player}` : '');
  document.getElementById('telePoss').textContent = e.possession_label || '';
  document.getElementById('teleConfFill').style.width = Math.round((e.confidence || 0) * 100) + '%';
}

function escapeHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

window.addEventListener('load', init);

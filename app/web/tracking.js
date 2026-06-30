'use strict';

// ── Augmented player tracking overlay ────────────────────────────────────────
// Loads the precomputed CV tracks once and draws boxes / trails / pose / ball on a
// canvas over the video, plus a top-down minimap and lane metrics — all keyed off
// video.currentTime (the same master clock as the rest of the dashboard).

const COCO_SKELETON = [
  [5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],
  [11,13],[13,15],[12,14],[14,16],[0,1],[0,2],[1,3],[2,4],[0,5],[0,6],
];
const TRAIL = 12;        // frames of motion trail
const KP_CONF = 0.3;     // keypoint draw threshold

const T = { data: null, fps: 8 };

async function initTracking() {
  try {
    const res = await fetch('/api/clip/tracks');
    if (!res.ok) return;                    // not computed → no overlay
    T.data = await res.json();
    T.fps = T.data.fps || 8;
  } catch { return; }

  document.getElementById('trackLane').style.display = '';
  const video = document.getElementById('clipVideo');
  if (!video) return;
  requestAnimationFrame(() => drawLoop(video));
}

function frameIndex(t) {
  const i = Math.round(t * T.fps);
  return Math.max(0, Math.min(T.data.frames.length - 1, i));
}

function fitContain(vw, vh, cw, ch) {
  const scale = Math.min(cw / vw, ch / vh);
  return { scale, offX: (cw - vw * scale) / 2, offY: (ch - vh * scale) / 2 };
}

function teamColor(team) {
  const c = (T.data.team_colors || {})[team] || [148, 163, 184];
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function drawLoop(video) {
  const canvas = document.getElementById('trackCanvas');
  const ctx = canvas.getContext('2d');
  const vw = video.videoWidth, vh = video.videoHeight;

  if (vw && T.data) {
    const rect = video.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const { scale, offX, offY } = fitContain(vw, vh, rect.width, rect.height);
    const map = (x, y) => [offX + x * scale, offY + y * scale];

    const k = frameIndex(video.currentTime);
    const frame = T.data.frames[k];
    if (frame) {
      drawTrails(ctx, k, map);
      for (const p of frame.players) drawPlayer(ctx, p, map);
      if (frame.ball) drawBall(ctx, frame.ball, map);
      updateMetrics(frame, k);
      drawMinimap(frame);
    }
  }
  requestAnimationFrame(() => drawLoop(video));
}

function drawPlayer(ctx, p, map) {
  const col = teamColor(p.team);
  const [x1, y1] = map(p.box[0], p.box[1]);
  const [x2, y2] = map(p.box[2], p.box[3]);

  // pose skeleton
  if (p.keypoints) {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.globalAlpha = 0.85;
    for (const [a, b] of COCO_SKELETON) {
      const ka = p.keypoints[a], kb = p.keypoints[b];
      if (ka[2] > KP_CONF && kb[2] > KP_CONF) {
        const [ax, ay] = map(ka[0], ka[1]); const [bx, by] = map(kb[0], kb[1]);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  // bounding box
  ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.9;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.globalAlpha = 1;

  // label: jersey number if confidently read (prominent), else a small internal track ID
  const label = p.number ? `#${p.number}` : `ID${p.id}`;
  const fs = p.number ? 12 : 9;
  ctx.font = `600 ${fs}px JetBrains Mono, monospace`;
  const w = ctx.measureText(label).width + 6;
  ctx.fillStyle = col;
  ctx.fillRect(x1, y1 - (fs + 3), w, fs + 3);
  ctx.fillStyle = '#0d0f14';
  ctx.fillText(label, x1 + 3, y1 - 3);
}

function drawTrails(ctx, k, map) {
  // for each id in current frame, walk back TRAIL frames and connect box centers
  const cur = T.data.frames[k];
  if (!cur) return;
  for (const p of cur.players) {
    const pts = [];
    for (let j = 0; j <= TRAIL && k - j >= 0; j++) {
      const f = T.data.frames[k - j];
      const q = f.players.find(z => z.id === p.id);
      if (!q) break;
      pts.push(map((q.box[0] + q.box[2]) / 2, q.box[3]));  // foot point
    }
    if (pts.length < 2) continue;
    ctx.strokeStyle = teamColor(p.team); ctx.lineWidth = 2;
    for (let i = 0; i < pts.length - 1; i++) {
      ctx.globalAlpha = 0.5 * (1 - i / pts.length);
      ctx.beginPath(); ctx.moveTo(pts[i][0], pts[i][1]); ctx.lineTo(pts[i + 1][0], pts[i + 1][1]); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

function drawBall(ctx, box, map) {
  const [cx, cy] = map((box[0] + box[2]) / 2, (box[1] + box[3]) / 2);
  ctx.beginPath(); ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.fillStyle = '#f59e0b'; ctx.globalAlpha = 0.9; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = '#fff'; ctx.globalAlpha = 1; ctx.stroke();
}

function updateMetrics(frame, k) {
  document.getElementById('tmPlayers').textContent = frame.players.length;

  // ball possession: team of nearest player to the ball
  let poss = '—';
  if (frame.ball) {
    const bx = (frame.ball[0] + frame.ball[2]) / 2, by = (frame.ball[1] + frame.ball[3]) / 2;
    let best = Infinity, team = null;
    for (const p of frame.players) {
      const cx = (p.box[0] + p.box[2]) / 2, cy = (p.box[1] + p.box[3]) / 2;
      const d = (cx - bx) ** 2 + (cy - by) ** 2;
      if (d < best) { best = d; team = p.team; }
    }
    poss = team || '—';
  }
  document.getElementById('tmPossession').textContent = poss;

  // top player speed (px/s) between this frame and the previous
  let top = 0;
  if (k > 0) {
    const prev = T.data.frames[k - 1];
    for (const p of frame.players) {
      const q = prev.players.find(z => z.id === p.id);
      if (!q) continue;
      const cx = (p.box[0] + p.box[2]) / 2, cy = (p.box[1] + p.box[3]) / 2;
      const qx = (q.box[0] + q.box[2]) / 2, qy = (q.box[1] + q.box[3]) / 2;
      top = Math.max(top, Math.hypot(cx - qx, cy - qy) * T.fps);
    }
  }
  document.getElementById('tmSpeed').textContent = Math.round(top);
  document.getElementById('trackStatus').textContent = `${frame.players.length} tracked · frame ${k}`;
}

function drawMinimap(frame) {
  const c = document.getElementById('miniCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height, m = 6;
  ctx.clearRect(0, 0, W, H);
  // court outline + halfcourt line
  ctx.strokeStyle = '#1f6f4a'; ctx.lineWidth = 1;
  ctx.strokeRect(m, m, W - 2 * m, H - 2 * m);
  ctx.beginPath(); ctx.moveTo(W / 2, m); ctx.lineTo(W / 2, H - m); ctx.stroke();
  // players (those with a court projection)
  for (const p of frame.players) {
    if (!p.court) continue;
    const x = m + p.court[0] * (W - 2 * m);
    const y = m + p.court[1] * (H - 2 * m);
    ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fillStyle = teamColor(p.team); ctx.fill();
  }
}

window.addEventListener('load', initTracking);

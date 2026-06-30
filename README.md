# CourtVision — Basketball AI

A prototype of the Sports AI systems described in the Genius Sports Senior Software Engineer role.
Two demos live here:

1. **🛡️ Defensive Breakdown Analytics (current focus) — `/defense`.** A structured tracking-analytics
   pipeline on **static 3x3 footage**: real-court coordinates → kinematics → **defensive errors
   attributed to individual players** (open man, blow-by, no-hedge), shown on a tactical court view +
   an attributed breakdown feed. See the [Defensive Analytics](#defensive-breakdown-analytics-defense)
   section below. Run: `make defense && make run`, open `http://localhost:8000/defense`.
2. **📺 Real-Time Multimodal Event Engine — `/`.** Ingests a broadcast clip, fuses video/audio/commentary
   into structured game events with confidence scoring, HITL review, and live observability, plus an
   optional CV player-tracking overlay.

---

## Defensive Breakdown Analytics (`/defense`)

**The problem with broadcast footage:** a moving/zooming camera + crowd makes player tracking noisy and
makes real court coordinates (homography) fragile. The fix is a **static camera**, where the court→image
mapping is fixed. We use **TrackID3x3** (CC BY 4.0) — static fixed-camera 3x3 games with ground-truth
per-frame coordinates and offense/defense labels.

**Pipeline (`app/defense/`):**

```
TrackID3x3 GT coordinates (cm, offense/defense labelled)
      │  app/defense/gt_loader.py   → real court feet (FIBA 3x3 court model)
      ▼
kinematics (app/defense/kinematics.py): smoothed trajectories, velocity, defender↔man matchups
      ▼
event state machines (app/defense/events.py)
      ├─ open_man / weak closeout   (reliable: geometry)
      ├─ blow_by / beaten to rim    (reliable: kinematics + rim geometry)
      └─ no_hedge on screen         (experimental heuristic — flagged in the UI)
      ▼
data/cache/defense.json → tactical court view + attributed breakdown feed (app/web/defense.js)
```

- **Tracking source is the dataset's ground truth**, so we focus on the novel analytics layer (court
  projection, matchups, defensive-error attribution). Coordinates need no detection/homography here;
  the numpy DLT homography (`app/defense/homography.py`, reused from `app/tracking/court.py`) is kept
  for the live-footage path and is unit-tested.
- **Zero tokens, fully reproducible:** GT CSVs are fetched from GitHub; `make defense` builds the cache.

**Run:**
```bash
make defense                 # builds data/cache/defense.json from TrackID3x3 GT (downloads GT CSVs)
make run                     # → http://localhost:8000/defense
```
Set which take(s) via `DEFENSE_TAKES` in `.env` (e.g. `S1T1` or `S1T1,S1T2,S1T3` to concatenate).

**Honest caveats:** `open_man` and `blow_by` are reliable; `no_hedge` is an experimental heuristic
(expect false flags) and is labelled as such. Defender↔man matchups are nearest-neighbour
approximations, not true assignments. The 3x3 clips are short (~7s each).

---

## Real-Time Multimodal Event Engine (`/`)

It ingests a sports broadcast (simulated via YouTube clip replay), fuses signals from video,
audio, and commentary in real-time, and produces structured game events with confidence scoring,
human-in-the-loop review, and live observability — all in a polished web dashboard.

**Demo mode (no API key):** the pipeline runs fully in mock mode — all components active,
events detected, insights generated, HITL queue populated. Add an `ANTHROPIC_API_KEY` to
`.env` to enable live Claude vision + insight generation.

**Record → replay (video is the master clock):** the recommended demo flow runs Claude
**once** (`make cache`) over a chosen clip and writes a deterministic timeline to
`data/cache/timeline.json`. At runtime (`make run`) the dashboard video is the master clock:
the browser reports `video.currentTime` over the WebSocket and the server streams each cached
signal/event/insight the instant playback crosses its timestamp. So the crowd-noise graph
spikes exactly when the crowd in the video roars, event cards land on the play — and repeated
demos cost **zero tokens**. With no cache present, the live mock/Claude pipeline runs instead
(graceful fallback).

---

## Quick Start

```bash
# 1. Prerequisites: Python 3.11+, ffmpeg, yt-dlp, uv
#    (install ffmpeg + yt-dlp via Homebrew, uv via the installer)
brew install ffmpeg yt-dlp
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install Python deps
make setup

# 3. Set your clip and API key
cp .env.example .env
# Edit .env: set CLIP_URL to a full-game basketball video, CLIP_START_SECS to a
# continuous stretch of live play (skip pregame), and ANTHROPIC_API_KEY.

# 4. Download + extract the chosen window (one-time)
make fetch

# 5. Run Claude once and cache the timeline (one-time; the only step that spends tokens)
make cache

# 6. (Optional) Build the CV player-tracking overlay — torch-free, zero tokens
make models   # one-time: export YOLO ONNX models (isolated Python 3.12 env)
make track    # detect + track players/ball → data/cache/tracks.json (~6 min CPU)

# 7. Run the zero-token, video-synced demo
make run
# → open http://localhost:8000  → click ▶ to start
```

> **Why real game footage?** A continuous on-screen scoreboard, genuine crowd noise, and
> live commentary make the vision reads, audio-energy graph, and events line up with what
> you actually watch and hear. Use `CLIP_START_SECS` to land on live play and skip pregame.

To run tests:
```bash
make test
```

To run the offline evaluator:
```bash
make eval
```

---

## Architecture

```
YouTube clip (yt-dlp)
      │
      ▼
 ffmpeg extract
  ├─ frames (1 per 3s JPEG)
  └─ audio (16kHz mono WAV)
      │
      ▼
Broadcast Clock (1x real-time replay)
      │
      ├──► raw.frames ──► VisionAnalyzer ──► signal.vision ──┐
      │                   (Claude vision)                     │
      ├──► raw.audio  ──► AudioEnergyDetector ► signal.audio ├──► FusionEngine ──► events.fused
      │                   (NumPy RMS + z-score)               │         │
      └──► raw.audio  ──► CommentaryASR ──────► signal.text  ─┘         ▼
                          (whisper/mock)                       InsightGenerator ──► insights
                                                                         │
                                              events.fused (low-conf) ──► HITL Review Queue
                                                                         │
                                              All stages ──► obs/metrics ──► WebSocket ──► Dashboard
```

The **event bus** (`app/bus.py`) models Kafka/Pulsar topic semantics with asyncio queues.
In production, swap `bus.publish(topic, msg)` / `bus.subscribe(topic)` for producer/consumer
calls to your real broker — the rest of the pipeline is unchanged.

### Player Tracking — CV perception layer (`app/tracking/`)

The scoreboard/insight path uses Claude, but **spatial perception uses a dedicated computer-vision
stack** — mirroring how Genius Sports' **Second Spectrum** works (in-arena cameras + CV/ML producing
every player and ball coordinate 25×/sec, plus 3D pose). An LLM is the wrong tool for frame-rate
localization; a detector/tracker is.

```
clip.mp4 ─ffmpeg 8fps─► YOLO11m-pose (ONNX) ─► numpy ByteTrack-style tracker (persistent IDs)
                              │                      │
                        17 keypoints           team-colour k-means + best-effort jersey OCR
                        ball (YOLO11n)         approximate court homography (minimap)
                              └──────► data/cache/tracks.json ──► canvas overlay on the video
```

- **Torch-free / Python-3.14-safe:** inference runs on **ONNX Runtime** (no PyTorch in the runtime
  venv). Models are exported once via `make models` in an isolated Python 3.12 env.
- **Offline precompute, zero tokens:** `make track` writes `tracks.json`; the dashboard fetches it once
  and draws boxes / motion trails / pose skeletons / ball / a top-down minimap on a `<canvas>` over the
  video — synced to `video.currentTime` (the same master clock). In production the identical models run
  live at 60fps on GPU.

**Honest limitations (single moving broadcast camera, not a calibrated multi-camera rig):** track IDs
can swap on cuts/occlusions; ball detection is intermittent; jersey-number OCR is off unless
`rapidocr-onnxruntime` is installed and is usually unreadable at distance; the court minimap is
**approximate** (fixed-perspective homography) and drifts on pan/zoom.

**Two clock modes:**

- **Record** (`app/precompute.py`, `make cache`) drives the full async pipeline above once and
  captures every signal/event/insight to `data/cache/timeline.json` — the only step that calls Claude.
- **Replay** (`app/replay.py`, `make run`) makes the **dashboard video the master clock**: the
  browser streams `video.currentTime` over the WebSocket, and the server emits each cached item as
  playback crosses its `clip_ts`. This keeps the same bus + WebSocket fan-out + metrics, while making
  the visuals frame-accurate to what the viewer watches and hears — at zero token cost.

---

## How it maps to the Genius Sports JD

| JD Requirement | Implementation |
|---|---|
| **Optical tracking like Second Spectrum** (player/ball coordinates, pose) | `app/tracking/`: YOLO11m-pose + ball detection (ONNX Runtime, torch-free) → numpy multi-object tracker (persistent IDs) → team-colour grouping → pose skeletons → approximate court minimap, drawn as an augmented overlay on the broadcast |
| **Real-time streaming systems** converting broadcasts into structured events | Broadcast clock replays media at 1x; three concurrent async extractors publish to named topics; fusion engine consumes and emits events — all under wall-clock latency pressure |
| **Ingest and synchronize signals from video, audio, commentary** | `raw.frames` + `raw.audio` topics; VisionAnalyzer, AudioEnergyDetector, CommentaryASR each consume independently; FusionEngine aligns within a 5s temporal window |
| **Integrate modern AI models in multi-step pipelines** | Frame → Claude vision (scoreboard + action) → FusionEngine (confidence fusion) → Claude text (insight generation); mock fallback at every step |
| **Evaluation and observability frameworks** | Live metrics (latency p50/p95, throughput, confidence histogram, signal health) via WebSocket; offline evaluator (`make eval`) computes precision/recall/time-to-detect vs ground truth |
| **Uncertainty handling: confidence scoring, validation checks, HITL** | Weighted logistic confidence combining vision + audio + commentary evidence; score-delta bonus; `τ_auto` / `τ_review` thresholds; review queue with confirm/reject feeding back to `events.reviewed` |
| **Own systems end-to-end** | Single `make run` starts ingest → signals → fusion → insights → server → dashboard |
| **Graceful degradation** | No API key → mock layer; any extractor failing → fusion continues at reduced confidence with degraded-mode banner in UI |
| **Streaming systems tooling (preferred)** | Event bus documented as Kafka/Pulsar drop-in seam; topics, fan-out, backpressure all modeled |
| **Audio/video tooling (preferred)** | yt-dlp download, ffmpeg demux/resample, PCM window extraction, frame sampling |
| **Rust (preferred)** | The audio energy detector is the natural Rust hot-path — pure numeric, no GIL, microsecond-per-window; current impl is NumPy as a clear starting point |

---

## Component Reference

### Ingest (`app/ingest/`)

| File | Role |
|---|---|
| `downloader.py` | yt-dlp wrapper: downloads clip + triggers ffmpeg extraction |
| `media.py` | Loads frame paths and audio windows from disk |
| `clock.py` | Broadcast clock: replays frames + audio at 1x wall-clock speed |

### Signal Extractors (`app/signals/`)

| File | Role |
|---|---|
| `audio_energy.py` | Sliding-window RMS + z-score spike detection (crowd noise) |
| `vision.py` | Claude vision: reads scoreboard + classifies action; mock fallback |
| `commentary.py` | Optional faster-whisper ASR + excitement keyword scoring; mock fallback |

### Core Pipeline (`app/fusion/`, `app/insights/`, `app/hitl/`)

| File | Role |
|---|---|
| `fusion/engine.py` | Temporal alignment, confidence combination, dedup, threshold routing |
| `insights/generator.py` | Claude text play-by-play + mock templated fallback |
| `hitl/review.py` | Review queue: enqueue/decide/auto-expire; feedback to `events.reviewed` |

### Server + Observability (`app/server.py`, `app/obs/`)

| File | Role |
|---|---|
| `server.py` | FastAPI: WebSocket fan-out, REST API, pipeline lifecycle |
| `obs/metrics.py` | Latency p50/p95, throughput, confidence, signal health |

### Evaluation (`app/eval/`)

| File | Role |
|---|---|
| `evaluator.py` | Offline eval: match detected vs ground truth, compute precision/recall/latency |
| `ground_truth/clip1.json` | Sample annotation file (edit to match your clip) |

---

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(empty)_ | Leave blank for mock mode |
| `CLIP_URL` | _(example)_ | YouTube URL — prefer real full-game footage |
| `CLIP_START_SECS` | `0` | Start offset into the source (skip pregame; e.g. `125` = 2:05) |
| `CLIP_DURATION_SECS` | `120` | Window length in seconds; `0` = to end of source |
| `REPLAY_FROM_CACHE` | `true` | Replay `data/cache/timeline.json` when present (zero-token demo) |
| `VISION_SAMPLE_INTERVAL_SECS` | `3.0` | One vision read per N seconds of clip |
| `AUDIO_WINDOW_SECS` | `1.0` | Audio analysis window size |
| `AUDIO_SPIKE_ZSCORE` | `2.5` | Z-score threshold for crowd-noise spike |
| `CONF_THRESHOLD_AUTO` | `0.75` | Auto-accept above this confidence |
| `CONF_THRESHOLD_REVIEW` | `0.40` | Route to HITL queue above this |
| `REPLAY_SPEED` | `1.0` | 1.0 = real-time, 2.0 = faster demo |
| `LOG_LEVEL` | `INFO` | DEBUG for verbose signal output |

---

## Confidence Model

Events are scored via weighted combination of signal evidence:

```
conf = 0.55 × c_vision + 0.25 × c_audio + 0.20 × c_commentary
     + 0.08 × min(score_delta, 3)   # bonus for confirmed score change
```

- Vision score-delta is the strongest anchor (a score change can only mean a scoring event)
- Audio crowd-noise spike corroborates excitement/magnitude
- Commentary excitement keywords add linguistic confirmation
- Result capped at 1.0 and routed through `τ_auto` / `τ_review` thresholds

---

## Demo Script

1. **Prep (one-time):** `make fetch` (downloads the chosen window) → `make cache` (one Claude pass → `timeline.json`).
2. **Start demo:** `make run` → open `http://localhost:8000` → click **▶**. The video is the master clock; nothing streams until it plays.
3. **Signal lanes** (left column): the audio-energy bars spike exactly when the crowd in the video roars; vision tags + commentary appear as the video reaches each moment.
4. **Scoreboard**: updates as playback crosses each Claude scoreboard read.
5. **Events tab** (right): fused events land on the play, with confidence bar, team, clock, contributing signals.
6. **Review tab**: click "Confirm" or "Reject" on a low-confidence event — the badge count changes and the event moves to confirmed.
7. **Insights tab**: natural-language play-by-play streams in for each event.
8. **Pause / seek / loop**: pause freezes all lanes; resume continues; seeking back or looping clears the dashboard and re-streams in sync.
9. **Metrics tab**: architecture explanation + pipeline health (latencies measured during the recorded pass; counts grow live as the video plays).

**Zero-token:** with `data/cache/timeline.json` present you can remove `ANTHROPIC_API_KEY` entirely — the demo replays with no API calls.

**To show graceful degradation:** move `data/cache/timeline.json` aside and restart — the server falls back to the live mock/Claude pipeline with the degraded-mode banner, still producing events.

---

## Caveats

- YouTube clips are used locally for demo purposes only; respect YouTube ToS and copyright
- `CLIP_URL` defaults to a placeholder — replace it with an actual NBA/basketball highlight URL
- Vision model accuracy depends on clip quality and scoreboard legibility; CONF_THRESHOLD_AUTO can be adjusted
- Commentary ASR requires `uv sync --extra asr` to install faster-whisper; otherwise mocked
- This is a prototype, not a production system — see the Architecture section for the seams where real infrastructure would plug in

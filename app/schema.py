from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import time


class SignalKind(str, Enum):
    AUDIO = "audio"
    VISION = "vision"
    COMMENTARY = "commentary"


class EventType(str, Enum):
    MADE_TWO = "MADE_TWO"
    MADE_THREE = "MADE_THREE"
    DUNK = "DUNK"
    FREE_THROW = "FREE_THROW"
    TIMEOUT = "TIMEOUT"
    TURNOVER = "TURNOVER"
    FOUL = "FOUL"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    REBOUND = "REBOUND"
    STEAL = "STEAL"
    UNKNOWN = "UNKNOWN"


class Team(str, Enum):
    HOME = "HOME"
    AWAY = "AWAY"
    UNKNOWN = "UNKNOWN"


class ReviewDecision(str, Enum):
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


# --- Raw signals from ingest ---

class RawFrame(BaseModel):
    wall_ts: float = Field(default_factory=time.time)
    clip_ts: float  # seconds into clip
    frame_path: str
    frame_index: int


class AudioWindow(BaseModel):
    wall_ts: float = Field(default_factory=time.time)
    clip_ts: float
    window_index: int
    duration_secs: float
    samples_path: str  # path to .npy file


# --- Extracted signals (published to bus topics) ---

class AudioSignal(BaseModel):
    kind: SignalKind = SignalKind.AUDIO
    wall_ts: float = Field(default_factory=time.time)
    clip_ts: float
    rms: float
    peak: float
    zscore: float
    is_spike: bool
    confidence: float  # 0-1


class VisionScoreboard(BaseModel):
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    clock: Optional[str] = None
    quarter: Optional[int] = None
    score_changed: bool = False
    score_delta: int = 0  # points scored vs previous read


class VisionSignal(BaseModel):
    kind: SignalKind = SignalKind.VISION
    wall_ts: float = Field(default_factory=time.time)
    clip_ts: float
    frame_index: int
    action: EventType = EventType.UNKNOWN
    team: Team = Team.UNKNOWN
    court_region: Optional[str] = None
    scoreboard: VisionScoreboard = Field(default_factory=VisionScoreboard)
    confidence: float
    mock: bool = False


class CommentarySignal(BaseModel):
    kind: SignalKind = SignalKind.COMMENTARY
    wall_ts: float = Field(default_factory=time.time)
    clip_ts: float
    text: str = ""
    excitement_score: float = 0.0
    keywords: list[str] = Field(default_factory=list)
    confidence: float
    mock: bool = False


# --- Fused event output ---

class FusedEvent(BaseModel):
    event_id: str
    event_type: EventType
    team: Team
    clip_ts: float
    wall_ts: float = Field(default_factory=time.time)
    confidence: float
    audio_evidence: Optional[AudioSignal] = None
    vision_evidence: Optional[VisionSignal] = None
    commentary_evidence: Optional[CommentarySignal] = None
    auto_accepted: bool = False
    needs_review: bool = False
    scoreboard: Optional[VisionScoreboard] = None


class ReviewItem(BaseModel):
    event: FusedEvent
    queued_at: float = Field(default_factory=time.time)
    decision: Optional[ReviewDecision] = None
    decided_at: Optional[float] = None


class Insight(BaseModel):
    event_id: str
    text: str
    generated_at: float = Field(default_factory=time.time)
    mock: bool = False


# --- Observability ---

class SignalHealth(BaseModel):
    audio_ok: bool = True
    vision_ok: bool = True
    commentary_ok: bool = True
    mock_mode: bool = False
    degraded: bool = False

    @property
    def status_text(self) -> str:
        if self.mock_mode:
            return "MOCK MODE — no API key"
        if self.degraded:
            return "DEGRADED — some signals unavailable"
        return "OK"


class Metrics(BaseModel):
    events_total: int = 0
    events_auto: int = 0
    events_review: int = 0
    events_rejected: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    audio_spikes_total: int = 0
    vision_reads_total: int = 0
    insights_total: int = 0
    health: SignalHealth = Field(default_factory=SignalHealth)

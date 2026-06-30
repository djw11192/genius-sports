from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    clip_url: str = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    clip_start_secs: int = 0       # seconds into the source video to start the window
    clip_duration_secs: int = 120

    # Replay from a pre-computed timeline cache (zero-token demo) when present.
    replay_from_cache: bool = True

    vision_sample_interval_secs: float = 3.0
    audio_window_secs: float = 1.0
    audio_spike_zscore: float = 2.5
    whisper_model: str = "base"  # faster-whisper model for commentary ASR

    # Defensive analytics (TrackID3x3 GT). Comma-separated takes concatenated into one timeline.
    defense_takes: str = "S1T1"

    # Player tracking (CV perception layer)
    tracking_fps: float = 8.0          # frames/sec sampled for detection+tracking
    tracking_person_conf: float = 0.20
    tracking_ball_conf: float = 0.12
    tracking_min_box_frac: float = 0.04  # ignore players shorter than this frac of frame H (distant crowd)
    # Court band: keep only detections whose FEET fall on the visible floor, rejecting the
    # dense stands above the court and the courtside row below it (as fractions of frame H).
    tracking_court_top_frac: float = 0.40
    tracking_court_bottom_frac: float = 0.95

    conf_threshold_auto: float = 0.75
    conf_threshold_review: float = 0.40

    replay_speed: float = 1.0
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    @property
    def has_api_key(self) -> bool:
        return bool(self.anthropic_api_key.strip())

    @property
    def data_dir(self) -> Path:
        return Path("data")

    @property
    def clip_path(self) -> Path:
        return self.data_dir / "clip.mp4"

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def audio_path(self) -> Path:
        return self.data_dir / "audio.wav"

    @property
    def audio_crowd_path(self) -> Path:
        """Crowd-isolated track (stereo side channel) for spike detection."""
        return self.data_dir / "audio_crowd.wav"

    @property
    def cache_path(self) -> Path:
        """Pre-computed replay timeline (one Claude pass, cached for zero-token demos)."""
        return self.data_dir / "cache" / "timeline.json"

    @property
    def tracks_path(self) -> Path:
        """Pre-computed player-tracking overlay data (CV perception layer)."""
        return self.data_dir / "cache" / "tracks.json"

    @property
    def calibration_path(self) -> Path:
        """Static-camera 4-point homography calibration (defense analytics)."""
        return self.data_dir / "cache" / "calibration.json"

    @property
    def defense_path(self) -> Path:
        """Pre-computed defensive-breakdown analytics (tracks + court coords + events)."""
        return self.data_dir / "cache" / "defense.json"

    @property
    def models_dir(self) -> Path:
        return Path("models")

    @property
    def pose_model_path(self) -> Path:
        return self.models_dir / "yolo11m-pose.onnx"

    @property
    def ball_model_path(self) -> Path:
        return self.models_dir / "yolo11n.onnx"


settings = Settings()

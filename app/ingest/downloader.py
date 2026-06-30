"""Download a YouTube clip and pre-extract sampled frames + audio with ffmpeg."""
from __future__ import annotations
import asyncio
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from app.config import settings

log = logging.getLogger(__name__)


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    log.debug("running: %s", " ".join(cmd))
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def download_clip() -> Path:
    """
    Download clip from settings.clip_url → data/clip.mp4.

    Uses a pre-merged single-stream format to avoid the yt-dlp+ffmpeg 403 issue:
    when yt-dlp hands stream URLs to ffmpeg for merging, YouTube blocks ffmpeg's
    direct HTTP requests. By selecting a pre-merged mp4 stream, yt-dlp downloads
    it directly without invoking ffmpeg over HTTP. We then trim locally with ffmpeg.
    """
    settings.data_dir.mkdir(exist_ok=True)
    out = settings.clip_path
    raw = settings.data_dir / "clip_raw.mp4"

    if out.exists():
        log.info("clip already exists at %s, skipping download", out)
        return out

    needs_trim = settings.clip_duration_secs > 0 or settings.clip_start_secs > 0

    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp not found. Run: brew install yt-dlp")

    # Select a pre-merged stream — avoids ffmpeg being called over YouTube's CDN URLs.
    # Prefer ≤720p mp4 for reasonable file size; fall back progressively.
    fmt = (
        "best[height<=720][ext=mp4]"
        "/best[height<=480][ext=mp4]"
        "/best[ext=mp4]"
        "/best"
    )
    dl_target = raw if needs_trim else out
    cmd = [
        yt_dlp,
        "--format", fmt,
        "--output", str(dl_target),
        "--no-playlist",
        "--no-part",
    ]
    cmd.append(settings.clip_url)
    log.info("downloading clip from %s …", settings.clip_url)
    result = _run(cmd, check=False)
    if result.returncode != 0:
        log.error("yt-dlp stderr: %s", result.stderr[-2000:])
        raise RuntimeError(f"yt-dlp failed (code {result.returncode})")

    # Trim to the chosen window using local ffmpeg (no network access).
    # We re-encode (rather than -c copy) so a non-zero start offset lands
    # frame-accurately with audio/video in sync — important since the demo's
    # event timestamps must match the player's currentTime exactly.
    if needs_trim and raw.exists():
        ffmpeg = shutil.which("ffmpeg")
        trim_cmd = [ffmpeg]
        if settings.clip_start_secs > 0:
            trim_cmd += ["-ss", str(settings.clip_start_secs)]
        trim_cmd += ["-i", str(raw)]
        if settings.clip_duration_secs > 0:
            trim_cmd += ["-t", str(settings.clip_duration_secs)]
        trim_cmd += [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-movflags", "+faststart",
            str(out),
            "-hide_banner", "-loglevel", "warning",
        ]
        log.info(
            "trimming window: start=%ds duration=%ds …",
            settings.clip_start_secs, settings.clip_duration_secs,
        )
        _run(trim_cmd)
        raw.unlink(missing_ok=True)

    log.info("downloaded → %s", out)
    return out


def extract_frames(clip: Path) -> Path:
    """Extract one JPEG frame every VISION_SAMPLE_INTERVAL_SECS seconds."""
    out_dir = settings.frames_dir
    out_dir.mkdir(exist_ok=True)

    existing = sorted(out_dir.glob("frame_*.jpg"))
    if existing:
        log.info("%d frames already extracted, skipping", len(existing))
        return out_dir

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Run: brew install ffmpeg")

    interval = settings.vision_sample_interval_secs
    cmd = [
        ffmpeg, "-i", str(clip),
        "-vf", f"fps=1/{interval}",
        "-q:v", "2",
        str(out_dir / "frame_%05d.jpg"),
        "-hide_banner", "-loglevel", "warning",
    ]
    log.info("extracting frames (1 per %.1fs) …", interval)
    _run(cmd)
    frames = sorted(out_dir.glob("frame_*.jpg"))
    log.info("extracted %d frames → %s", len(frames), out_dir)
    return out_dir


def _probe_channels(clip: Path) -> int:
    """Return the number of audio channels in the clip (0 if unknown)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0
    result = _run([
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels", "-of", "default=noprint_wrappers=1:nokey=1",
        str(clip),
    ], check=False)
    try:
        return int(result.stdout.strip())
    except (ValueError, AttributeError):
        return 0


def extract_audio(clip: Path) -> Path:
    """
    Extract a mono 16kHz full-mix WAV for ASR + duration, plus a crowd-isolated WAV
    for spike detection.

    Crowd isolation uses the stereo difference (side) channel: commentary is mixed to
    the center (equal L/R) and cancels in L−R, while crowd/arena ambience — which is
    spread across the stereo field — survives. If the source is mono, we fall back to
    the full mix (no isolation possible) so the pipeline still runs.
    """
    out = settings.audio_path
    crowd = settings.audio_crowd_path
    ffmpeg = shutil.which("ffmpeg")

    if not out.exists():
        log.info("extracting full-mix audio → %s", out)
        _run([
            ffmpeg, "-i", str(clip),
            "-ac", "1", "-ar", "16000", "-vn", str(out),
            "-hide_banner", "-loglevel", "warning",
        ])

    if not crowd.exists():
        channels = _probe_channels(clip)
        if channels >= 2:
            log.info("extracting crowd-isolated audio (stereo side channel) → %s", crowd)
            _run([
                ffmpeg, "-i", str(clip),
                # mono = 0.5*(L - R): cancels center-panned commentary, keeps crowd
                "-af", "pan=mono|c0=0.5*c0-0.5*c1",
                "-ar", "16000", "-vn", str(crowd),
                "-hide_banner", "-loglevel", "warning",
            ])
        else:
            log.warning("source audio is mono — crowd isolation unavailable, using full mix")
            shutil.copyfile(out, crowd)

    log.info("audio extracted → %s (+ crowd %s)", out, crowd)
    return out


def prepare_all() -> tuple[Path, Path, Path]:
    """Download and extract everything. Returns (clip, frames_dir, audio)."""
    clip = download_clip()
    frames_dir = extract_frames(clip)
    audio = extract_audio(clip)
    return clip, frames_dir, audio


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    prepare_all()
    print("Ready. Run: make run")

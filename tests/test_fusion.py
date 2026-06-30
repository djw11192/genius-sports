import pytest
from app.fusion.engine import FusionEngine, _combine_confidence
from app.schema import (
    AudioSignal, CommentarySignal, EventType, FusedEvent,
    Team, VisionScoreboard, VisionSignal,
)


def make_vision(action=EventType.MADE_THREE, team=Team.HOME, score_changed=False, score_delta=0, conf=0.8):
    return VisionSignal(
        clip_ts=10.0,
        frame_index=3,
        action=action,
        team=team,
        scoreboard=VisionScoreboard(
            home_score=5, away_score=2,
            score_changed=score_changed,
            score_delta=score_delta,
        ),
        confidence=conf,
    )


def make_audio(is_spike=True, conf=0.7):
    return AudioSignal(clip_ts=9.5, rms=0.05, peak=0.1, zscore=3.5, is_spike=is_spike, confidence=conf)


def make_commentary(conf=0.8):
    return CommentarySignal(clip_ts=10.2, text="from downtown!", excitement_score=0.8, keywords=["from downtown"], confidence=conf)


def test_combine_confidence_all_signals():
    vision = make_vision(score_changed=True, score_delta=3)
    audio = make_audio()
    commentary = make_commentary()
    conf = _combine_confidence(vision, audio, commentary)
    assert conf > 0.75  # strong combined signal
    assert conf <= 1.0


def test_combine_confidence_vision_only():
    vision = make_vision(conf=0.9)
    conf = _combine_confidence(vision, None, None)
    assert 0.45 < conf < 0.55  # 0.55 * 0.9


def test_combine_confidence_score_delta_bonus():
    vision_no_delta = make_vision(score_changed=False, score_delta=0)
    vision_with_delta = make_vision(score_changed=True, score_delta=3)
    c1 = _combine_confidence(vision_no_delta, None, None)
    c2 = _combine_confidence(vision_with_delta, None, None)
    assert c2 > c1  # bonus applied


def test_combine_confidence_capped_at_1():
    vision = make_vision(conf=1.0, score_changed=True, score_delta=3)
    audio = make_audio(conf=1.0)
    commentary = make_commentary(conf=1.0)
    conf = _combine_confidence(vision, audio, commentary)
    assert conf == 1.0


def test_fusion_engine_emits_event():
    engine = FusionEngine()
    # A made three must be corroborated by a +3 scoreboard change.
    vision = make_vision(action=EventType.MADE_THREE, team=Team.HOME, conf=0.85,
                         score_changed=True, score_delta=3)
    audio = make_audio(is_spike=True, conf=0.8)
    engine.ingest_audio(audio)
    event = engine.try_fuse(vision)
    assert event is not None
    assert event.event_type == EventType.MADE_THREE


def test_fusion_engine_dedup():
    engine = FusionEngine()
    vision = make_vision(conf=0.85, score_changed=True, score_delta=3)
    engine.ingest_audio(make_audio())
    event1 = engine.try_fuse(vision)
    event2 = engine.try_fuse(vision)  # same type, same clip_ts
    assert event1 is not None
    assert event2 is None  # deduped


def test_fusion_engine_low_confidence_suppressed():
    engine = FusionEngine()
    # Very low confidence vision with no audio/commentary
    vision = make_vision(conf=0.1, action=EventType.UNKNOWN, score_changed=False)
    event = engine.try_fuse(vision)
    assert event is None


def test_scoring_requires_score_change():
    """A 'made shot' read with no scoreboard change is suppressed (e.g. shooting foul)."""
    engine = FusionEngine()
    vision = make_vision(action=EventType.DUNK, conf=0.9, score_changed=False)
    assert engine.try_fuse(vision) is None


def test_free_throw_from_score_delta():
    """A +1 score change is a free throw, regardless of the vision action word."""
    engine = FusionEngine()
    vision = make_vision(action=EventType.UNKNOWN, conf=0.8, score_changed=True, score_delta=1)
    event = engine.try_fuse(vision)
    assert event is not None
    assert event.event_type == EventType.FREE_THROW


def test_nonscoring_event_without_score_change():
    """Non-scoring actions (steal, rebound, ...) emit on the vision read alone."""
    engine = FusionEngine()
    vision = make_vision(action=EventType.STEAL, conf=0.9, score_changed=False)
    event = engine.try_fuse(vision)
    assert event is not None
    assert event.event_type == EventType.STEAL

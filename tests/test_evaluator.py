import pytest
from app.eval.evaluator import match_events, evaluate
from pathlib import Path


def make_event(event_type, clip_ts, confidence=0.8):
    return {"event_type": event_type, "clip_ts": clip_ts, "confidence": confidence}


def test_perfect_match():
    truth = [make_event("MADE_THREE", 10.0), make_event("DUNK", 20.0)]
    detected = [make_event("MADE_THREE", 10.5), make_event("DUNK", 20.2)]
    tp, fn, fp = match_events(truth, detected)
    assert len(tp) == 2
    assert len(fn) == 0
    assert len(fp) == 0


def test_missed_event():
    truth = [make_event("MADE_THREE", 10.0), make_event("DUNK", 20.0)]
    detected = [make_event("MADE_THREE", 10.5)]
    tp, fn, fp = match_events(truth, detected)
    assert len(tp) == 1
    assert len(fn) == 1  # DUNK missed
    assert fn[0]["event_type"] == "DUNK"


def test_false_positive():
    truth = [make_event("MADE_THREE", 10.0)]
    detected = [make_event("MADE_THREE", 10.5), make_event("DUNK", 50.0)]
    tp, fn, fp = match_events(truth, detected)
    assert len(tp) == 1
    assert len(fp) == 1  # DUNK is FP


def test_wrong_type_no_match():
    truth = [make_event("MADE_THREE", 10.0)]
    detected = [make_event("DUNK", 10.1)]  # same time, wrong type
    tp, fn, fp = match_events(truth, detected)
    assert len(tp) == 0
    assert len(fn) == 1
    assert len(fp) == 1


def test_outside_window_no_match():
    truth = [make_event("MADE_THREE", 10.0)]
    detected = [make_event("MADE_THREE", 20.0)]  # > 5s away
    tp, fn, fp = match_events(truth, detected)
    assert len(tp) == 0


def test_metrics_precision_recall():
    truth = [make_event("DUNK", t) for t in [10, 20, 30]]
    detected = [make_event("DUNK", t + 0.5) for t in [10, 20]]  # miss one
    tp, fn, fp = match_events(truth, detected)
    precision = len(tp) / (len(tp) + len(fp)) if (len(tp) + len(fp)) else 0
    recall = len(tp) / (len(tp) + len(fn)) if (len(tp) + len(fn)) else 0
    assert precision == 1.0  # no FPs
    assert abs(recall - 2/3) < 0.01


def test_evaluate_missing_files():
    result = evaluate(Path("nonexistent.json"), Path("also_nonexistent.json"))
    assert "error" in result

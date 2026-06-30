"""
Offline evaluator — compares detected events against a ground truth annotation file.

Outputs precision, recall, F1, and median time-to-detect (latency from clip_ts of the
ground truth event to clip_ts of the detected event).

Usage:
  make eval
  uv run python -m app.eval.evaluator [--events data/detected_events.json] [--truth app/eval/ground_truth/clip1.json]

The detected_events.json file is written automatically when the pipeline runs.
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_DEFAULT_TRUTH = Path("app/eval/ground_truth/clip1.json")
_DEFAULT_DETECTED = Path("data/detected_events.json")

# Two events "match" if same type and within this many seconds of each other
_MATCH_WINDOW_SECS = 5.0


def load_events(path: Path) -> list[dict]:
    if not path.exists():
        log.warning("file not found: %s", path)
        return []
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("events", [])


def match_events(truth: list[dict], detected: list[dict]) -> tuple[list, list, list]:
    """
    Greedy matching: for each ground-truth event, find the closest detected event of the
    same type within MATCH_WINDOW_SECS. Returns (tp_pairs, unmatched_truth, unmatched_det).
    """
    used_det = set()
    tp_pairs = []
    unmatched_truth = []

    for gt in truth:
        best_idx = None
        best_delta = float("inf")
        for i, det in enumerate(detected):
            if i in used_det:
                continue
            if det.get("event_type") != gt.get("event_type"):
                continue
            delta = abs(det.get("clip_ts", 0) - gt.get("clip_ts", 0))
            if delta <= _MATCH_WINDOW_SECS and delta < best_delta:
                best_delta = delta
                best_idx = i
        if best_idx is not None:
            tp_pairs.append((gt, detected[best_idx], best_delta))
            used_det.add(best_idx)
        else:
            unmatched_truth.append(gt)

    unmatched_det = [det for i, det in enumerate(detected) if i not in used_det]
    return tp_pairs, unmatched_truth, unmatched_det


def evaluate(truth_path: Path, detected_path: Path) -> dict:
    truth = load_events(truth_path)
    detected = load_events(detected_path)

    if not truth:
        return {"error": f"No ground truth found at {truth_path}"}
    if not detected:
        return {"error": f"No detected events found at {detected_path}. Run the pipeline first."}

    tp_pairs, fn_events, fp_events = match_events(truth, detected)

    tp = len(tp_pairs)
    fp = len(fp_events)
    fn = len(fn_events)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    latencies = [delta for _, _, delta in tp_pairs]
    median_latency = float(np.median(latencies)) if latencies else 0.0
    p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0

    return {
        "summary": {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn,
            "median_latency_secs": round(median_latency, 2),
            "p95_latency_secs": round(p95_latency, 2),
        },
        "true_positives": [
            {
                "event_type": gt["event_type"],
                "truth_clip_ts": gt["clip_ts"],
                "detected_clip_ts": det["clip_ts"],
                "delta_secs": round(delta, 2),
                "confidence": det.get("confidence"),
            }
            for gt, det, delta in tp_pairs
        ],
        "false_negatives": fn_events,
        "false_positives": [{"event_type": d.get("event_type"), "clip_ts": d.get("clip_ts"), "confidence": d.get("confidence")} for d in fp_events],
    }


def print_report(result: dict) -> None:
    if "error" in result:
        print(f"ERROR: {result['error']}")
        return
    s = result["summary"]
    print("\n" + "="*48)
    print("  CourtVision — Offline Evaluation Report")
    print("="*48)
    print(f"  Precision:         {s['precision']:.1%}")
    print(f"  Recall:            {s['recall']:.1%}")
    print(f"  F1 Score:          {s['f1']:.1%}")
    print(f"  TP / FP / FN:      {s['tp']} / {s['fp']} / {s['fn']}")
    print(f"  Median latency:    {s['median_latency_secs']:.2f}s")
    print(f"  p95 latency:       {s['p95_latency_secs']:.2f}s")
    print("="*48)
    if result.get("false_negatives"):
        print("\n  Missed events (FN):")
        for fn in result["false_negatives"]:
            print(f"    - {fn.get('event_type')} @{fn.get('clip_ts')}s")
    if result.get("false_positives"):
        print("\n  False positives (FP):")
        for fp in result["false_positives"]:
            print(f"    - {fp.get('event_type')} @{fp.get('clip_ts')}s conf={fp.get('confidence')}")
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default=str(_DEFAULT_DETECTED))
    parser.add_argument("--truth", default=str(_DEFAULT_TRUTH))
    args = parser.parse_args()

    result = evaluate(Path(args.truth), Path(args.events))
    print_report(result)

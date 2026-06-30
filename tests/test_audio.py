import numpy as np
import pytest
from collections import deque


# Test the audio energy functions directly (extracted for unit testing)
def rms(samples):
    return float(np.sqrt(np.mean(samples ** 2)))


def zscore(value, history):
    if len(history) < 5:
        return 0.0
    arr = np.array(list(history))
    std = arr.std()
    if std < 1e-8:
        return 0.0
    return float((value - arr.mean()) / std)


def test_rms_silent():
    samples = np.zeros(1600)
    assert rms(samples) == 0.0


def test_rms_sine():
    t = np.linspace(0, 1, 16000)
    samples = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    r = rms(samples)
    assert 0.69 < r < 0.72  # RMS of sine wave is 1/sqrt(2) ≈ 0.707


def test_zscore_insufficient_history():
    history = deque([0.1, 0.2, 0.1], maxlen=60)
    assert zscore(0.5, history) == 0.0


def test_zscore_spike_detected():
    # History with small variance around a low mean
    import random
    rng = random.Random(42)
    history = deque([0.01 + rng.uniform(-0.001, 0.001) for _ in range(30)], maxlen=60)
    # A value far above baseline should yield high z-score
    z = zscore(0.5, history)
    assert z > 5.0


def test_zscore_constant_history():
    # Constant history → std=0 → zscore=0
    history = deque([0.1] * 10, maxlen=60)
    assert zscore(0.1, history) == 0.0

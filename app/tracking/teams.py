"""
Team assignment by jersey colour (pure numpy k-means).

We sample each player's torso colour over the whole clip, average per track, then cluster
the per-track averages into 3 groups: the two largest become teams A/B, the smallest is
treated as referees/other. Clustering per-track (not per-frame) keeps labels stable.
"""
from __future__ import annotations
import numpy as np


def torso_color(img: np.ndarray, box: list[float]) -> np.ndarray | None:
    """Median jersey RGB of the upper-central torso, excluding near-white/black/grey pixels
    (court glare, shadows, skin) so the colour reflects the actual kit. (H,W,3) RGB uint8."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    tx1 = int(max(0, x1 + 0.25 * bw)); tx2 = int(min(w, x2 - 0.25 * bw))
    ty1 = int(max(0, y1 + 0.15 * bh)); ty2 = int(min(h, y1 + 0.45 * bh))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    crop = img[ty1:ty2, tx1:tx2].reshape(-1, 3).astype(np.float32)
    if crop.size == 0:
        return None
    mx, mn = crop.max(1), crop.min(1)
    sat = (mx - mn) / (mx + 1e-6)          # saturation proxy
    keep = (mx < 235) & (mx > 35) & (sat > 0.12)  # drop white/black/grey
    sel = crop[keep] if keep.sum() >= 8 else crop
    return np.median(sel, axis=0).astype(np.float32)


def _kmeans(x: np.ndarray, k: int, iters: int = 30, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # k-means++-ish init: first random, rest farthest
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(x[np.argmax(d)])
    centers = np.array(centers, dtype=np.float32)
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        d = np.sum((x[:, None] - centers[None]) ** 2, axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            if (labels == j).any():
                centers[j] = x[labels == j].mean(axis=0)
    return labels, centers


# Display colours per label (RGB) used by the overlay
TEAM_COLORS = {"A": [56, 189, 248], "B": [248, 113, 113], "REF": [203, 213, 225]}


def assign_teams(track_colors: dict[int, list[np.ndarray]]) -> dict[int, str]:
    """track_id → list of torso colours over time. Returns track_id → 'A' | 'B'.

    Two-team split: cleaner and more demo-robust than guessing referees, which broadcast
    colour clustering does poorly (a couple of refs misjoin the nearest team — acceptable).
    """
    ids = [i for i, cs in track_colors.items() if cs]
    if len(ids) < 2:
        return {i: "A" for i in ids}
    avg = np.array([np.median(track_colors[i], axis=0) for i in ids], dtype=np.float32)
    labels, centers = _kmeans(avg, 2)
    # Label the brighter-blue cluster 'A' deterministically (stable colours across runs)
    a_cluster = int(np.argmax(centers[:, 2] - centers[:, 0]))  # higher blue-minus-red
    return {ids[n]: ("A" if int(labels[n]) == a_cluster else "B") for n in range(len(ids))}

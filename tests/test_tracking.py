import numpy as np

from app.tracking.detector import nms, letterbox, _xywh2xyxy
from app.tracking.tracker import MultiObjectTracker, _iou
from app.tracking.teams import assign_teams
from app.tracking.court import CourtMapper


def test_nms_suppresses_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [100, 100, 110, 110]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, iou_thr=0.45)
    assert 0 in keep and 2 in keep  # highest of the overlap pair + the distant box
    assert 1 not in keep            # suppressed by box 0


def test_nms_empty():
    assert nms(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)) == []


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
    iou = _iou(a, b)
    assert iou[0, 0] == 1.0
    assert 0.0 < iou[0, 1] < 0.2


def test_letterbox_shape():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    blob, r, dw, dh = letterbox(img, 640)
    assert blob.shape == (1, 3, 640, 640)
    assert 0 < r <= 1


def test_xywh2xyxy():
    b = np.array([[50, 50, 20, 10]], dtype=np.float32)  # cx,cy,w,h
    o = _xywh2xyxy(b)
    assert list(o[0]) == [40, 45, 60, 55]


def test_tracker_id_persistence():
    """A box drifting slightly each frame keeps the same track ID."""
    tr = MultiObjectTracker(min_hits=2)
    ids = []
    box = [100.0, 100.0, 150.0, 200.0]
    for step in range(5):
        b = [box[0] + step * 3, box[1] + step * 3, box[2] + step * 3, box[3] + step * 3]
        out = tr.update([b])
        if out:
            ids.append(out[0][0])
    assert len(ids) >= 3
    assert len(set(ids)) == 1  # one stable identity


def test_tracker_distinct_objects_get_distinct_ids():
    tr = MultiObjectTracker(min_hits=1)
    out1 = tr.update([[0, 0, 20, 40], [300, 0, 320, 40]])
    out2 = tr.update([[2, 1, 22, 41], [302, 1, 322, 41]])
    ids = {i for i, _ in out2}
    assert len(ids) == 2


def test_assign_teams_separates_colors():
    # two clear colour clusters → two teams
    blue = [np.array([20, 40, 200], dtype=np.float32) for _ in range(3)]
    red = [np.array([200, 40, 30], dtype=np.float32) for _ in range(3)]
    colors = {1: blue, 2: blue, 3: red, 4: red}
    teams = assign_teams(colors)
    assert teams[1] == teams[2]
    assert teams[3] == teams[4]
    assert teams[1] != teams[3]


def test_court_mapper_projects_into_unit_square():
    cm = CourtMapper(1280, 720)
    # a point near the bottom-centre of the frame should land on-court
    pt = cm.project_foot([620, 600, 660, 680])
    assert pt is not None
    assert 0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0

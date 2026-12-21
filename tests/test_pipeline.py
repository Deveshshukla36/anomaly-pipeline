from pathlib import Path

import numpy as np
import pytest

from pipeline.models import Windows
from pipeline.threshold import HourlyThreshold

MODELS = Path(__file__).parent.parent / "models"


def test_window_is_oldest_to_newest():
    w = Windows(2, w=4)
    for v in range(6):
        win, prev, ready = w.push(np.array([1]), np.full((1, 4), v, np.float32))
    assert win[0, :, 0].tolist() == [2, 3, 4, 5]
    assert prev[0, 0] == 4 and ready[0]


def test_duplicate_sensor_in_one_batch_keeps_order():
    w = Windows(1, w=3)
    win, _, _ = w.push(np.zeros(3, int), np.arange(12, dtype=np.float32).reshape(3, 4))
    assert win[2, :, 0].tolist() == [0, 4, 8]


def test_clipped_updates_do_not_ratchet_threshold_down():
    rng = np.random.default_rng(0)
    th = HourlyThreshold(q=0.99, size=5000, init=[rng.normal(size=5000)] * 24)
    start = th.thr[3]
    for _ in range(20):
        s = rng.normal(size=2000).astype(np.float32)
        th.update(np.minimum(s, th(np.full(2000, 3))), np.full(2000, 3))
        th.refresh()
    assert abs(th.thr[3] - start) < 0.15


def test_hours_get_their_own_threshold():
    rng = np.random.default_rng(1)
    th = HourlyThreshold(q=0.99, init=[rng.normal(scale=1 + h / 6, size=3000) for h in range(24)])
    assert th.thr[23] > 2 * th.thr[0]


@pytest.mark.skipif(not (MODELS / "meta.json").exists(), reason="run python -m pipeline.train first")
def test_detector_flags_large_spike():
    from pipeline.detector import build
    from pipeline.sim import Sim
    det, sim = build("t"), Sim(200, 0, seed=5)
    for _ in range(40):  # fill windows
        s = np.arange(200)
        x, _ = sim.step(s, 3.0)
        det.process([{"s": int(a), "h": 3.0, "x": b, "t": 0} for a, b in zip(s, x)])
    x, _ = sim.step(np.array([7]), 3.0)
    x[0, 1] += 8.0
    alerts = det.process([{"s": 7, "h": 3.0, "x": x[0], "t": 0, "y": True}])
    assert alerts and alerts[0]["s"] == 7 and alerts[0]["feat"] == "latency"

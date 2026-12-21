"""Kafka consumer -> parallel IF + LSTM-AE scoring -> hourly threshold -> Redis.

Run several replicas: they share the `detectors` consumer group, Kafka splits
partitions between them, and keying by sensor id keeps each sensor's window
on one replica.
"""
import os
import socket
from pathlib import Path
import time

import numpy as np
import orjson

from .models import Scorer
from .threshold import HourlyThreshold
from .sim import FEATURES

MODELS = os.getenv("MODELS", str(Path(__file__).parent.parent / "models"))
SENSORS = int(os.getenv("SENSORS", 200))
MAX_ALERTS_PER_BATCH = 40


class Detector:
    def __init__(self, scorer, thr, worker=None):
        self.sc, self.th = scorer, thr
        self.worker = worker or socket.gethostname()
        self._reset()
        self.last_refresh = time.time()

    def _reset(self):
        self.n = self.n_alert = self.tp = self.fp = self.fn = 0
        self.batch_ms, self.scores, self.mark = [], [], time.time()

    def process(self, evs):
        t = time.perf_counter()
        s = np.fromiter((e["s"] for e in evs), np.int64, len(evs))
        h = np.fromiter((e["h"] for e in evs), np.float32, len(evs))
        x = np.array([e["x"] for e in evs], np.float32)
        y = np.fromiter((e.get("y", False) for e in evs), bool, len(evs))
        comb, zi, za = self.sc.score(s, x)
        self.h = float(h[-1])
        thr = self.th(h)
        hit = comb > thr
        self.th.update(np.minimum(comb, thr), h)  # clip, not drop: dropping ratchets thresholds down
        if time.time() - self.last_refresh > 2:
            self.th.refresh(); self.last_refresh = time.time()

        now = int(time.time() * 1000)
        alerts = []
        for i in np.flatnonzero(hit)[:MAX_ALERTS_PER_BATCH]:
            f = int(np.argmax(np.abs((x[i] - self.sc.mu) / self.sc.sd)))
            alerts.append({
                "s": int(s[i]), "h": round(float(h[i]), 2), "score": round(float(comb[i]), 3),
                "thr": round(float(thr[i]), 3), "if": round(float(zi[i]), 2), "ae": round(float(za[i]), 2),
                "feat": FEATURES[f], "truth": bool(y[i]), "t": evs[i]["t"], "det": now, "w": self.worker,
            })
        self.n += len(evs); self.n_alert += int(hit.sum())
        self.tp += int((hit & y).sum()); self.fp += int((hit & ~y).sum()); self.fn += int((~hit & y).sum())
        self.batch_ms.append((time.perf_counter() - t) * 1000)
        self.scores.append(comb)
        return alerts

    def stats(self):
        dt = time.time() - self.mark
        sc = np.concatenate(self.scores) if self.scores else np.zeros(1)
        out = {
            "w": self.worker, "eps": round(self.n / dt), "alerts": self.n_alert,
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "batch_ms": round(float(np.median(self.batch_ms)), 2) if self.batch_ms else 0,
            "p50": round(float(np.median(sc)), 3), "p99": round(float(np.quantile(sc, 0.99)), 3),
            "thr": [None if not np.isfinite(v) else round(float(v), 3) for v in self.th.thr],
            "t": int(time.time() * 1000), "h": round(getattr(self, "h", 0.0), 3),
        }
        self._reset()
        return out


def build(worker=None):
    sc = Scorer.load(MODELS, SENSORS)
    return Detector(sc, HourlyThreshold(init=sc.m["calib"]), worker)


def run_kafka():
    from confluent_kafka import Consumer
    import redis

    r = redis.Redis.from_url(os.getenv("REDIS", "redis://redis:6379"))
    c = Consumer({
        "bootstrap.servers": os.getenv("KAFKA", "kafka:9092"), "group.id": "detectors",
        "auto.offset.reset": "latest", "fetch.wait.max.ms": 10, "fetch.min.bytes": 1,
    })
    c.subscribe([os.getenv("TOPIC", "telemetry")])
    det = build()
    while True:
        msgs = c.consume(2000, 0.02)
        evs = [orjson.loads(m.value()) for m in msgs if not m.error()]
        if evs:
            alerts = det.process(evs)
            if alerts:
                p = r.pipeline(transaction=False)
                for a in alerts:
                    p.publish("alerts", orjson.dumps(a))
                p.execute()
        if time.time() - det.mark >= 1:
            st = det.stats()
            r.publish("stats", orjson.dumps(st))
            print(f"{st['eps']:>7,} ev/s  batch {st['batch_ms']}ms  alerts {st['alerts']}", flush=True)


def run_local(emit, eps=10000, day_seconds=720, stop=lambda: False):
    """No Kafka/Redis: generate in-process and hand results to `emit(channel, dict)`."""
    from .producer import sim_hour
    from .sim import Sim

    det, sim = build("local"), Sim(SENSORS, 0.002, seed=3)
    # batch interval: 20 ms locally; hosted demos on ~0.1 CPU use 250 ms, since the
    # Isolation Forest has a fixed per-call cost that dominates tiny batches
    tick, t0 = float(os.getenv("TICK", 0.02)), time.time()
    nxt = t0
    while not stop():
        now = time.time()
        h = sim_hour(t0, now) if day_seconds else 6.0
        s = sim.rng.integers(0, sim.n, int(eps * tick))
        x, y = sim.step(s, h)
        ms = int(now * 1000)
        evs = [{"s": int(s[i]), "h": h, "x": x[i], "y": bool(y[i]), "t": ms} for i in range(len(s))]
        for a in det.process(evs):
            emit("alerts", a)
        if now - det.mark >= 1:
            emit("stats", det.stats())
        nxt += tick
        time.sleep(max(0, nxt - time.time()))


if __name__ == "__main__":
    run_kafka()

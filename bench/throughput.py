"""Detector throughput on pre-serialised events (JSON decode + both models +
thresholding), i.e. everything a replica does except the network read."""
import argparse
import time

import numpy as np
import orjson

from pipeline.detector import build
from pipeline.sim import Sim, stream


def main(events, batch):
    sim = Sim(200, 0.002, seed=11)
    raw = []
    for s, h, x, y in stream(sim, events, (0, 24), batch=batch):
        raw.append([orjson.dumps({"s": int(a), "h": float(b), "x": c.tolist(), "y": bool(d), "t": 0})
                    for a, b, c, d in zip(s, h, x, y)])
    det = build("bench")
    det.process([orjson.loads(m) for m in raw[0]])  # warm-up
    lat = []
    t0 = time.perf_counter()
    for msgs in raw[1:]:
        t = time.perf_counter()
        det.process([orjson.loads(m) for m in msgs])
        lat.append((time.perf_counter() - t) * 1000)
    dt = time.perf_counter() - t0
    n = batch * (len(raw) - 1)
    print(f"{n:,} events in {dt:.2f}s -> {n / dt:,.0f} ev/s per replica (batch={batch})")
    print(f"batch time p50 {np.median(lat):.1f} ms  p99 {np.quantile(lat, .99):.1f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=1000)
    a = ap.parse_args()
    main(a.events, a.batch)

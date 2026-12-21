"""Publishes simulated telemetry to Kafka at a fixed rate.

Sim time is compressed: one simulated day passes every DAY_SECONDS of wall time
so the hourly thresholds visibly rotate on the dashboard.
"""
import os
import time

import orjson
from .sim import Sim

EPS = int(os.getenv("EPS", 12000))
DAY_SECONDS = float(os.getenv("DAY_SECONDS", 720))
TOPIC = os.getenv("TOPIC", "telemetry")
TICK = 0.01


def sim_hour(t0, now, start=6.0):
    return (start + (now - t0) / DAY_SECONDS * 24) % 24


def main():
    from confluent_kafka import Producer

    p = Producer({
        "bootstrap.servers": os.getenv("KAFKA", "kafka:9092"),
        "linger.ms": 5, "batch.num.messages": 5000,
        "compression.type": "lz4", "acks": 1,
    })
    sim = Sim(int(os.getenv("SENSORS", 200)), float(os.getenv("ANOMALY_RATE", 0.002)))
    per_tick = max(1, int(EPS * TICK))
    t0 = nxt = time.time()
    sent, mark = 0, t0
    while True:
        now = time.time()
        h = sim_hour(t0, now)
        s = sim.rng.integers(0, sim.n, per_tick)
        x, y = sim.step(s, h)
        ms = int(now * 1000)
        for i in range(per_tick):
            ev = {"s": int(s[i]), "h": h, "x": x[i].tolist(), "y": bool(y[i]), "t": ms}
            p.produce(TOPIC, orjson.dumps(ev), key=str(s[i]))  # key -> sensor stays on one partition
        p.poll(0)
        sent += per_tick
        if now - mark >= 5:
            print(f"producer {sent / (now - mark):,.0f} ev/s  sim {h:05.2f}h", flush=True)
            sent, mark = 0, now
        nxt += TICK
        time.sleep(max(0, nxt - time.time()))


if __name__ == "__main__":
    main()

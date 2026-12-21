"""Synthetic service telemetry with a daily load cycle.

Each sensor emits 4 signals (cpu, latency, rps, errors). Mean *and* noise both
scale with load, so busy afternoons are much noisier than quiet nights. That's
the property that breaks a single global threshold.
"""
import numpy as np

FEATURES = ("cpu", "latency", "rps", "errors")
F = len(FEATURES)
GAIN = np.array([1.0, 0.6, 1.4, 0.3])


def load(hour):
    # trough ~03:00, peak ~15:00
    return 0.55 + 0.35 * np.sin(2 * np.pi * (np.asarray(hour) - 9) / 24)


def sigma(hour):
    return 0.3 + 0.4 * load(hour)


class Sim:
    def __init__(self, n_sensors=200, anomaly_rate=0.005, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = n_sensors
        self.p = anomaly_rate
        self.base = self.rng.normal(0, 0.3, (n_sensors, F))
        self.ar = np.zeros((n_sensors, F))

    def step(self, sensors, hour):
        """One reading per entry in `sensors` at sim time `hour` (scalar or array).
        Returns (x[N,F], label[N])."""
        sensors = np.asarray(sensors)
        hour = np.broadcast_to(np.asarray(hour, float), sensors.shape)
        sd = sigma(hour)[:, None]
        x = np.empty((len(sensors), F))
        for i, s in enumerate(sensors):  # AR(1) state is per sensor, order matters
            self.ar[s] = 0.8 * self.ar[s] + 0.6 * self.rng.standard_normal(F)
            x[i] = self.ar[s]
        x = self.base[sensors] + GAIN * load(hour)[:, None] + sd * x
        y = self.rng.random(len(sensors)) < self.p
        if y.any():
            k = y.sum()
            mag = self.rng.uniform(3, 6, k) * self.rng.choice([-1, 1], k)
            feat = self.rng.integers(0, F, k)
            x[np.where(y)[0], feat] += mag * sd[y, 0]
        return x.astype(np.float32), y


def stream(sim, n_events, hours=(0, 24), batch=200):
    """Yield (sensors, hour, x, y) batches sweeping evenly through `hours`."""
    total = n_events // batch
    for b in range(total):
        h = hours[0] + (hours[1] - hours[0]) * b / total
        s = sim.rng.integers(0, sim.n, batch)
        x, y = sim.step(s, h)
        yield s, np.full(batch, h, np.float32), x, y

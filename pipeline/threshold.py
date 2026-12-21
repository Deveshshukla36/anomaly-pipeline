import numpy as np


class HourlyThreshold:
    """One quantile threshold per hour-of-day bucket, fed by a fixed-size
    reservoir of recent scores (clipped at the current threshold by the caller) so it tracks drift without
    learning the anomalies it's meant to catch."""

    def __init__(self, q=0.9998, size=20000, init=None):
        self.q, self.size = q, size
        self.res = np.zeros((24, size), np.float32)
        self.n = np.zeros(24, np.int64)
        self.thr = np.full(24, np.inf, np.float32)
        if init is not None:
            for h, vals in enumerate(init):
                self.update(np.asarray(vals, np.float32), np.full(len(vals), h))
            self.refresh()

    def update(self, scores, hours):
        b = np.asarray(hours, int) % 24
        for h in np.unique(b):
            v = scores[b == h][-self.size:]
            i = (self.n[h] + np.arange(len(v))) % self.size
            self.res[h, i] = v
            self.n[h] += len(v)

    def refresh(self):
        for h in range(24):
            k = min(self.n[h], self.size)
            if k > 50:
                self.thr[h] = np.quantile(self.res[h, :k], self.q)

    def __call__(self, hours):
        return self.thr[np.asarray(hours, int) % 24]

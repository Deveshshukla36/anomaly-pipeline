import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from .ae import NumpyAE
from .sim import F

W = 16  # window length per sensor


class Windows:
    """Per-sensor ring buffer. Kafka is keyed by sensor id, so one detector
    replica always sees all events of the sensors it owns, in order."""

    def __init__(self, n_sensors, w=W):
        self.buf = np.zeros((n_sensors, w, F), np.float32)
        self.cnt = np.zeros(n_sensors, np.int64)
        self.w = w
        self.order = (np.arange(w)[:, None] + 1 + np.arange(w)) % w  # row=pos -> oldest..newest

    def push(self, sensors, x):
        n = len(sensors)
        win = np.empty((n, self.w, F), np.float32)
        prev = np.empty((n, F), np.float32)
        ready = np.empty(n, bool)
        for i, s in enumerate(sensors):
            c = self.cnt[s]
            p = c % self.w
            prev[i] = self.buf[s, (p - 1) % self.w] if c else x[i]
            self.buf[s, p] = x[i]
            self.cnt[s] = c + 1
            win[i] = self.buf[s, self.order[p]]
            ready[i] = c + 1 >= self.w
        return win, prev, ready


class Scorer:
    """Isolation Forest (point features) + LSTM autoencoder (sequence) scored in
    parallel threads; both release the GIL inside their native (BLAS / C) kernels."""

    def __init__(self, iforest, ae, meta, n_sensors):
        self.iforest, self.ae, self.m = iforest, ae, meta
        self.mu, self.sd = np.array(meta["x_mu"], np.float32), np.array(meta["x_sd"], np.float32)
        self.win = Windows(n_sensors)
        self.pool = ThreadPoolExecutor(2)

    @classmethod
    def load(cls, d, n_sensors):
        d = Path(d)
        return cls(joblib.load(d / "iforest.joblib"), NumpyAE.load(d / "ae.npz"), json.loads((d / "meta.json").read_text()), n_sensors)

    def _if(self, x, prev):
        return -self.iforest.score_samples(np.hstack([x, x - prev]))

    def _ae(self, win, ready):
        out = np.zeros(len(win), np.float32)
        if ready.any():
            z = ((win[ready] - self.mu) / self.sd).astype(np.float32)
            err = ((self.ae.recon_last(z) - z[:, -1]) ** 2).mean(1)
            out[ready] = np.log1p(err)
        return out

    def score(self, sensors, x):
        win, prev, ready = self.win.push(sensors, x)
        f_if = self.pool.submit(self._if, x, prev)
        f_ae = self.pool.submit(self._ae, win, ready)
        s_if, s_ae = f_if.result(), f_ae.result()
        m = self.m
        z_if = (s_if - m["if_mu"]) / m["if_sd"]
        z_ae = np.where(ready, (s_ae - m["ae_mu"]) / m["ae_sd"], z_if)
        return 0.5 * (z_if + z_ae), z_if, z_ae

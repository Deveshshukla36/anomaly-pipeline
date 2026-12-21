"""LSTM autoencoder forward pass in plain NumPy.

Training uses PyTorch (pipeline/ae_torch.py); serving only needs this, so the
detector image has no PyTorch in it (~700 MB smaller, fits a 512 MB host).
Gate order and maths follow torch.nn.LSTM: i, f, g, o."""
from pathlib import Path

import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm(x, wih, whh, b, h0=None):
    """x: (n, T, in) -> all hidden states (n, T, h) and the last one."""
    n, T, _ = x.shape
    hs = whh.shape[1]
    h = np.zeros((n, hs), np.float32) if h0 is None else h0
    c = np.zeros((n, hs), np.float32)
    xw = x @ wih.T + b  # input projection for all steps at once
    out = np.empty((n, T, hs), np.float32)
    for t in range(T):
        g = xw[:, t] + h @ whh.T
        i, f, gg, o = np.split(g, 4, axis=1)
        c = _sig(f) * c + _sig(i) * np.tanh(gg)
        h = _sig(o) * np.tanh(c)
        out[:, t] = h
    return out, h


class NumpyAE:
    KEYS = ["enc.weight_ih_l0", "enc.weight_hh_l0", "enc.bias_ih_l0", "enc.bias_hh_l0",
            "dec.weight_ih_l0", "dec.weight_hh_l0", "dec.bias_ih_l0", "dec.bias_hh_l0",
            "out.weight", "out.bias"]

    def __init__(self, p):
        self.p = {k: np.asarray(v, np.float32) for k, v in p.items()}

    @classmethod
    def load(cls, path):
        z = np.load(Path(path))
        return cls({k: z[k] for k in cls.KEYS})

    def save(self, path):
        np.savez(Path(path), **self.p)

    def recon_last(self, x):
        """Reconstruction of the last time step only: (n, T, f) -> (n, f)."""
        p = self.p
        _, z = _lstm(x, p["enc.weight_ih_l0"], p["enc.weight_hh_l0"], p["enc.bias_ih_l0"] + p["enc.bias_hh_l0"])
        rep = np.repeat(z[:, None], x.shape[1], axis=1)
        _, y = _lstm(rep, p["dec.weight_ih_l0"], p["dec.weight_hh_l0"], p["dec.bias_ih_l0"] + p["dec.bias_hh_l0"])
        return y @ p["out.weight"].T + p["out.bias"]

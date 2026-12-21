"""Fit both models on clean simulated traffic covering two full days, then
calibrate score normalisation and the initial per-hour thresholds."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import IsolationForest

from .ae_torch import LSTMAE
from .models import Scorer, Windows
from .sim import Sim, stream


def collect(sim, n, days=2):
    win, cur, prev, ready, hrs = [], [], [], [], []
    w = Windows(sim.n)
    for s, h, x, _ in stream(sim, n, (0, 24 * days)):
        a, p, r = w.push(s, x)
        win.append(a); cur.append(x); prev.append(p); ready.append(r); hrs.append(h % 24)
    return map(np.concatenate, (win, cur, prev, ready, hrs))


def main(out="models", n=400_000, epochs=4, sensors=200):
    torch.manual_seed(0)
    out = Path(out); out.mkdir(exist_ok=True)
    win, x, prev, ready, hrs = collect(Sim(sensors, anomaly_rate=0, seed=1), n)

    iforest = IsolationForest(n_estimators=100, max_samples=512, random_state=0, n_jobs=-1)
    iforest.fit(np.hstack([x, x - prev])[::3])

    mu, sd = x.mean(0), x.std(0)
    seq = torch.from_numpy((win[ready] - mu) / sd)
    ae = LSTMAE()
    opt = torch.optim.Adam(ae.parameters(), 3e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(seq))
        tot = 0.0
        for i in range(0, len(seq), 512):
            b = seq[perm[i:i + 512]]
            loss = (ae(b) - b).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        print(f"ae epoch {ep}: {tot / len(seq):.4f}")

    meta = {"x_mu": mu.tolist(), "x_sd": sd.tolist(), "if_mu": 0, "if_sd": 1, "ae_mu": 0, "ae_sd": 1}
    ae.eval()
    sc = Scorer(iforest, ae.to_numpy(), meta, sensors)
    s_if, s_ae = sc._if(x, prev), sc._ae(win, ready)
    meta.update(if_mu=float(s_if.mean()), if_sd=float(s_if.std()),
                ae_mu=float(s_ae[ready].mean()), ae_sd=float(s_ae[ready].std()))

    # combined calibration scores, bucketed by hour, seed the live thresholds
    z = 0.5 * ((s_if - meta["if_mu"]) / meta["if_sd"] + (s_ae - meta["ae_mu"]) / meta["ae_sd"])
    meta["calib"] = [z[ready & (hrs.astype(int) == h)][-8000:].round(4).tolist() for h in range(24)]

    ae.to_numpy().save(out / "ae.npz")  # serving needs no PyTorch
    joblib.dump(iforest, out / "iforest.joblib")
    (out / "meta.json").write_text(json.dumps(meta))
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--events", type=int, default=400_000)
    main(ap.parse_args().out, ap.parse_args().events)

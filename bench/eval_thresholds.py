"""Static global threshold vs per-hour thresholds, compared at matched recall.

Both are quantiles of the same clean calibration scores; the only difference
is whether the quantile is taken globally or per hour-of-day bucket. We sweep
an offset on top of each and report false positives at the point where each first
reaches the target recall. Nothing here is tuned on the test stream.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.models import Scorer
from pipeline.sim import Sim, stream


def sweep(score, y, base, target):
    for d in np.linspace(8, -4, 2400):  # strictest first, loosen until recall target is hit
        alert = score > base + d
        rec = (alert & y).sum() / y.sum()
        if rec >= target:
            return d, rec, int((alert & ~y).sum())
    return None


def main(models, events, target):
    sc = Scorer.load(models, 200)
    calib = json.loads((Path(models) / "meta.json").read_text())["calib"]
    allc = np.concatenate(calib)
    sim = Sim(200, anomaly_rate=0.005, seed=7)
    S, H, Y = [], [], []
    for s, h, x, y in stream(sim, events, (0, 48)):
        S.append(sc.score(s, x)[0]); H.append(h.astype(int) % 24); Y.append(y)
    S, H, Y = map(np.concatenate, (S, H, Y))
    warm = np.arange(len(S)) > 200 * 16  # skip until windows fill
    S, H, Y = S[warm], H[warm], Y[warm]

    # both start from the q=0.995 quantile; a shared scalar offset is swept
    static = np.quantile(allc, 0.995)
    hourly = np.array([np.quantile(c, 0.995) for c in calib])[H]
    st = sweep(S, Y, static, target)
    hr = sweep(S, Y, hourly, target)

    print(f"events={len(S)}  anomalies={Y.sum()}  target recall={target:.0%}")
    for name, r in (("static", st), ("hourly", hr)):
        print(f"{name:7s} offset={r[0]:+.3f}  recall={r[1]:.3f}  false_pos={r[2]}")
    print(f"false positive reduction: {1 - hr[2] / st[2]:.1%}")
    # where the static threshold's false positives land
    fp = (S > static + st[0]) & ~Y
    print("static FPs by hour:", np.bincount(H[fp], minlength=24).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--events", type=int, default=200_000)
    ap.add_argument("--recall", type=float, default=0.8)
    a = ap.parse_args()
    main(a.models, a.events, a.recall)

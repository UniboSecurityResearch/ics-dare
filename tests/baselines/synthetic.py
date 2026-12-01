"""A small synthetic process for the baseline tests (no dataset needed).

Six features, values on the float32 grid (so IPAL, which reads JSON floats, and the port,
which rounds to float32, see the same numbers):

  LIT101  tank level (continuous), driven by the inflow valve and the pump
  FIT101  inflow (continuous): 2.5 * valve open + noise
  MV101   inflow valve (discrete 1 closed / 2 open), opens below a low level, closes above a high one
  P101    outflow pump (discrete 1 off / 2 on), on for 35-45 rows, off for 25-35 rows
  AIT201  analyser (continuous), an AR(2) process
  MODE    operating mode (discrete 0, 1, 2), cycling with dwell times of 50-70 rows

``anomalous_series`` adds one manipulation per detector to a test series.
"""
from __future__ import annotations

import numpy as np

COLUMNS = ["LIT101", "FIT101", "MV101", "P101", "AIT201", "MODE"]


def process(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, len(COLUMNS)))
    level, valve = 500.0, 1.0
    a1, a2 = 0.0, 0.0
    mode, dwell = 0, int(rng.integers(50, 71))
    pump, pump_left = 2.0, int(rng.integers(1, 46))
    for t in range(n):
        pump_left -= 1
        if pump_left == 0:
            pump = 3.0 - pump
            pump_left = int(rng.integers(35, 46)) if pump == 2.0 else int(rng.integers(25, 36))
        if level < 480:
            valve = 2.0
        elif level > 520:
            valve = 1.0
        flow = 2.5 * (valve - 1.0) + 0.05 * rng.standard_normal()
        level = level + 0.9 * flow - 1.2 * (pump - 1.0) + 0.1 * rng.standard_normal()
        a0 = 0.6 * a1 + 0.3 * a2 + 0.2 * rng.standard_normal()
        a1, a2 = a0, a1
        dwell -= 1
        if dwell == 0:
            mode = (mode + 1) % 3
            dwell = int(rng.integers(50, 71))
        x[t] = [level, flow, valve, pump, 10.0 + a0, float(mode)]
    return np.asarray(x.astype(np.float32), dtype=np.float64)


def anomalous_series(n: int, seed: int):
    """A test series with manipulations, and the label of every row."""
    x = process(n, seed)
    y = np.zeros(n, dtype=bool)

    def mark(a, b):
        y[a:b] = True

    # MinMax: level far above its range; a pump value outside its training range
    x[300:330, 0] += 150.0
    mark(300, 330)
    x[400:405, 3] = 3.0
    mark(400, 405)
    # Histogram: the pump is held on (its count in a window exceeds the trained maximum)
    x[600:750, 3] = 2.0
    mark(600, 750)
    # SteadyTime: the operating mode is frozen far longer than ever in training
    x[900:1300, 5] = x[899, 5]
    mark(900, 1300)
    # GeCo: the flow sensor is frozen while the valve keeps moving
    x[1400:1500, 1] = x[1399, 1]
    mark(1400, 1500)
    # Autoregression: a noise burst on the analyser
    rng = np.random.default_rng(seed + 1)
    x[1600:1660, 4] += 2.0 * rng.standard_normal(60)
    mark(1600, 1660)
    # Isolation Forest: a few rows far from everything
    x[1800:1806, 0] = 900.0
    x[1800:1806, 4] = 30.0
    mark(1800, 1806)
    return np.asarray(x.astype(np.float32), dtype=np.float64), y

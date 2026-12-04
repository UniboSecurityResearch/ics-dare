"""Properties of the manipulated features that attribution results are broken down by.

Fung et al. (NDSS 2024, Sec. III-A3 and IV-C, Table V) explain the accuracy of
attributions by three properties of a manipulation; ShaTS (Franco de la Peña et al.,
2025) also scores attributions at the level of process stages. Here:

  feature_type   "sensor", "continuous actuator" or "categorical actuator". An actuator
                 is a point the controllers command (``ACTUATOR``); it is categorical when
                 it takes at most ``max_levels`` distinct values in the training file
                 (SWaT and WADI pumps and valves: on/off/transition), continuous
                 otherwise (WADI's modulating valves *_CO, the TEP manipulated
                 variables). Setpoints (WADI 2_PIC_003_SP, HAI P1_B*) count as sensors.
  magnitude      |x'_j - mean(x_j)| / std(x_j) of the manipulated values x'_j against the
                 benign (training) distribution of feature j (``magnitude``)
  multi          whether the attack manipulates several features
  stage          the process stage of a feature (``stage_of``): SWaT P1-P6, WADI 1, 2,
                 2A, 2B, 3, HAI P1-P4, TEP five units; None where there is no documented
                 grouping (BATADAL)
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

import numpy as np

# SWaT pumps / motorised valves / UV (P101, MV201, UV401); WADI and BATADAL status
# columns; WADI controller outputs (2_MCV_101_CO, 2_PIC_003_CO); the TEP manipulated
# variables ("... (MV)"); HAI commands (P1_FCV01D, P1_PP01AD, P3_LCP01D: a point name
# ending in D, the demand).
ACTUATOR = re.compile(r"^(P|MV|UV)\d+$|^STATUS_|_STATUS$|_CO$|\(MV\)$|^P\d_[A-Z]+\d+[A-Z]?D$", re.IGNORECASE)

FEATURE_TYPES = ("sensor", "continuous actuator", "categorical actuator")

# Tennessee Eastman units (Downs and Vogel, Comput. Chem. Eng. 17(3), 1993): the column
# names of data_loader.TEP_COLUMNS, grouped by the unit they measure or act on.
TEP_UNITS = {
    "feed": ["A Feed", "D Feed", "E Feed", "A and C Feed", "D Feed (MV)", "E Feed (MV)", "A Feed (MV)",
             "A and C Feed (MV)"],
    "reactor": ["Reactor Feed Rate", "Reactor Pressure", "Reactor Level", "Reactor Temperature",
                "Reactor Coolant Temp", "Comp A to Reactor", "Comp B to Reactor", "Comp C to Reactor",
                "Comp D to Reactor", "Comp E to Reactor", "Comp F to Reactor", "Reactor Coolant (MV)",
                "Agitator (MV)"],
    "separator": ["Product Sep Temp", "Product Sep Level", "Product Sep Pressure", "Product Sep Underflow",
                  "Separator Coolant Temp", "Separator (MV)", "Condenser Coolant (MV)"],
    "stripper": ["Stripper Level", "Stripper Pressure", "Stripper Underflow", "Stripper Temp",
                 "Stripper Steam Flow", "Comp D in Product", "Comp E in Product", "Comp F in Product",
                 "Comp G in Product", "Comp H in Product", "Stripper (MV)", "Steam (MV)"],
    "recycle and purge": ["Recycle Flow", "Purge Rate", "Compressor Work", "Comp A in Purge", "Comp B in Purge",
                          "Comp C in Purge", "Comp D in Purge", "Comp E in Purge", "Comp F in Purge",
                          "Comp G in Purge", "Comp H in Purge", "Recycle (MV)", "Purge (MV)"],
}
_TEP_UNIT = {name: unit for unit, names in TEP_UNITS.items() for name in names}


def is_actuator(name: str) -> bool:
    return bool(ACTUATOR.search(str(name)))


def feature_types(cols: Sequence[str], x_train: np.ndarray, max_levels: int = 5) -> List[str]:
    """The type of every feature (``FEATURE_TYPES``); ``x_train`` (n, d) decides whether an
    actuator is categorical (at most ``max_levels`` distinct values)."""
    x = np.asarray(x_train)
    out = []
    for j, name in enumerate(cols):
        if not is_actuator(name):
            out.append("sensor")
        else:
            levels = len(np.unique(x[:, j]))
            out.append("categorical actuator" if levels <= max_levels else "continuous actuator")
    return out


def _family(dataset: str) -> str:
    d = dataset.upper()
    for name in ("SWAT", "WADI", "HAI", "TEP", "BATADAL"):
        if d.startswith(name):
            return name
    return d


def stage_of(dataset: str, name: str) -> Optional[str]:
    """Process stage of a feature, None if unknown."""
    family, name = _family(dataset), str(name)
    if family == "SWAT":
        m = re.match(r"^[A-Z]+(\d)\d\d$", name)
        return f"P{m.group(1)}" if m else None
    if family == "WADI":
        m = re.match(r"^(\d[AB]?)_", name)
        return m.group(1) if m else None
    if family == "HAI":
        m = re.match(r"^(P\d)_", name)
        return m.group(1) if m else None
    if family == "TEP":
        return _TEP_UNIT.get(name)
    return None


def stages(dataset: str, cols: Sequence[str]) -> List[Optional[str]]:
    """``stage_of`` of every feature; all None when fewer than two stages are known."""
    out = [stage_of(dataset, c) for c in cols]
    return out if len({s for s in out if s is not None}) >= 2 else [None] * len(cols)


def magnitude(values: np.ndarray, mean: float, std: float) -> float:
    """Magnitude of a manipulation in benign standard deviations (Fung et al., Sec. III-A3:
    |max x'_j(t) - mean x_j(t)| / std x_j(t)). The largest deviation of the manipulated
    values ``values`` is taken in absolute value, which is their formula for an upward
    manipulation and keeps a downward one (where the maximum would be the least changed
    value) from coming out near zero. Constant features (std 0) count with std 1."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    s = float(std) if std > 0 else 1.0
    return float(np.max(np.abs(v - float(mean))) / s)

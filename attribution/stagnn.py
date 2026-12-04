"""The explanation of STA-GNN (Koistinen, Hellsten, Herttuainen, Kaski, arXiv 2603.10676,
2026), whose detector is detector/stagnn.py.

The paper explains a detected window by its anomalous nodes, ranked by their per-node
error (the MixedLoss contribution e_{w,i}, sec. 3.3, Fig. 2 "contribution highest from
red to lowest"), and draws two graphs among the nodes: the attention graph A (the edges
from or to the anomalous nodes, at most the top-k attention weights) and the
contextual-similarity graph S_ctx (the five most similar nodes of each node) (sec. 3.4).

  STAGNN (main_attribution.py)  the per-node error, (n, d). With continuous features only
                                (the repository standardises every feature) it is the
                                squared error of each feature, i.e. MSE on this detector;
                                the method exists only for STA-GNN, whose explanation it is.
  graphs()                      A (averaged over the heads) and S_ctx of the explained
                                windows, for inspection (not a ranking: the paper ranks
                                nodes by their error and uses the graphs to show relations).
"""
from __future__ import annotations

import numpy as np


def explain(explainer, inp: np.ndarray, observed: np.ndarray) -> np.ndarray:
    if explainer.model_type != "STAGNN":
        raise ValueError(f"STAGNN is the explanation of the STA-GNN detector, not of {explainer.model_type}")
    return explainer.errors(inp, observed)


def graphs(explainer, inp: np.ndarray):
    """(attention (n, d, d), similarity (n, d, d)) of the input windows ``inp`` (n, W, d)."""
    from detector.stagnn import graphs as stagnn_graphs
    _, a, s = stagnn_graphs(explainer.model, inp, explainer.batch)
    return a, s


def anomalous_subgraph(attention: np.ndarray, errors: np.ndarray, nodes: int = 5, edges: int = 6):
    """The paper's drawing of one window: the ``nodes`` nodes with the largest error and
    the strongest ``edges`` attention weights from or to each of them, as
    [(source, target, weight)] (row i of A is what node i attends to)."""
    top = list(np.argsort(-np.asarray(errors))[:nodes])
    out = []
    for i in top:
        row = [(int(j), int(i), float(attention[i, j])) for j in range(len(attention)) if j != i]
        col = [(int(i), int(j), float(attention[j, i])) for j in range(len(attention)) if j != i]
        out += sorted(row + col, key=lambda e: -e[2])[:edges]
    return top, out

# Third-party code

Copies of two small MIT-licensed libraries used by `evaluation/metrics/`, so that the
evaluation needs no package outside `requirements.txt`. Each folder keeps its licence.

| Folder | Source | Changes |
|---|---|---|
| `eTaPR_pkg/` | eTaPR 22.6.1, the wheel `eTaPR-22.6.1-py3-none-any.whl` that ipal_evaluate installs, from https://github.com/saurf4ng/eTaPR (Hwang et al.) | relative imports; `DataManage/Time_Plot.py` (graph drawing, needs OpenCV) left out, its two calls raise an error |
| `affiliation/` | affiliation-metrics-py, https://github.com/ahstat/affiliation-metrics-py, commit `8d84498` (Huet et al.) | relative imports |

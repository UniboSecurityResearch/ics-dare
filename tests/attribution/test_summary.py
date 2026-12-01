"""tools/attribution_summary.py on ranks.csv files laid out as main_attribution.py writes them."""
import csv

from tools import attribution_summary as tool

FIELDS = ["timing", "attack", "feature", "pattern", "magnitude", "method", "rank_first", "rank_mean", "rank_best",
          "rank_tavg"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_merge_and_summarise(tmp_path, capsys):
    root = tmp_path / "attribution"
    for model, first in (("tep_cnn_s7", 1), ("tep_lstm_s7", 4)):
        for manip, pattern in (("TEP_cons_p2s_s1", "cons"), ("TEP_line_m2s_a3", "line")):
            write(root / model / manip / "clean" / "ranks.csv",
                  [dict(timing="ideal", attack=1, feature="A Feed", pattern=pattern, magnitude=2, method=m,
                        rank_first=first + k, rank_mean=first + k + 0.5, rank_best=first, rank_tavg=first)
                   for k, m in enumerate(["MSE", "SM"])])
    assert tool.main([str(root), "--by", "model_type", "pattern"]) == 0
    rows = list(csv.DictReader(open(root / "summary_by_model_type_pattern.csv")))
    cnn_mse = [r for r in rows if r["model_type"] == "CNN" and r["method"] == "MSE"]
    assert len(cnn_mse) == 2 and all(float(r["rank_first"]) == 1 and float(r["top1"]) == 1 for r in cnn_mse)
    lstm_sm = [r for r in rows if r["model_type"] == "LSTM" and r["method"] == "SM"]
    assert all(float(r["rank_first"]) == 5 and float(r["top5"]) == 1 and float(r["top1"]) == 0 for r in lstm_sm)
    merged = list(csv.DictReader(open(root / "all_ranks.csv")))
    assert len(merged) == 8 and {r["dataset"] for r in merged} == {"TEP_cons_p2s_s1", "TEP_line_m2s_a3"}
    assert {r["series"] for r in merged} == {"clean"}

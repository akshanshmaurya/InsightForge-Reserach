"""Fast offline unit tests on synthetic data for analyze_ebnerd.py."""

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.analyze_ebnerd import (
    RANKER_ORDER,
    analyze_ebnerd,
    bootstrap_mean_ci,
    compute_tie_aware_impression_metrics,
    holm_bonferroni,
)


def test_tie_aware_metrics_untied_full_tie_partial_tie_and_missing_nan() -> None:
    # 1) Untied: clicked strictly #1 among 5
    m1 = compute_tie_aware_impression_metrics(
        scores=[0.9, 0.7, 0.5, 0.3, 0.1],
        ranks=[1, 2, 3, 4, 5],
        clicked_flags=[True, False, False, False, False],
    )
    assert m1["exp_hit1"] == pytest.approx(1.0)
    assert m1["exp_mrr"] == pytest.approx(1.0)
    assert m1["exp_ndcg5"] == pytest.approx(1.0)
    assert m1["auc"] == pytest.approx(1.0)

    # 2) Full tie across 4 items: g=0, t=4
    m2 = compute_tie_aware_impression_metrics(
        scores=[50.0, 50.0, 50.0, 50.0],
        ranks=[4, 1, 2, 3],
        clicked_flags=[True, False, False, False],
    )
    expected_mrr = (1.0 + 0.5 + 1.0 / 3.0 + 0.25) / 4.0
    expected_ndcg = sum(1.0 / math.log2(r + 1) for r in (1, 2, 3, 4)) / 4.0
    assert m2["exp_hit1"] == pytest.approx(0.25)
    assert m2["exp_mrr"] == pytest.approx(expected_mrr)
    assert m2["exp_ndcg5"] == pytest.approx(expected_ndcg)
    assert m2["auc"] == pytest.approx(0.5)

    # 3) Partial tie: [90, 50, 50, 50, 10], clicked=50 -> g=1, t=3, N=5 (ranks 2,3,4)
    m3 = compute_tie_aware_impression_metrics(
        scores=[90.0, 50.0, 50.0, 50.0, 10.0],
        ranks=[1, 4, 2, 3, 5],
        clicked_flags=[False, True, False, False, False],
    )
    assert m3["exp_hit1"] == pytest.approx(0.0)
    assert m3["exp_mrr"] == pytest.approx((0.5 + 1.0 / 3.0 + 0.25) / 3.0)
    assert m3["exp_ndcg5"] == pytest.approx(sum(1.0 / math.log2(r + 1) for r in (2, 3, 4)) / 3.0)
    # AUC: ((5 - 1 - 3) + 0.5 * 2) / 4 = 2 / 4 = 0.5
    assert m3["auc"] == pytest.approx(0.5)

    # 4) Missing (NaN) score: 2 scored [80, 70], 3 missing [nan, nan, nan], clicked=nan -> g=2, t=3, N=5 (ranks 3,4,5)
    m4 = compute_tie_aware_impression_metrics(
        scores=[80.0, 70.0, float("nan"), float("nan"), float("nan")],
        ranks=[1, 2, 3, 4, 5],
        clicked_flags=[False, False, True, False, False],
    )
    assert m4["clicked_score"] is None
    assert m4["tie_g"] == 2
    assert m4["tie_t"] == 3
    assert m4["exp_hit1"] == pytest.approx(0.0)
    assert m4["exp_mrr"] == pytest.approx((1.0 / 3.0 + 0.25 + 0.2) / 3.0)
    assert m4["exp_ndcg5"] == pytest.approx(sum(1.0 / math.log2(r + 1) for r in (3, 4, 5)) / 3.0)
    assert m4["auc"] == pytest.approx(0.25)


def test_holm_bonferroni_and_bootstrap_ci_determinism() -> None:
    raw = [0.04, 0.001, 0.03, 0.20, 0.009, 0.50]
    adj = holm_bonferroni(raw)
    # Sorted raw: 0.001(idx1)*6=0.006, 0.009(idx4)*5=0.045, 0.03(idx2)*4=0.12, 0.04(idx0)*3=0.12, 0.20(idx3)*2=0.40, 0.50(idx5)*1=0.50
    assert adj[1] == pytest.approx(0.006)
    assert adj[4] == pytest.approx(0.045)
    assert adj[2] == pytest.approx(0.12)
    assert adj[0] == pytest.approx(0.12)
    assert adj[3] == pytest.approx(0.40)
    assert adj[5] == pytest.approx(0.50)

    # Monotonicity check
    order = np.argsort(raw)
    for k in range(len(order) - 1):
        assert adj[order[k]] <= adj[order[k + 1]]

    vals = [0.1, 0.3, 0.5, 0.7, 0.9, 0.4, 0.6, 0.8]
    c1 = bootstrap_mean_ci(vals, n_bootstrap=500, seed=42)
    c2 = bootstrap_mean_ci(vals, n_bootstrap=500, seed=42)
    assert c1 == c2
    assert c1["ci_low"] <= c1["mean"] <= c1["ci_high"]


def test_analyze_ebnerd_end_to_end_synthetic_csvs_and_figures(tmp_path: Path) -> None:
    scores_path = tmp_path / "ebnerd_scores.csv"
    runs_path = tmp_path / "ebnerd_runs.csv"
    out_dir = tmp_path / "out"

    score_rows = []
    run_rows = []
    buckets = ["deep_read"] * 6 + ["quick_bounce"] * 6 + ["moderate"] * 3

    for idx, bucket in enumerate(buckets):
        imp_id = 5000 + idx
        uid = 9000 + idx
        for rname in RANKER_ORDER:
            # Make rules best, random worst
            for c_idx in range(5):
                aid = 100 + c_idx
                clicked = c_idx == 0
                if rname == "rules":
                    sc = 0.9 - 0.1 * c_idx
                elif rname == "embedding":
                    sc = 0.8 - 0.1 * c_idx if idx % 2 == 0 else 0.4 + 0.1 * c_idx
                elif rname == "llm":
                    if idx == 0 and c_idx == 4:
                        sc = ""
                    else:
                        sc = 80 if (clicked and bucket == "deep_read") else 40
                else:
                    sc = 0.2 + 0.15 * ((c_idx + idx) % 5)

                score_rows.append(
                    {
                        "impression_id": imp_id,
                        "user_id": uid,
                        "engagement_bucket": bucket,
                        "next_read_time": 60.0 if bucket == "deep_read" else (4.0 if bucket == "quick_bounce" else 18.0),
                        "next_scroll_percentage": 85.0 if bucket == "deep_read" else 20.0,
                        "num_candidates": 5,
                        "article_id": aid,
                        "clicked": clicked,
                        "engagement_label": bucket if clicked else "not_clicked",
                        "ranker": rname,
                        "score": sc,
                        "rank": c_idx + 1 if rname == "rules" else ((c_idx + idx) % 5) + 1,
                    }
                )

            run_rows.append(
                {
                    "impression_id": imp_id,
                    "ranker": rname,
                    "latency_ms": {"rules": 0.5, "embedding": 25.0, "llm": 1200.0, "random": 0.1}[rname],
                    "tokens_in": 900 if rname == "llm" else 0,
                    "tokens_out": 150 if rname == "llm" else 0,
                    "parse_failed": (rname == "llm" and idx == 0),
                    "missing_candidates": 1 if (rname == "llm" and idx == 0) else 0,
                    "distinct_scores": 3 if rname == "llm" else 5,
                    "cache_hit": False,
                    "model_name": rname,
                    "prompt_version": "v1" if rname == "llm" else "",
                }
            )

    with scores_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(score_rows[0].keys()))
        w.writeheader()
        w.writerows(score_rows)

    with runs_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
        w.writeheader()
        w.writerows(run_rows)

    res = analyze_ebnerd(
        scores_path=scores_path,
        runs_path=runs_path,
        eval_set_path=tmp_path / "nonexistent_eval_set.json",
        out_dir=out_dir,
        n_bootstrap=200,
        seed=42,
        generate_figures=True,
    )

    md_path = Path(res["md_path"])
    json_path = Path(res["json_path"])
    assert md_path.exists() and md_path.stat().st_size > 200
    assert json_path.exists() and json_path.stat().st_size > 200
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["total_impressions"] == 15
    assert loaded["llm_sensitivity_check"]["all"]["all_n"] == 15
    assert loaded["llm_sensitivity_check"]["all"]["clean_n"] == 14
    assert loaded["recency_correlation_check"]["available"] is False

    for fig_str in res["figures"]:
        fp = Path(fig_str)
        assert fp.exists() and fp.stat().st_size > 1000

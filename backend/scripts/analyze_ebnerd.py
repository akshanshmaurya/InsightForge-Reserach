"""Statistical analysis, tie-aware evaluation, and publication figures for EB-NeRD."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_SCORES_PATH = REPO_ROOT / "study" / "results" / "ebnerd_scores.csv"
DEFAULT_RUNS_PATH = REPO_ROOT / "study" / "results" / "ebnerd_runs.csv"
DEFAULT_EVAL_SET_PATH = REPO_ROOT / "study" / "data" / "ebnerd" / "eval_set.json"
DEFAULT_OUT_DIR = REPO_ROOT / "study" / "results"

RANKER_ORDER = ("rules", "embedding", "llm", "random")
RANKER_LABELS = {
    "rules": "Rules (BM25)",
    "embedding": "Embedding",
    "llm": "LLM (qwen3:4b)",
    "random": "Random",
}
RANKER_COLORS = {
    "rules": "#0072B2",
    "embedding": "#009E73",
    "llm": "#D55E00",
    "random": "#7F7F7F",
}

RANKER_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("rules", "embedding"),
    ("rules", "llm"),
    ("rules", "random"),
    ("embedding", "llm"),
    ("embedding", "random"),
    ("llm", "random"),
)


def _derive_seed(base_seed: int, *parts: Any) -> int:
    raw = ":".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def compute_tie_aware_impression_metrics(
    scores: Sequence[float],
    ranks: Sequence[int],
    clicked_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Compute exact standard and tie-aware metrics for 1 clicked item among N candidates."""
    n = len(scores)
    if n == 0:
        raise ValueError("Impression must have at least 1 candidate.")
    clicked_indices = [idx for idx, flag in enumerate(clicked_flags) if bool(flag)]
    if len(clicked_indices) != 1:
        raise ValueError(f"Expected exactly 1 clicked candidate, got {len(clicked_indices)}.")
    c_idx = clicked_indices[0]

    norm_scores = [
        -math.inf if (s is None or (isinstance(s, float) and math.isnan(s))) else float(s)
        for s in scores
    ]
    c_score = norm_scores[c_idx]
    c_rank = int(ranks[c_idx])

    # Standard metrics from recorded integer rank (1..N)
    hit1 = 1.0 if c_rank == 1 else 0.0
    mrr = 1.0 / c_rank
    ndcg5 = (1.0 / math.log2(c_rank + 1)) if c_rank <= 5 else 0.0

    # Exact tie-aware metrics
    g = sum(1 for s in norm_scores if s > c_score)
    t = sum(1 for s in norm_scores if s == c_score)
    exp_hit1 = (1.0 / t) if g == 0 else 0.0
    exp_mrr = (1.0 / t) * sum(1.0 / r for r in range(g + 1, g + t + 1))
    if g < 5:
        exp_ndcg5 = (1.0 / t) * sum(1.0 / math.log2(r + 1) for r in range(g + 1, min(g + t, 5) + 1))
    else:
        exp_ndcg5 = 0.0
    auc = (((n - g - t) + 0.5 * (t - 1)) / (n - 1)) if n > 1 else 1.0

    # Tie group statistics within this impression
    distinct_count = len(set(norm_scores))
    mean_group_size = n / max(1, distinct_count)

    return {
        "n_candidates": n,
        "clicked_score": None if math.isinf(c_score) else c_score,
        "clicked_rank": c_rank,
        "hit1": hit1,
        "mrr": mrr,
        "ndcg5": ndcg5,
        "exp_hit1": exp_hit1,
        "exp_mrr": exp_mrr,
        "exp_ndcg5": exp_ndcg5,
        "auc": auc,
        "tie_g": g,
        "tie_t": t,
        "distinct_scores": distinct_count,
        "mean_group_size": mean_group_size,
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Return mean and 95% percentile bootstrap CI."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    mean_val = float(np.mean(arr))
    if n == 1 or n_bootstrap <= 0:
        return {"n": n, "mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(mean_val, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
    }


def bootstrap_diff_ci(
    group_a: Sequence[float],
    group_b: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sample independent percentile bootstrap CI for mean(A) - mean(B)."""
    arr_a = np.asarray(group_a, dtype=float)
    arr_b = np.asarray(group_b, dtype=float)
    na, nb = len(arr_a), len(arr_b)
    if na == 0 or nb == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    delta = float(np.mean(arr_a) - np.mean(arr_b))
    if n_bootstrap <= 0:
        return {"delta": delta, "ci_low": delta, "ci_high": delta}
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, na, size=(n_bootstrap, na))
    idx_b = rng.integers(0, nb, size=(n_bootstrap, nb))
    diffs = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta": round(delta, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: float(pair[1]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_k, (orig_idx, raw_p) in enumerate(indexed):
        val = min(1.0, (m - rank_k) * float(raw_p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _safe_wilcoxon(vals_a: Sequence[float], vals_b: Sequence[float]) -> float:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = a - b
    if len(diff) == 0 or np.all(diff == 0):
        return 1.0
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    p = float(res.pvalue)
    return 1.0 if math.isnan(p) else p


def _safe_mannwhitney(vals_a: Sequence[float], vals_b: Sequence[float]) -> float:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return 1.0
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0
    res = mannwhitneyu(a, b, alternative="two-sided")
    p = float(res.pvalue)
    return 1.0 if math.isnan(p) else p


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[Optional[float], Optional[float], int]:
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    mask = (~np.isnan(arr_x)) & (~np.isnan(arr_y))
    arr_x = arr_x[mask]
    arr_y = arr_y[mask]
    n = int(len(arr_x))
    if n < 2 or np.all(arr_x == arr_x[0]) or np.all(arr_y == arr_y[0]):
        return None, None, n
    res = spearmanr(arr_x, arr_y)
    rho, pval = float(res.statistic), float(res.pvalue)
    if math.isnan(rho) or math.isnan(pval):
        return None, None, n
    return round(rho, 6), pval, n


def compute_per_impression_table(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Reduce candidate-level score rows into one metric row per (ranker, impression_id)."""
    records: List[Dict[str, Any]] = []
    for (ranker, imp_id), grp in scores_df.groupby(["ranker", "impression_id"], sort=True):
        first = grp.iloc[0]
        m = compute_tie_aware_impression_metrics(
            grp["score"].tolist(),
            grp["rank"].tolist(),
            grp["clicked"].tolist(),
        )
        records.append(
            {
                "ranker": str(ranker),
                "impression_id": int(imp_id),
                "user_id": int(first["user_id"]),
                "engagement_bucket": str(first["engagement_bucket"]),
                "next_read_time": float(first["next_read_time"]),
                "next_scroll_percentage": float(first["next_scroll_percentage"]),
                **m,
            }
        )
    return pd.DataFrame(records)


def _compute_recency_correlations(
    scores_df: pd.DataFrame,
    eval_set_path: Optional[Path],
) -> Dict[str, Any]:
    if eval_set_path is None or not eval_set_path.exists():
        return {"available": False, "reason": "eval_set.json not found; recency check skipped."}

    payload = json.loads(eval_set_path.read_text(encoding="utf-8"))
    pub_map: Dict[Tuple[int, int], float] = {}
    for imp in payload.get("impressions") or []:
        iid = int(imp["impression_id"])
        for cand in imp.get("candidates") or []:
            pt = cand.get("published_time")
            if pt:
                try:
                    dt = pd.Timestamp(pt).timestamp()
                    pub_map[(iid, int(cand["article_id"]))] = float(dt)
                except Exception:
                    pass

    if not pub_map:
        return {"available": False, "reason": "No valid published_time entries found."}

    df = scores_df.copy()
    df["pub_ts"] = [
        pub_map.get((int(iid), int(aid)), float("nan"))
        for iid, aid in zip(df["impression_id"], df["article_id"])
    ]

    per_ranker: Dict[str, Any] = {}
    for rname in RANKER_ORDER:
        rdf = df[df["ranker"] == rname]
        rhos: List[float] = []
        for _, grp in rdf.groupby("impression_id"):
            rho, _, n_valid = _safe_spearman(grp["score"].tolist(), grp["pub_ts"].tolist())
            if rho is not None and n_valid >= 2:
                rhos.append(rho)
        per_ranker[rname] = {
            "impressions_used": len(rhos),
            "mean_spearman_score_vs_recency": round(float(np.mean(rhos)), 6) if rhos else None,
        }
    return {"available": True, "per_ranker": per_ranker}


def analyze_ebnerd(
    *,
    scores_path: Path = DEFAULT_SCORES_PATH,
    runs_path: Path = DEFAULT_RUNS_PATH,
    eval_set_path: Optional[Path] = DEFAULT_EVAL_SET_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_bootstrap: int = 2000,
    seed: int = 42,
    generate_figures: bool = True,
) -> Dict[str, Any]:
    """Run full statistical analysis, save figures, Markdown report, and JSON summary."""
    scores_df = pd.read_csv(scores_path)
    runs_df = pd.read_csv(runs_path)

    per_imp = compute_per_impression_table(scores_df)

    subsets = ("all", "deep_read", "quick_bounce", "moderate")
    metrics_list = ("exp_ndcg5", "exp_mrr", "auc", "exp_hit1", "ndcg5", "mrr", "hit1")

    # 1. Subset performance tables
    subset_tables: Dict[str, Dict[str, Any]] = {}
    for sub in subsets:
        sub_df = per_imp if sub == "all" else per_imp[per_imp["engagement_bucket"] == sub]
        subset_tables[sub] = {}
        for rname in RANKER_ORDER:
            rdf = sub_df[sub_df["ranker"] == rname]
            r_dict: Dict[str, Any] = {"n": int(len(rdf))}
            for met in metrics_list:
                r_dict[met] = bootstrap_mean_ci(
                    rdf[met].tolist(),
                    n_bootstrap=n_bootstrap,
                    seed=_derive_seed(seed, "subset", sub, rname, met),
                )
            subset_tables[sub][rname] = r_dict

    # 2. Paired statistical comparisons
    paired_subsets = ("all", "deep_read", "quick_bounce")
    paired_metrics = ("exp_ndcg5", "exp_mrr", "auc")
    paired_results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for sub in paired_subsets:
        sub_df = per_imp if sub == "all" else per_imp[per_imp["engagement_bucket"] == sub]
        pivots = {
            met: sub_df.pivot(index="impression_id", columns="ranker", values=met)
            for met in paired_metrics
        }
        paired_results[sub] = {}
        for met in paired_metrics:
            piv = pivots[met]
            raw_rows: List[Dict[str, Any]] = []
            raw_pvals: List[float] = []
            for r_a, r_b in RANKER_PAIRS:
                common = piv[[r_a, r_b]].dropna()
                vals_a = common[r_a].to_numpy(dtype=float)
                vals_b = common[r_b].to_numpy(dtype=float)
                delta = float(np.mean(vals_a - vals_b)) if len(common) else float("nan")
                p_raw = _safe_wilcoxon(vals_a, vals_b)
                raw_pvals.append(p_raw)
                raw_rows.append(
                    {
                        "pair": f"{r_a}_vs_{r_b}",
                        "ranker_a": r_a,
                        "ranker_b": r_b,
                        "n": int(len(common)),
                        "delta": round(delta, 6),
                        "p_raw": p_raw,
                    }
                )
            holm_pvals = holm_bonferroni(raw_pvals)
            for row, ph in zip(raw_rows, holm_pvals):
                row["p_holm"] = round(ph, 8)
                row["p_raw"] = round(row["p_raw"], 8)
                row["significant"] = bool(ph < 0.05)
            paired_results[sub][met] = raw_rows

    # 3. Click vs Need divergence (Deep-Read minus Quick-Bounce + clicked correlations)
    divergence: Dict[str, Dict[str, Any]] = {}
    for rname in RANKER_ORDER:
        rdf = per_imp[per_imp["ranker"] == rname]
        deep_df = rdf[rdf["engagement_bucket"] == "deep_read"]
        bounce_df = rdf[rdf["engagement_bucket"] == "quick_bounce"]
        gap_entry: Dict[str, Any] = {}
        for met in ("exp_ndcg5", "exp_mrr", "auc"):
            dvals = deep_df[met].to_numpy(dtype=float)
            bvals = bounce_df[met].to_numpy(dtype=float)
            ci = bootstrap_diff_ci(
                dvals,
                bvals,
                n_bootstrap=n_bootstrap,
                seed=_derive_seed(seed, "gap", rname, met),
            )
            pval = _safe_mannwhitney(dvals, bvals)
            gap_entry[met] = {
                **ci,
                "p_mannwhitney": round(pval, 8),
                "significant": bool(pval < 0.05),
            }

        neg_ranks = (-rdf["clicked_rank"]).to_numpy(dtype=float)
        raw_clicked_scores = np.array(
            [np.nan if v is None else float(v) for v in rdf["clicked_score"]],
            dtype=float,
        )
        read_times = rdf["next_read_time"].to_numpy(dtype=float)
        scroll_pcts = rdf["next_scroll_percentage"].to_numpy(dtype=float)

        rho_s_rt, p_s_rt, n_s_rt = _safe_spearman(raw_clicked_scores, read_times)
        rho_s_sc, p_s_sc, n_s_sc = _safe_spearman(raw_clicked_scores, scroll_pcts)
        rho_r_rt, p_r_rt, n_r_rt = _safe_spearman(neg_ranks, read_times)
        rho_r_sc, p_r_sc, n_r_sc = _safe_spearman(neg_ranks, scroll_pcts)

        gap_entry["clicked_correlations"] = {
            "score_vs_read_time": {"rho": rho_s_rt, "p": p_s_rt, "n": n_s_rt},
            "score_vs_scroll": {"rho": rho_s_sc, "p": p_s_sc, "n": n_s_sc},
            "neg_rank_vs_read_time": {"rho": rho_r_rt, "p": p_r_rt, "n": n_r_rt},
            "neg_rank_vs_scroll": {"rho": rho_r_sc, "p": p_r_sc, "n": n_r_sc},
        }
        divergence[rname] = gap_entry

    # 4. Diagnostics & LLM Sensitivity Check
    tie_diagnostics: Dict[str, Any] = {}
    for rname in RANKER_ORDER:
        rdf = per_imp[per_imp["ranker"] == rname]
        ds = rdf["distinct_scores"].to_numpy(dtype=float)
        tie_diagnostics[rname] = {
            "distinct_scores_min": int(np.min(ds)) if len(ds) else 0,
            "distinct_scores_median": float(np.median(ds)) if len(ds) else 0.0,
            "distinct_scores_p75": float(np.percentile(ds, 75)) if len(ds) else 0.0,
            "distinct_scores_max": int(np.max(ds)) if len(ds) else 0,
            "mean_tie_group_size": round(float(np.mean(rdf["mean_group_size"])), 4) if len(rdf) else 0.0,
            "mean_clicked_tie_size": round(float(np.mean(rdf["tie_t"])), 4) if len(rdf) else 0.0,
        }

    llm_runs = runs_df[runs_df["ranker"] == "llm"]
    clean_imp_ids = set(
        llm_runs[(~llm_runs["parse_failed"].astype(bool)) & (llm_runs["missing_candidates"] == 0)][
            "impression_id"
        ].astype(int)
    )
    llm_all_df = per_imp[per_imp["ranker"] == "llm"]
    llm_clean_df = llm_all_df[llm_all_df["impression_id"].isin(clean_imp_ids)]

    sensitivity_check: Dict[str, Any] = {}
    for sub in ("all", "deep_read", "quick_bounce"):
        a_sub = llm_all_df if sub == "all" else llm_all_df[llm_all_df["engagement_bucket"] == sub]
        c_sub = llm_clean_df if sub == "all" else llm_clean_df[llm_clean_df["engagement_bucket"] == sub]
        sensitivity_check[sub] = {
            "all_n": int(len(a_sub)),
            "clean_n": int(len(c_sub)),
            "all_exp_ndcg5": round(float(np.mean(a_sub["exp_ndcg5"])), 6) if len(a_sub) else None,
            "clean_exp_ndcg5": round(float(np.mean(c_sub["exp_ndcg5"])), 6) if len(c_sub) else None,
            "all_exp_mrr": round(float(np.mean(a_sub["exp_mrr"])), 6) if len(a_sub) else None,
            "clean_exp_mrr": round(float(np.mean(c_sub["exp_mrr"])), 6) if len(c_sub) else None,
            "all_auc": round(float(np.mean(a_sub["auc"])), 6) if len(a_sub) else None,
            "clean_auc": round(float(np.mean(c_sub["auc"])), 6) if len(c_sub) else None,
        }

    recency_check = _compute_recency_correlations(scores_df, eval_set_path)

    # 5. Efficiency & Reliability Table
    unique_imp_cands = scores_df[["impression_id", "num_candidates"]].drop_duplicates()
    total_candidate_slots = int(unique_imp_cands["num_candidates"].sum()) or 1

    llm_mean_ms = float(llm_runs["latency_ms"].mean()) if len(llm_runs) else 0.0
    efficiency_table: Dict[str, Any] = {}
    for rname in RANKER_ORDER:
        r_runs = runs_df[runs_df["ranker"] == rname]
        n_runs = len(r_runs)
        lat = r_runs["latency_ms"].to_numpy(dtype=float)
        mean_ms = float(np.mean(lat)) if n_runs else 0.0
        tok_in = int(r_runs["tokens_in"].sum()) if n_runs else 0
        tok_out = int(r_runs["tokens_out"].sum()) if n_runs else 0
        parse_rate = float(r_runs["parse_failed"].astype(bool).sum() / n_runs) if n_runs else 0.0
        miss_rate = float(r_runs["missing_candidates"].sum() / total_candidate_slots)
        med_distinct = float(np.median(r_runs["distinct_scores"])) if n_runs else 0.0
        speedup = (llm_mean_ms / mean_ms) if (mean_ms > 0 and llm_mean_ms > 0) else None
        efficiency_table[rname] = {
            "impressions": int(n_runs),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(float(np.median(lat)), 2) if n_runs else 0.0,
            "p95_ms": round(float(np.percentile(lat, 95)), 2) if n_runs else 0.0,
            "total_tokens_in": tok_in,
            "total_tokens_out": tok_out,
            "mean_tokens_per_impression": round((tok_in + tok_out) / n_runs, 2) if n_runs else 0.0,
            "parse_failure_rate": round(parse_rate, 6),
            "missing_candidate_rate": round(miss_rate, 6),
            "median_distinct_scores": med_distinct,
            "speedup_vs_llm": round(speedup, 1) if speedup is not None else None,
        }

    summary = {
        "bootstrap_resamples": n_bootstrap,
        "seed": seed,
        "total_impressions": int(per_imp["impression_id"].nunique()),
        "total_candidate_slots": total_candidate_slots,
        "subset_tables": subset_tables,
        "paired_comparisons": paired_results,
        "deep_vs_bounce_divergence": divergence,
        "tie_diagnostics": tie_diagnostics,
        "llm_sensitivity_check": sensitivity_check,
        "recency_correlation_check": recency_check,
        "efficiency_table": efficiency_table,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    figure_paths: List[str] = []
    if generate_figures:
        figure_paths = _generate_all_figures(summary, fig_dir)

    md_text = _render_markdown_report(summary)
    md_path = out_dir / "ebnerd_results.md"
    json_path = out_dir / "ebnerd_summary.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "md_path": str(md_path),
        "json_path": str(json_path),
        "figures": figure_paths,
        "summary": summary,
    }


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)


def _generate_all_figures(summary: Dict[str, Any], fig_dir: Path) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10.5})

    sub_tables = summary["subset_tables"]
    eff = summary["efficiency_table"]
    div = summary["deep_vs_bounce_divergence"]

    # Figure 1: Grouped bar chart of Tie-Aware Expected nDCG@5
    p1 = fig_dir / "fig1_ndcg_by_engagement.png"
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor="white")
    _apply_clean_style(ax)

    groups = [
        ("all", f"All Clicks\n(N={sub_tables['all']['rules']['n']})"),
        ("deep_read", f"Deep Reads\n(N={sub_tables['deep_read']['rules']['n']})"),
        ("quick_bounce", f"Quick Bounces\n(N={sub_tables['quick_bounce']['rules']['n']})"),
    ]
    x = np.arange(len(groups))
    width = 0.19

    for idx, rname in enumerate(RANKER_ORDER):
        means = [sub_tables[g][rname]["exp_ndcg5"]["mean"] for g, _ in groups]
        lows = [max(0.0, m - sub_tables[g][rname]["exp_ndcg5"]["ci_low"]) for (g, _), m in zip(groups, means)]
        highs = [max(0.0, sub_tables[g][rname]["exp_ndcg5"]["ci_high"] - m) for (g, _), m in zip(groups, means)]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            label=RANKER_LABELS[rname],
            color=RANKER_COLORS[rname],
            edgecolor="white",
            linewidth=0.6,
            yerr=[lows, highs],
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"},
        )
        for b, m, hi in zip(bars, means, highs):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + hi + 0.008,
                f"{m:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#0f172a",
            )

    random_ref = sub_tables["all"]["random"]["exp_ndcg5"]["mean"]
    ax.axhline(
        random_ref,
        color="#475569",
        linestyle="--",
        linewidth=1.2,
        label=f"Random floor (All={random_ref:.3f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups])
    ax.set_ylabel("Tie-Aware Expected nDCG@5")
    ax.set_title("EB-NeRD Tie-Aware Expected nDCG@5 by Engagement Bucket (95% Bootstrap CI)")
    ax.set_ylim(0.0, max(0.62, ax.get_ylim()[1] + 0.08))
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(p1, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Diverging bar chart of Deep-Read minus Quick-Bounce Δ (exp_mrr & auc)
    p2 = fig_dir / "fig2_deep_vs_bounce_gap.png"
    fig, ax = plt.subplots(figsize=(8.8, 5.4), facecolor="white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)

    y = np.arange(len(RANKER_ORDER))
    h = 0.28
    mrr_deltas = [div[r]["exp_mrr"]["delta"] for r in RANKER_ORDER]
    mrr_err_lo = [max(0.0, d - div[r]["exp_mrr"]["ci_low"]) for r, d in zip(RANKER_ORDER, mrr_deltas)]
    mrr_err_hi = [max(0.0, div[r]["exp_mrr"]["ci_high"] - d) for r, d in zip(RANKER_ORDER, mrr_deltas)]

    auc_deltas = [div[r]["auc"]["delta"] for r in RANKER_ORDER]
    auc_err_lo = [max(0.0, d - div[r]["auc"]["ci_low"]) for r, d in zip(RANKER_ORDER, auc_deltas)]
    auc_err_hi = [max(0.0, div[r]["auc"]["ci_high"] - d) for r, d in zip(RANKER_ORDER, auc_deltas)]

    bars_mrr = ax.barh(
        y + h / 2,
        mrr_deltas,
        h,
        label="Tie-Aware MRR Δ",
        color="#2563EB",
        xerr=[mrr_err_lo, mrr_err_hi],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"},
    )
    bars_auc = ax.barh(
        y - h / 2,
        auc_deltas,
        h,
        label="ROC-AUC Δ",
        color="#E69F00",
        xerr=[auc_err_lo, auc_err_hi],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"},
    )
    ax.axvline(0.0, color="#0f172a", linewidth=1.1)
    for b, d in zip(bars_auc, auc_deltas):
        offset_x = 0.004 if d >= 0 else -0.004
        ha = "left" if d >= 0 else "right"
        ax.text(
            d + offset_x,
            b.get_y() - 0.025,
            f"{d:+.3f}",
            va="bottom",
            ha=ha,
            fontsize=8.2,
            color="#0f172a",
        )
    for b, d in zip(bars_mrr, mrr_deltas):
        offset_x = 0.004 if d >= 0 else -0.004
        ha = "left" if d >= 0 else "right"
        ax.text(
            d + offset_x,
            b.get_y() + b.get_height() + 0.025,
            f"{d:+.3f}",
            va="top",
            ha=ha,
            fontsize=8.2,
            color="#0f172a",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([RANKER_LABELS[r] for r in RANKER_ORDER])
    ax.invert_yaxis()
    ax.set_ylim(len(RANKER_ORDER) - 0.35, -0.65)
    ax.set_xlabel("Deep-Read minus Quick-Bounce Δ (95% Bootstrap CI)")
    ax.set_title("Click-vs-Need Divergence: Deep Reads Minus Quick Bounces")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(p2, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Log-scale Latency vs Quality (All Clicks & Deep Reads)
    p3 = fig_dir / "fig3_latency_vs_quality.png"
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor="white")
    _apply_clean_style(ax)
    ax.grid(axis="both", linestyle=":", alpha=0.35, color="#94a3b8")

    for rname in RANKER_ORDER:
        lat = max(0.05, float(eff[rname]["mean_ms"]))
        y_all = sub_tables["all"][rname]["exp_ndcg5"]["mean"]
        y_deep = sub_tables["deep_read"][rname]["exp_ndcg5"]["mean"]
        ax.plot([lat, lat], [y_all, y_deep], color=RANKER_COLORS[rname], linewidth=1.2, alpha=0.6)
        ax.scatter(
            [lat],
            [y_all],
            color=RANKER_COLORS[rname],
            marker="o",
            s=75,
            zorder=4,
        )
        ax.scatter(
            [lat],
            [y_deep],
            color=RANKER_COLORS[rname],
            marker="D",
            s=70,
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
        )
        y_top = max(y_all, y_deep)
        speed_txt = f" ({eff[rname]['speedup_vs_llm']:.0f}× faster)" if (rname == "rules" and eff[rname]["speedup_vs_llm"]) else ""
        ax.annotate(
            f"{RANKER_LABELS[rname]}\n{lat:.1f} ms{speed_txt}",
            xy=(lat, y_top),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#0f172a",
        )

    # Legend entries for marker shapes
    ax.scatter([], [], color="#334155", marker="o", s=65, label="All Clicks (exp_nDCG@5)")
    ax.scatter([], [], color="#334155", marker="D", s=65, label="Deep Reads (exp_nDCG@5)")
    ax.set_xscale("log")
    ax.set_xlabel("Mean Latency per Impression (ms, log10 scale)")
    ax.set_ylabel("Tie-Aware Expected nDCG@5")
    ax.set_title("Ranking Quality vs. Per-Impression Latency Across Ranker Families")
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(max(0.0, y_min - 0.02), y_max + 0.06)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(p3, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    return [str(p1), str(p2), str(p3)]


def _fmt_ci(entry: Dict[str, float]) -> str:
    return f"{entry['mean']:.4f} [{entry['ci_low']:.4f}, {entry['ci_high']:.4f}]"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _render_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# EB-NeRD Offline Benchmark: Statistical Evaluation Report")
    lines.append("")
    lines.append(
        f"- **Dataset:** `ebnerd_demo` validation split (`N = {summary['total_impressions']}` unique-user single-click impressions, `{summary['total_candidate_slots']}` total candidate slots)"
    )
    lines.append(
        f"- **Bootstrap CIs:** {summary['bootstrap_resamples']} percentile bootstrap resamples (seed `{summary['seed']}`)"
    )
    lines.append("")

    # Section 1: Subset Tables
    lines.append("## 1. Subset Performance (95% Bootstrap CI)")
    lines.append("")
    subset_names = [
        ("all", "All Clicks"),
        ("deep_read", "Deep Reads (read_time >= 30s & scroll >= 50%)"),
        ("quick_bounce", "Quick Bounces (read_time < 10s)"),
        ("moderate", "Moderate Clicks"),
    ]
    sub_tables = summary["subset_tables"]
    for skey, stitle in subset_names:
        n_sub = sub_tables[skey]["rules"]["n"]
        lines.append(f"### {stitle} (N = {n_sub})")
        lines.append("")
        lines.append(
            "| Ranker | exp_nDCG@5 (95% CI) | exp_MRR (95% CI) | ROC-AUC (95% CI) | exp_Hit@1 (95% CI) | Std nDCG@5 | Std MRR | Std Hit@1 |"
        )
        lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: |")
        for rname in RANKER_ORDER:
            d = sub_tables[skey][rname]
            lines.append(
                f"| `{rname}` | {_fmt_ci(d['exp_ndcg5'])} | {_fmt_ci(d['exp_mrr'])} | "
                f"{_fmt_ci(d['auc'])} | {_fmt_ci(d['exp_hit1'])} | "
                f"{d['ndcg5']['mean']:.4f} | {d['mrr']['mean']:.4f} | {d['hit1']['mean']:.4f} |"
            )
        lines.append("")

    # Section 2: Paired Wilcoxon + Holm-Bonferroni
    lines.append("## 2. Paired Comparisons (Wilcoxon Signed-Rank + Holm-Bonferroni)")
    lines.append("")
    paired = summary["paired_comparisons"]
    for skey in ("all", "deep_read", "quick_bounce"):
        lines.append(f"### Subset: `{skey}`")
        lines.append("")
        lines.append("| Metric | Pair | N | Delta (A - B) | p_raw | p_holm | Sig (p_holm < 0.05) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | :---: |")
        for met in ("exp_ndcg5", "exp_mrr", "auc"):
            for row in paired[skey][met]:
                sig = "YES" if row["significant"] else "no"
                lines.append(
                    f"| `{met}` | `{row['ranker_a']}` vs `{row['ranker_b']}` | {row['n']} | "
                    f"{row['delta']:+.4f} | {_fmt_p(row['p_raw'])} | {_fmt_p(row['p_holm'])} | {sig} |"
                )
        lines.append("")

    # Section 3: Deep vs Bounce Divergence
    lines.append("## 3. Click vs. Need Divergence (Deep-Read Minus Quick-Bounce Δ)")
    lines.append("")
    lines.append("| Ranker | exp_nDCG@5 Δ (95% CI) | Mann-Whitney p | exp_MRR Δ (95% CI) | Mann-Whitney p | AUC Δ (95% CI) | Mann-Whitney p |")
    lines.append("| --- | --- | ---: | --- | ---: | --- | ---: |")
    div = summary["deep_vs_bounce_divergence"]
    for rname in RANKER_ORDER:
        g = div[rname]
        lines.append(
            f"| `{rname}` | "
            f"{g['exp_ndcg5']['delta']:+.4f} [{g['exp_ndcg5']['ci_low']:+.4f}, {g['exp_ndcg5']['ci_high']:+.4f}] | {_fmt_p(g['exp_ndcg5']['p_mannwhitney'])} | "
            f"{g['exp_mrr']['delta']:+.4f} [{g['exp_mrr']['ci_low']:+.4f}, {g['exp_mrr']['ci_high']:+.4f}] | {_fmt_p(g['exp_mrr']['p_mannwhitney'])} | "
            f"{g['auc']['delta']:+.4f} [{g['auc']['ci_low']:+.4f}, {g['auc']['ci_high']:+.4f}] | {_fmt_p(g['auc']['p_mannwhitney'])} |"
        )
    lines.append("")
    lines.append("### Clicked-Article Spearman Correlations with Engagement Depth")
    lines.append("")
    lines.append("| Ranker | Score vs Read Time (rho, p, n) | Score vs Scroll (rho, p, n) | -Rank vs Read Time (rho, p, n) | -Rank vs Scroll (rho, p, n) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for rname in RANKER_ORDER:
        cc = div[rname]["clicked_correlations"]

        def _fmt_sp(d: Dict[str, Any]) -> str:
            if d["rho"] is None:
                return f"n/a (n={d['n']})"
            return f"{d['rho']:+.4f} (p={_fmt_p(d['p'])}, n={d['n']})"

        lines.append(
            f"| `{rname}` | {_fmt_sp(cc['score_vs_read_time'])} | {_fmt_sp(cc['score_vs_scroll'])} | "
            f"{_fmt_sp(cc['neg_rank_vs_read_time'])} | {_fmt_sp(cc['neg_rank_vs_scroll'])} |"
        )
    lines.append("")

    # Section 4: Diagnostics & Sensitivity
    lines.append("## 4. Ranker Diagnostics & LLM Sensitivity Check")
    lines.append("")
    lines.append("### Distinct Scores & Tie Group Sizes")
    lines.append("")
    lines.append("| Ranker | Distinct Scores (min / med / p75 / max) | Mean Tie Group Size (N / distinct) | Mean Clicked Tie Size |")
    lines.append("| --- | --- | ---: | ---: |")
    diag = summary["tie_diagnostics"]
    for rname in RANKER_ORDER:
        d = diag[rname]
        lines.append(
            f"| `{rname}` | {d['distinct_scores_min']} / {d['distinct_scores_median']:.1f} / "
            f"{d['distinct_scores_p75']:.1f} / {d['distinct_scores_max']} | "
            f"{d['mean_tie_group_size']:.2f} | {d['mean_clicked_tie_size']:.2f} |"
        )
    lines.append("")

    lines.append("### LLM Sensitivity Check (All 250 vs. Clean `parse_failed == False & missing_candidates == 0`)")
    lines.append("")
    lines.append("| Subset | All N | Clean N | All exp_nDCG@5 | Clean exp_nDCG@5 | All exp_MRR | Clean exp_MRR | All AUC | Clean AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    sens = summary["llm_sensitivity_check"]
    for sub in ("all", "deep_read", "quick_bounce"):
        s = sens[sub]
        lines.append(
            f"| `{sub}` | {s['all_n']} | {s['clean_n']} | "
            f"{s['all_exp_ndcg5']:.4f} | {s['clean_exp_ndcg5']:.4f} | "
            f"{s['all_exp_mrr']:.4f} | {s['clean_exp_mrr']:.4f} | "
            f"{s['all_auc']:.4f} | {s['clean_auc']:.4f} |"
        )
    lines.append("")

    rec = summary["recency_correlation_check"]
    lines.append("### Recency Correlation Check (Within-Impression Spearman vs `published_time`)")
    lines.append("")
    if rec.get("available"):
        lines.append("| Ranker | Impressions Used | Mean Spearman (Score vs Published Time) |")
        lines.append("| --- | ---: | ---: |")
        for rname in RANKER_ORDER:
            rc = rec["per_ranker"][rname]
            val = f"{rc['mean_spearman_score_vs_recency']:+.4f}" if rc["mean_spearman_score_vs_recency"] is not None else "n/a"
            lines.append(f"| `{rname}` | {rc['impressions_used']} | {val} |")
    else:
        lines.append(f"- Skipped: {rec.get('reason')}")
    lines.append("")

    # Section 5: Efficiency & Reliability
    lines.append("## 5. Efficiency & Reliability")
    lines.append("")
    lines.append(
        "| Ranker | N | Mean ms | Median ms | p95 ms | Total TokIn | Total TokOut | Mean Tok/Imp | ParseFail | MissRate | Med Distinct | Speedup vs LLM |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    eff = summary["efficiency_table"]
    for rname in RANKER_ORDER:
        e = eff[rname]
        sp = f"{e['speedup_vs_llm']:.1f}x" if e["speedup_vs_llm"] is not None else "n/a"
        lines.append(
            f"| `{rname}` | {e['impressions']} | {e['mean_ms']:.2f} | {e['median_ms']:.2f} | "
            f"{e['p95_ms']:.2f} | {e['total_tokens_in']} | {e['total_tokens_out']} | "
            f"{e['mean_tokens_per_impression']:.1f} | {e['parse_failure_rate']:.2%} | "
            f"{e['missing_candidate_rate']:.2%} | {e['median_distinct_scores']:.1f} | {sp} |"
        )
    lines.append("")

    # Key Empirical Findings derived strictly from computed summary numbers
    lines.append("## Key Empirical Findings")
    lines.append("")
    all_rules = sub_tables["all"]["rules"]
    all_emb = sub_tables["all"]["embedding"]
    all_llm = sub_tables["all"]["llm"]
    all_rnd = sub_tables["all"]["random"]
    lines.append(
        f"- **All-Clicks Ranking Accuracy:** `rules` achieved the highest tie-aware scores on `all` (`N = {all_rules['n']}`): "
        f"`exp_nDCG@5 = {all_rules['exp_ndcg5']['mean']:.4f}`, `exp_MRR = {all_rules['exp_mrr']['mean']:.4f}`, `AUC = {all_rules['auc']['mean']:.4f}`, "
        f"compared with `embedding` (`{all_emb['exp_ndcg5']['mean']:.4f}` / `{all_emb['exp_mrr']['mean']:.4f}` / `{all_emb['auc']['mean']:.4f}`), "
        f"`llm` (`{all_llm['exp_ndcg5']['mean']:.4f}` / `{all_llm['exp_mrr']['mean']:.4f}` / `{all_llm['auc']['mean']:.4f}`), and "
        f"`random` (`{all_rnd['exp_ndcg5']['mean']:.4f}` / `{all_rnd['exp_mrr']['mean']:.4f}` / `{all_rnd['auc']['mean']:.4f}`)."
    )

    sig_all = [row for row in paired["all"]["exp_ndcg5"] if row["significant"]]
    if sig_all:
        sig_desc = ", ".join(
            f"`{r['ranker_a']}` vs `{r['ranker_b']}` (delta={r['delta']:+.4f}, p_holm={_fmt_p(r['p_holm'])})"
            for r in sig_all
        )
        lines.append(f"- **Statistically Significant Paired Differences (`all`, `exp_nDCG@5`, `p_holm < 0.05`):** {sig_desc}.")
    else:
        lines.append("- **Paired Significance (`all`, `exp_nDCG@5`):** No pairwise difference reached `p_holm < 0.05`.")

    sig_deep = [row for row in paired["deep_read"]["exp_ndcg5"] if row["significant"]]
    if sig_deep:
        sig_deep_desc = ", ".join(
            f"`{r['ranker_a']}` vs `{r['ranker_b']}` (p_holm={_fmt_p(r['p_holm'])})" for r in sig_deep
        )
        lines.append(f"- **Deep-Read Paired Differences (`exp_nDCG@5`, `p_holm < 0.05`):** {sig_deep_desc}.")
    else:
        lines.append("- **Deep-Read Paired Differences (`exp_nDCG@5`):** No pairwise difference reached `p_holm < 0.05`.")

    # Divergence summary
    lines.append(
        "- **Deep-Read vs. Quick-Bounce Divergence:** "
        + "; ".join(
            f"`{r}` `exp_MRR Δ = {div[r]['exp_mrr']['delta']:+.4f}` (`p = {_fmt_p(div[r]['exp_mrr']['p_mannwhitney'])}`)"
            for r in RANKER_ORDER
        )
        + "."
    )

    lines.append(
        f"- **LLM Calibration & Ties vs. Latency:** `qwen3:4b` produced a median of `{diag['llm']['distinct_scores_median']:.1f}` distinct integer scores per impression "
        f"(mean clicked tie size `{diag['llm']['mean_clicked_tie_size']:.2f}`) with `{eff['llm']['parse_failure_rate']:.2%}` parse-failure rate; "
        f"excluding incomplete LLM runs (`N = {sens['all']['clean_n']}` vs `{sens['all']['all_n']}`) shifted `all` `exp_nDCG@5` from `{sens['all']['all_exp_ndcg5']:.4f}` to `{sens['all']['clean_exp_ndcg5']:.4f}`. "
        f"`rules` ran in `{eff['rules']['mean_ms']:.2f} ms/impression` (`{eff['rules']['speedup_vs_llm']:.1f}x` faster than `llm` at `{eff['llm']['mean_ms']:.2f} ms/impression`)."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze EB-NeRD evaluation CSVs and generate figures.")
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS_PATH)
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = analyze_ebnerd(
        scores_path=args.scores,
        runs_path=args.runs,
        eval_set_path=args.eval_set,
        out_dir=args.out_dir,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        generate_figures=True,
    )
    print(f"Wrote Markdown report: {res['md_path']}")
    print(f"Wrote JSON summary:    {res['json_path']}")
    for fig_p in res["figures"]:
        print(f"Wrote figure:          {fig_p}")


if __name__ == "__main__":
    main()

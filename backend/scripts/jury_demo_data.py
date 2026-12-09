"""Build the offline jury demo's benchmark payload from checked-in results."""

import base64
from collections import Counter, defaultdict
import csv
import json
import math

from scripts.analyze_ebnerd import compute_tie_aware_impression_metrics

RANKERS = ("rules", "embedding", "llm", "random")
FIGURES = (
    "fig1_ndcg_by_engagement.png",
    "fig2_deep_vs_bounce_gap.png",
    "fig3_latency_vs_quality.png",
)


def _csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_cases(scores_path, runs_path):
    """Join by impression and ranker, then discard all original identifiers."""
    runs = {}
    configs = {}
    for row in _csv_rows(runs_path):
        ranker = row["ranker"]
        key = (row["impression_id"], ranker)
        if key in runs or ranker not in RANKERS:
            raise ValueError("Unexpected or duplicate ranker run")
        runs[key] = int(row["missing_candidates"])
        config = (row["model_name"], row["prompt_version"])
        if configs.setdefault(ranker, config) != config:
            raise ValueError("Mixed benchmark configurations")

    scores = defaultdict(dict)
    for row in _csv_rows(scores_path):
        candidates = scores[row["impression_id"], row["ranker"]]
        if row["article_id"] in candidates or row["clicked"] not in ("True", "False"):
            raise ValueError("Duplicate candidate or invalid click flag")
        candidates[row["article_id"]] = row
    if scores.keys() != runs.keys():
        raise ValueError("Score rows and runs do not join one-to-one by impression and ranker")

    cases = []
    users = set()
    for index, impression in enumerate(sorted({key[0] for key in runs}, key=int), 1):
        first = scores.get((impression, "rules"), {})
        candidate_ids = sorted(first, key=int)
        clicked_ids = [aid for aid in candidate_ids if first[aid]["clicked"] == "True"]
        if len(clicked_ids) != 1:
            raise ValueError("Expected exactly one observed click")
        clicked = clicked_ids[0]
        observed = first[clicked]
        length = len(candidate_ids)
        group = observed["engagement_bucket"]
        user = observed["user_id"]
        if user in users or group not in ("deep_read", "quick_bounce", "moderate"):
            raise ValueError("Repeated user or unexpected engagement bucket")
        users.add(user)
        read = float(observed["next_read_time"])
        scroll = float(observed["next_scroll_percentage"])
        rankings = {}

        for ranker in RANKERS:
            key = (impression, ranker)
            if scores.get(key, {}).keys() != first.keys():
                raise ValueError("Rankers disagree on candidate membership")
            rows = [scores[key][aid] for aid in candidate_ids]
            flags = [row["clicked"] == "True" for row in rows]
            click_index = candidate_ids.index(clicked)
            if sum(flags) != 1 or not flags[click_index]:
                raise ValueError("Rankers disagree on the observed click")
            if any(
                (row["user_id"], row["engagement_bucket"], int(row["num_candidates"]),
                 float(row["next_read_time"]), float(row["next_scroll_percentage"]),
                 row["engagement_label"])
                != (user, group, length, read, scroll, group if flag else "not_clicked")
                for row, flag in zip(rows, flags)
            ):
                raise ValueError("Inconsistent impression metadata")

            values = [float(row["score"]) if row["score"] else None for row in rows]
            ranks = [int(row["rank"]) for row in rows]
            if (
                any(value is not None and not math.isfinite(value) for value in values)
                or sorted(ranks) != list(range(1, length + 1))
                or values.count(None) != runs[key]
            ):
                raise ValueError("Unexpected rank or missing score encoding")
            metrics = compute_tie_aware_impression_metrics(values, ranks, flags)
            ahead, tied = metrics["tie_g"], metrics["tie_t"]
            rankings[ranker] = {"score": values[click_index], "position": [ahead + 1, ahead + tied]}

        cases.append({
            "id": f"Case {index:03}",
            "group": group,
            "candidateCount": length,
            "clicked": f"Candidate {chr(ord('A') + candidate_ids.index(clicked))}",
            "readSeconds": read,
            "scrollPercent": scroll,
            "rankings": rankings,
        })
    return cases, configs


def load_benchmark(study_dir):
    results = study_dir / "results"
    summary = json.loads((results / "ebnerd_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((study_dir / "ebnerd_eval_manifest.json").read_text(encoding="utf-8"))
    cases, configs = load_cases(results / "ebnerd_scores.csv", results / "ebnerd_runs.csv")
    if (
        len(cases) != manifest["total_impressions"]
        or len(cases) != summary["total_impressions"]
        or sum(case["candidateCount"] for case in cases) != summary["total_candidate_slots"]
        or Counter(case["group"] for case in cases) != manifest["bucket_counts"]
    ):
        raise ValueError("Benchmark cases disagree with the summary or manifest")

    return {
        "cases": cases,
        "configs": configs,
        "revision": "4846d05 (phase-4-eb)",
        "summary": {
            "subset_tables": {
                group: {
                    ranker: {key: row[key] for key in ("exp_ndcg5", "exp_mrr", "auc", "exp_hit1")}
                    for ranker, row in rankers.items()
                }
                for group, rankers in summary["subset_tables"].items()
            },
            "deep_vs_bounce_divergence": {
                ranker: row["exp_ndcg5"]
                for ranker, row in summary["deep_vs_bounce_divergence"].items()
            },
            "efficiency_table": summary["efficiency_table"],
            "llm_sensitivity_check": summary["llm_sensitivity_check"],
            "paired_comparisons": summary["paired_comparisons"],
            "paired_significant": any(
                row["significant"]
                for metrics in summary["paired_comparisons"].values()
                for comparisons in metrics.values()
                for row in comparisons
            ),
            "bootstrap_resamples": summary["bootstrap_resamples"],
        },
        "manifest": {
            key: manifest[key] for key in
            ("total_impressions", "unique_users", "bucket_counts", "thresholds", "seed", "drop_counts")
        },
        "figures": [
            "data:image/png;base64," + base64.b64encode((results / "figures" / name).read_bytes()).decode("ascii")
            for name in FIGURES
        ],
    }

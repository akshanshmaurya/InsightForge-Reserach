import csv
import json
from pathlib import Path

import pytest

from scripts.jury_demo_data import RANKERS, load_cases
from scripts.export_demo_data import _safe_script_json, export_demo_html


def write_cases(path: Path, inconsistent=False):
    score_path = path / "ebnerd_scores.csv"
    run_path = path / "ebnerd_runs.csv"
    with score_path.open("w", newline="") as scores, run_path.open("w", newline="") as runs:
        score_writer = csv.writer(scores)
        run_writer = csv.writer(runs)
        score_writer.writerow([
            "impression_id", "user_id", "engagement_bucket", "next_read_time",
            "next_scroll_percentage", "num_candidates", "article_id", "clicked",
            "engagement_label", "ranker", "score", "rank",
        ])
        run_writer.writerow(["impression_id", "ranker", "missing_candidates", "model_name", "prompt_version"])
        for ranker in reversed(RANKERS):
            run_writer.writerow(["12345", ranker, 2 if ranker == "llm" else 0, ranker, ""])
            for rank, article in reversed(list(enumerate(["9001", "9002", "9003"], 1))):
                clicked = article == ("9001" if inconsistent and ranker == "llm" else "9002")
                score_writer.writerow([
                    "12345", "55555", "deep_read", 45, 65, 3, article, clicked,
                    "deep_read" if clicked else "not_clicked", ranker,
                    "" if ranker == "llm" and rank > 1 else 1 if rank == 1 else 0, rank,
                ])
    return score_path, run_path


def test_cases_validate_and_anonymize_unordered_rows(tmp_path):
    cases, _ = load_cases(*write_cases(tmp_path))
    assert len(cases) == 1
    case = cases[0]
    assert case["id"] == "Case 001"
    assert case["clicked"] == "Candidate B"
    assert case["rankings"]["llm"] == {"score": None, "position": [2, 3]}
    assert case["rankings"]["rules"] == {"score": 0.0, "position": [2, 3]}
    assert all(raw_id not in str(cases) for raw_id in ("12345", "55555", "9001", "9002", "9003"))


def test_cases_reject_disagreement_about_observed_click(tmp_path):
    with pytest.raises(ValueError, match="click"):
        load_cases(*write_cases(tmp_path, inconsistent=True))


def test_repackage_existing_export_without_inference(tmp_path):
    source = tmp_path / "previous.html"
    output = tmp_path / "jury.html"
    payload = {"snapshot_id": "pool_dev", "test": "</script><script>alert(1)</script>"}
    source.write_text(
        '<script id="data" type="application/json">' + _safe_script_json(payload) + "</script>",
        encoding="utf-8",
    )
    _, exported = export_demo_html(output_path=output, from_demo=source)
    html = output.read_text(encoding="utf-8")
    assert exported == payload
    assert payload["test"] not in html
    start = html.index('<script id="benchmark-data" type="application/json">')
    benchmark = json.loads(html[start:].split(">", 1)[1].split("</script>", 1)[0])
    assert len(benchmark["cases"]) == benchmark["manifest"]["total_impressions"]
    assert all(figure.startswith("data:image/png;base64,") for figure in benchmark["figures"])
    assert "__JURY_" not in html
    for anchor in ("project", "prototype", "findings/test", "findings/reading-depth", "reference/statistics"):
        assert f'href="#{anchor}"' in html
    assert 'id="method-left"' in html and 'id="method-right"' in html
    assert source.read_text(encoding="utf-8").startswith('<script id="data"')

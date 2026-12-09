# InsightForge

InsightForge is a semester research project on personalized news ranking. The **English RSS prototype** ranks a frozen pool of 90 articles across seven industries for preset reader profiles. The **Danish EB-NeRD benchmark** compares four ranking methods on 250 sampled impressions from 250 users.

Rules had the highest observed overall expected nDCG@5 (**0.4459**). The local LLM, **qwen3:4b**, ranked deep-read clicks higher than quick-bounce clicks in this sample. No reported paired head-to-head comparison survived Holm correction. See the [statistical report](study/results/ebnerd_results.md) for the estimates, intervals, and diagnostics.

## Open the jury demo

On Windows, double-click **demo\insightforge_demo.html** from the repository root. The generated HTML stays local and is Git-ignored. A fresh clone includes the source and research evidence. See [setup and usage](#setup-and-usage) for the inputs needed to create an export.

| View | What to inspect |
| --- | --- |
| **Project** | The research question and real headlines from an English reader preset |
| **Try the prototype** | Preset switching, side-by-side rankings, article positions, and ranker agreement |
| **Research findings** | Observed anonymized cases, engagement and metric filters, statistical comparisons, and runtime |
| **Technical reference** | Sampling, model configurations, metrics, reliability, and reproducibility |

The exported page runs from a browser without a server. English LLM scores are cached judgments. Changing a preset or ranking method selects already embedded results.

## Research findings

The benchmark uses EB-NeRD demo validation impressions with exactly one observed click per impression and one sampled impression per user. The stratified sample contains 100 deep reads, 100 quick bounces, and 50 moderate clicks. Expected nDCG@5 is unitless on a 0–1 scale. It rewards a higher clicked position within the first five results and averages the contribution over tied positions.

| Scope | Measure | Observed result |
| --- | --- | --- |
| All 250 impressions | Expected nDCG@5 | Rules **0.4459**, random **0.4265**, embedding **0.4020**, local LLM **0.3977** |
| qwen3:4b, 100 deep reads and 100 quick bounces | Expected nDCG@5, deep minus bounce | **0.4425** vs **0.3561**. Difference **+0.0864**, 95% bootstrap CI **[+0.0022, +0.1621]** |
| Same qwen3:4b groups | Two-sided Mann–Whitney test | Unadjusted **p = 0.0346**, comparing the distributions within this one ranker |
| All, deep-read, and quick-bounce subsets | Paired Wilcoxon tests within each reported metric and subset | No ranker pair remained significant after Holm correction |
| All 250 impressions, recorded benchmark setup | Mean latency in milliseconds per impression | Rules **0.78 ms**, embedding **332.33 ms**, local LLM **6,240.64 ms**, random **0.13 ms** |

Deep reads lasted at least 30 seconds and reached at least 50% scroll. Quick bounces lasted under 10 seconds. Other eligible clicks are moderate. Reading time and scroll depth are proxies for engagement. Comparing the LLM’s two groups does not test whether its group gap differs from another ranker’s.

[Statistical report](study/results/ebnerd_results.md) · [Machine-readable summary](study/results/ebnerd_summary.json) · [Quality by engagement](study/results/figures/fig1_ndcg_by_engagement.png) · [Deep-read versus bounce gaps](study/results/figures/fig2_deep_vs_bounce_gap.png) · [Latency versus quality](study/results/figures/fig3_latency_vs_quality.png)

## Architecture and data flow

| Pipeline | Input and preparation | Ranking | Output |
| --- | --- | --- | --- |
| English prototype | Industry RSS → verification, provenance, deduplication, and a frozen SQLite pool → preset interests and need | Rules v2 using lexical, industry, and recency signals, English all-MiniLM-L6-v2 embeddings, and cached Gemini gemini-3.5-flash-lite judgments | Ranked articles, overlap and agreement, and optional demo-only rank fusion in the offline website |
| Danish benchmark | EB-NeRD validation candidate sets and prior reading history → eligibility filters → one impression per user → stratification with seed 42 | Danish rules baseline, multilingual paraphrase-MiniLM-L12-v2 embeddings, local Ollama qwen3:4b batched judging, and seeded random ranking | Candidate score and run CSVs, tie-aware metrics, paired tests, reliability diagnostics, and figures |

The exporter joins benchmark score and run records by impression and ranker and checks the observed click across rankers. It converts the records into anonymized display cases. The two pipelines use separate data and model configurations. Their outputs meet in the jury website.

## Setup and usage

The tracked [manifest](study/ebnerd_eval_manifest.json), [analysis](study/results/ebnerd_results.md), [score CSV](study/results/ebnerd_scores.csv), and [run CSV](study/results/ebnerd_runs.csv) are available directly from a fresh clone.

### Create the backend environment

From the repository root, use Python 3.12 as in the verified Windows environment:

~~~powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
~~~

To run the separate FastAPI application locally, run these commands from the repository root. On startup the app creates its configured tables and seeds a development database. The default SQLite path is **backend/data/insightforge.db** and can be overridden with **DATABASE_URL**.

~~~powershell
Set-Location backend
.\.venv\Scripts\python.exe -u run_backend.py
~~~

The health endpoint is **GET /** on **127.0.0.1:8000**. See the [environment template](backend/.env.example) and [script guide](backend/scripts/README.md) for configuration.

### Regenerate the jury export from an existing export

Run from the repository root. This path reuses embedded English rankings and reads the tracked benchmark artifacts. It skips model execution and writes a sibling preview for review.

~~~powershell
backend\.venv\Scripts\python.exe -u backend\scripts\export_demo_data.py --snapshot-id pool_dev --from-demo demo\insightforge_demo.html --output demo\insightforge_jury_preview.html
~~~

### Build the first export

If there is no existing export, use the normal exporter without **--from-demo**. It requires the selected snapshot in the local SQLite **study_pool**, local English embedding model weights, and **STUDY_LLM_PROVIDER** and **STUDY_LLM_MODEL** set to the cache configuration. The command below uses the jury cache’s configuration. Scores are read from **study/cache/llm/**. Missing LLM cache entries appear as missing scores. The exact jury rankings require the original frozen pool and corresponding local model and cache inputs.

~~~powershell
$env:STUDY_LLM_PROVIDER = 'gemini'
$env:STUDY_LLM_MODEL = 'gemini-3.5-flash-lite'
backend\.venv\Scripts\python.exe -u backend\scripts\export_demo_data.py --snapshot-id pool_dev
~~~

Use [the pool guide](backend/scripts/README.md#reproducible-article-pool-build_poolpy) to build a new snapshot from live RSS. That creates a different collection from the frozen jury inputs.

## Testing and reproducibility

From the repository root:

~~~powershell
Set-Location backend
.\.venv\Scripts\python.exe -u -m pytest -q -p no:cacheprovider
~~~

The default suite selects offline tests. The **slow** test uses a real embedding model, and the **live** test calls an external LLM provider when configured. Both are opt-in through an explicit pytest marker selection.

The recorded benchmark is from Git tag **phase-4-eb** (commit **4846d05**). See [dataset preparation](backend/scripts/prepare_ebnerd.py), [ranker evaluation](backend/scripts/run_ebnerd_eval.py), [statistical analysis](backend/scripts/analyze_ebnerd.py), and the [reproduction commands](backend/scripts/README.md#preparing-the-eb-nerd-offline-benchmark-prepare_ebnerdpy). Re-analysis uses the checked-in CSVs. A fresh ranking run requires the prepared dataset, local embedding weights, and Ollama with qwen3:4b.

## Repository map

| Path | Role |
| --- | --- |
| [backend/app](backend/app) | FastAPI app, RSS pipeline, research rankers, and jury website source |
| [backend/scripts](backend/scripts) | Pool construction, benchmark preparation, evaluation, analysis, and export |
| [backend/tests](backend/tests) | Offline regression and integration tests, plus opt-in model checks |
| [study](study) | Public pool metadata, sampling manifest, benchmark outputs, and figures |

## Limitations

The benchmark evaluates observed clicks in a deliberately stratified sample. The results do not estimate population click-through rate or establish that ranking caused longer reading. The project did not collect human ratings of need or satisfaction. The local LLM frequently tied candidate scores, flagged **6.00%** of impression runs, and left **2.35%** of candidate slots without a score. The report includes a clean-subset sensitivity check. The English preset experience illustrates personalization using a different pool and configuration from the Danish experiment.

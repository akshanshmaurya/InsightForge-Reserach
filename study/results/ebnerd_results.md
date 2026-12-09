# EB-NeRD Offline Benchmark: Statistical Evaluation Report

- **Dataset:** `ebnerd_demo` validation split (`N = 250` unique-user single-click impressions, `2041` total candidate slots)
- **Bootstrap CIs:** 2000 percentile bootstrap resamples (seed `42`)

## 1. Subset Performance (95% Bootstrap CI)

### All Clicks (N = 250)

| Ranker | exp_nDCG@5 (95% CI) | exp_MRR (95% CI) | ROC-AUC (95% CI) | exp_Hit@1 (95% CI) | Std nDCG@5 | Std MRR | Std Hit@1 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `rules` | 0.4459 [0.4014, 0.4882] | 0.4106 [0.3705, 0.4514] | 0.5385 [0.4919, 0.5825] | 0.2080 [0.1560, 0.2600] | 0.4459 | 0.4106 | 0.2080 |
| `embedding` | 0.4020 [0.3599, 0.4428] | 0.3598 [0.3259, 0.3959] | 0.5171 [0.4774, 0.5579] | 0.1360 [0.0920, 0.1800] | 0.4020 | 0.3598 | 0.1360 |
| `llm` | 0.3977 [0.3645, 0.4329] | 0.3556 [0.3278, 0.3823] | 0.4991 [0.4608, 0.5340] | 0.1369 [0.1141, 0.1610] | 0.3833 | 0.3491 | 0.1200 |
| `random` | 0.4265 [0.3861, 0.4641] | 0.3701 [0.3356, 0.4055] | 0.5334 [0.4932, 0.5758] | 0.1400 [0.1000, 0.1840] | 0.4265 | 0.3701 | 0.1400 |

### Deep Reads (read_time >= 30s & scroll >= 50%) (N = 100)

| Ranker | exp_nDCG@5 (95% CI) | exp_MRR (95% CI) | ROC-AUC (95% CI) | exp_Hit@1 (95% CI) | Std nDCG@5 | Std MRR | Std Hit@1 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `rules` | 0.4249 [0.3573, 0.4906] | 0.3878 [0.3320, 0.4534] | 0.5166 [0.4438, 0.5894] | 0.1800 [0.1100, 0.2500] | 0.4249 | 0.3878 | 0.1800 |
| `embedding` | 0.4097 [0.3454, 0.4749] | 0.3653 [0.3106, 0.4258] | 0.5093 [0.4447, 0.5755] | 0.1500 [0.0800, 0.2200] | 0.4097 | 0.3653 | 0.1500 |
| `llm` | 0.4425 [0.3837, 0.4975] | 0.3924 [0.3480, 0.4392] | 0.5477 [0.4915, 0.6040] | 0.1711 [0.1286, 0.2129] | 0.4141 | 0.3726 | 0.1400 |
| `random` | 0.4201 [0.3583, 0.4864] | 0.3694 [0.3132, 0.4291] | 0.5227 [0.4605, 0.5869] | 0.1500 [0.0800, 0.2200] | 0.4201 | 0.3694 | 0.1500 |

### Quick Bounces (read_time < 10s) (N = 100)

| Ranker | exp_nDCG@5 (95% CI) | exp_MRR (95% CI) | ROC-AUC (95% CI) | exp_Hit@1 (95% CI) | Std nDCG@5 | Std MRR | Std Hit@1 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `rules` | 0.4387 [0.3713, 0.5075] | 0.3982 [0.3388, 0.4623] | 0.5365 [0.4685, 0.6021] | 0.1900 [0.1100, 0.2700] | 0.4387 | 0.3982 | 0.1900 |
| `embedding` | 0.4148 [0.3492, 0.4822] | 0.3812 [0.3250, 0.4398] | 0.5493 [0.4835, 0.6152] | 0.1500 [0.0800, 0.2200] | 0.4148 | 0.3812 | 0.1500 |
| `llm` | 0.3561 [0.3009, 0.4127] | 0.3203 [0.2822, 0.3623] | 0.4522 [0.3979, 0.5126] | 0.1063 [0.0752, 0.1389] | 0.3575 | 0.3407 | 0.1300 |
| `random` | 0.4262 [0.3605, 0.4890] | 0.3682 [0.3185, 0.4211] | 0.5467 [0.4843, 0.6116] | 0.1300 [0.0700, 0.2000] | 0.4262 | 0.3682 | 0.1300 |

### Moderate Clicks (N = 50)

| Ranker | exp_nDCG@5 (95% CI) | exp_MRR (95% CI) | ROC-AUC (95% CI) | exp_Hit@1 (95% CI) | Std nDCG@5 | Std MRR | Std Hit@1 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `rules` | 0.5023 [0.3914, 0.6099] | 0.4812 [0.3856, 0.5833] | 0.5861 [0.4820, 0.6869] | 0.3000 [0.1800, 0.4200] | 0.5023 | 0.4812 | 0.3000 |
| `embedding` | 0.3610 [0.2786, 0.4437] | 0.3058 [0.2449, 0.3784] | 0.4680 [0.3859, 0.5494] | 0.0800 [0.0200, 0.1600] | 0.3610 | 0.3058 | 0.0800 |
| `llm` | 0.3913 [0.3125, 0.4678] | 0.3524 [0.2963, 0.4112] | 0.4957 [0.4081, 0.5840] | 0.1297 [0.0850, 0.1757] | 0.3734 | 0.3189 | 0.0600 |
| `random` | 0.4398 [0.3523, 0.5322] | 0.3752 [0.3032, 0.4622] | 0.5280 [0.4335, 0.6203] | 0.1400 [0.0600, 0.2405] | 0.4398 | 0.3752 | 0.1400 |

## 2. Paired Comparisons (Wilcoxon Signed-Rank + Holm-Bonferroni)

### Subset: `all`

| Metric | Pair | N | Delta (A - B) | p_raw | p_holm | Sig (p_holm < 0.05) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `exp_ndcg5` | `rules` vs `embedding` | 250 | +0.0439 | 0.1771 | 0.8854 | no |
| `exp_ndcg5` | `rules` vs `llm` | 250 | +0.0482 | 0.0407 | 0.2444 | no |
| `exp_ndcg5` | `rules` vs `random` | 250 | +0.0194 | 0.6842 | 1.0000 | no |
| `exp_ndcg5` | `embedding` vs `llm` | 250 | +0.0043 | 0.9619 | 1.0000 | no |
| `exp_ndcg5` | `embedding` vs `random` | 250 | -0.0245 | 0.3825 | 1.0000 | no |
| `exp_ndcg5` | `llm` vs `random` | 250 | -0.0287 | 0.4012 | 1.0000 | no |
| `exp_mrr` | `rules` vs `embedding` | 250 | +0.0509 | 0.1886 | 0.9429 | no |
| `exp_mrr` | `rules` vs `llm` | 250 | +0.0551 | 0.1398 | 0.8390 | no |
| `exp_mrr` | `rules` vs `random` | 250 | +0.0406 | 0.3512 | 1.0000 | no |
| `exp_mrr` | `embedding` vs `llm` | 250 | +0.0042 | 0.2711 | 1.0000 | no |
| `exp_mrr` | `embedding` vs `random` | 250 | -0.0103 | 0.6006 | 1.0000 | no |
| `exp_mrr` | `llm` vs `random` | 250 | -0.0145 | 0.7042 | 1.0000 | no |
| `auc` | `rules` vs `embedding` | 250 | +0.0214 | 0.4410 | 1.0000 | no |
| `auc` | `rules` vs `llm` | 250 | +0.0394 | 0.1083 | 0.6499 | no |
| `auc` | `rules` vs `random` | 250 | +0.0051 | 0.8827 | 1.0000 | no |
| `auc` | `embedding` vs `llm` | 250 | +0.0180 | 0.7403 | 1.0000 | no |
| `auc` | `embedding` vs `random` | 250 | -0.0163 | 0.5820 | 1.0000 | no |
| `auc` | `llm` vs `random` | 250 | -0.0343 | 0.2462 | 1.0000 | no |

### Subset: `deep_read`

| Metric | Pair | N | Delta (A - B) | p_raw | p_holm | Sig (p_holm < 0.05) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `exp_ndcg5` | `rules` vs `embedding` | 100 | +0.0152 | 0.6938 | 1.0000 | no |
| `exp_ndcg5` | `rules` vs `llm` | 100 | -0.0177 | 0.4004 | 1.0000 | no |
| `exp_ndcg5` | `rules` vs `random` | 100 | +0.0047 | 0.8844 | 1.0000 | no |
| `exp_ndcg5` | `embedding` vs `llm` | 100 | -0.0329 | 0.3421 | 1.0000 | no |
| `exp_ndcg5` | `embedding` vs `random` | 100 | -0.0104 | 0.9440 | 1.0000 | no |
| `exp_ndcg5` | `llm` vs `random` | 100 | +0.0224 | 0.3276 | 1.0000 | no |
| `exp_mrr` | `rules` vs `embedding` | 100 | +0.0225 | 0.8488 | 1.0000 | no |
| `exp_mrr` | `rules` vs `llm` | 100 | -0.0046 | 0.3253 | 1.0000 | no |
| `exp_mrr` | `rules` vs `random` | 100 | +0.0185 | 0.9828 | 1.0000 | no |
| `exp_mrr` | `embedding` vs `llm` | 100 | -0.0271 | 0.0626 | 0.3753 | no |
| `exp_mrr` | `embedding` vs `random` | 100 | -0.0040 | 0.8526 | 1.0000 | no |
| `exp_mrr` | `llm` vs `random` | 100 | +0.0230 | 0.1271 | 0.6356 | no |
| `auc` | `rules` vs `embedding` | 100 | +0.0073 | 0.8299 | 1.0000 | no |
| `auc` | `rules` vs `llm` | 100 | -0.0310 | 0.4948 | 1.0000 | no |
| `auc` | `rules` vs `random` | 100 | -0.0061 | 0.8989 | 1.0000 | no |
| `auc` | `embedding` vs `llm` | 100 | -0.0383 | 0.2534 | 1.0000 | no |
| `auc` | `embedding` vs `random` | 100 | -0.0134 | 0.7824 | 1.0000 | no |
| `auc` | `llm` vs `random` | 100 | +0.0250 | 0.4739 | 1.0000 | no |

### Subset: `quick_bounce`

| Metric | Pair | N | Delta (A - B) | p_raw | p_holm | Sig (p_holm < 0.05) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `exp_ndcg5` | `rules` vs `embedding` | 100 | +0.0239 | 0.7082 | 1.0000 | no |
| `exp_ndcg5` | `rules` vs `llm` | 100 | +0.0826 | 0.0297 | 0.1781 | no |
| `exp_ndcg5` | `rules` vs `random` | 100 | +0.0125 | 0.8579 | 1.0000 | no |
| `exp_ndcg5` | `embedding` vs `llm` | 100 | +0.0587 | 0.1696 | 0.6784 | no |
| `exp_ndcg5` | `embedding` vs `random` | 100 | -0.0114 | 0.6656 | 1.0000 | no |
| `exp_ndcg5` | `llm` vs `random` | 100 | -0.0701 | 0.0730 | 0.3648 | no |
| `exp_mrr` | `rules` vs `embedding` | 100 | +0.0170 | 0.9511 | 1.0000 | no |
| `exp_mrr` | `rules` vs `llm` | 100 | +0.0778 | 0.1295 | 0.7771 | no |
| `exp_mrr` | `rules` vs `random` | 100 | +0.0300 | 0.7792 | 1.0000 | no |
| `exp_mrr` | `embedding` vs `llm` | 100 | +0.0609 | 0.2451 | 1.0000 | no |
| `exp_mrr` | `embedding` vs `random` | 100 | +0.0130 | 0.8076 | 1.0000 | no |
| `exp_mrr` | `llm` vs `random` | 100 | -0.0478 | 0.2967 | 1.0000 | no |
| `auc` | `rules` vs `embedding` | 100 | -0.0128 | 0.7484 | 1.0000 | no |
| `auc` | `rules` vs `llm` | 100 | +0.0843 | 0.0350 | 0.1924 | no |
| `auc` | `rules` vs `random` | 100 | -0.0102 | 0.8571 | 1.0000 | no |
| `auc` | `embedding` vs `llm` | 100 | +0.0971 | 0.0399 | 0.1924 | no |
| `auc` | `embedding` vs `random` | 100 | +0.0026 | 0.9853 | 1.0000 | no |
| `auc` | `llm` vs `random` | 100 | -0.0945 | 0.0321 | 0.1924 | no |

## 3. Click vs. Need Divergence (Deep-Read Minus Quick-Bounce Δ)

| Ranker | exp_nDCG@5 Δ (95% CI) | Mann-Whitney p | exp_MRR Δ (95% CI) | Mann-Whitney p | AUC Δ (95% CI) | Mann-Whitney p |
| --- | --- | ---: | --- | ---: | --- | ---: |
| `rules` | -0.0138 [-0.1140, +0.0856] | 0.7403 | -0.0104 [-0.0974, +0.0814] | 0.9430 | -0.0199 [-0.1198, +0.0803] | 0.7023 |
| `embedding` | -0.0051 [-0.0999, +0.0847] | 0.6968 | -0.0159 [-0.0978, +0.0652] | 0.6284 | -0.0400 [-0.1307, +0.0553] | 0.4342 |
| `llm` | +0.0864 [+0.0022, +0.1621] | 0.0346 | +0.0721 [+0.0105, +0.1330] | 0.0331 | +0.0954 [+0.0093, +0.1741] | 0.0285 |
| `random` | -0.0060 [-0.0923, +0.0850] | 0.7450 | +0.0012 [-0.0755, +0.0831] | 0.7228 | -0.0240 [-0.1078, +0.0606] | 0.6190 |

### Clicked-Article Spearman Correlations with Engagement Depth

| Ranker | Score vs Read Time (rho, p, n) | Score vs Scroll (rho, p, n) | -Rank vs Read Time (rho, p, n) | -Rank vs Scroll (rho, p, n) |
| --- | --- | --- | --- | --- |
| `rules` | +0.0352 (p=0.5793, n=250) | +0.0641 (p=0.3125, n=250) | +0.0414 (p=0.5142, n=250) | +0.0454 (p=0.4745, n=250) |
| `embedding` | -0.0259 (p=0.6835, n=250) | +0.0233 (p=0.7138, n=250) | +0.0133 (p=0.8338, n=250) | +0.0552 (p=0.3851, n=250) |
| `llm` | +0.0992 (p=0.1198, n=247) | +0.0634 (p=0.3210, n=247) | +0.0597 (p=0.3473, n=250) | -0.0078 (p=0.9028, n=250) |
| `random` | -0.0367 (p=0.5630, n=250) | -0.0416 (p=0.5126, n=250) | +0.0011 (p=0.9865, n=250) | +0.0119 (p=0.8510, n=250) |

## 4. Ranker Diagnostics & LLM Sensitivity Check

### Distinct Scores & Tie Group Sizes

| Ranker | Distinct Scores (min / med / p75 / max) | Mean Tie Group Size (N / distinct) | Mean Clicked Tie Size |
| --- | --- | ---: | ---: |
| `rules` | 4 / 7.0 / 9.0 / 15 | 1.01 | 1.00 |
| `embedding` | 5 / 7.0 / 10.0 / 15 | 1.00 | 1.00 |
| `llm` | 1 / 3.0 / 3.0 / 4 | 3.15 | 3.72 |
| `random` | 5 / 7.0 / 10.0 / 15 | 1.00 | 1.00 |

### LLM Sensitivity Check (All 250 vs. Clean `parse_failed == False & missing_candidates == 0`)

| Subset | All N | Clean N | All exp_nDCG@5 | Clean exp_nDCG@5 | All exp_MRR | Clean exp_MRR | All AUC | Clean AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 250 | 235 | 0.3977 | 0.3959 | 0.3556 | 0.3533 | 0.4991 | 0.4925 |
| `deep_read` | 100 | 92 | 0.4425 | 0.4413 | 0.3924 | 0.3884 | 0.5477 | 0.5364 |
| `quick_bounce` | 100 | 95 | 0.3561 | 0.3581 | 0.3203 | 0.3215 | 0.4522 | 0.4522 |

### Recency Correlation Check (Within-Impression Spearman vs `published_time`)

| Ranker | Impressions Used | Mean Spearman (Score vs Published Time) |
| --- | ---: | ---: |
| `rules` | 250 | +0.1908 |
| `embedding` | 250 | -0.0290 |
| `llm` | 245 | +0.0164 |
| `random` | 250 | -0.0070 |

## 5. Efficiency & Reliability

| Ranker | N | Mean ms | Median ms | p95 ms | Total TokIn | Total TokOut | Mean Tok/Imp | ParseFail | MissRate | Med Distinct | Speedup vs LLM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rules` | 250 | 0.78 | 0.55 | 2.14 | 0 | 0 | 0.0 | 0.00% | 0.00% | 7.0 | 8037.9x |
| `embedding` | 250 | 332.33 | 201.86 | 803.27 | 0 | 0 | 0.0 | 0.00% | 0.00% | 7.0 | 18.8x |
| `llm` | 250 | 6240.64 | 5234.00 | 9882.78 | 279266 | 55976 | 1341.0 | 6.00% | 2.35% | 3.0 | 1.0x |
| `random` | 250 | 0.13 | 0.08 | 0.55 | 0 | 0 | 0.0 | 0.00% | 0.00% | 7.0 | 47580.3x |

## Key Empirical Findings

- **All-Clicks Ranking Accuracy:** `rules` achieved the highest tie-aware scores on `all` (`N = 250`): `exp_nDCG@5 = 0.4459`, `exp_MRR = 0.4106`, `AUC = 0.5385`, compared with `embedding` (`0.4020` / `0.3598` / `0.5171`), `llm` (`0.3977` / `0.3556` / `0.4991`), and `random` (`0.4265` / `0.3701` / `0.5334`).
- **Paired Significance (`all`, `exp_nDCG@5`):** No pairwise difference reached `p_holm < 0.05`.
- **Deep-Read Paired Differences (`exp_nDCG@5`):** No pairwise difference reached `p_holm < 0.05`.
- **Deep-Read vs. Quick-Bounce Divergence:** `rules` `exp_MRR Δ = -0.0104` (`p = 0.9430`); `embedding` `exp_MRR Δ = -0.0159` (`p = 0.6284`); `llm` `exp_MRR Δ = +0.0721` (`p = 0.0331`); `random` `exp_MRR Δ = +0.0012` (`p = 0.7228`).
- **LLM Calibration & Ties vs. Latency:** `qwen3:4b` produced a median of `3.0` distinct integer scores per impression (mean clicked tie size `3.72`) with `6.00%` parse-failure rate; excluding incomplete LLM runs (`N = 235` vs `250`) shifted `all` `exp_nDCG@5` from `0.3977` to `0.3959`. `rules` ran in `0.78 ms/impression` (`8037.9x` faster than `llm` at `6240.64 ms/impression`).

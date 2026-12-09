(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const read = id => JSON.parse($(id).textContent);
  const data = read("data");
  const benchmark = read("benchmark-data");
  const {summary, manifest, configs, cases} = benchmark;
  const rankers = ["rules", "embedding", "llm", "random"];
  const labels = {rules: "Rules", embedding: "Embedding", llm: "Local LLM", random: "Random"};
  const studioLabels = {...labels, llm: "LLM judge"};
  const groups = {all: "All sampled clicks", deep_read: "Deep reads", quick_bounce: "Quick bounces", moderate: "Moderate clicks"};
  const metrics = {
    exp_ndcg5: ["Tie-aware nDCG@5", "Rewards placing the clicked article higher in the first five positions."],
    exp_mrr: ["Tie-aware MRR", "Averages the reciprocal position of the clicked article."],
    auc: ["ROC-AUC", "Measures how often the click scores above another candidate, with half credit for ties."],
    exp_hit1: ["Tie-aware Hit@1", "Measures the expected share of clicks placed first."],
  };
  const names = {overview: "Overview", studio: "Ranking Studio", benchmark: "Benchmark", cases: "Case Explorer", methods: "Methodology", questions: "Jury Questions"};
  const esc = value => String(value ?? "").replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
  const num = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : "Unavailable";
  const int = value => Number.isFinite(value) ? value.toLocaleString("en-US") : "Unavailable";
  const pct = value => Number.isFinite(value) ? `${num(value * 100, 2)}%` : "Unavailable";
  const signed = value => (value > 0 ? "+" : "") + num(value);
  const ci = (row, format = num) => `[${format(row.ci_low)}, ${format(row.ci_high)}]`;
  const model = esc(configs.llm[0]);
  const subset = (group, ranker, metric = "exp_ndcg5") => summary.subset_tables[group][ranker][metric];
  const deep = subset("deep_read", "llm");
  const bounce = subset("quick_bounce", "llm");
  const gap = summary.deep_vs_bounce_divergence.llm;
  const rules = subset("all", "rules");
  const efficiency = summary.efficiency_table;
  const sensitivity = summary.llm_sensitivity_check.all;
  const profiles = data.profiles;
  const articles = data.articles;
  const displayProfile = profile => profile.label.replace(/^\([a-z]+\)\s*/i, "");
  const table = (caption, columns, rows) => `
    <div class="table-wrap" role="region" aria-label="${esc(caption)}" tabindex="0"><table>
      <caption>${esc(caption)}</caption><thead><tr>${columns.map(cell => `<th scope="col">${esc(cell)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(([name, ...cells]) => `<tr><th scope="row">${esc(name)}</th>${cells.map(cell => `<td>${esc(cell)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>`;

  function options(select, entries) {
    select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
  }

  function barChart(rows, caption, max = 1) {
    return `<figure class="bars" aria-label="${esc(caption)}">
      ${rows.map(([label, value]) => `<div class="bar-row"><span>${esc(label)}</span>
        <span class="bar-track" aria-hidden="true"><span class="bar-fill" style="--value:${Number.isFinite(value) ? 100 * value / max : 0}%"></span></span>
        <strong>${num(value)}</strong></div>`).join("")}
      <div class="bar-axis" aria-hidden="true"><span>0</span><span>${max / 2}</span><span>${max}</span></div>
      <figcaption>${esc(caption)}</figcaption></figure>`;
  }

  function setMenu(open) {
    $("rail").classList.toggle("open", open);
    $("menu").setAttribute("aria-expanded", String(open));
  }

  function navigate(focus) {
    const hash = location.hash.slice(1);
    const view = Object.hasOwn(names, hash) ? hash : "overview";
    const title = view === "cases" && !cases.length ? "Reading the results" : names[view];
    for (const page of Object.keys(names)) $(`view-${page}`).hidden = page !== view;
    for (const link of document.querySelectorAll("#rail nav a")) {
      if (link.hash === `#${view}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    $("section-name").textContent = title;
    document.title = `${title} | InsightForge`;
    setMenu(false);
    if (focus) {
      window.scrollTo(0, 0);
      $(`title-${view}`).focus({preventScroll: true});
    }
  }

  $("menu").addEventListener("click", () => setMenu(!$("rail").classList.contains("open")));
  $("rail").addEventListener("click", event => {
    if (event.target.closest("a")?.hash === location.hash) navigate(true);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && $("rail").classList.contains("open")) {
      setMenu(false);
      $("menu").focus();
    }
  });
  document.querySelector(".skip").addEventListener("click", event => {
    event.preventDefault();
    $("main").focus();
  });
  window.addEventListener("hashchange", () => navigate(true));

  $("overview-model").textContent = configs.llm[0];
  $("overview-chart").innerHTML = barChart(
    [["Deep reads", deep.mean], ["Quick bounces", bounce.mean]], "Expected nDCG@5 · zero-based scale", 0.5,
  ) + `<details><summary>Exact values and intervals</summary>${table("Expected nDCG@5", ["Engagement", "Mean", "95% CI"], [
    ["Deep reads", num(deep.mean), ci(deep)], ["Quick bounces", num(bounce.mean), ci(bounce)],
  ])}</details>`;
  const industryCount = new Set(Object.values(articles).map(article => article.industry)).size;
  $("english-summary").textContent = `${data.article_count} RSS articles across ${industryCount} industries. Change the preset reader profile and compare rankings with cached English LLM scores where available.`;
  $("danish-summary").textContent = `EB-NeRD demo validation data. Four rankers scored ${manifest.unique_users} users’ candidate sets, with one sampled impression per user.`;

  const studioRankers = rankers.slice(0, 3);
  options($("profiles"), profiles.map((profile, index) => [index, displayProfile(profile)]));
  const complete = profiles.findIndex(profile => profile.total_articles > 0 && profile.llm_coverage === profile.total_articles);
  $("profiles").value = String(Math.max(complete, 0));
  let selection;

  function inspectArticle(profile) {
    const article = articles[selection];
    for (const button of $("rankings").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.article === selection));
    }
    if (!article) {
      $("inspection").textContent = "Select an article to see its positions.";
      return;
    }
    const positions = studioRankers.map(ranker => {
      const item = profile.rankings[ranker].find(row => row.article_id === selection);
      const position = ranker === "llm" && item?.score == null
        ? "No cached score"
        : item?.rank <= 10 ? `#${item.rank}` : "Outside displayed top 10";
      return `<li><strong>${studioLabels[ranker]}</strong> ${position}</li>`;
    }).join("");
    $("inspection").innerHTML = `<strong>${esc(article.title)}</strong>
      <ul class="positions">${positions}</ul>
      ${article.summary ? `<details class="article-detail"><summary>Article summary</summary><p>${esc(article.summary)}</p></details>` : ""}`;
  }

  function renderStudio() {
    const profile = profiles[Number($("profiles").value)];
    if (!profile) return;
    const llm = profile.ranker_stats.llm;
    $("profile-details").innerHTML = `<p><strong>Interests</strong> ${esc(profile.interests.join(", "))}</p>
      <p><strong>Need</strong> “${esc(profile.need_text)}”</p>`;
    $("rankings").innerHTML = studioRankers.map(ranker => {
      const stats = profile.ranker_stats[ranker];
      const description = ranker === "llm"
        ? `Cached · ${profile.llm_coverage} of ${profile.total_articles} scored<br>${esc(llm.model_name)} · ${esc(llm.prompt_version)}`
        : esc(stats.model_name || "");
      const items = profile.rankings[ranker].slice(0, 10).filter(item => item.score != null);
      return `<section class="panel rank-column"><div class="rank-heading"><h2>${studioLabels[ranker]}</h2>
        <p class="meta">${description}</p></div>
        <ol class="rank-list">${items.map(item => {
          const article = articles[item.article_id];
          const score = ranker === "llm" ? `${num(item.score, 0)}/100` : num(item.score);
          return `<li><button class="rank-item" type="button" data-article="${esc(item.article_id)}" aria-pressed="false">
            <span class="rank-number">#${item.rank}</span><span><span class="article-title">${esc(article.title)}</span>
            <span class="source">${esc(article.source || "Source unavailable")} · ${score}</span></span></button></li>`;
        }).join("")}</ol>${items.length ? "" : '<p class="meta empty">No cached scores for this preset.</p>'}</section>`;
    }).join("");
    selection = profile.rankings.rules[0]?.article_id;
    inspectArticle(profile);
    const agreement = profile.agreement;
    const rho = agreement.spearman_llm_vs_embedding;
    $("agreement").innerHTML = table("Top-10 Jaccard overlap", ["Ranker", ...studioRankers.map(key => studioLabels[key])],
      studioRankers.map(key => [studioLabels[key], ...studioRankers.map(other => num(agreement.jaccard_top10[key]?.[other]))]),
    ) + `<p class="meta"><strong>LLM vs embedding Spearman ρ</strong> ${num(rho.rho)}${rho.rho == null ? "" : ` · ${rho.n} paired scores · p=${esc(rho.pvalue.toExponential(2))}`}</p>`;
    $("fusion").innerHTML = table("Top 20 fused positions", ["Article", "Position", "Fusion score", "Rules", "Embedding", "Cached LLM"],
      profile.combined.items.slice(0, 20).map(item => [
        articles[item.article_id].title, item.rank, num(item.score, 5), item.ranks.rules ?? "Unavailable",
        item.ranks.embedding ?? "Unavailable", item.ranks.llm ?? "No cached score",
      ]),
    );
  }

  $("profiles").addEventListener("change", renderStudio);
  $("rankings").addEventListener("click", event => {
    const button = event.target.closest("button[data-article]");
    if (!button) return;
    selection = button.dataset.article;
    inspectArticle(profiles[Number($("profiles").value)]);
  });
  renderStudio();

  options($("benchmark-group"), Object.entries(groups));
  options($("case-group"), Object.entries(groups));

  function renderBenchmark() {
    const group = $("benchmark-group").value;
    const metric = $("metric").value;
    const [label, explanation] = metrics[metric];
    const rows = rankers.map(key => [labels[key], subset(group, key, metric)]);
    $("metric-note").textContent = `${groups[group]} · ${rows[0][1].n} impressions · ${explanation}`;
    $("benchmark-results").innerHTML = barChart(rows.map(([name, row]) => [name, row.mean]), `${label} · unitless, 0–1`)
      + table("Exact values and 95% bootstrap intervals", ["Ranker", "Mean", "95% CI", "n"],
        rows.map(([name, row]) => [name, num(row.mean), ci(row), row.n]));
  }

  $("benchmark-group").addEventListener("change", renderBenchmark);
  $("metric").addEventListener("change", renderBenchmark);
  renderBenchmark();

  const paired = summary.paired_significant
    ? "The paired analysis reports at least one Holm-adjusted result below 0.05."
    : "No paired head-to-head comparison survived Holm correction in the reported all, deep-read, and quick-bounce subsets.";
  const gapFinding = `${model} scored ${num(deep.mean)} for deep reads and ${num(bounce.mean)} for quick bounces. The within-ranker gap was ${signed(gap.delta)} (95% bootstrap CI ${ci(gap, signed)}, unadjusted Mann–Whitney p=${num(gap.p_mannwhitney)}).`;
  const gapLimit = "Establishing that this gap differs between rankers would require a direct comparison of their gaps.";
  const tieText = `The local LLM returned a median of ${num(efficiency.llm.median_distinct_scores, 0)} distinct scores per impression. Equal scores permit multiple orders, so expected metrics average the clicked article’s contribution across its tied positions.`;
  const sensitivityText = `Flagged batches accounted for ${pct(efficiency.llm.parse_failure_rate)} of runs and ${pct(efficiency.llm.missing_candidate_rate)} of candidate scores were missing. Overall tie-aware nDCG@5 moved from ${num(sensitivity.all_exp_ndcg5)} (${sensitivity.all_n} impressions) to ${num(sensitivity.clean_exp_ndcg5)} (${sensitivity.clean_n}) after requiring complete, unflagged batches.`;
  $("benchmark-details").innerHTML = `
    <section class="panel spaced finding"><h2>Deep reads minus quick bounces</h2><p>${gapFinding}</p><p>${gapLimit} ${paired}</p>
    ${table("Difference in expected nDCG@5", ["Ranker", "Deep − bounce", "95% CI", "Unadjusted p"], rankers.map(key => {
      const row = summary.deep_vs_bounce_divergence[key];
      return [labels[key], signed(row.delta), ci(row, signed), num(row.p_mannwhitney)];
    }))}</section>
    <section class="panel spaced"><h2>Quality, latency, and reliability</h2>
      <p>Latency reflects the recorded benchmark hardware and setup, in milliseconds per impression. Monetary cost is unavailable.</p>
      ${table("All sampled clicks", ["Ranker", "Expected nDCG@5", "Mean ms", "p95 ms", "Flagged runs", "Missing scores", "Median distinct scores"],
        rankers.map(key => {
          const row = efficiency[key];
          return [labels[key], num(subset("all", key).mean), num(row.mean_ms, 2), num(row.p95_ms, 2),
            pct(row.parse_failure_rate), pct(row.missing_candidate_rate), num(row.median_distinct_scores, 0)];
        }))}
      <h3 class="spaced">Clean-subset sensitivity</h3><p>${sensitivityText}</p>
      ${table("Local LLM sensitivity by engagement", ["Engagement", "All n", "Clean n", "All nDCG@5", "Clean nDCG@5", "All MRR", "Clean MRR", "All ROC-AUC", "Clean ROC-AUC"],
        Object.entries(summary.llm_sensitivity_check).map(([group, row]) => [groups[group], row.all_n,
          row.clean_n, num(row.all_exp_ndcg5), num(row.clean_exp_ndcg5), num(row.all_exp_mrr), num(row.clean_exp_mrr), num(row.all_auc), num(row.clean_auc)]))}
      <h3 class="spaced">Why ties matter</h3><p>${tieText}</p></section>`;

  const figures = [
    ["Quality by engagement", "Expected nDCG@5 with 95% bootstrap intervals. Values are also available in the ranking quality table."],
    ["Deep-minus-bounce gap", "Differences in expected nDCG@5 with bootstrap intervals. See the gap table for exact values."],
    ["Latency versus quality", "Mean milliseconds per impression on a logarithmic axis, against overall expected nDCG@5. See the quality and latency table."],
  ];
  const dialog = $("figure-dialog");
  $("figures").innerHTML = figures.map(([name, caption], index) => `<figure class="panel">
    <img src="${benchmark.figures[index]}" alt="${esc(name)}" loading="lazy" decoding="async">
    <figcaption><strong>${esc(name)}</strong><br>${esc(caption)}</figcaption>
    <button type="button" data-figure="${index}" aria-label="Enlarge ${esc(name)}">Enlarge figure</button></figure>`).join("");
  $("figures").addEventListener("click", event => {
    const button = event.target.closest("button[data-figure]");
    if (!button) return;
    const index = Number(button.dataset.figure);
    const [name, caption] = figures[index];
    $("figure-title").textContent = name;
    $("figure-image").alt = name;
    $("figure-image").src = benchmark.figures[index];
    $("figure-caption").textContent = caption;
    dialog.showModal();
  });
  dialog.querySelector("form").addEventListener("submit", event => {
    event.preventDefault();
    dialog.close();
  });

  function renderCase() {
    const example = cases.find(row => row.id === $("case-select").value);
    if (!example) return;
    $("case-results").innerHTML = `<div class="case-facts"><strong>${esc(example.id)} · ${esc(groups[example.group])}</strong>
      <br>${example.candidateCount} candidates · observed click ${esc(example.clicked)} · ${num(example.readSeconds, 1)} s reading · ${num(example.scrollPercent, 1)}% scroll</div>
      ${table(`Observed click · ${example.clicked}`, ["Ranker", "Position", "Raw score"], rankers.map(key => {
        const row = example.rankings[key];
        const [first, last] = row.position;
        return [labels[key], first === last ? `Position ${first}` : `Tied for positions ${first}–${last}`,
          row.score == null ? "Missing" : num(row.score, key === "llm" ? 0 : 4)];
      }))}`;
  }

  function populateCases() {
    const group = $("case-group").value;
    options($("case-select"), cases.filter(row => group === "all" || row.group === group)
      .map(row => [row.id, row.id]));
    renderCase();
  }

  $("case-group").addEventListener("change", populateCases);
  $("case-select").addEventListener("change", renderCase);
  populateCases();

  const funnel = manifest.drop_counts.validation;
  const counts = manifest.bucket_counts;
  const thresholds = manifest.thresholds;
  const engagement = `${counts.deep_read} deep reads (at least ${thresholds.deep_read.next_read_time_gte} seconds and at least ${thresholds.deep_read.next_scroll_percentage_gte}% scroll), ${counts.quick_bounce} quick bounces (under ${thresholds.quick_bounce.next_read_time_lt} seconds), and ${counts.moderate} other eligible clicks.`;
  const englishModels = profiles[0].ranker_stats;
  const prompts = [...new Set(profiles.filter(profile => profile.llm_coverage > 0).map(profile => profile.llm_prompt_version_used))].join(", ");
  $("methods").innerHTML = `
    <div class="method-grid">
      <section class="panel"><h2>English RSS prototype</h2><ol class="flow">
        <li>Collect live industry RSS articles.</li><li>Record provenance, verify, and filter.</li>
        <li>Normalize, deduplicate, and balance the frozen pool.</li><li>Rank using preset interests and a stated need.</li>
        <li>Compare the rankings with available cached LLM scores.</li></ol></section>
      <section class="panel"><h2>Danish EB-NeRD benchmark</h2><ol class="flow">
        <li>Read validation impressions and available prior article histories.</li>
        <li>Filter for usable candidate sets, one click, and engagement data.</li>
        <li>Keep one eligible impression per user.</li>
        <li>Sample engagement strata with seed ${manifest.seed}.</li>
        <li>Score each impression with four rankers.</li>
        <li>Evaluate the clicked item with tie-aware metrics.</li></ol></section>
    </div>
    <section class="panel spaced"><h2>Sampling funnel</h2><p>${engagement} The categories describe subsequent engagement.</p>
      ${table("Validation impressions", ["Step", "Count"], [
        ["Raw validation impressions", int(funnel.raw_impressions)],
        ["Eligible after filtering", int(funnel.eligible_impressions)],
        ["Eligible users after deduplication", int(funnel.unique_user_eligible)],
        ["Sampled impressions", int(manifest.total_impressions)],
      ])}
      <p class="meta spaced">Eligibility required 5–15 candidates, candidate article records, exactly one click, and finite reading and scroll values.</p>
    </section>
    <section class="panel spaced"><h2>Models and configurations</h2>
      ${table("Prototype and benchmark rankers", ["Method", "English prototype", "Danish benchmark"], [
        ["Rules", `${englishModels.rules.model_name}: BM25, industry match, and recency`, `${configs.rules[0]}: BM25, category affinity, and recency`],
        ["Embedding", `${englishModels.embedding.model_name}: cosine similarity to the profile`, `${configs.embedding[0]}: cosine similarity using reading history`],
        ["LLM judge", `${englishModels.llm.provider} ${englishModels.llm.model_name}; cached judgments (${prompts || "no cached prompt available"})`, `Local Ollama ${configs.llm[0]}; batched judgments (${configs.llm[1]})`],
        ["Random", "Outside the displayed preset comparison", `${configs.random[0]}: seeded random ordering per impression`],
      ])}
      <p class="meta spaced">Rules combine text and metadata signals. Embeddings match meaning using vectors. The LLM assigns relevance scores from supplied context. The random ranker supplies a baseline.</p>
    </section>
    <section class="panel spaced"><h2>Reproduce the stages</h2>
      <p>Benchmark revision <strong>${esc(benchmark.revision)}</strong>. This export uses its existing artifacts. Intervals use ${int(summary.bootstrap_resamples)} bootstrap resamples.</p>
      <ul>
        <li>English pool and export <code>backend/scripts/build_pool.py</code> and <code>backend/scripts/export_demo_data.py</code>.</li>
        <li>Danish sample <code>backend/scripts/prepare_ebnerd.py --split validation --size ${manifest.total_impressions} --seed ${manifest.seed}</code>.</li>
        <li>Benchmark and analysis <code>backend/scripts/run_ebnerd_eval.py</code> and <code>backend/scripts/analyze_ebnerd.py</code>.</li>
      </ul>
    </section>`;

  const questions = [
    ["What did you build, and which part can I operate?", "InsightForge is a personalized news-ranking prototype and an offline benchmark. In Ranking Studio, choose a reader preset and inspect how three methods rank the same English article pool.", "studio"],
    ["What makes the English rankings personalized?", "Each preset supplies industry interests and a stated information need. The rankers use those inputs to score the same article pool. Change the preset to see how the result changes.", "studio"],
    ["Why use Danish EB-NeRD alongside an English RSS prototype?", "EB-NeRD provides observed candidate sets, clicks, and subsequent engagement for offline evaluation. The English RSS pool shows how explicit interests and needs can drive a prototype. The datasets and model configurations differ.", "methods"],
    ["What was the unit of evaluation, and how was the sample chosen?", `One single-click impression per user. After eligibility filtering and user deduplication, we sampled ${manifest.total_impressions} validation impressions across engagement strata using seed ${manifest.seed}.`, "methods"],
    ["What counts as a deep read or a quick bounce?", engagement, "methods"],
    ["What does a higher ranking metric mean here?", "The observed clicked article tends to appear higher. nDCG@5 rewards positions near the top five, MRR uses reciprocal position, Hit@1 rewards first place, and ROC-AUC compares the click’s score with other candidates.", "benchmark"],
    ["Why use tie-aware evaluation?", tieText, "cases"],
    ["Which method ranked highest overall, and how fast was it?", `Rules had the highest observed overall tie-aware nDCG@5 (${num(rules.mean)}). Its recorded mean latency was ${num(efficiency.rules.mean_ms, 2)} ms per impression on the benchmark setup.`, "benchmark"],
    ["What evidence supports the deep-read versus quick-bounce finding?", `${gapFinding} ${gapLimit}`, "benchmark"],
    ["Did one ranker significantly outperform the others head-to-head?", paired, "benchmark"],
    ["How often did the LLM output fail, and did removing affected cases change the result?", sensitivityText, "benchmark"],
    ["Can time and scrolling establish reader need, satisfaction, or clickbait?", "They describe engagement after the click. Establishing need, satisfaction, or clickbait requires separate evidence. The groups cannot establish that the recommender caused longer reading.", "methods"],
    ["Was a human rating study conducted?", "We did not collect human need ratings. The English rankings are development comparisons. The benchmark uses observed reading behavior from EB-NeRD.", "methods"],
    ["What are the main limits and the most informative next experiment?", "The evaluation uses a deliberately stratified sample of clicked impressions from one dataset. It cannot estimate population CTR. A blinded human relevance study with stated needs and matched candidate sets could test whether the rankers serve those needs.", "methods"],
  ];
  $("questions").innerHTML = questions.map(([question, answer, link]) =>
    `<details class="panel" name="jury"><summary>${esc(question)}</summary><p>${answer}</p><a href="#${link}">Open ${names[link]}</a></details>`,
  ).join("");
  navigate(false);
})();

(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const read = id => JSON.parse($(id).textContent);
  const data = read("data");
  const benchmark = read("benchmark-data");
  const {summary, manifest, configs, cases} = benchmark;
  const rankers = ["rules", "embedding", "llm", "random"];
  const labels = {rules: "Rules", embedding: "Embedding", llm: "Local LLM", random: "Random"};
  const studioLabels = {...labels, llm: "English LLM judge"};
  const groups = {all: "All sampled clicks", deep_read: "Deep reads", quick_bounce: "Quick bounces", moderate: "Moderate clicks"};
  const metrics = {
    exp_ndcg5: ["Top-five ranking quality (nDCG@5)", "Rewards placing the clicked article higher in the first five positions."],
    exp_mrr: ["Mean reciprocal rank (MRR)", "Averages the reciprocal position of the clicked article."],
    auc: ["Pairwise score ordering (ROC-AUC)", "Measures how often the click scores above another candidate, with half credit for ties."],
    exp_hit1: ["First-place hit rate (Hit@1)", "Measures the expected share of clicks placed first."],
  };
  const names = {project: "Project", prototype: "Try the prototype", findings: "Research findings", reference: "Technical reference"};
  const legacy = {overview: "project", studio: "prototype", benchmark: "findings/highest", cases: "findings/test", methods: "reference/architecture", questions: "reference/statistics"};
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
    $("site-nav").classList.toggle("open", open);
    $("menu").setAttribute("aria-expanded", String(open));
  }
  function navigate(focus) {
    const hash = location.hash.slice(1);
    const requested = hash.split("/")[0];
    const view = Object.hasOwn(names, requested) ? requested : (legacy[requested]?.split("/")[0] ?? "project");
    const section = $(legacy[hash] || hash);
    for (const page of Object.keys(names)) $(`view-${page}`).hidden = page !== view;
    for (const link of $("site-nav").querySelectorAll("a")) {
      if (link.hash === `#${view}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    document.title = `${names[view]} | InsightForge`;
    setMenu(false);
    if (section) {
      if (focus) section.querySelector("h2")?.focus({preventScroll: true});
      section.scrollIntoView();
    } else if (focus) {
      window.scrollTo(0, 0);
      $(`title-${view}`).focus({preventScroll: true});
    }
  }
  $("menu").addEventListener("click", () => setMenu(!$("site-nav").classList.contains("open")));
  document.querySelector(".site-header").addEventListener("click", event => {
    if (event.target.closest("a")?.hash === location.hash) navigate(true);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && $("site-nav").classList.contains("open")) {
      setMenu(false);
      $("menu").focus();
    }
  });
  document.querySelector(".skip").addEventListener("click", event => {
    event.preventDefault();
    $("main").focus();
  });
  window.addEventListener("hashchange", () => navigate(true));

  const industryCount = new Set(Object.values(articles).map(article => article.industry)).size;
  $("english-summary").textContent = `The English RSS prototype ranks ${data.article_count} articles across ${industryCount} industries. Change the reader’s interests and information need to see how the same pool produces a different feed.`;
  $("danish-summary").textContent = `The Danish EB-NeRD validation benchmark uses ${manifest.total_impressions} sampled impressions from ${manifest.unique_users} users. The data records the choices readers were shown, what they clicked, and how long and how far they read.`;
  $("pool-note").textContent = `English RSS · ${data.article_count} articles across ${industryCount} industries · Preset comparison`;
  const preview = profiles.find(profile => profile.total_articles > 0 && profile.llm_coverage === profile.total_articles) ?? profiles[0];
  if (preview) {
    $("project-preview").innerHTML = `<p class="eyebrow">From the English prototype</p><h2>${esc(displayProfile(preview))}</h2>
      <p>${esc(preview.need_text)}</p><p class="meta">Top headlines from Rules</p>
      <ol class="preview-list">${preview.rankings.rules.slice(0, 3).map(item => `<li>
        <strong>${esc(articles[item.article_id].title)}</strong><span class="source">${esc(articles[item.article_id].source)}</span></li>`).join("")}</ol>`;
  }

  const studioRankers = rankers.slice(0, 3);
  const methodSelects = [$("method-left"), $("method-right")];
  const methodOptions = studioRankers.map(key => [key, studioLabels[key]]);
  for (const select of methodSelects) options(select, methodOptions);
  const methods = {rules: "Matches terms and industries and gives recent articles a boost.",
    embedding: "Compares the meaning of the reader profile and article text.",
    llm: "Uses previously saved relevance judgments for this profile."};
  options($("profiles"), profiles.map((profile, index) => [index, displayProfile(profile)]));
  $("profiles").value = String(Math.max(profiles.indexOf(preview), 0));
  const activeProfile = () => profiles[Number($("profiles").value)];
  methodSelects[0].value = "rules";
  methodSelects[1].value = activeProfile()?.llm_coverage ? "llm" : "embedding";
  let selectedMethods = methodSelects.map(select => select.value);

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
        : item?.rank != null ? `#${item.rank}` : "Outside displayed top 10";
      return `<li><strong>${studioLabels[ranker]}</strong> ${position}</li>`;
    }).join("");
    $("inspection").innerHTML = `<strong>${esc(article.title)}</strong>
      <ul class="positions">${positions}</ul>
      ${article.summary ? `<details class="article-detail"><summary>Article summary</summary><p>${esc(article.summary)}</p></details>` : ""}`;
  }

  function renderStudio() {
    const profile = activeProfile();
    if (!profile) return;
    const llm = profile.ranker_stats.llm;
    $("profile-details").innerHTML = `<p><strong>Interests</strong> ${esc(profile.interests.join(", "))}</p>
      <p><strong>Need</strong> “${esc(profile.need_text)}”</p>`;
    const ranks = selectedMethods;
    $("rankings").innerHTML = ranks.map(ranker => {
      const description = ranker === "llm"
        ? `Cached · ${profile.llm_coverage} of ${profile.total_articles} scored<br>${esc(llm.model_name)} · ${esc(llm.prompt_version)}`
        : "Computed from the English article pool";
      const items = profile.rankings[ranker].slice(0, 10).filter(item => item.score != null);
      return `<section class="panel rank-column"><div class="rank-heading"><h2>${studioLabels[ranker]}</h2>
        <p>${methods[ranker]}</p><p class="meta">${description}</p></div>
        <ol class="rank-list">${items.map(item => {
          const article = articles[item.article_id];
          return `<li><button class="rank-item" type="button" data-article="${esc(item.article_id)}" aria-pressed="false">
            <span class="rank-number">#${item.rank}</span><span><span class="article-title">${esc(article.title)}</span>
            <span class="source">${esc(article.source || "Source unavailable")}</span></span></button></li>`;
        }).join("")}${items.length ? "" : '<li class="meta empty">No cached scores for this preset.</li>'}</ol></section>`;
    }).join("");
    if (!profile.rankings.rules.some(item => item.article_id === selection)) selection = profile.rankings.rules[0]?.article_id;
    inspectArticle(profile);
    const agreement = profile.agreement;
    const rho = agreement.spearman_llm_vs_embedding;
    const [left, right] = ranks.map(key => new Set(profile.rankings[key].filter(row => row.score != null).slice(0, 10).map(row => row.article_id)));
    const overlap = [...left].filter(id => right.has(id)).length;
    const shared = left.size && right.size
      ? `${overlap} shared ${overlap === 1 ? "article" : "articles"} across lists of ${left.size} and ${right.size}`
      : "Overlap unavailable because one list has no scored articles";
    $("agreement").innerHTML = `<p class="callout"><strong>${studioLabels[ranks[0]]} and ${studioLabels[ranks[1]]}</strong>
      <br>${shared} · Jaccard ${num(agreement.jaccard_top10[ranks[0]]?.[ranks[1]])}</p>
      <details class="disclosure"><summary>Compare all three methods</summary>
      ${table("English preset · top-ten Jaccard overlap", ["Method", ...studioRankers.map(key => studioLabels[key])],
        studioRankers.map(key => [studioLabels[key], ...studioRankers.map(other => num(agreement.jaccard_top10[key]?.[other]))]))}
      <p class="meta">Spearman rank correlation of English LLM and embedding scores: ${num(rho.rho)}${rho.rho == null ? "" : ` across ${rho.n} scored articles`}. Higher positive values mean stronger agreement in score order.</p></details>
      <p class="meta">Source: the selected English preset’s exported rankings. Overlap describes agreement between methods.</p>`;

    $("fusion").innerHTML = table("Top 20 fused positions", ["Article", "Position", "Fusion score", "Rules", "Embedding", "Cached LLM"],
      profile.combined.items.slice(0, 20).map(item => [
        articles[item.article_id].title, item.rank, num(item.score, 5), item.ranks.rules ?? "Unavailable",
        item.ranks.embedding ?? "Unavailable", item.ranks.llm ?? "No cached score",
      ]),
    );
  }

  $("profiles").addEventListener("change", () => {
    selection = undefined;
    renderStudio();
  });
  methodSelects.forEach((select, index) => select.addEventListener("change", () => {
    const other = methodSelects[1 - index];
    if (select.value === other.value) other.value = selectedMethods[index];
    selectedMethods = methodSelects.map(field => field.value);
    renderStudio();
  }));
  $("rankings").addEventListener("click", event => {
    const button = event.target.closest("button[data-article]");
    if (!button) return;
    selection = button.dataset.article;
    inspectArticle(activeProfile());
    $("inspection-title").focus();
  });
  renderStudio();

  options($("benchmark-group"), Object.entries(groups));
  options($("case-group"), Object.entries(groups));

  function renderBenchmark() {
    const group = $("benchmark-group").value;
    const metric = $("metric").value;
    const [label, explanation] = metrics[metric];
    const rows = rankers.map(key => [labels[key], subset(group, key, metric)]);
    const scored = rows.filter(([, row]) => Number.isFinite(row.mean));
    const highest = Math.max(...scored.map(([, row]) => row.mean));
    const leaders = scored.filter(([, row]) => row.mean === highest).map(([name]) => name);
    const finding = leaders.length ? `${leaders.join(" and ")} ${leaders.length === 1 ? "had" : "shared"} the highest observed value for this selection (${num(highest)}).` : "Scores are unavailable for this selection.";
    const context = `Danish EB-NeRD · ${groups[group]} · ${rows[0][1].n} impressions`;
    $("metric-note").textContent = `${context}. ${explanation}`;
    $("benchmark-results").innerHTML = barChart(rows.map(([name, row]) => [name, row.mean]), `${label} · ${context} · unitless, 0–1`)
      + table(`${label} · exact values and 95% bootstrap intervals`, ["Method", "Mean", "95% CI", "n"],
        rows.map(([name, row]) => [name, num(row.mean), ci(row), row.n]))
      + `<p>${finding}</p><p class="meta">Source: EB-NeRD statistical summary · <a href="#reference/statistics">Read the metric and test definitions</a>.</p>`;
  }
  $("benchmark-group").addEventListener("change", renderBenchmark);
  $("metric").addEventListener("change", renderBenchmark);
  renderBenchmark();

  const paired = summary.paired_significant
    ? "At least one reported paired comparison met the Holm-adjusted threshold."
    : "No reported paired head-to-head ranker comparison survived Holm correction.";
  const gapFinding = `For ${model}, expected nDCG@5 was <strong>${num(deep.mean)}</strong> on deep reads and <strong>${num(bounce.mean)}</strong> on quick bounces, a difference of <strong>${signed(gap.delta)}</strong>.`;
  const gapLimit = "A comparison between reading groups within one method cannot establish that its gap differs from another method’s gap. Reading time and scroll depth describe observed engagement. Satisfaction, information need, and clickbait require separate evidence.";
  const tieText = `The local LLM returned a median of ${num(efficiency.llm.median_distinct_scores, 0)} distinct scores per impression. Equal or missing scores can occupy multiple positions, so expected metrics average over the positions in the tie.`;
  const sensitivityText = `Overall expected nDCG@5 moved from <strong>${num(sensitivity.all_exp_ndcg5)}</strong> across ${sensitivity.all_n} impressions to <strong>${num(sensitivity.clean_exp_ndcg5)}</strong> across ${sensitivity.clean_n} complete, unflagged impressions.`;
  const counts = manifest.bucket_counts;
  const thresholds = manifest.thresholds;
  const engagement = `<strong>Deep reads (${counts.deep_read})</strong> lasted at least ${thresholds.deep_read.next_read_time_gte} seconds and reached at least ${thresholds.deep_read.next_scroll_percentage_gte}% scroll. <strong>Quick bounces (${counts.quick_bounce})</strong> lasted under ${thresholds.quick_bounce.next_read_time_lt} seconds. <strong>Moderate clicks (${counts.moderate})</strong> are the remaining eligible clicks.`;
  const ranges = summary.deep_vs_bounce_divergence;
  const findingScale = Math.ceil(Math.max(...rankers.flatMap(key => [Math.abs(ranges[key].ci_low), Math.abs(ranges[key].ci_high)])) * 10) / 10;
  const plot = value => 50 + (value / findingScale) * 50;
  $("ranking-lead").innerHTML = `Rules had the highest observed overall expected nDCG@5, <strong>${num(rules.mean)}</strong> over ${rules.n} impressions. A higher value means the observed clicked article tended to appear nearer the top five.`;
  $("depth-results").innerHTML = `<p>${engagement} Comparing these groups asks whether each method ranked their clicked articles similarly.</p>
    <figure class="gap-chart">
      <figcaption><strong>Do deep-read articles rank higher than quick bounces?</strong><br>
      Danish EB-NeRD · ${counts.deep_read} deep reads and ${counts.quick_bounce} quick bounces. Difference in expected nDCG@5. Positive values favor deep reads, negative values favor quick bounces, and zero means equal group averages. Lines show 95% bootstrap intervals.</figcaption>
      <div aria-hidden="true">${rankers.map(key => {
        const row = ranges[key];
        return `<div class="gap-row"><span>${labels[key]}</span><span class="gap-track">
          <span class="gap-interval" style="--low:${plot(row.ci_low)}%;--width:${plot(row.ci_high) - plot(row.ci_low)}%"></span>
          <span class="gap-dot" style="--point:${plot(row.delta)}%"></span></span><strong>${signed(row.delta)}</strong></div>`;
      }).join("")}<div class="gap-axis"><span>${signed(-findingScale)}</span><strong>0</strong><span>${signed(findingScale)}</span></div></div>
    </figure>
    <p>${gapFinding} Its 95% bootstrap interval for the difference in group means was ${ci(gap, signed)}. The unadjusted Mann–Whitney p-value of ${num(gap.p_mannwhitney)} tests the difference in metric distributions between those two groups within ${model}.</p>
    <div class="callout"><h3>How far does this finding go?</h3><p>${paired} ${gapLimit}</p></div>
    <details class="disclosure"><summary>Read exact gaps and confidence intervals</summary>
      ${table(`Deep minus bounce · ${counts.deep_read} and ${counts.quick_bounce} impressions · expected nDCG@5`, ["Method", "Difference", "95% CI", "Unadjusted p"],
        rankers.map(key => [labels[key], signed(ranges[key].delta), ci(ranges[key], signed), num(ranges[key].p_mannwhitney)]))}
      <p class="meta">The estimated LLM gap is positive. The other reported intervals span zero.</p></details>
    <p class="meta">Source: EB-NeRD statistical summary · <a href="#reference/statistics">See how the gap was tested</a>.</p>`;
  const runDiagnostics = table(`Output diagnostics · ${rules.n} runs per method`, ["Method", "Input tokens", "Output tokens", "Flagged runs", "Missing candidate scores"],
    rankers.map(key => {
      const row = efficiency[key];
      return [labels[key], int(row.total_tokens_in), int(row.total_tokens_out), pct(row.parse_failure_rate), pct(row.missing_candidate_rate)];
    }));
  $("cost-results").innerHTML = `<p>Latency affects how quickly a ranked feed can be delivered. These are recorded per-impression timings from the Danish benchmark setup, with timings summarized across runs. The committed artifacts do not specify a hardware model.</p>
    ${table(`Ranking latency · ${rules.n} Danish impressions per method`, ["Method", "Mean (ms)", "Median (ms)", "95th percentile (ms)"],
      rankers.map(key => [labels[key], num(efficiency[key].mean_ms, 2), num(efficiency[key].median_ms, 2), num(efficiency[key].p95_ms, 2)]))}
    <p>Rules averaged ${num(efficiency.rules.mean_ms, 2)} ms, and local ${model} averaged ${num(efficiency.llm.mean_ms, 2)} ms per impression. Monetary cost: <strong>Not measured</strong>.</p>
    <p class="meta">Source: EB-NeRD run records · <a href="#reference/reliability">See timing and reliability details</a>.</p>
    <details class="disclosure"><summary>Inspect token use, failures, and the clean-subset check</summary>
      ${runDiagnostics}<p>Flagged runs are divided by the number of impressions for that method. Missing scores are divided by the candidate slots scored by that method, including slots with missing outputs.</p>
      <p>${sensitivityText} <a href="#reference/reliability">Inspect the sensitivity table</a>.</p>
      <p class="meta">Source: EB-NeRD run records and statistical summary.</p></details>`;
  $("research-conclusion").innerHTML = `Rules led the observed overall top-five comparison and ran substantially faster than the local LLM in this setup. ${model} ranked deep-read clicks higher than quick bounces in this sample. ${paired}`;

  function renderCase() {
    const example = cases.find(row => row.id === $("case-select").value);
    if (!example) return;
    $("case-results").innerHTML = `<div class="case-facts"><strong>${esc(example.id)} · ${esc(groups[example.group])}</strong>
      <br>${example.candidateCount} candidates · observed click ${esc(example.clicked)} · ${num(example.readSeconds, 1)} s reading · ${num(example.scrollPercent, 1)}% scroll</div>
      ${table(`Where did the methods place ${example.clicked}?`, ["Ranker", "Position", "Raw score"], rankers.map(key => {
        const row = example.rankings[key];
        const [first, last] = row.position;
        return [labels[key], first === last ? `Position ${first}` : `Tied for positions ${first}–${last}`,
          row.score == null ? "Missing" : num(row.score, key === "llm" ? 0 : 4)];
      }))}<p>The positions compare the same observed click across methods. Raw scores use method-specific scales.</p>`;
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
  const englishModels = profiles[0].ranker_stats;
  const prompts = [...new Set(profiles.filter(profile => profile.llm_coverage > 0).map(profile => profile.llm_prompt_version_used))].join(", ");
  const pairedRows = Object.entries(summary.paired_comparisons).flatMap(([group, metricsByGroup]) =>
    Object.entries(metricsByGroup).flatMap(([metric, rows]) => rows.map(row => [
      `${labels[row.ranker_a]} vs ${labels[row.ranker_b]}`, groups[group], metrics[metric][0],
      row.n, signed(row.delta), num(row.p_raw), num(row.p_holm),
    ])));
  $("methods").innerHTML = `
    <section id="reference/architecture" class="report-section">
      <h2 tabindex="-1">Architecture</h2>
      <div class="method-grid">
        <article><h3>English prototype</h3><ol class="flow">
          <li><strong>Input</strong> Industry RSS feeds and preset reader interests and needs.</li>
          <li><strong>Processing</strong> Record provenance, verify, filter, normalize, and deduplicate a frozen pool.</li>
          <li><strong>Ranking</strong> Rules, sentence embeddings, and cached LLM judgments.</li>
          <li><strong>Output</strong> Ranked headlines, agreement metrics, and demo-only fusion in the offline export.</li></ol></article>
        <article><h3>Danish benchmark</h3><ol class="flow">
          <li><strong>Input</strong> EB-NeRD validation impressions, candidate articles, and prior reading history.</li>
          <li><strong>Processing</strong> Apply eligibility filters, deduplicate users, and sample by engagement.</li>
          <li><strong>Ranking</strong> Run four rankers on each observed candidate set.</li>
          <li><strong>Output</strong> Score and run CSVs, tie-aware summaries, statistical comparisons, and figures.</li></ol></article>
      </div>
    </section>
    <section id="reference/sampling" class="report-section">
      <h2 tabindex="-1">Data and sampling</h2>
      <p>${engagement} The preparation script sampled one impression per user, stratified by engagement, with seed ${manifest.seed}.</p>
      ${table("How the Danish validation sample was selected", ["Step", "Impressions or users"], [
        ["Raw validation impressions", int(funnel.raw_impressions)],
        ["Eligible impressions after filters", int(funnel.eligible_impressions)],
        ["Eligible users after deduplication", int(funnel.unique_user_eligible)],
        ["Sampled impressions from distinct users", int(manifest.total_impressions)],
      ])}
      <p>Eligibility required at least five historical articles, 5–15 in-view candidates with article records, one observed click on a candidate, and finite reading time and scroll fields. This stratified sample conditions on an observed click, so it cannot estimate population click-through rate.</p>
      <p>The case viewer matches scores and runs by impression and method, validates common candidate IDs and the same observed click across methods, and displays only local case and candidate labels.</p>
      <p class="meta">Sources: <code>study/ebnerd_eval_manifest.json</code>, <code>ebnerd_scores.csv</code>, <code>ebnerd_runs.csv</code>, and <code>prepare_ebnerd.py</code>.</p>
    </section>
    <section id="reference/rankers" class="report-section">
      <h2 tabindex="-1">Ranker configurations</h2>
      ${table("Which configurations produced the English and Danish results?", ["Method", "English RSS prototype", "Danish EB-NeRD benchmark"], [
        ["Rules", `${englishModels.rules.model_name}. BM25 (keyword overlap), industry match, and recency.`, `${configs.rules[0]}. BM25, category affinity, and recency.`],
        ["Embedding", `${englishModels.embedding.model_name}. Cosine similarity to the stated profile.`, `${configs.embedding[0]}. Cosine similarity using reading history.`],
        ["LLM judge", `${englishModels.llm.provider} ${englishModels.llm.model_name}. Cached relevance judgments (${prompts || "no cached prompt available"}).`, `Local Ollama ${configs.llm[0]}. Batched judgments, temperature 0 (${configs.llm[1]}).`],
        ["Random", "Outside the preset comparison.", `${configs.random[0]}. Seeded random baseline per impression.`],
      ])}
      <p>The English results show preset personalization with saved Gemini outputs. The Danish results use a separate configuration geared to historical impressions.</p>
      <p class="meta">Sources: English export metadata, EB-NeRD run records, and <code>app/ebnerd/rankers.py</code>.</p>
    </section>
    <section id="reference/statistics" class="report-section">
      <h2 tabindex="-1">Metrics and tests</h2>
      <dl class="definitions">
        ${Object.entries(metrics).map(([key, [label, description]]) => `<dt>${esc(label)}</dt><dd>${esc(description)}${key === "exp_ndcg5" ? " Positions below fifth contribute zero. In the top five, the gain is 1 / log₂(position + 1)." : ""}</dd>`).join("")}
      </dl>
      <p><strong>Illustrative tie.</strong> If two articles tie for first and second, the clicked article has a one-half expected chance of first place. Expected nDCG@5, MRR, and Hit@1 average over those two positions. For ROC-AUC, the clicked article gets half credit against a candidate it ties with.</p>
      <p><strong>Intervals.</strong> The analyzer uses ${int(summary.bootstrap_resamples)} percentile bootstrap resamples with base seed ${manifest.seed}. Differences in group means resample deep reads and quick bounces independently.</p>
      <p><strong>Head-to-head.</strong> Two-sided Wilcoxon signed-rank tests pair scores from the same impressions. Holm correction covers ranker pairs within each reported metric and subset. ${paired}</p>
      <p><strong>Reading-depth comparison.</strong> Two-sided Mann–Whitney tests compare independent deep-read and quick-bounce groups within each method. These reported p-values are unadjusted. The bootstrap interval describes the difference in means.</p>
      <details class="disclosure"><summary>Inspect paired test results and adjusted p-values</summary>
        ${table("Danish EB-NeRD · paired Wilcoxon comparisons", ["Methods (A vs B)", "Group", "Metric", "Pairs", "Mean A − B", "Raw p", "Holm p"], pairedRows)}
        <p class="meta">Differences are on the metric’s unitless scale. Holm p below 0.05 is the reported significance threshold. Source: EB-NeRD statistical summary.</p>
      </details>
    </section>
    <section id="reference/reliability" class="report-section">
      <h2 tabindex="-1">Reliability</h2>
      <h3>Could ties explain the result?</h3>
      <p>${tieText} Blank candidate scores count as negative infinity, tying below any recorded score. A score of zero is a recorded judgment.</p>
      <p>Flagged local LLM batches made up ${pct(efficiency.llm.parse_failure_rate)} of impression-level runs. Missing local LLM candidate scores made up ${pct(efficiency.llm.missing_candidate_rate)} of all candidate slots.</p>
      ${table("Does restricting to complete local LLM outputs change the estimates?", ["Group", "All n", "Clean n", "All nDCG@5", "Clean nDCG@5", "All MRR", "Clean MRR", "All ROC-AUC", "Clean ROC-AUC"],
        Object.entries(summary.llm_sensitivity_check).map(([group, row]) => [groups[group], row.all_n,
          row.clean_n, num(row.all_exp_ndcg5), num(row.clean_exp_ndcg5), num(row.all_exp_mrr), num(row.clean_exp_mrr), num(row.all_auc), num(row.clean_auc)]))}
      <p>${sensitivityText} The clean subset excludes any run flagged for parsing or missing candidate scores. This sensitivity check estimates how the reported means change when those runs are excluded.</p>
      <p>Rules, embedding, and random rankers report elapsed rank-call times. Ollama reports accumulated request timing for attempts, reusing saved latencies on cache hits. Limits include one dataset, a stratified click sample, and engagement proxies.</p>
      <p class="meta">Sources: EB-NeRD run records, statistical summary, and ranker timing code.</p>
    </section>
    <section id="reference/reproduction" class="report-section">
      <h2 tabindex="-1">Reproducing the work</h2>
      <p>Benchmark revision <strong>${esc(benchmark.revision)}</strong>. This website reads the completed evidence. Double-click <code>demo/insightforge_demo.html</code> to open it with no server.</p>
      <p>To build a preview from the repository root, use the existing backend virtual environment, the current local HTML export, and the committed EB-NeRD evidence:</p>
      <pre><code>backend\\.venv\\Scripts\\python.exe -u backend\\scripts\\export_demo_data.py --snapshot-id pool_dev --from-demo demo\\insightforge_demo.html --output demo\\insightforge_jury_preview.html</code></pre>
      <p>Regenerating English rankings requires the local SQLite pool, embedding model, and configured LLM cache. Re-running the Danish benchmark requires the prepared dataset and the configured local Ollama model.</p>
      <ul>
        <li>English pool: <code>backend/scripts/build_pool.py --snapshot-id pool_dev</code>.</li>
        <li>Danish sample: <code>backend/scripts/prepare_ebnerd.py --split validation --size ${manifest.total_impressions} --seed ${manifest.seed}</code>.</li>
        <li>Run and analyze: <code>backend/scripts/run_ebnerd_eval.py</code> and <code>backend/scripts/analyze_ebnerd.py</code>.</li>
        <li>Evidence: <code>study/ebnerd_eval_manifest.json</code>, and the summary JSON, report Markdown, score and run CSVs, and figures in <code>study/results/</code>.</li>
      </ul>
      <details class="disclosure"><summary>Inspect original benchmark figures</summary><div id="figures" class="figure-grid"></div></details>
      <h3>Proposed next experiment</h3>
      <p>A blinded rating study using matched article sets and explicit reader needs could test whether engagement corresponds to self-reported usefulness. This work collected no human need ratings.</p>
      <a href="#findings/reading-depth">Return to the reading-depth finding</a>
    </section>`;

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

  navigate(false);
})();

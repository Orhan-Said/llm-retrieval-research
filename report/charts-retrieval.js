// Charts for retrieval quality (no LLM involved).

const TYPES = ["all", "factoid", "multi-hop", "cross-note", "link-following", "2hop", "3hop",
  "4hop"];
const METHODS = ["bm25", "dense", "hybrid", "hybrid_rerank", "parent_doc", "graph_expand",
  "graph_expand_outlinks", "graph_ppr"];
const shareTick = (v) => (v === 0 ? "0" : v === 1 ? "1" : String(v));

// One dot per method with its 95% interval, one panel per question type. A single hue:
// the methods are named on the axis, so colour has no identity to carry. `types` picks
// other groups of questions, such as the three link-following families.
function qualityByType(data, {corpus, metric = "recall@5", types: wanted = TYPES}) {
  const rows = by(data.retrieval, {corpus, embedder: "bge-base", method: METHODS})
    .filter((r) => wanted.includes(r.questions))
    .map((r) => ({...r, value: r[metric], low: r[`${metric}_low`], high: r[`${metric}_high`]}));
  const types = wanted.filter((t) => rows.some((r) => r.questions === t));
  const methods = METHODS.filter((m) => rows.some((r) => r.method === m));
  const draw = (width) => Plot.plot({
    ...base, width, height: 56 + methods.length * 30, marginLeft: 200, marginTop: 34,
    marginRight: 12,
    x: {domain: [0, 1], ticks: [0, 0.5, 1], tickFormat: shareTick, grid: true, label: null},
    y: {domain: methods, label: null, tickFormat: label, tickSize: 0},
    fx: {domain: types, label: null, tickFormat: label, padding: 0.18},
    marks: [
      Plot.ruleY(rows, {y: "method", x1: "low", x2: "high", fx: "questions",
        stroke: SERIES[0], strokeWidth: 2, strokeLinecap: "round", strokeOpacity: 0.55}),
      Plot.dot(rows, {y: "method", x: "value", fx: "questions", fill: SERIES[0], ...ring,
        channels: {Method: (r) => label(r.method), Questions: "n",
          Interval: (r) => `${fmt.share(r.low)} to ${fmt.share(r.high)}`},
        tip: {format: {y: false, fx: false, x: (v) => fmt.share(v)}}}),
    ],
  });
  draw.minWidth = 200 + types.length * 120;
  return draw;
}

// How each method holds up as the vault grows: one small panel per method, the others
// drawn in grey behind it for context.
function qualityBySize(data, {corpora, metric = "recall@5"}) {
  const sizes = data.corpora.filter((c) => corpora.includes(c.corpus));
  const notes = Object.fromEntries(sizes.map((s) => [s.corpus, s.notes]));
  const rows = by(data.retrieval, {embedder: "bge-base", questions: "all", method: METHODS})
    .filter((r) => r.corpus in notes)
    .map((r) => ({...r, notes: notes[r.corpus], value: r[metric]}))
    // A line joins its points in the order given: by vault size, not by corpus name.
    .sort((a, b) => a.notes - b.notes);
  const methods = METHODS.filter((m) => rows.some((r) => r.method === m));
  const columns = 4;
  const cell = (m) => ({col: methods.indexOf(m) % columns,
    row: Math.floor(methods.indexOf(m) / columns)});
  const placed = rows.map((r) => ({...r, ...cell(r.method)}));
  const titles = methods.map((m) => ({...cell(m), label: label(m)}));
  const draw = (width) => Plot.plot({
    ...base, width, height: 150 * Math.ceil(methods.length / columns) + 50, marginLeft: 36,
    marginTop: 28, marginBottom: 46, insetTop: 22, insetLeft: 12, insetRight: 26,
    x: {type: "log", ticks: sizes.map((s) => s.notes), tickFormat: (v) => v.toLocaleString("en"),
      label: "Notes in the vault"},
    y: {domain: [0, 1], ticks: [0, 0.5, 1], grid: true, label: null},
    fx: {axis: null, padding: 0.14}, fy: {axis: null, padding: 0.22},
    marks: [
      Plot.line(placed, {x: "notes", y: "value", z: "method", fx: "col", fy: "row",
        facet: "exclude", stroke: MUTED, strokeWidth: 1}),
      Plot.line(placed, {x: "notes", y: "value", fx: "col", fy: "row", stroke: SERIES[0],
        strokeWidth: 2}),
      Plot.dot(placed, {x: "notes", y: "value", fx: "col", fy: "row", fill: SERIES[0], ...ring,
        channels: {Method: (r) => label(r.method)},
        tip: {format: {fx: false, fy: false, y: (v) => fmt.share(v)}}}),
      Plot.text(titles, {fx: "col", fy: "row", text: "label", frameAnchor: "top-left",
        fill: "var(--ink)", fontWeight: 600, dy: -18}),
    ],
  });
  draw.minWidth = 760;
  return draw;
}

// The same methods on two embedding models, as a before-and-after pair per method.
function embedderPair(data, {corpus, metric = "recall@5"}) {
  const rows = by(data.retrieval, {corpus, questions: "all", method: METHODS})
    .map((r) => ({...r, value: r[metric]}));
  const methods = METHODS.filter((m) => rows.filter((r) => r.method === m).length === 2);
  const pairs = methods.map((m) => ({method: m,
    small: rows.find((r) => r.method === m && r.embedder === "bge-small").value,
    base: rows.find((r) => r.method === m && r.embedder === "bge-base").value}));
  // Keyword search uses no embedding model: one neutral dot, not a pair that coincides.
  const unembedded = (r) => r.method === "bm25";
  const dots = by(rows, {method: methods})
    .filter((r) => !unembedded(r) || r.embedder === "bge-base");
  const plot = (width) => Plot.plot({
    ...base, width, height: 60 + methods.length * 30, marginLeft: 200, marginBottom: 46,
    x: {domain: [0, 1], grid: true, label: "Evidence recall@5"},
    y: {domain: methods, label: null, tickFormat: label, tickSize: 0},
    marks: [
      Plot.link(pairs, {y1: "method", y2: "method", x1: "small", x2: "base", stroke: MUTED,
        strokeWidth: 2}),
      Plot.dot(dots, {y: "method", x: "value", ...ring,
        fill: (r) => (unembedded(r) ? "var(--ink-2)"
          : r.embedder === "bge-base" ? SERIES[0] : SERIES[1]),
        channels: {Embedder: (r) => (unembedded(r) ? "none (keyword search)" : r.embedder)},
        tip: {format: {y: false, x: (v) => fmt.share(v)}}}),
    ],
  });
  plot.minWidth = 560;
  plot.legend = [{label: "bge-base-en-v1.5", color: SERIES[0], shape: "dot"},
    {label: "bge-small-en-v1.5", color: SERIES[1], shape: "dot"},
    ...(methods.includes("bm25")
      ? [{label: "Keyword search, which uses no embedding model", color: "var(--ink-2)", shape: "dot"}]
      : [])];
  return plot;
}

const DIFFERENCE = {"recall@5": "Difference in evidence recall@5",
  "complete@5": "Difference in complete@5", mrr: "Difference in MRR"};
const signedTick = (v) => (v > 0 ? `+${v}` : String(v));

// What one step adds: the paired difference between two methods on the same questions
// with its 95% interval, one row per comparison. A filled dot marks an interval that
// excludes zero, a ring one that includes it, so the reading does not rest on position
// alone. `pairs` is the ordered list of [method, baseline] the text walks through.
function pairForest(data, {corpus, pairs, questions = "all", metrics = ["recall@5", "complete@5"]}) {
  const short = (name) => data.short[name] ?? label(name);
  const rows = pairs.flatMap(([method, baseline]) => metrics.map((metric) => {
    const row = by(data.retrieval_pairs,
      {corpus, embedder: "bge-base", method, baseline, questions, metric})[0];
    return row && {...row, pair: `${short(method)}\nagainst ${short(baseline)}`,
      clear: row.low > 0 || row.high < 0};
  })).filter(Boolean);
  const order = [...new Set(rows.map((r) => r.pair))];
  const reach = Math.max(0.1, ...rows.map((r) => Math.max(Math.abs(r.low), Math.abs(r.high))));
  const limit = Math.ceil(reach * 10) / 10;
  const channels = {Method: (r) => label(r.method), Against: (r) => label(r.baseline),
    Questions: "n", "Questions that differ": "differing",
    Interval: (r) => `${fmt.signed(r.low)} to ${fmt.signed(r.high)}`};
  const tip = {format: {y: false, fx: false, x: (v) => fmt.signed(v)}};
  const draw = (width) => Plot.plot({
    ...base, width, height: 60 + order.length * 42, marginLeft: 196, marginTop: 34,
    marginRight: 14,
    x: {domain: [-limit, limit], ticks: [-limit, 0, limit], tickFormat: signedTick, grid: true,
      label: null},
    y: {domain: order, label: null, tickSize: 0},
    fx: {domain: metrics, label: null, tickFormat: (m) => DIFFERENCE[m] ?? m, padding: 0.14},
    marks: [
      Plot.ruleX([0], {stroke: "var(--ink-2)", strokeOpacity: 0.7}),
      Plot.ruleY(rows, {y: "pair", x1: "low", x2: "high", fx: "metric", stroke: SERIES[0],
        strokeWidth: 2, strokeLinecap: "round", strokeOpacity: 0.55}),
      Plot.dot(rows.filter((r) => !r.clear), {y: "pair", x: "diff", fx: "metric", r: 4.5,
        fill: SURFACE, stroke: SERIES[0], strokeWidth: 2, channels, tip}),
      Plot.dot(rows.filter((r) => r.clear), {y: "pair", x: "diff", fx: "metric",
        fill: SERIES[0], ...ring, channels, tip}),
    ],
  });
  draw.minWidth = 196 + metrics.length * 170;
  draw.legend = [{label: "Interval excludes zero", color: SERIES[0], shape: "dot"},
    {label: "Interval includes zero: no measurable difference", color: SERIES[0],
      shape: "ring"}];
  return draw;
}

// Found, then kept: for the methods with a reranker, the share of evidence that was among
// the reranker's candidates (ring) and the share still in the top five after it (dot).
// The line between them is evidence that was found and then ranked out.
function poolGap(data, {corpus, methods, groups}) {
  const rows = by(data.retrieval, {corpus, embedder: "bge-base", method: methods})
    .filter((r) => groups.includes(r.questions) && r.pool_recall != null);
  const shown = methods.filter((m) => rows.some((r) => r.method === m));
  const channels = {Method: (r) => label(r.method), Questions: "n",
    "Candidates, median": "pool_chunks",
    "In the candidates": (r) => fmt.share(r.pool_recall),
    "In the top five": (r) => fmt.share(r["recall@5"])};
  const tip = {format: {y: false, fx: false, x: false}};
  const draw = (width) => Plot.plot({
    ...base, width, height: 56 + shown.length * 32, marginLeft: 200, marginTop: 34,
    marginRight: 12,
    x: {domain: [0, 1], ticks: [0, 0.5, 1], tickFormat: shareTick, grid: true, label: null},
    y: {domain: shown, label: null, tickFormat: label, tickSize: 0},
    fx: {domain: groups, label: null, tickFormat: label, padding: 0.18},
    marks: [
      Plot.link(rows, {y1: "method", y2: "method", x1: "recall@5", x2: "pool_recall",
        fx: "questions", stroke: MUTED, strokeWidth: 2}),
      Plot.dot(rows, {y: "method", x: "pool_recall", fx: "questions", r: 4.5, fill: SURFACE,
        stroke: SERIES[0], strokeWidth: 2, channels, tip}),
      Plot.dot(rows, {y: "method", x: "recall@5", fx: "questions", fill: SERIES[0], ...ring,
        channels, tip}),
    ],
  });
  draw.minWidth = 200 + groups.length * 120;
  draw.legend = [{label: "Evidence among the reranker's candidates", color: SERIES[0],
    shape: "ring"},
  {label: "Evidence in the top five after reranking", color: SERIES[0], shape: "dot"}];
  return draw;
}

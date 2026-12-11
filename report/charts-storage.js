// Charts for the storage back ends. Every value comes from results/summary/bench_*.csv.

const ENGINES = [
  {engine: "LanceDB", stores: ["lancedb-hnsw"], exact: "lancedb"},
  {engine: "Qdrant", stores: ["qdrant", "qdrant-hnsw"], exact: "qdrant"},
  {engine: "pgvector", stores: ["pgvector-hnsw", "pgvector-hnsw-m32"], exact: "pgvector"},
];

// Latency against recall for approximate search, one panel per engine. Each line joins
// the search settings of one index from fastest to most thorough; the ring is the same
// engine scanning every vector. Colour means "default build" or "tuned build" in every
// panel, and each line end is labelled with the store it belongs to.
function annTradeoff(data, {size, measure = "quality"}) {
  const all = by(data.bench_vectors, {size});
  const panel = (store) => ENGINES.find((e) => e.stores.includes(store) || e.exact === store);
  const ann = ENGINES.flatMap((e) => e.stores.flatMap((store, i) =>
    by(all, {store}).filter((r) => r.variant !== "exact")
      .map((r) => ({...r, engine: e.engine, tuned: i === 1, value: r[measure],
        low: r[`${measure}_min`], high: r[`${measure}_max`]}))));
  const exact = ENGINES.map((e) => {
    const row = by(all, {store: e.exact, variant: "exact"})[0];
    return row && {...row, engine: e.engine, value: row[measure]};
  }).filter(Boolean);
  const floor = Math.floor(Math.min(...ann.map((r) => r.low ?? r.value)) * 10) / 10;
  const ticks = d3.range(floor, 1.0001, 0.1).map((v) => Math.round(v * 10) / 10);
  const color = (r) => (r.tuned ? SERIES[1] : SERIES[0]);
  const tip = {format: {fx: false, x: (v) => `${fmt.ms(v)} ms`, y: (v) => fmt.share(v)}};
  const draw = (width) => Plot.plot({
    ...base, width, height: 340, marginLeft: 44, marginRight: 14, marginTop: 34, marginBottom: 46,
    x: {type: "log", domain: [1.5, 100], label: "Latency per query, median round, ms (log scale)",
      ticks: [2, 5, 10, 20, 50, 100], tickFormat: (v) => String(v), grid: true},
    y: {domain: [floor, 1.02], ticks, grid: true, label: null, tickFormat: (v) => v.toFixed(1)},
    fx: {domain: ENGINES.map((e) => e.engine), label: null, padding: 0.12},
    marks: [
      Plot.ruleX(ann.filter((r) => r.low != null), {x: "p50_ms", y1: "low", y2: "high",
        fx: "engine", stroke: color, strokeWidth: 2, strokeOpacity: 0.45,
        strokeLinecap: "round"}),
      // The dash pattern is a constant of a mark, so the tuned builds get a mark of their own.
      Plot.line(ann.filter((r) => !r.tuned), {x: "p50_ms", y: "value", z: "store", fx: "engine",
        stroke: SERIES[0], strokeWidth: 2}),
      Plot.line(ann.filter((r) => r.tuned), {x: "p50_ms", y: "value", z: "store", fx: "engine",
        stroke: SERIES[1], strokeWidth: 2, strokeDasharray: "5 4"}),
      Plot.dot(ann, {x: "p50_ms", y: "value", fx: "engine", fill: color, ...ring,
        channels: {Store: (r) => label(r.store), Setting: "variant",
          "Recall across builds": (r) => `${fmt.share(r.low)} to ${fmt.share(r.high)}`,
          "Fastest and slowest round, ms": (r) => `${fmt.ms(r.p50_ms_min)} and ${fmt.ms(r.p50_ms_max)}`},
        tip}),
      Plot.dot(exact, {x: "p50_ms", y: "value", fx: "engine", fill: SURFACE,
        stroke: "var(--ink-2)", strokeWidth: 2, r: 4.5,
        channels: {Store: (r) => `${label(r.store)}, exact scan`}, tip}),
      Plot.text(exact, {x: "p50_ms", y: "value", fx: "engine", text: () => "exact scan",
        dx: -10, textAnchor: "end", fill: "var(--ink-2)"}),
    ],
  });
  draw.minWidth = 720;
  draw.legend = [
    {label: "Index built with the engine's defaults", color: SERIES[0], shape: "line"},
    {label: "Tuned build (Qdrant: every segment indexed; pgvector: m 32, ef_construction 200)",
      color: SERIES[1], shape: "dash"},
    {label: "The same engine scanning every vector", color: "var(--ink-2)", shape: "ring"},
  ];
  return draw;
}

// The same indexes asked three kinds of query: the vault questions, chunks that were
// left out of the index, and chunks that are in it. Held-out chunks are shaped like
// the indexed passages without being graph nodes, so they tell the shape of a query
// apart from membership in the graph.
const PROBE = [
  {queries: "in-index chunks", label: "Chunks that are in the index", color: 2},
  {queries: "held-out chunks", label: "Chunks left out of the index", color: 0},
  {queries: "questions", label: "The vault questions", color: 1},
];
// Segment counts of one store over all its probe rows, so the three kinds of query
// share one axis label even if a count changed between them.
function segmentsOf(rows, store) {
  const mine = rows.filter((r) => r.store === store && r.segments_max != null);
  if (!mine.length) return "";
  const low = Math.min(...mine.map((r) => r.segments_min));
  const high = Math.max(...mine.map((r) => r.segments_max));
  return low === high ? `, ${high} segment${high > 1 ? "s" : ""}` : `, ${low} to ${high} segments`;
}

function oodProbe(data, {size}) {
  const kind = (r) => PROBE.find((k) => k.queries === r.queries);
  const all = by(data.ann_probe, {size}).filter(kind);
  const rows = all.map((r) => ({...r, value: r["recall@10"],
    row: `${label(r.store)}${segmentsOf(all, r.store)} · ${r.variant}`}));
  const order = [...new Set(rows.map((r) => r.row))];
  const spans = order.map((row) => {
    const values = rows.filter((r) => r.row === row).map((r) => r.value);
    return {row, low: Math.min(...values), high: Math.max(...values)};
  });
  const floor = Math.floor(Math.min(0.5, ...rows.map((r) => r["recall@10_min"] ?? r.value)) * 10) / 10;
  const draw = (width) => Plot.plot({
    ...base, width, height: 70 + order.length * 26, marginLeft: 300, marginRight: 20,
    marginBottom: 46,
    x: {domain: [floor, 1], grid: true, label: "Recall@10 against an exact scan"},
    y: {domain: order, label: null, tickSize: 0},
    marks: [
      Plot.link(spans, {y1: "row", y2: "row", x1: "low", x2: "high", stroke: MUTED,
        strokeWidth: 2}),
      Plot.dot(rows, {y: "row", x: "value", ...ring, fill: (r) => SERIES[kind(r).color],
        channels: {Queries: (r) => kind(r).label, Builds: "builds",
          "Across builds": (r) => `${fmt.share(r["recall@10_min"])} to ${fmt.share(r["recall@10_max"])}`,
          "Queries with all 10 found": (r) => `${r.queries_with_full_recall} of ${r.n}`},
        tip: {format: {y: false, x: (v) => fmt.share(v)}}}),
    ],
  });
  draw.minWidth = 640;
  draw.legend = PROBE.map((k) => ({label: k.label, color: SERIES[k.color], shape: "dot"}));
  return draw;
}

const perStore = (rows) => [...new Map(rows.map((r) => [r.store, r])).values()];

// Build time spans three orders of magnitude, so it is a dot on a log axis with the
// range over the builds, not a bar.
function buildTime(data, {table = "bench_vectors", size}) {
  const rows = perStore(by(data[table], {size})).sort((a, b) => a.build_s - b.build_s);
  const decades = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300].filter((v) =>
    v >= rows[0].build_s_min / 3 && v <= rows.at(-1).build_s_max * 3);
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + rows.length * 28, marginLeft: 230, marginRight: 60,
    marginBottom: 46,
    x: {type: "log", grid: true, label: "Seconds to load and index (log scale)",
      domain: [decades[0], decades.at(-1)], ticks: decades, tickFormat: (v) => String(v)},
    y: {domain: rows.map((r) => r.store), label: null, tickSize: 0, tickFormat: label},
    marks: [
      Plot.ruleY(rows, {y: "store", x1: "build_s_min", x2: "build_s_max", stroke: SERIES[0],
        strokeWidth: 2, strokeOpacity: 0.55, strokeLinecap: "round"}),
      Plot.dot(rows, {y: "store", x: "build_s", fill: SERIES[0], ...ring,
        channels: {Builds: "builds", Range: (r) => `${fmt.seconds(r.build_s_min)} to ${fmt.seconds(r.build_s_max)} s`},
        tip: {format: {y: false, x: (v) => `${fmt.seconds(v)} s`}}}),
      Plot.text(rows, {y: "store", x: "build_s_max", text: (r) => `${fmt.seconds(r.build_s)} s`,
        dx: 10, textAnchor: "start", fill: "var(--ink)"}),
    ],
  });
  draw.minWidth = 560;
  return draw;
}

function diskSize(data, {table = "bench_vectors", size}) {
  const rows = perStore(by(data[table], {size})).filter((r) => r.allocated_mb > 0)
    .sort((a, b) => a.allocated_mb - b.allocated_mb);
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + rows.length * 28, marginLeft: 230, marginRight: 60,
    marginBottom: 46,
    x: {grid: true, label: "Megabytes on disk", nice: true},
    y: {domain: rows.map((r) => r.store), label: null, tickSize: 0, tickFormat: label,
      padding: 0.3},
    marks: [
      Plot.barX(rows, {y: "store", x: "allocated_mb", fill: SERIES[0], rx2: 4,
        channels: {Vectors: "items"},
        tip: {format: {y: false, x: (v) => `${fmt.mb(v)} MB`}}}),
      Plot.text(rows, {y: "store", x: "allocated_mb", text: (r) => `${fmt.mb(r.allocated_mb)} MB`,
        dx: 6, textAnchor: "start", fill: "var(--ink)"}),
      Plot.ruleX([0], {stroke: "var(--axis)"}),
    ],
  });
  draw.minWidth = 560;
  return draw;
}

// A measure against corpus size, one line per store and setting, labelled at the line end.
function bySize(data, {table, measure, series, label: axisLabel, log = true, domain, ticks}) {
  const rows = series.flatMap((s, i) => by(data[table], {store: s.store, variant: s.variant})
    .map((r) => ({...r, name: s.name, slot: i, value: r[measure]})))
    .filter((r) => r.value != null && (!log || r.value > 0))
    .sort((a, b) => a.items - b.items);
  const items = [...new Set(rows.map((r) => r.items))];
  const height = 330;
  const span = domain ?? [Math.min(...rows.map((r) => r.value)) * (log ? 0.7 : 1),
    Math.max(...rows.map((r) => r.value)) * (log ? 1.4 : 1)];
  const ends = dodge(series.map((s) => rows.filter((r) => r.name === s.name).at(-1))
    .filter(Boolean), {log, domain: span, height: height - 76});
  const draw = (width) => Plot.plot({
    ...base, width, height, marginLeft: 50, marginRight: 160, marginTop: 30, marginBottom: 46,
    x: {type: "log", ticks: items, tickFormat: (v) => v.toLocaleString("en"),
      label: "Chunks in the store (log scale)"},
    y: {type: log ? "log" : "linear", grid: true, label: axisLabel, domain: span, ticks,
      tickFormat: (v) => (log ? String(v) : v.toFixed(1))},
    marks: [
      Plot.line(rows, {x: "items", y: "value", z: "name", stroke: (r) => SERIES[r.slot],
        strokeWidth: 2}),
      Plot.dot(rows, {x: "items", y: "value", fill: (r) => SERIES[r.slot], ...ring,
        channels: {Store: "name"},
        tip: {format: {x: (v) => v.toLocaleString("en"),
          y: (v) => (measure.endsWith("_ms") ? `${fmt.ms(v)} ms` : fmt.share(v))}}}),
      Plot.text(ends, {x: "items", y: "at", text: "name", dx: 10, textAnchor: "start",
        fill: "var(--ink)"}),
    ],
  });
  draw.minWidth = 560;
  draw.legend = series.map((s, i) => ({label: s.name, color: SERIES[i], shape: "line"}));
  return draw;
}

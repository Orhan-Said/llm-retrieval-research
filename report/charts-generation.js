// Charts for answer quality, cost and latency. Arms keep one order in every chart
// (best exact match on answerable questions first), so a row can be followed across figures.
const ANSWER_TYPES = ["answerable", "factoid", "multi-hop", "cross-note", "link-following"];

// Lines with answers behind them. An arm or a question group that the spend cap kept
// from every row is still listed in the tables, with n 0, and has nothing to plot.
const answered = (data, where) => by(data.generation, where).filter((r) => r.n > 0);

function armOrder(data, corpus) {
  return answered(data, {corpus, questions: "answerable"})
    .sort((a, b) => b.em - a.em).map((r) => r.arm);
}

function answerQuality(data, {corpus, metric = "em"}) {
  const arms = armOrder(data, corpus);
  const rows = answered(data, {corpus, questions: "answerable"})
    .map((r) => ({...r, value: r[metric], low: r[`${metric}_low`], high: r[`${metric}_high`]}));
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + arms.length * 26, marginLeft: 240, marginRight: 56,
    marginBottom: 46,
    x: {domain: [0, 1], grid: true, label: metric === "em" ? "Exact match" : "Token F1"},
    y: {domain: arms, label: null, tickFormat: label, tickSize: 0},
    marks: [
      Plot.ruleY(rows, {y: "arm", x1: "low", x2: "high", stroke: SERIES[0], strokeWidth: 2,
        strokeOpacity: 0.55, strokeLinecap: "round"}),
      Plot.dot(rows, {y: "arm", x: "value", fill: SERIES[0], ...ring,
        channels: {Questions: "n", Repeats: "repeats",
          Interval: (r) => `${fmt.share(r.low)} to ${fmt.share(r.high)}`,
          "Spread between repeats": (r) => (r.em_sd_runs == null ? "one repeat" : fmt.share(r.em_sd_runs))},
        tip: {format: {y: false, x: (v) => fmt.share(v)}}}),
      Plot.text(rows, {y: "arm", x: "high", text: (r) => r.value.toFixed(2), dx: 8,
        textAnchor: "start", fill: "var(--ink)"}),
    ],
  });
  draw.minWidth = 600;
  return draw;
}

function answerByType(data, {corpus, metric = "em"}) {
  const arms = armOrder(data, corpus);
  const rows = answered(data, {corpus, questions: ANSWER_TYPES})
    .map((r) => ({...r, value: r[metric], low: r[`${metric}_low`], high: r[`${metric}_high`]}));
  const types = ANSWER_TYPES.filter((t) => rows.some((r) => r.questions === t));
  const draw = (width) => Plot.plot({
    ...base, width, height: 60 + arms.length * 26, marginLeft: 240, marginTop: 34, marginRight: 12,
    x: {domain: [0, 1], ticks: [0, 0.5, 1], tickFormat: shareTick, grid: true, label: null},
    y: {domain: arms, label: null, tickFormat: label, tickSize: 0},
    fx: {domain: types, label: null, tickFormat: label, padding: 0.18},
    marks: [
      Plot.ruleY(rows, {y: "arm", x1: "low", x2: "high", fx: "questions", stroke: SERIES[0],
        strokeWidth: 2, strokeOpacity: 0.55, strokeLinecap: "round"}),
      Plot.dot(rows, {y: "arm", x: "value", fx: "questions", fill: SERIES[0], ...ring,
        channels: {Arm: (r) => label(r.arm), Questions: "n",
          Interval: (r) => `${fmt.share(r.low)} to ${fmt.share(r.high)}`},
        tip: {format: {y: false, fx: false, x: (v) => fmt.share(v)}}}),
    ],
  });
  draw.minWidth = 240 + types.length * 120;
  return draw;
}

const decades = (low, high) => [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
  .filter((v) => v >= low / 10 && v <= high * 10);

// The domain of a log axis with those ticks: from the first tick to the last, widened
// where a value lies beyond them, so that no dot is drawn outside the axis.
const logDomain = (ticks, low, high) =>
  [Math.min(ticks[0], low * 0.8), Math.max(ticks.at(-1), high * 1.25)];

function costPerQuestion(data, {corpus}) {
  const arms = armOrder(data, corpus);
  const rows = answered(data, {corpus, questions: "answerable"})
    .filter((r) => r.usd_per_question > 0);
  const low = Math.min(...rows.map((r) => r.usd_per_question));
  const high = Math.max(...rows.map((r) => r.usd_per_question));
  const ticks = decades(low, high);
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + arms.length * 26, marginLeft: 240, marginRight: 70,
    marginBottom: 46,
    x: {type: "log", domain: logDomain(ticks, low, high), ticks, grid: true,
      tickFormat: (v) => `$${v}`, label: "Dollars per question, generator only (log scale)"},
    y: {domain: arms, label: null, tickFormat: label, tickSize: 0},
    marks: [
      Plot.dot(rows, {y: "arm", x: "usd_per_question", fill: SERIES[0], ...ring,
        channels: {"Input tokens": "input_tokens", "Output tokens": "output_tokens",
          "Model calls": "llm_calls"},
        tip: {format: {y: false, x: (v) => fmt.usd(v)}}}),
      Plot.text(rows, {y: "arm", x: "usd_per_question", text: (r) => fmt.usd(r.usd_per_question),
        dx: 10, textAnchor: "start", fill: "var(--ink)"}),
    ],
  });
  draw.minWidth = 600;
  return draw;
}

function latencyRange(data, {corpus}) {
  const arms = armOrder(data, corpus);
  const rows = answered(data, {corpus, questions: "answerable"});
  const ticks = decades(Math.min(...rows.map((r) => r.p50_s)), Math.max(...rows.map((r) => r.p95_s)))
    .flatMap((v) => [v, v * 3]);
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + arms.length * 26, marginLeft: 240, marginRight: 30,
    marginBottom: 46,
    x: {type: "log", ticks, grid: true, tickFormat: (v) => String(v),
      label: "Seconds per question, end to end (log scale)"},
    y: {domain: arms, label: null, tickFormat: label, tickSize: 0},
    marks: [
      Plot.link(rows, {y1: "arm", y2: "arm", x1: "p50_s", x2: "p95_s", stroke: MUTED,
        strokeWidth: 2}),
      Plot.dot(rows, {y: "arm", x: "p50_s", fill: SERIES[0], ...ring,
        channels: {"95th percentile": (r) => `${fmt.seconds(r.p95_s)} s`},
        tip: {format: {y: false, x: (v) => `${fmt.seconds(v)} s`}}}),
      Plot.dot(rows, {y: "arm", x: "p95_s", fill: SURFACE, stroke: SERIES[0], strokeWidth: 2,
        r: 4.5}),
    ],
  });
  draw.minWidth = 600;
  draw.legend = [{label: "Median", color: SERIES[0], shape: "dot"},
    {label: "95th percentile", color: SERIES[0], shape: "ring"}];
  return draw;
}

// Cost against accuracy. The arms on the frontier (nothing cheaper is more accurate)
// are blue and the rest grey. Frontier arms often sit a few pixels apart, so a name
// goes only to the one that ends a run of close prices: the next frontier arm costs
// at least half as much again, or there is none. Hover and the table name the others.
function costVsQuality(data, {corpus}) {
  const rows = answered(data, {corpus, questions: "answerable"})
    .filter((r) => r.usd_per_question > 0).sort((a, b) => a.usd_per_question - b.usd_per_question);
  let best = -Infinity;
  const marked = rows.map((r) => {
    const frontier = r.em > best;
    best = Math.max(best, r.em);
    return {...r, frontier};
  });
  const ticks = decades(rows[0].usd_per_question, rows.at(-1).usd_per_question);
  const domain = logDomain(ticks, rows[0].usd_per_question, rows.at(-1).usd_per_question);
  const frontier = marked.filter((r) => r.frontier);
  const named = frontier.filter((r, i) => i === frontier.length - 1
    || frontier[i + 1].usd_per_question >= 1.5 * r.usd_per_question);
  // A name in the left part of the plot starts at its dot, and any other ends there,
  // so that no name runs off either side.
  const [from, to] = domain.map(Math.log);
  const onLeft = (r) => (Math.log(r.usd_per_question) - from) / (to - from) < 0.3;
  const name = {x: "usd_per_question", y: "em", text: (r) => label(r.arm), dy: -12,
    lineAnchor: "bottom", lineWidth: 9, fill: "var(--ink)"};
  const tip = {format: {x: (v) => fmt.usd(v), y: (v) => fmt.share(v)}};
  const draw = (width) => Plot.plot({
    ...base, width, height: 400, marginLeft: 50, marginRight: 30, marginBottom: 46, marginTop: 48,
    x: {type: "log", domain, ticks, grid: true,
      tickFormat: (v) => `$${v}`, label: "Dollars per question (log scale)"},
    y: {domain: [0, 1], grid: true, label: "Exact match"},
    marks: [
      Plot.line(frontier, {x: "usd_per_question", y: "em",
        stroke: SERIES[0], strokeWidth: 2, curve: "step-after"}),
      Plot.dot(marked.filter((r) => !r.frontier), {x: "usd_per_question", y: "em", fill: MUTED,
        ...ring, channels: {Arm: (r) => label(r.arm)}, tip}),
      Plot.dot(frontier, {x: "usd_per_question", y: "em",
        fill: SERIES[0], ...ring, channels: {Arm: (r) => label(r.arm)}, tip}),
      Plot.text(named.filter(onLeft), {...name, textAnchor: "start"}),
      Plot.text(named.filter((r) => !onLeft(r)), {...name, textAnchor: "end"}),
    ],
  });
  draw.minWidth = 600;
  draw.legend = [{label: "On the frontier: nothing cheaper is more accurate", color: SERIES[0], shape: "dot"},
    {label: "Other arms", color: MUTED, shape: "dot"}];
  return draw;
}

// How often each arm says NOT_FOUND: when the answer is absent (it should) and when
// the answer is present (it should not).
function abstention(data, {corpus}) {
  const arms = armOrder(data, corpus);
  const rows = answered(data, {corpus, questions: ["answerable", "unanswerable"]});
  const pairs = arms.map((arm) => ({arm,
    absent: rows.find((r) => r.arm === arm && r.questions === "unanswerable")?.abstained,
    present: rows.find((r) => r.arm === arm && r.questions === "answerable")?.abstained}));
  const draw = (width) => Plot.plot({
    ...base, width, height: 64 + arms.length * 26, marginLeft: 240, marginRight: 30,
    marginBottom: 46,
    x: {domain: [0, 1], grid: true, label: "Share of questions answered NOT_FOUND"},
    y: {domain: arms, label: null, tickFormat: label, tickSize: 0},
    marks: [
      Plot.link(pairs, {y1: "arm", y2: "arm", x1: "present", x2: "absent", stroke: MUTED,
        strokeWidth: 2}),
      Plot.dot(rows, {y: "arm", x: "abstained", ...ring,
        fill: (r) => (r.questions === "unanswerable" ? SERIES[0] : SERIES[1]),
        channels: {Questions: (r) => `${r.n} ${r.questions}`},
        tip: {format: {y: false, x: (v) => fmt.share(v)}}}),
    ],
  });
  draw.minWidth = 600;
  draw.legend = [{label: "The vault does not hold the answer (abstaining is right)", color: SERIES[0], shape: "dot"},
    {label: "The vault holds the answer (abstaining is a miss)", color: SERIES[1], shape: "dot"}];
  return draw;
}

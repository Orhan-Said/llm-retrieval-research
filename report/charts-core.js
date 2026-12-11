// Shared pieces for every chart on the report page: theme tokens, a legend, and a
// frame that sizes the plot to its container. Charts are drawn with Observable Plot
// from data.json; no number is written in this file.

const data = JSON.parse(document.getElementById("report-data").textContent);
const label = (key) => data.labels[key] ?? key;

const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)",
  "var(--series-4)", "var(--series-5)"];
const MUTED = "var(--mark-muted)";
const SURFACE = "var(--surface)";

const base = {
  style: {background: "transparent", color: "var(--ink-2)", fontFamily: "inherit",
    fontSize: "12px", overflow: "visible"},
};

const fmt = {
  share: (v) => (v == null ? "" : v.toFixed(3)),
  signed: (v) => (v == null ? "" : `${v > 0 ? "+" : ""}${v.toFixed(3)}`),
  ms: (v) => (v == null ? "" : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)),
  seconds: (v) => (v == null ? "" : v >= 10 ? v.toFixed(0) : v.toFixed(2)),
  mb: (v) => (v == null ? "" : v.toFixed(0)),
  usd: (v) => (v == null ? "" : v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(3)}`),
};

// A legend is plain HTML above the plot: a swatch that mirrors the mark, then the name
// in the text colour. Names come from data, so they are set with textContent.
function legend(items) {
  const list = document.createElement("ul");
  list.className = "legend";
  for (const item of items) {
    const row = document.createElement("li");
    const key = document.createElement("span");
    key.className = `key key-${item.shape ?? "line"}`;
    key.style.setProperty("--key", item.color);
    const name = document.createElement("span");
    name.textContent = item.label;
    row.append(key, name);
    list.append(row);
  }
  return list;
}

// Draws `draw(width)` into the figure's .plot box and redraws when the box changes
// width, so a chart never overflows its column and never needs a fixed pixel size.
function mount(figure, draw, items) {
  const box = figure.querySelector(".plot");
  const paint = () => {
    const width = Math.max(box.clientWidth, draw.minWidth ?? 320);
    const plot = draw(width);
    plot.setAttribute("role", "img");
    box.replaceChildren(...(items ? [legend(items)] : []), plot);
    const hint = figure.querySelector(".scroll-hint");
    if (hint) hint.hidden = width <= box.clientWidth + 1;
    figure.dataset.drawn = "true";
  };
  paint();
  let last = box.clientWidth;
  new ResizeObserver(() => {
    if (Math.abs(box.clientWidth - last) > 8) {
      last = box.clientWidth;
      paint();
    }
  }).observe(box);
}

const by = (rows, where) =>
  rows.filter((r) => Object.entries(where).every(([k, v]) =>
    Array.isArray(v) ? v.includes(r[k]) : r[k] === v));

// Dot with a 2px ring in the surface colour, so overlapping marks stay separate.
const ring = {r: 4.5, stroke: SURFACE, strokeWidth: 2};

// Label positions for line ends that would otherwise sit on top of each other. Works in
// the scale's own space (log or linear): labels keep their order and are pushed apart
// until each is at least `gap` pixels from the next.
function dodge(points, {log, domain, height, gap = 15}) {
  const to = (v) => (log ? Math.log(v) : v);
  const from = (v) => (log ? Math.exp(v) : v);
  const step = ((to(domain[1]) - to(domain[0])) * gap) / height;
  const sorted = [...points].sort((a, b) => a.value - b.value);
  let last = -Infinity;
  return sorted.map((point) => {
    last = Math.max(to(point.value), last + step);
    return {...point, at: from(last)};
  });
}

import { expect, test, type Page, type TestInfo } from "@playwright/test";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const PAGE = `file://${path.resolve(here, "../../results/report/index.html")}`;
const SUMMARY = path.resolve(here, "../../results/summary");

/** One cell of a summary CSV, read from disk and not from the page. None of the columns
 *  matched on holds a comma, so a plain split is enough. */
function summaryText(file: string, column: string, where: Record<string, string>): string {
  const [head, ...lines] = readFileSync(path.join(SUMMARY, file), "utf8").trim().split("\n");
  const names = head.split(",");
  const found = lines.map((line) => line.split(","))
    .filter((cells) => Object.entries(where).every(([k, v]) => cells[names.indexOf(k)] === v));
  expect(found.length, `${file} ${JSON.stringify(where)}`).toBe(1);
  return found[0][names.indexOf(column)];
}

const summaryValue = (file: string, column: string, where: Record<string, string>): number =>
  Number(summaryText(file, column, where));

async function open(page: Page): Promise<string[]> {
  const problems: string[] = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(String(error)));
  await page.goto(PAGE, { waitUntil: "networkidle" });
  return problems;
}

test("every chart is drawn and nothing is logged as an error", async ({ page }) => {
  const problems = await open(page);
  const states = await page.locator("figure[data-chart]").evaluateAll((figures) =>
    figures.map((f) => `${(f as HTMLElement).dataset.chart}: ${(f as HTMLElement).dataset.drawn}`));
  expect(states.length).toBeGreaterThanOrEqual(7);
  expect(states.filter((state) => !state.endsWith(": true"))).toEqual([]);
  expect(await page.locator("figure[data-chart] .plot svg").count()).toBe(states.length);
  expect(problems).toEqual([]);
});

test("every chart has a table view with rows", async ({ page }) => {
  await open(page);
  const rows = await page.locator("figure[data-chart]").evaluateAll((figures) =>
    figures.map((f) => f.querySelectorAll("details.table-view tbody tr").length));
  expect(rows.length).toBeGreaterThanOrEqual(7);
  expect(Math.min(...rows)).toBeGreaterThanOrEqual(2);
});

test("every citation points at a listed source, and every source has a link", async ({ page }) => {
  await open(page);
  const { cited, listed, links } = await page.evaluate(() => ({
    cited: [...new Set([...document.querySelectorAll(".cite a")].map((a) => a.getAttribute("href")!.slice(1)))],
    listed: [...document.querySelectorAll(".sources li")].map((li) => li.id),
    links: [...document.querySelectorAll(".sources li a")].map((a) => (a as HTMLAnchorElement).href),
  }));
  expect(cited.length).toBeGreaterThanOrEqual(15);
  expect(cited.filter((id) => !listed.includes(id))).toEqual([]);
  expect(listed.filter((id) => !cited.includes(id))).toEqual([]);
  expect(links.length).toBe(listed.length);
  expect(links.filter((href) => !href.startsWith("https://"))).toEqual([]);
});

test("hovering a mark shows its values", async ({ page }) => {
  await open(page);
  const figure = page.locator('figure[data-chart="qualityByType"]').first();
  await figure.scrollIntoViewIfNeeded();
  const dot = figure.locator('svg g[aria-label="dot"] circle').first();
  const box = (await dot.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  const tip = figure.locator('svg g[aria-label="tip"]');
  await expect(tip).toContainText("Method");
  await expect(tip).toContainText("Interval");
});

test("each line of the vault-size chart runs from the smallest vault to the largest", async ({ page }) => {
  await open(page);
  const paths = await page.locator('figure[data-chart="qualityBySize"] svg g[aria-label="line"] path')
    .evaluateAll((nodes) => nodes.map((node) => node.getAttribute("d") ?? ""));
  expect(paths.length).toBeGreaterThan(8);
  for (const d of paths) {
    const xs = [...d.matchAll(/[ML](-?[\d.]+),/g)].map((match) => Number(match[1]));
    expect(xs.length, d).toBe(3);
    expect(xs[0] < xs[1] && xs[1] < xs[2], d).toBe(true);
  }
});

test("the tuned builds are drawn dashed, as the legend says, and the default builds solid", async ({ page }) => {
  await open(page);
  const figure = page.locator('figure[data-chart="annTradeoff"]');
  await expect(figure).toContainText("Tuned build");
  // One group per mark and, inside it, one per panel, which carries the dash pattern.
  const dashes = await figure.locator('svg g[aria-label="line"] > g')
    .evaluateAll((nodes) => nodes.map((node) => node.getAttribute("stroke-dasharray")));
  expect(dashes.filter((dash) => dash === "5 4").length).toBeGreaterThan(0);
  expect(dashes.filter((dash) => !dash).length).toBeGreaterThan(0);
});

test("keyword search gets one neutral dot in the embedding-model charts", async ({ page }) => {
  await open(page);
  const figures = page.locator('figure[data-chart="embedderPair"]');
  expect(await figures.count()).toBeGreaterThan(0);
  for (const figure of await figures.all()) {
    await expect(figure).toContainText("Keyword search, which uses no embedding model");
    const rows = await figure.locator('svg g[aria-label="y-axis tick label"] text').count();
    // Every method but keyword search has two dots.
    expect(await figure.locator('svg g[aria-label="dot"] circle').count()).toBe(rows * 2 - 1);
  }
});

test("a plotted dot and its table row show the value in the summary file", async ({ page }) => {
  await open(page);
  const expected = summaryValue("retrieval.csv", "recall@5", { corpus: "vault-S",
    embedder: "bge-base", method: "hybrid_rerank", questions: "all" }).toFixed(3);
  const figure = page.locator('figure[data-chart="qualityByType"]').first();
  await figure.scrollIntoViewIfNeeded();
  // The chart: hover each dot of the first panel (all questions) and read its tooltip.
  const dots = figure.locator('svg g[aria-label="dot"] > g').first().locator("circle");
  const tips: string[] = [];
  for (let i = 0; i < await dots.count(); i++) {
    const box = (await dots.nth(i).boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    tips.push((await figure.locator('svg g[aria-label="tip"]').textContent()) ?? "");
  }
  const tip = tips.filter((text) => text.includes("Hybrid + reranker"));
  expect(tip.length).toBe(1);
  expect(tip[0]).toContain(expected);
  // The table twin, which the page builder writes without the chart code.
  const row = figure.locator("details.table-view table").first()
    .locator("tbody tr", { hasText: "Hybrid + reranker" });
  await expect(row.locator("td").nth(2)).toContainText(expected);
});

test("the cost chart keeps every dot inside its axes and its names apart", async ({ page }) => {
  await open(page);
  const figure = page.locator('figure[data-chart="costVsQuality"]');
  await figure.scrollIntoViewIfNeeded();
  const drawn = await figure.locator(".plot svg").evaluate((svg) => {
    const frame = svg.getBoundingClientRect();
    const box = (element: Element) => {
      const b = element.getBoundingClientRect();
      return { left: b.left - frame.left, right: b.right - frame.left,
        top: b.top - frame.top, bottom: b.bottom - frame.top };
    };
    const all = (selector: string) => [...svg.querySelectorAll(selector)].map(box);
    return { width: frame.width, height: frame.height,
      names: all('g[aria-label="text"] text'), dots: all('g[aria-label="dot"] circle'),
      grid: all('g[aria-label="y-grid"] line') };
  });
  expect(drawn.names.length).toBeGreaterThan(0);
  expect(drawn.grid.length).toBeGreaterThan(0);
  // The horizontal grid lines span the plot area, so they give its left and right edge.
  const left = Math.min(...drawn.grid.map((line) => line.left));
  const right = Math.max(...drawn.grid.map((line) => line.right));
  for (const dot of drawn.dots) {
    const centre = (dot.left + dot.right) / 2;
    expect(centre).toBeGreaterThanOrEqual(left);
    expect(centre).toBeLessThanOrEqual(right);
  }
  for (const name of drawn.names) {
    expect(name.left).toBeGreaterThanOrEqual(0);
    expect(name.right).toBeLessThanOrEqual(drawn.width);
    expect(name.top).toBeGreaterThanOrEqual(0);
    expect(name.bottom).toBeLessThanOrEqual(drawn.height);
  }
  const overlapping = drawn.names.flatMap((a, i) => drawn.names.slice(i + 1).filter((b) =>
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom));
  expect(overlapping).toEqual([]);
});

test("the chart libraries are pinned by version and by hash", async ({ page }) => {
  await open(page);
  const scripts = await page.locator("script[src]").evaluateAll((tags) => tags.map((tag) => ({
    src: tag.getAttribute("src")!, integrity: tag.getAttribute("integrity") ?? "",
    crossorigin: tag.getAttribute("crossorigin") })));
  expect(scripts.map((s) => s.src)).toEqual([
    "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js",
    "https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6.17/dist/plot.umd.min.js"]);
  expect(scripts.every((s) => /^sha256-[A-Za-z0-9+/]{43}=$/.test(s.integrity))).toBe(true);
  expect(scripts.every((s) => s.crossorigin === "anonymous")).toBe(true);
  // A wrong hash would have blocked the library: both globals exist only if the bytes matched.
  expect(await page.evaluate(() => [typeof (window as any).d3, typeof (window as any).Plot]))
    .toEqual(["object", "object"]);
});

for (const width of [360, 390, 400, 820, 1280]) {
  test(`the page does not scroll sideways at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await open(page);
    const overflow = await page.evaluate(() =>
      document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBe(0);
  });
}

test("opening every table view on a phone does not widen the page", async ({ page }) => {
  await page.setViewportSize({ width: 400, height: 900 });
  await open(page);
  const opened = await page.evaluate(() => {
    const views = [...document.querySelectorAll("details.table-view")] as HTMLDetailsElement[];
    for (const view of views) view.open = true;
    return views.length;
  });
  expect(opened).toBeGreaterThan(10);
  await page.waitForTimeout(300);
  const widest = await page.evaluate(() =>
    Math.max(...[...document.querySelectorAll("figure")].map((f) => f.getBoundingClientRect().width)));
  expect(widest).toBeLessThanOrEqual(400);
  const overflow = await page.evaluate(() =>
    document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBe(0);
});

test("a chart wider than a phone says so, and a chart that fits does not", async ({ page }) => {
  await page.setViewportSize({ width: 400, height: 900 });
  await open(page);
  const wide = page.locator('figure[data-chart="annTradeoff"]');
  await expect(wide.locator(".scroll-hint")).toBeVisible();
  expect(await wide.locator(".plot").evaluate((box) => box.scrollWidth > box.clientWidth)).toBe(true);
  await page.setViewportSize({ width: 1280, height: 900 });
  await expect(wide.locator(".scroll-hint")).toBeHidden();
});

test("the dark theme has its own palette", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await open(page);
  const colours = await page.evaluate(() => {
    const style = getComputedStyle(document.documentElement);
    return { page: getComputedStyle(document.body).backgroundColor,
      series: style.getPropertyValue("--series-1").trim() };
  });
  expect(colours).toEqual({ page: "rgb(17, 18, 20)", series: "#338ced" });
});

test("a viewer's explicit light theme wins over a dark system setting", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await open(page);
  await page.evaluate(() => document.documentElement.setAttribute("data-theme", "light"));
  expect(await page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe("rgb(242, 244, 246)");
});

// The follow-up charts take their rows from the figure's args. These checks put figures
// with known rows into a copy of the built page, ahead of its chart script, so the
// page's own code draws them.
const FOREST = { margin: 0.05, rows: [
  { label: "A long comparison that has to wrap on a phone", diff: 0.064, low: 0.02, high: 0.11, n: 180, group: "First", note: "paired" },
  { label: "A long comparison that has to wrap on a phone", diff: 0.01, low: -0.03, high: 0.04, n: 180, group: "Second" },
  { label: "Another comparison", diff: -0.004, low: -0.02, high: 0.009, n: 150, group: "First" },
  { label: "Another comparison", diff: null, low: -0.1, high: 0.1, n: 150, group: "Second" },
] };
const SHARES = { reference: [{ value: 0.8, label: "A bar at 0.80" }], rows: [
  { label: "One", value: 0.25, low: 0.1, high: 0.4, n: 40 },
  { label: "Two", value: 0.5, n: 40, mark: "ring" },
  { label: "Three", value: 0.875, low: 0.8, high: 0.95, n: 40, note: "a note" },
  { label: "Four", value: null, n: 40 },
] };

async function openWith(page: Page, info: TestInfo, figures: [string, string, object][]): Promise<string[]> {
  const attr = (args: object) => JSON.stringify(args).replace(/&/g, "&amp;").replace(/'/g, "&#39;");
  const html = figures.map(([id, chart, args]) => `<figure id="${id}" data-chart="${chart}" data-args='${attr(args)}'>`
    + `<h4>${id}</h4><p class="scroll-hint" hidden>Scroll</p><div class="plot"></div></figure>`).join("");
  const page_html = readFileSync(fileURLToPath(PAGE), "utf8");
  const anchor = "<script>\n(() => {";
  expect(page_html).toContain(anchor);
  const file = info.outputPath("followups.html");
  writeFileSync(file, page_html.replace(anchor, html + anchor));
  const problems: string[] = [];
  page.on("pageerror", (error) => problems.push(String(error)));
  await page.goto(`file://${file}`, { waitUntil: "networkidle" });
  return problems;
}

/** Hover every dot of a figure and return each tooltip's text, one line per field.
 *  Each hover must open exactly one tooltip, even where a ring and a filled dot sit close
 *  together. */
async function tooltips(page: Page, figure: ReturnType<Page["locator"]>): Promise<string[]> {
  await figure.scrollIntoViewIfNeeded();
  const dots = figure.locator('svg g[aria-label="dot"] circle');
  const tips: string[] = [];
  for (let i = 0; i < await dots.count(); i++) {
    const box = (await dots.nth(i).boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    const shown = (await figure.locator('svg g[aria-label="tip"]').allTextContents()).filter(Boolean);
    expect(shown.length, `tooltips open over dot ${i}`).toBe(1);
    tips.push(shown[0].replace(/\u200b/g, "\n").replace(/[ \t]+/g, " "));
  }
  return tips;
}

/** The lines of each y-axis tick label of a figure, in order. */
const tickLines = (figure: ReturnType<Page["locator"]>) => figure
  .locator('svg g[aria-label="y-axis tick label"] text').evaluateAll((texts) => texts.map((t) => {
    const lines = [...t.querySelectorAll("tspan")].map((s) => s.textContent ?? "");
    return lines.length ? lines : [t.textContent ?? ""];
  }));

const xTicks = (figure: ReturnType<Page["locator"]>) => figure
  .locator('svg g[aria-label="x-axis tick label"] text').allTextContents();

test("the follow-up charts draw one mark per row with a value", async ({ page }, info) => {
  const problems = await openWith(page, info, [["forest", "rowForest", FOREST], ["shares", "rowShares", SHARES]]);
  expect(problems).toEqual([]);
  for (const [id, rows] of [["forest", FOREST.rows], ["shares", SHARES.rows]] as const) {
    const figure = page.locator(`#${id}`);
    await expect(figure).toHaveAttribute("data-drawn", "true");
    const drawn = (rows as { diff?: number | null; value?: number | null }[])
      .filter((r) => (r.diff ?? r.value) != null).length;
    expect(await figure.locator('svg g[aria-label="dot"] circle').count()).toBe(drawn);
  }
  // Two rows of the forest have their whole interval inside the margin.
  expect(await page.locator("#forest svg").getByText("(inside the margin)").count()).toBe(2);
  await expect(page.locator("#forest .legend")).toContainText("Equivalence margin, ±0.050");
  await expect(page.locator("#forest .legend")).toContainText("Interval excludes zero");
  await expect(page.locator("#forest .legend")).toContainText("Interval includes zero");
  await expect(page.locator("#shares svg")).toContainText("A bar at 0.80");
});

test("hovering a follow-up mark shows the row's values", async ({ page }, info) => {
  await openWith(page, info, [["forest", "rowForest", FOREST], ["shares", "rowShares", SHARES]]);
  const forest = await tooltips(page, page.locator("#forest"));
  const first = forest.filter((tip) => tip.includes("Group First") && tip.includes("+0.064"));
  expect(first.length).toBe(1);
  for (const field of ["Difference +0.064", "95% interval +0.020 to +0.110", "n 180",
    "Note paired", "Inside the margin no"]) expect(first[0]).toContain(field);
  const shares = await tooltips(page, page.locator("#shares"));
  expect(shares.length).toBe(3);
  const three = shares.filter((tip) => tip.includes("Value 0.875"));
  expect(three.length).toBe(1);
  for (const field of ["Item Three", "95% interval 0.800 to 0.950", "n 40", "Note a note"]) {
    expect(three[0]).toContain(field);
  }
  // A row without an interval has no interval line in its tooltip.
  expect(shares.find((tip) => tip.includes("Value 0.500"))).not.toContain("95% interval");
});

test("a follow-up chart with no rows shows its fallback text", async ({ page }, info) => {
  await openWith(page, info, [["forest", "rowForest", { rows: [] }],
    ["shares", "rowShares", { rows: [{ label: "None", value: null }] }]]);
  for (const id of ["forest", "shares"]) {
    await expect(page.locator(`#${id}`)).toHaveAttribute("data-drawn", "error");
    await expect(page.locator(`#${id} .plot`)).toContainText("no row with a value");
  }
});

test("the router figure plots the values in its table view", async ({ page }) => {
  await open(page);
  // Another part's share chart names MuSiQue too, so the router's is picked by its groups.
  const figure = page.locator(`figure[data-chart="rowShares"][data-args*='"groupName": "Router"']`)
    .filter({ hasText: "MuSiQue" });
  await expect(figure).toHaveCount(1);
  const table = figure.locator("details.table-view tbody tr");
  const rows = await table.evaluateAll((trs) => trs.map((tr) =>
    [...tr.querySelectorAll("td")].map((td) => td.textContent!.trim())));
  expect(rows.length).toBe(6);
  expect(await figure.locator('svg g[aria-label="dot"] circle').count()).toBe(rows.length);
  const tips = await tooltips(page, figure);
  // Every table row has a mark whose tooltip shows its router, measure, value and interval.
  for (const [router, measure, value, low, high, n] of rows) {
    const match = tips.filter((tip) => tip.includes(`Router ${router}`) && tip.includes(measure)
      && tip.includes(`Value ${value}`));
    expect(match.length, `${router} ${measure}`).toBe(1);
    expect(match[0]).toContain(`95% interval ${low} to ${high}`);
    expect(match[0]).toContain(`Out of ${n}`);
  }
  // And the classifier's MuSiQue share is the one in the summary file.
  const share = rows.find(([router, measure]) => router === "Classifier" && measure.includes("MuSiQue"))!;
  expect(share[2]).toBe(summaryValue("next_router__routing.csv", "fp_rate", { corpus: "musique",
    router: "classifier", primary: "True", target: "sql_friendly" }).toFixed(3));
});

test("a forest's legend names only the marks it draws, and a row's tag sits under its label", async ({ page }, info) => {
  const clear = { rows: [
    { label: "Up", diff: 0.2, low: 0.05, high: 0.35, n: 13, tag: "rule: not raised" },
    { label: "Down", diff: -0.1, low: -0.15, high: -0.05, n: 40 },
  ] };
  const problems = await openWith(page, info, [["clear", "rowForest", clear]]);
  expect(problems).toEqual([]);
  const legend = page.locator("#clear .legend");
  await expect(legend).toContainText("Interval excludes zero");
  await expect(legend).not.toContainText("Interval includes zero");
  const ticks = await page.locator('#clear svg g[aria-label="y-axis tick label"] text')
    .evaluateAll((texts) => texts.map((t) => {
      const lines = [...t.querySelectorAll("tspan")].map((s) => s.textContent);
      return lines.length ? lines : [t.textContent];
    }));
  expect(ticks).toEqual([["Up", "(rule: not raised)"], ["Down"]]);
});

test("the link_rank forest writes each alias row's rule outcome from the decisions table", async ({ page }) => {
  await open(page);
  const figure = page.locator('figure[data-chart="rowForest"]').filter({ hasText: "Link sentence minus link expansion" });
  await expect(figure).toHaveCount(1);
  const tags = await figure.locator('svg g[aria-label="y-axis tick label"] text').evaluateAll((texts) =>
    texts.map((t) => [...t.querySelectorAll("tspan")].map((s) => s.textContent ?? ""))
      .filter((lines) => lines.some((line) => line.startsWith("(rule:"))));
  const expected = ["vault-S", "vault-L", "vault-XL"].map((corpus) => [`Vault ${corpus.slice(6)}`,
    `(rule: ${summaryText("next_link_rank__decisions.csv", "outcome", { corpus, method: "link_context",
      baseline: "graph_expand", rule: "alias_raised" })})`]);
  expect(tags).toEqual(expected);
});

test("a forest's intervalName heads the interval in its tooltip, and digits sets its decimals", async ({ page }, info) => {
  const named = { ...FOREST, intervalName: "97.5% interval", digits: 4 };
  const shares = { ...SHARES, intervalName: "90% interval" };
  const problems = await openWith(page, info, [["named", "rowForest", named], ["shares", "rowShares", shares]]);
  expect(problems).toEqual([]);
  const tips = await tooltips(page, page.locator("#named"));
  const first = tips.filter((tip) => tip.includes("Group First") && tip.includes("+0.0640"));
  expect(first.length).toBe(1);
  expect(first[0]).toContain("97.5% interval +0.0200 to +0.1100");
  expect(first[0]).toContain("Difference +0.0640");
  for (const tip of tips) expect(tip).not.toContain("95% interval");
  const shareTips = await tooltips(page, page.locator("#shares"));
  expect(shareTips.find((tip) => tip.includes("Value 0.875"))).toContain("90% interval 0.800 to 0.950");
  for (const tip of shareTips) expect(tip).not.toContain("95% interval");
});

test("a one-sided forest tags a row by its low end only", async ({ page }, info) => {
  const rows = [
    { label: "Low end in, high end far out", diff: 0.09, low: -0.02, high: 0.2, n: 50 },
    { label: "Low end out, high end in", diff: -0.03, low: -0.06, high: 0.01, n: 50 },
    { label: "Low end on the margin", diff: 0.0, low: -0.05, high: 0.04, n: 50 },
  ];
  const problems = await openWith(page, info, [["low", "rowForest", { rows, margin: 0.05, side: "low" }],
    ["both", "rowForest", { rows, margin: 0.05 }]]);
  expect(problems).toEqual([]);
  const ticks = (id: string) => page.locator(`#${id} svg g[aria-label="y-axis tick label"] text`)
    .evaluateAll((texts) => texts.map((t) => {
      const lines = [...t.querySelectorAll("tspan")].map((s) => s.textContent);
      return lines.length ? lines : [t.textContent];
    }));
  // One-sided: only the low end is read, and a low end on -margin itself does not clear it.
  expect(await ticks("low")).toEqual([["Low end in, high end far out", "(low end above the margin)"],
    ["Low end out, high end in"], ["Low end on the margin"]]);
  // Two-sided, the same rows: the first fails on its high end, the third is inside.
  expect(await ticks("both")).toEqual([["Low end in, high end far out"], ["Low end out, high end in"],
    ["Low end on the margin", "(inside the margin)"]]);
  const legend = page.locator("#low .legend");
  await expect(legend).toContainText("Margin at -0.050, read by the low end only");
  await expect(legend).not.toContainText("Equivalence margin");
  // No band for a one-sided rule: one dashed rule at -margin instead.
  expect(await page.locator('#low svg g[aria-label="rect"]').count()).toBe(0);
  expect(await page.locator('#both svg g[aria-label="rect"]').count()).toBe(1);
  expect(await page.locator('#low svg g[aria-label="rule"][stroke-dasharray]').count()).toBe(1);
  const tips = await tooltips(page, page.locator("#low"));
  const first = tips.filter((tip) => tip.includes("Low end in, high end far out"));
  expect(first.length).toBe(1);
  expect(first[0]).toContain("Low end above the margin yes");
  expect(first[0]).not.toContain("Inside the margin");
  expect(tips.find((tip) => tip.includes("Low end on the margin"))).toContain("Low end above the margin no");
});

test("a one-sided forest without a margin, or with an unknown side, shows its fallback text", async ({ page }, info) => {
  const rows = [{ label: "One", diff: 0.01, low: -0.01, high: 0.03 }];
  await openWith(page, info, [["nomargin", "rowForest", { rows, side: "low" }],
    ["badside", "rowForest", { rows, margin: 0.05, side: "high" }]]);
  for (const id of ["nomargin", "badside"]) {
    await expect(page.locator(`#${id}`)).toHaveAttribute("data-drawn", "error");
  }
  await expect(page.locator("#nomargin .plot")).toContainText("needs args.margin");
  await expect(page.locator("#badside .plot")).toContainText('must be "both" or "low"');
});

test("the pg_bm25 H1 and H3 figures draw the decision interval and tag every row with the decisions table's verdict", async ({ page }) => {
  await open(page);
  const sizes = ["S", "L", "XL"];
  const extensions = [["pg_textsearch", "pg_textsearch"], ["paradedb", "ParadeDB"]];
  const signed4 = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(4)}`;
  for (const [hyp, title] of [["H1", "H1: recall@5 of each extension"], ["H3", "H3: recall@5 of each one-statement"]]) {
    const figure = page.locator('figure[data-chart="rowForest"]').filter({ hasText: title });
    await expect(figure).toHaveCount(1);
    await expect(figure).toHaveAttribute("data-drawn", "true");
    const margin = JSON.parse((await figure.getAttribute("data-args"))!).margin as number;
    const pair = (s: string, subject: string) => {
      const a = summaryText("next_pg_bm25__decisions.csv", "a", { hypothesis: hyp, subject });
      const b = summaryText("next_pg_bm25__decisions.csv", "b", { hypothesis: hyp, subject });
      const where = { size: s, metric: "recall@5", group: "all", a, b };
      return (column: string) => summaryValue("next_pg_bm25__pairs.csv", column, where);
    };
    // Every row carries the verdict of the decisions table, and a failing row the end
    // that is past the margin with its value.
    const ticks = (await tickLines(figure)).filter((lines) => lines[0] !== "");
    const expected = sizes.flatMap((s) => extensions.map(([subject, name]) => {
      const passes = summaryText("next_pg_bm25__decisions.csv", `decision_${s}`, { hypothesis: hyp, subject });
      expect(["True", "False"]).toContain(passes);
      const value = pair(s, subject);
      const low = value("decision_low");
      const high = value("decision_high");
      const lowOut = hyp === "H3" ? low <= -margin : low < -margin;
      const highOut = hyp === "H1" && high > margin;
      expect(passes === "True", `${hyp} ${s} ${name}`).toBe(!lowOut && !highOut);
      const tag = passes === "True" ? "(pass)" : lowOut && highOut ? "(fail, both ends)"
        : lowOut ? `(fail, low end ${signed4(low)})` : `(fail, high end ${signed4(high)})`;
      return [name, tag];
    }));
    expect(ticks.map(([name, ...tag]) => [name, tag.join(" ")])).toEqual(expected);
    // The margin is on the axis: both sides for H1, the low side only for H3.
    const marks = await xTicks(figure);
    expect(marks).toContain(`-${margin}`);
    if (hyp === "H1") expect(marks).toContain(`+${margin}`);
    else expect(marks).not.toContain(`+${margin}`);
    // Every dot's tooltip shows the pairs row's difference and its decision interval.
    const tips = await tooltips(page, figure);
    expect(tips.length).toBe(6);
    for (const s of sizes) {
      for (const [subject, name] of extensions) {
        const value = pair(s, subject);
        const match = tips.filter((tip) => tip.includes(`Size Vault ${s}`) && tip.includes(`Extension ${name}`));
        expect(match.length, `${hyp} ${s} ${name}`).toBe(1);
        expect(match[0]).toContain(`Difference in recall@5 ${signed4(value("diff"))}`);
        expect(match[0]).toContain(`${value("decision_level") * 100}% interval ${signed4(value("decision_low"))} to ${signed4(value("decision_high"))}`);
        expect(match[0]).toContain(`Questions ${value("n")}`);
      }
    }
    // The table view writes the same numbers as the tooltips, digit for digit.
    const table = await figure.locator("details.table-view tbody tr").evaluateAll((trs) => trs.map((tr) =>
      [...tr.querySelectorAll("td")].map((td) => td.textContent!.trim())));
    expect(table.length).toBe(6);
    for (const [size, name, diff, low, high] of table) {
      const match = tips.filter((tip) => tip.includes(`Size ${size}`) && tip.includes(`Extension ${name}`));
      expect(match.length, `${hyp} ${size} ${name}`).toBe(1);
      expect(match[0]).toContain(`Difference in recall@5 ${diff}`);
      expect(match[0]).toContain(`interval ${low} to ${high}`);
    }
  }
});

test("a forest with marginTags all tags every row, and marginTicks puts the margin on the axis", async ({ page }, info) => {
  const rows = [
    { label: "Inside", diff: 0.0, low: -0.02, high: 0.02, n: 50 },
    { label: "High end out", diff: 0.02, low: -0.01, high: 0.0502, n: 50 },
    { label: "Low end out", diff: -0.02, low: -0.0613, high: 0.01, n: 50 },
    { label: "Both ends out", diff: 0.0, low: -0.07, high: 0.07, n: 50 },
  ];
  const tagged = { rows, margin: 0.05, marginTags: "all", marginTicks: true, digits: 4 };
  const low = { rows, margin: 0.05, side: "low", marginTags: "all", marginTicks: true, digits: 4 };
  const plain = { rows, margin: 0.05 };
  const problems = await openWith(page, info, [["tagged", "rowForest", tagged], ["low", "rowForest", low],
    ["plain", "rowForest", plain]]);
  expect(problems).toEqual([]);
  const flat = async (id: string) => (await tickLines(page.locator(`#${id}`))).map((lines) => lines.join(" "));
  expect(await flat("tagged")).toEqual(["Inside (pass)", "High end out (fail, high end +0.0502)",
    "Low end out (fail, low end -0.0613)", "Both ends out (fail, both ends)"]);
  // One-sided, only the low end is read: a high end past +margin does not fail a row.
  expect(await flat("low")).toEqual(["Inside (pass)", "High end out (pass)",
    "Low end out (fail, low end -0.0613)", "Both ends out (fail, low end -0.0700)"]);
  // The default tags only the passing rows and keeps the axis at its ends and zero.
  expect(await flat("plain")).toEqual(["Inside (inside the margin)", "High end out", "Low end out", "Both ends out"]);
  expect(await xTicks(page.locator("#tagged"))).toEqual(["-0.08", "-0.05", "0", "+0.05", "+0.08"]);
  expect(await xTicks(page.locator("#low"))).toEqual(["-0.08", "-0.05", "0", "+0.08"]);
  expect(await xTicks(page.locator("#plain"))).toEqual(["-0.08", "0", "+0.08"]);
});

test("a forest's marginTags and marginTicks need a margin, and marginTags takes pass or all", async ({ page }, info) => {
  const rows = [{ label: "One", diff: 0.01, low: -0.01, high: 0.03 }];
  await openWith(page, info, [["notags", "rowForest", { rows, marginTags: "all" }],
    ["noticks", "rowForest", { rows, marginTicks: true }],
    ["badtags", "rowForest", { rows, margin: 0.05, marginTags: "fail" }]]);
  for (const id of ["notags", "noticks", "badtags"]) {
    await expect(page.locator(`#${id}`)).toHaveAttribute("data-drawn", "error");
  }
  await expect(page.locator("#notags .plot")).toContainText('marginTags "all" needs args.margin');
  await expect(page.locator("#noticks .plot")).toContainText("marginTicks needs args.margin");
  await expect(page.locator("#badtags .plot")).toContainText('must be "pass" or "all"');
});

test("a ring and a filled dot close together open one tooltip, the nearer one's", async ({ page }, info) => {
  const forest = { rows: [
    { label: "Same", diff: 0.03, low: 0.01, high: 0.05, n: 10, group: "First" },
    { label: "Same", diff: 0.031, low: -0.01, high: 0.07, n: 10, group: "Second" },
  ] };
  const shares = { rows: [
    { label: "Ring", value: 0.5, n: 10, mark: "ring" },
    { label: "Dot", value: 0.51, n: 10 },
  ] };
  const problems = await openWith(page, info, [["forest", "rowForest", forest], ["shares", "rowShares", shares]]);
  expect(problems).toEqual([]);
  const forestTips = await tooltips(page, page.locator("#forest"));
  expect(forestTips.length).toBe(2);
  expect(forestTips.filter((tip) => tip.includes("Group First")).length).toBe(1);
  expect(forestTips.filter((tip) => tip.includes("Group Second")).length).toBe(1);
  const shareTips = await tooltips(page, page.locator("#shares"));
  expect(shareTips.filter((tip) => tip.includes("Item Ring")).length).toBe(1);
  expect(shareTips.filter((tip) => tip.includes("Item Dot")).length).toBe(1);
});

// Write every chart of the built page as a PNG, for the README:
//   node tests/figures.mjs [out-dir] [page.html]
// The second argument points at another build of the page (a draft).
// The images come from the same page and the same data as the report, so the two cannot drift.
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const page_url = `file://${path.resolve(process.argv[3] ?? path.resolve(here, "../../results/report/index.html"))}`;
const out = process.argv[2] ?? path.resolve(here, "../../results/charts");
await mkdir(out, { recursive: true });

const browser = await chromium.launch();
const context = await browser.newContext({
  viewport: { width: 1180, height: 900 }, colorScheme: "light", deviceScaleFactor: 2,
});
const page = await context.newPage();
await page.goto(page_url, { waitUntil: "networkidle" });
await page.evaluate(() => document.fonts.ready);
const seen = new Map();
for (const figure of await page.locator("figure[data-chart]").all()) {
  const { chart, drawn } = await figure.evaluate((f) => ({ chart: f.dataset.chart, drawn: f.dataset.drawn }));
  if (drawn !== "true") throw new Error(`${chart} was not drawn`);
  const count = (seen.get(chart) ?? 0) + 1;
  seen.set(chart, count);
  const file = `${chart}-${count}.png`;
  await figure.screenshot({ path: path.join(out, file) });
  console.log(file, await figure.locator("h4").innerText());
}
await browser.close();

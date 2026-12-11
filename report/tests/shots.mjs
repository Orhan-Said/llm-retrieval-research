// Screenshots of the built page for a visual check: node tests/shots.mjs [out-dir]
import { chromium } from "@playwright/test";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const page_url = `file://${path.resolve(here, "../../results/report/index.html")}`;
const out = process.argv[2] ?? path.resolve(here, "../test-results/shots");
const views = [
  { name: "desktop-light", width: 1280, height: 900, colorScheme: "light" },
  { name: "desktop-dark", width: 1280, height: 900, colorScheme: "dark" },
  { name: "phone-light", width: 400, height: 800, colorScheme: "light" },
];

const browser = await chromium.launch();
for (const view of views) {
  const context = await browser.newContext({
    viewport: { width: view.width, height: view.height }, colorScheme: view.colorScheme,
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  const problems = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(String(e)));
  await page.goto(page_url, { waitUntil: "networkidle" });
  const figures = await page.locator("figure[data-chart]").evaluateAll((all) =>
    all.map((f) => `${f.dataset.chart}:${f.dataset.drawn}`));
  let index = 0;
  for (const figure of await page.locator("figure[data-chart]").all()) {
    await figure.screenshot({ path: path.join(out, `${view.name}-figure-${String(index++).padStart(2, "0")}.png`) });
  }
  await page.screenshot({ path: path.join(out, `${view.name}-top.png`) });
  console.log(view.name, figures.join(" "), problems.length ? `PROBLEMS: ${problems.join(" | ")}` : "no console errors");
  await context.close();
}
await browser.close();

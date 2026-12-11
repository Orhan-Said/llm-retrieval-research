import { expect, test, type Page } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// The judge calibration's grading sheet, opened from disk the way a grader opens it.
// A demo sheet (made-up answers) is built into a temporary folder first:
//   uv run python -m lrr.next.judge_cal.demo --out DIR
// It must make no request of any kind, break no rule of its own Content Security
// Policy, keep progress across a reload, and export and import exactly its own keys.

const here = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(here, "../..");
const KEYS = ["cards", "declared_blind", "grades", "schema", "sheet"];

function buildDemo(): string {
  const out = mkdtempSync(path.join(tmpdir(), "judge-cal-demo-"));
  execFileSync("uv", ["run", "python", "-m", "lrr.next.judge_cal.demo", "--out", out],
    { cwd: ROOT, env: { ...process.env, HF_HUB_OFFLINE: "1" }, stdio: "pipe" });
  const page = readdirSync(out).find((name) => name.endsWith(".html"));
  if (!page) throw new Error(`no sheet was built in ${out}`);
  return path.join(out, page);
}

const SHEET = buildDemo();
const URL_OF_SHEET = `file://${SHEET}`;

type Watch = { requests: string[]; blocked: string[]; problems: string[] };

async function open(page: Page): Promise<Watch> {
  const watch: Watch = { requests: [], blocked: [], problems: [] };
  await page.route(/^(https?|wss?):/, (route) => {
    watch.blocked.push(route.request().url());
    return route.abort();
  });
  page.on("request", (request) => {
    if (request.url() !== URL_OF_SHEET) watch.requests.push(request.url());
  });
  page.on("console", (message) => {
    if (message.type() === "error") watch.problems.push(message.text());
  });
  page.on("pageerror", (error) => watch.problems.push(String(error)));
  await page.addInitScript(() => {
    const seen: string[] = [];
    (window as unknown as { violations: string[] }).violations = seen;
    window.addEventListener("securitypolicyviolation", (event) => {
      seen.push(`${event.violatedDirective} ${event.blockedURI}`);
    });
  });
  await page.goto(URL_OF_SHEET);
  return watch;
}

async function violations(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { violations: string[] }).violations);
}

function pressed(page: Page, item: number, label: string) {
  return page.locator("#items li").nth(item).getByRole("button", { name: label });
}

test("a full pass makes no request and breaks no policy rule", async ({ page }) => {
  const watch = await open(page);
  const data = JSON.parse(readFileSync(SHEET, "utf8")
    .split('<script type="application/json" id="data">')[1].split("</script>")[0]);
  const total = data.cards.reduce((n: number, c: { items: unknown[] }) => n + c.items.length, 0);
  for (const card of data.cards) {
    for (let i = 0; i < card.items.length; i += 1) {
      await page.keyboard.press("1");
      await page.keyboard.press("ArrowDown");
    }
    await page.keyboard.press("ArrowRight");
  }
  await expect(page.locator("#progress")).toHaveText(`${total} of ${total} answers graded`);
  expect(watch.requests).toEqual([]);
  expect(watch.blocked).toEqual([]);
  expect(watch.problems).toEqual([]);
  expect(await violations(page)).toEqual([]);
});

test("labels survive a reload", async ({ page }) => {
  await open(page);
  await page.keyboard.press("1");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("2");
  await page.keyboard.press("ArrowRight");
  await page.reload();
  await expect(pressed(page, 0, "1 Full")).toHaveAttribute("aria-pressed", "true");
  await expect(pressed(page, 1, "2 Partial")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#progress")).toContainText("2 of ");
});

test("export holds exactly its keys, and import restores the labels", async ({ page, browser }) => {
  const watch = await open(page);
  await page.keyboard.press("1");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("2");
  const waiting = page.waitForEvent("download");
  await page.locator("#export").click();
  const download = await waiting;
  const file = await download.path();
  const exported = JSON.parse(readFileSync(file, "utf8"));
  expect(Object.keys(exported).sort()).toEqual(KEYS);
  expect(Object.keys(exported.grades)).toHaveLength(2);
  expect(JSON.parse(await page.locator("#exported").inputValue())).toEqual(exported);
  expect(watch.requests.filter((url) => !url.startsWith("blob:"))).toEqual([]);
  expect(await violations(page)).toEqual([]);

  const fresh = await browser.newContext();
  const other = await fresh.newPage();
  await open(other);
  await expect(pressed(other, 0, "1 Full")).toHaveAttribute("aria-pressed", "false");
  await other.locator("#import").setInputFiles(file);
  await expect(pressed(other, 0, "1 Full")).toHaveAttribute("aria-pressed", "true");
  await expect(pressed(other, 1, "2 Partial")).toHaveAttribute("aria-pressed", "true");
  await fresh.close();
});

test("the keys still grade after a checkbox is ticked", async ({ page }) => {
  await open(page);
  // Ticking a checkbox focuses it; the keys must not stop working because of that.
  await page.locator("#blind").click();
  await expect(page.locator("#blind")).toBeFocused();
  await page.keyboard.press("1");
  await expect(page.locator("#progress")).toContainText("1 of ");
  await page.locator("#flag").click();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("2");
  await expect(page.locator("#progress")).toContainText("2 of ");
  await expect(pressed(page, 1, "2 Partial")).toHaveAttribute("aria-pressed", "true");
});

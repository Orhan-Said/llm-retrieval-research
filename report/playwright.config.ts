import { defineConfig } from "@playwright/test";

// Checks of the built page (results/report/index.html), opened from disk.
// Build it first: uv run python -m lrr.report.build
export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  reporter: [["list"]],
  use: { browserName: "chromium" },
});

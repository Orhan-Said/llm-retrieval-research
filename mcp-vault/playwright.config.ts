import { defineConfig } from "@playwright/test";

// API-level tests: Playwright starts two copies of the server on the committed
// small vault, one with every tool and one restricted to search and read.
export const FULL = 58771;
export const RESTRICTED = 58772;

export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  reporter: [["list"]],
  webServer: [
    {
      command: `node src/server.ts --vault ../data/vault/S --http ${FULL}`,
      url: `http://127.0.0.1:${FULL}/health`,
      reuseExistingServer: false,
    },
    {
      command: `node src/server.ts --vault ../data/vault/S --http ${RESTRICTED} --tools search_notes,read_note`,
      url: `http://127.0.0.1:${RESTRICTED}/health`,
      reuseExistingServer: false,
    },
  ],
});

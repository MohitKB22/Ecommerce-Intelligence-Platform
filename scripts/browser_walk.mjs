// Loads every page of a deployed instance in headless Chromium and reports console
// errors, uncaught exceptions, failed API calls and error text on screen.
//
//   node scripts/browser_walk.mjs https://your-app.vercel.app [screenshot-dir]
//
// With SMOKE_ADMIN_EMAIL / SMOKE_ADMIN_PASSWORD set it also signs in through the
// admin form and walks the analytics and ML-monitoring pages. Everything happens in
// one tab because the app keeps its session in sessionStorage (per tab).
// Exit code 0 = every page rendered cleanly. Needs `npm i playwright`.
import { mkdirSync } from "node:fs";
import { chromium } from "playwright";

const BASE = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "");
const OUT = process.argv[3] || "screenshots";
const PUBLIC_PAGES = ["/", "/search?q=wireless", "/product/1", "/recommendations", "/cart", "/orders", "/profile"];
const ADMIN_PAGES = ["/analytics", "/admin/ml", "/admin/health"];
const ERROR_TEXT = ["Something went wrong", "Application error", "NaN", "Invalid Date", "Failed to fetch"];
const ADMIN_EMAIL = process.env.SMOKE_ADMIN_EMAIL;
const ADMIN_PASSWORD = process.env.SMOKE_ADMIN_PASSWORD;

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
let issues = [];
let apiCalls = 0;
page.on("console", (m) => { if (m.type() === "error") issues.push(`console: ${m.text().slice(0, 200)}`); });
page.on("pageerror", (e) => issues.push(`pageerror: ${String(e).slice(0, 200)}`));
page.on("response", (r) => {
  if (!r.url().includes("/api/v1/")) return;
  apiCalls += 1;
  if (r.status() >= 400) issues.push(`HTTP ${r.status()} ${r.request().method()} ${r.url().replace(/^.*\/api\/v1/, "")}`);
});
page.on("requestfailed", (r) => {
  // ERR_ABORTED is the browser cancelling a request itself (navigation, a query
  // superseded by a newer one) - not a server or network fault.
  const reason = r.failure()?.errorText ?? "";
  if (!reason.includes("ERR_ABORTED")) issues.push(`requestfailed: ${r.url()} ${reason}`);
});

let problems = 0;
let visited = 0;
async function visit(path, { mustCallApi = false } = {}) {
  issues = [];
  apiCalls = 0;
  // A cold serverless function can take several seconds on the first call.
  await page.goto(BASE + path, { waitUntil: "networkidle", timeout: 120_000 })
    .catch((e) => issues.push(`navigation: ${String(e).slice(0, 200)}`));
  await page.waitForTimeout(1500);
  const text = await page.locator("body").innerText().catch(() => "");
  for (const marker of ERROR_TEXT) if (text.includes(marker)) issues.push(`visible text: "${marker}"`);
  if (text.trim().length < 40) issues.push("page is (nearly) empty");
  if (mustCallApi && apiCalls === 0) issues.push("page made no API calls (still behind the sign-in form?)");
  await page.screenshot({ path: `${OUT}/${(path.replace(/[/?=]/g, "_").replace(/^_/, "") || "home")}.png` });
  console.log(`${issues.length ? "ISSUES" : "ok    "} ${path.padEnd(20)} api_calls=${apiCalls}`);
  for (const issue of issues) console.log(`         - ${issue}`);
  problems += issues.length;
  visited += 1;
}

for (const path of PUBLIC_PAGES) await visit(path);

if (ADMIN_EMAIL && ADMIN_PASSWORD) {
  await page.goto(`${BASE}/admin`, { waitUntil: "networkidle", timeout: 120_000 });
  await page.getByLabel("Email").fill(ADMIN_EMAIL);
  await page.getByLabel("Password").fill(ADMIN_PASSWORD);
  const [login] = await Promise.all([
    page.waitForResponse((r) => r.url().includes("/api/v1/auth/login"), { timeout: 120_000 }),
    page.getByRole("button", { name: /sign in/i }).click(),
  ]);
  if (!login.ok()) {
    console.log(`ISSUES admin sign-in: HTTP ${login.status()}`);
    problems += 1;
  }
  await page.waitForLoadState("networkidle");
  for (const path of ADMIN_PAGES) await visit(path, { mustCallApi: true });
}

await browser.close();
console.log(`\n${visited} pages, ${problems} problem(s)`);
process.exit(problems ? 1 : 0);

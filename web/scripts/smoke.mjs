// ==========================================================
// web/scripts/smoke.mjs
// ==========================================================
// End-to-end test of the built site in headless Chrome. Serves dist/
// and uses the page as a visitor would, at phone and desktop widths
// in both themes, then checks the awkward cases: no WebGL, scans that
// do not arrive, and reduced motion. Fails on any console error,
// failed request or sideways overflow.
//
//   npm run build && npm run smoke [-- <screenshot dir>]

import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";

// ------------------------------------------
// Setup
// ------------------------------------------
// Optional screenshot folder, the preview server and the failures.
const shots = process.argv[2];
if (shots) mkdirSync(shots, { recursive: true });
const port = 4317;
const server = spawn("npx", ["vite", "preview", "--port", String(port), "--strictPort"], { stdio: "ignore" });
const url = `http://localhost:${port}/`;
const failures = [];

// ------------------------------------------
// visit
// ------------------------------------------
// Opens the page and runs `steps` on it. `expected` lists failed
// requests that the test itself causes.
async function visit(browser, tag, options, steps, { path = "", prepare, expected } = {}) {
  const page = await browser.newPage({ colorScheme: "light", viewport: { width: 1280, height: 860 }, ...options });
  page.setDefaultTimeout(8000);
  const note = text => {
    if (!expected?.test(text)) failures.push(`${tag}: ${text}`);
  };
  page.on("console", m => m.type() === "error" && note(`console: ${m.text()} ${m.location().url}`));
  page.on("pageerror", e => note(`page error: ${e.message}`));
  page.on("response", r => r.status() >= 400 && note(`HTTP ${r.status()}: ${r.url()}`));
  const check = (ok, text) => {
    if (!ok) failures.push(`${tag}: ${text}`);
  };
  try {
    await prepare?.(page);
    await page.goto(url + path);
    await steps(page, check);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    check(wide <= 0, `the page is ${wide} px too wide`);
  } catch (e) {
    failures.push(`${tag}: ${e.message.split("\n").slice(0, 3).join(" ")}`);
    if (shots) await page.screenshot({ path: `${shots}/failed-${tag}.png` });
  }
  await page.close();
}

// ------------------------------------------
// tour
// ------------------------------------------
// Every section, used once.
const tour = (tag, scheme) => async (page, check) => {
  const theme = () => page.evaluate(() => document.documentElement.dataset.theme);
  const group = name => page.getByRole("group", { name, exact: true });
  const robot = name => page.locator(".stage-robots li", { hasText: name });
  check((await theme()) === scheme, "the theme does not follow the system");

  // The yard appears and the trial plays by itself.
  await page.locator(".yard3d[data-ready] canvas").waitFor();
  await page.getByRole("button", { name: "Pause" }).click();
  await page.getByRole("slider", { name: "Time" }).first().fill("60");
  await robot("Information-driven").getByText("Found at 9 s").waitFor();
  await robot("Fixed route").getByText("Found at 10.5 s").waitFor();
  await robot("Physics-blind").getByText("Never found").waitFor();
  await robot("Fixed route").getByRole("button").first().click();
  await robot("Fixed route").getByText("from the box").waitFor();

  // The view turns with a drag and goes back with a button.
  const yard = await page.locator(".yard3d canvas").boundingBox();
  const from = [yard.x + yard.width * 0.7, yard.y + 420];
  await page.mouse.move(...from);
  await page.mouse.down();
  await page.mouse.move(from[0] + 80, from[1] - 6, { steps: 6 });
  await page.mouse.up();
  await page.getByRole("button", { name: "Reset view" }).click();
  await page.getByRole("button", { name: "Reset view" }).waitFor({ state: "hidden" });
  if (shots) await page.screenshot({ path: `${shots}/${tag}-stage.png` });

  // The map, the key, and another weather and trial.
  await group("View").getByRole("button", { name: "Map" }).click();
  await page.getByRole("img", { name: /^Map of the yard\. Black box in fog, trial 3/ }).waitFor();
  await page.getByRole("button", { name: "Key" }).click();
  await page.getByLabel("Show the real box").uncheck();
  await page.keyboard.press("Escape");
  await group("View").getByRole("button", { name: "3D" }).click();
  await group("Replay condition").getByRole("button", { name: "Sunlight" }).click();
  await group("Trial").getByRole("button", { name: "Previous trial" }).click();
  await page.getByRole("img", { name: /^The yard in 3D\. Black box in full sun, trial 2/ }).waitFor();
  const query = new URL(page.url()).searchParams;
  check(query.get("condition") === "C3" && query.get("trial") === "2", `the address does not follow: ${page.url()}`);

  // How it decides: each step changes the map, and spots can be picked.
  for (const [step, label] of [
    ["scan", /^The latest scan, 5 s into fog trial 0/],
    ["update", /^The robot's guesses/],
    ["move", /^The spots the robot weighed/],
  ]) {
    await page
      .locator(`[data-step="${step}"] h3`)
      .evaluate(el =>
        window.scrollTo({ top: el.getBoundingClientRect().top + scrollY - innerHeight * 0.6, behavior: "instant" }),
      );
    await page.getByRole("img", { name: label }).waitFor();
  }
  await group("Moment of the trial").getByRole("button", { name: "10 s in" }).click();
  await page.getByText("All 137 spots, best first").click();
  await page.getByRole("region", { name: "Every spot and its score" }).getByRole("button").last().click();
  await page.getByText("The spot you picked").waitFor();
  await page.getByRole("button", { name: "Back to the chosen spot" }).click();
  await page.getByText("The chosen spot,").waitFor();

  // The sensor: a white box is seen where a black one is not.
  const said = page.locator(".sensor-say p");
  await group("Tested condition").getByRole("button", { name: "White box" }).click();
  const white = await said.textContent();
  await group("Tested condition").getByRole("button", { name: "Fog" }).click();
  const fog = await said.textContent();
  check(/100 of 100 beams/.test(white) && /\b3 of 100 beams/.test(fog), `the sensor says "${white}" and "${fog}"`);
  await page.getByRole("slider", { name: "Distance to the box" }).fill("20");
  check(/100 of 100 beams/.test(await said.textContent()), "a close box should be seen in fog");

  // The results, and a trial opened from them.
  const race = page.locator(".race");
  check(/40 of 40.*36 of 40.*0 of 40/s.test(await race.locator("article").nth(1).innerText()), "wrong counts in fog");
  await race.getByRole("slider", { name: "Time" }).fill("10");
  await race.getByText("How many had found the box by 10 s").waitFor();
  await group("Results condition").getByRole("button", { name: "Clear air" }).click();
  await page.getByText("All 40 trials as a table").click();
  await page.getByRole("button", { name: "Open trial 1 in the replay" }).click();
  await page.getByRole("img", { name: /^The yard in 3D\. Black box in clear air, trial 1/ }).waitFor();
  await page.getByRole("button", { name: "Pause" }).waitFor();
  check(new URL(page.url()).hash === "#replay", "opening a trial does not go to the replay");
  await page.goBack();
  await page.waitForFunction(() => {
    const { top, bottom } = document.getElementById("results").getBoundingClientRect();
    return top < innerHeight && bottom > 0;
  });

  // The checks, and the theme.
  await page.locator(".ledger summary").first().click();
  await page.getByText("Cells", { exact: true }).waitFor();
  await page.getByRole("button", { name: /^Switch to/ }).click();
  check((await theme()) !== scheme, "the theme button does nothing");
  await page.reload();
  check((await theme()) !== scheme, "the chosen theme is forgotten");
};

// ------------------------------------------
// Awkward cases
// ------------------------------------------
// The page has to stay useful in each of them.
const noWebGL = async (page, check) => {
  await page.getByRole("img", { name: /^Map of the yard/ }).waitFor();
  check(await page.getByRole("button", { name: "3D" }).isDisabled(), "3D is offered without WebGL");
  await page.getByRole("button", { name: "Pause" }).waitFor();
};
const noScans = async (page, check) => {
  await page.getByText("The laser returns of this trial could not be loaded.").waitFor();
  await page.getByRole("button", { name: "Pause" }).waitFor();
  await page.unroute("**/scans/**");
  await page.getByRole("button", { name: "Try again" }).click();
  await page.getByText("could not be loaded").waitFor({ state: "hidden" });
  check(await page.locator(".yard3d[data-ready]").count(), "the yard is gone after a retry");
};
const still = async (page, check) => {
  await page.locator(".yard3d[data-ready] canvas").waitFor();
  await page.locator(".robot").getByText("Found at 9 s").waitFor();
  await page.waitForTimeout(600);
  check(await page.getByRole("button", { name: "Play", exact: true }).count(), "it plays despite reduced motion");
};
const link = async (page, check) => {
  await page.locator(".ledger summary").first().waitFor();
  await page.waitForTimeout(800);
  const top = await page.locator("#sensor h2").evaluate(h => h.getBoundingClientRect().top);
  check(top > 60 && top < 330, `a link to the sensor lands ${Math.round(top)} px from it`);
};
const menu = async (page, check) => {
  await page.getByRole("button", { name: "Sections" }).click();
  await page.getByRole("navigation").getByRole("link", { name: "Results" }).click();
  await page.waitForFunction(() => Math.abs(document.getElementById("results").getBoundingClientRect().top) < 200);
  check(!(await page.getByRole("navigation").isVisible()), "the menu stays open after a choice");
};

// ------------------------------------------
// Run
// ------------------------------------------
// Waits for the server, then opens two pages at a time.
try {
  for (let i = 0; i < 50; i++) {
    if (
      await fetch(url).then(
        r => r.ok,
        () => false,
      )
    )
      break;
    await new Promise(r => setTimeout(r, 200));
  }
  const browser = await chromium.launch({
    channel: "chrome",
    args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"],
  });
  const phone = { viewport: { width: 390, height: 844 }, hasTouch: true };
  const jobs = [
    ["desktop-light", {}, tour("desktop-light", "light")],
    ["desktop-dark", { colorScheme: "dark" }, tour("desktop-dark", "dark")],
    ["phone-light", phone, tour("phone-light", "light")],
    ["phone-dark", { ...phone, colorScheme: "dark" }, tour("phone-dark", "dark")],
    [
      "no-webgl",
      {},
      noWebGL,
      {
        prepare: page =>
          page.addInitScript(() => {
            const real = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
              return /webgl/.test(kind) ? null : real.call(this, kind, ...rest);
            };
          }),
      },
    ],
    [
      "no-scans",
      {},
      noScans,
      { prepare: page => page.route("**/scans/**", r => r.fulfill({ status: 503 })), expected: /503/ },
    ],
    ["reduced-motion", { reducedMotion: "reduce" }, still],
    ["section-link", {}, link, { path: "?condition=C4&trial=0#sensor" }],
    ["phone-menu", phone, menu, { path: "?condition=C1&trial=0" }],
  ];
  for (let i = 0; i < jobs.length; i += 2) await Promise.all(jobs.slice(i, i + 2).map(job => visit(browser, ...job)));
  await browser.close();
} finally {
  server.kill();
}

// ------------------------------------------
// Report
// ------------------------------------------
// Lists every failure, or confirms the run passed.
if (failures.length) {
  console.error(`FAIL\n${failures.join("\n")}`);
  process.exit(1);
}
console.log(
  "PASS: every section works at 390 and 1280 px in both themes, and without WebGL, scans or motion; no errors or overflow.",
);

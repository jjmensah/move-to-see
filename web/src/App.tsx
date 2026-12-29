// ==========================================================
// web/src/App.tsx
// ==========================================================
// The page: the yard on the first screen and the sections under it.
// Holds the selected weather and trial, kept in the URL, and gives
// the whole page the colour of that weather.

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import Checks from "./Checks";
import { CONDS, load, type Cond, type Results as ResultsData, type World } from "./data";
import Failed from "./Failed";
import { useTheme } from "./hooks";
import { Logo } from "./Icons";
import Moments from "./Moments";
import Nav from "./Nav";
import Results from "./Results";
import { LOOKS } from "./scene/look";
import Sensor from "./Sensor";
import Stage from "./Stage";

/** Portfolio and repository. */
const SITE = "https://josephjuniormensah.com";
const REPO = "https://github.com/jjmensah/move-to-see";

type Selection = { condition: Cond; trial: number };

// ------------------------------------------
// readUrl
// ------------------------------------------
// Weather and trial from the URL, falling back to fog trial 3.
function readUrl(): Selection {
  const q = new URLSearchParams(window.location.search);
  const c = q.get("condition") as Cond;
  const t = q.has("trial") ? Number(q.get("trial")) : NaN;
  return { condition: CONDS.includes(c) ? c : "C2", trial: Number.isInteger(t) && t >= 0 && t < 40 ? t : 3 };
}

// ------------------------------------------
// limits
// ------------------------------------------
// What the results do not show, as questions a reader might ask.
const limits = (slower: number | string): [string, string][] => [
  [
    "Does the robot know the map?",
    "Yes. It knows where it is, the obstacles, the ground, the weather and the box's size and reflectivity. Only the box's position is unknown.",
  ],
  ["What kind of target is it?", "One box that does not move. Like everything else in the yard, it is a box."],
  [
    "Is the physics-blind robot a fair rival?",
    "It is wrong on purpose: the same planner with a sensor model that assumes every visible point is measured. It shows the cost of ignoring the physics, not the best a simpler planner could do.",
  ],
  [
    "Would a different fixed route do better?",
    `Possibly. This is one inspection loop of many, and even this one was faster than the information-driven robot in ${slower} of the 40 sunlight trials.`,
  ],
  [
    "Does the fog glow?",
    "No. The fog in the simulation weakens the beam on the way out and back, but leaves out the light it would scatter into the sensor. The drifting mist in the picture is only an illustration.",
  ],
  [
    "Does it run in real time?",
    "Not yet. All times are simulated seconds. On a laptop, planning took 0.1 to 0.4 s on average and updating the guesses 0.7 to 3.2 s for every half second of driving, depending on the condition.",
  ],
  [
    "What do the ellipses on the map mean?",
    "They cover two standard deviations of the guesses across the ground. They sum up the spread; they are not a calibrated 95% region.",
  ],
];

// ------------------------------------------
// App
// ------------------------------------------
// Loads the world, then lays out every section.
export default function App() {
  const [world, setWorld] = useState<World | null>(null);
  const [slower, setSlower] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [sel, setSel] = useState(readUrl);
  const [playSignal, setPlaySignal] = useState(0);
  const backdrop = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let live = true;
    setFailed(false);
    load<World>("world.json")
      .then(w => live && setWorld(w))
      .catch(() => live && setFailed(true));
    load<ResultsData>("results.json")
      .then(r => live && setSlower(r.comparisons.find(c => c.condition === "C3" && c.against === "fixed")!.infoSlower))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [attempt]);

  // The page and the browser's own bars take the colour of the weather.
  const theme = useTheme();
  useLayoutEffect(() => {
    document.documentElement.dataset.weather = sel.condition;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", LOOKS[theme][sel.condition].haze);
  }, [sel.condition, theme]);

  // ------------------------------------------
  // First jump
  // ------------------------------------------
  // The section named in the address appears after the browser has
  // looked for it, and moves while the ones above it load. Holds it in
  // place until the page settles or the reader takes over.
  useEffect(() => {
    const target = world && document.getElementById(window.location.hash.slice(1));
    if (!target) return;
    const stop = new AbortController();
    const growth = new ResizeObserver(() => target.scrollIntoView({ behavior: "instant" }));
    growth.observe(document.body);
    for (const act of ["wheel", "touchstart", "pointerdown", "keydown"])
      window.addEventListener(act, () => stop.abort(), { signal: stop.signal, passive: true });
    const timer = window.setTimeout(() => stop.abort(), 3000);
    stop.signal.addEventListener("abort", () => {
      growth.disconnect();
      window.clearTimeout(timer);
    });
    return () => stop.abort();
  }, [world]);

  useEffect(() => {
    const onPop = () => setSel(readUrl());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const pick = useCallback((condition: Cond, trial: number) => {
    setSel({ condition, trial });
    const url = new URL(window.location.href);
    url.searchParams.set("condition", condition);
    url.searchParams.set("trial", String(trial));
    window.history.replaceState(null, "", url);
  }, []);

  // ------------------------------------------
  // open
  // ------------------------------------------
  // Opens a trial from the results in the yard. The Back button
  // returns to the results.
  const open = useCallback(
    (condition: Cond, trial: number) => {
      const url = new URL(window.location.href);
      url.hash = "replay";
      window.history.pushState(null, "", url);
      pick(condition, trial);
      document.getElementById("replay")?.scrollIntoView();
      document.getElementById("replay-title")?.focus({ preventScroll: true });
      setPlaySignal(s => s + 1);
    },
    [pick],
  );

  return (
    <>
      <a className="skip" href="#replay">
        Skip to the replay
      </a>
      <div className="backdrop" aria-hidden="true">
        <canvas ref={backdrop} width={64} height={40} />
      </div>
      <Nav source={REPO} ready={world !== null} />
      {failed ? (
        <main className="boot">
          <Failed what="The recorded trials" onRetry={() => setAttempt(a => a + 1)} />
        </main>
      ) : !world ? (
        <main className="boot">
          <p role="status">Loading 480 recorded runs…</p>
        </main>
      ) : (
        <main>
          <Stage
            world={world}
            condition={sel.condition}
            trial={sel.trial}
            onPick={pick}
            playSignal={playSignal}
            backdrop={backdrop}
          />

          <section id="decide" className="section" aria-labelledby="decide-title">
            <h2 id="decide-title">It goes where it expects to learn the most</h2>
            <p className="intro">
              Every half second the information-driven robot goes around the same loop. Here it is at three recorded
              moments of one trial in fog.
            </p>
            <Moments world={world} />
          </section>

          <section id="sensor" className="section" aria-labelledby="sensor-title">
            <h2 id="sensor-title">In view is not the same as seen</h2>
            <p className="intro">
              The scanner measures distance from the phase of a laser whose brightness is modulated. A dark box returns
              little light. Fog weakens the beam on the way out and back, and sunlight adds noise that the return has to
              beat. These are the numbers the robot plans with.
            </p>
            <Sensor world={world} condition={sel.condition} />
          </section>

          <section id="results" className="section" aria-labelledby="results-title">
            <h2 id="results-title">Same box, same noise, three ways to search</h2>
            <Results condition={sel.condition} trial={sel.trial} onOpen={open} />
          </section>

          <section id="checks" className="section" aria-labelledby="checks-title">
            <h2 id="checks-title">Decided before the runs, reported as they came out</h2>
            <p className="intro">
              Each experiment's hypothesis, sample size, seed and pass marks went into a registry before its first full
              run, apart from the changes listed at the end. Tuning used separate pilot seeds.
            </p>
            <Checks />
          </section>

          <section id="limits" className="section" aria-labelledby="limits-title">
            <h2 id="limits-title">What this shows, and what it does not</h2>
            <p className="intro">
              These are simulations of one sensor in one known yard. The sensor model is checked against a
              waveform-level simulation of the same sensor, but no hardware was involved.
            </p>
            <dl className="limits">
              {limits(slower ?? "some").map(([q, a]) => (
                <div key={q}>
                  <dt>{q}</dt>
                  <dd>{a}</dd>
                </div>
              ))}
            </dl>
          </section>
        </main>
      )}
      <footer className="footer">
        <p>
          <Logo />
          <span>
            Designed, built and verified by <a href={SITE}>Joseph Junior Mensah</a> for ECE 4240, Robot Perception, at
            Cornell. It builds on the course's midterm LiDAR simulator.
          </span>
        </p>
        <ul>
          <li>
            <a href={REPO}>Source code</a>
          </li>
          <li>
            <a href={`${REPO}/blob/main/docs/verification/results.md`}>Full results</a>
          </li>
        </ul>
      </footer>
    </>
  );
}

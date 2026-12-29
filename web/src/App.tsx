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
  return null;
}

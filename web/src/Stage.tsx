// ==========================================================
// web/src/Stage.tsx
// ==========================================================
// The first screen: one recorded trial playing in the yard, with
// glass panels over it that say who has found the box, move through
// time and change the weather or the trial. The parts are in
// Robots.tsx and Dock.tsx; this file loads the trial, runs the clock
// and lays everything out.

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type CSSProperties,
  type RefObject,
} from "react";
import {
  COND_DETAIL,
  CTRLS,
  CTRL_LABEL,
  SHOWN,
  fmtS,
  load,
  loadScans,
  replayPath,
  type Cond,
  type Ctrl,
  type Replay,
  type World,
} from "./data";
import Dock from "./Dock";
import { useStill, useTheme } from "./hooks";
import { Clock } from "./lib/clock";
import type { TrialScans } from "./lib/scans";
import Robots, { found } from "./Robots";
import type { Area, SceneView } from "./scene/YardScene";
import ViewTools from "./ViewTools";
import Yard3D from "./Yard3D";
import YardMap from "./YardMap";

// ------------------------------------------
// WEATHER_LINE
// ------------------------------------------
// What each condition does to the sensor, in one sentence.
const WEATHER_LINE: Record<Cond, string> = {
  C1: "Here the air is clear, but the box returns only 5% of the light that hits it.",
  C2: "Here fog takes light from the beam on the way out and again on the way back.",
  C3: "Here full sunlight buries the faint return from the box in noise.",
  C4: "Here the box is white and the air is clear, so the laser picks it up easily.",
};

// ------------------------------------------
// canDraw3D
// ------------------------------------------
// Whether this browser can open a WebGL2 context at all.
function canDraw3D() {
  try {
    return Boolean(document.createElement("canvas").getContext("webgl2"));
  } catch {
    return false;
  }
}

// ------------------------------------------
// StageProps
// ------------------------------------------
// The selected trial, a way to change it, and a counter that asks
// for the trial to be played from the start.
type StageProps = {
  world: World;
  condition: Cond;
  trial: number;
  onPick: (c: Cond, trial: number) => void;
  playSignal: number;
  backdrop: RefObject<HTMLCanvasElement | null>;
};

// ------------------------------------------
// Stage
// ------------------------------------------
// Loads the selected trial and plays it. A newer selection always
// wins over a slower, older request.
export default function Stage({ world, condition, trial, onPick, playSignal, backdrop }: StageProps) {
  const theme = useTheme();
  const still = useStill();
  const clock = useMemo(() => new Clock(world.steps * world.dt, world.dt), [world]);
  const { step, playing } = useSyncExternalStore(clock.watch, clock.read);

  const [replay, setReplay] = useState<Replay | null>(null);
  const [scans, setScans] = useState<TrialScans | null>(null);
  const [failed, setFailed] = useState(false);
  const [scansFailed, setScansFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  const [able, setAble] = useState(canDraw3D);
  const [flat, setFlat] = useState(false);
  const [ready3D, setReady3D] = useState(false);
  const map = flat || !able;
  const [view, setView] = useState<SceneView>({
    focus: "info",
    shown: { info: true, blind: true, fixed: true },
    belief: true,
    truth: true,
  });

  const loaded = replay !== null && replay.condition === condition && replay.trial === trial;

  useEffect(() => {
    let live = true;
    setFailed(false);
    setScansFailed(false);
    clock.pause();
    load<Replay>(replayPath(condition, trial))
      .then(d => {
        if (!live) return;
        clock.seek(0);
        setReplay(d);
      })
      .catch(() => live && setFailed(true));
    loadScans(condition, trial)
      .then(s => live && setScans(s))
      .catch(() => live && setScansFailed(true));
    return () => {
      live = false;
    };
  }, [condition, trial, attempt, clock]);

  // ------------------------------------------
  // begin
  // ------------------------------------------
  // Plays the trial from the start. With reduced motion it shows the
  // moment the first robot is sure instead.
  const begin = useCallback(
    (d: Replay) => {
      if (!still) {
        clock.seek(0);
        clock.play();
        return;
      }
      const sure = CTRLS.map(c => d.controllers[c].dwellStart).filter(k => k !== null);
      const at = sure.length ? Math.min(...sure) + world.dwellSamples - 1 : world.steps;
      clock.seek(at * world.dt);
    },
    [clock, still, world],
  );

  // A trial starts once it has loaded and something can show it.
  const begun = useRef("");
  const shown = map || ready3D;
  useEffect(() => {
    const key = `${condition}/${trial}`;
    if (!loaded || !shown || begun.current === key) return;
    const first = begun.current === "";
    begun.current = key;
    const wait = window.setTimeout(() => begin(replay), first && !still ? 900 : 0);
    return () => {
      window.clearTimeout(wait);
      if (clock.t === 0 && !clock.state.playing) begun.current = "";
    };
  }, [loaded, shown, condition, trial, replay, begin, still, clock]);

  const heard = useRef(playSignal);
  useEffect(() => {
    if (playSignal === heard.current || !loaded) return;
    heard.current = playSignal;
    begin(replay);
  }, [playSignal, loaded, replay, begin]);

  // ------------------------------------------
  // Out of sight
  // ------------------------------------------
  // Playback waits while the stage or the tab cannot be seen, and
  // goes on when it can.
  const stage = useRef<HTMLElement>(null);
  useEffect(() => {
    let inView = true,
      held = false;
    const update = () => {
      const visible = inView && !document.hidden;
      if (!visible && clock.state.playing) {
        clock.pause();
        held = true;
      } else if (visible && held) {
        held = false;
        clock.play();
      }
    };
    const observer = new IntersectionObserver(
      ([e]) => {
        inView = e.intersectionRatio > 0.12;
        update();
      },
      { threshold: [0, 0.12, 0.3] },
    );
    observer.observe(stage.current!);
    document.addEventListener("visibilitychange", update);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", update);
    };
  }, [clock]);
  return null;
}

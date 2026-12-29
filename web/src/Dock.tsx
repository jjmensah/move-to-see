// ==========================================================
// web/src/Dock.tsx
// ==========================================================
// The controls under the yard: play, the timeline with each robot's
// finding time marked on it, the speed, the weather and the trial.

import { useEffect, useRef, useSyncExternalStore } from "react";
import { COND_DETAIL, CTRL_LABEL, SHOWN, fmtS, type Cond, type Replay, type World } from "./data";
import { AgainIcon, BackIcon, NextIcon, PauseIcon, PlayIcon, WeatherPicker } from "./Icons";
import type { Clock } from "./lib/clock";

/** Playback speeds, as multiples of real time. */
const SPEEDS = [1, 2.5, 5];
const TRIALS = 40;

// ------------------------------------------
// Dock
// ------------------------------------------
// Every control of the replay in one bar.
export default function Dock({
  world,
  clock,
  replay,
  condition,
  trial,
  onPick,
}: {
  world: World;
  clock: Clock;
  replay: Replay | null;
  condition: Cond;
  trial: number;
  onPick: (c: Cond, trial: number) => void;
}) {
  const { step, playing, speed } = useSyncExternalStore(clock.watch, clock.read);
  const ended = step >= world.steps;
  return (
    <div className="stage-dock glass" role="group" aria-label="Replay controls">
      <div className="dock-time">
        <button
          type="button"
          className="play"
          disabled={!replay}
          aria-label={playing ? "Pause" : ended ? "Play again" : "Play"}
          onClick={() => (playing ? clock.pause() : clock.play())}
        >
          {playing ? <PauseIcon /> : ended ? <AgainIcon /> : <PlayIcon />}
        </button>
        <Timeline world={world} clock={clock} replay={replay} step={step} />
        <div className="picker speed" role="group" aria-label="Speed, as a multiple of real time">
          {SPEEDS.map(s => (
            <button key={s} type="button" aria-pressed={s === speed} onClick={() => clock.setSpeed(s)}>
              {s}×
            </button>
          ))}
        </div>
      </div>
      <div className="dock-pick">
        <WeatherPicker label="Replay condition" value={condition} onPick={c => onPick(c, trial)} />
        <div className="trial" role="group" aria-label="Trial">
          <button
            type="button"
            className="icon-button"
            aria-label="Previous trial"
            onClick={() => onPick(condition, (trial + TRIALS - 1) % TRIALS)}
          >
            <BackIcon />
          </button>
          <label>
            <span>Trial</span>
            <select value={trial} onChange={e => onPick(condition, Number(e.target.value))}>
              {Array.from({ length: TRIALS }, (_, i) => (
                <option key={i} value={i}>
                  {i}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="icon-button"
            aria-label="Next trial"
            onClick={() => onPick(condition, (trial + 1) % TRIALS)}
          >
            <NextIcon />
          </button>
        </div>
      </div>
      <p className="sr-only" aria-live="polite">
        {`${COND_DETAIL[condition]}, trial ${trial}`}
      </p>
    </div>
  );
}


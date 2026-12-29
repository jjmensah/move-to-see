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

// ------------------------------------------
// Timeline
// ------------------------------------------
// A native slider under a drawn track. The track follows the clock on
// every frame; the slider moves in recorded steps.
function Timeline({ world, clock, replay, step }: { world: World; clock: Clock; replay: Replay | null; step: number }) {
  const root = useRef<HTMLDivElement>(null);
  const time = useRef<HTMLSpanElement>(null);
  const end = world.steps * world.dt;
  useEffect(() => {
    const show = () => {
      root.current?.style.setProperty("--at", (clock.t / clock.end).toFixed(4));
      if (time.current) time.current.textContent = `${clock.t.toFixed(1)} s`;
    };
    show();
    return clock.paint(show);
  }, [clock]);
  return (
    <>
      <span className="time" ref={time} aria-hidden="true" />
      <div className="timeline" ref={root}>
        <input
          type="range"
          min={0}
          max={world.steps}
          step={1}
          value={step}
          disabled={!replay}
          aria-label="Time"
          aria-valuetext={`${fmtS(step * world.dt)} of ${fmtS(end)}`}
          onChange={e => clock.seek(Number(e.target.value) * world.dt)}
        />
        <div className="track" aria-hidden="true">
          <i className="fill" />
          {replay &&
            SHOWN.filter(c => replay.controllers[c].dwellStart !== null).map(c => (
              <i
                key={c}
                className="mark"
                data-ctrl={c}
                title={`${CTRL_LABEL[c]} found it at ${fmtS(replay.controllers[c].timeScoreS)}`}
                style={{ left: `${(100 * replay.controllers[c].timeScoreS) / end}%` }}
              />
            ))}
          <i className="thumb" />
        </div>
        <div className="scale" aria-hidden="true">
          {[0, 10, 20, 30].map(t => (
            <span key={t} style={{ left: `${(100 * t) / end}%` }}>
              {t === 30 ? "30 s" : t}
            </span>
          ))}
        </div>
      </div>
    </>
  );
}

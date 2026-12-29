// ==========================================================
// web/src/Robots.tsx
// ==========================================================
// The panel that follows the three robots: who has found the box,
// how far off each best guess is, and that distance over time.

import { scaleLinear, scaleLog } from "d3-scale";
import { line } from "d3-shape";
import {
  CTRLS,
  CTRL_LABEL,
  CTRL_NOTE,
  SHOWN,
  fmtM,
  fmtS,
  type Ctrl,
  type Replay,
  type ReplayCtrl,
  type World,
} from "./data";
import { useWidth } from "./hooks";
import { EyeIcon, PathSample, TickIcon } from "./Icons";
import type { SceneView } from "./scene/YardScene";

// ------------------------------------------
// found
// ------------------------------------------
// What to say about a robot at a step. It has found the box once the
// five-scan window that sets its time score has been played.
export function found(r: ReplayCtrl, step: number, world: World): { done: boolean; text: string } {
  if (r.dwellStart !== null && step >= r.dwellStart + world.dwellSamples - 1)
    return { done: true, text: `Found at ${fmtS(r.timeScoreS)}` };
  if (step >= world.steps) return { done: false, text: "Never found" };
  return { done: false, text: "Still looking" };
}

// ------------------------------------------
// Robots
// ------------------------------------------
// One row per robot. Choosing a row shows what that robot's laser
// picked up; the eye hides a robot.
export default function Robots({
  world,
  replay,
  step,
  view,
  onFocus,
  onShow,
  beams,
  playing,
}: {
  world: World;
  replay: Replay | null;
  step: number;
  view: SceneView;
  onFocus: (c: Ctrl) => void;
  onShow: (c: Ctrl, on: boolean) => void;
  beams: number | null;
  playing: boolean;
}) {
  const news = replay
    ? SHOWN.map(c => ({ c, r: replay.controllers[c] }))
        .filter(({ r }) => found(r, step, world).done)
        .map(({ c, r }) => `${CTRL_LABEL[c]} found the box at ${fmtS(r.timeScoreS)}.`)
        .join(" ")
    : "";
  return (
    <div className="stage-robots glass">
      <h2 id="robots-title">Who finds the box?</h2>
      <p className="note">Three recorded runs of the same trial, drawn together.</p>
      <ul aria-labelledby="robots-title">
        {SHOWN.map(c => {
          const r = replay?.controllers[c];
          const state = r ? found(r, step, world) : null;
          const on = view.shown[c],
            focused = view.focus === c;
          return (
            <li key={c} data-ctrl={c} data-focus={focused || undefined} data-off={!on || undefined}>
              <button type="button" className="robot" aria-pressed={focused} onClick={() => onFocus(c)}>
                <PathSample ctrl={c} />
                <b>{CTRL_LABEL[c]}</b>
                <span className="state" data-done={state?.done || undefined}>
                  {state?.done && <TickIcon />}
                  {state?.text ?? "Loading"}
                </span>
                <span className="off">{r ? `${fmtM(r.error[step])} off` : ""}</span>
              </button>
              <button
                type="button"
                className="icon-button"
                aria-label={`${on ? "Hide" : "Show"} ${CTRL_LABEL[c]}`}
                title={`${on ? "Hide" : "Show"} this robot`}
                onClick={() => onShow(c, !on)}
              >
                <EyeIcon off={!on} />
              </button>
              {focused && (
                <p className="more">
                  <span className="policy">{CTRL_NOTE[c]} Last scan: </span>
                  {r && step > 0 ? (
                    <>
                      {r.nDetected[step - 1].toLocaleString("en-US")}
                      {beams !== null && ` of ${beams.toLocaleString("en-US")}`} beams came back,{" "}
                      <b>{r.nTargetDetected[step - 1]} from the box</b>.
                    </>
                  ) : (
                    "not yet."
                  )}
                </p>
              )}
            </li>
          );
        })}
      </ul>
      <ErrorChart world={world} replay={replay} step={step} shown={view.shown} />
      <p className="note rule">Found means the best guess stays within 10 cm of the box for five scans in a row.</p>
      <p className="sr-only" aria-live="polite">
        {playing || news ? news : ""}
      </p>
    </div>
  );
}

// ------------------------------------------
// ErrorChart
// ------------------------------------------
// Distance from each best guess to the box, up to the current step,
// on a logarithmic scale.
const GOALS: [number, string][] = [
  [1, "1 m"],
  [0.1, "10 cm"],
  [0.01, "1 cm"],
];

function ErrorChart({
  world,
  replay,
  step,
  shown,
}: {
  world: World;
  replay: Replay | null;
  step: number;
  shown: Record<Ctrl, boolean>;
}) {
  const [ref, width] = useWidth();
  const height = 124,
    m = { l: 42, r: 8, t: 8, b: 22 };
  const x = scaleLinear()
    .domain([0, world.steps * world.dt])
    .range([m.l, width - m.r]);
  const y = scaleLog()
    .domain([0.003, 3])
    .range([height - m.b, m.t])
    .clamp(true);
  const path = line<number>()
    .x((_, i) => x(i * world.dt))
    .y(e => y(e));
  const dash: Record<Ctrl, string | undefined> = { info: undefined, blind: "7 4", fixed: "2 3" };
  return (
    <figure className="error-chart" ref={ref}>
      <figcaption>Distance from best guess to the box</figcaption>
      {width > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label="Distance from each robot's best guess to the box, over time"
        >
          {GOALS.map(([v, text]) => (
            <g key={v}>
              <line
                className={v === world.toleranceM ? "goal" : "grid"}
                x1={m.l}
                x2={width - m.r}
                y1={y(v)}
                y2={y(v)}
              />
              <text x={m.l - 7} y={y(v)} dy="0.34em" textAnchor="end">
                {text}
              </text>
            </g>
          ))}
          {[0, 10, 20, 30].map(t => (
            <text key={t} x={x(t)} y={height - 4} textAnchor={t === 0 ? "start" : t === 30 ? "end" : "middle"}>
              {t === 30 ? "30 s" : t}
            </text>
          ))}
          {replay &&
            [...CTRLS]
              .reverse()
              .filter(c => shown[c])
              .map(c => (
                <path
                  key={c}
                  d={path(replay.controllers[c].error.slice(0, step + 1)) ?? ""}
                  stroke={`var(--${c})`}
                  strokeDasharray={dash[c]}
                />
              ))}
          {replay &&
            CTRLS.filter(c => shown[c]).map(c => (
              <circle
                key={c}
                cx={x(step * world.dt)}
                cy={y(replay.controllers[c].error[step])}
                r="3.5"
                fill={`var(--${c})`}
              />
            ))}
        </svg>
      )}
    </figure>
  );
}

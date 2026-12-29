// ==========================================================
// web/src/YardMap.tsx
// ==========================================================
// The replay from straight above, at one recorded step. The exact
// view, and the one that works without WebGL.

import { CTRLS, SHOWN, type Ctrl, type Replay, type World } from "./data";
import type { TrialScans } from "./lib/scans";
import type { SceneView } from "./scene/YardScene";
import { Belief, Fov, Robot, ScanMarks, Target, YardSvg, track } from "./Yard";

/** Dash pattern of each robot's path, as in the 3D view. */
const PATH_DASH: Record<Ctrl, string | undefined> = { info: undefined, blind: "11 7", fixed: "3 4" };

// ------------------------------------------
// YardMap
// ------------------------------------------
// Paths, best guesses with their ellipses and, for the robot in
// focus, its reach and its latest scan.
export default function YardMap({
  world,
  replay,
  scans,
  step,
  view,
  label,
}: {
  world: World;
  replay: Replay;
  scans: TrialScans | null;
  step: number;
  view: SceneView;
  label: string;
}) {
  const { focus, shown } = view;
  const visible = [...SHOWN].reverse().filter(c => shown[c]);
  const own = scans && scans.header.condition === replay.condition && scans.header.trial === replay.trial;
  const at = replay.controllers[focus].states[step];
  return (
    <YardSvg world={world} label={label}>
      {f => (
        <>
          {shown[focus] && <Fov f={f} x={at[0]} y={at[1]} theta={at[2]} color={`var(--${focus})`} />}
          {view.truth && (
            <Target f={f} world={world} q={replay.qTrue} white={world.conditions[replay.condition].rho > 0.5} />
          )}
          {shown[focus] && own && (
            <ScanMarks f={f} scans={scans.controllers[focus]} scan={step - 1} color={`var(--${focus})`} />
          )}
          {visible.map(c => (
            <polyline
              key={c}
              points={track(f, replay.controllers[c].states.slice(0, step + 1))}
              fill="none"
              stroke={`var(--${c})`}
              strokeWidth="4"
              strokeLinejoin="round"
              strokeDasharray={PATH_DASH[c]}
            />
          ))}
          {view.belief &&
            visible.map(c => (
              <Belief
                key={c}
                f={f}
                world={world}
                mean={replay.controllers[c].mean[step]}
                cov={replay.controllers[c].covXY[step]}
                color={`var(--${c})`}
              />
            ))}
          {CTRLS.filter(c => shown[c] && c !== focus)
            .concat(shown[focus] ? [focus] : [])
            .map(c => {
              const s = replay.controllers[c].states[step];
              return <Robot key={c} f={f} x={s[0]} y={s[1]} theta={s[2]} color={`var(--${c})`} />;
            })}
        </>
      )}
    </YardSvg>
  );
}

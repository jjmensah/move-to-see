// ==========================================================
// web/src/Moments.tsx
// ==========================================================
// How the robot decides, told on three recorded moments of one fog
// trial. The map stays in view while the three steps scroll past it:
// what the laser picked up, what the robot believes, and every spot
// it weighed. Exported by scripts/export_decisions.py and
// scripts/export_scans.py; nothing is recomputed here.

import { useEffect, useMemo, useRef, useState } from "react";
import {
  load,
  loadScans,
  replayPath,
  type Candidate,
  type Decision,
  type Decisions,
  type Replay,
  type World,
} from "./data";
import type { TrialScans } from "./lib/scans";
import Failed from "./Failed";
import { Fov, Robot, ScanMarks, Target, YardSvg, type Frame, PX } from "./Yard";

/** The three steps of the loop, in order. */
const STEPS = ["scan", "update", "move"] as const;
type Step = (typeof STEPS)[number];

// ------------------------------------------
// ranked
// ------------------------------------------
// The spots by score, best first; ties go to the shorter drive.
const ranked = (d: Decision) =>
  [...d.candidates].sort((a, b) => b.scoreNat - a.scoreNat || a.travelS - b.travelS || a.id - b.id);

// ------------------------------------------
// Moments
// ------------------------------------------
// Loads the three moments with their trial and its scans.
export default function Moments({ world }: { world: World }) {
  const [data, setData] = useState<{ d: Decisions; replay: Replay; scans: TrialScans | null } | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let live = true;
    setFailed(false);
    load<Decisions>("decisions.json")
      .then(async d => {
        const [replay, scans] = await Promise.all([
          load<Replay>(replayPath(d.condition, d.trial)),
          loadScans(d.condition, d.trial).catch(() => null),
        ]);
        if (live) setData({ d, replay, scans });
      })
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [attempt]);

  if (failed) return <Failed what="The recorded moments" onRetry={() => setAttempt(a => a + 1)} />;
  if (!data) return <p className="waiting">Loading the recorded moments…</p>;
  return <Story world={world} {...data} />;
}

// ------------------------------------------
// Story
// ------------------------------------------
// The sticky map and the steps beside it. The step nearest the middle
// of the window decides what the map shows.
function Story({ world, d, replay, scans }: { world: World; d: Decisions; replay: Replay; scans: TrialScans | null }) {
  const [moment, setMoment] = useState(1);
  const [step, setStep] = useState<Step>("scan");
  const [picked, setPicked] = useState<number | null>(null);
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => {
    const observer = new IntersectionObserver(
      entries => {
        for (const e of entries) if (e.isIntersecting) setStep((e.target as HTMLElement).dataset.step as Step);
      },
      { rootMargin: "-62% 0px -37% 0px" },
    );
    for (const el of list.current!.children) observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const now = d.steps[moment];
  const run = replay.controllers.info;
  const order = useMemo(() => ranked(now), [now]);
  const byId = useMemo(() => new Map(now.candidates.map(c => [c.id, c])), [now]);
  const chosen = byId.get(now.selectedId)!;
  const shown = (picked !== null && byId.get(picked)) || chosen;
  const beams = scans ? scans.header.rows * scans.header.columns : 1331;
  const back = now.k > 0 ? run.nDetected[now.k - 1] : null;
  const hits = now.k > 0 ? run.nTargetDetected[now.k - 1] : null;
  const seconds = now.k * world.dt;
  const pick = (id: number) => setPicked(id === chosen.id ? null : id);

  return (
    <div className="story">
      <div className="story-map plate" data-step={step}>
        <div className="picker" role="group" aria-label="Moment of the trial">
          {d.steps.map((s, i) => (
            <button
              key={s.k}
              type="button"
              aria-pressed={i === moment}
              onClick={() => {
                setMoment(i);
                setPicked(null);
              }}
            >
              {s.k === 0 ? "Start" : `${s.k * world.dt} s in`}
            </button>
          ))}
        </div>
        <YardSvg
          world={world}
          showRoute={false}
          label={
            {
              scan: `The latest scan, ${seconds} s into fog trial ${d.trial}`,
              update: `The robot's guesses, ${seconds} s into fog trial ${d.trial}`,
              move: `The spots the robot weighed ${seconds} s into fog trial ${d.trial}, darker for a higher score`,
            }[step]
          }
        >
          {f => (
            <>
              {step === "scan" && (
                <Fov f={f} x={now.state[0]} y={now.state[1]} theta={now.state[2]} color="var(--info)" />
              )}
              <Target f={f} world={world} q={replay.qTrue} white={false} />
              {step === "scan" && scans && (
                <ScanMarks f={f} scans={scans.controllers.info} scan={now.k - 1} color="var(--info)" />
              )}
              {step === "update" && <Guesses f={f} world={world} now={now} />}
              {step === "move" && (
                <Spots f={f} now={now} chosen={chosen} shown={shown} onPick={pick} lambda={d.lambda} />
              )}
              <Robot f={f} x={now.state[0]} y={now.state[1]} theta={now.state[2]} color="var(--info)" />
            </>
          )}
        </YardSvg>
      </div>

      <ol className="story-steps" ref={list}>
        <li data-step="scan" data-on={step === "scan" || undefined}>
          <h3>Scan</h3>
          <p>
            Twice a second the laser sends out {beams.toLocaleString("en-US")} beams across 240°. In fog, many never
            come back, and the black box returns only 5% of the light that hits it.
          </p>
          <p>
            {back === null ? (
              <>At the start there is no scan yet. The robot only knows that the box is inside the red dashes.</>
            ) : (
              <>
                In the scan on the map, <b>{back.toLocaleString("en-US")} beams came back</b> and{" "}
                <b>{hits === 0 ? "none" : hits} hit the box</b>.
                {hits === 0 &&
                  " That still says something: the box is probably not where the laser should have caught it."}
              </>
            )}
          </p>
        </li>
        <li data-step="update" data-on={step === "update" || undefined}>
          <h3>Update</h3>
          <p>
            The robot keeps 2,000 guesses of where the box could be. After each scan it asks how likely that scan would
            be if each guess were right, counting the beams that came back empty too. Good guesses gain weight, poor
            ones fade.
          </p>
          <p>
            The map shows a sample of {now.particlesXY?.length ?? 0} guesses. The outlined box is their average, the
            robot's best guess.
          </p>
        </li>
        <li data-step="move" data-on={step === "move" || undefined}>
          <h3>Move</h3>
          <p>
            Then it scores {now.candidates.length} spots it can reach: how much it expects to learn from there, minus
            the cost of the drive. The stronger the blue, the higher the score, and it heads for the ringed spot. Press
            another to compare.
          </p>
          <Score d={d} now={now} shown={shown} chosen={chosen} onBack={() => setPicked(null)} />
          <details>
            <summary>All {now.candidates.length} spots, best first</summary>
            <div className="scroll" tabIndex={0} role="region" aria-label="Every spot and its score">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Spot</th>
                    <th scope="col">Learn</th>
                    <th scope="col">Drive</th>
                    <th scope="col">Score</th>
                  </tr>
                </thead>
                <tbody>
                  {order.map((c, i) => (
                    <tr key={c.id} data-on={c.id === shown.id || undefined}>
                      <th scope="row">
                        <button type="button" aria-pressed={c.id === shown.id} onClick={() => pick(c.id)}>
                          {i + 1}. ({c.xy[0].toFixed(2)}, {c.xy[1].toFixed(2)})
                        </button>
                        {c.id === chosen.id && " chosen"}
                      </th>
                      <td>{c.informationNat.toFixed(2)}</td>
                      <td>{c.travelS.toFixed(1)} s</td>
                      <td>{c.scoreNat.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
          <p className="note">
            Fog trial {d.trial}, information-driven robot, {seconds} s in. While driving, the robot skips spots too far
            away to win. Their scores were worked out afterwards with the same {d.supportSize} test positions, and the
            rerun was checked to match the recorded trial exactly.
          </p>
        </li>
      </ol>
    </div>
  );
}


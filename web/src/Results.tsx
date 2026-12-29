// ==========================================================
// web/src/Results.tsx
// ==========================================================
// The 480 recorded runs: how many had found the box by any moment,
// every trial side by side, and the registered comparisons.

import { useEffect, useMemo, useState } from "react";
import { scaleLinear } from "d3-scale";
import {
  CONDS,
  COND_DETAIL,
  COND_NAME,
  CTRLS,
  CTRL_LABEL,
  SHOWN,
  fmtM,
  fmtS,
  load,
  type Comparison,
  type Cond,
  type Ctrl,
  type Pair,
  type Results as Data,
  type V2,
} from "./data";
import Failed from "./Failed";
import { useWidth } from "./hooks";
import { PathSample, TickIcon, WeatherIcon, WeatherPicker } from "./Icons";

const END = 30;
const DASH: Record<Ctrl, string | undefined> = { info: undefined, blind: "8 5", fixed: "2.5 3.5" };
const index = (c: Ctrl) => CTRLS.indexOf(c);

// ------------------------------------------
// foundBy
// ------------------------------------------
// How many of a robot's trials had found the box by a time.
const foundBy = (pairs: Pair[], c: Ctrl, t: number) =>
  pairs.filter(p => p.dwellStart[index(c)] !== null && p.timeScoreS[index(c)] <= t).length;

// ------------------------------------------
// Results
// ------------------------------------------
// Loads the results; `condition` and `trial` are those in the yard,
// where the trial picker starts.
export default function Results({
  condition,
  trial,
  onOpen,
}: {
  condition: Cond;
  trial: number;
  onOpen: (c: Cond, trial: number) => void;
}) {
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setFailed(false);
    load<Data>("results.json")
      .then(d => live && setData(d))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [attempt]);

  if (failed) return <Failed what="The results" onRetry={() => setAttempt(a => a + 1)} />;
  if (!data) return <p className="waiting">Loading the results…</p>;
  const { info, fixed, blind } = data.summary.C2;
  const missed = fixed.n - fixed.successCount;
  return (
    <>
      <p className="intro">
        Each weather has {data.n} trials, and in each trial the three robots face the same hidden box and the same
        random noise. In fog the information-driven robot found the box in {info.successCount} of {info.n}, typically at{" "}
        {fmtS(info.medianTimeScoreS)}. The fixed route typically took {fmtS(fixed.medianTimeScoreS)} and missed {missed}
        . The physics-blind robot {blind.successCount === 0 ? "never found it" : `found it in ${blind.successCount}`}.
      </p>
      <Race data={data} />
      <Trials data={data} start={{ condition, trial }} onOpen={onOpen} />
      <Tests data={data} />
    </>
  );
}

// ------------------------------------------
// Race
// ------------------------------------------
// Four small charts with one shared time: how many of the 40 trials
// had found the box by then. On a phone all four stay in view while
// the time moves, so the robots are named once, above them.
function Race({ data }: { data: Data }) {
  const [t, setT] = useState(END);
  return (
    <section className="race plate" aria-labelledby="race-title">
      <div className="race-head">
        <h3 id="race-title">How many had found the box by {t === END ? "the end" : `${fmtS(t)}`}</h3>
        <div className="slider">
          <input
            type="range"
            min={0}
            max={END}
            step={0.5}
            value={t}
            aria-label="Time"
            aria-valuetext={fmtS(t)}
            onChange={e => setT(Number(e.target.value))}
          />
          <small aria-hidden="true">
            <span>Start</span>
            <span>30 s</span>
          </small>
        </div>
      </div>
      <ul className="race-key" aria-hidden="true">
        {SHOWN.map(r => (
          <li key={r}>
            <PathSample ctrl={r} />
            {CTRL_LABEL[r]}
          </li>
        ))}
      </ul>
      <div className="race-charts">
        {CONDS.map(c => (
          <article key={c}>
            <h4>
              <WeatherIcon condition={c} />
              {COND_NAME[c]}
            </h4>
            <Curve pairs={data.paired[c]} t={t} setT={setT} label={COND_DETAIL[c]} />
            <table>
              <thead className="sr-only">
                <tr>
                  <th scope="col">Robot</th>
                  <th scope="col">Found</th>
                  <th scope="col">Median time</th>
                </tr>
              </thead>
              <tbody>
                {SHOWN.map(r => (
                  <tr key={r}>
                    <th scope="row">
                      <PathSample ctrl={r} />
                      <span>{CTRL_LABEL[r]}</span>
                    </th>
                    <td>
                      <b>{foundBy(data.paired[c], r, t)}</b> of {data.n}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
        ))}
      </div>
      <details>
        <summary>Medians and 95% intervals</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label="Medians and intervals">
          <table>
            <thead>
              <tr>
                <th scope="col">Condition</th>
                <th scope="col">Robot</th>
                <th scope="col">Found</th>
                <th scope="col">95% interval</th>
                <th scope="col">Median time</th>
                <th scope="col">95% interval</th>
              </tr>
            </thead>
            <tbody>
              {CONDS.flatMap(c =>
                SHOWN.map((r, i) => {
                  const s = data.summary[c][r];
                  return (
                    <tr key={`${c}${r}`} data-first={i === 0 || undefined}>
                      <th scope="row">{i === 0 ? COND_NAME[c] : <span className="sr-only">{COND_NAME[c]}</span>}</th>
                      <td>{CTRL_LABEL[r]}</td>
                      <td>
                        {s.successCount} of {s.n}
                      </td>
                      <td>
                        {(100 * s.successWilson95[0]).toFixed(1)}% to {(100 * s.successWilson95[1]).toFixed(1)}%
                      </td>
                      <td>{fmtS(s.medianTimeScoreS)}</td>
                      <td>{between(s.timeScoreCi95)}</td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      </details>
      <p className="note">
        The time is the moment from which the best guess stays within 10 cm of the box for five scans in a row. Runs
        that never get there count as 30 s in the medians. Success intervals are Wilson intervals.
      </p>
    </section>
  );
}

/** An interval in words, "2 s to 3 s". */
const between = (v: V2) => `${fmtS(v[0])} to ${fmtS(v[1])}`;

// ------------------------------------------
// Curve
// ------------------------------------------
// One condition: a step up for every trial that finds the box.
function Curve({ pairs, t, setT, label }: { pairs: Pair[]; t: number; setT: (t: number) => void; label: string }) {
  const [ref, width] = useWidth();
  const small = width < 220,
    height = small ? 138 : 178,
    m = { l: 24, r: 8, t: 10, b: 24 };
  const x = scaleLinear()
    .domain([0, END])
    .range([m.l, width - m.r]);
  const y = scaleLinear()
    .domain([0, pairs.length])
    .range([height - m.b, m.t]);
  const path = (c: Ctrl) => {
    const times = pairs
      .filter(p => p.dwellStart[index(c)] !== null)
      .map(p => p.timeScoreS[index(c)])
      .sort((a, b) => a - b);
    let d = `M${x(0)} ${y(0)}`;
    times.forEach((s, i) => (d += `H${x(s).toFixed(1)}V${y(i + 1).toFixed(1)}`));
    return `${d}H${x(END)}`;
  };
  const summary = SHOWN.map(c => `${CTRL_LABEL[c]} ${foundBy(pairs, c, t)}`).join(", ");
  return (
    <div className="curve-box" ref={ref}>
      {width > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={`${label}, trials that had found the box by ${fmtS(t)}: ${summary}, of ${pairs.length}`}
          onPointerDown={e => {
            const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
            setT(Math.min(END, Math.max(0, Math.round(2 * x.invert(px)) / 2)));
          }}
        >
          {[0, 20, 40].map(v => (
            <g key={v}>
              <line className="grid" x1={m.l} x2={width - m.r} y1={y(v)} y2={y(v)} />
              <text x={m.l - 5} y={y(v)} dy="0.34em" textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          {(small ? [0, 15, 30] : [0, 10, 20, 30]).map(v => (
            <text key={v} x={x(v)} y={height - 5} textAnchor={v === 0 ? "start" : v === 30 ? "end" : "middle"}>
              {v === 30 ? "30 s" : v}
            </text>
          ))}
          {t < END && <line className="cursor" x1={x(t)} x2={x(t)} y1={m.t - 6} y2={height - m.b} />}
          {[...SHOWN].reverse().map(c => (
            <path key={c} d={path(c)} stroke={`var(--${c})`} strokeDasharray={DASH[c]} />
          ))}
          {[...SHOWN].reverse().map(c => (
            <circle key={c} cx={x(t)} cy={y(foundBy(pairs, c, t))} r="4.5" fill={`var(--${c})`} />
          ))}
        </svg>
      )}
    </div>
  );
}


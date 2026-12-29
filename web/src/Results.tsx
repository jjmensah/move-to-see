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

// ------------------------------------------
// Trials
// ------------------------------------------
// Every trial of one condition as a column with a mark per robot,
// sorted by the information-driven time. A slider under the chart
// picks one, which can then be opened in the replay.
function Trials({
  data,
  start,
  onOpen,
}: {
  data: Data;
  start: { condition: Cond; trial: number };
  onOpen: (c: Cond, trial: number) => void;
}) {
  const [own, setOwn] = useState<{ condition: Cond; trial: number } | null>(null);
  const { condition, trial } = own ?? start;
  const order = useMemo(() => {
    const at = (p: Pair, c: Ctrl) => (p.dwellStart[index(c)] === null ? 99 : p.timeScoreS[index(c)]);
    return [...data.paired[condition]].sort(
      (a, b) => at(a, "info") - at(b, "info") || at(a, "fixed") - at(b, "fixed") || a.trial - b.trial,
    );
  }, [data, condition]);
  const place = order.findIndex(p => p.trial === trial);
  const pair = order[place];
  const pick = (i: number) => setOwn({ condition, trial: order[i].trial });

  return (
    <section className="trials plate" aria-labelledby="trials-title">
      <div className="trials-head">
        <h3 id="trials-title">Trial by trial</h3>
        <WeatherPicker label="Results condition" value={condition} onPick={c => setOwn({ condition: c, trial })} />
      </div>
      <div className="trials-body">
        <Columns order={order} place={place} onPick={pick} label={COND_DETAIL[condition]} />
        <div className="trial-card" aria-live="polite">
          <h4>
            Trial {pair.trial} in {condition === "C4" ? "clear air, white box" : COND_NAME[condition].toLowerCase()}
          </h4>
          <dl>
            {SHOWN.map(c => {
              const i = index(c);
              const never = pair.dwellStart[i] === null;
              return (
                <div key={c}>
                  <dt>
                    <Mark ctrl={c} />
                    {CTRL_LABEL[c]}
                  </dt>
                  <dd>
                    <b>{never ? "Never found" : `Found at ${fmtS(pair.timeScoreS[i])}`}</b>
                    <span>{fmtM(pair.finalErrorM[i])} off at the end</span>
                  </dd>
                </div>
              );
            })}
          </dl>
          <button type="button" className="button solid" onClick={() => onOpen(condition, pair.trial)}>
            Open in the replay
          </button>
        </div>
      </div>
      <details>
        <summary>All {data.n} trials as a table</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label="Every trial">
          <table>
            <thead>
              <tr>
                <th scope="col">Trial</th>
                {SHOWN.map(c => (
                  <th scope="col" key={c}>
                    {CTRL_LABEL[c]}
                  </th>
                ))}
                <th scope="col">
                  <span className="sr-only">Replay</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {data.paired[condition].map(p => (
                <tr key={p.trial} data-on={p.trial === trial || undefined}>
                  <th scope="row">{p.trial}</th>
                  {SHOWN.map(c => (
                    <td key={c}>{p.dwellStart[index(c)] === null ? "Never found" : fmtS(p.timeScoreS[index(c)])}</td>
                  ))}
                  <td>
                    <button
                      type="button"
                      aria-label={`Open trial ${p.trial} in the replay`}
                      onClick={() => onOpen(condition, p.trial)}
                    >
                      Open
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

// ------------------------------------------
// Mark
// ------------------------------------------
// Each robot's mark: a disc, a square or a triangle.
const SHAPE: Record<Ctrl, string> = {
  info: "M-5 0a5 5 0 1 0 10 0a5 5 0 1 0 -10 0z",
  fixed: "M-4.3 -4.3h8.6v8.6h-8.6z",
  blind: "M0 -5.6 5.6 4.4h-11.2z",
};
const Mark = ({ ctrl }: { ctrl: Ctrl }) => (
  <svg viewBox="-8 -8 16 16" width="18" height="18" aria-hidden="true">
    <path d={SHAPE[ctrl]} fill={`var(--${ctrl})`} />
  </svg>
);

// ------------------------------------------
// Columns
// ------------------------------------------
// The chart behind the picker: lower is sooner, and the top row is
// for runs that never found the box.
function Columns({
  order,
  place,
  onPick,
  label,
}: {
  order: Pair[];
  place: number;
  onPick: (i: number) => void;
  label: string;
}) {
  const [ref, width] = useWidth();
  const height = 330,
    m = { l: 50, r: 6, t: 20, b: 14 };
  const step = (width - m.l - m.r) / order.length;
  const x = (i: number) => m.l + step * (i + 0.5);
  const y = scaleLinear()
    .domain([0, END])
    .range([height - m.b, m.t + 34]);
  const at = (p: Pair, c: Ctrl) => (p.dwellStart[index(c)] === null ? m.t : y(p.timeScoreS[index(c)]));
  const small = Math.min(1, step / 13);
  return (
    <div className="columns" ref={ref}>
      {width > 0 && (
        <>
          <svg width={width} height={height} role="img" aria-label={`${label}: the time of each robot in every trial`}>
            {[0, 10, 20, 30].map(v => (
              <g key={v}>
                <line className="grid" x1={m.l} x2={width - m.r} y1={y(v)} y2={y(v)} />
                <text x={m.l - 9} y={y(v)} dy="0.34em" textAnchor="end">
                  {v === 30 ? "30 s" : v}
                </text>
              </g>
            ))}
            <text x={m.l - 9} y={m.t} dy="0.34em" textAnchor="end">
              Never
            </text>
            <rect className="here" x={x(place) - step / 2 - 2} y="0" width={step + 4} height={height} rx="6" />
            {order.map((p, i) => {
              const ys = CTRLS.map(c => at(p, c));
              return (
                <g key={p.trial}>
                  <line className="stem" x1={x(i)} x2={x(i)} y1={Math.min(...ys)} y2={Math.max(...ys)} />
                  {[...SHOWN].reverse().map(c => (
                    <path
                      key={c}
                      d={SHAPE[c]}
                      fill={`var(--${c})`}
                      transform={`translate(${x(i)} ${at(p, c)}) scale(${i === place ? Math.max(1, small * 1.25) : small})`}
                    />
                  ))}
                </g>
              );
            })}
          </svg>
          <input
            type="range"
            min={0}
            max={order.length - 1}
            value={place}
            style={{ left: m.l, width: width - m.l - m.r }}
            aria-label="Trial, from the soonest to the latest"
            aria-valuetext={`Trial ${order[place].trial}`}
            onChange={e => onPick(Number(e.target.value))}
          />
        </>
      )}
    </div>
  );
}

// ------------------------------------------
// Tests
// ------------------------------------------
// The registered comparisons, each with its median paired difference
// on one scale.
function Tests({ data }: { data: Data }) {
  const rows = (h: "H1" | "H2") => data.comparisons.filter(c => c.hypothesis === h);
  const all = data.verdicts.H1 && data.verdicts.H2 && data.verdicts.H3;
  return (
    <section className="tests" aria-labelledby="tests-title">
      <h3 id="tests-title">The three claims, written down before the runs</h3>
      <p>
        {all ? "All three held. " : ""}Each line compares the two robots trial by trial. Left of zero means the
        information-driven robot was faster. The bar is the 95% interval of the median difference.
      </p>
      <Claim id="H1" ok={data.verdicts.H1} text="It finds a black box sooner than the fixed route.">
        {rows("H1").map(c => (
          <Row key={c.condition} c={c} />
        ))}
      </Claim>
      <Claim
        id="H2"
        ok={data.verdicts.H2}
        text="In fog and sunlight it finds the box sooner than the physics-blind robot."
      >
        {rows("H2").map(c => (
          <Row key={c.condition} c={c} />
        ))}
      </Claim>
      <Claim
        id="H3"
        ok={data.verdicts.H3}
        text="With a white box in clear air, knowing the physics makes no difference."
      >
        <div className="test-row">
          <span>{COND_NAME.C4}</span>
          <Interval
            v={data.control.medianPairedDifferenceS}
            ci={data.control.differenceCi95}
            margin={data.control.marginS}
          />
          <b className="num">{fmtS(data.control.medianPairedDifferenceS)}</b>
          <small>
            Interval {between(data.control.differenceCi95)}, inside the allowed ±{fmtS(data.control.marginS)}. This is
            about the median trial, not every trial.
          </small>
        </div>
      </Claim>
      <p className="note">
        One-sided paired Wilcoxon signed-rank tests on the time, with p-values Holm-adjusted over all five comparisons
        of the first two claims.
      </p>
    </section>
  );
}

function Claim({ id, ok, text, children }: { id: string; ok: boolean; text: string; children: React.ReactNode }) {
  return (
    <div className="claim">
      <h4>
        <span className="num">{id}</span> {text}
        <em data-ok={ok || undefined}>
          {ok && <TickIcon />}
          {ok ? "Supported" : "Not supported"}
        </em>
      </h4>
      {children}
    </div>
  );
}

function Row({ c }: { c: Comparison }) {
  return (
    <div className="test-row">
      <span>{COND_NAME[c.condition]}</span>
      <Interval v={c.medianPairedDifferenceS} ci={c.differenceCi95} />
      <b className="num">{fmtS(c.medianPairedDifferenceS)}</b>
      <small>
        Interval {between(c.differenceCi95)}. Faster in {c.infoFaster}, tied in {c.ties}, slower in {c.infoSlower}. p ={" "}
        <PValue p={c.pHolm} />
      </small>
    </div>
  );
}

// ------------------------------------------
// PValue
// ------------------------------------------
// Small p-values as a power of ten.
function PValue({ p }: { p: number }) {
  if (p >= 0.001) return <>{p.toFixed(4)}</>;
  const [mantissa, exponent] = p.toExponential(1).split("e");
  return (
    <>
      {mantissa}×10<sup>{exponent.replace("-", "−")}</sup>
    </>
  );
}

// ------------------------------------------
// Interval
// ------------------------------------------
// A median and its interval on the shared scale from 25 s faster to
// 5 s slower, with the allowed margin shaded for the control.
function Interval({ v, ci, margin }: { v: number; ci: V2; margin?: number }) {
  const at = (s: number) => `${(100 * (s + 25)) / 30}%`;
  return (
    <span className="interval" aria-hidden="true">
      {margin !== undefined && (
        <i className="margin" style={{ left: at(-margin), right: `calc(100% - ${at(margin)})` }} />
      )}
      <i className="zero" style={{ left: at(0) }} />
      <i className="bar" style={{ left: at(ci[0]), right: `calc(100% - ${at(ci[1])})` }} />
      <i className="dot" style={{ left: at(v) }} />
    </span>
  );
}

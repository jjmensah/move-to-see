// ==========================================================
// web/src/Sensor.tsx
// ==========================================================
// What the laser can measure, for any box, fog and sunlight on the
// exported grid. The box in the picture, both curves and the sentence
// share one distance, so dragging the box moves all of them.

import { useEffect, useState, type PointerEvent } from "react";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { CONDS, COND_NAME, load, type Cond, type SensorGrid, type World } from "./data";
import Failed from "./Failed";
import { useWidth } from "./hooks";
import { WeatherPicker } from "./Icons";
import { sensorIndex } from "./lib/metrics";

/** Grid indices of the chosen reflectivity, visibility and sunlight. */
type Pick = { rho: number; vis: number; sun: number };

// ------------------------------------------
// nearest
// ------------------------------------------
// Index of the grid value closest to v.
const nearest = (values: number[], v: number) =>
  values.reduce((best, x, i) => (Math.abs(x - v) < Math.abs(values[best] - v) ? i : best), 0);

// ------------------------------------------
// Sensor
// ------------------------------------------
// Loads the grid and holds the chosen point on it.
export default function Sensor({ world, condition }: { world: World; condition: Cond }) {
  const [grid, setGrid] = useState<SensorGrid | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [picked, setPicked] = useState<Pick | null>(null);
  const [cursor, setCursor] = useState(124);

  useEffect(() => {
    let live = true;
    setFailed(false);
    load<SensorGrid>("sensor.json")
      .then(g => live && setGrid(g))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [attempt]);

  if (failed) return <Failed what="The sensor curves" onRetry={() => setAttempt(a => a + 1)} />;
  if (!grid) return <p className="waiting">Loading the sensor model…</p>;

  const preset = (c: Cond): Pick => {
    const k = world.conditions[c];
    return {
      rho: nearest(grid.rho, k.rho),
      vis: nearest(grid.visibilityM, k.visibilityM),
      sun: nearest(grid.sun, k.sun),
    };
  };
  // Until something is moved, the section follows the weather in the yard.
  const p = picked ?? preset(condition);
  const active = CONDS.find(c => {
    const q = preset(c);
    return q.rho === p.rho && q.vis === p.vis && q.sun === p.sun;
  });
  const curve = grid.curves[sensorIndex(p.rho, p.vis, p.sun)];
  const white = grid.curves[sensorIndex(nearest(grid.rho, 0.9), grid.visibilityM.length - 1, 0)];
  const range = grid.rangeM[cursor];
  const back = Math.round(100 * curve.pd[cursor]);
  const usable = curve.pd[cursor] >= 0.5;
  const clear = grid.visibilityM[p.vis] >= 10000;

  return (
    <div className="sensor plate">
      <div className="sensor-controls">
        <WeatherPicker label="Tested condition" value={active ?? null} onPick={c => setPicked(preset(c))} />
        <Slider
          label="How much light the box returns"
          value={`${Math.round(100 * grid.rho[p.rho])}%`}
          ends={["Black", "White"]}
          max={grid.rho.length - 1}
          at={p.rho}
          onChange={rho => setPicked({ ...p, rho })}
        />
        <Slider
          label="Visibility in the fog"
          value={clear ? "Clear air" : `${grid.visibilityM[p.vis]} m`}
          ends={["Thick fog", "Clear"]}
          max={grid.visibilityM.length - 1}
          at={p.vis}
          onChange={vis => setPicked({ ...p, vis })}
        />
        <Slider
          label="Sunlight"
          value={grid.sun[p.sun] === 0 ? "None" : `${Math.round(100 * grid.sun[p.sun])}% of full sun`}
          ends={["None", "Full sun"]}
          max={grid.sun.length - 1}
          at={p.sun}
          onChange={sun => setPicked({ ...p, sun })}
        />
        <p className="note">
          {clear ? "Clear air" : "Fog this thick"} takes{" "}
          {(100 * (1 - Math.exp(-grid.extinctionPerM[p.vis]))).toFixed(clear ? 2 : 0)}% of the light over every metre,
          out and back.
        </p>
      </div>
      <div className="sensor-view">
        <div className="sensor-say">
          <Hundred n={back} />
          <p aria-live="polite">
            At <b className="num">{range.toFixed(2)} m</b>, <b className="num">{back} of 100 beams</b> come back
            {usable ? (
              <>
                {" "}
                with range noise of about <b className="num">{(1000 * curve.sigmaM[cursor]).toFixed(1)} mm</b>.
              </>
            ) : (
              "."
            )}
          </p>
        </div>
        <Curves
          grid={grid}
          curve={curve}
          white={white}
          cursor={cursor}
          setCursor={setCursor}
          shade={grid.rho[p.rho]}
          fog={clear ? 0 : grid.extinctionPerM[p.vis] / grid.extinctionPerM[0]}
          sun={grid.sun[p.sun]}
        />
        <p className="note">
          For one beam that meets the box head on with nothing in the way. Range noise is one standard deviation before
          any phase-unwrapping errors, drawn where at least half the beams come back, and least certain close to that
          limit.{active ? ` These are the settings of the ${COND_NAME[active].toLowerCase()} trials.` : ""}
        </p>
      </div>
    </div>
  );
}

// ------------------------------------------
// Hundred
// ------------------------------------------
// A hundred beams as dots, filled for those that come back.
function Hundred({ n }: { n: number }) {
  return (
    <svg className="hundred" viewBox="0 0 200 50" aria-hidden="true">
      {Array.from({ length: 100 }, (_, i) => (
        <circle
          key={i}
          cx={5 + 10 * Math.floor(i / 5)}
          cy={5 + 10 * (i % 5)}
          r="3.6"
          fill={i < n ? "var(--ink)" : "none"}
          stroke={i < n ? "var(--ink)" : "var(--faint)"}
        />
      ))}
    </svg>
  );
}

// ------------------------------------------
// Curves
// ------------------------------------------
// The box in front of the sensor, the share of beams that come back
// and the range noise, one above the other on one distance axis.
const TOP = 92,
  SHARE = [118, 268],
  NOISE = [318, 418],
  HEIGHT = 452;

function Curves({
  grid,
  curve,
  white,
  cursor,
  setCursor,
  shade,
  fog,
  sun,
}: {
  grid: SensorGrid;
  curve: SensorGrid["curves"][number];
  white: SensorGrid["curves"][number];
  cursor: number;
  setCursor: (i: number) => void;
  shade: number;
  fog: number;
  sun: number;
}) {
  const [ref, width] = useWidth();
  const m = { l: 46, r: 26 };
  const r = grid.rangeM,
    far = r[r.length - 1];
  const x = scaleLinear()
    .domain([0, far])
    .range([m.l, width - m.r]);
  const share = scaleLinear().domain([0, 1]).range([SHARE[1], SHARE[0]]);
  const noise = scaleLinear().domain([0, 0.1]).range([NOISE[1], NOISE[0]]).clamp(true);
  const draw = (values: number[], y: (v: number) => number, c: typeof curve | null) =>
    line<number>()
      .defined((_, i) => c === null || c.pd[i] >= 0.5)
      .x((_, i) => x(r[i]))
      .y(y)(values) ?? "";
  const at = x(r[cursor]);
  const seen = curve.pd[cursor];
  const half = curve.r50M <= far;
  const follow = (e: PointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch" && e.type === "pointermove") return;
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    setCursor(nearest(r, x.invert(px)));
  };
  const grey = Math.round(16 + 239 * shade ** 0.75);
  return (
    <div className="curves" ref={ref}>
      {width > 0 && (
        <>
          <svg
            width={width}
            height={HEIGHT}
            role="img"
            aria-label="Share of beams that come back, and range noise, against distance"
            onPointerDown={follow}
            onPointerMove={follow}
          >
            <defs>
              <linearGradient id="beam" x1={x(0)} x2={at} gradientUnits="userSpaceOnUse">
                <stop offset="0" stopColor="var(--ink)" stopOpacity="0.42" />
                <stop offset="1" stopColor="var(--ink)" stopOpacity={0.04 + 0.3 * seen} />
              </linearGradient>
              <linearGradient id="murk" x1={x(0)} x2={x(far)} gradientUnits="userSpaceOnUse">
                <stop offset="0" stopColor="var(--fog)" stopOpacity="0" />
                <stop offset="1" stopColor="var(--fog)" stopOpacity={0.85 * fog} />
              </linearGradient>
              <radialGradient id="glare" cx="0.85" cy="0" r="1">
                <stop offset="0" stopColor="var(--glare)" stopOpacity={0.85 * sun} />
                <stop offset="1" stopColor="var(--glare)" stopOpacity="0" />
              </radialGradient>
            </defs>

            <g>
              <rect x={x(0)} y="0" width={width - x(0)} height={TOP - 4} rx="10" fill="url(#glare)" />
              <path d={`M${x(0) - 4} 46 L${at} 12 V78 Z`} fill="url(#beam)" />
              <rect
                x={at}
                y="12"
                width="25"
                height="66"
                rx="3"
                fill={`rgb(${grey} ${grey} ${grey})`}
                stroke="var(--box-line)"
                strokeWidth="1.5"
              />
              <rect x={x(0)} y="0" width={width - x(0)} height={TOP - 4} rx="10" fill="url(#murk)" />
              <g transform={`translate(${x(0) - 22} 46)`}>
                <rect x="-14" y="-9" width="30" height="18" rx="5" fill="var(--ink)" />
                <circle r="6" fill="var(--haze)" />
              </g>
            </g>

            <text className="title" x={m.l} y={SHARE[0] - 9}>
              Beams that come back, out of 100
            </text>
            {[0, 0.5, 1].map(v => (
              <g key={v}>
                <line className="grid" x1={m.l} x2={width - m.r} y1={share(v)} y2={share(v)} />
                <text x={m.l - 9} y={share(v)} dy="0.34em" textAnchor="end">
                  {100 * v}
                </text>
              </g>
            ))}
            <path className="other" d={draw(white.pd, share, null)} />
            <path className="curve" d={draw(curve.pd, share, null)} />
            {half && <line className="drop" x1={x(curve.r50M)} x2={x(curve.r50M)} y1={share(0.5)} y2={share(0)} />}

            <text className="title" x={m.l} y={NOISE[0] - 9}>
              Range noise, in mm
            </text>
            {[0, 0.05, 0.1].map(v => (
              <g key={v}>
                <line className="grid" x1={m.l} x2={width - m.r} y1={noise(v)} y2={noise(v)} />
                <text x={m.l - 9} y={noise(v)} dy="0.34em" textAnchor="end">
                  {1000 * v}
                </text>
              </g>
            ))}
            <path className="other" d={draw(white.sigmaM, noise, white)} />
            <path className="curve" d={draw(curve.sigmaM, noise, curve)} />

            {[0, 1, 2, 3, 4, 5].map(v => (
              <text key={v} x={x(v)} y={HEIGHT - 12} textAnchor="middle">
                {v === 5 ? "5 m" : v}
              </text>
            ))}
            <line className="cursor" x1={at} x2={at} y1="78" y2={NOISE[1]} />
            {half && (
              <text
                className="strong"
                x={x(curve.r50M) + (curve.r50M > far * 0.72 ? -10 : 10)}
                y={share(0.5) - (curve.r50M > far * 0.72 ? -20 : 8)}
                textAnchor={curve.r50M > far * 0.72 ? "end" : "start"}
              >
                half at {curve.r50M.toFixed(2)} m
              </text>
            )}
            <circle className="here" cx={at} cy={share(seen)} r="6" />
            {seen >= 0.5 && <circle className="here" cx={at} cy={noise(curve.sigmaM[cursor])} r="6" />}
          </svg>
          <input
            type="range"
            min={0}
            max={r.length - 1}
            value={cursor}
            style={{ left: m.l - 12, width: width - m.l - m.r + 24 }}
            aria-label="Distance to the box"
            aria-valuetext={`${r[cursor].toFixed(2)} m, ${Math.round(100 * seen)} of 100 beams come back`}
            onChange={e => setCursor(Number(e.target.value))}
          />
          <p className="legend">
            <span>
              <i className="solid" /> This box
            </span>
            <span>
              <i className="dashed" /> White box in clear air
            </span>
            <span>Drag the box to change the distance.</span>
          </p>
        </>
      )}
    </div>
  );
}

// ------------------------------------------
// Slider
// ------------------------------------------
// A labelled slider over grid values, with a word at each end.
function Slider({
  label,
  value,
  ends,
  max,
  at,
  onChange,
}: {
  label: string;
  value: string;
  ends: [string, string];
  max: number;
  at: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="slider">
      <span>
        {label} <b className="num">{value}</b>
      </span>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        value={at}
        onChange={e => onChange(Number(e.target.value))}
        aria-valuetext={value}
      />
      <small aria-hidden="true">
        <span>{ends[0]}</span>
        <span>{ends[1]}</span>
      </small>
    </label>
  );
}

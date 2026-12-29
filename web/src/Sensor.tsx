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


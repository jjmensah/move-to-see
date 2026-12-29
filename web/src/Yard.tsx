// ==========================================================
// web/src/Yard.tsx
// ==========================================================
// The yard seen from above, in world metres with y up, and the marks
// that go on it. Everything passes through `sx` and `sy`, so a metre
// has the same length on both axes. Used by the replay's map view
// and by the planner section.

import type { ReactNode } from "react";
import type { World } from "./data";
import { useSize } from "./hooks";
import { ellipse } from "./lib/geometry";
import type { Scans } from "./lib/scans";

// ------------------------------------------
// Scale
// ------------------------------------------
// Drawing units per metre and the margin that holds the axis labels.
export const PX = 56;
const PAD = 30;

// ------------------------------------------
// Frame
// ------------------------------------------
// World-to-drawing mapping of the yard. `k` undoes the drawing's
// scale, for text and lines that keep their size on screen.
export type Frame = { sx: (x: number) => number; sy: (y: number) => number; w: number; h: number; k: number };

// ------------------------------------------
// frame
// ------------------------------------------
// Builds the mapping for a world drawn `width` by `height` pixels.
export function frame(world: World, width = 0, height = 0): Frame {
  const [x0, x1, y0, y1] = world.arena;
  const w = (x1 - x0) * PX + PAD + 12,
    h = (y1 - y0) * PX + PAD + 12;
  const scale = Math.min(width / w, height ? height / h : Infinity);
  return { sx: x => PAD + (x - x0) * PX, sy: y => 12 + (y1 - y) * PX, w, h, k: scale > 0 ? 1 / scale : 1 };
}

// ------------------------------------------
// YardBase
// ------------------------------------------
// Floor, metre grid, rough ground, search region, fixed route, walls
// and crates.
function YardBase({ world, f, showRoute }: { world: World; f: Frame; showRoute: boolean }) {
  const [x0, x1, y0, y1] = world.arena;
  const along = (a: number, b: number) => Array.from({ length: Math.floor(b - a) + 1 }, (_, i) => a + i);
  const rect = (lo: ArrayLike<number>, hi: ArrayLike<number>) => ({
    x: f.sx(lo[0]),
    y: f.sy(hi[1]),
    width: (hi[0] - lo[0]) * PX,
    height: (hi[1] - lo[1]) * PX,
  });
  const [hx, hy] = world.targetHalf;
  const { lo, hi } = world.prior;
  return (
    <g>
      <defs>
        <clipPath id="yard-clip">
          <rect {...rect([x0, y0], [x1, y1])} />
        </clipPath>
        <pattern id="gravel" width="17" height="15" patternUnits="userSpaceOnUse">
          <g fill="var(--stone)">
            <circle cx="3" cy="4" r="2.1" />
            <circle cx="11" cy="2.6" r="1.3" />
            <circle cx="14" cy="9.5" r="2" />
            <circle cx="7" cy="11" r="1.5" />
          </g>
        </pattern>
      </defs>
      <rect {...rect([x0, y0], [x1, y1])} fill="var(--floor)" />
      <g stroke="var(--floor-line)" strokeWidth={f.k}>
        {along(x0 + 1, x1 - 1).map(x => (
          <line key={`x${x}`} x1={f.sx(x)} x2={f.sx(x)} y1={f.sy(y0)} y2={f.sy(y1)} />
        ))}
        {along(y0 + 1, y1 - 1).map(y => (
          <line key={`y${y}`} x1={f.sx(x0)} x2={f.sx(x1)} y1={f.sy(y)} y2={f.sy(y)} />
        ))}
      </g>
      <g fontSize={13 * f.k} className="axis">
        {[2, 4, 6, 8, 10].map(x => (
          <text key={`tx${x}`} x={f.sx(x)} y={f.sy(y0) + 6 * f.k} textAnchor="middle" dominantBaseline="hanging">
            {x === 10 ? "10 m" : x}
          </text>
        ))}
        {[2, 4, 6].map(y => (
          <text key={`ty${y}`} x={f.sx(x0) - 6 * f.k} y={f.sy(y)} textAnchor="end" dominantBaseline="central">
            {y}
          </text>
        ))}
      </g>
      {world.rough.map(([a, b, c, d], i) => (
        <rect key={i} {...rect([a, c], [b, d])} fill="url(#gravel)" />
      ))}
      {showRoute && (
        <polyline
          points={world.fixedRoute.map(([x, y]) => `${f.sx(x)},${f.sy(y)}`).join(" ")}
          fill="none"
          stroke="var(--fixed)"
          strokeOpacity="0.45"
          strokeWidth={1.6 * f.k}
          strokeDasharray={`${2 * f.k} ${5 * f.k}`}
        />
      )}
      <rect
        {...rect([lo[0] - hx, lo[1] - hy], [hi[0] + hx, hi[1] + hy])}
        fill="none"
        stroke="var(--search)"
        strokeWidth={1.4 * f.k}
        strokeDasharray={`${6 * f.k} ${4 * f.k}`}
      />
      {world.boxes.map((b, i) => (
        <rect
          key={i}
          {...rect(b.lo, b.hi)}
          fill={i < 4 ? "var(--wall)" : "var(--crate)"}
          stroke={i < 4 ? "none" : "var(--edge)"}
          strokeWidth={1.3 * f.k}
        />
      ))}
    </g>
  );
}

// ------------------------------------------
// Robot
// ------------------------------------------
// The rover from above, facing along theta, slightly enlarged so it
// stays visible.
export function Robot({ f, x, y, theta, color }: { f: Frame; x: number; y: number; theta: number; color: string }) {
  const s = Math.max(1.1, 1.1 * Math.min(1.7, f.k * 0.8));
  return (
    <g transform={`translate(${f.sx(x)} ${f.sy(y)}) rotate(${(-theta * 180) / Math.PI}) scale(${s})`}>
      <g fill="var(--wheel)">
        {[-10, 10].flatMap(cx =>
          [-12, 12].map(cy => <rect key={`${cx}${cy}`} x={cx - 6} y={cy - 2.6} width="12" height="5.2" rx="1.6" />),
        )}
      </g>
      <rect x="-15.5" y="-10" width="31" height="20" rx="4.5" fill={color} stroke="var(--floor)" strokeWidth="1.2" />
      <rect x="11.5" y="-5.5" width="2.6" height="11" rx="1.3" fill="#fff" />
      <circle cx="-1" r="5.6" fill="#fff" stroke="var(--wheel)" strokeWidth="1.6" />
    </g>
  );
}

// ------------------------------------------
// Belief
// ------------------------------------------
// The best guess as an outlined box, with the 2-sigma ellipse of the
// belief around it.
export function Belief({
  f,
  world,
  mean,
  cov,
  color,
}: {
  f: Frame;
  world: World;
  mean: ArrayLike<number>;
  cov: [number, number, number];
  color: string;
}) {
  const e = ellipse(cov);
  const cx = f.sx(mean[0]),
    cy = f.sy(mean[1]);
  const [hx, hy] = world.targetHalf;
  return (
    <g fill="none" stroke={color}>
      <ellipse
        cx={cx}
        cy={cy}
        rx={Math.max(e.a * PX, 1.5)}
        ry={Math.max(e.b * PX, 1.5)}
        transform={`rotate(${(-e.angle * 180) / Math.PI} ${cx} ${cy})`}
        fill={color}
        fillOpacity="0.1"
        strokeWidth={1.3 * f.k}
      />
      <rect x={cx - hx * PX} y={cy - hy * PX} width={2 * hx * PX} height={2 * hy * PX} strokeWidth={2.4 * f.k} />
    </g>
  );
}

// ------------------------------------------
// Fov
// ------------------------------------------
// The sensor's reach: 240 degrees wide, out to the 5.6 m limit.
export function Fov({ f, x, y, theta, color }: { f: Frame; x: number; y: number; theta: number; color: string }) {
  const r = 5.6 * PX,
    half = (2 * Math.PI) / 3;
  const cx = f.sx(x),
    cy = f.sy(y);
  const p = (a: number) => `${cx + Math.cos(a) * r},${cy - Math.sin(a) * r}`;
  return (
    <path
      d={`M${cx},${cy}L${p(theta - half)}A${r},${r} 0 1 0 ${p(theta + half)}Z`}
      fill={color}
      fillOpacity="0.07"
      stroke={color}
      strokeOpacity="0.35"
      strokeWidth={f.k}
    />
  );
}

// ------------------------------------------
// Target
// ------------------------------------------
// The real box, black or white as in the trial.
export function Target({ f, world, q, white }: { f: Frame; world: World; q: ArrayLike<number>; white: boolean }) {
  const [hx, hy] = world.targetHalf;
  return (
    <rect
      x={f.sx(q[0] - hx)}
      y={f.sy(q[1] + hy)}
      width={2 * hx * PX}
      height={2 * hy * PX}
      fill={white ? "var(--box-white)" : "var(--box)"}
      stroke={white ? "var(--edge)" : "var(--box-line)"}
      strokeWidth={1.2 * f.k}
    />
  );
}

// ------------------------------------------
// ScanMarks
// ------------------------------------------
// The returns of one recorded scan, and the beams that hit the box.
export function ScanMarks({ f, scans, scan, color }: { f: Frame; scans: Scans; scan: number; color: string }) {
  if (scan < 0) return null;
  const at = (i: number) => `${f.sx(scans.position[i * 3]).toFixed(1)} ${f.sy(scans.position[i * 3 + 1]).toFixed(1)}`;
  const from = `${f.sx(scans.sensor[scan * 3]).toFixed(1)} ${f.sy(scans.sensor[scan * 3 + 1]).toFixed(1)}`;
  let rest = "",
    hits = "",
    beams = "";
  for (let i = scans.first[scan]; i < scans.first[scan + 1]; i++) {
    if (scans.target[i]) {
      hits += `M${at(i)}h0`;
      beams += `M${from}L${at(i)}`;
    } else rest += `M${at(i)}h0`;
  }
  return (
    <g fill="none" stroke={color} strokeLinecap="round">
      <path d={rest} strokeWidth={3 * f.k} strokeOpacity="0.75" />
      <path d={beams} strokeWidth={1.2 * f.k} strokeOpacity="0.6" />
      <path d={hits} strokeWidth={5.5 * f.k} />
    </g>
  );
}

// ------------------------------------------
// YardSvg
// ------------------------------------------
// The yard as one labelled picture; children are clipped to its
// walls.
export function YardSvg({
  world,
  label,
  showRoute = true,
  children,
}: {
  world: World;
  label: string;
  showRoute?: boolean;
  children: (f: Frame) => ReactNode;
}) {
  const [ref, { width, height }] = useSize();
  const f = frame(world, width, height);
  return (
    <svg ref={ref} className="yard-svg" viewBox={`0 0 ${f.w} ${f.h}`} role="img" aria-label={label}>
      <YardBase world={world} f={f} showRoute={showRoute} />
      <g clipPath="url(#yard-clip)">{children(f)}</g>
    </svg>
  );
}

/** A path through world points as an SVG points list. */
export const track = (f: Frame, points: ArrayLike<number>[]) =>
  points.map(p => `${f.sx(p[0]).toFixed(1)},${f.sy(p[1]).toFixed(1)}`).join(" ");

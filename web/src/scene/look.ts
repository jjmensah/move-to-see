// ==========================================================
// web/src/scene/look.ts
// ==========================================================
// The light and air of the yard in each weather and theme. The
// surfaces follow the simulated ones: white crates, grey walls and
// ground, and a box that reflects 5% or 90% of the light. Weather
// changes the light, not the yard, and only the robots carry colour.

import type { Cond, Ctrl } from "../data";
import type { Theme } from "../theme";

// ------------------------------------------
// Look
// ------------------------------------------
// Colours, light levels and haze distances of one weather.
export type Look = {
  haze: string;
  ground: string;
  line: string;
  stone: string;
  wall: string;
  crate: string;
  edge: string;
  sky: string;
  bounce: string;
  sun: string;
  /** Strength of the sky light and of the direct light. */
  ambient: number;
  direct: number;
  /** Direction towards the light. */
  from: [number, number, number];
  /** Where the haze starts and ends, in metres past the yard's centre. */
  near: number;
  far: number;
  /** Opacity of the drifting mist, 0 to 1. */
  mist: number;
};

// ------------------------------------------
// Day and night
// ------------------------------------------
// The clear yard of each theme; the other weathers change it.
const DAY: Look = {
  haze: "#dbe6ec",
  ground: "#d3dee3",
  line: "#9fb1ba",
  stone: "#b7c4ca",
  wall: "#e3ebee",
  crate: "#fbfdfe",
  edge: "#2a3a43",
  sky: "#ffffff",
  bounce: "#c4d2da",
  sun: "#fff4e0",
  ambient: 2.0,
  direct: 1.9,
  from: [-0.55, -0.6, 1.25],
  near: 4,
  far: 26,
  mist: 0,
};

const NIGHT: Look = {
  haze: "#14212b",
  ground: "#324552",
  line: "#587080",
  stone: "#5a707d",
  wall: "#3f5563",
  crate: "#b9c9d2",
  edge: "#0c161d",
  sky: "#bcd3e6",
  bounce: "#2b3f4c",
  sun: "#d8e6ff",
  ambient: 1.9,
  direct: 1.7,
  from: [-0.55, -0.6, 1.25],
  near: 5,
  far: 24,
  mist: 0,
};


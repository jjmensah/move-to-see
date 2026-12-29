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

// ------------------------------------------
// LOOKS
// ------------------------------------------
// Every weather in both themes.
export const LOOKS: Record<Theme, Record<Cond, Look>> = {
  light: {
    C1: DAY,
    C2: {
      ...DAY,
      haze: "#e4e9e8",
      ground: "#d6dddc",
      line: "#aab7b8",
      sky: "#ffffff",
      sun: "#ffffff",
      ambient: 2.5,
      direct: 0.75,
      near: -5,
      far: 10,
      mist: 1,
    },
    C3: {
      ...DAY,
      haze: "#f1efe9",
      ground: "#eeeeea",
      line: "#bdbab2",
      stone: "#d2cfc7",
      wall: "#f4f3ef",
      crate: "#ffffff",
      sky: "#dfeaf6",
      bounce: "#e2e2de",
      sun: "#fff4e2",
      ambient: 1.55,
      direct: 3.1,
      from: [-1.15, -0.35, 0.95],
      near: 4,
      far: 26,
    },
    C4: DAY,
  },
  dark: {
    C1: NIGHT,
    C2: {
      ...NIGHT,
      haze: "#32444f",
      ground: "#3c4f5a",
      line: "#5c717d",
      ambient: 2.3,
      direct: 0.7,
      near: -5,
      far: 10,
      mist: 1,
    },
    C3: {
      ...NIGHT,
      haze: "#23272e",
      ground: "#474f58",
      line: "#747b82",
      stone: "#71777d",
      wall: "#565e66",
      crate: "#cfd2d3",
      sky: "#a4b9d6",
      bounce: "#39414b",
      sun: "#ffe2bf",
      ambient: 1.5,
      direct: 2.7,
      from: [-1.15, -0.35, 0.95],
    },
    C4: NIGHT,
  },
};

// ------------------------------------------
// ROBOT_COLOR
// ------------------------------------------
// Each controller's colour, as in the report's figures. They match
// --info, --blind and --fixed in styles/tokens.css.
export const ROBOT_COLOR: Record<Theme, Record<Ctrl, string>> = {
  light: { info: "#1f5fbf", blind: "#e08a00", fixed: "#33434b" },
  dark: { info: "#7db0ff", blind: "#ffb347", fixed: "#d3dee3" },
};

/** The region where the box may be. */
export const SEARCH_COLOR: Record<Theme, string> = { light: "#c8322b", dark: "#ff8a7f" };

/** The box itself: it reflects 5% of the light, or 90% as the white control. */
export const BOX_COLOR = { black: "#10171b", white: "#ffffff" };

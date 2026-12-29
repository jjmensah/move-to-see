// ==========================================================
// web/src/lib/scans.ts
// ==========================================================
// Reads one trial's scan file (scripts/export_scans.py) and puts
// every laser return where it landed in the yard. Ranges, sensor
// poses, target flags and guesses are all recorded values; this
// file only unpacks them. Checked against Python by test:models.

import type { Cond, Ctrl, V3 } from "../data";

// ------------------------------------------
// ScanHeader
// ------------------------------------------
// The JSON header at the start of the file: beam layout and units.
export type ScanHeader = {
  version: 1;
  condition: Cond;
  trial: number;
  controllers: Ctrl[];
  steps: number;
  rows: number;
  columns: number;
  fovRad: number;
  minElevationRad: number;
  maxElevationRad: number;
  sensorHeightM: number;
  rangeStepM: number;
  stepS: number;
  scanS: number;
  guesses: number;
  guessLowM: V3;
  guessHighM: V3;
};

// ------------------------------------------
// Scans
// ------------------------------------------
// One controller's returns, in the order the beams fired.
export type Scans = {
  /** x, y and z of every return, in metres. */
  position: Float32Array;
  /** When each return's beam fired, in seconds. */
  time: Float32Array;
  /** Beam number of each return within its scan. */
  beam: Uint16Array;
  /** 1 where the return came from the box. */
  target: Uint8Array;
  /** Scan k holds the returns first[k] up to first[k + 1]. */
  first: Uint32Array;
  /** Sensor position at the end of each scan. */
  sensor: Float32Array;
  /** x, y and z of each guess at each step. */
  guesses: Float32Array;
};

export type TrialScans = { header: ScanHeader; controllers: Record<Ctrl, Scans> };

// ------------------------------------------
// readScans
// ------------------------------------------
// Unpacks a decompressed scan file. The robot moves while it scans,
// so each beam gets its own pose between the scan's two ends.
export function readScans(buffer: ArrayBuffer): TrialScans {
  const view = new DataView(buffer);
  const length = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))) as ScanHeader;
  if (header.version !== 1) throw new Error(`scan file version ${header.version} is not supported`);
  let at = 4 + length;
  const controllers = {} as Record<Ctrl, Scans>;
  for (const name of header.controllers) {
    const poses = at;
    const ranges = poses + header.steps * 6 * 4;
    const beams = header.rows * header.columns;
    const flags = ranges + header.steps * beams;
    const cloud = flags + Math.ceil((header.steps * beams) / 8);
    at = cloud + (header.steps + 1) * 3 * header.guesses;
    controllers[name] = {
      ...returns(view, header, poses, ranges, flags),
      guesses: guesses(new Uint8Array(buffer, cloud, at - cloud), header),
    };
  }
  if (at !== buffer.byteLength) throw new Error("scan file has an unexpected length");
  return { header, controllers };
}

// ------------------------------------------
// returns
// ------------------------------------------
// Undoes the difference coding row by row, then places each
// reported range along its beam.
function returns(view: DataView, h: ScanHeader, poses: number, ranges: number, flags: number): Omit<Scans, "guesses"> {
  const beams = h.rows * h.columns;
  const position = new Float32Array(h.steps * beams * 3);
  const time = new Float32Array(h.steps * beams);
  const beam = new Uint16Array(h.steps * beams);
  const target = new Uint8Array(h.steps * beams);
  const first = new Uint32Array(h.steps + 1);
  const sensor = new Float32Array(h.steps * 3);
  let n = 0;
  for (let k = 0; k < h.steps; k++) {
    first[k] = n;
    const pose = (i: number) => view.getFloat32(poses + (k * 6 + i) * 4, true);
    const [x0, y0, a0, x1, y1, a1] = [pose(0), pose(1), pose(2), pose(3), pose(4), pose(5)];
    const turn = Math.atan2(Math.sin(a1 - a0), Math.cos(a1 - a0));
    sensor.set([x1, y1, h.sensorHeightM], k * 3);
    for (let row = 0; row < h.rows; row++) {
      const elevation = h.minElevationRad + (row * (h.maxElevationRad - h.minElevationRad)) / (h.rows - 1);
      const flat = Math.cos(elevation),
        rise = Math.sin(elevation);
      let code = 0;
      for (let column = 0; column < h.columns; column++) {
        const i = row * h.columns + column;
        const byte = k * beams + i;
        code = (code + view.getUint8(ranges + byte)) & 255;
        if (code === 0) continue;
        const r = code * h.rangeStepM;
        const u = i / (beams - 1);
        const angle = a0 + turn * u - h.fovRad / 2 + (column * h.fovRad) / (h.columns - 1);
        position[n * 3] = x0 + (x1 - x0) * u + r * flat * Math.cos(angle);
        position[n * 3 + 1] = y0 + (y1 - y0) * u + r * flat * Math.sin(angle);
        position[n * 3 + 2] = h.sensorHeightM + r * rise;
        time[n] = (k + 1) * h.stepS - h.scanS + (i * h.scanS) / beams;
        beam[n] = i;
        target[n] = (view.getUint8(flags + (byte >> 3)) >> (7 - (byte & 7))) & 1;
        n++;
      }
    }
  }
  first[h.steps] = n;
  return {
    position: position.slice(0, n * 3),
    time: time.slice(0, n),
    beam: beam.slice(0, n),
    target: target.slice(0, n),
    first,
    sensor,
  };
}

// ------------------------------------------
// guesses
// ------------------------------------------
// Scales each byte back to metres. x is stored as differences.
function guesses(bytes: Uint8Array, h: ScanHeader): Float32Array {
  const out = new Float32Array(bytes.length);
  const n = h.guesses;
  for (let k = 0; k <= h.steps; k++) {
    let x = 0;
    for (let j = 0; j < n; j++) {
      const at = k * 3 * n + j;
      x = (x + bytes[at]) & 255;
      const code = [x, bytes[at + n], bytes[at + 2 * n]];
      for (let axis = 0; axis < 3; axis++)
        out[(k * n + j) * 3 + axis] = h.guessLowM[axis] + (code[axis] / 255) * (h.guessHighM[axis] - h.guessLowM[axis]);
    }
  }
  return out;
}

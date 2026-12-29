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


#!/usr/bin/env python3
# ==========================================================
# web/scripts/export_scans.py
# ==========================================================
# Reruns the registered trials and exports every LiDAR scan and a
# sample of the belief for the 3D replay, one file per trial. A file
# is written only if the rerun reproduces the published replay
# exactly: states, belief, error, goals and both beam counts of all
# 60 scans.
#
#   ../.venv/bin/python scripts/export_scans.py [--workers 6]
#
# File layout, gzip-compressed (read by src/lib/scans.ts):
#   uint32 length, then that many bytes of JSON header; then for
#   each controller in the header's order
#     float32[steps][6]  x, y, heading at the first and last beam
#     uint8[steps][rows][columns]  range codes, each stored as the
#       difference from the beam before it in the row, modulo 256;
#       0 is a beam that did not report, else metres = code * step
#     1 bit per beam, high bit first: the strongest return came
#       from the target (used for drawing, never by the robot)
#     uint8[steps + 1][3][guesses]  x, y and z of particles drawn
#       from the belief by weight, over the range the header gives;
#       sorted by x, and x stored as differences

import sys

sys.dont_write_bytecode = True
import argparse
import gzip
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch

from build_data import CONDS, CTRLS, DATA, FIXTURES, manifest, np, position_error, read, require, start, write

SEED = 5105
STEPS = 60
#: Range resolution of the export [m]; 255 codes reach past the 5.6 m reporting limit.
RANGE_STEP = 0.022
#: Largest distance allowed between a decoded point and the simulated one [m]. Half a range code is 11 mm.
#: Beams are placed evenly between the first and last pose of a scan, which is at most 19 mm off: a rover that
#: drives onto rough ground mid-scan slows from 1 to 0.3 m/s at once.
MAX_POINT_ERROR = 0.03
#: Particles kept from the belief at each step.
GUESSES = 96
#: The first trials of each condition also keep exact points, to check the browser's decoder against.
SAMPLED = 9


# ------------------------------------------
# scan_path
# ------------------------------------------
# Where one trial's scans are published.
def scan_path(condition, trial):
    return DATA / "scans" / condition / f"{trial:02d}.bin"


# ------------------------------------------
# run
# ------------------------------------------
# Runs one trial with a read-only hook on the measurement, and keeps each scan's flags, ranges, points and
# the sensor pose at its first and last beam.
def run(condition, controller, trial):
    import mts.sim as sim
    from lidar_sim.sensor.scan3d import Raster3DPattern
    from mts.config import CONDITIONS, RASTER
    from mts.world import TARGET_OBJECT, yard

    beams = Raster3DPattern(RASTER).beam_dirs_sensor()
    scans = []
    original = sim.Observation.from_scan

    def capture(scan):
        truth = scan.truth
        strongest = np.take_along_axis(truth.object_id, np.argmax(truth.power, axis=1)[:, None], axis=1)[:, 0]
        poses = [truth.pose(t) for t in scan.fire_time]
        origin = np.array([p.t for p in poses])
        direction = np.array([p.R @ u for p, u in zip(poses, beams, strict=True)])
        ends = [[p.t[0], p.t[1], math.atan2(p.R[1, 0], p.R[0, 0])] for p in (poses[0], poses[-1])]
        scans.append(
            dict(
                detected=scan.detected.copy(),
                target=scan.detected & (strongest == TARGET_OBJECT),
                range=np.where(scan.detected, scan.range, 0.0),
                point=origin + np.where(scan.detected, scan.range, 0.0)[:, None] * direction,
                pose=ends[0] + ends[1],
            )
        )
        return original(scan)

    with patch.object(sim.Observation, "from_scan", capture):
        record = sim.run_trial(yard(), CONDITIONS[condition], controller, SEED, trial, steps=STEPS, keep=True)
    return record, {k: np.array([s[k] for s in scans]) for k in scans[0]}


# ------------------------------------------
# verify
# ------------------------------------------
# Compares a rerun with the published replay, field by field and at the published precision.
def verify(record, scans, published, name):
    error = position_error(record.q_hat, record.q_true)
    goals = [np.round(g, 5).tolist() if np.isfinite(g).all() else None for g in record.goals]
    same = dict(
        states=np.round(record.states[:, :3], 5).tolist() == published["states"],
        mean=np.round(record.q_hat, 6).tolist() == published["mean"],
        covXY=np.round(record.cov[:, [0, 0, 1], [0, 1, 1]], 10).tolist() == published["covXY"],
        error=np.round(error, 7).tolist() == published["error"],
        dwellStart=start(error) == published["dwellStart"],
        goals=goals == published["goals"],
        nDetected=scans["detected"].sum(axis=1).tolist() == published["nDetected"],
        nTargetDetected=scans["target"].sum(axis=1).tolist() == published["nTargetDetected"],
    )
    different = [field for field, equal in same.items() if not equal]
    require(not different, f"{name}: rerun differs from the published replay in {different}")


# ------------------------------------------
# guesses
# ------------------------------------------
# Evenly spaced draws from the weighted particles of every step, sorted by x. Uses no random numbers.
def guesses(record):
    drawn = []
    for particles, weights in zip(record.extra["particles"], record.extra["weights"], strict=True):
        edges = np.cumsum(weights)
        at = (np.arange(GUESSES) + 0.5) / GUESSES * edges[-1]
        sample = particles[np.minimum(np.searchsorted(edges, at), len(particles) - 1)]
        drawn.append(sample[np.argsort(sample[:, 0], kind="stable")])
    return np.array(drawn)


# ------------------------------------------
# decode
# ------------------------------------------
# The points a browser will draw from the export: one pose per beam, interpolated between the ends of the scan.
def decode(code, pose, header):
    rows, cols = header["rows"], header["columns"]
    az = -header["fovRad"] / 2 + np.arange(cols) * header["fovRad"] / (cols - 1)
    low, high = header["minElevationRad"], header["maxElevationRad"]
    el = low + np.arange(rows) * (high - low) / (rows - 1)
    el, az = np.repeat(el, cols), np.tile(az, rows)
    u = np.arange(rows * cols) / (rows * cols - 1)
    first, last = pose[:, None, :3], pose[:, None, 3:]
    turn = (last[..., 2] - first[..., 2] + np.pi) % (2 * np.pi) - np.pi
    x = first[..., 0] + (last[..., 0] - first[..., 0]) * u
    y = first[..., 1] + (last[..., 1] - first[..., 1]) * u
    a = first[..., 2] + turn * u + az
    r = code * header["rangeStepM"]
    return np.stack(
        [x + r * np.cos(el) * np.cos(a), y + r * np.cos(el) * np.sin(a), header["sensorHeightM"] + r * np.sin(el)], -1
    )


# ------------------------------------------
# export
# ------------------------------------------
# Reruns, verifies and writes one trial. Returns its size, the largest decoding error and, for the sampled
# trials, one exact point per controller.
def export(job):
    from mts.config import RASTER, RobotConfig
    from mts.world import yard

    condition, trial = job
    os.nice(5)
    began = time.perf_counter()
    published = read(DATA / "replay" / condition / f"{trial:02d}.json")
    low, high = yard().prior_lo, yard().prior_hi
    header = dict(
        version=1,
        condition=condition,
        trial=trial,
        controllers=list(CTRLS),
        steps=STEPS,
        rows=RASTER.n_el,
        columns=RASTER.n_az,
        fovRad=RASTER.fov,
        minElevationRad=RASTER.el_min,
        maxElevationRad=RASTER.el_max,
        sensorHeightM=RobotConfig().h_s,
        rangeStepM=RANGE_STEP,
        stepS=RobotConfig().dt,
        scanS=RASTER.t_scan,
        guesses=GUESSES,
        guessLowM=low.tolist(),
        guessHighM=high.tolist(),
    )
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    parts = [len(text).to_bytes(4, "little"), text]
    worst, samples = 0.0, []
    rng = np.random.default_rng([SEED, CONDS.index(condition), trial])
    for controller in CTRLS:
        name = f"{condition}/{trial:02d}/{controller}"
        record, scans = run(condition, controller, trial)
        verify(record, scans, published["controllers"][controller], name)
        detected = scans["detected"]
        code = np.round(scans["range"] / RANGE_STEP)
        require(code.max() <= 255, f"{name}: range does not fit in one byte")
        code = np.where(detected, np.maximum(code, 1), 0).astype(np.uint8)
        pose = scans["pose"].astype("<f4")
        gap = np.linalg.norm(decode(code, pose.astype(float), header) - scans["point"], axis=-1)[detected]
        worst = max(worst, float(gap.max()))
        require(worst <= MAX_POINT_ERROR, f"{name}: a decoded point is {worst:.4f} m from the simulated one")
        raster = code.reshape(STEPS, RASTER.n_el, RASTER.n_az)
        cloud = guesses(record)
        require(((cloud >= low - 1e-12) & (cloud <= high + 1e-12)).all(), f"{name}: a particle left its region")
        planes = np.round((cloud - low) / (high - low) * 255).clip(0, 255).astype(np.uint8).transpose(0, 2, 1)
        planes[:, 0] = np.diff(planes[:, 0], axis=1, prepend=np.uint8(0))
        parts += [
            pose.tobytes(),
            np.diff(raster, axis=2, prepend=np.uint8(0)).astype(np.uint8).tobytes(),
            np.packbits(scans["target"]).tobytes(),
            planes.tobytes(),
        ]
        hits = np.argwhere(detected)
        k, i = map(int, hits[rng.integers(len(hits))])
        samples.append(
            dict(
                condition=condition,
                trial=trial,
                controller=controller,
                scan=k,
                beam=i,
                point=np.round(scans["point"][k, i], 5).tolist(),
                target=bool(scans["target"][k, i]),
                guess=np.round(cloud[k, i % GUESSES], 5).tolist(),
            )
        )
    path = scan_path(condition, trial)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(b"".join(parts), 9, mtime=0))
    tmp.replace(path)
    return path.stat().st_size, worst, samples if trial < SAMPLED else [], time.perf_counter() - began


# ------------------------------------------
# sample_key
# ------------------------------------------
# Identifies a fixture point: one per condition, trial and controller.
def sample_key(sample):
    return sample["condition"], sample["trial"], sample["controller"]


# ------------------------------------------
# main
# ------------------------------------------
# Exports the requested trials in parallel, skipping finished ones unless --force is given. A trial that
# fails is reported at the end and does not stop the others. Refreshes the decoder's fixture along the way
# and the manifest once every trial is present.
def main():
    parser = argparse.ArgumentParser(description="Export every scan of the registered trials.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--trials", type=int, nargs="*", default=list(range(40)))
    parser.add_argument("--conditions", nargs="*", default=list(CONDS), choices=CONDS)
    parser.add_argument("--force", action="store_true", help="export again even if the file exists")
    args = parser.parse_args()
    part = FIXTURES / "scans.json"
    samples = {sample_key(s): s for s in (read(part) if part.exists() else [])}
    known = {(condition, trial) for condition, trial, _ in samples}
    jobs = [(c, t) for t in args.trials for c in args.conditions]
    todo = [j for j in jobs if args.force or not scan_path(*j).exists() or (j[1] < SAMPLED and j not in known)]
    print(f"{len(jobs)} trials, {len(jobs) - len(todo)} already exported, {len(todo)} to run", flush=True)
    worst, failed = 0.0, []
    with ProcessPoolExecutor(args.workers) as pool:
        running = {pool.submit(export, j): f"{j[0]}/{j[1]:02d}" for j in todo}
        for n, done in enumerate(as_completed(running), 1):
            name = running[done]
            if done.exception():
                failed.append(name)
                print(f"{n}/{len(todo)} {name}: failed, {done.exception()}", flush=True)
                continue
            size, gap, points, seconds = done.result()
            worst = max(worst, gap)
            samples.update({sample_key(s): s for s in points})
            write(part, [samples[k] for k in sorted(samples)])
            print(f"{n}/{len(todo)} {name}: {size:,} bytes, off by {1000 * gap:.1f} mm, {seconds:.0f} s", flush=True)
    if failed:
        sys.exit(f"{len(failed)} of {len(todo)} trials failed: {', '.join(sorted(failed))}")
    if todo:
        print(f"Every rerun matched its published replay; largest point error {1000 * worst:.1f} mm.", flush=True)
    if all(scan_path(c, t).exists() for c in CONDS for t in range(40)):
        manifest()


if __name__ == "__main__":
    main()

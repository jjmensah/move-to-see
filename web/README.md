# Move to See — interactive site

An interactive companion to the project: watch any of the 480 recorded trials in 3D with every laser return, step
through how the robot decides, change the target and the weather to see what the sensor model predicts, and inspect
every paired result and registered check.

**Live:** https://robot.josephjuniormensah.com

## Sections

| Section | What it does |
| --- | --- |
| Replay | The yard in 3D, or as a flat map, with the three robots of one trial: their paths, the laser returns of the robot you follow, its guesses, its best guess and the real box. Pick a weather and a trial; play, pause or drag through time; turn the yard by dragging it. The selection is kept in the URL. |
| How it decides | One loop of the planner in three steps, scan, update and move, on a map that follows the text. At three moments of fog trial 0, every spot the robot could drive to is coloured by its score; press one for its information, travel cost and score. |
| Sensor | How many of 100 beams come back from the box, and how noisy they are, for six reflectivities, five fog levels and five sunlight levels, straight from the analytic sensor model. |
| Results | How many trials had found the box by any moment, for all four conditions; all 40 paired trials of each condition; and the registered hypothesis tests. Any trial opens in the replay. |
| Checks | Every registered experiment with its criteria and verdict, the documented deviations, and the test-suite run. |
| Limits | What the results do not show. |

## How it looks, and why

The page is a set of glass panels over one live scene. The weather you choose colours the whole page: fog, bleached
sunlight or clear air. Only the robots carry colour (blue, ink and orange, as in the report's figures) and each also has
its own line style, so nothing depends on colour alone. Every dot in the yard is a recorded laser return; the drifting mist
and the motion between two recorded steps are illustrations. The page works by keyboard, follows the system's theme, motion,
transparency and contrast settings, and falls back to the flat map when WebGL is missing.

## Run it

```bash
npm ci
npm run dev            # http://localhost:5173
npm run typecheck
npm run test:models    # browser helpers against Python, every data file against the recorded trials
npm run build          # static site in dist/
npm run smoke          # uses the built site in headless Chrome, on phone and desktop sizes (needs Chrome installed)
```

## Rebuild the data

`public/data/` is generated from the experiment outputs in `sim/out/` (run the experiments first, see the main README):

```bash
npm run data -- --results-dir ../sim/out        # also runs the Python test suite and records its counts
npm run decisions -- --results-dir ../sim/out   # replays fog trial 0 and exports three planning steps
npm run scans                                   # reruns all 480 trials and exports every scan (about an hour)
npm run test:models
```

`build_data.py` recomputes every F05 summary statistic, the five paired comparisons, the control interval and the
verdicts from the raw trial records with the registered code, and stops if any differs from `metrics.json` (floating
values to 1e-10, p-values to 1e-12). It also re-evaluates every sensor curve and checks the rounding of every exported
array. `export_decisions.py` reruns the first 21 steps of the trial with a read-only hook on the planner and publishes the
planning steps only if the rerun reproduces the recorded states, goals, scores and belief mean and covariance (within
1e-8, 1e-9 for scores; the published export matches to zero).

`export_scans.py` reruns every trial with a read-only hook on the measurement. It writes a trial's laser returns and a
sample of 96 guesses per step only if the rerun matches the published replay field for field: states, goals, belief,
error and both beam counts of all 60 scans. One trial is about 87 kB. Ranges are stored in steps of 22 mm and beams are
placed evenly between the first and last pose of their scan, so a drawn point is usually within 12 mm of the simulated
one. The largest distance is 21.8 mm, in a scan during which the rover drives onto rough ground and slows down. A trial
with more than 30 mm is not published.

The browser draws and selects; it computes nothing physical. Its few helpers (ellipse axes, time score, curve index, and
the reader that turns stored ranges back into points) are checked by `test:models` against Python oracle fixtures; it also
recomputes the time score of every exported trial, checks all 29,280 recorded covariances are valid, and counts the
returns of all 28,800 scans.

## Deploy

Vercel with the project root set to `web/`; `vercel.json` runs the type check and the model checks before building.
The data is committed, so the deployment does not need Python.

## Stack

React, TypeScript and Vite. The yard is drawn with three.js, which loads only when it is needed; the charts are hand-drawn
SVG using `d3-scale` and `d3-shape`. The page is set in Atkinson Hyperlegible Next, bundled locally.

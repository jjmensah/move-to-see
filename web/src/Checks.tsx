// ==========================================================
// web/src/Checks.tsx
// ==========================================================
// Every registered experiment with its criteria, outcome and
// provenance, the changes made after registration and the test run.

import { useEffect, useState } from "react";
import { fmtM, fmtS, load, type Evidence, type Experiment } from "./data";
import Failed from "./Failed";
import { TickIcon } from "./Icons";

// ------------------------------------------
// observation
// ------------------------------------------
// Formats a recorded observation with a unit that suits it.
function observation(value: number, unit: string, label: string) {
  if (unit === "s") return fmtS(value);
  if (unit === "m") return fmtM(value);
  if (/coverage|success.rate/i.test(label)) return `${(value * 100).toFixed(1)}%`;
  const number = Number.isInteger(value)
    ? value.toLocaleString("en-US")
    : value !== 0 && Math.abs(value) < 0.001
      ? value.toExponential(2)
      : Number(value.toPrecision(4)).toString();
  return `${number}${unit ? ` ${unit}` : ""}`;
}

/** Markdown marks from the source document, as plain text. */
const plain = (s: string) => s.replace(/\*\*|`/g, "");

// ------------------------------------------
// Checks
// ------------------------------------------
// Loads evidence.json and lists every check.
export default function Checks() {
  const [data, setData] = useState<Evidence | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setFailed(false);
    load<Evidence>("evidence.json")
      .then(d => live && setData(d))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [attempt]);

  if (failed) return <Failed what="The checks" onRetry={() => setAttempt(a => a + 1)} />;
  if (!data) return <p className="waiting">Loading the checks…</p>;
  const { tests } = data;
  return (
    <div className="ledger">
      {data.experiments.map(e => (
        <Entry key={e.id} e={e} />
      ))}
      <details>
        <summary>
          <span className="id" aria-hidden="true" />
          <span className="what">What changed after the plan was written</span>
          <span className="verdict">{data.deviations.length} changes</span>
        </summary>
        <div className="body">
          <ul>
            {data.deviations.map(d => (
              <li key={d.text}>
                <p>{plain(d.text)}</p>
                <p className="note">From {d.source}</p>
              </li>
            ))}
          </ul>
        </div>
      </details>
      <details>
        <summary>
          <span className="id" aria-hidden="true" />
          <span className="what">Software tests</span>
          <span className="verdict" data-ok={tests.failed === 0 || undefined}>
            {tests.failed === 0 && <TickIcon />}
            {tests.passed ?? "?"} of {tests.collected} passed
          </span>
        </summary>
        <div className="body">
          <p>
            {tests.failed ?? "An unrecorded number"} failed and {tests.skipped ?? "an unrecorded number"} were skipped.{" "}
            {tests.deselected
              ? `${tests.deselected} statistical test was left out of this run and is not counted as passed.`
              : ""}
          </p>
          <p>
            <code>{tests.command}</code>
          </p>
          <p className="note">
            Source {tests.sourceSha256.slice(0, 10)},{" "}
            {tests.executedAt ? `run on ${tests.executedAt.slice(0, 10)}` : "date not recorded"}
          </p>
        </div>
      </details>
    </div>
  );
}

// ------------------------------------------
// Entry
// ------------------------------------------
// One experiment: its outcome in the row, everything else inside.
function Entry({ e }: { e: Experiment }) {
  const ok = e.criteria.length > 0 && e.criteria.every(c => c.supported);
  return (
    <details>
      <summary>
        <span className="id num">{e.id}</span>
        <span className="what">{e.title}</span>
        <span className="verdict" data-ok={(!e.exploratory && ok) || undefined}>
          {e.exploratory ? (
            "Exploratory, no pass mark"
          ) : (
            <>
              {ok && <TickIcon />}
              {ok ? "Supported" : "Not supported"}
            </>
          )}
        </span>
      </summary>
      <div className="body">
        {e.criteria.length > 0 ? (
          <ul>
            {e.criteria.map(c => (
              <li key={c.key}>
                <p>
                  <b>{c.supported ? "Supported" : "Not supported"}</b>: {c.text}
                </p>
                <p className="note">{c.key.replaceAll("_", " ")}</p>
              </li>
            ))}
          </ul>
        ) : (
          <p>No pass mark was set in advance, so these numbers only describe what happened.</p>
        )}
        <dl>
          {e.observations.map((o, i) => (
            <div key={`${o.label}${i}`}>
              <dt>{o.label.replaceAll("_", " ")}</dt>
              <dd className="num">{observation(o.value, o.unit, o.label)}</dd>
            </div>
          ))}
        </dl>
        <p className="note">
          Seed {e.provenance.seed}, source {e.provenance.sourceSha256.slice(0, 10)}, run on{" "}
          <time dateTime={e.provenance.timestamp}>{e.provenance.timestamp.slice(0, 10)}</time>
        </p>
      </div>
    </details>
  );
}

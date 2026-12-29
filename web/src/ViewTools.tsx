// ==========================================================
// web/src/ViewTools.tsx
// ==========================================================
// The small controls in the corner of the yard: 3D or map, and a key
// that explains every mark and can hide two of them.

import { useRef, type ReactNode } from "react";
import type { SceneView } from "./scene/YardScene";

// ------------------------------------------
// ViewTools
// ------------------------------------------
// The view switch and the key.
export default function ViewTools({
  map,
  able,
  onMap,
  view,
  onView,
  white,
}: {
  map: boolean;
  able: boolean;
  onMap: (map: boolean) => void;
  view: SceneView;
  onView: (v: SceneView) => void;
  white: boolean;
}) {
  const button = useRef<HTMLButtonElement>(null);
  const key = useRef<HTMLDivElement>(null);
  // The key opens in the browser's top layer, so it is placed by hand.
  const place = () => {
    const b = button.current!.getBoundingClientRect();
    key.current!.style.top = `${b.bottom + window.scrollY + 8}px`;
    key.current!.style.right = `${document.documentElement.clientWidth - b.right}px`;
  };
  return (
    <div className="view-tools">
      <div className="picker glass" role="group" aria-label="View">
        <button type="button" aria-pressed={!map} disabled={!able} onClick={() => onMap(false)}>
          3D
        </button>
        <button type="button" aria-pressed={map} onClick={() => onMap(true)}>
          Map
        </button>
      </div>
      <button type="button" className="button glass" ref={button} popoverTarget="key" onClick={place}>
        Key
      </button>
      <div id="key" className="key glass" popover="auto" ref={key} role="dialog" aria-label="Key">
        <dl>
          <Entry sample={<circle cx="16" cy="12" r="3" fill="var(--focus)" />} name="Laser return">
            Where a beam bounced back in the recorded scan. The row you choose in the list decides whose.
          </Entry>
          <Entry sample={<circle cx="16" cy="12" r="5.5" fill="var(--focus)" />} name="Return from the box">
            The few beams that matter.
          </Entry>
          {!map && (
            <Entry
              sample={<circle cx="16" cy="12" r="5" fill="none" stroke="var(--focus)" strokeWidth="2" />}
              name="A guess"
            >
              The robot keeps 2,000 of them; 96 are drawn.
            </Entry>
          )}
          <Entry
            sample={<rect x="8" y="4" width="16" height="16" fill="none" stroke="var(--focus)" strokeWidth="2.5" />}
            name="Best guess"
          >
            The average of all its guesses{map ? ", with the spread around it" : ""}.
          </Entry>
          <Entry
            sample={
              <rect
                x="8"
                y="4"
                width="16"
                height="16"
                fill={white ? "var(--box-white)" : "var(--box)"}
                stroke={white ? "var(--edge)" : "var(--box-line)"}
              />
            }
            name="The real box"
          >
            For you, not the robots: they never know where it is.
          </Entry>
          <Entry
            sample={
              <rect
                x="4"
                y="5"
                width="24"
                height="14"
                fill="none"
                stroke="var(--search)"
                strokeWidth="1.5"
                strokeDasharray={map ? "5 3" : undefined}
              />
            }
            name="Search area"
          >
            The robots know the box is somewhere inside.
          </Entry>
        </dl>
        <fieldset>
          <legend className="sr-only">Show</legend>
          <label>
            <input
              type="checkbox"
              checked={view.belief}
              onChange={e => onView({ ...view, belief: e.target.checked })}
            />
            Show guesses
          </label>
          <label>
            <input type="checkbox" checked={view.truth} onChange={e => onView({ ...view, truth: e.target.checked })} />
            Show the real box
          </label>
        </fieldset>
      </div>
    </div>
  );
}

// ------------------------------------------
// Entry
// ------------------------------------------
// One mark and what it means.
function Entry({ sample, name, children }: { sample: ReactNode; name: string; children: ReactNode }) {
  return (
    <div>
      <dt>
        <svg viewBox="0 0 32 24" width="32" height="24" aria-hidden="true">
          {sample}
        </svg>
        {name}
      </dt>
      <dd>{children}</dd>
    </div>
  );
}

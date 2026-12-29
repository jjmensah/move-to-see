// ==========================================================
// web/src/Yard3D.tsx
// ==========================================================
// Puts the 3D yard on the page: loads it only when needed, redraws
// it with the clock, lets the visitor turn it by dragging, and keeps
// the labels on their objects. If the browser cannot draw it, the
// page falls back to the flat map.

import { useEffect, useRef, useState, type PointerEvent, type RefObject } from "react";
import { createPortal } from "react-dom";
import type { Cond, Ctrl, Replay, World } from "./data";
import type { Clock } from "./lib/clock";
import type { TrialScans } from "./lib/scans";
import type { Anchor, Area, SceneView, YardScene } from "./scene/YardScene";
import type { Theme } from "./theme";

// ------------------------------------------
// Yard3DProps
// ------------------------------------------
// One trial and what to show of it. `area` is the part of the stage
// that no panel covers, `corner` the element that holds the view
// tools, and `backdrop` the small picture behind the whole page.
type Yard3DProps = {
  world: World;
  condition: Cond;
  replay: Replay;
  scans: TrialScans | null;
  theme: Theme;
  view: SceneView;
  clock: Clock;
  area: Area | null;
  still: boolean;
  label: string;
  backdrop: RefObject<HTMLCanvasElement | null>;
  corner: RefObject<HTMLElement | null>;
  onFocus: (c: Ctrl) => void;
  onReady: () => void;
  onFail: () => void;
};

const LABELS: Record<Anchor["id"], string> = {
  box: "The box",
  search: "It could be anywhere in here",
  rough: "Rough ground, slow going",
};

/** Seconds of replay during which the search area and ground are labelled. */
const EARLY = 4;

// ------------------------------------------
// copyTo
// ------------------------------------------
// Shrinks the picture into the page's backdrop. A few dozen pixels,
// stretched over the window, are the frosted view behind the text.
function copyTo(target: HTMLCanvasElement | null, source: HTMLCanvasElement) {
  const c = target?.getContext("2d");
  if (!target || !c) return;
  c.imageSmoothingQuality = "high";
  c.drawImage(source, 0, 0, target.width, target.height);
  target.dataset.ready = "";
}

// ------------------------------------------
// Yard3D
// ------------------------------------------
// Owns one YardScene for as long as the 3D view is shown.
export default function Yard3D(props: Yard3DProps) {
  const { world, condition, replay, scans, theme, view, clock, area, still, label } = props;
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<Partial<Record<Anchor["id"], HTMLSpanElement | null>>>({});
  const [scene, setScene] = useState<YardScene | null>(null);
  const [turned, setTurned] = useState(false);
  const redraw = useRef(() => {});
  const latest = useRef(props);
  latest.current = props;

  // A fresh canvas for every mount: a lost WebGL context cannot be reused.
  useEffect(() => {
    let made: YardScene | null = null,
      gone = false;
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    host.current!.prepend(canvas);
    const fail = () => {
      if (!gone) latest.current.onFail();
    };
    canvas.addEventListener("webglcontextlost", fail);
    import("./scene/YardScene")
      .then(m => {
        if (gone) return;
        made = new m.YardScene(canvas, world);
        setScene(made);
      })
      .catch(fail);
    return () => {
      gone = true;
      canvas.removeEventListener("webglcontextlost", fail);
      made?.dispose();
      canvas.remove();
      setScene(null);
    };
  }, [world]);

  // Draws with the clock while it runs, and on request otherwise.
  const settled = useRef(false);
  useEffect(() => {
    if (!scene) return;
    const canvas = host.current!.querySelector("canvas")!;
    let frame = 0;
    const draw = () => {
      frame = 0;
      const busy = scene.draw(clock.t, performance.now());
      host.current!.toggleAttribute("data-early", clock.t < EARLY);
      for (const a of scene.anchors()) {
        const el = labels.current[a.id];
        if (el) el.style.transform = `translate(${a.x.toFixed(1)}px, ${a.y.toFixed(1)}px)`;
      }
      // The backdrop only needs the view once the air has settled.
      if (!busy && (!settled.current || !clock.state.playing)) copyTo(latest.current.backdrop.current, canvas);
      settled.current = !busy;
      if (busy && !clock.state.playing) request();
    };
    const request = () => {
      if (!frame) frame = requestAnimationFrame(draw);
    };
    redraw.current = request;
    const stop = clock.paint(() => (clock.state.playing ? draw() : request()));
    return () => {
      stop();
      cancelAnimationFrame(frame);
      redraw.current = () => {};
    };
  }, [scene, clock]);

  // Everything below hands the scene its data and asks for one frame.
  // The weather changes slowly, like the page around it; the theme and
  // the first picture do not.
  const dressed = useRef<Theme | null>(null);
  useEffect(() => {
    if (!scene) return;
    scene.setLook(condition, theme, performance.now(), dressed.current !== theme || still);
    dressed.current = theme;
    settled.current = false;
    redraw.current();
  }, [scene, condition, theme, still]);

  useEffect(() => {
    if (!scene) return;
    scene.setReplay(replay);
    redraw.current();
  }, [scene, replay]);

  useEffect(() => {
    if (!scene) return;
    scene.setScans(
      scans && scans.header.condition === replay.condition && scans.header.trial === replay.trial ? scans : null,
    );
    redraw.current();
  }, [scene, scans, replay]);

  useEffect(() => {
    if (!scene) return;
    scene.setView(view);
    redraw.current();
  }, [scene, view]);

  // The first fit starts the view: the haze lifts off the yard.
  const begun = useRef<YardScene | null>(null);
  useEffect(() => {
    if (!scene || !area) return;
    const { clientWidth: w, clientHeight: h } = host.current!;
    scene.resize(w, h, area, Math.min(window.devicePixelRatio || 1, 2));
    if (begun.current !== scene) {
      begun.current = scene;
      scene.begin(performance.now(), still);
      host.current!.dataset.ready = "";
      latest.current.onReady();
    }
    redraw.current();
  }, [scene, area, still]);

  // ------------------------------------------
  // Dragging
  // ------------------------------------------
  // A drag turns the yard; a click picks the robot under it. On touch
  // screens only sideways drags count, so the page still scrolls.
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const down = (e: PointerEvent) => {
    if (e.button !== 0) return;
    drag.current = { x: e.clientX, y: e.clientY, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    const d = drag.current;
    if (!scene || !d) return;
    const [dx, dy] = [e.clientX - d.x, e.clientY - d.y];
    const touch = e.pointerType === "touch";
    if (!d.moved && (touch ? Math.abs(dx) < Math.max(8, Math.abs(dy)) : Math.hypot(dx, dy) < 5)) return;
    drag.current = { x: e.clientX, y: e.clientY, moved: true };
    scene.orbit(-dx * 0.006, touch ? 0 : dy * 0.005);
    setTurned(true);
    redraw.current();
  };
  const up = (e: PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (!scene || !d || d.moved) return;
    const box = e.currentTarget.getBoundingClientRect();
    const c = scene.pick(e.clientX - box.left, e.clientY - box.top);
    if (c) props.onFocus(c);
  };

  return (
    <>
      <div
        ref={host}
        className="yard3d"
        role="img"
        aria-label={label}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={() => (drag.current = null)}
      >
        <div className="yard-labels" aria-hidden="true">
          {(Object.keys(LABELS) as Anchor["id"][]).map(id => (
            <span
              key={id}
              ref={el => {
                labels.current[id] = el;
              }}
              data-id={id}
              hidden={id === "box" && !view.truth}
            >
              <i>{id === "box" && condition === "C4" ? "The white box" : LABELS[id]}</i>
            </span>
          ))}
        </div>
      </div>
      {turned &&
        createPortal(
          <button
            type="button"
            className="button glass reset-view"
            onClick={() => {
              scene?.resetOrbit();
              setTurned(false);
              redraw.current();
            }}
          >
            Reset view
          </button>,
          props.corner.current!,
        )}
    </>
  );
}

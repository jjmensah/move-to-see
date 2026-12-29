// ==========================================================
// web/src/Nav.tsx
// ==========================================================
// The floating bar: the name, links to the sections, the theme and
// the source. On phones the links open from a menu button.

import { useEffect, useRef, useState } from "react";
import { useSection } from "./hooks";
import { Logo, MenuIcon } from "./Icons";
import ThemeToggle from "./ThemeToggle";

/** The sections, in page order. */
const SECTIONS: [string, string][] = [
  ["replay", "Replay"],
  ["decide", "How it decides"],
  ["sensor", "Sensor"],
  ["results", "Results"],
  ["checks", "Checks"],
  ["limits", "Limits"],
];
const IDS = SECTIONS.map(([id]) => id);

// ------------------------------------------
// Nav
// ------------------------------------------
// Marks the section being read. The menu closes after a choice, on
// Escape and on a press outside it.
export default function Nav({ source, ready }: { source: string; ready: boolean }) {
  const [open, setOpen] = useState(false);
  const bar = useRef<HTMLElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const current = useSection(IDS, ready);

  useEffect(() => {
    if (!open) return;
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      button.current?.focus();
    };
    const press = (e: PointerEvent) => {
      if (!bar.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("keydown", key);
    document.addEventListener("pointerdown", press);
    return () => {
      document.removeEventListener("keydown", key);
      document.removeEventListener("pointerdown", press);
    };
  }, [open]);

  return (
    <header className="nav glass" ref={bar} data-open={open || undefined}>
      <a className="brand" href="#replay">
        <Logo />
        Move to See
      </a>
      <nav aria-label="Sections" id="sections">
        {SECTIONS.map(([id, name]) => (
          <a key={id} href={`#${id}`} aria-current={current === id || undefined} onClick={() => setOpen(false)}>
            {name}
          </a>
        ))}
      </nav>
      <ThemeToggle />
      <a className="button source" href={source}>
        Source
      </a>
      <button
        type="button"
        className="icon-button menu-button"
        ref={button}
        aria-label="Sections"
        aria-expanded={open}
        aria-controls="sections"
        onClick={() => setOpen(o => !o)}
      >
        <MenuIcon open={open} />
      </button>
    </header>
  );
}

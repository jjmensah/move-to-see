// ==========================================================
// web/src/ThemeToggle.tsx
// ==========================================================
// Light or dark. <html data-theme> is the single source of truth: the
// no-flash script sets it before first paint, and this button only
// reads and flips it.

import { useEffect } from "react";
import { useTheme } from "./hooks";
import { MoonIcon, SunIcon } from "./Icons";
import { THEME_KEY, applyTheme, storedChoice, systemTheme, type Theme } from "./theme";

// ------------------------------------------
// ThemeToggle
// ------------------------------------------
// Follows the system until the visitor picks a theme, then remembers
// it. Shows the theme it switches to.
export default function ThemeToggle() {
  const theme = useTheme();

  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const follow = () => {
      if (storedChoice() === "system") applyTheme(systemTheme());
    };
    follow();
    mq.addEventListener("change", follow);
    return () => mq.removeEventListener("change", follow);
  }, []);

  const next: Theme = theme === "dark" ? "light" : "dark";
  const label = `Switch to ${next} theme`;

  function toggle() {
    applyTheme(next);
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      // Storage blocked: the choice applies to this page only.
    }
  }

  return (
    <button type="button" className="icon-button" onClick={toggle} aria-label={label} title={label}>
      {theme === "dark" ? <SunIcon /> : <MoonIcon />}
    </button>
  );
}

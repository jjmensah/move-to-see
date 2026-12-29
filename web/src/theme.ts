// ==========================================================
// web/src/theme.ts
// ==========================================================
// Light and dark theme. The no-flash script in index.html is a copy
// of storedChoice() and applyTheme(); keep them in step.

// ------------------------------------------
// THEME_KEY
// ------------------------------------------
// Local-storage key of the visitor's choice.
export const THEME_KEY = "mts-theme";

// ------------------------------------------
// Theme
// ------------------------------------------
// The two themes.
export type Theme = "light" | "dark";

// ------------------------------------------
// storedChoice
// ------------------------------------------
// The saved choice, or "system" when there is none or storage is blocked.
export function storedChoice(): Theme | "system" {
  try {
    const v = localStorage.getItem(THEME_KEY);
    if (v === "light" || v === "dark") return v;
  } catch {
    // Storage blocked: follow the system.
  }
  return "system";
}

// ------------------------------------------
// systemTheme
// ------------------------------------------
// The operating system's preference.
export const systemTheme = (): Theme => (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

// ------------------------------------------
// applyTheme
// ------------------------------------------
// Sets the theme on <html>, where the styles and the 3D yard read it.
// The slow change of colour is for the weather: with it, the text of
// a new theme would lie on the old background for a moment.
export function applyTheme(theme: Theme) {
  const root = document.documentElement;
  root.style.transition = "none";
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
  getComputedStyle(root).getPropertyValue("--haze"); // takes effect before the transition is back
  root.style.transition = "";
}

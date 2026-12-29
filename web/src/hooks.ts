// ==========================================================
// web/src/hooks.ts
// ==========================================================
// Small hooks shared by the page: measured widths for the charts,
// media queries, the current theme and the section in view.

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { Theme } from "./theme";

// ------------------------------------------
// useSize
// ------------------------------------------
// Size of an element in pixels. Charts are drawn at their real size,
// so their text stays readable on a phone.
export function useSize(): [(el: Element | null) => void, { width: number; height: number }] {
  const [el, setEl] = useState<Element | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    if (!el) return;
    const observer = new ResizeObserver(([{ contentRect: r }]) =>
      setSize({ width: Math.round(r.width), height: Math.round(r.height) }),
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [el]);
  return [setEl, size];
}

/** Width of an element in pixels. */
export function useWidth(): [(el: Element | null) => void, number] {
  const [ref, { width }] = useSize();
  return [ref, width];
}

// ------------------------------------------
// useMedia
// ------------------------------------------
// Whether a media query matches, kept up to date.
export function useMedia(query: string): boolean {
  const watch = useCallback(
    (fn: () => void) => {
      const list = window.matchMedia(query);
      list.addEventListener("change", fn);
      return () => list.removeEventListener("change", fn);
    },
    [query],
  );
  return useSyncExternalStore(watch, () => window.matchMedia(query).matches);
}

/** True when the visitor asked for less motion. */
export const useStill = () => useMedia("(prefers-reduced-motion: reduce)");

// ------------------------------------------
// useTheme
// ------------------------------------------
// The theme on <html>, which is the single source of truth.
const themeNow = () => (document.documentElement.dataset.theme === "dark" ? "dark" : "light") as Theme;

function watchTheme(fn: () => void) {
  const observer = new MutationObserver(fn);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => observer.disconnect();
}

export const useTheme = () => useSyncExternalStore(watchTheme, themeNow);

// ------------------------------------------
// useSection
// ------------------------------------------
// Id of the section under the upper part of the window, for the
// navigation.
export function useSection(ids: string[], ready: boolean): string {
  const [current, setCurrent] = useState(ids[0]);
  useEffect(() => {
    if (!ready) return;
    const observer = new IntersectionObserver(
      entries => {
        for (const e of entries) if (e.isIntersecting) setCurrent(e.target.id);
      },
      { rootMargin: "-35% 0px -60% 0px" },
    );
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    }
    return () => observer.disconnect();
  }, [ids, ready]);
  return current;
}

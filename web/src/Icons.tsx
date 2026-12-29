// ==========================================================
// web/src/Icons.tsx
// ==========================================================
// The page's icons, drawn on a 20-pixel grid with one line weight,
// and the row of buttons that picks a weather.

import type { ReactNode } from "react";
import { CONDS, COND_NAME, type Cond, type Ctrl } from "./data";

// ------------------------------------------
// Icon
// ------------------------------------------
// Shared frame of every icon. Hidden from screen readers: the button
// around it carries the name.
function Icon({ children, size = 20 }: { children: ReactNode; size?: number }) {
  return (
    <svg
      viewBox="0 0 20 20"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {children}
    </svg>
  );
}

const RAYS =
  "M10 2.3v1.9M10 15.8v1.9M2.3 10h1.9M15.8 10h1.9M4.6 4.6l1.3 1.3M14.1 14.1l1.3 1.3M4.6 15.4l1.3-1.3M14.1 5.9l1.3-1.3";
const CUBE = "M10 2.8 16.4 6.4v7.2L10 17.2 3.6 13.6V6.4z";

export const PlayIcon = () => (
  <Icon size={22}>
    <path d="M6.5 4.2v11.6L15.8 10z" fill="currentColor" />
  </Icon>
);
export const PauseIcon = () => (
  <Icon size={22}>
    <path d="M6.8 4.6v10.8M13.2 4.6v10.8" strokeWidth="3" />
  </Icon>
);
export const AgainIcon = () => (
  <Icon size={22}>
    <path d="M4 10a6 6 0 1 0 2-4.5M6.4 2.4 6 5.6l3.2.5" />
  </Icon>
);
export const BackIcon = () => (
  <Icon>
    <path d="M12 5 7 10l5 5" />
  </Icon>
);
export const NextIcon = () => (
  <Icon>
    <path d="m8 5 5 5-5 5" />
  </Icon>
);
export const EyeIcon = ({ off }: { off: boolean }) => (
  <Icon>
    <path d="M2.5 10S5.2 5 10 5s7.5 5 7.5 5-2.7 5-7.5 5-7.5-5-7.5-5z" />
    <circle cx="10" cy="10" r="2.1" />
    {off && <path d="M3.5 16.5 16.5 3.5" />}
  </Icon>
);
export const TickIcon = () => (
  <Icon size={18}>
    <path d="m4.5 10.5 3.6 3.6 7.4-8" strokeWidth="2.2" />
  </Icon>
);

export const SunIcon = () => (
  <Icon>
    <circle cx="10" cy="10" r="3.3" />
    <path d={RAYS} />
  </Icon>
);
export const MoonIcon = () => (
  <Icon>
    <path d="M16.8 11.9A7 7 0 0 1 8.1 3.2a7 7 0 1 0 8.7 8.7z" />
  </Icon>
);
export const MenuIcon = ({ open }: { open: boolean }) => (
  <Icon>{open ? <path d="m5 5 10 10M15 5 5 15" /> : <path d="M3 6.5h14M3 13.5h14" />}</Icon>
);

// ------------------------------------------
// Logo
// ------------------------------------------
// A robot's laser reaching a box, as in public/icon.svg.
export const Logo = () => (
  <svg viewBox="0 0 32 32" aria-hidden="true">
    <rect width="32" height="32" rx="9" fill="var(--ink)" />
    <path d="M9 23 14.5 7.5A17 17 0 0 1 24.5 17.5z" fill="var(--haze)" opacity="0.28" />
    <path d="M9 23 19.5 12.5" stroke="var(--haze)" strokeWidth="2" strokeLinecap="round" />
    <circle cx="9" cy="23" r="3.6" fill="var(--haze)" />
    <rect x="18.5" y="6" width="7.5" height="7.5" rx="1.2" fill="var(--haze)" />
  </svg>
);

// ------------------------------------------
// WeatherIcon
// ------------------------------------------
// A black box, fog, the sun, or a white box.
export function WeatherIcon({ condition }: { condition: Cond }) {
  if (condition === "C2")
    return (
      <Icon>
        <path d="M3 6.2h9.5M15.3 6.2H17M3 10h2.5M8.3 10H17M3 13.8h7.5M13.3 13.8H17" />
      </Icon>
    );
  if (condition === "C3") return <SunIcon />;
  return (
    <Icon>
      <path d={CUBE} fill={condition === "C1" ? "var(--box)" : "var(--box-white)"} />
      <path
        d="M3.6 6.4 10 10l6.4-3.6M10 10v7.2"
        stroke={condition === "C1" ? "var(--box-line)" : "currentColor"}
        strokeWidth="1.2"
      />
    </Icon>
  );
}

// ------------------------------------------
// WeatherPicker
// ------------------------------------------
// The four tested conditions as one row of buttons.
export function WeatherPicker({
  label,
  value,
  onPick,
}: {
  label: string;
  value: Cond | null;
  onPick: (c: Cond) => void;
}) {
  return (
    <div className="picker weather" role="group" aria-label={label}>
      {CONDS.map(c => (
        <button key={c} type="button" aria-pressed={c === value} onClick={() => onPick(c)}>
          <WeatherIcon condition={c} />
          <span>{COND_NAME[c]}</span>
        </button>
      ))}
    </div>
  );
}

// ------------------------------------------
// PathSample
// ------------------------------------------
// A short piece of a robot's line: solid, dashed or dotted, as drawn
// in the yard.
export function PathSample({ ctrl }: { ctrl: Ctrl }) {
  const dash = { info: undefined, blind: "8 5", fixed: "2.5 3.5" }[ctrl];
  return (
    <svg className="path-sample" viewBox="0 0 34 10" width="34" height="10" aria-hidden="true">
      <path d="M1 5h32" stroke={`var(--${ctrl})`} strokeWidth="5" strokeDasharray={dash} />
    </svg>
  );
}

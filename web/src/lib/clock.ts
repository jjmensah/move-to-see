// ==========================================================
// web/src/lib/clock.ts
// ==========================================================
// The replay's clock. Time runs on every frame for the 3D yard and
// the timeline, while React only hears about whole recorded steps.

// ------------------------------------------
// ClockState
// ------------------------------------------
// What the interface shows; a new object only when it changes.
export type ClockState = { step: number; playing: boolean; speed: number };

// ------------------------------------------
// Clock
// ------------------------------------------
// Plays from 0 to `end` seconds in recorded steps of `dt`.
export class Clock {
  t = 0;
  state: ClockState = { step: 0, playing: false, speed: 2.5 };
  private watchers = new Set<() => void>();
  private painters = new Set<() => void>();
  private frame = 0;
  private before = 0;

  constructor(
    readonly end: number,
    readonly dt: number,
  ) {}

  /** Calls back when the step, the speed or playing changes. */
  watch = (fn: () => void) => {
    this.watchers.add(fn);
    return () => void this.watchers.delete(fn);
  };

  /** Calls back whenever the time moves. */
  paint = (fn: () => void) => {
    this.painters.add(fn);
    return () => void this.painters.delete(fn);
  };

  read = () => this.state;

  play() {
    if (this.t >= this.end) this.t = 0;
    this.before = performance.now();
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(this.tick);
    this.update({ playing: true });
  }

  pause() {
    cancelAnimationFrame(this.frame);
    this.update({ playing: false });
  }

  /** Jumps to a time and stops there. */
  seek(t: number) {
    this.t = Math.min(this.end, Math.max(0, t));
    this.pause();
  }

  setSpeed(speed: number) {
    this.update({ speed });
  }
}

// ==========================================================
// web/src/scene/YardScene.ts
// ==========================================================
// The live 3D yard. Draws one recorded trial at a given time: the
// three robots, their paths and best guesses, and for the robot in
// focus every laser return and a sample of its belief. It knows
// nothing about React; components/Yard3D.tsx owns it.
//
// Positions between two recorded half-second steps are blended so
// the robots move smoothly. Nothing else is computed here.

import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Fog,
  Group,
  HemisphereLight,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PCFShadowMap,
  PerspectiveCamera,
  Points,
  RingGeometry,
  Scene,
  Vector3,
  WebGLRenderer,
  type InstancedMesh,
  type Material,
  type ShaderMaterial,
} from "three";
import { CTRLS, type Cond, type Ctrl, type Replay, type World } from "../data";
import type { Scans, TrialScans } from "../lib/scans";
import type { Theme } from "../theme";
import { BOX_COLOR, LOOKS, ROBOT_COLOR, SEARCH_COLOR, type Look } from "./look";
import {
  beamMaterial,
  frameGeometry,
  gravel,
  ground,
  guessMaterial,
  mist,
  returnsMaterial,
  ribbon,
  ribbonMaterial,
  rover,
  screen,
  type Air,
} from "./parts";

// ------------------------------------------
// Types
// ------------------------------------------
// What to show, the free area on screen, and a label's position.
export type SceneView = { focus: Ctrl; shown: Record<Ctrl, boolean>; belief: boolean; truth: boolean };
export type Area = { left: number; top: number; right: number; bottom: number };
export type Anchor = { id: "box" | "search" | "rough"; x: number; y: number };

type Robot = {
  group: Group;
  body: MeshLambertMaterial;
  path: Mesh<BufferGeometry, ShaderMaterial>;
  guess: Mesh<BufferGeometry, MeshBasicMaterial>;
  pulse: Mesh<RingGeometry, MeshBasicMaterial>;
};

// ------------------------------------------
// Constants
// ------------------------------------------
// Lens, default viewpoints and how far a visitor can turn the yard.
const FOV = 24;
const DEG = Math.PI / 180;
const WIDE = { az: -101 * DEG, el: 40 * DEG };
const TALL = { az: -153 * DEG, el: 47 * DEG };
const TURN = 75 * DEG;
const LOWEST = 16 * DEG,
  HIGHEST = 84 * DEG;
/** Milliseconds for the first view to clear, and for the weather to change. */
const INTRO_MS = 1900,
  WEATHER_MS = 900;
/** Dash and gap of each path, so the lines differ without colour. */
const DASHES: Record<Ctrl, { dash?: number; space?: number }> = {
  info: {},
  blind: { dash: 0.2, space: 0.12 },
  fixed: { dash: 0.055, space: 0.075 },
};

/** Relative size of each robot's outline. */
const NEST: Record<Ctrl, number> = { info: 1, fixed: 0.94, blind: 0.88 };

const ease = (t: number) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 3;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

// ------------------------------------------
// YardScene
// ------------------------------------------
// Owns the renderer, the camera and every object in the yard.
export class YardScene {
  private renderer: WebGLRenderer;
  private scene = new Scene();
  private camera = new PerspectiveCamera(FOV, 1, 0.5, 120);
  private sky = new HemisphereLight();
  private sun = new DirectionalLight();
  private air: Air = { uHaze: { value: new Color() }, uNear: { value: 1 }, uFar: { value: 2 } };
  private line = { value: new Color() };
  private linearHaze = { value: new Color() };
  private floor: ReturnType<typeof ground>;
  private mist: ReturnType<typeof mist>;
  private stones: InstancedMesh;
  private walls: { mesh: Mesh<BufferGeometry, MeshLambertMaterial>; frame: Mesh; out: Vector3 }[] = [];
  private box = new Group();
  private boxBody: Mesh<BufferGeometry, MeshLambertMaterial>;
  private boxLine: MeshBasicMaterial;
  private drop: Mesh<BufferGeometry, MeshBasicMaterial>;
  private robots = {} as Record<Ctrl, Robot>;
  private search: Mesh<BufferGeometry, MeshBasicMaterial>;
  private route: Mesh<BufferGeometry, ShaderMaterial>;
  private returns: Points<BufferGeometry, ShaderMaterial>;
  private guesses: Points<BufferGeometry, ShaderMaterial>;
  private beams: LineSegments<BufferGeometry, ShaderMaterial>;
  private paint = {
    wall: new MeshLambertMaterial(),
    crate: new MeshLambertMaterial(),
    stone: new MeshLambertMaterial(),
    dark: new MeshLambertMaterial({ color: "#1c262c" }),
    light: new MeshLambertMaterial({ color: "#f4f8fa" }),
    edge: new MeshBasicMaterial(),
  };

  private theme: Theme = "light";
  private from: Look;
  private to: Look;
  private changedAt = -1e9;
  private startedAt = -1;
  private replay: Replay | null = null;
  private scans: TrialScans | null = null;
  private cloudOf: Scans | null = null;
  private beamScan = -2;
  private guessStep = -1;
  private view: SceneView = {
    focus: "info",
    shown: { info: true, blind: true, fixed: true },
    belief: true,
    truth: true,
  };

  private width = 1;
  private height = 1;
  private area: Area = { left: 0, top: 0, right: 1, bottom: 1 };
  private distance = 20;
  private shift: [number, number] = [0, 0];
  private turn = 0;
  private tilt = 0;
  private centre: Vector3;

  constructor(
    canvas: HTMLCanvasElement,
    private world: World,
  ) {
    this.renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    this.camera.up.set(0, 0, 1);
    this.from = this.to = LOOKS.light.C2;
    const [x0, x1, y0, y1] = world.arena;
    this.centre = new Vector3((x0 + x1) / 2, (y0 + y1) / 2, 0.35);
    this.scene.fog = new Fog(0xffffff, 1, 2);
    this.scene.background = this.linearHaze.value;

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.radius = 5;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.03;
    Object.assign(this.sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 40 });
    this.sun.target.position.copy(this.centre);
    this.scene.add(this.sky, this.sun, this.sun.target);

    this.floor = ground(world, { uLine: this.line, uHaze: this.air.uHaze });
    this.stones = gravel(world, this.paint.stone);
    this.mist = mist(world, this.air.uHaze);
    this.scene.add(this.floor.mesh, this.stones, this.mist.group);
    this.buildWalls();
    this.buildCrates();

    const [hx, hy, hz] = world.targetHalf;
    this.boxLine = new MeshBasicMaterial({ transparent: true, fog: false });
    this.boxBody = new Mesh(new BoxGeometry(2 * hx, 2 * hy, 2 * hz), new MeshLambertMaterial({ fog: false }));
    this.boxBody.castShadow = true;
    this.box.add(this.boxBody, new Mesh(frameGeometry([2 * hx, 2 * hy, 2 * hz], 0.012), this.boxLine));
    // The simulated box floats at its height; a thin line shows where it is over the ground.
    this.drop = new Mesh(new CylinderGeometry(0.009, 0.009, 1, 8).rotateX(Math.PI / 2), this.boxLine);
    this.scene.add(this.box, this.drop);

    // Every place the box could occupy: the region of its centre, grown by its half size.
    const { lo, hi } = world.prior;
    const region = [0, 1, 2].map(a => hi[a] - lo[a] + 2 * world.targetHalf[a]) as [number, number, number];
    this.search = new Mesh(
      frameGeometry(region, 0.016),
      new MeshBasicMaterial({ transparent: true, depthWrite: false, opacity: 0.6, fog: false }),
    );
    this.search.position.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    this.route = this.strip(world.fixedRoute, 0.028, { dash: 0.05, space: 0.13, alpha: 0.5 });
    this.scene.add(this.search, this.route);

    for (const c of CTRLS) this.robots[c] = this.buildRobot(c);

    this.returns = new Points(new BufferGeometry(), returnsMaterial(this.air));
    this.guesses = new Points(new BufferGeometry(), guessMaterial(this.air));
    this.beams = new LineSegments(new BufferGeometry(), beamMaterial(this.air));
    for (const [i, o] of [this.beams, this.returns, this.guesses].entries()) {
      o.frustumCulled = false;
      o.renderOrder = 40 + i;
      this.scene.add(o);
    }
  }

  // ------------------------------------------
  // strip
  // ------------------------------------------
  // A dashed line on the ground.
  private strip(points: number[][], width: number, style: { dash: number; space: number; alpha: number }) {
    // Split at the corners so that dashes stay square.
    const dense: number[][] = [];
    for (let i = 1; i < points.length; i++) {
      const [a, b] = [points[i - 1], points[i]];
      const n = Math.max(2, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05));
      for (let j = i === 1 ? 0 : 1; j <= n; j++) dense.push([mix(a[0], b[0], j / n), mix(a[1], b[1], j / n)]);
    }
    const mesh = new Mesh(ribbon(dense, width, 0.006), ribbonMaterial(this.air, style));
    mesh.renderOrder = 2;
    return mesh;
  }

  // ------------------------------------------
  // buildWalls
  // ------------------------------------------
  // The walls the camera looks over fade out, leaving a low curb.
  private buildWalls() {
    const outward = [new Vector3(0, -1, 0), new Vector3(0, 1, 0), new Vector3(-1, 0, 0), new Vector3(1, 0, 0)];
    this.world.boxes.slice(0, 4).forEach((b, i) => {
      const size = [0, 1, 2].map(a => b.hi[a] - b.lo[a]) as [number, number, number];
      const at = [0, 1, 2].map(a => (b.hi[a] + b.lo[a]) / 2) as [number, number, number];
      const mesh = new Mesh(new BoxGeometry(...size), new MeshLambertMaterial({ transparent: true }));
      mesh.position.set(...at);
      mesh.receiveShadow = true;
      const frame = new Mesh(frameGeometry(size, 0.012), new MeshBasicMaterial({ transparent: true }));
      frame.position.copy(mesh.position);
      const curb = new Mesh(new BoxGeometry(size[0], size[1], 0.05), this.paint.wall);
      curb.position.set(at[0], at[1], 0.025);
      this.scene.add(mesh, frame, curb);
      this.walls.push({ mesh, frame, out: outward[i] });
    });
  }

  // ------------------------------------------
  // buildCrates
  // ------------------------------------------
  // The three crates that hide the box from the start.
  private buildCrates() {
    for (const b of this.world.boxes.slice(4)) {
      const size = [0, 1, 2].map(a => b.hi[a] - b.lo[a]) as [number, number, number];
      const mesh = new Mesh(new BoxGeometry(...size), this.paint.crate);
      mesh.position.set((b.hi[0] + b.lo[0]) / 2, (b.hi[1] + b.lo[1]) / 2, (b.hi[2] + b.lo[2]) / 2);
      mesh.castShadow = mesh.receiveShadow = true;
      const frame = new Mesh(frameGeometry(size, 0.014), this.paint.edge);
      frame.position.copy(mesh.position);
      this.scene.add(mesh, frame);
    }
  }

  // ------------------------------------------
  // buildRobot
  // ------------------------------------------
  // The rover, its path, the outline of its best guess and the ring
  // that marks the moment it is sure.
  private buildRobot(c: Ctrl): Robot {
    const body = new MeshLambertMaterial();
    const group = rover(body, this.paint.dark, this.paint.light);
    const path = new Mesh(new BufferGeometry(), ribbonMaterial(this.air, { ...DASHES[c], alpha: 0.95 }));
    path.renderOrder = 28.5;
    path.frustumCulled = false;
    const [hx, hy, hz] = this.world.targetHalf;
    const guess = new Mesh(
      frameGeometry([2 * hx, 2 * hy, 2 * hz], 0.03),
      new MeshBasicMaterial({ transparent: true, depthWrite: false, fog: false }),
    );
    guess.renderOrder = 30;
    const pulse = new Mesh(
      new RingGeometry(0.93, 1, 72),
      new MeshBasicMaterial({ transparent: true, depthWrite: false, fog: false }),
    );
    pulse.position.z = 0.012;
    pulse.renderOrder = 28.4;
    this.scene.add(group, path, guess, pulse);
    return { group, body, path, guess, pulse };
  }

  // ------------------------------------------
  // setLook
  // ------------------------------------------
  // Changes weather or theme; the air drifts from one to the other.
  setLook(condition: Cond, theme: Theme, now: number, instant = false) {
    const next = LOOKS[theme][condition];
    this.from = this.blend(now);
    this.to = next;
    this.changedAt = instant ? -1e9 : now;
    this.theme = theme;
    for (const c of CTRLS) {
      const hex = ROBOT_COLOR[theme][c];
      const r = this.robots[c];
      r.body.color.set(hex);
      r.body.emissive.set(hex);
      r.body.emissiveIntensity = theme === "dark" ? 0.4 : 0.12;
      r.guess.material.color.set(hex);
      r.pulse.material.color.set(hex);
      r.path.material.uniforms.uColor.value.copy(screen(hex));
    }
    this.route.material.uniforms.uColor.value.copy(screen(ROBOT_COLOR[theme].fixed));
    this.search.material.color.set(SEARCH_COLOR[theme]);
    const white = this.world.conditions[condition].rho > 0.5;
    this.boxBody.material.color.set(white ? BOX_COLOR.white : BOX_COLOR.black);
    this.boxLine.color.set(theme === "dark" ? "#9fb2bc" : white ? "#2a3a43" : "#4c5b63");
    this.boxLine.opacity = theme === "dark" || white ? 0.9 : 0.5;
    this.applyFocus();
  }

  // ------------------------------------------
  // blend
  // ------------------------------------------
  // The look at this moment, part way between the last two.
  private blend(now: number): Look {
    const t = ease((now - this.changedAt) / WEATHER_MS);
    if (t >= 1) return this.to;
    const out = { ...this.to } as Record<string, unknown>;
    for (const key of Object.keys(this.to) as (keyof Look)[]) {
      const a = this.from[key],
        b = this.to[key];
      if (typeof a === "number" && typeof b === "number") out[key] = mix(a, b, t);
      else if (Array.isArray(a) && Array.isArray(b)) out[key] = a.map((v, i) => mix(v, b[i], t));
      else out[key] = `#${new Color(a as string).lerp(new Color(b as string), t).getHexString()}`;
    }
    return out as Look;
  }

  // ------------------------------------------
  // applyLook
  // ------------------------------------------
  // Writes a look into the lights, the haze and the materials.
  private applyLook(look: Look, clearing: number) {
    this.linearHaze.value.set(look.haze);
    this.air.uHaze.value.copy(screen(look.haze));
    // Until the first view has cleared, the haze sits in front of the yard.
    const veil = (1 - clearing) * 20;
    const fog = this.scene.fog as Fog;
    fog.color.copy(this.linearHaze.value);
    fog.near = this.air.uNear.value = Math.max(0.1, this.distance + look.near - veil);
    fog.far = this.air.uFar.value = Math.max(0.2, this.distance + look.far - veil * 1.35);
    this.sky.color.set(look.sky);
    this.sky.groundColor.set(look.bounce);
    this.sky.intensity = look.ambient;
    this.sun.color.set(look.sun);
    this.sun.intensity = look.direct;
    this.sun.position
      .set(...look.from)
      .normalize()
      .multiplyScalar(18)
      .add(this.centre);
    this.floor.material.color.set(look.ground);
    this.line.value.set(look.line);
    this.paint.wall.color.set(look.wall);
    this.paint.crate.color.set(look.crate);
    this.paint.stone.color.set(look.stone);
    this.paint.edge.color.set(look.edge);
    this.mist.material.uniforms.uAmount.value = look.mist;
    this.mist.group.visible = look.mist > 0.01;
    for (const w of this.walls) {
      w.mesh.material.color.set(look.wall);
      (w.frame.material as MeshBasicMaterial).color.set(look.edge);
    }
  }

  // ------------------------------------------
  // setReplay
  // ------------------------------------------
  // Loads a trial's paths. The returns follow once they arrive.
  setReplay(replay: Replay) {
    this.replay = replay;
    this.setScans(null);
    const [x, y, z] = replay.qTrue;
    const below = z - this.world.targetHalf[2];
    this.box.position.set(x, y, z);
    this.drop.position.set(x, y, below / 2);
    this.drop.scale.z = Math.max(below, 0.001);
    for (const c of CTRLS) {
      const mesh = this.robots[c].path;
      mesh.geometry.dispose();
      mesh.geometry = ribbon(replay.controllers[c].states, 0.075, 0.01 + CTRLS.indexOf(c) * 0.002, replay.dt);
    }
  }

  // ------------------------------------------
  // setScans
  // ------------------------------------------
  // Hands over the trial's laser returns, or clears them.
  setScans(scans: TrialScans | null) {
    this.scans = scans;
    this.applyFocus();
  }

  setView(view: SceneView) {
    this.view = view;
    this.applyFocus();
  }

  // ------------------------------------------
  // applyFocus
  // ------------------------------------------
  // Points the returns and guesses at the robot in focus.
  private applyFocus() {
    const { focus } = this.view;
    const scans = this.scans?.controllers[focus] ?? null;
    if (scans !== this.cloudOf) {
      this.cloudOf = scans;
      const g = new BufferGeometry();
      if (scans) {
        g.setAttribute("position", new BufferAttribute(scans.position, 3));
        g.setAttribute("time", new BufferAttribute(scans.time, 1));
        g.setAttribute("target", new BufferAttribute(Float32Array.from(scans.target), 1));
      }
      this.returns.geometry.dispose();
      this.returns.geometry = g;
      this.beamScan = -2;
      this.guessStep = -1;
    }
    const color = screen(ROBOT_COLOR[this.theme][focus]);
    const u = this.returns.material.uniforms;
    u.uFresh.value.copy(color);
    u.uOld.value.copy(color).lerp(screen(this.theme === "dark" ? "#cfdde5" : "#31454f"), 0.45);
    this.guesses.material.uniforms.uColor.value.copy(color);
    this.beams.material.uniforms.uColor.value.copy(color);
  }

  // ------------------------------------------
  // resize
  // ------------------------------------------
  // Fits the yard into the part of the canvas that no panel covers.
  resize(width: number, height: number, area: Area, ratio: number) {
    this.width = width;
    this.height = height;
    this.area = area;
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    const scale = (height * ratio) / (2 * Math.tan((FOV * DEG) / 2));
    this.returns.material.uniforms.uScale.value = scale;
    this.guesses.material.uniforms.uScale.value = scale;
    this.fit();
  }

  // ------------------------------------------
  // angles
  // ------------------------------------------
  // Default viewpoint for this shape of area, plus the visitor's turn.
  private angles() {
    const { left, right, top, bottom } = this.area;
    const base = (right - left) / Math.max(1, bottom - top) < 1.05 ? TALL : WIDE;
    return { az: base.az + this.turn, el: Math.min(HIGHEST, Math.max(LOWEST, base.el + this.tilt)) };
  }

  // ------------------------------------------
  // fit
  // ------------------------------------------
  // Finds the closest distance at which the yard fits the free area
  // from the default viewpoint, and the shift that centres it there.
  private fit() {
    const [turn, tilt] = [this.turn, this.tilt];
    this.turn = this.tilt = 0;
    const [x0, x1, y0, y1] = this.world.arena;
    const corners = [x0, x1].flatMap(x => [y0, y1].flatMap(y => [0, 1].map(z => new Vector3(x, y, z))));
    const spanX = this.area.right - this.area.left,
      spanY = this.area.bottom - this.area.top;
    this.camera.clearViewOffset();
    const bounds = (distance: number) => {
      this.place(distance);
      let [l, r, t, b] = [Infinity, -Infinity, Infinity, -Infinity];
      for (const c of corners) {
        const p = c.clone().project(this.camera);
        const x = ((p.x + 1) / 2) * this.width,
          y = ((1 - p.y) / 2) * this.height;
        l = Math.min(l, x);
        r = Math.max(r, x);
        t = Math.min(t, y);
        b = Math.max(b, y);
      }
      return { l, r, t, b };
    };
    let near = 9,
      far = 90;
    for (let i = 0; i < 26; i++) {
      const mid = (near + far) / 2;
      const { l, r, t, b } = bounds(mid);
      if (r - l <= spanX && b - t <= spanY) far = mid;
      else near = mid;
    }
    this.distance = far;
    const { l, r, t, b } = bounds(far);
    this.shift = [
      (l + r) / 2 - (this.area.left + this.area.right) / 2,
      (t + b) / 2 - (this.area.top + this.area.bottom) / 2,
    ];
    this.camera.setViewOffset(this.width, this.height, this.shift[0], this.shift[1], this.width, this.height);
    [this.turn, this.tilt] = [turn, tilt];
  }

  // ------------------------------------------
  // place
  // ------------------------------------------
  // Moves the camera to its viewpoint at a distance from the centre.
  private place(distance: number) {
    const { az, el } = this.angles();
    this.camera.position
      .set(Math.cos(az) * Math.cos(el), Math.sin(az) * Math.cos(el), Math.sin(el))
      .multiplyScalar(distance)
      .add(this.centre);
    this.camera.lookAt(this.centre);
    this.camera.updateMatrixWorld();
    this.camera.updateProjectionMatrix();
  }

  /** Turns the yard by a drag, in radians. */
  orbit(turn: number, tilt: number) {
    this.turn = Math.max(-TURN, Math.min(TURN, this.turn + turn));
    this.tilt = Math.max(-0.5, Math.min(0.75, this.tilt + tilt));
  }

  /** Back to the default viewpoint. */
  resetOrbit() {
    this.turn = this.tilt = 0;
  }

  /** Starts the first view: the haze lifts off the yard. */
  begin(now: number, instant: boolean) {
    this.startedAt = instant ? -1e9 : now;
  }

  // ------------------------------------------
  // draw
  // ------------------------------------------
  // Draws the trial at time t. Returns true while the weather or the
  // first view is still changing, so the caller keeps drawing.
  draw(t: number, now: number): boolean {
    const clearing = this.startedAt === -1 ? 0 : ease((now - this.startedAt) / INTRO_MS);
    this.place(this.distance * (1 + 0.07 * (1 - clearing)));
    this.applyLook(this.blend(now), clearing);
    this.mist.material.uniforms.uClock.value = now / 1000;
    const facing = this.camera.position.clone().sub(this.centre).normalize();
    for (const w of this.walls) {
      const solid = 1 - Math.min(1, Math.max(0, (facing.dot(w.out) + 0.02) / 0.16));
      w.mesh.material.opacity = solid;
      w.mesh.visible = solid > 0.01;
      (w.frame.material as MeshBasicMaterial).opacity = mix(0.13, 0.55, solid);
    }
    this.box.visible = this.drop.visible = this.view.truth;
    if (this.replay) this.drawTrial(this.replay, t);
    this.renderer.render(this.scene, this.camera);
    return clearing < 1 || now - this.changedAt < WEATHER_MS;
  }

  // ------------------------------------------
  // drawTrial
  // ------------------------------------------
  // Places the robots, guesses and laser data for one moment.
  private drawTrial(replay: Replay, t: number) {
    const last = this.world.steps;
    const at = Math.min(last, Math.max(0, t / replay.dt));
    const k = Math.min(last - 1, Math.floor(at)),
      f = at - k;
    const step = Math.min(last, Math.floor(at + 1e-6));
    for (const c of CTRLS) {
      const r = this.robots[c],
        d = replay.controllers[c],
        on = this.view.shown[c];
      const [a, b] = [d.states[k], d.states[k + 1]];
      const turn = Math.atan2(Math.sin(b[2] - a[2]), Math.cos(b[2] - a[2]));
      r.group.position.set(mix(a[0], b[0], f), mix(a[1], b[1], f), 0);
      r.group.rotation.z = a[2] + turn * f;
      // All three start on the same spot: the one in focus covers the others.
      r.group.scale.setScalar(c === this.view.focus ? 1 : 0.94);
      r.group.visible = r.path.visible = on;
      r.path.material.uniforms.uTime.value = t + 1e-4;
      const [m0, m1] = [d.mean[Math.max(0, step - 1)], d.mean[step]];
      const settle = Math.min(1, (at - step) / 0.35);
      r.guess.position.set(mix(m0[0], m1[0], settle), mix(m0[1], m1[1], settle), mix(m0[2], m1[2], settle));
      r.guess.visible = on && this.view.belief;
      const sure = d.dwellStart === null ? Infinity : (d.dwellStart + this.world.dwellSamples - 1) * replay.dt;
      r.guess.material.opacity = t >= sure ? 1 : 0.72;
      // Nested sizes keep equal guesses apart.
      r.guess.scale.setScalar((t >= sure ? 1.12 : 1) * NEST[c]);
      const since = (t - sure) / 1.6;
      r.pulse.visible = on && since >= 0 && since < 1;
      if (r.pulse.visible) {
        r.pulse.position.set(d.mean[step][0], d.mean[step][1], 0.012);
        r.pulse.scale.setScalar(0.3 + 1.5 * ease(since));
        r.pulse.material.opacity = 0.9 * (1 - since);
      }
    }
    this.drawLaser(replay, t, step);
  }

  // ------------------------------------------
  // drawLaser
  // ------------------------------------------
  // The returns so far, the latest scan's beams and the guesses of
  // the robot in focus.
  private drawLaser(replay: Replay, t: number, step: number) {
    const s = this.cloudOf,
      on = this.view.shown[this.view.focus];
    this.returns.visible = this.beams.visible = Boolean(s) && on;
    this.guesses.visible = Boolean(s) && on && this.view.belief;
    if (!s) return;
    this.returns.material.uniforms.uTime.value = t + 1e-4;
    if (step - 1 !== this.beamScan) {
      this.beamScan = step - 1;
      this.beams.geometry.dispose();
      this.beams.geometry = this.beamGeometry(s, this.beamScan);
    }
    const age = Math.min(1, t / replay.dt - step);
    this.beams.material.uniforms.uAlpha.value = mix(1, 0.45, Math.max(0, age));
    if (step !== this.guessStep) {
      this.guessStep = step;
      const n = this.scans!.header.guesses * 3;
      const g = new BufferGeometry();
      g.setAttribute("position", new BufferAttribute(s.guesses.subarray(step * n, (step + 1) * n), 3));
      this.guesses.geometry.dispose();
      this.guesses.geometry = g;
    }
  }

  // ------------------------------------------
  // beamGeometry
  // ------------------------------------------
  // One line per return of a scan. Beams that hit the box are strong,
  // the rest only hint at the sweep.
  private beamGeometry(s: Scans, scan: number): BufferGeometry {
    const g = new BufferGeometry();
    if (scan < 0) return g;
    const [a, b] = [s.first[scan], s.first[scan + 1]];
    const position = new Float32Array((b - a) * 6),
      strength = new Float32Array((b - a) * 2);
    for (let i = a; i < b; i++) {
      position.set(s.sensor.subarray(scan * 3, scan * 3 + 3), (i - a) * 6);
      position.set(s.position.subarray(i * 3, i * 3 + 3), (i - a) * 6 + 3);
      strength.fill(s.target[i] ? 0.85 : 0.07, (i - a) * 2, (i - a) * 2 + 2);
    }
    g.setAttribute("position", new BufferAttribute(position, 3));
    g.setAttribute("strength", new BufferAttribute(strength, 1));
    return g;
  }

  // ------------------------------------------
  // anchors
  // ------------------------------------------
  // Where the HTML labels belong, in canvas pixels.
  anchors(): Anchor[] {
    const { hi } = this.world.prior;
    const [rx0, rx1, ry0] = this.world.rough[0];
    const [hx, hy, hz] = this.world.targetHalf;
    const points: [Anchor["id"], Vector3][] = [
      ["search", new Vector3(hi[0] + hx, hi[1] + hy, hi[2] + hz)],
      ["rough", new Vector3((rx0 + rx1) / 2, ry0, 0)],
    ];
    if (this.replay && this.view.truth)
      points.push(["box", new Vector3(...this.replay.qTrue).add(new Vector3(0, 0, hz))]);
    return points.map(([id, p]) => ({ id, ...this.toScreen(p) }));
  }

  private toScreen(p: Vector3) {
    const q = p.clone().project(this.camera);
    return { x: ((q.x + 1) / 2) * this.width, y: ((1 - q.y) / 2) * this.height };
  }

  /** The visible robot under a point of the canvas, if any. */
  pick(x: number, y: number): Ctrl | null {
    let best: Ctrl | null = null,
      closest = 34;
    for (const c of CTRLS) {
      if (!this.view.shown[c]) continue;
      const s = this.toScreen(this.robots[c].group.position.clone().setZ(0.25));
      const d = Math.hypot(s.x - x, s.y - y);
      if (d < closest) [best, closest] = [c, d];
    }
    return best;
  }

  // ------------------------------------------
  // dispose
  // ------------------------------------------
  // Frees the graphics memory and the WebGL context.
  dispose() {
    this.scene.traverse(o => {
      const m = o as Mesh;
      m.geometry?.dispose();
      for (const material of [m.material].flat() as (Material | undefined)[]) material?.dispose();
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}

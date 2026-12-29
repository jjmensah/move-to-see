// ==========================================================
// web/src/scene/parts.ts
// ==========================================================
// The things standing in the 3D yard and the shaders that draw the
// recorded data on top of it. World axes are the simulation's:
// metres, x east, y north, z up.

import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DataTexture,
  DoubleSide,
  Group,
  IcosahedronGeometry,
  InstancedMesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshLambertMaterial,
  PlaneGeometry,
  Quaternion,
  RedFormat,
  RepeatWrapping,
  ShaderMaterial,
  Vector2,
  Vector3,
  Vector4,
  type IUniform,
} from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { World } from "../data";

// ------------------------------------------
// Air
// ------------------------------------------
// Uniforms shared by every material that fades into the haze.
export type Air = {
  uHaze: IUniform<Color>;
  uNear: IUniform<number>;
  uFar: IUniform<number>;
};

// ------------------------------------------
// screen
// ------------------------------------------
// Three.js keeps colours in linear light; the shaders below write
// display values directly, so their colours are converted here.
export const screen = (hex: string) => new Color(hex).convertLinearToSRGB();

const HAZE = /* glsl */ `
  uniform vec3 uHaze;
  uniform float uNear, uFar;
  vec3 haze(vec3 c, float depth) { return mix(c, uHaze, smoothstep(uNear, uFar, depth)); }
`;

// ------------------------------------------
// random
// ------------------------------------------
// Small seeded generator, so gravel and mist look the same on every
// visit.
export function random(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------
// frameGeometry
// ------------------------------------------
// The twelve edges of a box as thin bars, so outlines keep a real
// thickness on every screen.
export function frameGeometry(size: [number, number, number], bar: number): BufferGeometry {
  const [w, d, h] = size;
  const bars: BufferGeometry[] = [];
  for (const a of [-1, 1])
    for (const b of [-1, 1]) {
      bars.push(new BoxGeometry(w + bar, bar, bar).translate(0, (a * d) / 2, (b * h) / 2));
      bars.push(new BoxGeometry(bar, d + bar, bar).translate((a * w) / 2, 0, (b * h) / 2));
      bars.push(new BoxGeometry(bar, bar, h + bar).translate((a * w) / 2, (b * d) / 2, 0));
    }
  const merged = mergeGeometries(bars);
  bars.forEach(g => g.dispose());
  return merged;
}

// ------------------------------------------
// ground
// ------------------------------------------
// The yard floor: a metre grid, soft shade where things stand on
// it, and a fade into the haze outside the walls.
export function ground(world: World, colors: { uLine: IUniform<Color>; uHaze: IUniform<Color> }) {
  const [x0, x1, y0, y1] = world.arena;
  const crates = world.boxes.slice(4).filter(b => b.lo[2] === 0);
  const material = new MeshLambertMaterial();
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, colors, {
      uArena: { value: new Vector4(x0, y0, x1, y1) },
      uCrates: { value: crates.map(b => new Vector4(b.lo[0], b.lo[1], b.hi[0], b.hi[1])) },
    });
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vFloor;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFloor = (modelMatrix * vec4(position, 1.)).xy;");
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        /* glsl */ `#include <common>
        varying vec2 vFloor;
        uniform vec4 uArena;
        uniform vec4 uCrates[${crates.length}];
        uniform vec3 uLine, uHaze;
        float gap(vec4 r) { return length(max(max(r.xy - vFloor, vFloor - r.zw), 0.)); }`,
      )
      .replace(
        "#include <color_fragment>",
        /* glsl */ `#include <color_fragment>
        float outside = gap(uArena);
        vec2 edge = min(vFloor - uArena.xy, uArena.zw - vFloor);
        float inside = step(0., min(edge.x, edge.y));
        vec2 cell = abs(fract(vFloor + .5) - .5) / fwidth(vFloor);
        float line = 1. - min(min(cell.x, cell.y), 1.);
        diffuseColor.rgb = mix(diffuseColor.rgb, uLine, line * .5 * inside);
        float shade = inside * .22 * exp(-min(edge.x, edge.y) / .35);
        for (int i = 0; i < ${crates.length}; i++) shade += .3 * exp(-gap(uCrates[i]) / .22);
        diffuseColor.rgb *= 1. - min(shade, .5);`,
      )
      .replace(
        "#include <fog_fragment>",
        /* glsl */ `#include <fog_fragment>
        gl_FragColor.rgb = mix(gl_FragColor.rgb, uHaze, smoothstep(0., 7., outside));`,
      );
  };
  const mesh = new Mesh(new PlaneGeometry(90, 90), material);
  mesh.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0);
  mesh.receiveShadow = true;
  return { mesh, material };
}

// ------------------------------------------
// gravel
// ------------------------------------------
// Loose stones over the rough patch, where robots must slow down.
export function gravel(world: World, material: MeshLambertMaterial): InstancedMesh {
  const next = random(7);
  const count = 340;
  const mesh = new InstancedMesh(new IcosahedronGeometry(1, 0), material, count);
  const m = new Matrix4(),
    q = new Quaternion(),
    axis = new Vector3();
  for (let i = 0; i < count; i++) {
    const [a, b, c, d] = world.rough[i % world.rough.length];
    const r = 0.022 + 0.045 * next() ** 2;
    axis.set(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
    q.setFromAxisAngle(axis, next() * Math.PI);
    m.compose(
      new Vector3(a + 0.05 + next() * (b - a - 0.1), c + 0.05 + next() * (d - c - 0.1), r * 0.35),
      q,
      new Vector3(r, r, r * 0.7),
    );
    mesh.setMatrixAt(i, m);
  }
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

// ------------------------------------------
// rover
// ------------------------------------------
// A small four-wheeled robot facing +x with its sensor 0.4 m up, as
// in the simulation.
export function rover(body: MeshLambertMaterial, dark: MeshLambertMaterial, light: MeshLambertMaterial): Group {
  const group = new Group();
  // The reader has to find the robots in any weather, so the haze skips
  // them and they are drawn after the mist.
  for (const m of [body, dark, light]) {
    m.fog = false;
    m.transparent = true;
  }
  const add = (geometry: BufferGeometry, material: MeshLambertMaterial) => {
    const mesh = new Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.renderOrder = 29;
    group.add(mesh);
    return mesh;
  };
  add(new RoundedBoxGeometry(0.56, 0.36, 0.13, 3, 0.05).translate(0, 0, 0.21), body);
  const wheels: BufferGeometry[] = [];
  for (const x of [-0.18, 0.18])
    for (const y of [-0.215, 0.215]) wheels.push(new CylinderGeometry(0.105, 0.105, 0.085, 20).translate(x, y, 0.105));
  wheels.push(new CylinderGeometry(0.03, 0.03, 0.1, 12).rotateX(Math.PI / 2).translate(-0.02, 0, 0.32));
  wheels.push(new CylinderGeometry(0.097, 0.097, 0.026, 28).rotateX(Math.PI / 2).translate(-0.02, 0, 0.4));
  add(mergeGeometries(wheels.map(g => g.toNonIndexed())), dark);
  const puck = [
    new CylinderGeometry(0.1, 0.1, 0.04, 28).rotateX(Math.PI / 2).translate(-0.02, 0, 0.367),
    new CylinderGeometry(0.085, 0.1, 0.045, 28).rotateX(Math.PI / 2).translate(-0.02, 0, 0.435),
    new BoxGeometry(0.02, 0.2, 0.035).translate(0.277, 0, 0.22),
  ];
  add(mergeGeometries(puck.map(g => g.toNonIndexed())), light);
  return group;
}

// ------------------------------------------
// ribbon
// ------------------------------------------
// A flat strip along a path on the ground. Each vertex carries the
// distance along the path and the time the robot got there, so the
// shader can cut dashes and hide the part not driven yet.
export function ribbon(points: ArrayLike<number>[], width: number, z: number, dt = 0): BufferGeometry {
  const n = points.length;
  const position = new Float32Array(n * 2 * 3),
    along = new Float32Array(n * 2),
    time = new Float32Array(n * 2);
  const index: number[] = [];
  let length = 0,
    nx = 0,
    ny = 1;
  for (let i = 0; i < n; i++) {
    const [px, py] = [points[i][0], points[i][1]];
    const a = points[Math.max(0, i - 1)],
      b = points[Math.min(n - 1, i + 1)];
    const dx = b[0] - a[0],
      dy = b[1] - a[1],
      d = Math.hypot(dx, dy);
    if (d > 1e-4) {
      nx = -dy / d;
      ny = dx / d;
    }
    if (i > 0) length += Math.hypot(px - points[i - 1][0], py - points[i - 1][1]);
    for (const side of [0, 1]) {
      const s = (side - 0.5) * width;
      position.set([px + nx * s, py + ny * s, z], (i * 2 + side) * 3);
      along[i * 2 + side] = length;
      time[i * 2 + side] = i * dt;
    }
    if (i > 0) index.push(i * 2 - 2, i * 2 - 1, i * 2, i * 2, i * 2 - 1, i * 2 + 1);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(position, 3));
  geometry.setAttribute("along", new BufferAttribute(along, 1));
  geometry.setAttribute("time", new BufferAttribute(time, 1));
  geometry.setIndex(index);
  return geometry;
}

// ------------------------------------------
// ribbonMaterial
// ------------------------------------------
// Colour, dash pattern and the time up to which the path is shown.
export function ribbonMaterial(air: Air, options: { dash?: number; space?: number; alpha?: number }) {
  return new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    uniforms: {
      ...air,
      uColor: { value: new Color() },
      uTime: { value: 1e6 },
      uDash: { value: options.dash ?? 0 },
      uSpace: { value: options.space ?? 0 },
      uAlpha: { value: options.alpha ?? 1 },
    },
    vertexShader: /* glsl */ `
      attribute float along, time;
      varying float vAlong, vTime, vDepth;
      void main() {
        vAlong = along;
        vTime = time;
        vec4 p = modelViewMatrix * vec4(position, 1.);
        vDepth = -p.z;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE}
      uniform vec3 uColor;
      uniform float uTime, uDash, uSpace, uAlpha;
      varying float vAlong, vTime, vDepth;
      void main() {
        if (vTime > uTime) discard;
        float a = uAlpha;
        if (uDash > 0.) {
          float at = mod(vAlong, uDash + uSpace), soft = fwidth(vAlong);
          a *= smoothstep(0., soft, at) * (1. - smoothstep(uDash, uDash + soft, at));
        }
        gl_FragColor = vec4(mix(uColor, haze(uColor, vDepth), .35), a);
      }`,
  });
}

// ------------------------------------------
// returnsMaterial
// ------------------------------------------
// Laser returns as round dots. A return appears when its beam fires,
// starts bright, then settles into the map the robot has built up.
// Returns from the box stay larger.
export function returnsMaterial(air: Air) {
  return new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      ...air,
      uTime: { value: 0 },
      uFresh: { value: new Color() },
      uOld: { value: new Color() },
      uScale: { value: 1 },
      uAlpha: { value: 1 },
    },
    vertexShader: /* glsl */ `
      attribute float time, target;
      uniform float uTime, uScale;
      varying float vFresh, vTarget, vDepth;
      void main() {
        float age = uTime - time;
        vec4 p = modelViewMatrix * vec4(position, 1.);
        // Lift the dots off the surface they landed on.
        p.xyz *= .997;
        vDepth = -p.z;
        vTarget = target;
        vFresh = age < 0. ? 0. : exp(-age / .7);
        float size = mix(.028, .042, vFresh) * mix(1., 1.7, target);
        gl_Position = age < 0. ? vec4(2., 2., 2., 1.) : projectionMatrix * p;
        gl_PointSize = max(size * uScale / vDepth, 1.4);
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE}
      uniform vec3 uFresh, uOld;
      uniform float uAlpha;
      varying float vFresh, vTarget, vDepth;
      void main() {
        float d = length(gl_PointCoord - .5);
        float disc = 1. - smoothstep(.36, .5, d);
        float bright = max(vFresh, vTarget);
        vec3 c = mix(uOld, uFresh, bright);
        gl_FragColor = vec4(mix(haze(c, vDepth), c, .5), disc * uAlpha * mix(.42, 1., bright));
      }`,
  });
}

// ------------------------------------------
// guessMaterial
// ------------------------------------------
// The robot's guesses of where the box is, as soft rings.
export function guessMaterial(air: Air) {
  return new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { ...air, uColor: { value: new Color() }, uScale: { value: 1 }, uAlpha: { value: 0.8 } },
    vertexShader: /* glsl */ `
      uniform float uScale;
      varying float vDepth;
      void main() {
        vec4 p = modelViewMatrix * vec4(position, 1.);
        vDepth = -p.z;
        gl_Position = projectionMatrix * p;
        gl_PointSize = max(.085 * uScale / vDepth, 3.);
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE}
      uniform vec3 uColor;
      uniform float uAlpha;
      varying float vDepth;
      void main() {
        float d = length(gl_PointCoord - .5) * 2.;
        float disc = 1. - smoothstep(.82, 1., d);
        float a = disc * mix(.28, 1., smoothstep(.5, .72, d));
        gl_FragColor = vec4(mix(uColor, haze(uColor, vDepth), .3), a * uAlpha);
      }`,
  });
}

// ------------------------------------------
// beamMaterial
// ------------------------------------------
// Thin lines from the sensor to the returns of the current scan.
export function beamMaterial(air: Air) {
  return new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { ...air, uColor: { value: new Color() }, uAlpha: { value: 1 } },
    vertexShader: /* glsl */ `
      attribute float strength;
      varying float vStrength, vDepth;
      void main() {
        vStrength = strength;
        vec4 p = modelViewMatrix * vec4(position, 1.);
        vDepth = -p.z;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE}
      uniform vec3 uColor;
      uniform float uAlpha;
      varying float vStrength, vDepth;
      void main() { gl_FragColor = vec4(haze(uColor, vDepth), uAlpha * vStrength); }`,
  });
}

// ------------------------------------------
// noiseTexture
// ------------------------------------------
// Smooth tileable noise for the mist: a few octaves of a random grid
// blended with a cosine.
function noiseTexture(size = 128): DataTexture {
  const next = random(11);
  const data = new Float32Array(size * size);
  for (const [cells, weight] of [
    [4, 0.5],
    [8, 0.28],
    [16, 0.15],
    [32, 0.07],
  ]) {
    const grid = Array.from({ length: cells * cells }, next);
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        const u = (x / size) * cells,
          v = (y / size) * cells;
        const i = Math.floor(u),
          j = Math.floor(v);
        const s = (1 - Math.cos((u - i) * Math.PI)) / 2,
          t = (1 - Math.cos((v - j) * Math.PI)) / 2;
        const at = (a: number, b: number) => grid[(b % cells) * cells + (a % cells)];
        const low = at(i, j) * (1 - s) + at(i + 1, j) * s,
          high = at(i, j + 1) * (1 - s) + at(i + 1, j + 1) * s;
        data[y * size + x] += weight * (low * (1 - t) + high * t);
      }
  }
  const texture = new DataTexture(
    Uint8Array.from(data, v => Math.max(0, Math.min(255, v * 255))),
    size,
    size,
    RedFormat,
  );
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.magFilter = LinearFilter;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

// ------------------------------------------
// mist
// ------------------------------------------
// Stacked sheets of drifting noise. Together they read as a bank of
// fog lying in the yard. An illustration: the simulated fog is
// uniform.
export function mist(world: World, haze: IUniform<Color>, layers = 9) {
  const [x0, x1, y0, y1] = world.arena;
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uHaze: haze,
      uNoise: { value: noiseTexture() },
      uClock: { value: 0 },
      uAmount: { value: 0 },
      uCentre: { value: new Vector2((x0 + x1) / 2, (y0 + y1) / 2) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorld;
      void main() {
        vWorld = (modelMatrix * vec4(position, 1.)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.);
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 uHaze;
      uniform sampler2D uNoise;
      uniform float uClock, uAmount;
      uniform vec2 uCentre;
      varying vec3 vWorld;
      void main() {
        vec2 p = vWorld.xy * .055 + vWorld.z * vec2(.21, .13);
        float a = texture2D(uNoise, p + uClock * vec2(.0045, .0018)).r;
        float b = texture2D(uNoise, p * 1.9 - uClock * vec2(.003, .0052)).r;
        float bank = smoothstep(.36, .78, a * .65 + b * .35);
        float reach = 1. - smoothstep(6., 15., length(vWorld.xy - uCentre));
        gl_FragColor = vec4(uHaze, bank * reach * uAmount * .22);
      }`,
  });
  const group = new Group();
  const sheet = new PlaneGeometry(34, 34);
  for (let i = 0; i < layers; i++) {
    const mesh = new Mesh(sheet, material);
    mesh.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.12 + (i * 1.7) / layers);
    mesh.renderOrder = 20 + i;
    group.add(mesh);
  }
  return { group, material };
}

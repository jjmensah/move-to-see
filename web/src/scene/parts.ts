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


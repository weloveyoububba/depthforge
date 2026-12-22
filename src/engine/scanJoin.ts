/**
 * "Flip it and scan again": two scans of one item, standing differently each time, made into one with no hidden side.
 *
 * Each scan is reduced to the item's own surface points (the floor differs between them, so it goes). The turn that
 * brings the second onto the first is then searched for over every way the item could have been set down, by shape and
 * colour together, and refined. The second scan's pictures are moved into the first one's world and the floor pixels
 * are blanked in both, so the builder sees one item photographed from all round, bottom included.
 */
import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import { getFovTanXY } from './sceneFusion';
import { boxBlurRgb } from './surfaceFusion';
import { findMarks, matchMarks } from './surfaceMarks';

export interface ItemSpot {
  centre: [number, number, number];
  radius: number;
  up: [number, number, number];
  floor: number;
}

/** How the second scan sits on the first; plain numbers, so it can come back from the background process */
export interface JoinFit {
  /** Typical distance between the two scans' surfaces where they overlap, as a share of the item's size */
  gap: number;
  /** Share of the second scan's points that found a partner on the first */
  overlap: number;
  /** Second scan's world to the first's: p' = scale * turn * p + shift */
  scale: number;
  turn: [number, number, number, number];
  shift: [number, number, number];
  /** Each scan's item with its floor measured again close by */
  spotA: ItemSpot;
  spotB: ItemSpot;
}

/** Beyond this, the builder skips a pixel */
const NOTHING = 1e6;

/**
 * The floor right where the item stands, measured again from the finished distances. The scan's own floor is an average
 * over a wide area; a degree of tilt there leaves slivers of carpet standing "above" it, which would pass for item.
 */
function settleFloor(frames: DepthFrame[], spot: ItemSpot): ItemSpot {
  const up = new THREE.Vector3(...spot.up).normalize();
  const c = new THREE.Vector3(...spot.centre);
  const e1 = new THREE.Vector3(1, 0, 0).addScaledVector(up, -up.x).normalize();
  const e2 = new THREE.Vector3().crossVectors(up, e1);
  const r = spot.radius;
  const pts: number[] = [];
  const p = new THREE.Vector3();
  for (const f of frames) {
    const { width: w, height: h, distance, capturePose: pose } = f;
    if (!distance || !pose) continue;
    const { tanX, tanY } = getFovTanXY(w, h, pose.fovLongDeg);
    const q = new THREE.Quaternion(...pose.quaternion).normalize();
    const cam = new THREE.Vector3(...pose.position);
    for (let y = 3; y < h; y += 6)
      for (let x = 3; x < w; x += 6) {
        const z = distance[y * w + x];
        if (!(z < NOTHING / 2)) continue;
        p.set(((x / (w - 1)) * 2 - 1) * tanX * z, (1 - (y / (h - 1)) * 2) * tanY * z, -z).applyQuaternion(q).add(cam);
        const tall = p.dot(up) - spot.floor;
        if (Math.abs(tall) > r * 0.15) continue;
        p.sub(c);
        const a = p.dot(e1) / r;
        const b = p.dot(e2) / r;
        if (a * a + b * b < 2.2) pts.push(a, b, tall / r);
      }
  }
  const n = pts.length / 3;
  if (n < 400) return spot;
  // Plane tall = g0*a + g1*b + g2, counting points less the further off they lie, so the item's own foot has no say
  let g = [0, 0, 0];
  for (let it = 0; it < 25; it++) {
    const wide = Math.max(0.012, 0.08 * 0.8 ** it);
    const m = new Float64Array(9);
    const v = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const row = [pts[i * 3], pts[i * 3 + 1], 1];
      const e = pts[i * 3 + 2] - g[0] * row[0] - g[1] * row[1] - g[2];
      const k = 1 / (1 + (e / wide) ** 2) ** 2;
      for (let u = 0; u < 3; u++) {
        v[u] += k * row[u] * pts[i * 3 + 2];
        for (let o = 0; o < 3; o++) m[u * 3 + o] += k * row[u] * row[o];
      }
    }
    const M = new THREE.Matrix3().fromArray(Array.from(m));
    if (Math.abs(M.determinant()) < 1e-9) return spot;
    g = new THREE.Vector3(v[0], v[1], v[2]).applyMatrix3(M.invert()).toArray();
  }
  if (Math.hypot(g[0], g[1]) > 0.12 || Math.abs(g[2]) > 0.12) return spot;
  const better = up.clone().addScaledVector(e1, -g[0]).addScaledVector(e2, -g[1]).normalize();
  // A point of the new plane, straight below the item's centre
  const foot = c.clone().addScaledVector(up, spot.floor + g[2] * r - c.dot(up));
  return { ...spot, up: better.toArray() as [number, number, number], floor: foot.dot(better) };
}

/** Blank everything that is not the item: floor, background, anything past its edge */
export function keepItemOnly(frame: DepthFrame, spot: ItemSpot): DepthFrame {
  const { width: w, height: h, distance, capturePose: pose } = frame;
  if (!distance || !pose) return frame;
  const { tanX, tanY } = getFovTanXY(w, h, pose.fovLongDeg);
  const q = new THREE.Quaternion(...pose.quaternion).normalize();
  const cam = new THREE.Vector3(...pose.position);
  const c = new THREE.Vector3(...spot.centre);
  const up = new THREE.Vector3(...spot.up);
  const p = new THREE.Vector3();
  const lift = spot.radius * 0.025;
  const reach = (spot.radius * 1.12) ** 2;
  const out = distance.slice();
  const hw = (w + 1) >> 1;
  const clearTo = new Float32Array(hw * ((h + 1) >> 1));
  for (let y = 0; y < h; y++) {
    const v = 1 - (y / Math.max(1, h - 1)) * 2;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const z = distance[i];
      if (!(z < NOTHING / 2)) continue;
      const u = (x / Math.max(1, w - 1)) * 2 - 1;
      p.set(u * tanX * z, v * tanY * z, -z).applyQuaternion(q).add(cam);
      const tall = p.dot(up) - spot.floor;
      p.sub(c);
      const along = p.dot(up);
      if (tall < lift || p.lengthSq() - along * along > reach) {
        out[i] = NOTHING;
        // Kept at half size to spare the phone's memory, holding on to the nearest reading
        const j = (y >> 1) * hw + (x >> 1);
        if (!clearTo[j] || z < clearTo[j]) clearTo[j] = z;
      }
    }
  }
  return { ...frame, distance: out, clearTo };
}

interface Points {
  xyz: Float32Array;
  rgb: Float32Array;
  /** Paint (see paintOnly), as filmed and blurred */
  sharp: Float32Array;
  soft: Float32Array;
  n: number;
}

/** The item's surface points with colours, at most `most`, spread evenly over the frames */
function itemPoints(frames: DepthFrame[], paints: Map<DepthFrame, { sharp: Float32Array; soft: Float32Array }>, most: number): Points {
  const per = Math.max(1, Math.floor(most / frames.length));
  const xyz: number[] = [];
  const rgb: number[] = [];
  const sharp: number[] = [];
  const soft: number[] = [];
  const p = new THREE.Vector3();
  for (const f of frames) {
    const { width: w, height: h, distance, capturePose: pose } = f;
    if (!distance || !pose) continue;
    const { tanX, tanY } = getFovTanXY(w, h, pose.fovLongDeg);
    const q = new THREE.Quaternion(...pose.quaternion).normalize();
    const cam = new THREE.Vector3(...pose.position);
    const usable: number[] = [];
    for (let i = 0; i < distance.length; i++) if (distance[i] < NOTHING / 2) usable.push(i);
    if (!usable.length) continue;
    const step = Math.max(1, usable.length / per);
    for (let k = 0; k < usable.length; k += step) {
      const i = usable[k | 0];
      const x = i % w;
      const y = (i / w) | 0;
      const z = distance[i];
      // Points on a steep edge are the least sure; skip them
      if (x > 0 && x < w - 1 && Math.abs(distance[i + 1] - distance[i - 1]) > z * 0.04) continue;
      p.set(((x / (w - 1)) * 2 - 1) * tanX * z, (1 - (y / (h - 1)) * 2) * tanY * z, -z).applyQuaternion(q).add(cam);
      xyz.push(p.x, p.y, p.z);
      rgb.push(f.rgb[i * 3] / 255, f.rgb[i * 3 + 1] / 255, f.rgb[i * 3 + 2] / 255);
      const paint = paints.get(f)!;
      for (let e = 0; e < 3; e++) {
        sharp.push(paint.sharp[i * 3 + e]);
        soft.push(paint.soft[i * 3 + e]);
      }
    }
  }
  return { xyz: Float32Array.from(xyz), rgb: Float32Array.from(rgb), sharp: Float32Array.from(sharp), soft: Float32Array.from(soft), n: xyz.length / 3 };
}

/** Nearest points by buckets of space */
class Buckets {
  private map = new Map<number, number[]>();
  constructor(private xyz: Float32Array, private cell: number) {
    for (let i = 0; i < xyz.length / 3; i++) {
      const k = this.key(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]);
      const b = this.map.get(k);
      if (b) b.push(i);
      else this.map.set(k, [i]);
    }
  }
  private key(x: number, y: number, z: number): number {
    const c = this.cell;
    return (Math.floor(x / c) + 512) * 1048576 + (Math.floor(y / c) + 512) * 1024 + (Math.floor(z / c) + 512);
  }
  /** Index of the nearest point within `reach` cells, judged by place and colour; -1 when none. Distance² in `out` */
  near(x: number, y: number, z: number, col: number[] | null, rgb: Float32Array | null, tint: number, out: { d: number }): number {
    const c = this.cell;
    const gx = Math.floor(x / c), gy = Math.floor(y / c), gz = Math.floor(z / c);
    let best = -1;
    let bd = Infinity;
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const b = this.map.get((gx + dx + 512) * 1048576 + (gy + dy + 512) * 1024 + (gz + dz + 512));
          if (!b) continue;
          for (const i of b) {
            const ax = this.xyz[i * 3] - x, ay = this.xyz[i * 3 + 1] - y, az = this.xyz[i * 3 + 2] - z;
            let d = ax * ax + ay * ay + az * az;
            if (col && rgb) {
              const r = rgb[i * 3] - col[0], g = rgb[i * 3 + 1] - col[1], bb = rgb[i * 3 + 2] - col[2];
              d += tint * (r * r + g * g + bb * bb);
            }
            if (d < bd) {
              bd = d;
              best = i;
            }
          }
        }
    out.d = bd;
    return best;
  }
}

interface Witness {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  q: THREE.Quaternion;
  cam: THREE.Vector3;
  distance: Float32Array;
  rgb: ArrayLike<number>;
}

function witnesses(frames: DepthFrame[], picture: (f: DepthFrame) => ArrayLike<number>, most: number): Witness[] {
  const step = Math.max(1, frames.length / most);
  const out: Witness[] = [];
  for (let k = 0; k < frames.length; k += step) {
    const f = frames[k | 0];
    if (!f.distance || !f.capturePose) continue;
    const { tanX, tanY } = getFovTanXY(f.width, f.height, f.capturePose.fovLongDeg);
    out.push({
      w: f.width,
      h: f.height,
      tanX,
      tanY,
      q: new THREE.Quaternion(...f.capturePose.quaternion).normalize().invert(),
      cam: new THREE.Vector3(...f.capturePose.position),
      distance: f.distance,
      rgb: picture(f),
    });
  }
  return out;
}

/**
 * Do one scan's cameras agree that the other scan's points are where they are said to be?
 * A point a camera looked straight through is a lie; the ones it sees must show the same pattern. Nearest-point distance
 * alone cannot tell a jug from the same jug back to front; this can.
 */
function askCameras(
  cams: Witness[],
  xyz: Float32Array,
  rgb: Float32Array,
  move: (p: THREE.Vector3) => THREE.Vector3,
  tol: number,
  step: number
): { through: number; tint: number; seen: number } {
  let through = 0;
  let seen = 0;
  let asked = 0;
  let match = 0;
  const p = new THREE.Vector3();
  const c = new THREE.Vector3();
  const n = Math.ceil(xyz.length / 3 / step);
  const at3 = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const j = i * step * 3;
    p.set(xyz[j], xyz[j + 1], xyz[j + 2]);
    move(p);
    at3[i * 3] = p.x;
    at3[i * 3 + 1] = p.y;
    at3[i * 3 + 2] = p.z;
  }
  const ma = [0, 0, 0];
  const mb = [0, 0, 0];
  const mine = new Float32Array(n * 3);
  const theirs = new Float32Array(n * 3);
  for (const W of cams) {
    let k = 0;
    for (let i = 0; i < n; i++) {
      c.set(at3[i * 3], at3[i * 3 + 1], at3[i * 3 + 2]).sub(W.cam).applyQuaternion(W.q);
      const z = -c.z;
      if (z <= 0) continue;
      const fx = ((c.x / (z * W.tanX) + 1) / 2) * (W.w - 1);
      const fy = ((1 - c.y / (z * W.tanY)) / 2) * (W.h - 1);
      const x = Math.floor(fx);
      const y = Math.floor(fy);
      if (x < 1 || y < 1 || x >= W.w - 2 || y >= W.h - 2) continue;
      const at = y * W.w + x;
      // The nearest reading round about, so a point just inside an outline is not called a lie
      let near = Infinity;
      for (let dy = -1; dy <= 2; dy++) for (let dx = -1; dx <= 2; dx++) near = Math.min(near, W.distance[at + dy * W.w + dx]);
      if (!(near < NOTHING / 2)) continue;
      asked++;
      const past = near - z;
      if (past > tol) through += Math.min(1, past / (tol * 3));
      else if (past > -tol) {
        const u = fx - x;
        const v = fy - y;
        for (let e = 0; e < 3; e++) {
          mine[k * 3 + e] = rgb[i * step * 3 + e];
          theirs[k * 3 + e] =
            ((W.rgb[at * 3 + e] * (1 - u) + W.rgb[at * 3 + 3 + e] * u) * (1 - v) +
              (W.rgb[(at + W.w) * 3 + e] * (1 - u) + W.rgb[(at + W.w) * 3 + 3 + e] * u) * v);
        }
        k++;
      }
    }
    if (k < 20) continue;
    // Likeness of the pattern in this view, each picture about its own average, so lighting does not count
    for (let e = 0; e < 3; e++) ma[e] = mb[e] = 0;
    for (let i = 0; i < k; i++) for (let e = 0; e < 3; e++) {
      ma[e] += mine[i * 3 + e] / k;
      mb[e] += theirs[i * 3 + e] / k;
    }
    let ab = 0;
    let aa = 0;
    let bb = 0;
    for (let i = 0; i < k; i++) for (let e = 0; e < 3; e++) {
      const x = mine[i * 3 + e] - ma[e];
      const y = theirs[i * 3 + e] - mb[e];
      ab += x * y;
      aa += x * x;
      bb += y * y;
    }
    // The small floor keeps the grain of a plain surface from counting as a pattern
    const floor = k * 3 * 0.0008;
    match += (k * ab) / Math.sqrt((aa + floor) * (bb + floor));
    seen += k;
  }
  if (!asked || seen < 40) return { through: 1, tint: 1, seen: 0 };
  return { through: through / asked, tint: 1 - match / seen, seen: seen / asked };
}

/**
 * A picture with the lighting taken out: two channels of hue and one of light against its own surroundings, counting
 * only the item. A box face that was the bright top in one scan is a dark side in the other; its colour and its
 * lettering are the same in both.
 */
function paintOnly(f: DepthFrame, item: Float32Array): { sharp: Float32Array; soft: Float32Array } {
  const { width: w, height: h, rgb } = f;
  const paint = new Float32Array(w * h * 3);
  const mask = new Float32Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    if (!(item[i] < NOTHING / 2)) continue;
    const r = rgb[i * 3] + 6;
    const g = rgb[i * 3 + 1] + 6;
    const b = rgb[i * 3 + 2] + 6;
    const sum = r + g + b;
    paint[i * 3] = (r / sum - 1 / 3) * 2;
    paint[i * 3 + 1] = (b / sum - 1 / 3) * 2;
    paint[i * 3 + 2] = Math.log(sum / 400) * 0.4;
    mask[i * 3] = mask[i * 3 + 1] = mask[i * 3 + 2] = 1;
  }
  /** Average over the item's own pixels nearby */
  const blur = (v: Float32Array, radius: number): Float32Array => {
    const top = boxBlurRgb(v, w, h, radius);
    const under = boxBlurRgb(mask, w, h, radius);
    for (let i = 0; i < top.length; i++) top[i] /= Math.max(0.02, under[i]);
    return top;
  };
  const wide = blur(paint, Math.round(w / 18));
  for (let i = 0; i < w * h; i++) if (mask[i * 3]) paint[i * 3 + 2] -= wide[i * 3 + 2];
  return { sharp: blur(paint, 1), soft: blur(paint, Math.max(2, Math.round(w / 60))) };
}

/** Evenly spread turns: every way to point the item, at every spin about it */
function turns(dirs: number, spins: number): THREE.Quaternion[] {
  const out: THREE.Quaternion[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  const from = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < dirs; i++) {
    const y = 1 - (2 * (i + 0.5)) / dirs;
    const r = Math.sqrt(1 - y * y);
    const d = new THREE.Vector3(Math.cos(golden * i) * r, y, Math.sin(golden * i) * r);
    const point = new THREE.Quaternion().setFromUnitVectors(from, d);
    for (let s = 0; s < spins; s++) out.push(point.clone().multiply(new THREE.Quaternion().setFromAxisAngle(from, (s / spins) * Math.PI * 2)));
  }
  return out;
}

interface Grid {
  find: Buckets;
  xyz: Float32Array;
  rgb: Float32Array;
}

interface Fit {
  q: THREE.Quaternion;
  s: number;
  t: THREE.Vector3;
  gap: number;
  overlap: number;
  score: number;
}

interface Trial extends Fit {
  through: number;
  tint: number;
}

/** The item's own three directions (long, middle, short), from how its points spread */
function ownAxes(xyz: Float32Array): THREE.Vector3[] {
  const n = xyz.length / 3;
  const m = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) m[k] += xyz[i * 3 + k] / n;
  const c = new Float64Array(9);
  for (let i = 0; i < n; i++)
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) c[u * 3 + v] += ((xyz[i * 3 + u] - m[u]) * (xyz[i * 3 + v] - m[v])) / n;
  const top = (skip: THREE.Vector3 | null): THREE.Vector3 => {
    let e = new THREE.Vector3(0.6, 0.5, 0.62);
    for (let it = 0; it < 80; it++) {
      if (skip) e.addScaledVector(skip, -e.dot(skip));
      e = new THREE.Vector3(
        c[0] * e.x + c[1] * e.y + c[2] * e.z,
        c[3] * e.x + c[4] * e.y + c[5] * e.z,
        c[6] * e.x + c[7] * e.y + c[8] * e.z
      ).normalize();
    }
    return e;
  };
  const first = top(null);
  const second = top(first);
  return [first, second, new THREE.Vector3().crossVectors(first, second).normalize()];
}

/** Best turn, scale and shift for matched points (Horn / Umeyama) */
function bestSimilarity(a: number[], b: number[], scaleToo: boolean): { q: THREE.Quaternion; s: number; t: THREE.Vector3 } {
  const n = a.length / 3;
  const ca = [0, 0, 0];
  const cb = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    ca[k] += a[i * 3 + k] / n;
    cb[k] += b[i * 3 + k] / n;
  }
  const m = new Float64Array(9);
  let va = 0;
  let vb = 0;
  for (let i = 0; i < n; i++) {
    const p = [a[i * 3] - ca[0], a[i * 3 + 1] - ca[1], a[i * 3 + 2] - ca[2]];
    const r = [b[i * 3] - cb[0], b[i * 3 + 1] - cb[1], b[i * 3 + 2] - cb[2]];
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) m[u * 3 + v] += p[u] * r[v];
    va += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    vb += r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
  }
  // Horn's quaternion method: largest eigenvector of the 4x4 matrix, by power steps
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = m;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const shift = Math.abs(xx) + Math.abs(yy) + Math.abs(zz) + Math.abs(xy) + Math.abs(xz) + Math.abs(yx) + Math.abs(yz) + Math.abs(zx) + Math.abs(zy) + 1e-9;
  let e = [1, 0.1, 0.1, 0.1];
  for (let it = 0; it < 60; it++) {
    const f = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) f[r] += (N[r][c] + (r === c ? shift : 0)) * e[c];
    const l = Math.hypot(...f) || 1;
    e = f.map((v) => v / l);
  }
  const q = new THREE.Quaternion(e[1], e[2], e[3], e[0]).normalize();
  const s = scaleToo ? Math.sqrt(vb / Math.max(1e-12, va)) : 1;
  const t = new THREE.Vector3(...cb).sub(new THREE.Vector3(...ca).applyQuaternion(q).multiplyScalar(s));
  return { q, s, t };
}

/**
 * Work out how the second scan sits on the first.
 * Null when no way of setting the item down fits well (a different item, or scans with nothing in common).
 */
export function findJoin(framesA: DepthFrame[], spotA: ItemSpot, framesB: DepthFrame[], spotB: ItemSpot): JoinFit | null {
  let since = Date.now();
  const lap = (what: string): void => {
    (globalThis as any).__joinTrials?.lap?.(what, Date.now() - since);
    since = Date.now();
  };
  const floorA = settleFloor(framesA, spotA);
  const floorB = settleFloor(framesB, spotB);
  const onlyA = framesA.map((f) => keepItemOnly(f, floorA));
  const onlyB = framesB.map((f) => keepItemOnly(f, floorB));
  (globalThis as any).__joinTrials?.points?.(floorA, floorB);
  // Printed detail only matches once two scans are almost lined up; blurred pictures lead the way there
  const paints = new Map<DepthFrame, { sharp: Float32Array; soft: Float32Array }>();
  framesA.forEach((f, i) => paints.set(f, paintOnly(f, onlyA[i].distance!)));
  framesB.forEach((f, i) => paints.set(f, paintOnly(f, onlyB[i].distance!)));
  onlyA.forEach((f, i) => paints.set(f, paints.get(framesA[i])!));
  onlyB.forEach((f, i) => paints.set(f, paints.get(framesB[i])!));
  const A = itemPoints(onlyA, paints, 6000);
  const B = itemPoints(onlyB, paints, 3000);
  lap('paint and points');
  if (A.n < 300 || B.n < 300) return null;
  // Everything in units of the first item's size, centred on it
  const size = spotA.radius;
  const centreOf = (P: { xyz: Float32Array; n: number }): THREE.Vector3 => {
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < 3; k++) {
      const v = new Float32Array(P.n);
      for (let i = 0; i < P.n; i++) v[i] = P.xyz[i * 3 + k];
      v.sort();
      lo[k] = v[Math.floor(P.n * 0.02)];
      hi[k] = v[Math.floor(P.n * 0.98)];
    }
    return new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  };
  const cA = centreOf(A);
  const cB = centreOf(B);
  const a = new Float32Array(A.n * 3);
  for (let i = 0; i < A.n; i++) for (let k = 0; k < 3; k++) a[i * 3 + k] = (A.xyz[i * 3 + k] - cA.getComponent(k)) / size;
  const b = new Float32Array(B.n * 3);
  const sB = spotB.radius;
  for (let i = 0; i < B.n; i++) for (let k = 0; k < 3; k++) b[i * 3 + k] = (B.xyz[i * 3 + k] - cB.getComponent(k)) / sB;

  const TINT = 0.08; // how much a colour difference counts against a match, in item sizes squared
  const out = { d: 0 };
  /** Trimmed fit of the B points listed under a candidate, finding partners in the bucket grid */
  const judge = (grid: Grid, cell: number, q: THREE.Quaternion, s: number, t: THREE.Vector3, step: number, pairs?: { a: number[]; b: number[] }): { gap: number; overlap: number } => {
    const p = new THREE.Vector3();
    const ds: number[] = [];
    let near = 0;
    let n = 0;
    const limit = cell * cell;
    for (let i = 0; i < B.n; i += step) {
      n++;
      p.set(b[i * 3], b[i * 3 + 1], b[i * 3 + 2]).multiplyScalar(s).applyQuaternion(q).add(t);
      const col = [B.rgb[i * 3], B.rgb[i * 3 + 1], B.rgb[i * 3 + 2]];
      const j = grid.find.near(p.x, p.y, p.z, col, grid.rgb, TINT, out);
      if (j < 0) {
        ds.push(limit);
        continue;
      }
      const dx = grid.xyz[j * 3] - p.x, dy = grid.xyz[j * 3 + 1] - p.y, dz = grid.xyz[j * 3 + 2] - p.z;
      const geo = dx * dx + dy * dy + dz * dz;
      ds.push(Math.min(out.d, limit));
      if (geo < limit) near++;
      if (pairs && geo < limit) {
        pairs.a.push(b[i * 3] * s, b[i * 3 + 1] * s, b[i * 3 + 2] * s);
        pairs.b.push(grid.xyz[j * 3], grid.xyz[j * 3 + 1], grid.xyz[j * 3 + 2]);
      }
    }
    ds.sort((x, y) => x - y);
    // The bottom and the side it now rests on have no partner in the other scan: judge by the better part
    const keep = Math.max(1, Math.floor(ds.length * 0.6));
    let sum = 0;
    for (let i = 0; i < keep; i++) sum += ds[i];
    return { gap: Math.sqrt(sum / keep), overlap: near / Math.max(1, n) };
  };

  // --- 1. What the printing says: every matched mark proposes a turn, and the proposals most others agree with are tried first
  const pairs = matchMarks(findMarks(onlyA, size * 0.16, 90), findMarks(onlyB, sB * 0.16, 90), size * 0.15).map((m) => ({
    a: m.a.p.clone().sub(cA).divideScalar(size),
    b: m.b.p.clone().sub(cB).divideScalar(sB),
    na: m.a.n,
    nb: m.b.n,
    turn: m.a.turn.clone().multiply(m.b.turn.clone().invert()),
  }));
  const agree = (q: THREE.Quaternion, s: number, t: THREE.Vector3, reach: number): number[] => {
    const v = new THREE.Vector3();
    const got: number[] = [];
    pairs.forEach((m, i) => {
      if (v.copy(m.b).multiplyScalar(s).applyQuaternion(q).add(t).distanceTo(m.a) > reach) return;
      if (v.copy(m.nb).applyQuaternion(q).dot(m.na) > 0.7) got.push(i);
    });
    return got;
  };
  const said: (Fit & { votes: number })[] = [];
  for (const m of pairs) {
    let q = m.turn;
    let s = 1;
    let t = m.a.clone().sub(m.b.clone().applyQuaternion(q));
    let got = agree(q, s, t, 0.25);
    for (const reach of [0.18, 0.1, 0.07]) {
      if (got.length < 4) break;
      const g = bestSimilarity(got.flatMap((i) => pairs[i].b.toArray()), got.flatMap((i) => pairs[i].a.toArray()), true);
      if (g.s < 0.6 || g.s > 1.6) break;
      ({ q, s, t } = g);
      got = agree(q, s, t, reach);
    }
    if (got.length < 6 || said.some((o) => o.votes >= got.length && o.q.angleTo(q) < 0.15)) continue;
    said.push({ q, s, t, gap: 1, overlap: 0, score: 1, votes: got.length });
  }
  said.sort((x, y) => y.votes - x.votes);
  lap('marks');
  // With this much agreement the shape search is only there to be sure
  const printed = said.length > 0 && said[0].votes >= 60;

  // --- 2. Rough search over every way the item could have been set down
  const few = new Float32Array(Math.floor(A.n / 4) * 3);
  const fewRgb = new Float32Array(few.length);
  for (let i = 0; i < few.length / 3; i++) for (let k = 0; k < 3; k++) {
    few[i * 3 + k] = a[i * 12 + k];
    fewRgb[i * 3 + k] = A.rgb[i * 12 + k];
  }
  const coarse: Grid = { find: new Buckets(few, 0.35), xyz: few, rgb: fewRgb };
  const rough: Fit[] = [];
  for (const q of printed ? turns(50, 12) : turns(80, 18)) {
    const g = judge(coarse, 0.35, q, 1, new THREE.Vector3(), 6);
    rough.push({ q, s: 1, t: new THREE.Vector3(), gap: g.gap, overlap: g.overlap, score: g.gap });
  }
  rough.sort((x, y) => x.score - y.score);
  // --- 3. Refine the most promising, keeping apart those that settle in the same place
  const picks: Fit[] = [];
  for (const r of rough) {
    if (picks.length >= (printed ? 8 : 24)) break;
    if (picks.some((p) => p.q.angleTo(r.q) < 0.26)) continue;
    picks.push(r);
  }
  const grids = new Map<number, Grid>([[0.35, coarse]]);
  const gridAt = (cell: number): Grid => {
    let g = grids.get(cell);
    if (!g) grids.set(cell, (g = { find: new Buckets(a, cell), xyz: a, rgb: A.rgb }));
    return g;
  };
  const refine = (f: Fit, cells: number[], rounds: number, step: number, scaleToo: boolean): Fit => {
    let { q, s, t } = f;
    for (const cell of cells) {
      const grid = gridAt(cell);
      for (let it = 0; it < rounds; it++) {
        const pairs = { a: [] as number[], b: [] as number[] };
        judge(grid, cell, q, s, t, step, pairs);
        if (pairs.a.length < 60) break;
        const m = bestSimilarity(pairs.a, pairs.b, scaleToo);
        // pairs.a are B's points already scaled by s, so the new scale multiplies it; keep it believable
        const ns = Math.max(0.6, Math.min(1.6, s * m.s));
        q = m.q;
        t = m.t;
        s = ns;
      }
    }
    const grid = gridAt(0.12);
    const g = judge(grid, 0.12, q, s, t, Math.max(1, Math.floor(step / 2)));
    return { q, s, t, gap: g.gap, overlap: g.overlap, score: g.gap / Math.max(0.2, g.overlap) };
  };
  const mids = picks.map((p) => refine(p, [0.35, 0.2], 6, 6, false)).sort((x, y) => x.score - y.score);
  const settled: Fit[] = [];
  for (const m of mids) if (!settled.some((o) => o.q.angleTo(m.q) < 0.12 && o.t.distanceTo(m.t) < 0.1)) settled.push(m);
  const seeAll = (globalThis as any).__joinTrials; // set by tests only
  seeAll?.marks?.(pairs.length, said.slice(0, 5));
  lap('shape search');
  // --- 4. Let the cameras of each scan judge the other's points
  const sharp = {
    a: witnesses(framesA, (f) => paints.get(f)!.sharp, 10),
    b: witnesses(framesB, (f) => paints.get(f)!.sharp, 10),
    pa: A.sharp,
    pb: B.sharp,
  };
  const blurred = {
    a: witnesses(framesA, (f) => paints.get(f)!.soft, 10),
    b: witnesses(framesB, (f) => paints.get(f)!.soft, 10),
    pa: A.soft,
    pb: B.soft,
  };
  const trial = (f: Fit, coarseness: number, look = sharp): Trial => {
    const k = (f.s * size) / sB;
    const back = f.q.clone().invert();
    const toA = (p: THREE.Vector3) => p.sub(cB).multiplyScalar(k).applyQuaternion(f.q).addScaledVector(f.t, size).add(cA);
    const toB = (p: THREE.Vector3) => p.sub(cA).addScaledVector(f.t, -size).applyQuaternion(back).multiplyScalar(1 / k).add(cB);
    const x = askCameras(look.a, B.xyz, look.pb, toA, size * 0.07, coarseness);
    const y = askCameras(look.b, A.xyz, look.pa, toB, sB * 0.07, coarseness * 2);
    const through = (x.through + y.through) / 2;
    const tint = (x.tint + y.tint) / 2;
    return { ...f, through, tint, score: through * 3 + tint, each: [x, y] } as Trial;
  };
  /** Walk the turn, size and place in ever smaller steps to where the cameras agree best */
  const polish = (f: Trial, from: number, to: number, coarseness: number, look = sharp): Trial => {
    let best = trial(f, coarseness, look);
    for (let step = from; step > to; step /= 2) {
      for (let round = 0; round < 3; round++) {
        let better = false;
        for (let axis = 0; axis < 7; axis++)
          for (const way of [step, -step]) {
            const q = best.q.clone();
            const t = best.t.clone();
            let s = best.s;
            if (axis < 3) q.premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(+(axis === 0), +(axis === 1), +(axis === 2)), way));
            else if (axis < 6) t.setComponent(axis - 3, t.getComponent(axis - 3) + way * 0.7);
            else s *= 1 + way * 0.7;
            const now = trial({ ...best, q, t, s }, coarseness, look);
            if (now.score < best.score) {
              best = now;
              better = true;
              break;
            }
          }
        if (!better) break;
      }
    }
    return best;
  };
  const tried = settled
    .slice(0, printed ? 3 : 12)
    .map((p) => polish({ ...refine(p, [0.2, 0.12], 6, 3, true), through: 1, tint: 1 }, 0.16, 0.02, 6, blurred))
    .sort((x, y) => x.score - y.score);
  for (const f of said.slice(0, 5)) tried.push(polish(trial(f, 6, blurred), 0.08, 0.02, 6, blurred));
  tried.sort((x, y) => x.score - y.score);
  // Boxes, cans and mugs look alike turned half or a quarter way round: try those of the leaders by name, since the
  // rough search may have settled on only one of them
  const axes = ownAxes(a);
  for (const f of tried.slice(0, 2))
    for (const axis of axes)
      for (const angle of [Math.PI, Math.PI / 2, -Math.PI / 2]) {
        const spin = new THREE.Quaternion().setFromAxisAngle(axis, angle);
        const q = spin.clone().multiply(f.q);
        if (tried.some((o) => o.q.angleTo(q) < 0.15)) continue;
        const t = f.t.clone().applyQuaternion(spin);
        tried.push(polish(trial({ ...f, q, t }, 6, blurred), 0.16, 0.02, 6, blurred));
      }
  tried.sort((x, y) => x.score - y.score);
  const finals = tried
    .slice(0, 4)
    .map((p) => polish(polish(p, 0.05, 0.01, 4), 0.02, 0.002, 2))
    .sort((x, y) => x.score - y.score);
  {
    // How far apart the surfaces are where the chosen fit puts them
    const f = finals[0];
    if (f) Object.assign(f, judge(gridAt(0.12), 0.12, f.q, f.s, f.t, 1));
  }
  if (seeAll) seeAll([...finals, ...tried]);
  lap('polish');
  const best = finals[0];
  if (!best) return null;
  // Well apart, or little in common: better to say no than to build a wrong item
  if (best.gap > 0.12 || best.overlap < 0.35 || best.through > 0.2 || best.tint > 0.8) return null;

  // b_units -> a_units: p' = q (s * (p - cB) / sB) + t, then world: p_w = cA + size * p'
  const scale = (best.s * size) / sB;
  const shift = cA.clone().addScaledVector(best.t, size).sub(cB.clone().applyQuaternion(best.q).multiplyScalar(scale));
  return {
    gap: best.gap,
    overlap: best.overlap,
    scale,
    turn: best.q.toArray() as [number, number, number, number],
    shift: shift.toArray(),
    spotA: floorA,
    spotB: floorB,
  };
}

/** Both scans' pictures in the first one's world, showing nothing but the item. Works on copies; the scans stay as they were */
export async function applyJoin(framesA: DepthFrame[], framesB: DepthFrame[], fit: JoinFit, breathe?: () => Promise<void>): Promise<DepthFrame[]> {
  const turn = new THREE.Quaternion(...fit.turn);
  const shift = new THREE.Vector3(...fit.shift);
  const k = fit.scale;
  const upB = new THREE.Vector3(...fit.spotB.up).applyQuaternion(turn);
  const groundA = { up: fit.spotA.up, floor: fit.spotA.floor };
  const groundB = { up: upB.toArray() as [number, number, number], floor: fit.spotB.floor * k + shift.dot(upB) };
  // One item, all sides: the builder must not cut it at a floor
  const scanItem = { ...fit.spotA, allSides: true };
  const out: DepthFrame[] = [];
  for (const f of framesA) {
    out.push({ ...keepItemOnly(f, fit.spotA), ground: groundA, scanItem, focusMask: undefined });
    await breathe?.();
  }
  for (const f of framesB) {
    const only = keepItemOnly(f, fit.spotB);
    const pose = f.capturePose!;
    const pos = new THREE.Vector3(...pose.position).applyQuaternion(turn).multiplyScalar(k).add(shift);
    const quat = turn.clone().multiply(new THREE.Quaternion(...pose.quaternion).normalize());
    out.push({
      ...only,
      distance: only.distance?.map((z) => (z < NOTHING / 2 ? z * k : z)),
      clearTo: only.clearTo?.map((z) => z * k),
      // Points tied to the second scan's own size no longer apply
      solvedPoints: undefined,
      capturePose: { ...pose, position: pos.toArray(), quaternion: quat.toArray() as [number, number, number, number] },
      ground: groundB,
      scanItem,
      focusMask: undefined,
    });
    await breathe?.();
  }
  return out;
}

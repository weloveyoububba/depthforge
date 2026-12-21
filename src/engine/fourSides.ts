import type { FocusMask } from './focusObject';
import { snapToPicture } from './sharpOutline';
import { ownBox, proportionGap, type RealSize } from './realSize';

/**
 * Photos of one item from its front, right, back and left -> where each was taken from.
 *
 * Photos a quarter turn apart share almost no surface, so there is nothing to match between them. Their
 * outlines must still agree: every ray through one photo's outline has to pass through something that all
 * the other outlines allow. Only the right camera positions make that true everywhere at once.
 */
export interface SideView {
  width: number;
  height: number;
  /** Nearness from the AI; larger = nearer */
  nearness: Float32Array;
  rgb: Uint8ClampedArray;
  mask: FocusMask;
  /** Tangent of half the angle the picture spans, along its longer side */
  tanLong: number;
  /** Where the picture's centre lies relative to the lens axis, in tangents (x right, y up) */
  centre: [number, number];
  /** How far off that centre may be (tangents, sideways and up): the photo may have been cropped. 0 = not at all */
  loose?: [number, number];
  /** Surface the item stands on, as nearness = a + b * x + c * y in pixels */
  table?: [number, number, number] | null;
  detail?: { width: number; height: number; light: Uint8Array };
  /** Which side this is, in degrees to the right of the front */
  turn: number;
}

/** Item point -> lens: rotate, then shift. The lens looks along -z; the item's "up" is +y. */
export interface SideCamera {
  rot: number[];
  shift: [number, number, number];
  /** 1 / distance = (nearness - zero) / gain, from how the AI saw the table. Null when it saw none. */
  depth: { zero: number; gain: number } | null;
}

export const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export function blur(src: Float32Array, w: number, h: number, times: number): Float32Array {
  let a = src;
  for (let k = 0; k < times; k++) {
    const b = new Float32Array(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        b[i] = (a[x > 0 ? i - 1 : i] + 2 * a[i] + a[x < w - 1 ? i + 1 : i]) / 4;
      }
    const c = new Float32Array(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        c[i] = (b[y > 0 ? i - w : i] + 2 * b[i] + b[y < h - 1 ? i + w : i]) / 4;
      }
    a = c;
  }
  return a;
}

/** Distance to the nearest zero, in pixels. */
export function reachOf(on: Uint8Array, w: number, h: number): Float32Array {
  const d = new Float32Array(w * h);
  const R = Math.SQRT2;
  for (let i = 0; i < d.length; i++) d[i] = on[i] ? 1e6 : 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x > 0) d[i] = Math.min(d[i], d[i - 1] + 1);
      if (y > 0) {
        d[i] = Math.min(d[i], d[i - w] + 1);
        if (x > 0) d[i] = Math.min(d[i], d[i - w - 1] + R);
        if (x < w - 1) d[i] = Math.min(d[i], d[i - w + 1] + R);
      }
    }
  for (let y = h - 1; y >= 0; y--)
    for (let x = w - 1; x >= 0; x--) {
      const i = y * w + x;
      if (x < w - 1) d[i] = Math.min(d[i], d[i + 1] + 1);
      if (y < h - 1) {
        d[i] = Math.min(d[i], d[i + w] + 1);
        if (x < w - 1) d[i] = Math.min(d[i], d[i + w + 1] + R);
        if (x > 0) d[i] = Math.min(d[i], d[i + w - 1] + R);
      }
    }
  return d;
}

/** A photo with everything the geometry needs precomputed. All distances in tangents, not pixels. */
export interface Outline {
  view: SideView;
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  px: number;
  on: Uint8Array;
  /** Signed distance to the outline in pixels: negative inside */
  edge: Float32Array;
  /** The same for carving, with see-through holes drawn a touch smaller: there the depth finds the exact rim */
  wall: Float32Array;
  box: [number, number, number, number];
}

/**
 * A handle you can see the table through: the AI's outline fills it in, but its depth drops to the table there.
 * Looks at several heights, because low down a hole may run into the item's own foot. Returns the outline with
 * the holes cut out.
 */
function openHoles(view: SideView, mask: Uint8Array): Uint8Array {
  const { width: w, height: h, nearness, table } = view;
  if (!table) return mask;
  const above = new Float32Array(mask.length);
  const all: number[] = [];
  for (let i = 0; i < mask.length; i++) {
    above[i] = nearness[i] - table[0] - table[1] * (i % w) - table[2] * ((i / w) | 0);
    if (mask[i] && i % 5 === 0) all.push(above[i]);
  }
  if (all.length < 50) return mask;
  const usual = all.sort((a, b) => a - b)[Math.floor(all.length * 0.7)];
  if (usual <= 0) return mask;
  const result = mask.slice();
  const least = Math.max(40, all.length * 5 * 0.0015);
  const far = Math.max(5, Math.round(Math.sqrt(all.length * 5) * 0.035));
  for (const share of [0.1, 0.18, 0.28, 0.4]) {
    const low = usual * share;
    const done = new Uint8Array(mask.length);
    for (let s = 0; s < mask.length; s++) {
      if (done[s] || !mask[s] || !result[s] || above[s] > low) continue;
      const part = [s];
      done[s] = 1;
      let enclosed = true;
      let rim = 0;
      let steep = 0;
      let sum = 0;
      for (let k = 0; k < part.length; k++) {
        const i = part[k];
        sum += above[i];
        const x = i % w;
        const y = (i / w) | 0;
        if (x < 2 || y < 2 || x > w - 3 || y > h - 3) {
          enclosed = false;
          continue;
        }
        for (const [j, dx, dy] of [[i - 1, -1, 0], [i + 1, 1, 0], [i - w, 0, -1], [i + w, 0, 1]]) {
          if (!mask[j]) enclosed = false;
          else if (above[j] <= low) {
            if (!done[j]) {
              done[j] = 1;
              part.push(j);
            }
          } else {
            rim++;
            // A little further out it has to be clearly item again
            let most = 0;
            for (let t = 2; t <= far; t++) most = Math.max(most, above[clamp(y + dy * t, 0, h - 1) * w + clamp(x + dx * t, 0, w - 1)]);
            if (most > Math.max(low * 1.5, usual * 0.3)) steep++;
          }
        }
      }
      if (!enclosed || part.length < least || steep < rim * 0.75 || sum / part.length > usual * Math.min(0.3, share)) continue;
      // The AI draws the slope a few pixels wide; the hole itself reaches about halfway up
      let ring = part;
      for (const i of part) result[i] = 0;
      for (let t = 0; t < far; t++) {
        const next: number[] = [];
        for (const i of ring)
          for (const j of [i - 1, i + 1, i - w, i + w])
            if (result[j] && above[j] < usual * 0.36) {
              result[j] = 0;
              next.push(j);
            }
        ring = next;
      }
    }
  }
  return result;
}

export function outlineOf(view: SideView): Outline {
  const { width: w, height: h } = view;
  const mask = view.mask.width === w && view.mask.height === h ? { ...view.mask, data: snapToPicture(view.rgb, w, h, openHoles(view, view.mask.data)) } : view.mask;
  let soft: Float32Array = new Float32Array(w * h);
  for (let y = 2; y < h - 2; y++)
    for (let x = 2; x < w - 2; x++) {
      const X = Math.round((x / (w - 1)) * (mask.width - 1));
      const Y = Math.round((y / (h - 1)) * (mask.height - 1));
      soft[y * w + x] = mask.data[Y * mask.width + X];
    }
  soft = blur(soft, w, h, 6);
  const on = new Uint8Array(w * h);
  const off = new Uint8Array(w * h);
  const box: [number, number, number, number] = [w, h, 0, 0];
  for (let i = 0; i < on.length; i++)
    if (soft[i] > 0.5) {
      on[i] = 1;
      const x = i % w;
      const y = (i / w) | 0;
      box[0] = Math.min(box[0], x);
      box[1] = Math.min(box[1], y);
      box[2] = Math.max(box[2], x);
      box[3] = Math.max(box[3], y);
    } else off[i] = 1;
  const inn = reachOf(on, w, h);
  const out = reachOf(off, w, h);
  const edge = new Float32Array(w * h);
  for (let i = 0; i < edge.length; i++) edge[i] = on[i] ? 0.5 - inn[i] : out[i] - 0.5;
  // Near the line itself, finer than whole pixels: otherwise every straight side comes out as tiny stairs
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (Math.abs(edge[i]) > 3) continue;
      const slope = Math.hypot(soft[i + 1] - soft[i - 1], soft[i + w] - soft[i - w]) / 2;
      if (slope < 0.02) continue;
      const fine = clamp((0.5 - soft[i]) / slope, -3, 3);
      const k = clamp(3 - Math.abs(edge[i]), 0, 1);
      edge[i] = fine * k + edge[i] * (1 - k);
    }
  const wall = blur(edge, w, h, 3);
  const holes = holesOf(on, w, h);
  if (holes) {
    const size = Math.sqrt((box[2] - box[0]) * (box[3] - box[1]));
    const toHole = reachOf(Uint8Array.from(holes, (v) => 1 - v), w, h);
    const inHole = reachOf(holes, w, h);
    const less = Math.max(0.8, size * 0.003);
    for (let i = 0; i < wall.length; i++) {
      if (holes[i]) wall[i] = inHole[i] - 0.5 - less;
      // Beside a hole, only the outer edge limits the item
      else if (on[i] && toHole[i] < -edge[i] + 2) wall[i] = -toHole[i] - less;
    }
  }
  const size = Math.max(w, h);
  return {
    view,
    w,
    h,
    tanX: w >= h ? view.tanLong : (view.tanLong * w) / h,
    tanY: w >= h ? (view.tanLong * h) / w : view.tanLong,
    px: (2 * view.tanLong) / (size - 1),
    on,
    edge: blur(edge, w, h, 3),
    wall: holes ? blur(wall, w, h, 2) : wall,
    box,
  };
}

/** Spots outside the item but enclosed by it, like under a handle. Null without any */
export function holesOf(on: Uint8Array, w: number, h: number): Uint8Array | null {
  const hole = new Uint8Array(w * h);
  const done = new Uint8Array(w * h);
  let any = false;
  for (let s = 0; s < on.length; s++) {
    if (on[s] || done[s]) continue;
    const part = [s];
    done[s] = 1;
    let edge = false;
    for (let k = 0; k < part.length; k++) {
      const i = part[k];
      const x = i % w;
      const y = (i / w) | 0;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
        edge = true;
        continue;
      }
      for (const j of [i - 1, i + 1, i - w, i + w])
        if (!on[j] && !done[j]) {
          done[j] = 1;
          part.push(j);
        }
    }
    if (edge || part.length < 60) continue;
    any = true;
    for (const i of part) hole[i] = 1;
  }
  return any ? hole : null;
}

export const rayX = (o: Outline, x: number) => o.view.centre[0] + ((x / (o.w - 1)) * 2 - 1) * o.tanX;
export const rayY = (o: Outline, y: number) => o.view.centre[1] + (1 - (y / (o.h - 1)) * 2) * o.tanY;
export const pixelX = (o: Outline, tx: number) => (((tx - o.view.centre[0]) / o.tanX + 1) / 2) * (o.w - 1);
export const pixelY = (o: Outline, ty: number) => ((1 - (ty - o.view.centre[1]) / o.tanY) / 2) * (o.h - 1);

export function sample(g: Float32Array, w: number, h: number, u: number, v: number): number {
  const a = clamp(u, 0, w - 1.001);
  const b = clamp(v, 0, h - 1.001);
  const i = (b | 0) * w + (a | 0);
  const fx = a - (a | 0);
  const fy = b - (b | 0);
  return (g[i] * (1 - fx) + g[i + 1] * fx) * (1 - fy) + (g[i + w] * (1 - fx) + g[i + w + 1] * fx) * fy;
}

/** How far outside the outline (tangents) the spot straight through the lens at (tx, ty) is; negative = inside */
export function outsideBy(o: Outline, tx: number, ty: number, line: Float32Array = o.edge): number {
  const u = pixelX(o, tx);
  const v = pixelY(o, ty);
  const past = Math.max(0, -u, u - (o.w - 1)) + Math.max(0, -v, v - (o.h - 1));
  return (sample(line, o.w, o.h, u, v) + past) * o.px;
}

const STRIDE = 6; // turn, tilt, roll, aim x, aim y, log distance

function cameraOf(p: Float64Array, k: number): { rot: number[]; shift: [number, number, number] } {
  const [turn, tilt, roll] = [p[k], p[k + 1], p[k + 2]];
  const far = Math.exp(p[k + 5]);
  const cy = Math.cos(turn), sy = Math.sin(turn), ct = Math.cos(tilt), st = Math.sin(tilt), cr = Math.cos(roll), sr = Math.sin(roll);
  // About the upright axis, then nod down, then the phone's own lean
  const a = [cy, 0, -sy];
  const b = [-st * sy, ct, -st * cy];
  const c = [ct * sy, st, ct * cy];
  return {
    rot: [
      cr * a[0] - sr * b[0], cr * a[1] - sr * b[1], cr * a[2] - sr * b[2],
      sr * a[0] + cr * b[0], sr * a[1] + cr * b[1], sr * a[2] + cr * b[2],
      c[0], c[1], c[2],
    ],
    shift: [p[k + 3] * far, p[k + 4] * far, -far],
  };
}

/** Reads the AI's nearness as real distance, using the table: a flat surface whose tilt the camera position gives */
function tableScale(o: Outline, cam: { rot: number[]; shift: [number, number, number] }, ground: number): { zero: number; gain: number } | null {
  const t = o.view.table;
  if (!t) return null;
  const [nx, ny, nz] = [cam.rot[1], cam.rot[4], cam.rot[7]];
  const below = nx * cam.shift[0] + ny * cam.shift[1] + nz * cam.shift[2] + ground;
  if (below > -0.02) return null;
  // Along the steepest direction in the picture, compare how fast the AI's numbers grow with how fast 1/distance does
  const x0 = (o.box[0] + o.box[2]) / 2;
  const y0 = o.box[3];
  const inverse = (x: number, y: number) => (nx * rayX(o, x) + ny * rayY(o, y) - nz) / below;
  const step = 100;
  const gx = (inverse(x0 + step, y0) - inverse(x0, y0)) / step;
  const gy = (inverse(x0, y0 + step) - inverse(x0, y0)) / step;
  const gain = (t[1] * gx + t[2] * gy) / Math.max(1e-12, gx * gx + gy * gy);
  if (!(gain > 1e-9)) return null;
  return { gain, zero: t[0] + t[1] * x0 + t[2] * y0 - gain * inverse(x0, y0) };
}

interface Probe {
  /** Ray directions (x, y; z = -1) */
  rim: Float64Array;
  inner: Float64Array;
  near: Float64Array;
  foot: Float64Array;
  lean: number | null;
  size: number;
  middle: [number, number];
}

function probeOf(o: Outline): Probe {
  const rimAt: number[] = [];
  const innerAt: number[] = [];
  for (let y = 1; y < o.h - 1; y++)
    for (let x = 1; x < o.w - 1; x++) {
      const i = y * o.w + x;
      if (!o.on[i]) continue;
      if (o.edge[i] > -2 && o.edge[i] <= -0.9) rimAt.push(i);
      else if (o.edge[i] < -5) innerAt.push(i);
    }
  const pick = (from: number[], n: number): number[] => {
    const out: number[] = [];
    const step = Math.max(1, from.length / n);
    for (let k = 0; k < from.length; k += step) out.push(from[Math.floor(k)]);
    return out;
  };
  // The outline's far ends say the most, and would be rare in an even pick
  const rim = pick(rimAt, 130);
  for (const i of rimAt) {
    const x = i % o.w;
    const y = (i / o.w) | 0;
    if ((x < o.box[0] + 3 || x > o.box[2] - 3 || y < o.box[1] + 3 || y > o.box[3] - 3) && i % 3 === 0) rim.push(i);
  }
  const inner = pick(innerAt, 90);
  const foot: number[] = [];
  for (let y = o.box[3] - 1; y > 0 && foot.length < 3; y--) {
    const row = rimAt.filter((i) => ((i / o.w) | 0) === y).sort((a, b) => a - b);
    if (row.length > 0) foot.push(row[row.length >> 1], row[0], row[row.length - 1]);
  }
  const rays = (at: number[]) => Float64Array.from(at.flatMap((i) => [rayX(o, i % o.w), rayY(o, (i / o.w) | 0)]));
  let lean: number | null = null;
  const t = o.view.table;
  if (t && Math.hypot(t[1], t[2]) > 0) lean = clamp(Math.atan2(-t[1], -t[2] * -1), -0.5, 0.5);
  return {
    rim: rays(rim),
    inner: rays(inner),
    foot: rays(foot),
    near: Float64Array.from(inner.map((i) => o.view.nearness[i])),
    lean,
    size: (Math.max(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px) / 2,
    middle: [rayX(o, (o.box[0] + o.box[2]) / 2), rayY(o, (o.box[1] + o.box[3]) / 2)],
  };
}

/** Finds where every photo was taken from. `misfit` is the average disagreement as a share of the item's size. */
export function solveSides(outlines: Outline[], size?: RealSize): { cameras: SideCamera[]; misfit: number; cost: number; ground: number; other: { cameras: SideCamera[]; ground: number }[] } {
  const n = outlines.length;
  const probes = outlines.map(probeOf);
  const count = n * STRIDE + 1;
  const G = n * STRIDE;
  let measuredCount = 0;
  /** When set, the average look-down angle to hold on to */
  let aim: number | null = null;

  const residuals = (p: Float64Array, out: number[], split?: number[]): void => {
    out.length = 0;
    const cams = outlines.map((_, i) => cameraOf(p, i * STRIDE));
    const steps = 30;
    for (let i = 0; i < n; i++) {
      const { rot: R, shift: S } = cams[i];
      const far = -S[2];
      const { size } = probes[i];
      const radius = size * far * 1.9;
      const others: { o: Outline; r: number[]; s: number[]; size: number }[] = [];
      // From lens i straight to lens j
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const { rot: Q, shift: T } = cams[j];
        const r: number[] = [];
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) r.push(Q[a * 3] * R[b * 3] + Q[a * 3 + 1] * R[b * 3 + 1] + Q[a * 3 + 2] * R[b * 3 + 2]);
        const s = [0, 1, 2].map((a) => T[a] - r[a * 3] * S[0] - r[a * 3 + 1] * S[1] - r[a * 3 + 2] * S[2]);
        others.push({ o: outlines[j], r, s, size: probes[j].size });
      }
      const worst = (x: number, y: number, z: number): number => {
        let most = -9;
        for (const { o, r, s, size: own } of others) {
          const c = -(r[6] * x + r[7] * y + r[8] * z + s[2]);
          if (c < 0.02) return 9;
          const e = outsideBy(o, (r[0] * x + r[1] * y + r[2] * z + s[0]) / c, (r[3] * x + r[4] * y + r[5] * z + s[1]) / c) / own;
          if (e > most) most = e;
        }
        return most;
      };
      const before = out.length;
      for (const rays of [probes[i].rim, probes[i].inner])
        for (let k = 0; k < rays.length; k += 2) {
          if (rays === probes[i].inner && k % 6) continue;
          const [x, y] = [rays[k], rays[k + 1]];
          let best = 9;
          let at = 0;
          for (let q = 0; q <= steps; q++) {
            const z = far + radius * (q / (steps / 2) - 1);
            const e = worst(x * z, y * z, -z);
            if (e < best) {
              best = e;
              at = z;
            }
            if (best < -0.02) break;
          }
          if (best > 0) {
            let d = radius / steps;
            for (let q = 0; q < 7; q++) {
              for (const z of [at - d, at + d]) {
                const e = worst(x * z, y * z, -z);
                if (e < best) {
                  best = e;
                  at = z;
                }
              }
              d *= 0.55;
            }
          }
          out.push(Math.max(0, best));
        }
      // The lowest spots in the picture are where it touches the table
      const below = R[1] * S[0] + R[4] * S[1] + R[7] * S[2] + p[G];
      for (let k = 0; k < probes[i].foot.length; k += 2) {
        const [x, y] = [probes[i].foot[k], probes[i].foot[k + 1]];
        const z = clamp(below / Math.min(-1e-3, R[1] * x + R[4] * y - R[7]), far - radius * 1.5, far + radius * 1.5);
        out.push(0.5 * clamp(worst(x * z, y * z, -z), 0, 1));
      }
      split?.push(out.slice(before).reduce((a, b) => a + b, 0) / Math.max(1, out.length - before));
      // What the AI measured has to lie inside the other outlines too
      const scale = tableScale(outlines[i], cams[i], p[G]);
      const { inner, near } = probes[i];
      for (let k = 0; k < near.length; k++) {
        if (!scale) {
          out.push(0.1);
          continue;
        }
        const z = clamp(scale.gain / Math.max(1e-9, near[k] - scale.zero), far - radius * 1.5, far + radius * 1.5);
        const e = Math.max(0, worst(inner[k * 2] * z, inner[k * 2 + 1] * z, -z) - 0.02);
        out.push(0.06 * Math.min(1, e));
      }
    }
    // What is known beforehand, held loosely
    measuredCount = out.length;
    const w = Math.sqrt(out.length / n) * 0.012;
    // ...and people hold the phone much the same way each time
    let same = 0;
    for (let i = 0; i < n; i++) same += p[i * STRIDE + 1] / n;
    for (let i = 0; i < n; i++) {
      const k = i * STRIDE;
      out.push(((p[k] - (outlines[i].view.turn * Math.PI) / 180) / 0.2) * w * (i ? 1 : 50));
      out.push(aim === null ? ((p[k + 1] - 0.5) / 0.5) * w : ((same - aim) / 0.01) * w, ((p[k + 1] - same) / 0.07) * w);
      out.push(((p[k + 2] - (probes[i].lean ?? 0)) / (probes[i].lean === null ? 0.12 : 0.06)) * w);
      out.push((p[k + 5] / 0.15) * w * (i ? 1 : 50));
      // The spot being aimed at is the item itself
      out.push(Math.max(0, Math.hypot(p[k + 3] - probes[i].middle[0], p[k + 4] - probes[i].middle[1]) - probes[i].size) * 4 * w);
    }
  };
  // A badly outlined corner may disagree without dragging everything along
  const worth = (r: number[]) => r.reduce((s, v, i) => s + (i < measuredCount ? (v * v) / (1 + v * v * 40) : v * v), 0);

  const improve = (start: Float64Array, rounds: number): { p: Float64Array; cost: number } => {
    let p: Float64Array = start.slice();
    const r: number[] = [];
    const r2: number[] = [];
    residuals(p, r);
    let cost = worth(r);
    let damp = 1e-3;
    for (let it = 0; it < rounds; it++) {
      const J: Float64Array[] = [];
      for (let a = 0; a < count; a++) {
        const q = p.slice();
        const h = 2e-3;
        q[a] += h;
        residuals(q, r2);
        J.push(Float64Array.from(r2, (v, i) => (v - r[i]) / h));
      }
      const A = new Float64Array(count * count);
      const g = new Float64Array(count);
      for (let i = 0; i < r.length; i++) {
        const wt = i < measuredCount ? 1 / (1 + r[i] * r[i] * 40) ** 2 : 1;
        for (let a = 0; a < count; a++) {
          const ja = J[a][i] * wt;
          if (ja === 0) continue;
          g[a] += ja * r[i];
          for (let b = a; b < count; b++) A[a * count + b] += ja * J[b][i];
        }
      }
      let better = false;
      for (let tries = 0; tries < 6 && !better; tries++) {
        const step = solveLinear(A, g, count, damp);
        const q = p.map((v, a) => v - clamp(step[a], -0.25, 0.25)) as Float64Array;
        residuals(q, r2);
        const c = worth(r2);
        if (c < cost) {
          better = true;
          const gainShare = (cost - c) / cost;
          p = q;
          cost = c;
          r.splice(0, r.length, ...r2);
          damp = Math.max(1e-7, damp * 0.3);
          if (gainShare < 1e-3) return { p, cost };
        } else damp *= 6;
      }
      if (!better) break;
    }
    return { p, cost };
  };

  // How far the phone looked down barely changes whether the outlines fit, yet it decides how tall the item
  // is. Colors settle it: with the right angle, every photo paints the same color on the same spot.
  const colors = outlines.map(hues);
  const begin = new Float64Array(count);
  for (let i = 0; i < n; i++) {
    const k = i * STRIDE;
    begin[k] = (outlines[i].view.turn * Math.PI) / 180;
    begin[k + 1] = 0.5;
    begin[k + 2] = probes[i].lean ?? 0;
    begin[k + 3] = probes[i].middle[0];
    begin[k + 4] = probes[i].middle[1];
  }
  begin[G] = -probes[0].size * 0.8;
  const trial = (start: Float64Array, angle: number, rounds: number) => {
    aim = angle;
    const s = improve(start, rounds);
    const cams = outlines.map((_, i) => cameraOf(s.p, i * STRIDE));
    return { ...s, angle, ...roughLook(outlines, cams, colors, probes[0].size, s.p[G], size) };
  };
  const centre = trial(begin, 0.5, 12);
  const trials = [centre];
  for (const step of [-0.12, 0.12]) {
    let from = centre;
    for (let k = 1; k <= (step < 0 ? 3 : 4); k++) {
      from = trial(from.p, 0.5 + step * k, 5);
      trials.push(from);
    }
  }
  trials.sort((a, b) => a.angle - b.angle);
  const least = Math.min(...trials.map((t) => t.cost));
  const worth_ = trials.map((t) => t.clash + 0.12 * t.gap + 0.05 * (t.cost - least) + 0.002 * ((t.angle - 0.5) / 0.3) ** 2);
  let at = worth_.indexOf(Math.min(...worth_));
  let angle = trials[at].angle;
  if (at > 0 && at < trials.length - 1) {
    const [a, b, c] = [worth_[at - 1], worth_[at], worth_[at + 1]];
    angle += 0.06 * clamp((a - c) / Math.max(1e-9, a - 2 * b + c), -1, 1);
  }
  const found = trial(trials[at].p, angle, 25);
  const p = found.p;
  const parts: number[] = [];
  residuals(p, [], parts);
  return {
    cameras: outlines.map((o, i) => {
      const c = cameraOf(p, i * STRIDE);
      return { ...c, depth: tableScale(o, c, p[G]) };
    }),
    misfit: parts.reduce((a, b) => a + b, 0) / n,
    cost: found.cost,
    ground: p[G],
    // The same item seen from lower or higher up, in case something better than colors can tell which is right
    other: trials.map((t) => ({ cameras: outlines.map((_, i) => ({ ...cameraOf(t.p, i * STRIDE), depth: null })), ground: t.p[G] })),
  };
}

/** Color without brightness at every pixel, slightly softened: light changes from side to side, paint doesn't */
function hues(o: Outline): [Float32Array, Float32Array] {
  const { rgb } = o.view;
  const a = new Float32Array(o.w * o.h);
  const b = new Float32Array(o.w * o.h);
  for (let i = 0; i < a.length; i++) {
    const sum = rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2] + 60;
    a[i] = (rgb[i * 3] - rgb[i * 3 + 1]) / sum;
    b[i] = (rgb[i * 3 + 1] - rgb[i * 3 + 2]) / sum;
  }
  return [blur(a, o.w, o.h, 4), blur(b, o.w, o.h, 4)];
}

/** How much the photos disagree about the item's colors when taken from these places */
export function colorClash(outlines: Outline[], cams: SideCamera[], ground: number, real?: RealSize): { clash: number; gap: number } {
  const size = Math.max(...outlines.map((o, k) => (Math.max(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px * -cams[k].shift[2]) / 2));
  return roughLook(outlines, cams, outlines.map(hues), size, ground, real);
}

/** Builds a rough solid from the outlines: how much do the photos disagree about its colors, and is it the right shape? */
function roughLook(
  outlines: Outline[],
  cams: { rot: number[]; shift: [number, number, number] }[],
  colors: [Float32Array, Float32Array][],
  size: number,
  ground: number,
  real?: RealSize
): { clash: number; gap: number } {
  const M = 56;
  const n = outlines.length;
  const reach = size * 1.9;
  const cell = (2 * reach) / M;
  const solid = new Float32Array(M ** 3);
  const seen = (k: number, x: number, y: number, z: number): [number, number, number] => {
    const { rot: R, shift: S } = cams[k];
    const far = -(R[6] * x + R[7] * y + R[8] * z + S[2]);
    return [(R[0] * x + R[1] * y + R[2] * z + S[0]) / far, (R[3] * x + R[4] * y + R[5] * z + S[1]) / far, far];
  };
  const spot = (i: number) => (i + 0.5) * cell - reach;
  for (let k = 0, q = 0; k < M; k++)
    for (let j = 0; j < M; j++)
      for (let i = 0; i < M; i++, q++) {
        let most = -9;
        for (let v = 0; v < n && most < cell * 2; v++) {
          const [tx, ty, far] = seen(v, spot(i), spot(j), spot(k));
          most = Math.max(most, far < 0.05 ? 9 : outsideBy(outlines[v], tx, ty) * far);
        }
        solid[q] = most;
      }
  const eyes = cams.map(({ rot: R, shift: S }) => [0, 1, 2].map((c) => -(R[c] * S[0] + R[3 + c] * S[1] + R[6 + c] * S[2])));
  let sum = 0;
  let weight = 0;
  for (let k = 1; k < M - 1; k++)
    for (let j = 1; j < M - 1; j++)
      for (let i = 1; i < M - 1; i++) {
        const q = (k * M + j) * M + i;
        if (solid[q] >= 0 || solid[q] < -cell * 1.2) continue;
        const g = [solid[q + 1] - solid[q - 1], solid[q + M] - solid[q - M], solid[q + M * M] - solid[q - M * M]];
        const gl = Math.hypot(g[0], g[1], g[2]) || 1;
        const at = [spot(i), spot(j), spot(k)].map((v, c) => v - (g[c] / gl) * solid[q]);
        const here: [number, number, number][] = [];
        for (let v = 0; v < n; v++) {
          const d = [0, 1, 2].map((c) => eyes[v][c] - at[c]);
          const l = Math.hypot(d[0], d[1], d[2]);
          const cos = (d[0] * g[0] + d[1] * g[1] + d[2] * g[2]) / (l * gl);
          if (cos < 0.25) continue;
          let open = true;
          for (let t = cell * 2.5; t < reach * 1.5 && open; t += cell) {
            const c = [0, 1, 2].map((m) => Math.floor((at[m] + (d[m] / l) * t + reach) / cell));
            if (c.some((m) => m < 0 || m >= M)) break;
            open = solid[(c[2] * M + c[1]) * M + c[0]] > -cell * 0.6;
          }
          if (!open) continue;
          const o = outlines[v];
          const [tx, ty] = seen(v, at[0], at[1], at[2]);
          const [u, w] = [pixelX(o, tx), pixelY(o, ty)];
          if (sample(o.edge, o.w, o.h, u, w) > -2) continue;
          here.push([sample(colors[v][0], o.w, o.h, u, w), sample(colors[v][1], o.w, o.h, u, w), cos]);
        }
        for (let a = 0; a < here.length; a++)
          for (let b = a + 1; b < here.length; b++) {
            const m = Math.min(here[a][2], here[b][2]);
            sum += m * Math.min(0.25, Math.hypot(here[a][0] - here[b][0], here[a][1] - here[b][1]));
            weight += m;
          }
      }
  let gap = 0;
  if (real) {
    const inside: number[] = [];
    for (let q = 0; q < solid.length; q++) {
      const y = spot(((q / M) | 0) % M);
      if (solid[q] < 0 && y > ground) inside.push(spot(q % M), y, spot((q / (M * M)) | 0));
    }
    if (inside.length > 60) {
      const box = ownBox(inside);
      gap = proportionGap({ height: box.height + cell, length: box.length + cell, breadth: box.breadth + cell }, real);
    }
  }
  return { clash: weight > 0 ? sum / weight : 0.25, gap: Math.min(gap, 0.5) };
}

export function solveLinear(A0: Float64Array, b0: Float64Array, n: number, damp: number): Float64Array {
  const A = A0.slice();
  const b = b0.slice();
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) A[i * n + j] = A[j * n + i];
  }
  for (let i = 0; i < n; i++) A[i * n + i] += damp * (A[i * n + i] + 1e-3);
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[best * n + c])) best = r;
    if (best !== c) {
      for (let k = 0; k < n; k++) [A[c * n + k], A[best * n + k]] = [A[best * n + k], A[c * n + k]];
      [b[c], b[best]] = [b[best], b[c]];
    }
    const d = A[c * n + c];
    if (Math.abs(d) < 1e-14) continue;
    for (let r = c + 1; r < n; r++) {
      const f = A[r * n + c] / d;
      if (f === 0) continue;
      for (let k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  const x = new Float64Array(n);
  for (let c = n - 1; c >= 0; c--) {
    let s = b[c];
    for (let k = c + 1; k < n; k++) s -= A[c * n + k] * x[k];
    x[c] = Math.abs(A[c * n + c]) < 1e-14 ? 0 : s / A[c * n + c];
  }
  return x;
}

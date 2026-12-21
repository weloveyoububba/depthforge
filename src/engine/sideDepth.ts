import { FLOOR, type FloorPair } from './floorMatch';
import { blur, clamp, outsideBy, pixelX, pixelY, rayX, rayY, sample, solveLinear, type Outline, type SideCamera } from './fourSides';

/**
 * Lines the photos' depth up with the outlines and with each other.
 *
 * The AI's depth is precise about shape but not about scale: in every photo it is stretched, shifted and leans a
 * little. Those four numbers per photo, and small errors in where the photos were taken from, are all found
 * together: every surface has to stay inside the other photos' outlines, touch those outlines where they turn
 * the corner, and agree with the surfaces the other photos saw.
 */

/** 1 / distance = gain * nearness + zero + across * tx + up * ty  (tx, ty: tangents from the middle of the item) */
export interface DepthFit {
  gain: number;
  zero: number;
  across: number;
  up: number;
  middle: [number, number];
}

export interface FittedSides {
  cameras: SideCamera[];
  fits: DepthFit[];
  lens: Lens;
  /** Average disagreement between surfaces, as a share of the item's size */
  off: number;
  cost: number;
  ground: number;
  /** Share of the floor spots that fell into place */
  settled: number;
  /** The same for each photo on its own; NaN without any spots */
  settledBy: number[];
}

export interface FitHow {
  moveCameras?: boolean;
  /** Use the AI's depth too, or only outlines and floor */
  depth?: boolean;
  floor?: FloorPair[];
  /** How far off a floor spot may be and still count, as a share of the item's size */
  slack?: number;
  rounds?: number;
  /** The places are already known well: only fine-tune */
  hold?: boolean;
  lens?: Lens;
  /** Also correct the lens; only wise once the floor ties the photos together */
  freeLens?: boolean;
  /** How much deeper than the first guess each surface is at the start */
  deeper?: number;
  /** Photos whose place is settled already */
  still?: boolean[];
}

const CAM = 6;
const DEP = 4;
const MID = CAM + DEP;
const STRIDE = MID + 2;

/** Corrections to the lens: a share of zoom for all photos, and per photo how far the crop moved the middle (tangents) */
export interface Lens {
  zoom: number;
  shift: [number, number][];
}

export const plainLens = (n: number): Lens => ({ zoom: 1, shift: Array.from({ length: n }, () => [0, 0]) });

export function withLens(outlines: Outline[], lens: Lens): Outline[] {
  const { zoom, shift } = lens;
  return outlines.map((o, k) => ({
    ...o,
    tanX: o.tanX * zoom,
    tanY: o.tanY * zoom,
    px: o.px * zoom,
    view: { ...o.view, tanLong: o.view.tanLong * zoom, centre: [o.view.centre[0] * zoom + shift[k][0], o.view.centre[1] * zoom + shift[k][1]] },
  }));
}

interface Seen {
  o: Outline;
  /** Nearness scaled to 0..1 over the item */
  near: Float32Array;
  low: number;
  range: number;
  middle: [number, number];
  /** Half the item's size in tangents */
  size: number;
  rim: Float64Array;
  inner: Float64Array;
  innerNear: Float64Array;
}

function look(o: Outline): Seen {
  const { w, h, edge } = o;
  const near = o.view.nearness;
  const values: number[] = [];
  const rimAt: number[] = [];
  const innerAt: number[] = [];
  for (let y = 2; y < h - 2; y++)
    for (let x = 2; x < w - 2; x++) {
      const i = y * w + x;
      if (edge[i] < -5) {
        if ((x + y * 3) % 7 === 0) values.push(near[i]);
        innerAt.push(i);
      } else if (edge[i] > -1.9 && edge[i] <= -0.9) rimAt.push(i);
    }
  values.sort((a, b) => a - b);
  const low = values[Math.floor(values.length * 0.02)] ?? 0;
  const range = Math.max(1e-6, (values[Math.floor(values.length * 0.98)] ?? 1) - low);
  const pick = (from: number[], n: number) => {
    const out: number[] = [];
    const step = Math.max(1, from.length / n);
    for (let k = step / 2; k < from.length; k += step) out.push(from[Math.floor(k)]);
    return out;
  };
  const rim = pick(rimAt, 110);
  // An even spread over the face, whatever its shape
  const cells = Math.max(6, Math.sqrt(innerAt.length / 170));
  const inner = innerAt.filter((i) => Math.floor((i % w) % cells) === 0 && Math.floor(((i / w) | 0) % cells) === 0);
  const rays = (at: number[]) => Float64Array.from(at.flatMap((i) => [rayX(o, i % w), rayY(o, (i / w) | 0)]));
  return {
    o,
    near: Float32Array.from(near, (v) => (v - low) / range),
    low,
    range,
    middle: [rayX(o, (o.box[0] + o.box[2]) / 2), rayY(o, (o.box[1] + o.box[3]) / 2)],
    size: (Math.max(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px) / 2,
    rim: rays(rim),
    inner: rays(inner),
    innerNear: Float64Array.from(inner.map((i) => (near[i] - low) / range)),
  };
}

function paramsOf(cam: SideCamera): number[] {
  const { rot: R, shift: S } = cam;
  const far = -S[2];
  return [Math.atan2(R[6], R[8]), Math.asin(clamp(R[7], -1, 1)), Math.atan2(-R[1], R[4]), S[0] / far, S[1] / far, Math.log(far)];
}

function rotOf(p: Float64Array, k: number, R: Float64Array): void {
  const cy = Math.cos(p[k]), sy = Math.sin(p[k]), ct = Math.cos(p[k + 1]), st = Math.sin(p[k + 1]), cr = Math.cos(p[k + 2]), sr = Math.sin(p[k + 2]);
  const b0 = -st * sy, b2 = -st * cy;
  R[0] = cr * cy - sr * b0;
  R[1] = -sr * ct;
  R[2] = -cr * sy - sr * b2;
  R[3] = sr * cy + cr * b0;
  R[4] = cr * ct;
  R[5] = -sr * sy + cr * b2;
  R[6] = ct * sy;
  R[7] = st;
  R[8] = ct * cy;
  const far = Math.exp(p[k + 5]);
  R[9] = p[k + 3] * far;
  R[10] = p[k + 4] * far;
  R[11] = -far;
}

export function fitSides(outlines: Outline[], start: SideCamera[], ground: number, how: FitHow = {}): FittedSides | null {
  const { moveCameras = true, depth = true, floor = [], slack = 0.05, rounds = 30, hold = false, lens = plainLens(outlines.length), freeLens = false, deeper = 1, still } = how;
  const n = outlines.length;
  const seen = outlines.map(look);
  if (seen.some((s) => s.inner.length < 60 || s.rim.length < 40)) return null;
  const G = n * STRIDE;
  const p0 = new Float64Array(G + 2);
  p0[G] = ground;
  p0[G + 1] = lens.zoom;
  lens.shift.forEach(([x, y], i) => {
    p0[i * STRIDE + MID] = x;
    p0[i * STRIDE + MID + 1] = y;
  });
  const zoomed = (p: Float64Array) => p[G + 1];
  const loose = outlines.map((o) => o.view.loose ?? [0, 0]);
  start.forEach((c, i) => paramsOf(c).forEach((v, k) => (p0[i * STRIDE + k] = v)));
  // Turns are continuous: keep them next to the photo's nominal side
  for (let i = 0; i < n; i++) {
    const want = (outlines[i].view.turn * Math.PI) / 180;
    p0[i * STRIDE] += Math.round((want - p0[i * STRIDE]) / (2 * Math.PI)) * 2 * Math.PI;
  }
  const cams = outlines.map(() => new Float64Array(12));
  const rel = outlines.map(() => outlines.map(() => new Float64Array(12)));

  const prepare = (p: Float64Array) => {
    for (let i = 0; i < n; i++) rotOf(p, i * STRIDE, cams[i]);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const R = cams[i], Q = cams[j], r = rel[i][j];
        for (let a = 0; a < 3; a++) {
          for (let b = 0; b < 3; b++) r[a * 3 + b] = Q[a * 3] * R[b * 3] + Q[a * 3 + 1] * R[b * 3 + 1] + Q[a * 3 + 2] * R[b * 3 + 2];
          r[9 + a] = Q[9 + a] - r[a * 3] * R[9] - r[a * 3 + 1] * R[10] - r[a * 3 + 2] * R[11];
        }
      }
  };
  const wAt = (p: Float64Array, i: number, near: number, tx: number, ty: number) => {
    const k = i * STRIDE + CAM;
    const s = seen[i];
    return p[k] * near + p[k + 1] + p[k + 2] * (tx - s.middle[0]) + p[k + 3] * (ty - s.middle[1]);
  };

  // --- A first guess for the depth numbers: the front of the solid the outlines allow
  for (let i = 0; i < n; i++) {
    if (!depth) {
      p0[i * STRIDE + CAM] = 1;
      continue;
    }
    prepare(p0);
    const s = seen[i];
    const far = -cams[i][11];
    const m = new Float64Array(4);
    const r = new Float64Array(2);
    const got: [number, number][] = [];
    for (let k = 0; k < s.inner.length; k += 2) {
      const x = s.inner[k] * lens.zoom + lens.shift[i][0];
      const y = s.inner[k + 1] * lens.zoom + lens.shift[i][1];
      for (let q = 0; q <= 80; q++) {
        const z = far + s.size * far * 1.9 * (q / 40 - 1);
        let most = -9;
        for (let j = 0; j < n && most < 0; j++) {
          if (j === i) continue;
          const c = rel[i][j];
          const X = (c[0] * x + c[1] * y - c[2]) * z + c[9];
          const Y = (c[3] * x + c[4] * y - c[5]) * z + c[10];
          const Z = -((c[6] * x + c[7] * y - c[8]) * z + c[11]);
          most = Math.max(most, Z < 0.05 ? 9 : outsideBy(outlines[j], (X / Z - lens.shift[j][0]) / lens.zoom, (Y / Z - lens.shift[j][1]) / lens.zoom));
        }
        if (most < 0) {
          got.push([s.innerNear[k / 2], 1 / z]);
          break;
        }
      }
    }
    if (got.length < 20) return null;
    for (const [a, w] of got) {
      m[0] += a * a;
      m[1] += a;
      m[2] += a;
      m[3] += 1;
      r[0] += a * w;
      r[1] += w;
    }
    const x = solveLinear(m, r, 2, 1e-9);
    const k = i * STRIDE + CAM;
    // The outlines' solid is always too full, so its front says little about how deep the item is
    const usual = (s.size * 1.1) / far;
    p0[k] = clamp(x[0] * deeper, usual * 0.5, usual * 4);
    p0[k + 1] = got.reduce((q, [a, w]) => q + w - p0[k] * a, 0) / got.length;
  }

  /** How far in front of surface j (shares of the item's size; behind = negative) a spot at (X, Y, Z) seen from j is. NaN = j can't tell. */
  const before = (p: Float64Array, j: number, X: number, Y: number, Z: number): number => {
    const o = outlines[j];
    const tx = (X / Z - p[j * STRIDE + MID]) / zoomed(p), ty = (Y / Z - p[j * STRIDE + MID + 1]) / zoomed(p);
    const u = pixelX(o, tx), v = pixelY(o, ty);
    if (u < 1 || v < 1 || u > o.w - 2 || v > o.h - 2) return NaN;
    if (sample(o.edge, o.w, o.h, u, v) > -4) return NaN;
    const w = wAt(p, j, sample(seen[j].near, o.w, o.h, u, v), tx, ty);
    return (1 / Math.max(0.05, w) - Z) / (2 * seen[j].size * Math.exp(p0[j * STRIDE + 5]));
  };

  /** Where a ray from photo k meets the floor */
  const spot2 = new Float64Array(4);
  const land = (p: Float64Array, k: number, sx: number, sy: number, to: number): void => {
    const tx = sx * zoomed(p) + p[k * STRIDE + MID];
    const ty = sy * zoomed(p) + p[k * STRIDE + MID + 1];
    const R = cams[k];
    const [ex, ey, ez] = [0, 1, 2].map((c) => -(R[c] * R[9] + R[3 + c] * R[10] + R[6 + c] * R[11]));
    const t = clamp((ey - p[G]) / Math.max(1e-3, -(R[1] * tx + R[4] * ty - R[7])), 0.2, 9);
    spot2[to] = ex + (R[0] * tx + R[3] * ty - R[6]) * t;
    spot2[to + 1] = ez + (R[2] * tx + R[5] * ty - R[8]) * t;
  };
  const whole = 2 * Math.max(...seen.map((s, i) => s.size * Math.exp(p0[i * STRIDE + 5])));
  let solid = 0;
  /** Where along each ray the best spot was; small changes only need a look around it */
  const spotsAt: number[] = [];
  /** How far each photo is from having a say at that spot. Moving a photo that has none changes nothing there */
  const slack2: number[] = [];
  const each = new Float64Array(n);
  /** `view`: only this photo moved since `was` was worked out (-1 = anything may have) */
  const residuals = (p: Float64Array, out: number[], nearby = false, view = -1, was: number[] = out): void => {
    out.length = 0;
    let turn = 0;
    prepare(p);
    const steps = 24;
    const spot = new Float64Array(n * 3);
    const zoom = zoomed(p);
    for (let i = 0; i < n; i++) {
      const s = seen[i];
      const far = -cams[i][11];
      const radius = s.size * far * 1.9;
      const place = (x: number, y: number, z: number) => {
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const c = rel[i][j];
          spot[j * 3] = (c[0] * x + c[1] * y - c[2]) * z + c[9];
          spot[j * 3 + 1] = (c[3] * x + c[4] * y - c[5]) * z + c[10];
          spot[j * 3 + 2] = Math.max(0.05, -((c[6] * x + c[7] * y - c[8]) * z + c[11]));
        }
      };
      const hull = () => {
        let most = -9;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const e = each[j] = outsideBy(outlines[j], (spot[j * 3] / spot[j * 3 + 2] - p[j * STRIDE + MID]) / zoom, (spot[j * 3 + 1] / spot[j * 3 + 2] - p[j * STRIDE + MID + 1]) / zoom) / seen[j].size;
          if (e > most) most = e;
        }
        return most;
      };
      const front = () => {
        let most = -9;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const e = before(p, j, spot[j * 3], spot[j * 3 + 1], spot[j * 3 + 2]);
          each[j] = Math.max(each[j] * 0.5, Number.isNaN(e) ? -9 : e);
          if (e > most) most = e;
        }
        return most;
      };
      // Every ray along the outline has to graze the item: pass through what the other outlines allow (first
      // number), and touch the surfaces the other photos saw (second)
      for (let k = 0; k < s.rim.length; k += 2) {
        const x = s.rim[k] * zoom + p[i * STRIDE + MID];
        const y = s.rim[k + 1] * zoom + p[i * STRIDE + MID + 1];
        const search = (worst: () => number): number => {
          if (view >= 0 && view !== i && slack2[turn * n + view] > 0.02) {
            turn++;
            return NaN;
          }
          let best = 9;
          let at = nearby ? spotsAt[turn] : far;
          if (nearby) {
            place(x, y, at);
            best = worst();
          }
          for (let q = 0; q <= steps && !nearby; q++) {
            const z = far + radius * (q / (steps / 2) - 1);
            place(x, y, z);
            const e = worst();
            if (e < best) {
              best = e;
              at = z;
            }
          }
          let d = nearby ? radius / steps / 12 : radius / steps;
          for (let q = 0; q < (nearby ? 5 : 8); q++) {
            for (const z of [at - d, at + d]) {
              place(x, y, z);
              const e = worst();
              if (e < best) {
                best = e;
                at = z;
              }
            }
            d *= 0.55;
          }
          if (!nearby) {
            spotsAt[turn] = at;
            place(x, y, at);
            worst();
            for (let j = 0; j < n; j++) slack2[turn * n + j] = j === i ? 0 : best - each[j];
          }
          turn++;
          return best;
        };
        const graze = search(hull);
        out.push(Number.isNaN(graze) ? was[out.length] : Math.max(0, graze));
        if (!depth) continue;
        const touch = search(() => Math.max(hull() * 0.5, front()));
        if (Number.isNaN(touch)) out.push(was[out.length]);
        else out.push(touch > 0 ? 0.7 * soft(touch, 0.08) : 0.35 * soft(touch, 0.04));
      }
      // Every spot on this photo's surface has to lie inside the other outlines, and not in front of what the
      // other photos saw there; where it is close to what they saw, it is the same surface
      for (let k = 0; depth && k < s.inner.length; k += 2) {
        const z = 1 / Math.max(0.05, wAt(p, i, s.innerNear[k / 2], s.inner[k], s.inner[k + 1]));
        const x = s.inner[k] * zoom + p[i * STRIDE + MID];
        const y = s.inner[k + 1] * zoom + p[i * STRIDE + MID + 1];
        place(x, y, z);
        out.push(0.7 * soft(Math.max(0, hull()), 0.1));
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          if (view >= 0 && view !== i && view !== j) {
            out.push(was[out.length]);
            continue;
          }
          const e = before(p, j, spot[j * 3], spot[j * 3 + 1], spot[j * 3 + 2]);
          out.push(Number.isNaN(e) ? 0 : e > 0 ? 0.6 * soft(e, 0.06) : 0.4 * soft(e, 0.025));
        }
      }
    }
    solid = out.length;
    // The same spot of the floor in two photos
    for (const { a, b, spots } of floor)
      for (let k = 0; k < spots.length; k += FLOOR) {
        land(p, a, spots[k], spots[k + 1], 0);
        land(p, b, spots[k + 2], spots[k + 3], 2);
        const [x, z] = [(spot2[2] - spot2[0]) / whole, (spot2[3] - spot2[1]) / whole];
        const u = (x * spots[k + 5] + z * spots[k + 6]) * spots[k + 7];
        const v = (z * spots[k + 5] - x * spots[k + 6]) * spots[k + 8];
        const s = Math.sqrt(spots[k + 4] / (1 + (u * u + v * v) / (slack * slack)));
        out.push(s * u, s * v);
      }
    const w = Math.sqrt(solid / n) * (floor.length > 0 ? 0.002 : 0.006);
    let tilt = 0;
    for (let i = 0; i < n; i++) tilt += p[i * STRIDE + 1] / n;
    for (let i = 0; i < n; i++) {
      const k = i * STRIDE;
      const lock = moveCameras ? (i ? 1 : 50) : 1000;
      const tight = hold ? 25 : 1;
      out.push(((p[k] - p0[k]) / 0.2) * w * lock * tight);
      if (hold) out.push(((p[k + 1] - p0[k + 1]) / 0.2) * w * tight);
      out.push(((p[k + 1] - 0.55) / 0.4) * w * (moveCameras ? 1 : 0), ((p[k + 1] - tilt) / 0.09) * w, moveCameras ? 0 : (p[k + 1] - p0[k + 1]) * 100);
      out.push(((p[k + 2] - p0[k + 2]) / 0.06) * w * (moveCameras ? tight / 2 + 0.5 : 1000));
      out.push((p[k + 3] - p0[k + 3]) * (moveCameras ? 0.5 * w : 100), (p[k + 4] - p0[k + 4]) * (moveCameras ? 0.5 * w : 100));
      out.push(((p[k + 5] - p0[k + 5]) / 0.15) * w * lock * tight);
      out.push(((p[k + 8] * seen[i].size) / (p0[k + 6] * 0.5)) * w, ((p[k + 9] * seen[i].size) / (p0[k + 6] * 0.5)) * w);
    }
    out.push(freeLens ? ((p[G + 1] - 1) / 0.12) * w : (p[G + 1] - p0[G + 1]) * 100);
    for (let i = 0; i < n; i++) for (const c of [0, 1]) out.push(freeLens ? (p[i * STRIDE + MID + c] / Math.max(1e-4, loose[i][c])) * w : (p[i * STRIDE + MID + c] - p0[i * STRIDE + MID + c]) * 100);
    out.push((p[G] - p0[G]) * (moveCameras ? 0.1 * w : 100));
  };
  const total = (r: number[]) => r.reduce((a, b) => a + b * b, 0);
  let p = p0.slice();
  const r: number[] = [];
  const r2: number[] = [];
  residuals(p, r);
  let cost = total(r);
  const P = p.length;
  let damp = 1e-3;
  for (let round = 0; round < rounds; round++) {
    residuals(p, r);
    const m = r.length;
    const J = new Float64Array(m * P);
    for (let c = 0; c < P; c++) {
      const kind = c >= G ? 'all' : c % STRIDE < CAM ? 'cam' : c % STRIDE < MID ? 'depth' : 'mid';
      if (!moveCameras && kind !== 'depth') continue;
      if (!depth && kind === 'depth') continue;
      if (kind === 'mid' && loose[(c / STRIDE) | 0][(c % STRIDE) - MID] === 0) continue;
      const q = p.slice();
      const d = kind !== 'depth' ? 5e-4 : 1e-3 * p0[((c / STRIDE) | 0) * STRIDE + CAM] * (c % STRIDE < CAM + 2 ? 1 : 1 / seen[(c / STRIDE) | 0].size);
      q[c] += d;
      // The floor and the lens belong to the photos that are settled
      if (still && (c >= G || still[(c / STRIDE) | 0])) continue;
      residuals(q, r2, true, c < G ? (c / STRIDE) | 0 : -1, r);
      for (let k = 0; k < m; k++) J[k * P + c] = (r2[k] - r[k]) / d;
    }
    const A = new Float64Array(P * P);
    const b = new Float64Array(P);
    for (let k = 0; k < m; k++)
      for (let i = 0; i < P; i++) {
        const v = J[k * P + i];
        if (v === 0) continue;
        b[i] -= v * r[k];
        for (let j = i; j < P; j++) A[i * P + j] += v * J[k * P + j];
      }
    for (let i = 0; i < P; i++) if (A[i * P + i] === 0) A[i * P + i] = 1;
    let better = false;
    for (let t = 0; t < 5 && !better; t++) {
      const step = solveLinear(A, b, P, damp);
      const q = p.map((v, i) => v + step[i]);
      residuals(q, r2);
      const c = total(r2);
      if (c < cost) {
        better = cost - c > cost * 2e-4;
        p = q;
        cost = c;
        residuals(p, r);
        damp = Math.max(1e-6, damp * 0.4);
        break;
      }
      damp *= 5;
    }
    if (!better) break;
  }
  let off = 0;
  residuals(p, r);
  for (let i = 0; i < solid; i++) off += Math.abs(r[i]) / solid;
  prepare(p);
  let good = 0;
  let all = 0;
  const of = outlines.map(() => [0, 0]);
  for (const { a, b, spots } of floor)
    for (let k = 0; k < spots.length; k += FLOOR) {
      land(p, a, spots[k], spots[k + 1], 0);
      land(p, b, spots[k + 2], spots[k + 3], 2);
      const [x, z] = [(spot2[2] - spot2[0]) / whole, (spot2[3] - spot2[1]) / whole];
      const worth = spots[k + 4] * spots[k + 7] * (0.3 + 0.7 * spots[k + 8]);
      all += worth;
      of[a][1] += worth;
      of[b][1] += worth;
      if (Math.abs(x * spots[k + 5] + z * spots[k + 6]) < 0.016 && Math.abs(z * spots[k + 5] - x * spots[k + 6]) * spots[k + 8] < 0.016) {
        good += worth;
        of[a][0] += worth;
        of[b][0] += worth;
      }
    }
  return {
    ground: p[G],
    settled: all > 0 ? good / all : 0,
    settledBy: of.map(([g, a]) => g / a),
    off,
    cost,
    lens: { zoom: p[G + 1], shift: outlines.map((_, i) => [p[i * STRIDE + MID], p[i * STRIDE + MID + 1]]) },
    cameras: cams.map((c) => ({ rot: Array.from(c.subarray(0, 9)), shift: [c[9], c[10], c[11]], depth: null })),
    fits: seen.map((s, i) => {
      const k = i * STRIDE + CAM;
      return { gain: p[k] / s.range, zero: p[k + 1] - (p[k] * s.low) / s.range, across: p[k + 2], up: p[k + 3], middle: s.middle };
    }),
  };
}

/** Hollow things fool the first guess of how deep they are: start from several, and keep what fits best */
export function fitSidesWell(outlines: Outline[], start: SideCamera[], ground: number, how: FitHow): FittedSides | null {
  const tries = (outlines.length > 4 ? [1, 2] : [1, 2, 3.5]).map((deeper) => fitSides(outlines, start, ground, { ...how, deeper, rounds: 12 })).filter((t) => t !== null);
  if (tries.length === 0) return null;
  return tries.reduce((a, b) => (b.cost < a.cost ? b : a));
}

/** Grows like v while small, then levels off near `most` */
function soft(v: number, most: number): number {
  return v / Math.sqrt(1 + (v * v) / (most * most));
}

export interface JoinedSurface {
  /** Distance in front of the joined surface (item units); NaN where no photo can tell */
  at: (x: number, y: number, z: number) => number;
  /** Bring the surfaces nearer around a spot that has to be part of the item */
  lift: (x: number, y: number, z: number, by: number) => void;
  settle: () => void;
}

const STEP = 4;
const seenSize = (o: Outline) => Math.min(o.box[2] - o.box[0], o.box[3] - o.box[1]);

/** The photos' surfaces joined into one */
export function joinSides(plain: Outline[], lens: Lens, cameras: SideCamera[], fits: DepthFit[], span: number): JoinedSurface {
  const outlines = withLens(plain, lens);
  const maps = plain.map((o, n) => {
    const { w, h } = o;
    const { gain, zero, across, up, middle } = fits[n];
    const raw = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        raw[i] = 1 / Math.max(0.05, gain * o.view.nearness[i] + zero + across * (rayX(o, x) - middle[0]) + up * (rayY(o, y) - middle[1]));
      }
    // Right at the outline the AI's depth blends into the background: carry on what it says a little further in
    const reach = Math.max(4, Math.min(8, seenSize(o) * 0.02));
    let ring: number[] = [];
    const done = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++)
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        if (o.edge[i] > -reach) continue;
        done[i] = 1;
        if (o.edge[i] > -reach - 1.6) ring.push(i);
      }
    while (ring.length > 0) {
      const next: number[] = [];
      const sum = new Map<number, [number, number]>();
      for (const i of ring)
        for (const j of [i - 1, i + 1, i - w, i + w]) {
          if (j < 0 || j >= done.length || done[j] || !(Math.min(o.edge[j], o.wall[j]) <= 2)) continue;
          const v = sum.get(j);
          if (v) {
            v[0] += raw[i];
            v[1]++;
          } else sum.set(j, [raw[i], 1]);
        }
      for (const [j, [total, count]] of sum) {
        raw[j] = total / count;
        done[j] = 1;
        next.push(j);
      }
      ring = next;
    }
    const gw = Math.ceil(w / STEP) + 1;
    const gh = Math.ceil(h / STEP) + 1;
    return { raw, far: raw.slice(), trust: new Float32Array(w * h), gw, gh, lifted: new Float32Array(gw * gh), want: new Float32Array(gw * gh) };
  });
  const judge = () =>
    outlines.forEach((o, n) => {
      const { w, h } = o;
      const { far, trust } = maps[n];
      for (let y = 2; y < h - 2; y++)
        for (let x = 2; x < w - 2; x++) {
          const i = y * w + x;
          if (Math.min(o.edge[i], o.wall[i]) > 0.5) continue;
          const unit = far[i] * o.px * 4;
          const a = (far[i + 2] - far[i - 2]) / unit;
          const b = (far[i + 2 * w] - far[i - 2 * w]) / unit;
          trust[i] = clamp((1.5 - o.edge[i]) / 9, 0.1, 1) / Math.sqrt(1 + a * a + b * b);
        }
    });
  judge();
  const T = span * 0.05;
  const spot = new Float64Array(3);
  const land = (n: number, x: number, y: number, z: number): boolean => {
    const o = outlines[n];
    const { rot: R, shift: S } = cameras[n];
    spot[2] = -(R[6] * x + R[7] * y + R[8] * z + S[2]);
    spot[0] = pixelX(o, (R[0] * x + R[1] * y + R[2] * z + S[0]) / spot[2]);
    spot[1] = pixelY(o, (R[3] * x + R[4] * y + R[5] * z + S[1]) / spot[2]);
    return spot[0] >= 1 && spot[1] >= 1 && spot[0] <= o.w - 2 && spot[1] <= o.h - 2;
  };
  const CLEAR = 0.3;
  const at = (x: number, y: number, z: number): number => {
    let sum = 0;
    let weight = 0;
    let past = 0;
    for (let n = 0; n < outlines.length; n++) {
      if (!land(n, x, y, z)) continue;
      const o = outlines[n];
      const cos = sample(maps[n].trust, o.w, o.h, spot[0], spot[1]);
      // A photo that plainly sees the surface beyond this spot shows the spot is empty, however steeply it looks
      const gap = sample(maps[n].far, o.w, o.h, spot[0], spot[1]) - spot[2];
      if (CLEAR > 0 && cos >= 0.02 && gap > T * CLEAR) past = Math.max(past, Math.min(gap, T) - T * CLEAR);
      if (cos < 0.04) continue;
      const d = gap * cos;
      if (d < -T) continue;
      const k = cos * cos * cos * clamp((d + T) / (T * 0.5), 0, 1);
      sum += k * Math.min(d, T);
      weight += k;
    }
    const mean = weight > 1e-4 ? sum / weight : NaN;
    return past > 0 ? Math.max(Number.isNaN(mean) ? -Infinity : mean, past) : mean;
  };
  const lift = (x: number, y: number, z: number, by: number): void => {
    for (let n = 0; n < outlines.length; n++) {
      if (!land(n, x, y, z)) continue;
      const o = outlines[n];
      const m = maps[n];
      const cos = sample(m.trust, o.w, o.h, spot[0], spot[1]);
      if (cos < 0.08) continue;
      const d = sample(m.far, o.w, o.h, spot[0], spot[1]) - spot[2];
      const need = d + by;
      if (need <= 0 || d > span * 0.35) continue;
      const wide = Math.max(2, (span * 0.025) / (spot[2] * o.px * STEP));
      const R = Math.ceil(wide * 2.2);
      const [cu, cv] = [Math.round(spot[0] / STEP), Math.round(spot[1] / STEP)];
      for (let b = Math.max(0, cv - R); b <= Math.min(m.gh - 1, cv + R); b++)
        for (let a = Math.max(0, cu - R); a <= Math.min(m.gw - 1, cu + R); a++) {
          const k = need * Math.exp(-((a - cu) ** 2 + (b - cv) ** 2) / (2 * wide * wide));
          if (k > m.want[b * m.gw + a]) m.want[b * m.gw + a] = k;
        }
    }
  };
  const settle = (): void => {
    maps.forEach((m, n) => {
      const o = outlines[n];
      const even = blur(m.want, m.gw, m.gh, 4);
      for (let i = 0; i < even.length; i++) m.lifted[i] += even[i];
      m.want.fill(0);
      for (let y = 0; y < o.h; y++) for (let x = 0; x < o.w; x++) m.far[y * o.w + x] = m.raw[y * o.w + x] - sample(m.lifted, m.gw, m.gh, x / STEP, y / STEP);
    });
    judge();
  };
  return { at, lift, settle };
}

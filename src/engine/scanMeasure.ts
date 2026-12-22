import * as THREE from 'three';
import { walkFromDetails } from './walkRound';
import { fitDisparityLattice } from './bundleAdjust';
import { measureDepth, type PosedPicture } from './denseDepth';
import { diffuseDepthMap, snapDepthToColorSilhouettes } from './depthEngine';
import { BASE_LOOK_DIST, DEPTH_WARP_GRID_N } from './sceneFusion';
import { planScan, type ScanPlan } from './scanPlan';
import { trackScan } from './scanTrack';

export interface TrackRequest {
  w: number;
  h: number;
  grays: Uint8Array[];
  quats: ([number, number, number, number] | null)[];
  /** The AI's nearness for some of the pictures */
  nears: [number, Float32Array][];
  limits: { item: number; room: number; helpers: number; details?: number };
  tapped?: { x: number; y: number };
  fov: number;
}

export interface TrackAnswer {
  plan: ScanPlan;
  positions: [number, number, number][];
  quats: [number, number, number, number][];
  placed: boolean[];
  fovLongDeg: number;
  medianPx: number;
  points: number;
  revisits: number;
  /** x, y, 1 / distance of solved points in every picture */
  seen: Float32Array[];
}

/** Follows the phone, then decides what was scanned and what to build it from. Everything comes back in studio size. */
export async function trackAndPlan(m: TrackRequest, onStage: (text: string) => Promise<boolean>): Promise<TrackAnswer | null> {
  const { w, h } = m;
  const nears = new Map(m.nears);
  let track = await trackScan(
    m.grays.map((g, i) => ({
      gray: Float32Array.from(g),
      quat: m.quats[i] ? new THREE.Quaternion(...m.quats[i]!) : null,
      near: nears.get(i),
    })),
    w,
    h,
    m.fov,
    onStage
  );
  if (!track) return null;
  const sharp = m.grays.map((g) => {
    let s = 0;
    for (let y = 2; y < h - 2; y += 3)
      for (let x = 2; x < w - 2; x += 3) {
        const i = y * w + x;
        s += (4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]) ** 2;
      }
    return Math.sqrt(s);
  });
  let plan = planScan(track, nears, w, h, sharp, m.limits, m.tapped);
  if (plan.big) {
    const better = await walkFromDetails(track, m.grays, nears, w, h, fitLine, onStage);
    const next = better && planScan(better, nears, w, h, sharp, m.limits, m.tapped);
    if (better && next?.item) {
      track = better;
      plan = next;
    }
  }
  // The studio works at one viewing distance, so bring the scene to that size
  const all: number[] = [];
  track.seen.forEach((s) => {
    for (let i = 0; i < s.length; i += 3) if (Math.abs(s[i] - w / 2) < w * 0.3 && Math.abs(s[i + 1] - h / 2) < h * 0.3) all.push(1 / s[i + 2]);
  });
  if (all.length < 30) return null;
  all.sort((a, b) => a - b);
  let k = BASE_LOOK_DIST / all[all.length >> 1];
  if (plan.item) {
    const c = new THREE.Vector3(...plan.item.centre);
    const d = plan.views.map((i) => track.position[i].distanceTo(c)).sort((a, b) => a - b);
    k = BASE_LOOK_DIST / d[d.length >> 1];
    plan = {
      ...plan,
      item: {
        centre: [c.x * k, c.y * k, c.z * k],
        radius: plan.item.radius * k,
        up: plan.item.up,
        floor: plan.item.floor * k,
      },
      details: plan.details?.map((d) => ({ id: d.id, at: d.at.map((v) => v * k) as [number, number, number] })),
      detailHelpers: plan.detailHelpers?.map((d) => ({ id: d.id, at: d.at.map((v) => v * k) as [number, number, number] })),
    };
  }
  return {
    plan,
    positions: track.position.map((p) => [p.x * k, p.y * k, p.z * k]),
    quats: track.quaternion.map((q) => [q.x, q.y, q.z, q.w]),
    placed: track.placed,
    fovLongDeg: track.fovLongDeg,
    medianPx: track.medianPx,
    points: track.points,
    revisits: track.revisits,
    seen: track.seen.map((s) => s.map((v, i) => (i % 3 === 2 ? v / k : v))),
  };
}

export interface MeasureView {
  /** AI nearness on the picture's own grid */
  near: Float32Array;
  rgb: Uint8ClampedArray;
  position: [number, number, number];
  quat: [number, number, number, number];
  /** Focal length in pixels */
  f: number;
  /** x, y, 1 / distance of solved points */
  dots: Float32Array;
  /** The same where the outlines touch the item, and from the shape they leave: the item is there or farther away */
  edges?: Float32Array;
  rough?: Float32Array;
  /** 1 / distance of the nearest and the farthest the surface can be, as square grids over the picture; 0 beside the item */
  first?: Float32Array;
  last?: Float32Array;
  /** 1 / distance of the far side of the item. The room seen behind it is farther away than that */
  behind?: number;
  /** 0 where the picture has nothing to show */
  valid?: Uint8Array;
  /** Taken from close by */
  detail?: boolean;
}

export interface MeasureRequest {
  w: number;
  h: number;
  /** An item that was turned by hand */
  turned?: boolean;
  /** Something big and most likely shiny, like a car */
  big?: boolean;
  views: MeasureView[];
  helpers: { gray: Uint8Array; position: [number, number, number]; quat: [number, number, number, number]; f: number }[];
}

/** Distance given to pixels that show nothing */
export const NOTHING = 1e6;

const posed = (gray: Float32Array, position: [number, number, number], quat: [number, number, number, number], f: number): PosedPicture => {
  const m = new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion(...quat)).elements;
  return { gray, rot: Float64Array.from([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]), pos: position, f };
};

/** Straight line through (d, g) that ignores outliers */
export function fitLine(d: ArrayLike<number>, g: ArrayLike<number>): [number, number] | null {
  const n = d.length;
  if (n < 8) return null;
  let wt = new Float64Array(n).fill(1);
  let a = 0;
  let b = 0;
  for (let it = 0; it < 15; it++) {
    let s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      s += wt[i];
      sx += wt[i] * d[i];
      sy += wt[i] * g[i];
      sxx += wt[i] * d[i] * d[i];
      sxy += wt[i] * d[i] * g[i];
    }
    const den = s * sxx - sx * sx;
    if (den < 1e-9 * s * s) return null;
    a = (s * sxy - sx * sy) / den;
    b = (sy - a * sx) / s;
    const e = Float64Array.from({ length: n }, (_, i) => Math.abs(a * d[i] + b - g[i]) / Math.max(1e-6, g[i]));
    const mid = e.slice().sort()[n >> 1] + 1e-4;
    wt = e.map((v) => 1 / (1 + (v / (1.5 * mid)) ** 2));
  }
  return a > 0 ? [a, b] : null;
}

/**
 * The same with help from the shape the outlines leave. That shape has no hollows: over the mouth of a cup it lies like a lid,
 * while the AI rightly looks inside. So a place may be farther away than it says, but never nearer.
 * @param exact so many at the front are solved points, the others come from the outlines
 * @param behind where the AI sees the farthest thing in the picture, nothing may be nearer than this
 */
export function fitWithin(d: number[], g: number[], exact: number, behind = Infinity): [number, number] | null {
  const n = d.length;
  if (n < 8) return null;
  const low = d.reduce((a, b) => Math.min(a, b), Infinity);
  const wide = d.reduce((a, b) => Math.max(a, b), -Infinity) - low;
  if (!(wide > 0)) return null;
  const NEAR = 0.025;
  const share = exact ? Math.max(1, (n - exact) / exact) : 1;
  const worth = (a: number, b: number): number => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const e = (a * d[i] + b - g[i]) / g[i] / NEAR;
      s += (i < exact ? share : 1) / (1 + e * e);
      if (i >= exact && e > 1) s -= Math.min(1, e / 4);
    }
    return s;
  };
  const roll = dice(n * 7 + 1);
  let best: [number, number] | null = null;
  let top = -Infinity;
  for (let k = 0; k < 600; k++) {
    const i = roll(n);
    const j = roll(n);
    if (Math.abs(d[i] - d[j]) < 0.12 * wide) continue;
    let a = (g[i] - g[j]) / (d[i] - d[j]);
    let b = g[i] - a * d[i];
    if (b > behind && d[i] > 0.2) {
      b = behind;
      a = (g[i] - b) / d[i];
    }
    if (!(a > 0) || b > behind) continue;
    const w = worth(a, b);
    if (w > top) {
      top = w;
      best = [a, b];
    }
  }
  if (!best) return null;
  let [a, b] = best;
  for (let it = 0; it < 10; it++) {
    let s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      const e = (a * d[i] + b - g[i]) / g[i] / NEAR;
      const w = (i < exact ? share : 1) / (1 + e * e) ** 2;
      s += w;
      sx += w * d[i];
      sy += w * g[i];
      sxx += w * d[i] * d[i];
      sxy += w * d[i] * g[i];
    }
    const den = s * sxx - sx * sx;
    let next = (s * sxy - sx * sy) / den;
    let base = (sy - next * sx) / s;
    if (base > behind) {
      base = behind;
      next = (sxy - base * sx) / sxx;
    }
    if (!(next > 0) || !Number.isFinite(base)) break;
    a = next;
    b = base;
  }
  return [a, b];
}

/** Same numbers every time, so a scan always gives the same result */
function dice(seed: number): (n: number) => number {
  let s = seed;
  return (n) => {
    s = (s * 48271) % 2147483647;
    return s % n;
  };
}

/** A square grid over the picture read at a pixel, leaving out its empty places. 0 where all are empty */
function read(grid: Float32Array, x: number, y: number, w: number, h: number): number {
  const n = Math.round(Math.sqrt(grid.length));
  const a = Math.max(0, Math.min(n - 1.001, ((x + 0.5) / w) * n - 0.5));
  const b = Math.max(0, Math.min(n - 1.001, ((y + 0.5) / h) * n - 0.5));
  const i = (b | 0) * n + (a | 0);
  const f = a - (a | 0);
  const g = b - (b | 0);
  let s = 0;
  let all = 0;
  const add = (v: number, k: number) => {
    if (!(v > 0)) return;
    s += k * v;
    all += k;
  };
  add(grid[i], (1 - f) * (1 - g));
  add(grid[i + 1], f * (1 - g));
  add(grid[i + n], (1 - f) * g);
  add(grid[i + n + 1], f * g);
  return all > 0.01 ? s / all : 0;
}

/** Behind the shape the outlines leave by more than this share of its distance it is a hollow, as inside a cup */
const HOLLOW = 0.05;

/**
 * The least 1 / distance of every pixel. The AI is right about what is hollow, but not about how deep, so there the far wall is
 * the limit. Elsewhere the surface is close to the shape that the outlines leave: on a plain side the matching finds little to
 * hold on to and wanders off, with the shadow of a finger for one.
 */
function deepest(guess: Float32Array, v: MeasureView, w: number, h: number): Float32Array | null {
  const { first, last } = v;
  if (!first || !last) return null;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    const front = read(first, x, y, w, h);
    out[i] = Math.max(read(last, x, y, w, h), guess[i] < (1 - 0.9 * HOLLOW) * front ? 0 : (1 - 0.7 * HOLLOW) * front);
  }
  return out;
}

function atLeast(inverse: Float32Array, least: Float32Array | null): Float32Array {
  if (least) for (let i = 0; i < inverse.length; i++) if (inverse[i] < least[i]) inverse[i] = least[i];
  return inverse;
}

/** The pictures as the matcher wants them: softened grey, with where and how each was taken */
function preparePictures(m: MeasureRequest): { cams: PosedPicture[]; extra: PosedPicture[] } {
  const { w, h } = m;
  const cams = m.views.map((v) => {
    const gray = new Float32Array(w * h);
    for (let i = 0; i < gray.length; i++) gray[i] = 0.3 * v.rgb[i * 3] + 0.59 * v.rgb[i * 3 + 1] + 0.11 * v.rgb[i * 3 + 2];
    return { ...posed(soft(gray, w, h), v.position, v.quat, v.f), detail: v.detail, turned: m.turned, big: m.big };
  });
  const extra = m.helpers.map((v) => posed(soft(Float32Array.from(v.gray), w, h), v.position, v.quat, v.f));
  return { cams, extra };
}

/**
 * First round, for the views listed: the AI's depth tied to the solved points, then matched against all the
 * other pictures. Each view is worked out on its own, so the views can be shared out between several workers.
 */
export async function measureFirst(
  m: MeasureRequest,
  only: number[],
  onView: (a: number) => Promise<boolean>
): Promise<(Float32Array | null)[]> {
  const { w, h } = m;
  const { cams, extra } = preparePictures(m);
  const found: (Float32Array | null)[] = [];
  for (const a of only) {
    if (!(await onView(a))) return found;
    const v = m.views[a];
    const d: number[] = [];
    const g: number[] = [];
    for (let i = 0; i < v.dots.length; i += 3) {
      const x = Math.round(v.dots[i]);
      const y = Math.round(v.dots[i + 1]);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      d.push(v.near[y * w + x]);
      g.push(v.dots[i + 2]);
    }
    const exact = d.length;
    // Few points, all on one side perhaps: then a rough idea of the whole shape helps to get scale and slant right
    for (const more of [v.edges, v.rough]) if (more) for (let i = 0; i < more.length; i += 3) {
      const x = Math.round(more[i]);
      const y = Math.round(more[i + 1]);
      if (x < 0 || y < 0 || x >= w || y >= h || (v.valid && !v.valid[y * w + x])) continue;
      d.push(v.near[y * w + x]);
      g.push(more[i + 2]);
    }
    const line = v.rough ? fitWithin(d, g, exact, v.behind) : fitLine(d, g);
    if (!line) {
      found.push(null);
      continue;
    }
    const off: { u: number; v: number; residual: number }[] = [];
    for (let i = 0; i < v.dots.length; i += 3) {
      const x = v.dots[i];
      const y = v.dots[i + 1];
      if (x < 0 || y < 0 || x > w - 1 || y > h - 1) continue;
      const guess = v.near[Math.round(y) * w + Math.round(x)] * line[0] + line[1];
      if (Math.abs(v.dots[i + 2] - guess) < guess * 0.25) off.push({ u: (x / (w - 1)) * 2 - 1, v: 1 - (y / (h - 1)) * 2, residual: v.dots[i + 2] - guess });
    }
    // What the outlines fix is exact too, and there is plenty of it even on a plain thing. Only not over a hollow
    if (v.edges) for (let i = 0; i < v.edges.length; i += 3) {
      const [x, y, k] = [v.edges[i], v.edges[i + 1], v.edges[i + 2]];
      const guess = v.near[Math.round(y) * w + Math.round(x)] * line[0] + line[1];
      if (k - guess < guess * 0.06 && guess - k < guess * 0.25) off.push({ u: (x / (w - 1)) * 2 - 1, v: 1 - (y / (h - 1)) * 2, residual: k - guess });
    }
    const N = DEPTH_WARP_GRID_N;
    const bend = off.length > 24 ? fitDisparityLattice(off, N, 0.12) : undefined;
    const near = snapDepthToColorSilhouettes(diffuseDepthMap(v.near, v.rgb, w, h, 1), v.rgb, w, h, 1);
    const inverse = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const gy = Math.min(N - 1.001, (y / (h - 1)) * (N - 1));
      const y0 = gy | 0;
      for (let x = 0; x < w; x++) {
        let s = near[y * w + x] * line[0] + line[1];
        if (bend) {
          const gx = Math.min(N - 1.001, (x / (w - 1)) * (N - 1));
          const x0 = gx | 0;
          const q = y0 * N + x0;
          const fx = gx - x0;
          const fy = gy - y0;
          s += (bend[q] * (1 - fx) + bend[q + 1] * fx) * (1 - fy) + (bend[q + N] * (1 - fx) + bend[q + N + 1] * fx) * fy;
        }
        inverse[y * w + x] = Math.max(0.04, s);
      }
    }
    // Test rigs read the AI's own guess back
    if ((globalThis as any).__inv) (globalThis as any).__inv[a] = inverse;
    const others = [...cams.filter((_, i) => i !== a), ...extra];
    // A wide search first, as the guess can be far out, then closer and closer
    const least = deepest(inverse, v, w, h);
    let better = atLeast(inverse, least);
    for (const [reach, stride] of [[3, 4], [1.2, 2], [0.5, 2]]) better = atLeast(measureDepth(cams[a], w, h, better, others, reach, stride) ?? better, least);
    found.push(better);
  }
  return found;
}

/** Second round, for the views listed: a view that started from a poor guess stands out against its neighbours, so start it again from theirs */
export async function measureSecond(
  m: MeasureRequest,
  found: (Float32Array | null)[],
  only: number[],
  onView: (a: number) => Promise<boolean>
): Promise<(Float32Array | null)[]> {
  const { w, h } = m;
  const { cams, extra } = preparePictures(m);
  const out: (Float32Array | null)[] = [];
  for (const a of only) {
    const own = found[a];
    if (!own) {
      out.push(null);
      continue;
    }
    if (!(await onView(a))) return out;
    let better = own;
    const hint = askNeighbours(cams, found, a, w, h, m.views);
    if (hint) {
      const least = deepest(own, m.views[a], w, h);
      const others = [...cams.filter((_, i) => i !== a), ...extra];
      for (const [reach, stride] of [[1.2, 2], [0.5, 2]]) better = atLeast(measureDepth(cams[a], w, h, hint, others, reach, stride) ?? better, least);
    }
    const { valid } = m.views[a];
    out.push(better.map((s, i) => (valid && !valid[i] ? NOTHING : 1 / s)));
  }
  return out;
}

/** Real distances for every view, one after another. Null for a view whose AI depth could not be tied to the scene. */
export async function measureViews(m: MeasureRequest, onStage: (text: string) => Promise<boolean>): Promise<(Float32Array | null)[]> {
  const all = m.views.map((_, i) => i);
  const n = m.views.length;
  const found = await measureFirst(m, all, (a) => onStage(`Measuring true distances, view ${a + 1} of ${n}`));
  if (found.length < n) return [];
  return measureSecond(m, found, all, (a) => onStage(`Comparing views, ${a + 1} of ${n}`));
}

function soft(g: Float32Array, w: number, h: number): Float32Array {
  const o = g.slice();
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      o[i] = (4 * g[i] + 2 * (g[i - 1] + g[i + 1] + g[i - w] + g[i + w]) + g[i - w - 1] + g[i - w + 1] + g[i + w - 1] + g[i + w + 1]) / 16;
    }
  return o;
}

/** What the other views say this one should have seen. Null when they largely agree already. */
function askNeighbours(cams: PosedPicture[], inverse: (Float32Array | null)[], a: number, w: number, h: number, views: MeasureView[]): Float32Array | null {
  const S = 4;
  const W = Math.floor(w / S);
  const H = Math.floor(h / S);
  const A = cams[a];
  const own = inverse[a]!;
  const heard: number[][] = Array.from({ length: W * H }, () => []);
  for (let b = 0; b < cams.length; b++) {
    const g = inverse[b];
    const B = cams[b];
    if (b === a || !g) continue;
    if (A.rot[6] * B.rot[6] + A.rot[7] * B.rot[7] + A.rot[8] * B.rot[8] < 0.55) continue;
    const cell = new Float32Array(W * H);
    const { valid } = views[b];
    for (let y = 4; y < h - 4; y += 2)
      for (let x = 4; x < w - 4; x += 2) {
        const i = y * w + x;
        const k = g[i];
        if (valid && !valid[i]) continue;
        if (Math.abs(g[i + 3] - k) > k * 0.03 || Math.abs(g[i + 3 * w] - k) > k * 0.03) continue;
        const z = 1 / k;
        const p = ((x - (w - 1) / 2) / B.f) * z;
        const q = (((h - 1) / 2 - y) / B.f) * z;
        const X = B.rot[0] * p + B.rot[3] * q - B.rot[6] * z + B.pos[0] - A.pos[0];
        const Y = B.rot[1] * p + B.rot[4] * q - B.rot[7] * z + B.pos[1] - A.pos[1];
        const Z = B.rot[2] * p + B.rot[5] * q - B.rot[8] * z + B.pos[2] - A.pos[2];
        const d = -(A.rot[6] * X + A.rot[7] * Y + A.rot[8] * Z);
        if (d < 0.05) continue;
        const u = ((w - 1) / 2 + (A.f * (A.rot[0] * X + A.rot[1] * Y + A.rot[2] * Z)) / d) / S;
        const v = ((h - 1) / 2 - (A.f * (A.rot[3] * X + A.rot[4] * Y + A.rot[5] * Z)) / d) / S;
        const cx = Math.round(u);
        const cy = Math.round(v);
        if (cx < 0 || cy < 0 || cx >= W || cy >= H) continue;
        const c = cy * W + cx;
        if (1 / d > cell[c]) cell[c] = 1 / d;
      }
    for (let c = 0; c < cell.length; c++) if (cell[c] > 0) heard[c].push(cell[c]);
  }
  const fix = new Float32Array(W * H);
  const sure = new Float32Array(W * H);
  const mineAt = (x: number, y: number) => own[y * S * w + x * S];
  /** Beside the rim of a cup the neighbours may mean the rim, which this view knows already, and not what lies behind it */
  const known = (c: number, v: number): boolean => {
    const x = c % W;
    const y = (c / W) | 0;
    for (let j = Math.max(0, y - 2); j <= Math.min(H - 1, y + 2); j++) for (let i = Math.max(0, x - 2); i <= Math.min(W - 1, x + 2); i++) if (Math.abs(mineAt(i, j) - v) < 0.025 * v) return true;
    return false;
  };
  /** Few pictures look into a hollow, so there the others have nothing to say */
  const inside = (c: number): boolean => {
    const { first } = views[a];
    const x = (c % W) * S;
    const y = ((c / W) | 0) * S;
    return Boolean(first) && own[y * w + x] < (1 - 0.9 * HOLLOW) * read(first!, x, y, w, h);
  };
  let off = 0;
  let all = 0;
  for (let c = 0; c < heard.length; c++) {
    const l = heard[c].sort((p, q) => q - p);
    const mine = own[((c / W) | 0) * S * w + (c % W) * S];
    // The nearest surface at least two of them agree on hides whatever is behind it
    for (let i = 0; i + 1 < l.length; i++) {
      if (l[i] - l[i + 1] > l[i] * 0.02) continue;
      const v = (l[i] + l[i + 1]) / 2;
      if (A.turned && (inside(c) || (Math.abs(v - mine) > 0.04 * mine && known(c, v)))) break;
      fix[c] = v - mine;
      sure[c] = 1;
      all++;
      if (Math.abs(fix[c]) > mine * 0.015) off++;
      break;
    }
  }
  if (all < W * H * 0.1 || off < all * 0.035) return null;
  // Two that agree by chance somewhere inside a cup would spread over all of it. What is really there is seen in many places
  if (A.turned) for (let pass = 0; pass < 2; pass++) {
    const alone: number[] = [];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const c = y * W + x;
      if (!sure[c]) continue;
      let n = 0;
      for (let j = -W; j <= W; j += W) for (let i = -1; i <= 1; i++) if ((i || j) && sure[c + j + i] && Math.abs(fix[c + j + i] - fix[c]) < 0.03 * mineAt(x, y)) n++;
      if (n < 4) alone.push(c);
    }
    for (const c of alone) sure[c] = fix[c] = 0;
  }
  // Fill the gaps from around them
  for (let pass = 0; pass < 12; pass++) {
    const f2 = fix.slice();
    const s2 = sure.slice();
    for (let y = 1; y < H - 1; y++)
      for (let x = 1; x < W - 1; x++) {
        const c = y * W + x;
        if (sure[c] || (A.turned && inside(c))) continue;
        let s = 0;
        let n = 0;
        for (const [j, i, k] of [[c - 1, x - 1, y], [c + 1, x + 1, y], [c - W, x, y - 1], [c + W, x, y + 1]])
          if (sure[j] && (!A.turned || Math.abs(mineAt(i, k) - mineAt(x, y)) < 0.03 * mineAt(x, y))) {
            s += fix[j];
            n++;
          }
        if (n) {
          f2[c] = s / n;
          s2[c] = 1;
        }
      }
    fix.set(f2);
    sure.set(s2);
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let c = Math.min(H - 1, Math.round(y / S)) * W + Math.min(W - 1, Math.round(x / S));
      const o = own[y * w + x];
      if (A.turned) {
        // At an edge the correction for this side of it, not for the other
        let least = Infinity;
        for (let j = (y / S) | 0; j <= Math.min(H - 1, ((y / S) | 0) + 1); j++) for (let i = (x / S) | 0; i <= Math.min(W - 1, ((x / S) | 0) + 1); i++) {
          const e = Math.abs(mineAt(i, j) - o);
          if (e < least) {
            least = e;
            c = j * W + i;
          }
        }
      }
      out[y * w + x] = Math.max(0.03, o + fix[c]);
    }
  return out;
}

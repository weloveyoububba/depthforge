import { strays } from './outlineJudge';
import { checkPair, groupMarks, mapGroups, mapPairs, pairPlan, type HandPair, type HandTrack, type Known, type Places } from './handTrack';
import { matchPictureMarks, type PictureMarks } from './pictureMarks';
import { SMALL_SIDE, type Small } from './itemOutline';
import type { Crossed, Moments, Spot } from './spotTrack';
import { tell } from './log';

/**
 * Works out how an item was turned in the hand, from two kinds of evidence: the spots the AI followed, which are rough but
 * seldom wrong, and classic details, which are exact but easily mixed up on a plain thing with sides that look alike.
 *
 * First the followed spots give stretches of the recording over which the turning is known. After a flip too quick to
 * follow a new stretch begins, and the item's details say how it sits to the others. By then it is roughly known where each
 * detail has to show in every other picture, so details are compared only there. That gives thousands of exact matches, also
 * between the beginning and the end, and everything is solved together once more.
 *
 * Cameras are as in handTrack: a point X is seen at R X + t, looking along +z with y down.
 */
export interface TurnInput {
  /** How many pictures there are */
  count: number;
  spots: Spot[];
  /** When each was taken, in seconds */
  times: number[];
  /** The pictures with classic details, in order, and which of all pictures each is */
  detailed: { at: number; marks: PictureMarks; small: Small }[];
  width: number;
  height: number;
  /** A first idea of the focal length, in pixels */
  f: number;
}

/** Lets the tracking AI look for the spots of one moment in another. Null when it can't */
export type Across = (moments: Moments) => Promise<Crossed | null>;

type V3 = [number, number, number];
/** X in the one = size * (turn X in the other) + shift */
interface Fit {
  size: number;
  turn: Float64Array;
  shift: V3;
}

const mid = (a: number[], at = 0.5): number => (a.length ? a.slice().sort((p, q) => p - q)[Math.min(a.length - 1, Math.floor(a.length * at))] : 0);
const times = (m: ArrayLike<number>, v: ArrayLike<number>, o = 0): V3 => [
  m[o] * v[0] + m[o + 1] * v[1] + m[o + 2] * v[2],
  m[o + 3] * v[0] + m[o + 4] * v[1] + m[o + 5] * v[2],
  m[o + 6] * v[0] + m[o + 7] * v[1] + m[o + 8] * v[2],
];
const timesT = (m: ArrayLike<number>, v: ArrayLike<number>, o = 0): V3 => [
  m[o] * v[0] + m[o + 3] * v[1] + m[o + 6] * v[2],
  m[o + 1] * v[0] + m[o + 4] * v[1] + m[o + 7] * v[2],
  m[o + 2] * v[0] + m[o + 5] * v[1] + m[o + 8] * v[2],
];
const less = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const long = (a: V3): number => Math.sqrt(dot(a, a));
const unit = (a: V3): V3 => {
  const l = long(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const put = (f: Fit, x: V3): V3 => {
  const y = times(f.turn, x);
  return [f.size * y[0] + f.shift[0], f.size * y[1] + f.shift[1], f.size * y[2] + f.shift[2]];
};

/** Same numbers every time, so a scan always gives the same result */
function dice(seed: number): (n: number) => number {
  let s = seed;
  return (n) => {
    s = (s * 48271) % 2147483647;
    return s % n;
  };
}

/** The item's middle and size in a solved stretch */
function extent(track: HandTrack): { middle: V3; radius: number } {
  const p: V3[] = [];
  for (let i = 0; i < track.points.length; i += 3) p.push([track.points[i], track.points[i + 1], track.points[i + 2]]);
  const middle = [0, 1, 2].map((c) => mid(p.map((q) => q[c]))) as V3;
  return { middle, radius: mid(p.map((q) => long(less(q, middle))), 0.85) };
}

/** What a picture with details knows once it is placed */
interface Sight {
  at: number;
  marks: PictureMarks;
  small: Small;
  /** Where each detail is on the item, from the solved points around it. NaN where none is near */
  place: Float64Array;
  /** The same for any spot of the picture */
  spot: (x: number, y: number) => V3 | null;
  /** Direction from the item to the phone, as the item sees it */
  from: V3;
  /** Pixels per unit of length at the item */
  scale: number;
}

/** Where on the item a spot of one picture is, going by the solved points around it. Null where none is near */
function placeIn(input: TurnInput, track: HandTrack, at: number, middle: V3, radius: number): { spot: (x: number, y: number) => V3 | null; scale: number; from: V3 } | null {
  const cx = input.width / 2 - 0.5;
  const cy = input.height / 2 - 0.5;
  const { R, t, f } = track;
  const shift = [t[at * 3], t[at * 3 + 1], t[at * 3 + 2]] as V3;
  const depth = times(R, middle, at * 9)[2] + shift[2];
  if (!track.placed[at] || !(depth > 0)) return null;
  const eye = timesT(R, shift, at * 9).map((v) => -v) as V3;
  const scale = f / depth;
  const seen = track.seen[at];
  const reach = (0.4 * radius * scale) ** 2;
  const spot = (x: number, y: number): V3 | null => {
    // The nearest few solved points say how far away it is
    const near = [Infinity, Infinity, Infinity, Infinity];
    const inv = [0, 0, 0, 0];
    for (let q = 0; q < seen.length; q += 4) {
      const d = (seen[q] - x) ** 2 + (seen[q + 1] - y) ** 2;
      if (d >= near[3] || d > reach) continue;
      let k = 3;
      for (; k > 0 && near[k - 1] > d; k--) {
        near[k] = near[k - 1];
        inv[k] = inv[k - 1];
      }
      near[k] = d;
      inv[k] = seen[q + 2];
    }
    let w = 0;
    let s = 0;
    for (let k = 0; k < 4; k++) if (near[k] < Infinity) {
      const g = 1 / (near[k] + 4);
      w += g;
      s += g * inv[k];
    }
    if (!(s > 0)) return null;
    const z = w / s;
    return timesT(R, [((x - cx) / f) * z - shift[0], ((y - cy) / f) * z - shift[1], z - shift[2]], at * 9);
  };
  return { spot, scale, from: unit(less(eye, middle)) };
}

function sights(input: TurnInput, track: HandTrack): Sight[] {
  const { middle, radius } = extent(track);
  const out: Sight[] = [];
  for (const { at, marks, small } of input.detailed) {
    const here = placeIn(input, track, at, middle, radius);
    if (!here) continue;
    const place = new Float64Array(marks.n * 3).fill(NaN);
    for (let i = 0; i < marks.n; i++) {
      const X = here.spot(marks.xy[i * 2], marks.xy[i * 2 + 1]);
      if (X) place.set(X, i * 3);
    }
    out.push({ at, marks, small, place, ...here });
  }
  return out;
}

const UNIT = 512 * 512;
function alike(a: Uint8Array, i: number, b: Uint8Array, j: number): number {
  let s = 0;
  const p = i * 128;
  const q = j * 128;
  for (let k = 0; k < 128; k += 4) s += a[p + k] * b[q + k] + a[p + k + 1] * b[q + k + 1] + a[p + k + 2] * b[q + k + 2] + a[p + k + 3] * b[q + k + 3];
  return s;
}

/** Details of A found again in B, looked for only where they must be by now. `share`: how far off that may be, as a part of the item */
function compare(A: Sight, B: Sight, track: HandTrack, cx: number, cy: number, radius: number, share: number): Int32Array {
  const { R, t, f } = track;
  const o = B.at * 9;
  const r = Math.max(5, share * 2 * radius * B.scale);
  const cell = r;
  const grid = new Map<number, number[]>();
  const key = (x: number, y: number) => Math.floor(y / cell) * 4096 + Math.floor(x / cell);
  for (let j = 0; j < B.marks.n; j++) {
    const k = key(B.marks.xy[j * 2], B.marks.xy[j * 2 + 1]);
    const g = grid.get(k);
    if (g) g.push(j);
    else grid.set(k, [j]);
  }
  const best = new Int32Array(B.marks.n).fill(-1);
  const how = new Float64Array(B.marks.n);
  const found: [number, number, number, number][] = [];
  const oa = A.at * 9;
  const sight = (X: ArrayLike<number>): V3 => {
    const c = times(R, X, o);
    const z = c[2] + t[B.at * 3 + 2];
    return [cx + (f * (c[0] + t[B.at * 3])) / z, cy + (f * (c[1] + t[B.at * 3 + 1])) / z, z];
  };
  for (let i = 0; i < A.marks.n; i++) {
    const X = A.place.subarray(i * 3, i * 3 + 3);
    if (X[0] !== X[0]) continue;
    const [x, y, z] = sight(X);
    if (!(z > 0)) continue;
    // A step along the detail's own direction shows how it is turned over there
    const th = A.marks.angle[i];
    const step = timesT(R, [Math.cos(th), Math.sin(th), 0], oa);
    const e = (0.1 * radius) / 1;
    const [x2, y2] = sight([X[0] + step[0] * e, X[1] + step[1] * e, X[2] + step[2] * e]);
    const turned = Math.atan2(y2 - y, x2 - x);
    let top = 0;
    let second = 0;
    let at = -1;
    for (let gy = -1; gy <= 1; gy++) for (let gx = -1; gx <= 1; gx++) for (const j of grid.get(key(x + gx * cell, y + gy * cell)) ?? []) {
      const u = B.marks.xy[j * 2];
      const v = B.marks.xy[j * 2 + 1];
      if ((u - x) ** 2 + (v - y) ** 2 > r * r) continue;
      let a = B.marks.angle[j] - turned;
      a -= Math.round(a / (2 * Math.PI)) * 2 * Math.PI;
      if (Math.abs(a) > 0.6) continue;
      const big = (B.marks.size[j] / A.marks.size[i]) * (A.scale / B.scale);
      if (big > 1.9 || big < 1 / 1.9) continue;
      const s = alike(A.marks.look, i, B.marks.look, j);
      if (s > top) {
        if (at < 0 || Math.abs(B.marks.xy[at * 2] - u) > 2 || Math.abs(B.marks.xy[at * 2 + 1] - v) > 2) second = top;
        top = s;
        at = j;
      } else if (s > second && (Math.abs(B.marks.xy[at * 2] - u) > 2 || Math.abs(B.marks.xy[at * 2 + 1] - v) > 2)) second = s;
    }
    if (at < 0) continue;
    const d1 = Math.acos(Math.min(1, top / UNIT));
    if (d1 > 0.72 || (second > 0 && d1 > 0.88 * Math.acos(Math.min(1, second / UNIT)))) continue;
    if (top <= how[at]) continue;
    how[at] = top;
    best[at] = i;
    found.push([i, at, B.marks.xy[at * 2] - x, B.marks.xy[at * 2 + 1] - y]);
  }
  const good = found.filter(([i, j]) => best[j] === i);
  if (good.length < 6) return new Int32Array(0);
  // They are all off by about the same: what is off differently is another detail that looks alike
  const dx = mid(good.map((g) => g[2]));
  const dy = mid(good.map((g) => g[3]));
  const room = Math.max(3, r * 0.4);
  return Int32Array.from(good.filter((g) => Math.hypot(g[2] - dx, g[3] - dy) < room).flatMap((g) => [g[0], g[1]]));
}

/** Compares every picture with those that see the item from about the same side: its neighbours, and others from another time */
export function compareAll(input: TurnInput, track: HandTrack, share: number): HandPair[] {
  const all = sights(input, track);
  const { radius } = extent(track);
  const cx = input.width / 2 - 0.5;
  const cy = input.height / 2 - 0.5;
  const which = new Map(input.detailed.map((d, i) => [d.at, i]));
  const out: HandPair[] = [];
  const done = new Set<number>();
  const add = (i: number, j: number) => {
    const [a, b] = i < j ? [i, j] : [j, i];
    if (a === b || done.has(a * 4096 + b)) return;
    done.add(a * 4096 + b);
    const marks = compare(all[a], all[b], track, cx, cy, radius, share);
    if (marks.length >= 16) out.push({ a: which.get(all[a].at)!, b: which.get(all[b].at)!, marks, R: new Float64Array(9), t: [0, 0, 0], angle: 0 });
  };
  for (let i = 0; i < all.length; i++) {
    for (const g of [1, 2, 3, 5]) if (i + g < all.length && dot(all[i].from, all[i + g].from) > 0.82) add(i, i + g);
    const others = all
      .map((s, j) => ({ j, near: dot(s.from, all[i].from) }))
      .filter((s) => Math.abs(s.j - i) > 6 && s.near > 0.87)
      .sort((a, b) => b.near - a.near);
    const taken: number[] = [];
    for (const { j } of others) {
      if (taken.length >= 5) break;
      if (taken.every((k) => Math.abs(k - j) > 4)) {
        taken.push(j);
        add(i, j);
      }
    }
  }
  return out;
}

/** The turn that brings b to a best, from sums of b times a (3 x 3) */
function bestTurn(H: Float64Array): Float64Array {
  const [a, b, c, d, e, f, g, h, i] = H;
  const N = [
    [a + e + i, f - h, g - c, b - d],
    [f - h, a - e - i, b + d, g + c],
    [g - c, b + d, e - a - i, f + h],
    [b - d, g + c, f + h, i - a - e],
  ];
  // The largest answer of a small symmetric table: shift it so that one is the farthest from zero, then repeat
  const shift = Math.max(...N.map((r) => r.reduce((s, v) => s + Math.abs(v), 0))) || 1;
  let q = [1, 0.01, 0.02, 0.03];
  for (let it = 0; it < 80; it++) {
    const p = N.map((r, k) => r.reduce((s, v, m) => s + v * q[m], 0) + shift * q[k]);
    const l = Math.hypot(...p);
    q = p.map((v) => v / l);
  }
  const [w, x, y, z] = q;
  return Float64Array.of(
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
  );
}

function fitOf(a: V3[], b: V3[]): Fit | null {
  const n = a.length;
  const m = (p: V3[]): V3 => [0, 1, 2].map((c) => p.reduce((s, q) => s + q[c], 0) / n) as V3;
  const ma = m(a);
  const mb = m(b);
  const H = new Float64Array(9);
  let sa = 0;
  let sb = 0;
  for (let i = 0; i < n; i++) {
    const p = less(a[i], ma);
    const q = less(b[i], mb);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) H[r * 3 + c] += q[r] * p[c];
    sa += dot(p, p);
    sb += dot(q, q);
  }
  if (!(sa > 0 && sb > 0)) return null;
  const turn = bestTurn(H);
  const size = Math.sqrt(sa / sb);
  const y = times(turn, mb);
  return { size, turn, shift: [ma[0] - size * y[0], ma[1] - size * y[1], ma[2] - size * y[2]] };
}

/**
 * Whether the pictures of B look like those of A if this is how the two sit to each other: -1 to 1, or null when no side
 * is seen in both. An item whose sides have the same shape can fit in several ways, but only one shows the label where it is.
 */
/** A small picture without its light and shade: only what stands out from its surroundings on the item */
const flat = new WeakMap<Small, Float32Array>();
function flattened(s: Small): Float32Array {
  const have = flat.get(s);
  if (have) return have;
  const n = SMALL_SIDE;
  const reach = 6;
  const out = new Float32Array(n * n * 3);
  // Sums over everything up and to the left make any square's average quick
  const sum = new Float64Array((n + 1) * (n + 1) * 4);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let c = 0; c < 4; c++) {
    const q = (y * n + x) * 4;
    const v = s.data[q + 3] ? (c < 3 ? s.data[q + c] : 1) : 0;
    sum[((y + 1) * (n + 1) + x + 1) * 4 + c] = v + sum[(y * (n + 1) + x + 1) * 4 + c] + sum[((y + 1) * (n + 1) + x) * 4 + c] - sum[(y * (n + 1) + x) * 4 + c];
  }
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const q = (y * n + x) * 4;
    if (!s.data[q + 3]) continue;
    const x0 = Math.max(0, x - reach), x1 = Math.min(n, x + reach + 1), y0 = Math.max(0, y - reach), y1 = Math.min(n, y + reach + 1);
    const at = (c: number) => sum[(y1 * (n + 1) + x1) * 4 + c] - sum[(y0 * (n + 1) + x1) * 4 + c] - sum[(y1 * (n + 1) + x0) * 4 + c] + sum[(y0 * (n + 1) + x0) * 4 + c];
    const w = at(3);
    for (let c = 0; c < 3; c++) out[(y * n + x) * 3 + c] = s.data[q + c] - at(c) / w;
  }
  flat.set(s, out);
  return out;
}

function sameLook(sa: Sight[], A: HandTrack, sb: Sight[], f: Fit, cx: number, cy: number): number | null {
  const scores: number[] = [];
  for (const j of sb) {
    const from = times(f.turn, j.from);
    const near = sa.map((i) => ({ i, d: dot(i.from, from) })).filter((q) => q.d > 0.9).sort((p, q) => q.d - p.d).slice(0, 2);
    for (const { i } of near) {
      const fa = flattened(i.small);
      const fb = flattened(j.small);
      let ab = 0;
      let aa = 0;
      let bb = 0;
      let used = 0;
      let missed = 0;
      for (let y = 1; y < SMALL_SIDE; y += 2)
        for (let x = 1; x < SMALL_SIDE; x += 2) {
          const q = (y * SMALL_SIDE + x) * 4;
          if (!j.small.data[q + 3]) continue;
          const X = j.spot(j.small.x + ((x + 0.5) / SMALL_SIDE) * j.small.side, j.small.y + ((y + 0.5) / SMALL_SIDE) * j.small.side);
          if (!X) continue;
          const c = times(A.R, put(f, X), i.at * 9);
          const z = c[2] + A.t[i.at * 3 + 2];
          const u = Math.floor(((cx + (A.f * (c[0] + A.t[i.at * 3])) / z - i.small.x) / i.small.side) * SMALL_SIDE);
          const v = Math.floor(((cy + (A.f * (c[1] + A.t[i.at * 3 + 1])) / z - i.small.y) / i.small.side) * SMALL_SIDE);
          const o = (v * SMALL_SIDE + u) * 4;
          if (!(z > 0) || u < 0 || v < 0 || u >= SMALL_SIDE || v >= SMALL_SIDE || !i.small.data[o + 3]) {
            missed++;
            continue;
          }
          used++;
          for (let k = 0; k < 3; k++) {
            const p = fa[(o >> 2) * 3 + k];
            const w = fb[(q >> 2) * 3 + k];
            ab += p * w;
            aa += p * p;
            bb += w * w;
          }
        }
      if (used < 60 || missed > used) continue;
      scores.push(ab / Math.sqrt(aa * bb + 1));
    }
  }
  return scores.length < 3 ? null : scores.reduce((s, v) => s + v, 0) / scores.length;
}

/** How far an item is usually turned within a moment, in radians: a jerk, and so much per second */
const JERK = 0.35;
const PACE = 2;
/** Beyond this many seconds a gap says nothing any more */
const LONG = 1.5;
/**
 * How believable the jump between two stretches is, 0 to 1. Where one ends the other begins a moment later, and in that moment
 * the item can't have turned far. That tells apart sides of the same shape. 1 when they don't follow each other.
 */
function believable(input: TurnInput, A: HandTrack, B: HandTrack, f: Fit): number {
  let worth = 1;
  const first = B.placed.indexOf(true);
  const last = B.placed.lastIndexOf(true);
  for (const [b, step] of [[first, -1], [last, 1]]) {
    let a = b + step;
    while (a >= 0 && a < input.count && !A.placed[a] && Math.abs(input.times[a] - input.times[b]) < LONG) a += step;
    if (a < 0 || a >= input.count || !A.placed[a]) continue;
    const gap = Math.abs(input.times[a] - input.times[b]);
    if (gap > LONG) continue;
    // The trace of one turn undone by the other
    let trace = 0;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      let m = 0;
      for (let q = 0; q < 3; q++) m += B.R[b * 9 + r * 3 + q] * f.turn[c * 3 + q];
      trace += m * A.R[a * 9 + r * 3 + c];
    }
    const jump = Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2)));
    worth *= 1 / (1 + (jump / (JERK + PACE * gap)) ** 2);
  }
  return worth;
}

/** One spot as both stretches know it: its place in each, and one picture of each that shows it */
interface Link {
  a: V3;
  b: V3;
  /** Picture, place in it, and pixels per unit of length there */
  i: number;
  ix: number;
  iy: number;
  is: number;
  j: number;
  jx: number;
  jy: number;
  js: number;
  /** Which comparison it comes from */
  pair: number;
}

/** The places in both stretches of spots the AI carried between picture a, in stretch A, and picture b, in stretch B */
function linked(input: TurnInput, A: HandTrack, B: HandTrack, a0: number, b0: number, spots: Spot[]): Link[] {
  const out: Link[] = [];
  const side = (T: HandTrack, by: number) => {
    const { middle, radius } = extent(T);
    const known = new Map<number, ReturnType<typeof placeIn>>();
    return (s: Spot): { X: V3; c: number; x: number; y: number; s: number } | null => {
      // The few pictures nearest to the moment itself, as each is off a little
      const list = s.at.map((c, q) => ({ c, q })).filter(({ c }) => T.placed[c] && Math.abs(c - by) < 16).sort((p, q) => Math.abs(p.c - by) - Math.abs(q.c - by)).slice(0, 3);
      const X: V3[] = [];
      for (const { c, q } of list) {
        if (!known.has(c)) known.set(c, placeIn(input, T, c, middle, radius));
        const x = known.get(c)?.spot(s.xy[q * 2], s.xy[q * 2 + 1]);
        if (x) X.push(x);
      }
      const { c, q } = list[0] ?? {};
      if (!X.length || c === undefined || q === undefined || !known.get(c)) return null;
      return { X: [0, 1, 2].map((k) => X.reduce((v, x) => v + x[k], 0) / X.length) as V3, c, x: s.xy[q * 2], y: s.xy[q * 2 + 1], s: known.get(c)!.scale };
    };
  };
  const inA = side(A, a0);
  const inB = side(B, b0);
  for (const s of spots) {
    const a = inA(s);
    const b = a && inB(s);
    if (a && b) out.push({ a: a.X, b: b.X, i: a.c, ix: a.x, iy: a.y, is: a.s, j: b.c, jx: b.x, jy: b.y, js: b.s, pair: -1 });
  }
  return out;
}

/**
 * Followed spots that were seen on both sides of a gap between the stretches. Few where the item was flipped, but found by
 * the AI in one go. The vague ones count here as well: over a few pictures they don't fall behind by much.
 */
function carried(input: TurnInput, A: HandTrack, B: HandTrack, spots: Spot[]): Link[] {
  return gapsOf(input, A, B, LONG).flatMap(({ a, b }, k) => {
    const near = (s: Spot, T: HandTrack, by: number) => s.at.some((c) => T.placed[c] && Math.abs(c - by) < 16);
    return linked(input, A, B, a, b, spots.filter((s) => near(s, A, a) && near(s, B, b))).map((l) => ({ ...l, pair: -1 - k }));
  });
}

/** Details found again between pictures of the two */
function shared(sa: Sight[], sb: Sight[]): Link[] {
  const out: Link[] = [];
  let pair = 0;
  for (const i of sa) for (const j of sb) {
    const m = matchPictureMarks(i.marks, j.marks);
    const own: Link[] = [];
    for (let q = 0; q < m.length; q += 2) {
      const a = Array.from(i.place.subarray(m[q] * 3, m[q] * 3 + 3)) as V3;
      const b = Array.from(j.place.subarray(m[q + 1] * 3, m[q + 1] * 3 + 3)) as V3;
      if (a[0] !== a[0] || b[0] !== b[0]) continue;
      own.push({ a, b, i: i.at, ix: i.marks.xy[m[q] * 2], iy: i.marks.xy[m[q] * 2 + 1], is: i.scale, j: j.at, jx: j.marks.xy[m[q + 1] * 2], jy: j.marks.xy[m[q + 1] * 2 + 1], js: j.scale, pair });
    }
    if (own.length < 6) continue;
    pair++;
    out.push(...own);
  }
  return out;
}

interface Idea {
  f: Fit;
  /** Links that agree, and on how many different places of the item */
  n: number;
  cells: number;
  pairs: number;
  /** Cells, less where the item would have had to jump */
  worth: number;
}

/** The angle between two ways of joining */
const apart = (p: Fit, q: Fit): number => {
  let s = 0;
  for (let k = 0; k < 9; k++) s += p.turn[k] * q.turn[k];
  return Math.acos(Math.max(-1, Math.min(1, (s - 1) / 2)));
};

/** The ways the two stretches can sit to each other that most of these links agree on, best first */
function ideasFor(input: TurnInput, A: HandTrack, B: HandTrack, links: Link[]): Idea[] {
  if (links.length < 8) return [];
  const ra = extent(A).radius;
  const rb = extent(B).radius;
  const cx = input.width / 2 - 0.5;
  const cy = input.height / 2 - 0.5;
  const off = (T: HandTrack, c: number, x: number, y: number, X: V3): number => {
    const p = times(T.R, X, c * 9);
    const z = p[2] + T.t[c * 3 + 2];
    if (!(z > 0)) return Infinity;
    return Math.hypot(cx + (T.f * (p[0] + T.t[c * 3])) / z - x, cy + (T.f * (p[1] + T.t[c * 3 + 1])) / z - y);
  };
  const back = (f: Fit, x: V3): V3 => {
    const y = timesT(f.turn, less(x, f.shift));
    return [y[0] / f.size, y[1] / f.size, y[2] / f.size];
  };
  const fits = (f: Fit, l: Link): boolean => {
    const x = put(f, l.b);
    if (long(less(x, l.a)) > 0.22 * ra) return false;
    return off(A, l.i, l.ix, l.iy, x) < 0.07 * ra * l.is && off(B, l.j, l.jx, l.jy, back(f, l.a)) < 0.07 * rb * l.js;
  };
  /** Many links of one and the same spot count once */
  const support = (f: Fit): { cells: number; use: Link[] } => {
    const use = links.filter((l) => fits(f, l));
    const step = 0.08 * ra;
    return { cells: new Set(use.map((l) => l.a.map((v) => Math.round(v / step)).join())).size, use };
  };
  const groups = new Map<number, Link[]>();
  for (const l of links) groups.set(l.pair, [...(groups.get(l.pair) ?? []), l]);
  // Spots that were carried across together are tried as one group too
  const carriedOnes = links.filter((l) => l.pair < 0);
  const sets = [...groups.values()].sort((p, q) => q.length - p.length).slice(0, 80);
  if (carriedOnes.length >= 6) for (let k = 0; k < 6; k++) sets.unshift(carriedOnes);
  const some = links.length > 900 ? links.filter((_, i) => i % Math.ceil(links.length / 900) === 0) : links;
  const roll = dice(links.length * 31 + 5);
  const found: { f: Fit; n: number }[] = [];
  for (const own of sets)
    for (let k = 0; k < 60 && own.length > 2; k++) {
      const p = [own[roll(own.length)], own[roll(own.length)], own[roll(own.length)]];
      if (p[0] === p[1] || p[0] === p[2] || p[1] === p[2]) continue;
      if (long(cross(less(p[1].a, p[0].a), less(p[2].a, p[0].a))) < 0.04 * ra * ra) continue;
      const f = fitOf(p.map((l) => l.a), p.map((l) => l.b));
      if (!f) continue;
      const grown = (f.size * rb) / ra;
      if (grown < 0.4 || grown > 2.5 || !p.every((l) => fits(f, l))) continue;
      let n = 0;
      for (const l of some) if (fits(f, l)) n++;
      // Without a jump first, so the right one is not crowded out by many that look alike
      found.push({ f, n: n * (0.25 + 0.75 * believable(input, A, B, f)) });
    }
  found.sort((a, b) => b.n - a.n);
  const kept: { f: Fit; cells: number; use: Link[] }[] = [];
  for (const { f } of found.slice(0, 80)) {
    if (kept.length >= 8) break;
    if (kept.some((k) => apart(k.f, f) < 0.3)) continue;
    let best = f;
    let s = support(f);
    for (let it = 0; it < 4; it++) {
      if (s.use.length < 6) break;
      const next = fitOf(s.use.map((l) => l.a), s.use.map((l) => l.b));
      if (!next) break;
      const t = support(next);
      if (t.cells < s.cells) break;
      best = next;
      s = t;
    }
    // Two ideas can settle on the same answer
    if (!kept.some((k) => apart(k.f, best) < 0.3)) kept.push({ f: best, ...s });
  }
  return kept
    .map((k) => ({ f: k.f, n: k.use.length, cells: k.cells, pairs: new Set(k.use.map((l) => l.pair)).size, worth: k.cells * believable(input, A, B, k.f) }))
    .sort((p, q) => q.worth - p.worth);
}

/** Two stretches follow right after each other when no more than this lies between them, in seconds */
const NEXT = 0.45;

/** The gaps between two stretches that are at most `most` seconds long: the last picture before and the first after, as in A and in B */
function gapsOf(input: TurnInput, A: HandTrack, B: HandTrack, most: number): { a: number; b: number }[] {
  const out: { a: number; b: number }[] = [];
  B.placed.forEach((v, b) => {
    if (!v) return;
    for (const step of [-1, 1]) {
      let a = b + step;
      if (B.placed[a]) continue;
      while (a >= 0 && a < input.count && !A.placed[a] && !B.placed[a]) a += step;
      if (A.placed[a] && Math.abs(input.times[a] - input.times[b]) <= most) out.push({ a, b });
    }
  });
  return out.sort((p, q) => Math.abs(input.times[p.a] - input.times[p.b]) - Math.abs(input.times[q.a] - input.times[q.b]));
}

/** How far the item is tilted within picture b compared with picture a, when both are placed in the same item */
function tilt(Ra: ArrayLike<number>, a: number, Rb: ArrayLike<number>, b: number): number {
  const m = (r: number, c: number) => Rb[b * 9 + r * 3] * Ra[a * 9 + c * 3] + Rb[b * 9 + r * 3 + 1] * Ra[a * 9 + c * 3 + 1] + Rb[b * 9 + r * 3 + 2] * Ra[a * 9 + c * 3 + 2];
  return Math.atan2(m(1, 0) - m(0, 1), m(0, 0) + m(1, 1));
}

/** With more than this of its outlines outside the shape that the others leave, a stretch was joined the wrong way. Right ones stay below 0.03 */
const STRAY = 0.07;
/** How much of stretch B's outlines lies outside the shape that the outlines of A leave, when it is joined like this. 0 when that can't be told */
function misfit(input: TurnInput, A: HandTrack, B: HandTrack, f: Fit | null): number {
  const m = f ? moved(B, f) : B;
  const R = A.R.slice();
  const t = A.t.slice();
  const placed = A.placed.slice();
  B.placed.forEach((v, i) => {
    if (!v || placed[i]) return;
    placed[i] = true;
    R.set(m.R.subarray(i * 9, i * 9 + 9), i * 9);
    t.set(m.t.subarray(i * 3, i * 3 + 3), i * 3);
  });
  const off = strays(input.detailed, { ...A, R, t, placed }, input.width, input.height, (at) => A.placed[at], (at) => placed[at] && !A.placed[at]);
  return mid([...off].filter((v) => !Number.isNaN(v)));
}

interface Joined {
  f: Fit;
  /** What the AI carried across for it, to be used in solving as well */
  spots: Spot[];
  /** Beyond doubt; otherwise better stretches go first, as every one that is in place makes the others clearer */
  sure: boolean;
  /** So many spots were followed from the one into the other that the outlines have no say */
  certain?: boolean;
  worth: number;
}

/** Of its spots the AI finds two in three again on the same side in the same light, but hardly ever half on a side that only looks alike */
const FOUND = 0.45;

/**
 * How the item sits in stretch B compared with stretch A. Null when that isn't clear: a stretch that is left out costs a
 * few pictures, but one that is joined the wrong way spoils everything.
 */
export async function join(input: TurnInput, every: Spot[], A: HandTrack, B: HandTrack, across?: Across): Promise<Joined | null> {
  const cx = input.width / 2 - 0.5;
  const cy = input.height / 2 - 0.5;
  const name = `${A.placed.indexOf(true)}-${A.placed.lastIndexOf(true)} with ${B.placed.indexOf(true)}-${B.placed.lastIndexOf(true)}`;
  const note = (what: string, l: Idea[]) => tell(`  join ${name}, ${what}: ${l.slice(0, 5).map((k) => `${k.n} on ${k.cells} cells ${(k.worth / Math.max(1, k.cells)).toFixed(2)}`).join(', ')}`);
  /** What the AI says about two moments, a in A and b in B, that would show the same side */
  const look = async (a: number, b: number, turn: number, off: number): Promise<(Crossed & { ideas: Idea[] }) | null> => {
    // The pictures up to the first and on from the second are used, so what was filmed first goes first
    const got = await across!(a < b ? { a, b, turn } : { a: b, b: a, turn: -turn });
    if (!got) return null;
    const links = linked(input, A, B, a, b, got.spots);
    const ideas = ideasFor(input, A, B, links);
    note(`maybe ${a} and ${b}, ${off.toFixed(0)} degrees off, tilted ${((turn * 180) / Math.PI).toFixed(0)}: ${got.spots.length} of ${got.of} spots across, ${links.length} known`, ideas);
    return { ...got, ideas };
  };
  // --- details that show up in both
  const all = [sights(input, A), sights(input, B)];
  const spots = carried(input, A, B, every);
  const edges = gapsOf(input, A, B, NEXT);
  const found: Idea[] = [];
  if (edges.length) {
    // Right after each other both show the same side around that moment, so what was filmed then is compared first
    const time = (i: number) => input.times[i];
    const near = (s: Sight[]) => s.filter((v) => edges.some((e) => Math.abs(time(v.at) - (time(e.a) + time(e.b)) / 2) < 1.6)).filter((_, i, l) => i % Math.max(1, Math.ceil(l.length / 16)) === 0);
    const ideas = ideasFor(input, A, B, [...spots, ...shared(near(all[0]), near(all[1]))]);
    note(`around the moment, ${spots.length} spots carried across`, ideas);
    const [best, next] = ideas;
    if (best && best.n >= 40 && best.cells >= 12 && best.worth > 0.5 * best.cells && (!next || next.worth < 0.5 * best.worth)) return { f: best.f, spots: [], sure: true, certain: true, worth: best.worth };
    found.push(...ideas.filter((k) => k.cells >= 9 && k.worth > 0.3 * k.cells));
  }
  const thin = (s: Sight[], most: number) => s.filter((_, i) => i % Math.max(1, Math.ceil(s.length / most)) === 0);
  const sa = thin(all[0], 44);
  const sb = thin(all[1], 26);
  const wide = ideasFor(input, A, B, [...spots, ...shared(sa, sb)]);
  note('everywhere', wide);
  found.push(...wide.filter((k) => k.cells >= (edges.length ? 14 : 20) && k.pairs >= 3 && k.worth > (edges.length ? 0.1 : 0.08) * k.cells));
  found.sort((p, q) => q.worth - p.worth);
  let ways = found.filter((k, i) => found.slice(0, i).every((w) => apart(w.f, k.f) > 0.35));
  // The outlines of both must belong to one shape
  ways = ways.slice(0, 8).filter((w) => {
    const off = misfit(input, A, B, w.f);
    if (off >= STRAY) tell(`  join ${name}: a way with ${w.n} spots on ${w.cells} cells is out, ${(off * 100).toFixed(0)}% of its outlines lie outside`);
    return off < STRAY;
  });

  // --- if a way is right, there are two moments of A and B that show the same side, and the AI finds its spots again
  if (across) {
    const close = gapsOf(input, A, B, LONG).length > 0;
    const proven: Joined[] = [];
    const wrong = new Set<Idea>();
    for (const way of ways.slice(0, 4)) {
      let top = 0;
      let best: { a: Sight; b: Sight; off: number } | null = null;
      for (const a of all[0]) for (const b of all[1]) {
        const off = Math.acos(Math.max(-1, Math.min(1, dot(a.from, times(way.f.turn, b.from)))));
        const v = Math.exp(-((off / 0.2) ** 2)) * Math.sqrt(a.marks.n * b.marks.n);
        if (v > top) {
          top = v;
          best = { a, b, off };
        }
      }
      // Seen from too different sides nothing can be said
      if (!best || best.off > 0.44) continue;
      const turn = tilt(A.R, best.a.at, moved(B, way.f).R, best.b.at);
      const seen = await look(best.a.at, best.b.at, turn, (best.off * 180) / Math.PI);
      if (!seen) continue;
      const enough = Math.max(24, FOUND * seen.of);
      const same = seen.ideas.find((k) => apart(k.f, way.f) < 0.45);
      const jump = same ? same.worth / Math.max(1, same.cells) : 0;
      // Fewer will do when the item would also be where it was a moment ago
      if (same && same.cells >= 10 && (same.n >= enough || (close && same.n >= 24 && same.n * jump >= 15))) proven.push({ f: same.f, spots: seen.spots, sure: true, worth: same.n * jump });
      // In quite another light even the right side is not found again, so that proves nothing
      else if (seen.spots.length < FOUND * seen.of && best.off < 0.2 && Math.abs(turn) < 0.7) wrong.add(way);
    }
    proven.sort((p, q) => q.worth - p.worth);
    if (proven.length && (proven.length === 1 || proven[1].worth < 0.7 * proven[0].worth)) return proven[0];
    ways = ways.filter((w) => !wrong.has(w));
  }
  const good = ways.filter((k) => k.worth > (edges.length ? 0.25 : 0.12) * k.cells);
  if (!good.length) return null;
  const [best, next] = good;
  if (!next || next.worth < best.worth * 0.65) return { f: best.f, spots: [], sure: false, worth: best.worth };
  // Several ways fit about as well: the pictures themselves decide, if they can
  const looks = good.filter((r) => r.worth > best.worth * 0.65).map((r) => ({ ...r, look: sameLook(sa, A, sb, r.f, cx, cy) ?? -1 })).sort((p, q) => q.look - p.look);
  tell(`  looks ${looks.map((l) => l.look.toFixed(2)).join(', ')}`);
  return looks[0].look - looks[1].look > 0.15 ? { f: looks[0].f, spots: [], sure: false, worth: looks[0].worth } : null;
}

/** Two moments that show the same details, and the turn that brings those of b onto those of a: how far it went astray between them */
interface Closure {
  a: number;
  b: number;
  turn: Float64Array;
  n: number;
}

/** Further astray than this it is another side that only looks alike */
const ASTRAY = 1;

/**
 * A plain side gives little to go by, and while it goes past the turning can be a little too small in every picture. Within a
 * full turn that adds up, and what was seen at the beginning comes round in the wrong place. Here such details are found.
 */
function closuresOf(input: TurnInput, track: HandTrack): Closure[] {
  const { radius } = extent(track);
  const all = sights(input, track);
  const step = Math.max(1, Math.ceil(all.length / 48));
  const some: Sight[] = [];
  for (let i = 0; i < all.length; i += step) some.push(all.slice(i, i + step).reduce((p, q) => (q.marks.n > p.marks.n ? q : p)));
  const out: Closure[] = [];
  const roll = dice(some.length * 17 + 3);
  some.forEach((A, i) => {
    for (const B of some.slice(i + 1)) {
      // Too soon after each other to go astray, or too far apart to show the same even if it did
      if (Math.abs(input.times[B.at] - input.times[A.at]) < 1.5 || dot(A.from, B.from) < 0.2) continue;
      const m = matchPictureMarks(A.marks, B.marks, Infinity, 0.78);
      const pa: V3[] = [];
      const pb: V3[] = [];
      for (let q = 0; q < m.length; q += 2) {
        const a = Array.from(A.place.subarray(m[q] * 3, m[q] * 3 + 3)) as V3;
        const b = Array.from(B.place.subarray(m[q + 1] * 3, m[q + 1] * 3 + 3)) as V3;
        if (a[0] === a[0] && b[0] === b[0]) pa.push(a), pb.push(b);
      }
      if (pa.length < 12) continue;
      const near = 0.13 * radius;
      let best: number[] = [];
      for (let k = 0; k < 150; k++) {
        const p = [roll(pa.length), roll(pa.length), roll(pa.length)];
        if (p[0] === p[1] || p[0] === p[2] || p[1] === p[2]) continue;
        const f = fitOf(p.map((v) => pa[v]), p.map((v) => pb[v]));
        if (!f || f.size < 0.7 || f.size > 1.4) continue;
        const fit = pa.flatMap((a, v) => (long(less(put(f, pb[v]), a)) < near ? [v] : []));
        if (fit.length > best.length) best = fit;
      }
      if (best.length < 12 || best.length < pa.length * 0.4) continue;
      const f = fitOf(best.map((v) => pa[v]), best.map((v) => pb[v]));
      const spread = f && new Set(best.map((v) => pa[v].map((c) => Math.round(c / (0.12 * radius))).join())).size;
      if (!f || !spread || spread < 7) continue;
      out.push({ a: A.at, b: B.at, turn: f.turn, n: best.length });
    }
  });
  return out;
}

/** The angle of a turn */
const angleOf = (m: ArrayLike<number>): number => Math.acos(Math.max(-1, Math.min(1, (m[0] + m[4] + m[8] - 1) / 2)));

/** A turn as its axis times its angle, and back */
function axisOf(m: ArrayLike<number>): V3 {
  const a = angleOf(m);
  const k = a < 1e-6 ? 0.5 : a / (2 * Math.sin(a) || 1e-9);
  return [k * (m[7] - m[5]), k * (m[2] - m[6]), k * (m[3] - m[1])];
}
function turnBy(v: V3): Float64Array {
  const a = long(v);
  const [x, y, z] = a < 1e-12 ? [0, 0, 1] : v.map((c) => c / a);
  const c = Math.cos(a), s = Math.sin(a), k = 1 - c;
  return Float64Array.of(c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k);
}
/** One turn after the other: a times b, or a times b the other way round */
const both = (a: ArrayLike<number>, b: ArrayLike<number>, back = false): Float64Array => {
  const o = new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += a[i * 3 + k] * (back ? b[j * 3 + k] : b[k * 3 + j]);
  return o;
};

/**
 * Turns the pictures so that details that came round in the wrong place meet again. What is missing is spread over the
 * pictures between, most of it where there were few firm spots to go by. The item stays where it is in every picture.
 */
function closed(input: TurnInput, track: HandTrack, links: Closure[]): HandTrack {
  const { middle } = extent(track);
  const row = track.placed.flatMap((v, i) => (v ? [i] : []));
  const n = row.length;
  const slot = new Map(row.map((c, i) => [c, i]));
  // How well each picture is tied to the next
  const firm = new Float64Array(n);
  for (const s of input.spots) {
    const own = s.at.flatMap((c) => (slot.has(c) ? [slot.get(c)!] : []));
    for (let i = own[0] ?? 0; i < (own[own.length - 1] ?? 0); i++) firm[i] += 1 / s.off ** 2;
  }
  const usual = mid(Array.from(firm.subarray(0, n - 1))) || 1;
  const tie = Array.from(firm, (v) => 40 * Math.max(0.05, v / usual) ** 2);
  const C = row.map(() => turnBy([0, 0, 0]));
  for (let round = 0; round < 10; round++) {
    const A = Array.from({ length: n }, () => new Float64Array(n));
    const y = Array.from({ length: n }, () => [0, 0, 0]);
    const add = (i: number, j: number, w: number, r: V3) => {
      // Wants turn i less turn j to grow by r
      A[i][i] += w;
      A[j][j] += w;
      A[i][j] -= w;
      A[j][i] -= w;
      for (let k = 0; k < 3; k++) {
        y[i][k] += w * r[k];
        y[j][k] -= w * r[k];
      }
    };
    for (let i = 0; i + 1 < n; i++) add(i, i + 1, tie[i], axisOf(both(C[i + 1], C[i], true)));
    for (const l of links) {
      const i = slot.get(l.a)!;
      const j = slot.get(l.b)!;
      const off = axisOf(both(both(C[i], l.turn), C[j], true));
      add(j, i, l.n / (1 + (long(off) / 0.12) ** 2), off);
    }
    // One of them stays as it is
    A[n >> 1][n >> 1] += 1e6;
    // The table is symmetric, so half the work will do
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const q = A[i][j] / A[i][i];
        if (!q) continue;
        for (let k = j; k < n; k++) A[j][k] -= q * A[i][k];
        for (let k = 0; k < 3; k++) y[j][k] -= q * y[i][k];
      }
    }
    let most = 0;
    for (let i = n - 1; i >= 0; i--) {
      for (let j = i + 1; j < n; j++) if (A[i][j]) for (let k = 0; k < 3; k++) y[i][k] -= A[i][j] * y[j][k];
      for (let k = 0; k < 3; k++) y[i][k] /= A[i][i];
      C[i] = both(turnBy(y[i] as V3), C[i]);
      most = Math.max(most, long(y[i] as V3));
    }
    if (most < 2e-3) break;
  }
  const R = track.R.slice();
  const t = track.t.slice();
  row.forEach((c, i) => {
    const at = times(R, middle, c * 9);
    const now = both(R.subarray(c * 9, c * 9 + 9), C[i], true);
    const then = times(now, middle);
    R.set(now, c * 9);
    for (let k = 0; k < 3; k++) t[c * 3 + k] += at[k] - then[k];
  });
  return { ...track, R, t };
}

/** So many pairs of far-apart moments are compared once all stretches are joined */
const LOOPS = 16;

/** Moments far apart in time that show the same side of the item, well spread over the recording */
export function loopsOf(input: TurnInput, track: HandTrack): Moments[] {
  const { middle, radius } = extent(track);
  const all = input.detailed.flatMap(({ at, marks }) => {
    const p = placeIn(input, track, at, middle, radius);
    return p ? [{ at, from: p.from, n: marks.n }] : [];
  });
  const typical = mid(all.map((v) => v.n)) || 1;
  const pairs: { i: number; j: number; worth: number }[] = [];
  all.forEach((p, k) => {
    for (const q of all.slice(k + 1)) {
      if (Math.abs(input.times[q.at] - input.times[p.at]) < 2) continue;
      const same = Math.acos(Math.max(-1, Math.min(1, dot(p.from, q.from))));
      if (same < 0.44) pairs.push({ i: p.at, j: q.at, worth: Math.exp(-((same / 0.21) ** 2)) * Math.min(1, Math.sqrt(p.n * q.n) / typical) });
    }
  });
  const out: Moments[] = [];
  while (out.length < LOOPS && pairs.length) {
    const best = pairs.reduce((p, q) => (q.worth > p.worth ? q : p));
    if (best.worth < 0.1) break;
    out.push({ a: best.i, b: best.j, turn: tilt(track.R, best.i, track.R, best.j) });
    for (const p of pairs) p.worth *= 1 - Math.exp(-((p.i - best.i) ** 2 + (p.j - best.j) ** 2) / 162);
  }
  return out;
}

/** Stretch B's cameras as stretch A has them */
function moved(B: HandTrack, f: Fit): Pick<HandTrack, 'R' | 't'> {
  const R = B.R.slice();
  const t = B.t.slice();
  for (let i = 0; i < B.placed.length; i++) {
    if (!B.placed[i]) continue;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) R[i * 9 + r * 3 + c] = B.R[i * 9 + r * 3] * f.turn[c * 3] + B.R[i * 9 + r * 3 + 1] * f.turn[c * 3 + 1] + B.R[i * 9 + r * 3 + 2] * f.turn[c * 3 + 2];
    const s = times(R, f.shift, i * 9);
    for (let k = 0; k < 3; k++) t[i * 3 + k] = f.size * B.t[i * 3 + k] - s[k];
  }
  return { R, t };
}

const placedIn = (t: Known): number => t.placed.filter(Boolean).length;

export type Say = (label: string, share: number) => Promise<boolean>;

/** Everything seen, laid out for the solver */
interface Laid {
  places: Places[];
  /** The followed spots, as picture and place in turns */
  followed: number[][];
  /** Where a picture's details begin among its places */
  base: number[];
}

export function layOut({ count, spots, detailed }: TurnInput): Laid {
  // --- where everything was seen, picture by picture: followed spots first, then the details
  const xy: number[][] = Array.from({ length: count }, () => []);
  const off: number[][] = Array.from({ length: count }, () => []);
  const followed: number[][] = spots.map((s) =>
    s.at.flatMap((c, q) => {
      xy[c].push(s.xy[q * 2], s.xy[q * 2 + 1]);
      off[c].push(Math.max(0.6, s.off));
      return [c, off[c].length - 1];
    })
  );
  const base = off.map((o) => o.length);
  for (const d of detailed) for (let i = 0; i < d.marks.n; i++) {
    xy[d.at].push(d.marks.xy[i * 2], d.marks.xy[i * 2 + 1]);
    // A large detail is found less exactly
    off[d.at].push(Math.max(0.8, 0.25 * d.marks.size[i]));
  }
  return { places: xy.map((v, i) => ({ xy: Float32Array.from(v), off: Float32Array.from(off[i]) })), followed, base };
}

/** So many spots should carry on from every picture to the next. Vague ones are only taken where there are fewer firm ones */
const CARRY = 100;

/**
 * The firmest spots, enough of them at every moment. On a smooth part of the item the AI follows light and shade, which stay
 * behind when the item turns: those spots are not wrong here and there, they all agree on turning too little.
 */
function firmOnes(spots: Spot[], count: number): Spot[] {
  const have = new Int32Array(count);
  const kept = new Set<Spot>();
  for (const s of spots.slice().sort((a, b) => a.off - b.off)) {
    const from = s.at[0];
    const to = s.at[s.at.length - 1];
    let use = 0;
    for (let m = from; m < to; m++) if (have[m] < CARRY) use++;
    if (use < 4 && use < (to - from) / 4) continue;
    kept.add(s);
    for (let m = from; m < to; m++) have[m]++;
  }
  return spots.filter((s) => kept.has(s));
}

/** Stretches over which the spots could be followed, each solved on its own */
export async function stretchesOf(input: TurnInput, { places, followed }: Laid, say: Say): Promise<HandTrack[]> {
  const { count, width, height } = input;
  const cx = width / 2 - 0.5;
  const cy = height / 2 - 0.5;
  const left = new Array<boolean>(count).fill(true);
  const stretches: HandTrack[] = [];
  let f = input.f;
  for (let round = 0; round < 8; round++) {
    const groups = followed.map((g) => g.filter((_, q) => left[g[q - (q % 2)]])).filter((g) => g.length >= 6);
    const by: Map<number, number>[] = Array.from({ length: count }, () => new Map());
    groups.forEach((g, k) => {
      for (let q = 0; q < g.length; q += 2) by[g[q]].set(k, g[q + 1]);
    });
    const starts: HandPair[] = [];
    for (let a = 0; a < count; a += 3)
      for (let b = a + 5; b < Math.min(count, a + 24); b += 3) {
        if (by[a].size < 30 || by[b].size < 30) continue;
        const all: { u: number; v: number; off: number }[] = [];
        for (const [k, u] of by[a]) {
          const v = by[b].get(k);
          if (v !== undefined) all.push({ u, v, off: places[a].off![u] });
        }
        if (all.length < 25) continue;
        // Everything else builds on this pair, so only the firmest spots have a say
        all.sort((p, q) => p.off - q.off);
        const m = all.filter((p, i) => i < 25 || p.off < 1.5 * all[0].off).flatMap((p) => [p.u, p.v]);
        const r = checkPair(places[a] as PictureMarks, places[b] as PictureMarks, Int32Array.from(m), f, cx, cy);
        if (r) starts.push({ a, b, ...r });
      }
    if (!starts.length) break;
    const got = await mapGroups(places, groups, starts, input.f, cx, cy, (n) => say('Working out how you turned it', (0.6 * (placedIn({ placed: left.map((v) => !v) } as Known) + n)) / count), null, 0, false, f);
    if (!got) break;
    got.placed.forEach((v, i) => {
      if (v) left[i] = false;
    });
    if (placedIn(got) >= 8) stretches.push(got);
    else break;
    if (round === 0) f = got.f;
    if (left.filter(Boolean).length < 10) break;
  }
  return stretches;
}

/** Without followed spots only the details are left. That is enough for an item with print on every side */
async function fromDetails(input: TurnInput, say: Say): Promise<HandTrack | null> {
  const { detailed, width, height, f, count } = input;
  const cx = width / 2 - 0.5;
  const cy = height / 2 - 0.5;
  const marks = detailed.map((d) => d.marks);
  const pairs: HandPair[] = [];
  const plan = pairPlan(marks.length, 6, 6);
  for (const [i, [a, b]] of plan.entries()) {
    if (i % 40 === 0 && !(await say('Comparing pictures', (0.7 * i) / plan.length))) return null;
    const r = checkPair(marks[a], marks[b], matchPictureMarks(marks[a], marks[b]), f, cx, cy, b - a > 6 ? 25 : 15);
    if (r) pairs.push({ a, b, ...r });
  }
  const got = await mapPairs(marks, pairs, f, cx, cy, (n) => say('Working out how you turned it', 0.7 + (0.3 * n) / marks.length));
  if (!got) return null;
  // From "the pictures with details" back to "all pictures"
  const all: HandTrack = { ...got, placed: new Array(count).fill(false), R: new Float64Array(count * 9), t: new Float64Array(count * 3), seen: Array.from({ length: count }, () => new Float32Array(0)) };
  detailed.forEach(({ at }, i) => {
    all.placed[at] = got.placed[i];
    all.R.set(got.R.subarray(i * 9, i * 9 + 9), at * 9);
    all.t.set(got.t.subarray(i * 3, i * 3 + 3), at * 3);
    all.seen[at] = got.seen[i];
  });
  return all;
}

export async function solveTurning(input: TurnInput, say: Say, ask?: Across): Promise<HandTrack | null> {
  if (!input.spots.length) return fromDetails(input, say);
  const every = input.spots;
  input = { ...input, spots: firmOnes(every, input.count) };
  const { detailed, width, height } = input;
  const cx = width / 2 - 0.5;
  const cy = height / 2 - 0.5;
  let laid = layOut(input);
  // The same two moments can come up again and again
  const asked = new Map<string, Promise<Crossed | null>>();
  const across: Across | undefined =
    ask &&
    (({ a, b, turn }) => {
      const m = { a, b, turn: Math.round(turn * 20) / 20 };
      const key = Object.values(m).join();
      if (!asked.has(key)) asked.set(key, ask(m));
      return asked.get(key)!;
    });
  // --- 1. Stretches over which the spots could be followed
  const stretches = await stretchesOf(input, laid, say);
  if (!stretches.length) return null;
  tell(`Stretches: ${stretches.map((s) => `${s.placed.indexOf(true)}-${s.placed.lastIndexOf(true)} (${placedIn(s)})`).join(', ')}`);

  // --- 2. One after the other joined to the longest
  // The AI's spots are all off a little to the same side for a while, so many of them are no better than one. Next to exact
  // details they only count where there are few of those
  const loosen = ({ places, base }: Laid): Places[] => places.map((p, i) => ({ xy: p.xy, off: Float32Array.from(p.off!, (v, k) => (k < base[i] ? v * 2.5 : v)) }));
  let loose = loosen(laid);
  const add = (spots: Spot[]): void => {
    if (!spots.length) return;
    input = { ...input, spots: [...input.spots, ...spots] };
    laid = layOut(input);
    loose = loosen(laid);
  };
  /** Everything solved together, with details compared where they must be. Pictures of other stretches wait until those are joined */
  const together = async (known: HandTrack, share: number, rough: boolean, others: HandTrack[] = []): Promise<HandTrack | null> => {
    const own = (g: number[]) => g.filter((_, q) => known.placed[g[q - (q % 2)]] || !others.some((o) => o.placed[g[q - (q % 2)]]));
    const pairs = compareAll(input, known, share);
    const exact = groupMarks(detailed.map((d) => d.marks), pairs).map((g) => g.map((v, q) => (q % 2 ? v + laid.base[detailed[g[q - 1]].at] : detailed[v].at)));
    return mapGroups(loose, [...exact, ...laid.followed.map(own).filter((g) => g.length >= 6)], [], input.f, cx, cy, async () => true, known, exact.length, rough);
  };
  /** Two stretches as one, solved together. Null when that doesn't work out */
  const merge = async (A: HandTrack, B: HandTrack, { f: fit, spots, certain }: Joined): Promise<HandTrack | null> => {
    const m = moved(B, fit);
    const R = A.R.slice();
    const t = A.t.slice();
    const placed = A.placed.slice();
    B.placed.forEach((v, i) => {
      if (!v || placed[i]) return;
      placed[i] = true;
      R.set(m.R.subarray(i * 9, i * 9 + 9), i * 9);
      t.set(m.t.subarray(i * 3, i * 3 + 3), i * 3);
    });
    // Points of both, for telling how far away a detail is
    const pts = A.points.length / 3;
    const own: number[] = [];
    for (let q = 0; q < B.points.length; q += 3) own.push(...put(fit, [B.points[q], B.points[q + 1], B.points[q + 2]]));
    const seen = A.seen.map((v, i) => (A.placed[i] ? v : B.placed[i] ? B.seen[i].map((n, q) => (q % 4 === 2 ? n / fit.size : q % 4 === 3 ? n + pts : n)) : v));
    let next: HandTrack | null = { ...A, placed, R, t, points: Float64Array.from([...A.points, ...own]), seen };
    add(spots);
    if (!(await say('Working out how you turned it', 0.63))) return null;
    // The join is only rough, so details are first looked for in a wide area
    const others = stretches.filter((o) => o !== A && o !== B);
    for (const share of [0.2, 0.08]) next = next && (await together(next, share, true, others));
    if (!next || placedIn(next) <= Math.max(placedIn(A), placedIn(B))) return null;
    if (certain) return next;
    // Solved together a wrong join can bend out of shape, which shows in the outlines as well
    const part = (T: HandTrack) => ({ ...next!, placed: next!.placed.map((v, i) => v && T.placed[i]) });
    const off = misfit(input, part(A), part(B), null);
    if (off < STRAY) return next;
    tell(`  undone: ${(off * 100).toFixed(0)}% of the outlines lie outside`);
    return null;
  };
  const drop = (s: HandTrack) => stretches.splice(stretches.indexOf(s), 1);
  // Two that share many spots are really one that was cut by a weak moment. Together they show more sides to the others
  for (const tried = new Set<HandTrack>(); ; ) {
    let most = 60;
    let pair: [HandTrack, HandTrack] | null = null;
    stretches.forEach((A, i) => {
      for (const B of stretches.slice(i + 1)) {
        const n = tried.has(A) && tried.has(B) ? 0 : carried(input, A, B, every).length;
        if (n > most) {
          most = n;
          pair = placedIn(A) >= placedIn(B) ? [A, B] : [B, A];
        }
      }
    });
    if (!pair) break;
    const [A, B] = pair as [HandTrack, HandTrack];
    const j = await join(input, every, A, B, across);
    const one = j?.sure ? await merge(A, B, j) : null;
    if (!one) {
      tried.add(A).add(B);
      continue;
    }
    drop(A);
    drop(B);
    stretches.push(one);
  }
  stretches.sort((a, b) => placedIn(b) - placedIn(a));
  let whole = stretches.shift()!;
  /** Seconds between a stretch and the nearest picture that is placed already */
  const away = (s: HandTrack): number => {
    let gap = Infinity;
    s.placed.forEach((v, i) => {
      if (v) whole.placed.forEach((w, j) => {
        if (w) gap = Math.min(gap, Math.abs(input.times[i] - input.times[j]));
      });
    });
    return Math.max(0.2, Math.min(LONG, gap));
  };
  while (stretches.length) {
    // What follows right after a known part is the surest to join, and brings the next one within reach
    const near = new Map(stretches.map((s) => [s, away(s)]));
    stretches.sort((a, b) => near.get(a)! - near.get(b)! || placedIn(b) - placedIn(a));
    const maybe: { s: HandTrack; j: Joined }[] = [];
    let got = false;
    const bring = async (s: HandTrack, j: Joined): Promise<boolean> => {
      const next = await merge(whole, s, j);
      if (!next) return false;
      whole = next;
      drop(s);
      return true;
    };
    for (const s of stretches) {
      const j = await join(input, every, whole, s, across);
      if (j && !j.sure) maybe.push({ s, j });
      got = Boolean(j?.sure) && (await bring(s, j!));
      if (got) break;
    }
    // What isn't sure waits for everything that is
    if (!got) for (const { s, j } of maybe.sort((p, q) => q.j.worth - p.j.worth)) if ((got = await bring(s, j))) break;
    if (!got) break;
  }

  // --- 3. The classic details are far more exact than the followed spots, which lag behind a little: they put that right
  for (let round = 0; round < 2; round++) {
    const links = closuresOf(input, whole);
    const off = links.filter((l) => l.n >= 14 && angleOf(l.turn) < ASTRAY);
    const say = (l: Closure[]) => l.reduce((v, k) => v + k.n, 0);
    // A few degrees are for the exact details to put right
    const far = off.filter((l) => angleOf(l.turn) > 0.09);
    if (far.length < 3 || say(far) < 0.3 * say(off)) break;
    whole = closed(input, whole, off);
    whole = (await together(whole, 0.15, true)) ?? whole;
  }
  // Two parts can give way to each other only slowly, so this is solved to the end
  for (const share of [0.25, 0.1]) whole = (await together(whole, share, false)) ?? whole;

  // --- 4. Sides that were shown more than once tie far-apart moments together, so small errors can't add up
  if (across) {
    const asks = loopsOf(input, whole);
    const found: Spot[] = [];
    for (const [i, m] of asks.entries()) {
      if (!(await say('Looking again at sides you showed twice', 0.68 + (0.14 * i) / asks.length))) return null;
      // Where there are two AIs the next one can be looked at meanwhile
      if (asks[i + 1]) across(asks[i + 1]).catch(() => null);
      const got = await across(m);
      if (!got) continue;
      tell(`  again ${m.a} and ${m.b}, tilted ${((m.turn * 180) / Math.PI).toFixed(0)}: ${got.spots.length} of ${got.of} spots`);
      if (got.spots.length >= Math.max(24, FOUND * got.of)) found.push(...got.spots);
    }
    add(found);
  }

  // --- 5. The fine work
  for (const share of [0.06, 0.025]) {
    if (!(await say('Fine-tuning', share > 0.03 ? 0.85 : 0.93))) return null;
    const next = await together(whole, share, share > 0.03);
    if (next && placedIn(next) >= placedIn(whole) * 0.9) whole = next;
  }
  return whole;
}

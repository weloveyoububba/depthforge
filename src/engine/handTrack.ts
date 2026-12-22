/**
 * Works out how an item was turned in the hand, from the pictures alone.
 *
 * Seen from the item, the phone travelled round it. So this looks for the phone's place in every picture and for points
 * on the item, all together, such that every point appears where it was seen. Pictures are matched with many others, not
 * just with the next one: that carries it across plain parts, quick turns and changes of grip, and joins up what is seen
 * again later. The hand mostly moves along with the item, so for a while it counts as part of it; when the grip
 * changes, its points stop fitting and drop out.
 *
 * Inside this file cameras look along +z with y down, and a point X is seen at R X + t.
 */
import { matchPictureMarks, type PictureMarks } from './pictureMarks';
import { depths, fivePoint, offBy, straighten, takeApart, threePoint } from './twoViews';

export interface HandPair {
  a: number;
  b: number;
  /** Index pairs of marks that fit one movement */
  marks: Int32Array;
  R: Float64Array;
  t: number[];
  /** Angle between the lines of sight, middle value, in radians */
  angle: number;
}

export interface HandTrack {
  /** Which pictures were placed */
  placed: boolean[];
  /** World to camera, 9 numbers each, and the shift */
  R: Float64Array;
  t: Float64Array;
  /** Focal length in pixels */
  f: number;
  /** Solved points */
  points: Float64Array;
  /** In each picture: x, y, 1 / distance, index of the point */
  seen: Float32Array[];
  medianPx: number;
}

/** Same numbers every time, so a scan always gives the same result */
function dice(seed: number): (n: number) => number {
  let s = seed;
  return (n) => {
    s = (s * 48271) % 2147483647;
    return s % n;
  };
}

/** The one movement most matches agree on, or null */
export function checkPair(A: PictureMarks, B: PictureMarks, m: Int32Array, f: number, cx: number, cy: number, least = 15): Omit<HandPair, 'a' | 'b'> | null {
  const n = m.length / 2;
  if (n < least) return null;
  const a = new Float64Array(n * 2);
  const b = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    a[i * 2] = (A.xy[m[i * 2] * 2] - cx) / f;
    a[i * 2 + 1] = (A.xy[m[i * 2] * 2 + 1] - cy) / f;
    b[i * 2] = (B.xy[m[i * 2 + 1] * 2] - cx) / f;
    b[i * 2 + 1] = (B.xy[m[i * 2 + 1] * 2 + 1] - cy) / f;
  }
  const roll = dice(n * 7919 + 13);
  const tol = (1.6 / f) ** 2;
  const out: Float64Array[] = [];
  let best = new Float64Array(9);
  let top = -1;
  let count = 0;
  const pick = [0, 0, 0, 0, 0];
  let rounds = 400;
  for (let it = 0; it < rounds; it++) {
    for (let i = 0; i < 5; i++) {
      for (;;) {
        pick[i] = roll(n);
        let twice = false;
        for (let j = 0; j < i; j++) if (pick[j] === pick[i]) twice = true;
        if (!twice) break;
      }
    }
    const k = fivePoint(a, b, pick, out);
    for (let q = 0; q < k; q++) {
      const E = out[q];
      let s = 0;
      let c = 0;
      for (let i = 0; i < n; i++) {
        const e = offBy(E, a, b, i);
        if (e < tol) {
          s += 1 - e / tol;
          c++;
        }
        // No hope of beating the best any more
        if (s + (n - i) < top) break;
      }
      if (s > top) {
        top = s;
        count = c;
        best = E.slice() as Float64Array<ArrayBuffer>;
        const share = c / n;
        rounds = Math.min(400, Math.max(12, Math.ceil(Math.log(0.005) / Math.log(1 - Math.max(1e-6, Math.min(0.999, share ** 5))))));
      }
    }
  }
  if (count < least || count < n * 0.25) return null;
  const inside = (E: Float64Array): number[] => {
    const o: number[] = [];
    for (let i = 0; i < n; i++) if (offBy(E, a, b, i) < tol) o.push(i);
    return o;
  };
  let use = inside(best);
  // Settle on the movement that suits all of them, not just the five it came from
  let part = takeApart(best, a, b, use);
  for (let round = 0; round < 2; round++) {
    const { R, t } = settle(part.R, part.t, a, b, use, tol);
    const E = Float64Array.from([
      -t[2] * R[3] + t[1] * R[6], -t[2] * R[4] + t[1] * R[7], -t[2] * R[5] + t[1] * R[8],
      t[2] * R[0] - t[0] * R[6], t[2] * R[1] - t[0] * R[7], t[2] * R[2] - t[0] * R[8],
      -t[1] * R[0] + t[0] * R[3], -t[1] * R[1] + t[0] * R[4], -t[1] * R[2] + t[0] * R[5],
    ]);
    const now = inside(E);
    if (now.length < use.length * 0.95) break;
    use = now;
    part = takeApart(E, a, b, use);
  }
  if (use.length < least || part.front < use.length * 0.6) return null;
  const marks = new Int32Array(use.length * 2);
  use.forEach((i, k) => {
    marks[k * 2] = m[i * 2];
    marks[k * 2 + 1] = m[i * 2 + 1];
  });
  return { marks, R: part.R, t: part.t, angle: part.angle };
}

/** Small steps in turn and direction of travel that bring all lines of sight to meet best */
function settle(R0: Float64Array, t0: number[], a: Float64Array, b: Float64Array, use: number[], tol: number): { R: Float64Array; t: number[] } {
  let R: Float64Array = R0.slice();
  let t = t0.slice();
  const s2 = tol * 0.25;
  const residual = (R: Float64Array, t: number[], i: number): number => {
    const x = a[i * 2], y = a[i * 2 + 1], u = b[i * 2], v = b[i * 2 + 1];
    const p = R[0] * x + R[1] * y + R[2], q = R[3] * x + R[4] * y + R[5], r = R[6] * x + R[7] * y + R[8];
    const l0 = t[1] * r - t[2] * q, l1 = t[2] * p - t[0] * r, l2 = t[0] * q - t[1] * p;
    const c = u * l0 + v * l1 + l2;
    // The line in the first picture, for the other half of the first-order distance
    const w0 = v * -t[2] + t[1], w1 = u * t[2] - t[0], w2 = -u * t[1] + v * t[0];
    const m0 = R[0] * w0 + R[3] * w1 + R[6] * w2, m1 = R[1] * w0 + R[4] * w1 + R[7] * w2;
    return c / Math.sqrt(l0 * l0 + l1 * l1 + m0 * m0 + m1 * m1 + 1e-300);
  };
  const cost = (R: Float64Array, t: number[]): number => {
    let s = 0;
    for (const i of use) s += Math.log1p(residual(R, t, i) ** 2 / s2);
    return s;
  };
  const move = (d: number[]): { R: Float64Array; t: number[] } => {
    const Q = turned(R, d[0], d[1], d[2]);
    const o = Math.abs(t[0]) < 0.7 ? [1, 0, 0] : [0, 1, 0];
    let u = [t[1] * o[2] - t[2] * o[1], t[2] * o[0] - t[0] * o[2], t[0] * o[1] - t[1] * o[0]];
    const l = Math.hypot(...u);
    u = u.map((v) => v / l);
    const w = [t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]];
    const s = t.map((v, k) => v + d[3] * u[k] + d[4] * w[k]);
    const m = Math.hypot(...s);
    return { R: Q, t: s.map((v) => v / m) };
  };
  let now = cost(R, t);
  let damp = 1e-3;
  for (let it = 0; it < 12; it++) {
    const H = Array.from({ length: 5 }, () => new Float64Array(6));
    const h = 1e-6;
    const near = [0, 1, 2, 3, 4].map((k) => move([0, 1, 2, 3, 4].map((j) => (j === k ? h : 0))));
    for (const i of use) {
      const r = residual(R, t, i);
      const w = 1 / (1 + (r * r) / s2);
      const J = near.map((m) => (residual(m.R, m.t, i) - r) / h);
      for (let p = 0; p < 5; p++) {
        for (let q = 0; q < 5; q++) H[p][q] += w * J[p] * J[q];
        H[p][5] -= w * J[p] * r;
      }
    }
    for (let p = 0; p < 5; p++) H[p][p] = H[p][p] * (1 + damp) + 1e-12;
    const d = solve(H, 5);
    if (!d) break;
    const next = move(d);
    const c = cost(next.R, next.t);
    if (c < now) {
      R = next.R;
      t = next.t;
      const gain = now - c;
      now = c;
      damp = Math.max(1e-9, damp * 0.1);
      if (gain < 1e-6 * now) break;
    } else {
      damp *= 10;
      if (damp > 1e3) break;
    }
  }
  return { R, t };
}

function solve(H: Float64Array[], n: number): number[] | null {
  for (let p = 0; p < n; p++) {
    let b = p;
    for (let r = p + 1; r < n; r++) if (Math.abs(H[r][p]) > Math.abs(H[b][p])) b = r;
    if (Math.abs(H[b][p]) < 1e-18) return null;
    [H[p], H[b]] = [H[b], H[p]];
    const inv = 1 / H[p][p];
    for (let q = p; q <= n; q++) H[p][q] *= inv;
    for (let r = 0; r < n; r++) {
      if (r === p) continue;
      const f = H[r][p];
      if (f) for (let q = p; q <= n; q++) H[r][q] -= f * H[p][q];
    }
  }
  return H.slice(0, n).map((r) => r[n]);
}

/** R after a small extra turn about the camera's own axes */
function turned(R: ArrayLike<number>, x: number, y: number, z: number, at = 0): Float64Array {
  const a = Math.sqrt(x * x + y * y + z * z);
  const s = a < 1e-8 ? 1 : Math.sin(a) / a;
  const k = a < 1e-8 ? 0.5 : (1 - Math.cos(a)) / (a * a);
  const m = [
    1 - k * (y * y + z * z), k * x * y - s * z, k * x * z + s * y,
    k * x * y + s * z, 1 - k * (x * x + z * z), k * y * z - s * x,
    k * x * z - s * y, k * y * z + s * x, 1 - k * (x * x + y * y),
  ];
  const o = new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = m[i * 3] * R[at + j] + m[i * 3 + 1] * R[at + 3 + j] + m[i * 3 + 2] * R[at + 6 + j];
  return o;
}

interface Point {
  x: number;
  y: number;
  z: number;
  /** Picture and mark, in turns */
  obs: number[];
  ready: boolean;
  /** Takes part in working out where the pictures are. The others are only placed themselves */
  main: boolean;
}

/**
 * Enough spots for every picture: the first `best` groups before the others, and among those the ones seen most often.
 * Hundreds in each picture make the solving slow and hardly any better.
 */
function enough(groups: number[][], count: number, best: number, off: ArrayLike<number>[], most = 150): boolean[] {
  const have = new Int32Array(count);
  const out = new Array<boolean>(groups.length).fill(false);
  // What stays where it is while the item turns, like a shadow, is seen the longest of all: long only counts with firm ground
  const worth = groups.map((g) => g.length / off[g[0]][g[1]] ** 2);
  const order = groups.map((_, i) => i).sort((a, b) => Number(b < best) - Number(a < best) || worth[b] - worth[a]);
  for (const i of order) {
    const g = groups[i];
    let need = 0;
    for (let q = 0; q < g.length; q += 2) if (have[g[q]] < most) need++;
    if (need < g.length / 6) continue;
    out[i] = true;
    for (let q = 0; q < g.length; q += 2) have[g[q]]++;
  }
  return out;
}

/** Puts marks that were matched with each other into groups, each one spot on the item. Picture and mark, in turns */
export function groupMarks(marks: PictureMarks[], pairs: HandPair[]): number[][] {
  const n = marks.length;
  // --- marks that belong together, across all pictures. The surest pairs first; a group never holds two marks of one picture
  const base = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) base[i + 1] = base[i] + marks[i].n;
  const parent = Int32Array.from({ length: base[n] }, (_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const pictureOf = new Int32Array(base[n]);
  for (let i = 0; i < n; i++) pictureOf.fill(i, base[i], base[i + 1]);
  const members = new Map<number, number[]>();
  const order = pairs.slice().sort((p, q) => Math.abs(p.a - p.b) - Math.abs(q.a - q.b) || q.marks.length - p.marks.length);
  for (const p of order)
    for (let k = 0; k < p.marks.length; k += 2) {
      const r = find(base[p.a] + p.marks[k]);
      const s = find(base[p.b] + p.marks[k + 1]);
      if (r === s) continue;
      const A = members.get(r) ?? [r];
      const B = members.get(s) ?? [s];
      let clash = false;
      const [small, large] = A.length < B.length ? [A, B] : [B, A];
      const there = new Set(large.map((i) => pictureOf[i]));
      for (const i of small) if (there.has(pictureOf[i])) {
        clash = true;
        break;
      }
      if (clash) continue;
      parent[s] = r;
      members.delete(s);
      members.set(r, A.concat(B));
    }
  return [...members.values()].filter((g) => g.length >= 2).map((g) => g.flatMap((i) => [pictureOf[i], i - base[pictureOf[i]]]));
}

/** Where marks are in the pictures: x, y in turns */
export interface Places {
  xy: ArrayLike<number>;
  /** How far off each may be, in pixels. Everything below is counted in these steps; 1 when it isn't given */
  off?: ArrayLike<number>;
}

export const mapPairs = (marks: PictureMarks[], pairs: HandPair[], f0: number, cx: number, cy: number, onStage: (placed: number, of: number) => Promise<boolean>): Promise<HandTrack | null> =>
  mapGroups(marks, groupMarks(marks, pairs), pairs, f0, cx, cy, onStage);

/** Where the phone was in some pictures already, to go on from */
export type Known = Pick<HandTrack, 'placed' | 'R' | 't' | 'f'>;

/** How far a phone's main camera can be from the usual lens, as a share of its focal length */
const LENS_ROOM = 0.09;

/**
 * @param groups spots of the item, each as picture and mark in turns
 * @param pairs pairs of pictures to begin with, and how the item moved between them. Not needed with `known`
 * @param best how many groups at the front of the list are the most exact ones
 */
export async function mapGroups(
  marks: Places[],
  groups: number[][],
  pairs: Pick<HandPair, 'a' | 'b' | 'R' | 't' | 'angle' | 'marks'>[],
  f0: number,
  cx: number,
  cy: number,
  onStage: (placed: number, of: number) => Promise<boolean>,
  known: Known | null = null,
  best = 0,
  /** Only near enough, for in between: a fraction of the time */
  rough = false,
  /** The lens to begin with, when it is known better than f0 already */
  begin = known?.f ?? f0
): Promise<HandTrack | null> {
  const n = marks.length;
  let f = begin;
  const offOf = marks.map((m) => m.off ?? new Float32Array(m.xy.length / 2).fill(1));
  const main = enough(groups, n, best, offOf);
  const points: Point[] = groups.map((obs, i) => ({ x: 0, y: 0, z: 0, ready: false, main: main[i], obs }));
  const seenBy: number[][] = Array.from({ length: n }, () => []);
  points.forEach((p, k) => {
    for (let q = 0; q < p.obs.length; q += 2) seenBy[p.obs[q]].push(k);
  });
  const markIn = (p: Point, c: number): number => {
    for (let q = 0; q < p.obs.length; q += 2) if (p.obs[q] === c) return p.obs[q + 1];
    return -1;
  };

  const R = new Float64Array(n * 9);
  const t = new Float64Array(n * 3);
  const placed = new Array<boolean>(n).fill(false);

  const missOf = (p: Point, c: number, m: number): number => {
    const o = c * 9;
    const z = R[o + 6] * p.x + R[o + 7] * p.y + R[o + 8] * p.z + t[c * 3 + 2];
    if (z < 1e-4) return 1e3;
    const u = cx + (f * (R[o] * p.x + R[o + 1] * p.y + R[o + 2] * p.z + t[c * 3])) / z - marks[c].xy[m * 2];
    const v = cy + (f * (R[o + 3] * p.x + R[o + 4] * p.y + R[o + 5] * p.z + t[c * 3 + 1])) / z - marks[c].xy[m * 2 + 1];
    return Math.sqrt(u * u + v * v) / offOf[c][m];
  };

  /**
   * Where the lines of sight of a point's placed pictures meet. Tries pairs of pictures and keeps the place most agree
   * on, then settles it with those. Sightings that don't fit are left out of the count, not removed.
   */
  const locate = (p: Point, minAngle: number, limit: number): boolean => {
    const use: number[] = [];
    for (let q = 0; q < p.obs.length; q += 2) if (placed[p.obs[q]]) use.push(q);
    if (use.length < 2) return false;
    const ray = use.map((q) => {
      const c = p.obs[q];
      const x = (marks[c].xy[p.obs[q + 1] * 2] - cx) / f;
      const y = (marks[c].xy[p.obs[q + 1] * 2 + 1] - cy) / f;
      const o = c * 9;
      const d = [R[o] * x + R[o + 3] * y + R[o + 6], R[o + 1] * x + R[o + 4] * y + R[o + 7], R[o + 2] * x + R[o + 5] * y + R[o + 8]];
      const l = Math.hypot(...d);
      const T = [t[c * 3], t[c * 3 + 1], t[c * 3 + 2]];
      return { d: d.map((v) => v / l), c: [0, 1, 2].map((k) => -(R[o + k] * T[0] + R[o + 3 + k] * T[1] + R[o + 6 + k] * T[2])) };
    });
    let best = -1;
    let at: number[] | null = null;
    const m = use.length;
    const tries: [number, number][] = [];
    if (m <= 5) for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) tries.push([i, j]);
    else {
      const roll = dice(m * 31 + p.obs[1] + 1);
      tries.push([0, m - 1]);
      for (let i = 0; i < 12; i++) tries.push([roll(m), roll(m)]);
    }
    for (const [i, j] of tries) {
      if (i === j) continue;
      const a = ray[i];
      const b = ray[j];
      const ab = a.d[0] * b.d[0] + a.d[1] * b.d[1] + a.d[2] * b.d[2];
      if (ab > Math.cos(minAngle)) continue;
      const w = [b.c[0] - a.c[0], b.c[1] - a.c[1], b.c[2] - a.c[2]];
      const wa = w[0] * a.d[0] + w[1] * a.d[1] + w[2] * a.d[2];
      const wb = w[0] * b.d[0] + w[1] * b.d[1] + w[2] * b.d[2];
      const den = 1 - ab * ab;
      const s = (wa - ab * wb) / den;
      const r = (ab * wa - wb) / den;
      if (s <= 0 || r <= 0) continue;
      p.x = (a.c[0] + s * a.d[0] + b.c[0] + r * b.d[0]) / 2;
      p.y = (a.c[1] + s * a.d[1] + b.c[1] + r * b.d[1]) / 2;
      p.z = (a.c[2] + s * a.d[2] + b.c[2] + r * b.d[2]) / 2;
      let c = 0;
      for (const q of use) {
        const e = missOf(p, p.obs[q], p.obs[q + 1]);
        if (e < limit) c += 1 - (0.5 * e) / limit;
      }
      if (c > best) {
        best = c;
        at = [p.x, p.y, p.z];
      }
    }
    if (!at) return false;
    [p.x, p.y, p.z] = at;
    polishPoint(p, limit);
    // Enough sightings, seen from directions far enough apart
    const good = use.filter((q) => missOf(p, p.obs[q], p.obs[q + 1]) < limit);
    if (good.length < 2 || good.length < use.length * 0.5) return false;
    let low = 1;
    const D = good.map((q) => ray[use.indexOf(q)].d);
    for (let i = 0; i < D.length; i++) for (let j = i + 1; j < D.length; j += Math.max(1, D.length >> 3)) low = Math.min(low, D[i][0] * D[j][0] + D[i][1] * D[j][1] + D[i][2] * D[j][2]);
    return low < Math.cos(minAngle);
  };

  const polishPoint = (p: Point, limit: number): void => {
    for (let it = 0; it < 6; it++) {
      const H = [new Float64Array(4), new Float64Array(4), new Float64Array(4)];
      for (let q = 0; q < p.obs.length; q += 2) {
        const c = p.obs[q];
        if (!placed[c]) continue;
        const o = c * 9;
        const X = R[o] * p.x + R[o + 1] * p.y + R[o + 2] * p.z + t[c * 3];
        const Y = R[o + 3] * p.x + R[o + 4] * p.y + R[o + 5] * p.z + t[c * 3 + 1];
        const Z = R[o + 6] * p.x + R[o + 7] * p.y + R[o + 8] * p.z + t[c * 3 + 2];
        if (Z < 1e-4) continue;
        const u = cx + (f * X) / Z - marks[c].xy[p.obs[q + 1] * 2];
        const v = cy + (f * Y) / Z - marks[c].xy[p.obs[q + 1] * 2 + 1];
        const s = 1 / offOf[c][p.obs[q + 1]] ** 2;
        const e = (u * u + v * v) * s;
        if (e > limit * limit * 4) continue;
        const w = s / (1 + e);
        for (let k = 0; k < 3; k++) {
          const a = (f * (R[o + k] - (X / Z) * R[o + 6 + k])) / Z;
          const b = (f * (R[o + 3 + k] - (Y / Z) * R[o + 6 + k])) / Z;
          for (let l = 0; l < 3; l++) H[k][l] += w * (a * ((f * (R[o + l] - (X / Z) * R[o + 6 + l])) / Z) + b * ((f * (R[o + 3 + l] - (Y / Z) * R[o + 6 + l])) / Z));
          H[k][3] -= w * (a * u + b * v);
        }
      }
      for (let k = 0; k < 3; k++) H[k][k] = H[k][k] * 1.0001 + 1e-9;
      const d = solve(H, 3);
      if (!d) return;
      p.x += d[0];
      p.y += d[1];
      p.z += d[2];
      if (Math.hypot(...d) < 1e-7) return;
    }
  };

  // ------------------------------------------------------------------------------------------------- solving together
  /**
   * Pictures, points and lens solved together. `free` limits which pictures may move. The points are taken out of the
   * equations on the fly and the rest is solved by repeated improvement, so it stays quick with hundreds of pictures.
   */
  const adjust = (rounds: number, free: Set<number> | null, lens: boolean): void => {
    const slot = new Int32Array(n).fill(-1);
    const cams: number[] = [];
    for (let c = 0; c < n; c++) if (placed[c] && (!free || free.has(c))) {
      slot[c] = cams.length;
      cams.push(c);
    }
    const pts: Point[] = [];
    const oc: number[] = [];
    const op: number[] = [];
    const om: number[] = [];
    for (const p of points) {
      if (!p.ready || !p.main) continue;
      let moves = !free;
      if (free) for (let q = 0; q < p.obs.length && !moves; q += 2) if (slot[p.obs[q]] >= 0) moves = true;
      if (!moves) continue;
      const k = pts.length;
      pts.push(p);
      for (let q = 0; q < p.obs.length; q += 2) if (placed[p.obs[q]] && missOf(p, p.obs[q], p.obs[q + 1]) < 40) {
        oc.push(p.obs[q]);
        op.push(k);
        om.push(p.obs[q + 1]);
      }
    }
    const M = oc.length;
    const C = cams.length;
    if (!C || M < 12) return;
    const N = C * 6 + 1;
    const Jc = new Float64Array(M * 12);
    const Jp = new Float64Array(M * 6);
    const Jf = new Float64Array(M * 2);
    const r = new Float64Array(M * 2);
    const V = new Float64Array(pts.length * 6);
    const D = new Float64Array(C * 36);
    const g = new Float64Array(N);
    const gp = new Float64Array(pts.length * 3);
    const tmpP = new Float64Array(pts.length * 3);
    const tmpO = new Float64Array(M * 2);
    const cost = (): number => {
      let s = 0;
      for (let i = 0; i < M; i++) {
        const e = missOf(pts[op[i]], oc[i], om[i]);
        s += Math.log1p(e * e);
      }
      return s + (lens ? 60 * M * Math.max(0, Math.abs(Math.log(f / f0)) - LENS_ROOM) ** 2 : 0);
    };
    let now = cost();
    let damp = 1e-4;
    for (let it = 0; it < rounds; it++) {
      V.fill(0);
      D.fill(0);
      g.fill(0);
      gp.fill(0);
      let ff = 0;
      for (let i = 0; i < M; i++) {
        const c = oc[i];
        const p = pts[op[i]];
        const o = c * 9;
        const X = R[o] * p.x + R[o + 1] * p.y + R[o + 2] * p.z;
        const Y = R[o + 3] * p.x + R[o + 4] * p.y + R[o + 5] * p.z;
        const Z = R[o + 6] * p.x + R[o + 7] * p.y + R[o + 8] * p.z;
        const x = X + t[c * 3];
        const y = Y + t[c * 3 + 1];
        const z = Math.max(1e-4, Z + t[c * 3 + 2]);
        const k = f / z;
        const eu = cx + k * x - marks[c].xy[om[i] * 2];
        const ev = cy + k * y - marks[c].xy[om[i] * 2 + 1];
        const s = 1 / offOf[c][om[i]];
        const w = s * Math.sqrt(1 / (1 + (eu * eu + ev * ev) * s * s));
        r[i * 2] = eu * w;
        r[i * 2 + 1] = ev * w;
        const xz = x / z;
        const yz = y / z;
        const a = k * w;
        // turn about the camera's axes acts on R X, before the shift
        const q = i * 12;
        Jc[q] = a * (-xz * Y);
        Jc[q + 1] = a * (Z + xz * X);
        Jc[q + 2] = -a * Y;
        Jc[q + 3] = a;
        Jc[q + 4] = 0;
        Jc[q + 5] = -a * xz;
        Jc[q + 6] = a * (-Z - yz * Y);
        Jc[q + 7] = a * yz * X;
        Jc[q + 8] = a * X;
        Jc[q + 9] = 0;
        Jc[q + 10] = a;
        Jc[q + 11] = -a * yz;
        for (let d = 0; d < 3; d++) {
          Jp[i * 6 + d] = a * (R[o + d] - xz * R[o + 6 + d]);
          Jp[i * 6 + 3 + d] = a * (R[o + 3 + d] - yz * R[o + 6 + d]);
        }
        Jf[i * 2] = lens ? xz * w * f : 0;
        Jf[i * 2 + 1] = lens ? yz * w * f : 0;
        const v = op[i] * 6;
        const j = i * 6;
        V[v] += Jp[j] * Jp[j] + Jp[j + 3] * Jp[j + 3];
        V[v + 1] += Jp[j] * Jp[j + 1] + Jp[j + 3] * Jp[j + 4];
        V[v + 2] += Jp[j] * Jp[j + 2] + Jp[j + 3] * Jp[j + 5];
        V[v + 3] += Jp[j + 1] * Jp[j + 1] + Jp[j + 4] * Jp[j + 4];
        V[v + 4] += Jp[j + 1] * Jp[j + 2] + Jp[j + 4] * Jp[j + 5];
        V[v + 5] += Jp[j + 2] * Jp[j + 2] + Jp[j + 5] * Jp[j + 5];
        for (let d = 0; d < 3; d++) gp[op[i] * 3 + d] -= Jp[j + d] * r[i * 2] + Jp[j + 3 + d] * r[i * 2 + 1];
      }
      // Points' own equations, inverted
      const I = new Float64Array(V.length);
      for (let k = 0; k < pts.length; k++) {
        const v = k * 6;
        const e = 1e-9;
        const a = V[v] * (1 + damp) + e, b = V[v + 1], c = V[v + 2], d = V[v + 3] * (1 + damp) + e, h = V[v + 4], l = V[v + 5] * (1 + damp) + e;
        const c0 = d * l - h * h, c1 = c * h - b * l, c2 = b * h - c * d;
        const det = a * c0 + b * c1 + c * c2;
        const s = Math.abs(det) > 1e-30 ? 1 / det : 0;
        I[v] = c0 * s;
        I[v + 1] = c1 * s;
        I[v + 2] = c2 * s;
        I[v + 3] = (a * l - c * c) * s;
        I[v + 4] = (b * c - a * h) * s;
        I[v + 5] = (a * d - b * b) * s;
      }
      /** out = J' (1 - points' share) y, for picture unknowns; y is one pair of numbers per sighting */
      const reduce = (y: Float64Array, out: Float64Array): void => {
        tmpP.fill(0);
        for (let i = 0; i < M; i++) {
          const j = i * 6;
          const k = op[i] * 3;
          const u = y[i * 2];
          const v = y[i * 2 + 1];
          tmpP[k] += Jp[j] * u + Jp[j + 3] * v;
          tmpP[k + 1] += Jp[j + 1] * u + Jp[j + 4] * v;
          tmpP[k + 2] += Jp[j + 2] * u + Jp[j + 5] * v;
        }
        for (let k = 0; k < pts.length; k++) {
          const a = tmpP[k * 3], b = tmpP[k * 3 + 1], c = tmpP[k * 3 + 2];
          const v = k * 6;
          tmpP[k * 3] = I[v] * a + I[v + 1] * b + I[v + 2] * c;
          tmpP[k * 3 + 1] = I[v + 1] * a + I[v + 3] * b + I[v + 4] * c;
          tmpP[k * 3 + 2] = I[v + 2] * a + I[v + 4] * b + I[v + 5] * c;
        }
        out.fill(0);
        for (let i = 0; i < M; i++) {
          const j = i * 6;
          const k = op[i] * 3;
          const u = y[i * 2] - (Jp[j] * tmpP[k] + Jp[j + 1] * tmpP[k + 1] + Jp[j + 2] * tmpP[k + 2]);
          const v = y[i * 2 + 1] - (Jp[j + 3] * tmpP[k] + Jp[j + 4] * tmpP[k + 1] + Jp[j + 5] * tmpP[k + 2]);
          out[N - 1] += Jf[i * 2] * u + Jf[i * 2 + 1] * v;
          const s = slot[oc[i]];
          if (s < 0) continue;
          const q = i * 12;
          for (let d = 0; d < 6; d++) out[s * 6 + d] += Jc[q + d] * u + Jc[q + 6 + d] * v;
        }
      };
      const spread = (x: Float64Array, y: Float64Array): void => {
        for (let i = 0; i < M; i++) {
          let u = Jf[i * 2] * x[N - 1];
          let v = Jf[i * 2 + 1] * x[N - 1];
          const s = slot[oc[i]];
          if (s >= 0) {
            const q = i * 12;
            for (let d = 0; d < 6; d++) {
              u += Jc[q + d] * x[s * 6 + d];
              v += Jc[q + 6 + d] * x[s * 6 + d];
            }
          }
          y[i * 2] = u;
          y[i * 2 + 1] = v;
        }
      };
      // Each picture's own block of the equations, points taken out, as a first guess of the inverse
      const own = new Float64Array(C * 6);
      for (let i = 0; i < M; i++) {
        ff += Jf[i * 2] ** 2 + Jf[i * 2 + 1] ** 2;
        const s = slot[oc[i]];
        if (s < 0) continue;
        const q = i * 12;
        const j = i * 6;
        const v = op[i] * 6;
        const W = new Float64Array(18);
        for (let d = 0; d < 6; d++) for (let e = 0; e < 3; e++) W[d * 3 + e] = Jc[q + d] * Jp[j + e] + Jc[q + 6 + d] * Jp[j + 3 + e];
        for (let d = 0; d < 6; d++) {
          own[s * 6 + d] += Jc[q + d] ** 2 + Jc[q + 6 + d] ** 2;
          const a = W[d * 3], b = W[d * 3 + 1], c = W[d * 3 + 2];
          const y0 = I[v] * a + I[v + 1] * b + I[v + 2] * c, y1 = I[v + 1] * a + I[v + 3] * b + I[v + 4] * c, y2 = I[v + 2] * a + I[v + 4] * b + I[v + 5] * c;
          for (let e = 0; e < 6; e++) D[s * 36 + d * 6 + e] += Jc[q + d] * Jc[q + e] + Jc[q + 6 + d] * Jc[q + 6 + e] - (y0 * W[e * 3] + y1 * W[e * 3 + 1] + y2 * W[e * 3 + 2]);
        }
      }
      // A plain item with a few wrong spots can look right with a lens no phone has, and be bent out of shape by it
      const beyond = Math.log(f / f0);
      const out = Math.abs(beyond) > LENS_ROOM;
      const lensPull = !lens ? 0 : out ? 60 * M : 1 / 0.05 ** 2;
      const inv: Float64Array[] = [];
      for (let s = 0; s < C; s++) {
        const H = Array.from({ length: 6 }, (_, d) => Float64Array.from({ length: 6 }, (_, e) => D[s * 36 + d * 6 + e] + (d === e ? damp * own[s * 6 + d] + 1e-8 : 0)));
        inv.push(invert6(H));
      }
      const ffInv = 1 / Math.max(1e-9, ff * (1 + damp) + lensPull);
      for (let i = 0; i < M * 2; i++) tmpO[i] = -r[i];
      reduce(tmpO, g);
      if (lens) g[N - 1] -= lensPull * (out ? beyond - Math.sign(beyond) * LENS_ROOM : beyond);
      const pre = (v: Float64Array, o: Float64Array): void => {
        for (let s = 0; s < C; s++) {
          const m = inv[s];
          for (let d = 0; d < 6; d++) {
            let k = 0;
            for (let e = 0; e < 6; e++) k += m[d * 6 + e] * v[s * 6 + e];
            o[s * 6 + d] = k;
          }
        }
        o[N - 1] = lens ? v[N - 1] * ffInv : 0;
      };
      const x = new Float64Array(N);
      const res = g.slice();
      const z = new Float64Array(N);
      pre(res, z);
      const dir = z.slice();
      let rz = 0;
      for (let i = 0; i < N; i++) rz += res[i] * z[i];
      const start = rz;
      const Ad = new Float64Array(N);
      for (let k = 0; k < 60 && rz > start * (rough ? 1e-3 : 1e-5); k++) {
        spread(dir, tmpO);
        reduce(tmpO, Ad);
        for (let s = 0; s < C * 6; s++) Ad[s] += (damp * own[s] + 1e-8) * dir[s];
        Ad[N - 1] = lens ? Ad[N - 1] + (damp * ff + lensPull) * dir[N - 1] : dir[N - 1];
        let dAd = 0;
        for (let i = 0; i < N; i++) dAd += dir[i] * Ad[i];
        if (!(dAd > 0)) break;
        const al = rz / dAd;
        for (let i = 0; i < N; i++) {
          x[i] += al * dir[i];
          res[i] -= al * Ad[i];
        }
        pre(res, z);
        let next = 0;
        for (let i = 0; i < N; i++) next += res[i] * z[i];
        const be = next / rz;
        rz = next;
        for (let i = 0; i < N; i++) dir[i] = z[i] + be * dir[i];
      }
      // --- take the step, and take it back if it made things worse
      const wasR = cams.map((c) => R.slice(c * 9, c * 9 + 9));
      const wasT = cams.map((c) => t.slice(c * 3, c * 3 + 3));
      const wasP = pts.map((p) => [p.x, p.y, p.z]);
      const wasF = f;
      spread(x, tmpO);
      tmpP.set(gp);
      for (let i = 0; i < M; i++) {
        const j = i * 6;
        const k = op[i] * 3;
        for (let d = 0; d < 3; d++) tmpP[k + d] -= Jp[j + d] * tmpO[i * 2] + Jp[j + 3 + d] * tmpO[i * 2 + 1];
      }
      pts.forEach((p, k) => {
        const a = tmpP[k * 3], b = tmpP[k * 3 + 1], c = tmpP[k * 3 + 2];
        const v = k * 6;
        p.x += I[v] * a + I[v + 1] * b + I[v + 2] * c;
        p.y += I[v + 1] * a + I[v + 3] * b + I[v + 4] * c;
        p.z += I[v + 2] * a + I[v + 4] * b + I[v + 5] * c;
      });
      cams.forEach((c, s) => {
        R.set(turned(R, x[s * 6], x[s * 6 + 1], x[s * 6 + 2], c * 9), c * 9);
        for (let d = 0; d < 3; d++) t[c * 3 + d] += x[s * 6 + 3 + d];
      });
      if (lens) f *= Math.exp(Math.max(-0.05, Math.min(0.05, x[N - 1])));
      const after = cost();
      if (after < now) {
        const gain = (now - after) / now;
        now = after;
        damp = Math.max(1e-8, damp * 0.1);
        if (gain < (rough ? 2e-3 : 1e-4)) break;
      } else {
        cams.forEach((c, s) => {
          R.set(wasR[s], c * 9);
          t.set(wasT[s], c * 3);
        });
        pts.forEach((p, k) => ([p.x, p.y, p.z] = wasP[k]));
        f = wasF;
        damp *= 10;
        if (damp > 1e4) break;
      }
    }
    for (const c of cams) {
      const Q = R.slice(c * 9, c * 9 + 9);
      straighten(Q);
      R.set(Q, c * 9);
    }
  };

  /** Finds points that can be placed now, and drops those that no longer fit */
  const refresh = (limit: number, minAngle: number, only: Iterable<number> | null = null): void => {
    const list = only ? [...new Set(only)].map((k) => points[k]) : points;
    for (const p of list) {
      if (p.ready) {
        let ok = 0;
        let all = 0;
        for (let q = 0; q < p.obs.length; q += 2) if (placed[p.obs[q]]) {
          all++;
          if (missOf(p, p.obs[q], p.obs[q + 1]) < limit) ok++;
        }
        if (ok >= 2 && ok >= all * 0.5) continue;
      }
      p.ready = locate(p, minAngle, limit);
    }
  };

  /** Places a picture from the solved points it shows */
  // On a flat side a picture fits in two ways, leaning towards the phone or away from it. If only a few of many spots agree it is
  // likely the wrong one, and all that follows would build on it. Better to end the stretch here
  const SHARE = 0.55;
  const place = (c: number, least: number): number => {
    const list = seenBy[c].filter((k) => points[k].ready);
    if (list.length < least) return 0;
    const W = new Float64Array(list.length * 3);
    const S = new Float64Array(list.length * 2);
    const near = new Float64Array(list.length);
    const id = list.map((k, i) => {
      const p = points[k];
      const m = markIn(p, c);
      W[i * 3] = p.x;
      W[i * 3 + 1] = p.y;
      W[i * 3 + 2] = p.z;
      S[i * 2] = (marks[c].xy[m * 2] - cx) / f;
      S[i * 2 + 1] = (marks[c].xy[m * 2 + 1] - cy) / f;
      near[i] = offOf[c][m];
      return m;
    });
    // The firmer the ground, the more a spot has to say; and the vague ones get no more room to be wrong than others
    const firm = near.reduce((s, v) => Math.min(s, v), Infinity);
    const say = near.map((v) => (firm / v) ** 2);
    const all = say.reduce((s, v) => s + v, 0);
    for (let i = 0; i < near.length; i++) near[i] = Math.min(near[i], 2 * firm);
    const roll = dice(c * 101 + 7);
    const out: Float64Array[] = [];
    const tol = 5 / f;
    let top = 0;
    let best: Float64Array | null = null;
    let hits = 0;
    let rounds = 300;
    const L = list.length;
    const pick = [0, 0, 0];
    for (let it = 0; it < rounds; it++) {
      pick[0] = roll(L);
      do pick[1] = roll(L);
      while (pick[1] === pick[0]);
      do pick[2] = roll(L);
      while (pick[2] === pick[0] || pick[2] === pick[1]);
      const k = threePoint(W, S, pick, out);
      for (let q = 0; q < k; q++) {
        const o = out[q];
        let s = 0;
        let h = 0;
        for (let i = 0; i < L; i++) {
          const X = W[i * 3], Y = W[i * 3 + 1], Z = W[i * 3 + 2];
          const z = o[6] * X + o[7] * Y + o[8] * Z + o[11];
          if (z < 1e-4) continue;
          const u = (o[0] * X + o[1] * Y + o[2] * Z + o[9]) / z - S[i * 2];
          const v = (o[3] * X + o[4] * Y + o[5] * Z + o[10]) / z - S[i * 2 + 1];
          const e = (u * u + v * v) / (tol * tol * near[i] * near[i]);
          if (e < 1) {
            s += (1 - e) * say[i];
            h += say[i];
          }
        }
        if (s > top) {
          top = s;
          best = o.slice();
          hits = h;
          rounds = Math.min(300, Math.max(15, Math.ceil(Math.log(0.002) / Math.log(1 - Math.max(1e-6, Math.min(0.999, (h / all) ** 3))))));
        }
      }
    }
    if (!best || hits < all * SHARE * 0.8) return 0;
    R.set(best.subarray(0, 9), c * 9);
    t.set(best.subarray(9, 12), c * 3);
    // All fitting points together have the last word
    for (let it = 0; it < 12; it++) {
      const H = Array.from({ length: 6 }, () => new Float64Array(7));
      for (let i = 0; i < L; i++) {
        const o = c * 9;
        const X = R[o] * W[i * 3] + R[o + 1] * W[i * 3 + 1] + R[o + 2] * W[i * 3 + 2];
        const Y = R[o + 3] * W[i * 3] + R[o + 4] * W[i * 3 + 1] + R[o + 5] * W[i * 3 + 2];
        const Z = R[o + 6] * W[i * 3] + R[o + 7] * W[i * 3 + 1] + R[o + 8] * W[i * 3 + 2];
        const z = Z + t[c * 3 + 2];
        if (z < 1e-4) continue;
        const xz = (X + t[c * 3]) / z;
        const yz = (Y + t[c * 3 + 1]) / z;
        const k = f / z;
        const eu = f * (xz - S[i * 2]);
        const ev = f * (yz - S[i * 2 + 1]);
        const s2 = 1 / (near[i] * near[i]);
        const e = (eu * eu + ev * ev) * s2;
        if (e > 400) continue;
        const w = say[i] / (firm * firm) / (1 + e / 2);
        const J = [[k * -xz * Y, k * (Z + xz * X), -k * Y, k, 0, -k * xz], [k * (-Z - yz * Y), k * yz * X, k * X, 0, k, -k * yz]];
        for (let a = 0; a < 2; a++) for (let p = 0; p < 6; p++) {
          for (let q = 0; q < 6; q++) H[p][q] += w * J[a][p] * J[a][q];
          H[p][6] -= w * J[a][p] * (a ? ev : eu);
        }
      }
      for (let p = 0; p < 6; p++) H[p][p] = H[p][p] * 1.0001 + 1e-9;
      const d = solve(H, 6);
      if (!d) return 0;
      R.set(turned(R, d[0], d[1], d[2], c * 9), c * 9);
      for (let k = 0; k < 3; k++) t[c * 3 + k] += d[3 + k];
      if (Math.hypot(...d) < 1e-8) break;
    }
    let good = 0;
    let share = 0;
    list.forEach((k, i) => {
      if (missOf(points[k], c, id[i]) * offOf[c][id[i]] >= 4 * near[i]) return;
      good++;
      share += say[i];
    });
    return good >= least && share >= all * SHARE ? good : 0;
  };

  // ------------------------------------------------------------------------------------------------------ building up
  /** Adds one picture after the other to those that are placed. Returns how many are, 0 when told to stop */
  const grow = async (from: number): Promise<number> => {
    let count = from;
    let solvedAt = from;
    let refused = new Set<number>();
    for (;;) {
      // Next: the picture that shows most solved points
      let next = -1;
      let most = 0;
      for (let c = 0; c < n; c++) {
        if (placed[c] || refused.has(c)) continue;
        let k = 0;
        for (const q of seenBy[c]) if (points[q].ready) k++;
        if (k > most) {
          most = k;
          next = c;
        }
      }
      if (next < 0 || most < 18) {
        if (!refused.size) break;
        // Those that didn't fit before may fit now that more is known
        if (count === solvedAt) break;
        adjust(12, null, count > 8);
        refresh(3, 0.03);
        solvedAt = count;
        refused = new Set();
        continue;
      }
      if (!place(next, 18)) {
        refused.add(next);
        continue;
      }
      placed[next] = true;
      count++;
      refresh(4, 0.03, seenBy[next]);
      // The pictures that share most with the new one move with it
      const share = new Map<number, number>();
      for (const k of seenBy[next]) if (points[k].ready) for (let q = 0; q < points[k].obs.length; q += 2) share.set(points[k].obs[q], (share.get(points[k].obs[q]) ?? 0) + 1);
      const near = [...share.entries()].filter(([c]) => placed[c]).sort((a, b) => b[1] - a[1]).slice(0, 7).map(([c]) => c);
      if (count % 2 === 0 || count < 12) adjust(4, new Set(near), false);
      if (count >= solvedAt * 1.25 + 2) {
        adjust(8, null, count > 8);
        refresh(3.5, 0.03);
        solvedAt = count;
        refused = new Set();
        if (!(await onStage(count, n))) return 0;
      }
    }
    return count;
  };
  // Start from two pictures with many shared marks and lines of sight well apart
  const starts = pairs
    .map((p) => ({ p, s: (p.marks.length / 2) * Math.min(1, p.angle / 0.14) * (p.angle > 0.7 ? 0.5 : 1) }))
    .sort((a, b) => b.s - a.s);
  let bestMap: { count: number; R: Float64Array; t: Float64Array; f: number; placed: boolean[]; pts: number[][] } | null = null;
  const tried: HandPair[] = [];
  if (known) {
    R.set(known.R);
    t.set(known.t);
    known.placed.forEach((v, i) => (placed[i] = v));
    refresh(6, 0.03);
    adjust(10, null, false);
    refresh(4, 0.03);
    const count = await grow(placed.filter(Boolean).length);
    if (!count) return null;
    bestMap = { count, R: R.slice(), t: t.slice(), f, placed: placed.slice(), pts: points.map((q) => [q.x, q.y, q.z, q.ready ? 1 : 0]) };
  }
  for (const { p } of known ? [] : starts) {
    if (tried.length >= 4) break;
    if (tried.some((q) => Math.abs(q.a - p.a) < 8 && Math.abs(q.b - p.b) < 8)) continue;
    if (bestMap?.placed[p.a] && bestMap.placed[p.b]) continue;
    tried.push(p);
    f = begin;
    placed.fill(false);
    for (const q of points) q.ready = false;
    R.set([1, 0, 0, 0, 1, 0, 0, 0, 1], p.a * 9);
    t.fill(0, p.a * 3, p.a * 3 + 3);
    R.set(p.R, p.b * 9);
    t.set(p.t, p.b * 3);
    placed[p.a] = placed[p.b] = true;
    refresh(4, 0.03, seenBy[p.a]);
    if (seenBy[p.a].filter((k) => points[k].ready).length < 20) continue;
    adjust(10, new Set([p.b]), false);
    refresh(3, 0.03);
    const count = await grow(2);
    if (!count) return null;
    if (!bestMap || count > bestMap.count) bestMap = { count, R: R.slice(), t: t.slice(), f, placed: placed.slice(), pts: points.map((q) => [q.x, q.y, q.z, q.ready ? 1 : 0]) };
    if (count > n * 0.6) break;
  }
  if (!bestMap || bestMap.count < 6) return null;
  R.set(bestMap.R);
  t.set(bestMap.t);
  f = bestMap.f;
  bestMap.placed.forEach((v, i) => (placed[i] = v));
  bestMap.pts.forEach(([x, y, z, ok], i) => Object.assign(points[i], { x, y, z, ready: ok > 0 }));
  for (const limit of rough ? [3] : [3, 2.5]) {
    adjust(rough ? 8 : 20, null, true);
    refresh(limit, 0.035);
  }
  // Pictures that keep too few fitting points were misplaced
  for (let c = 0; c < n; c++) {
    if (!placed[c]) continue;
    let ok = 0;
    for (const k of seenBy[c]) if (points[k].ready && missOf(points[k], c, markIn(points[k], c)) < 3) ok++;
    if (ok < 10) placed[c] = false;
  }
  if (!rough) adjust(15, null, true);
  const errs: number[] = [];
  const keep = points.filter((p) => p.ready && p.obs.length >= 6);
  const seen: number[][] = Array.from({ length: n }, () => []);
  keep.forEach((p, k) => {
    for (let q = 0; q < p.obs.length; q += 2) {
      const c = p.obs[q];
      if (!placed[c]) continue;
      const e = missOf(p, c, p.obs[q + 1]);
      if (e > 3) continue;
      errs.push(e);
      const z = R[c * 9 + 6] * p.x + R[c * 9 + 7] * p.y + R[c * 9 + 8] * p.z + t[c * 3 + 2];
      seen[c].push(marks[c].xy[p.obs[q + 1] * 2], marks[c].xy[p.obs[q + 1] * 2 + 1], 1 / z, k);
    }
  });
  errs.sort((a, b) => a - b);
  void depths;
  return {
    placed,
    R,
    t,
    f,
    points: Float64Array.from(keep.flatMap((p) => [p.x, p.y, p.z])),
    seen: seen.map((s) => Float32Array.from(s)),
    medianPx: errs[errs.length >> 1] ?? 99,
  };
}

function invert6(H: Float64Array[]): Float64Array {
  const n = 6;
  const A = H.map((r, i) => Float64Array.from({ length: 12 }, (_, j) => (j < 6 ? r[j] : j - 6 === i ? 1 : 0)));
  for (let p = 0; p < n; p++) {
    let b = p;
    for (let r = p + 1; r < n; r++) if (Math.abs(A[r][p]) > Math.abs(A[b][p])) b = r;
    if (Math.abs(A[b][p]) < 1e-300) return Float64Array.from({ length: 36 }, (_, i) => (i % 7 === 0 ? 1e-6 : 0));
    [A[p], A[b]] = [A[b], A[p]];
    const inv = 1 / A[p][p];
    for (let q = p; q < 12; q++) A[p][q] *= inv;
    for (let r = 0; r < n; r++) {
      if (r === p) continue;
      const f = A[r][p];
      if (f) for (let q = p; q < 12; q++) A[r][q] -= f * A[p][q];
    }
  }
  const o = new Float64Array(36);
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) o[i * 6 + j] = A[i][j + 6];
  return o;
}

/** Which pictures to compare: all close in time, and now and then one with all others, to notice what is seen again */
export function pairPlan(n: number, window: number, every: number): [number, number][] {
  const out: [number, number][] = [];
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) if (b - a <= window || (every > 0 && a % every === 0 && b % every === 0)) out.push([a, b]);
  return out;
}

export { matchPictureMarks };

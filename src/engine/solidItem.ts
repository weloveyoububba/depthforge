import { tell } from './log';

/**
 * One closed skin around an item that was turned in the hand and so seen from all sides.
 *
 * Each measured picture alone is rough: a plain metal box gives the measuring little to hold on to, and the light on it
 * wanders while it is turned. But there are many pictures, and they say two different things. What was measured says where
 * the surface is, give or take. And wherever the room shows beside the item, everything along that line of sight is proven
 * empty, to the pixel. So space is asked cell by cell: how many pictures say "empty", how many say "just behind the surface".
 * Then the smoothest skin that agrees with most of them is laid through. A few wrong pictures are outvoted, and parts that were
 * always covered by fingers are bridged the shortest way.
 *
 * (Zach 2008, "Fast and high quality fusion of depth maps", with outlines added as in Kolev et al. 2009.)
 */

type V3 = [number, number, number];

/** What the outline in one picture proves */
export interface Shadow {
  position: V3;
  /** World to camera, row by row; the camera looks along -z with y up */
  rot: Float64Array;
  /** Tangent of half the view, which is square */
  tan: number;
  /** Cells along a side */
  n: number;
  /** For every cell the way to the nearest place where the room shows, in eighths of a cell. Negative: the room shows here */
  way: Int8Array;
  /** How much to trust it, 0 to 1 */
  sure: number;
  /** When it was taken, in seconds */
  time: number;
}

/** A picture with distances measured in it */
export interface SolidView {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  r: ArrayLike<number>;
  cam: { x: number; y: number; z: number };
  /** Along the view direction. Very large where there is nothing */
  dist: Float32Array;
  /** 0 to 1 */
  conf: Float32Array;
}

/** Straight-line way to the nearest marked cell, for every cell, squared (Felzenszwalb) */
function wayTo(mark: Uint8Array, w: number, h: number): Float32Array {
  const far = 1e8;
  const d = Float32Array.from(mark, (v) => (v ? 0 : far));
  const n = Math.max(w, h);
  const f = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  const pass = (len: number, get: (i: number) => number, set: (i: number, x: number) => void): void => {
    for (let i = 0; i < len; i++) f[i] = get(i);
    let k = 0;
    v[0] = 0;
    z[0] = -Infinity;
    z[1] = Infinity;
    for (let q = 1; q < len; q++) {
      let s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < len; q++) {
      while (z[k + 1] < q) k++;
      set(q, (q - v[k]) ** 2 + f[v[k]]);
    }
  };
  for (let x = 0; x < w; x++) pass(h, (i) => d[i * w + x], (i, s) => (d[i * w + x] = s));
  for (let y = 0; y < h; y++) pass(w, (i) => d[y * w + i], (i, s) => (d[y * w + i] = s));
  return d;
}

/**
 * @param on 1 where the item is, 0 beside it, 2 where the picture ends. m x m, m twice the cells wanted
 * @param near the AI's nearness on the same grid
 */
export function shadowOf(on: Uint8Array, near: Float32Array, m: number): Int8Array | null {
  const own: number[] = [];
  for (let i = 0; i < on.length; i += 5) if (on[i] === 1) own.push(near[i]);
  if (own.length < 40) return null;
  own.sort((a, b) => a - b);
  const lo = own[Math.floor(own.length * 0.03)];
  const hi = own[Math.floor(own.length * 0.97)];
  // Well behind the item is the room. The hand is about as near as the item, and what it hides stays unknown
  const limit = lo - 0.35 * (hi - lo) - 0.03;
  const room = new Uint8Array(m * m);
  let any = 0;
  for (let i = 0; i < room.length; i++) if (on[i] === 0 && near[i] < limit) {
    room[i] = 1;
    any++;
  }
  if (any < 20) return null;
  // The AI's depth goes over from item to room in a few pixels. That slope belongs to the room, as far as the outline
  let front: number[] = [];
  for (let y = 1; y < m - 1; y++) for (let x = 1; x < m - 1; x++) {
    const i = y * m + x;
    if (room[i] && ((!room[i - 1] && !on[i - 1]) || (!room[i + 1] && !on[i + 1]) || (!room[i - m] && !on[i - m]) || (!room[i + m] && !on[i + m]))) front.push(i);
  }
  const top = new Float32Array(m * m);
  for (const i of front) top[i] = near[i];
  for (let step = 0; step < 7 && front.length; step++) {
    const next: number[] = [];
    for (const i of front) {
      const x = i % m;
      const y = (i / m) | 0;
      if (x < 1 || y < 1 || x > m - 2 || y > m - 2) continue;
      for (const j of [i - 1, i + 1, i - m, i + m]) {
        if (room[j] || on[j]) continue;
        // First only while it still looks like a slope, then the last pixels before the item in any case
        if (step < 4 && near[j] > lo + 0.25 * (hi - lo)) continue;
        room[j] = 1;
        top[j] = near[j];
        next.push(j);
      }
    }
    front = next;
  }
  const out = wayTo(room, m, m);
  const back = wayTo(Uint8Array.from(room, (v) => 1 - v), m, m);
  const n = m >> 1;
  const way = new Int8Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let s = 0;
    for (const j of [0, 1, m, m + 1]) {
      const i = y * 2 * m + x * 2 + j;
      // From the middle of a cell to the border between it and the next is half a cell
      s += room[i] ? 0.5 - Math.sqrt(back[i]) : Math.sqrt(out[i]) - 0.5;
    }
    way[y * n + x] = Math.max(-127, Math.min(127, Math.round(s)));
  }
  return way;
}

/** Steps between "well outside" and "well inside" that votes are counted in */
const BINS = 9;

interface Level {
  /** Cells along a side of the cube, their size and the cube's corner */
  n: number;
  voxel: number;
  corner: V3;
  /** Cells that may hold the item: number in the cube, and back */
  at: Int32Array;
  id: Int32Array;
  /** Votes, BINS for every one of those, and what pulls to the outside (positive) or inside */
  votes: Float32Array;
  pull: Float32Array;
  /** How far beyond what the outlines allow, in bands. Negative within */
  rim: Float32Array;
  band: number;
}

export interface SolidOptions {
  /** How much the votes count against smoothness */
  trust?: number;
  /** How strongly unknown parts count as item */
  full?: number;
  /** Cells across the item's radius */
  detail?: number;
}

function openLevel(shadows: Shadow[], centre: V3, radius: number, voxel: number, band: number, full: number): Level {
  const half = Math.ceil((radius * 1.1) / voxel) + 2;
  const n = 2 * half + 1;
  const corner = centre.map((c) => c - half * voxel) as V3;
  const id = new Int32Array(n * n * n).fill(-1);
  const at: number[] = [];
  const pull: number[] = [];
  const votes: number[] = [];
  const rim: number[] = [];
  const B = 6;
  const reach = ((B - 1) / 2) * voxel * Math.sqrt(3);
  const way = (s: Shadow, X: number, Y: number, Z: number): number => {
    const r = s.rot;
    const x = X - s.position[0];
    const y = Y - s.position[1];
    const z = Z - s.position[2];
    const d = -(r[6] * x + r[7] * y + r[8] * z);
    if (d < 1e-3) return 1e3;
    const f = s.n / 2 / s.tan / d;
    // Beyond the rim of the picture it goes on as at the rim
    const u = Math.max(0, Math.min(s.n - 1.001, s.n / 2 - 0.5 + (r[0] * x + r[1] * y + r[2] * z) * f));
    const v = Math.max(0, Math.min(s.n - 1.001, s.n / 2 - 0.5 - (r[3] * x + r[4] * y + r[5] * z) * f));
    const a = u | 0;
    const b = v | 0;
    const g = u - a;
    const h = v - b;
    const q = b * s.n + a;
    const e = (s.way[q] * (1 - g) + s.way[q + 1] * g) * (1 - h) + (s.way[q + s.n] * (1 - g) + s.way[q + s.n + 1] * g) * h;
    return e / 8 / f;
  };
  const some = new Int32Array(shadows.length);
  const row = new Float64Array(BINS);
  for (let bz = 0; bz < n; bz += B) for (let by = 0; by < n; by += B) for (let bx = 0; bx < n; bx += B) {
    const X = corner[0] + (bx + (B - 1) / 2) * voxel;
    const Y = corner[1] + (by + (B - 1) / 2) * voxel;
    const Z = corner[2] + (bz + (B - 1) / 2) * voxel;
    if (Math.hypot(X - centre[0], Y - centre[1], Z - centre[2]) > radius * 1.1 + reach) continue;
    let sum = 0;
    let c = 0;
    for (let k = 0; k < shadows.length; k++) {
      const e = way(shadows[k], X, Y, Z);
      if (e < -reach - 2 * band) sum += shadows[k].sure;
      else if (e < reach) some[c++] = k;
    }
    // Several pictures show the room through here
    if (sum > 2.5) continue;
    for (let k = bz; k < Math.min(n, bz + B); k++) for (let j = by; j < Math.min(n, by + B); j++) for (let i = bx; i < Math.min(n, bx + B); i++) {
      const x = corner[0] + i * voxel;
      const y = corner[1] + j * voxel;
      const z = corner[2] + k * voxel;
      let proof = sum;
      let first = sum > 0 ? band : -band;
      let second = sum > 1.5 ? band : -band;
      for (let q = 0; q < c; q++) {
        const s = shadows[some[q]];
        const e = -way(s, x, y, z);
        if (e <= -band) continue;
        if (e > first) {
          second = first;
          first = e;
        } else if (e > second) second = e;
        if (e > 0) proof += s.sure * Math.min(1, e / voxel);
      }
      if (proof > 6 && second > 1.9 * band) continue;
      row.fill(0);
      let p = full;
      if (proof > 0.05) {
        // "At least this far outside" pulls outwards up to there and no further
        const w = 0.7 * Math.min(4, proof);
        const f = Math.max(-1, Math.min(1, (0.35 * first + 0.65 * second) / band));
        const g = ((f + 1) / 2) * (BINS - 1);
        const a = Math.min(BINS - 2, g | 0);
        row[a] += (w / 2) * (1 - (g - a));
        row[a + 1] += (w / 2) * (g - a);
        p -= w / 2;
      }
      id[(k * n + j) * n + i] = at.length;
      at.push((k * n + j) * n + i);
      pull.push(p);
      rim.push(Math.max(-1, Math.min(1, second / band)));
      for (let b = 0; b < BINS; b++) votes.push(row[b]);
    }
  }
  return { n, voxel, corner, at: Int32Array.from(at), id, votes: Float32Array.from(votes), pull: Float32Array.from(pull), rim: Float32Array.from(rim), band };
}

/**
 * Where a line of sight just grazes the item, the surface is right there: that is what an outline is. How far along the
 * line it touches the other outlines say, as only a short piece of it lies within all of them. This fixes edges, corners
 * and thin parts much more exactly than any measuring. Seven numbers each, as for the solved spots.
 */
function rimSpots(L: Level, shadows: Shadow[], centre: V3, radius: number): Float32Array {
  const { n, voxel, corner, id, rim, band } = L;
  const out: number[] = [];
  const step = 0.7 * voxel;
  for (const s of shadows) {
    const { n: m, way, rot: r, tan, position: p } = s;
    const away = Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]);
    const cell = (2 * tan * away) / m;
    const every = Math.max(1, Math.round(voxel / cell));
    for (let y = 2; y < m - 2; y++) for (let x = 2; x < m - 2; x++) {
      const i = y * m + x;
      const c = way[i] / 8;
      if (!(c > 0.1 && c <= 1.15) || (every > 1 && (x + y) % every)) continue;
      let gx = way[i + 1] - way[i - 1];
      let gy = way[i + m] - way[i - m];
      const g = Math.hypot(gx, gy);
      if (g < 8) continue;
      gx /= g;
      gy /= g;
      // Only where the room really begins here
      if (way[Math.round(y - 2.2 * gy) * m + Math.round(x - 2.2 * gx)] >= 0) continue;
      const u = x + gx * (0.9 - c);
      const v = y + gy * (0.9 - c);
      const a = (((u + 0.5) / m) * 2 - 1) * tan;
      const b = (1 - ((v + 0.5) / m) * 2) * tan;
      const l = Math.hypot(a, b, 1);
      const d: V3 = [(r[0] * a + r[3] * b - r[6]) / l, (r[1] * a + r[4] * b - r[7]) / l, (r[2] * a + r[5] * b - r[8]) / l];
      const N: V3 = [-r[0] * gx + r[3] * gy, -r[1] * gx + r[4] * gy, -r[2] * gx + r[5] * gy];
      const mid = (centre[0] - p[0]) * d[0] + (centre[1] - p[1]) * d[1] + (centre[2] - p[2]) * d[2];
      const at: number[] = [];
      for (let t = mid - radius * 1.05; t < mid + radius * 1.05; t += step) {
        const ix = Math.round((p[0] + d[0] * t - corner[0]) / voxel);
        const iy = Math.round((p[1] + d[1] * t - corner[1]) / voxel);
        const iz = Math.round((p[2] + d[2] * t - corner[2]) / voxel);
        if (ix < 0 || iy < 0 || iz < 0 || ix >= n || iy >= n || iz >= n) continue;
        const q = id[(iz * n + iy) * n + ix];
        if (q >= 0 && rim[q] * band < -0.35 * cell) at.push(t);
      }
      if (!at.length) continue;
      // Along a long stretch the item could be anywhere: there the other outlines have not cut close enough
      const long = at.length * 0.7;
      if (long > 14) continue;
      const w = s.sure * (long < 7 ? 1 : (14 - long) / 7);
      for (let k = Math.min(at.length - 1, 1); k < at.length; k += 4) {
        const t = at[k];
        const o = 0.9 * cell;
        out.push(p[0] + d[0] * t + N[0] * o, p[1] + d[1] * t + N[1] * o, p[2] + d[2] * t + N[2] * o, N[0], N[1], N[2], 0.4 * w);
      }
    }
  }
  return Float32Array.from(out);
}

/** The same for the outlines on their own */
export function edgeSpots(shadows: Shadow[], centre: V3, radius: number): Float32Array {
  const voxel = radius / 46;
  return rimSpots(openLevel(shadows, centre, radius, voxel, voxel * 4, 0), shadows, centre, radius);
}

/**
 * How much each pixel's distance is worth. Seen at a slant a surface is measured poorly, and towards the item's rim the AI's
 * depth melts into what lies behind.
 */
interface Weighed extends SolidView {
  /** What each pixel's distance is worth now, and what it was worth to begin with */
  worth: Float32Array;
  first: Float32Array;
  /** How squarely the surface faces the camera there */
  cos: Float32Array;
}

function weigh(V: SolidView): Weighed {
  const { w, h, dist, conf } = V;
  const out = new Float32Array(w * h);
  const slant = new Float32Array(w * h);
  const none = Uint8Array.from(dist, (d, i) => (d > 1e5 || !(conf[i] > 0) ? 1 : 0));
  const rim = wayTo(none, w, h);
  const px = (2 * V.tanX) / (w - 1);
  const wide = w / 26;
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = y * w + x;
    if (none[i]) continue;
    const d = dist[i];
    const gx = (dist[i + 2] - dist[i - 2]) / 4;
    const gy = (dist[i + 2 * w] - dist[i - 2 * w]) / 4;
    const steep = Math.hypot(gx, gy) / (px * d);
    const cos = 1 / Math.sqrt(1 + (steep < 1e3 ? steep : 1e3) ** 2);
    const edge = Math.min(1, Math.sqrt(rim[i]) / wide);
    slant[i] = cos;
    out[i] = conf[i] * conf[i] * Math.min(1, 0.06 + 1.5 * cos * cos) * (0.12 + 0.88 * edge * edge);
  }
  return { ...V, worth: out, first: out, cos: slant };
}

/**
 * Each measured picture has its own small fault: a little too far, or tilted. Against the shape they all make together that
 * shows, so each is set right as a whole, and what still doesn't fit afterwards has less say.
 */
function settleViews(L: Level, u: Float32Array, views: Weighed[], grain: number): Weighed[] {
  const { n, id, voxel, corner, band } = L;
  const value = (x: number, y: number, z: number): number => {
    const a = (x - corner[0]) / voxel;
    const b = (y - corner[1]) / voxel;
    const c = (z - corner[2]) / voxel;
    const i = Math.floor(a);
    const j = Math.floor(b);
    const k = Math.floor(c);
    if (i < 0 || j < 0 || k < 0 || i > n - 2 || j > n - 2 || k > n - 2) return 1;
    let s = 0;
    for (let e = 0; e < 8; e++) {
      const q = id[((k + (e >> 2)) * n + j + ((e >> 1) & 1)) * n + i + (e & 1)];
      s += (q < 0 ? 1 : u[q]) * (e & 1 ? a - i : 1 - a + i) * ((e >> 1) & 1 ? b - j : 1 - b + j) * (e >> 2 ? c - k : 1 - c + k);
    }
    return s;
  };
  const G = 5;
  return views.map((V) => {
    const { w, h, r, cam, dist, worth, cos } = V;
    const W = Math.floor(w / G);
    const H = Math.floor(h / G);
    const off = new Float32Array(W * H).fill(NaN);
    const rows: number[] = [];
    let mean = 0;
    let m = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = (y * G + 2) * w + x * G + 2;
      if (!(worth[i] > 0)) continue;
      const d = dist[i];
      const a = (((x * G + 2) / (w - 1)) * 2 - 1) * V.tanX;
      const b = (1 - ((y * G + 2) / (h - 1)) * 2) * V.tanY;
      const s = value(cam.x + (r[0] * a + r[3] * b - r[6]) * d, cam.y + (r[1] * a + r[4] * b - r[7]) * d, cam.z + (r[2] * a + r[5] * b - r[8]) * d);
      off[y * W + x] = s * band;
      if (Math.abs(s) > 0.97) continue;
      // How much farther it would have to be
      const e = (s * band) / Math.max(0.35, cos[i]);
      rows.push(1, a / V.tanX, b / V.tanY, d, e, worth[i]);
      mean += d;
      m++;
    }
    if (m < 60) return V;
    mean /= m;
    let fix = [0, 0, 0, 0];
    for (let it = 0; it < 10; it++) {
      const A = Array.from({ length: 4 }, () => new Float64Array(5));
      for (let q = 0; q < rows.length; q += 6) {
        const f = [1, rows[q + 1], rows[q + 2], (rows[q + 3] - mean) / mean];
        const e = rows[q + 4] - f.reduce((s, v, k) => s + v * fix[k], 0);
        const wt = rows[q + 5] / (1 + (e / (2.5 * grain)) ** 2);
        for (let p = 0; p < 4; p++) {
          for (let k = 0; k < 4; k++) A[p][k] += wt * f[p] * f[k];
          A[p][4] += wt * f[p] * rows[q + 4];
        }
      }
      const s = A[0][0];
      // A picture may be off as a whole; tilts and stretches are only believed as far as they are plain
      for (let p = 0; p < 4; p++) A[p][p] += s * [1e-4, 0.01, 0.01, 0.004][p];
      for (let p = 0; p < 4; p++) {
        const g = 1 / A[p][p];
        for (let k = p; k < 5; k++) A[p][k] *= g;
        for (let o = 0; o < 4; o++) if (o !== p) {
          const l = A[o][p];
          for (let k = p; k < 5; k++) A[o][k] -= l * A[p][k];
        }
      }
      fix = A.map((row) => row[4]);
    }
    const next = dist.slice();
    const say = worth.slice();
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!(worth[i] > 0)) continue;
      const by = fix[0] + fix[1] * ((x / (w - 1)) * 2 - 1) + fix[2] * (1 - (y / (h - 1)) * 2) + (fix[3] * (dist[i] - mean)) / mean;
      next[i] = dist[i] + by;
      const o = off[Math.min(H - 1, Math.floor(y / G)) * W + Math.min(W - 1, Math.floor(x / G))];
      if (o === o) say[i] = V.first[i] * (0.12 + 0.88 / (1 + ((o - by * Math.max(0.35, cos[i])) / (3 * grain)) ** 2));
    }
    return { ...V, dist: next, worth: say };
  });
}

/** Counts what the measured pictures say. `free`: how much it counts that nothing is in front of what they saw */
function count(L: Level, views: Weighed[], spots: Float32Array, base: Float32Array, free = 0.35): Float32Array {
  const { n, voxel, corner, at, band } = L;
  const votes = base.slice();
  for (const V of views) {
    const { r, cam, w, h, dist, worth: conf } = V;
    const sx = (w - 1) / 2 / V.tanX;
    const sy = (h - 1) / 2 / V.tanY;
    const mx = (w - 1) / 2;
    const my = (h - 1) / 2;
    for (let q = 0; q < at.length; q++) {
      const c = at[q];
      const i = c % n;
      const j = ((c / n) | 0) % n;
      const k = (c / (n * n)) | 0;
      const x = corner[0] + i * voxel - cam.x;
      const y = corner[1] + j * voxel - cam.y;
      const z = corner[2] + k * voxel - cam.z;
      const d = -(r[6] * x + r[7] * y + r[8] * z);
      if (d < 0.05) continue;
      const u = mx + ((r[0] * x + r[1] * y + r[2] * z) / d) * sx;
      const v = my - ((r[3] * x + r[4] * y + r[5] * z) / d) * sy;
      if (u < 1 || v < 1 || u >= w - 2 || v >= h - 2) continue;
      const a = u | 0;
      const b = v | 0;
      const p = b * w + a;
      const g = u - a;
      const o = v - b;
      const near = (o > 0.5 ? p + w : p) + (g > 0.5 ? 1 : 0);
      const cf = conf[near];
      if (!(cf > 0) || dist[near] > 1e5) continue;
      let s = dist[near];
      const lo = Math.min(dist[p], dist[p + 1], dist[p + w], dist[p + w + 1]);
      const hi = Math.max(dist[p], dist[p + 1], dist[p + w], dist[p + w + 1]);
      if (hi - lo < lo * 0.03) s = (dist[p] * (1 - g) + dist[p + 1] * g) * (1 - o) + (dist[p + w] * (1 - g) + dist[p + w + 1] * g) * o;
      const e = (s - d) / band;
      // Behind the surface nothing was seen
      if (e < -1.6) continue;
      let wt = cf;
      if (e > 1) wt *= free;
      else if (e < -1) wt *= 0.5;
      const f = ((Math.max(-1, Math.min(1, e)) + 1) / 2) * (BINS - 1);
      const m = Math.min(BINS - 2, f | 0);
      votes[q * BINS + m] += wt * (1 - (f - m));
      votes[q * BINS + m + 1] += wt * (f - m);
    }
  }
  // Solved spots are few but exact: each is a small piece of surface that faces those who saw it
  const R = 3;
  for (let s = 0; s < spots.length; s += 7) {
    const o = [0, 1, 2].map((c) => (spots[s + c] - corner[c]) / voxel);
    const [i0, j0, k0] = o.map(Math.round);
    if (Math.min(i0, j0, k0) < R || Math.max(i0, j0, k0) > n - R - 1) continue;
    for (let k = -R; k <= R; k++) for (let j = -R; j <= R; j++) for (let i = -R; i <= R; i++) {
      const q = L.id[((k0 + k) * n + j0 + j) * n + i0 + i];
      if (q < 0) continue;
      const x = i0 + i - o[0];
      const y = j0 + j - o[1];
      const z = k0 + k - o[2];
      const up = x * spots[s + 3] + y * spots[s + 4] + z * spots[s + 5];
      const aside = x * x + y * y + z * z - up * up;
      const wt = spots[s + 6] * Math.exp(-aside / 2.5);
      if (wt < 0.03) continue;
      const f = ((Math.max(-1, Math.min(1, (up * voxel) / band)) + 1) / 2) * (BINS - 1);
      const m = Math.min(BINS - 2, f | 0);
      votes[q * BINS + m] += wt * (1 - (f - m));
      votes[q * BINS + m + 1] += wt * (f - m);
    }
  }
  return votes;
}

/**
 * Lines of sight that just graze the rim of a cup also graze everything between one side of the rim and the other, and would
 * close it with a lid. So what the outlines say about a place only counts while the pictures that look at it don't see farther.
 */
function notSeenThrough(spots: Float32Array, views: Weighed[], room: number): Float32Array {
  const out: number[] = [];
  for (let s = 0; s < spots.length; s += 7) {
    let there = 0.02;
    let through = 0;
    for (const V of views) {
      const { r, cam, w, h, dist, worth } = V;
      const x = spots[s] - cam.x;
      const y = spots[s + 1] - cam.y;
      const z = spots[s + 2] - cam.z;
      const d = -(r[6] * x + r[7] * y + r[8] * z);
      if (d < 0.05) continue;
      const u = Math.round((w - 1) / 2 + (((r[0] * x + r[1] * y + r[2] * z) / d) * (w - 1)) / 2 / V.tanX);
      const v = Math.round((h - 1) / 2 - (((r[3] * x + r[4] * y + r[5] * z) / d) * (h - 1)) / 2 / V.tanY);
      if (u < 0 || v < 0 || u >= w || v >= h) continue;
      const i = v * w + u;
      if (!(worth[i] > 0) || dist[i] > 1e5) continue;
      if (dist[i] > d + room) through += worth[i];
      else if (dist[i] > d - room) there += worth[i];
    }
    const say = there / (there + through);
    if (say > 0.3) out.push(...spots.subarray(s, s + 6), spots[s + 6] * Math.min(1, 1.5 * say));
  }
  return Float32Array.from(out);
}

/** Walls of a hollow are at least this thick, in cells */
const SHELL = 3;

/**
 * Outlines can't tell that a cup is hollow: by them it has a lid. Here those parts of the skin are found that the pictures look
 * right through, and what lies behind them is opened as far as the pictures see. Walls whose outside is really there stay.
 * Null when there is no such part.
 */
function hollow(L: Level, u: Float32Array, views: Weighed[], spots: Float32Array, radius: number, trust: number): Float32Array | null {
  const { n, id, at, voxel, corner } = L;
  const N2 = n * n;
  const val = (c: number): number => (id[c] < 0 || id[c] === undefined ? 1 : u[id[c]]);
  const room = 0.06 * radius;
  // --- which parts of the skin are really there
  const skinCells: number[] = [];
  const say: number[] = [];
  for (let q = 0; q < at.length; q++) {
    if (u[q] >= 0) continue;
    const c = at[q];
    if (val(c + 1) < 0 && val(c - 1) < 0 && val(c + n) < 0 && val(c - n) < 0 && val(c + N2) < 0 && val(c - N2) < 0) continue;
    const g: V3 = [val(c + 1) - val(c - 1), val(c + n) - val(c - n), val(c + N2) - val(c - N2)];
    const l = Math.hypot(...g) || 1;
    const p: V3 = [corner[0] + (c % n) * voxel, corner[1] + (((c / n) | 0) % n) * voxel, corner[2] + ((c / N2) | 0) * voxel];
    let there = 0;
    let through = 0;
    for (const V of views) {
      const { r, cam, w, h, dist, first } = V;
      const x = p[0] - cam.x;
      const y = p[1] - cam.y;
      const z = p[2] - cam.z;
      if (-(g[0] * x + g[1] * y + g[2] * z) < 0.12 * l * Math.hypot(x, y, z)) continue;
      const d = -(r[6] * x + r[7] * y + r[8] * z);
      if (d < 0.05) continue;
      const a = Math.round((w - 1) / 2 + (((r[0] * x + r[1] * y + r[2] * z) / d) * (w - 1)) / 2 / V.tanX);
      const b = Math.round((h - 1) / 2 - (((r[3] * x + r[4] * y + r[5] * z) / d) * (h - 1)) / 2 / V.tanY);
      if (a < 0 || b < 0 || a >= w || b >= h) continue;
      const i = b * w + a;
      if (!(first[i] > 0) || dist[i] > 1e5) continue;
      if (dist[i] > d + room) through += first[i];
      else if (Math.abs(dist[i] - d) < 0.6 * room) there += first[i];
    }
    skinCells.push(c);
    say.push(there + through > 0.05 ? through / (there + through) : 0);
  }
  // --- a lid is a part of some size, not a speck
  const which = new Map(skinCells.map((c, i) => [c, i]));
  const calm = say.map((_, i) => {
    let s = 0;
    let m = 0;
    for (let z = -2; z <= 2; z++) for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) {
      const j = which.get(skinCells[i] + z * N2 + y * n + x);
      if (j === undefined) continue;
      s += say[j];
      m++;
    }
    return s / m > 0.6;
  });
  const lid = new Uint8Array(skinCells.length);
  const done = new Uint8Array(skinCells.length);
  let open = 0;
  for (let i = 0; i < calm.length; i++) {
    if (!calm[i] || done[i]) continue;
    const part = [i];
    done[i] = 1;
    for (let k = 0; k < part.length; k++) for (let z = -1; z <= 1; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) {
      const j = which.get(skinCells[part[k]] + z * N2 + y * n + x);
      if (j === undefined || done[j] || !calm[j]) continue;
      done[j] = 1;
      part.push(j);
    }
    if (part.length * voxel * voxel < (0.2 * radius) ** 2) continue;
    open += part.length;
    for (const j of part) lid[j] = 1;
  }
  tell(`openings: ${open} of ${skinCells.length} cells of skin`);
  if (!open) return null;
  // --- the walls: everything close to a part of the skin that is there, and not closer to a lid
  const R = SHELL;
  const real = new Float32Array(at.length).fill(99);
  const gone = new Float32Array(at.length).fill(99);
  skinCells.forEach((c, i) => {
    const to = lid[i] ? gone : real;
    for (let z = -R; z <= R; z++) for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) {
      const q = id[c + z * N2 + y * n + x];
      if (!(q >= 0)) continue;
      const d = Math.hypot(x, y, z);
      if (d < to[q]) to[q] = d;
    }
  });
  const before = views.map((V) => ({ ...V, worth: V.first }));
  const votes = count(L, before, spots, L.votes, 0.8);
  const pull = L.pull.slice();
  const start = u.slice();
  for (let q = 0; q < at.length; q++) {
    if (real[q] <= R && real[q] <= gone[q]) {
      pull[q] = 6;
      continue;
    }
    let s = -pull[q];
    for (let b = 0; b < BINS; b++) s += votes[q * BINS + b] * ((b / (BINS - 1)) * 2 - 1);
    if (s > 0) start[q] = 1;
  }
  const next = settle({ ...L, pull }, votes, trust, start, 120);
  for (let q = 0; q < next.length; q++) if (u[q] > next[q]) next[q] = u[q];
  return next;
}

/** The smoothest skin the votes allow. 1 outside, -1 inside, 0 on the skin */
function settle(L: Level, votes: Float32Array, trust: number, start: Float32Array | null, rounds: number): Float32Array {
  const { n, at, id, pull } = L;
  const M = at.length;
  const N2 = n * n;
  // Neighbours ahead and behind in each direction; outside the list all is empty
  const next = new Int32Array(M * 6);
  for (let q = 0; q < M; q++) {
    const c = at[q];
    next[q * 6] = id[c + 1] ?? -1;
    next[q * 6 + 1] = id[c + n] ?? -1;
    next[q * 6 + 2] = id[c + N2] ?? -1;
    next[q * 6 + 3] = id[c - 1] ?? -1;
    next[q * 6 + 4] = id[c - n] ?? -1;
    next[q * 6 + 5] = id[c - N2] ?? -1;
  }
  const u = new Float32Array(M);
  if (start) u.set(start);
  else for (let q = 0; q < M; q++) {
    let s = 0;
    let w = 0.2;
    for (let b = 0; b < BINS; b++) {
      s += votes[q * BINS + b] * ((b / (BINS - 1)) * 2 - 1);
      w += votes[q * BINS + b];
    }
    u[q] = (s - pull[q]) / w;
  }
  const uu = u.slice();
  const px = new Float32Array(M);
  const py = new Float32Array(M);
  const pz = new Float32Array(M);
  const sig = 0.5;
  const tau = 1 / 6;
  const eps = 0.02;
  const s = tau * trust;
  const all = new Float32Array(M);
  for (let q = 0; q < M; q++) for (let b = 0; b < BINS; b++) all[q] += votes[q * BINS + b];
  const gap = 2 / (BINS - 1);
  for (let it = 0; it < rounds; it++) {
    for (let q = 0; q < M; q++) {
      const o = q * 6;
      const v = uu[q];
      const a = next[o];
      const b = next[o + 1];
      const c = next[o + 2];
      let x = (px[q] + sig * ((a < 0 ? 1 : uu[a]) - v)) / (1 + sig * eps);
      let y = (py[q] + sig * ((b < 0 ? 1 : uu[b]) - v)) / (1 + sig * eps);
      let z = (pz[q] + sig * ((c < 0 ? 1 : uu[c]) - v)) / (1 + sig * eps);
      const l = x * x + y * y + z * z;
      if (l > 1) {
        const k = 1 / Math.sqrt(l);
        x *= k;
        y *= k;
        z *= k;
      }
      px[q] = x;
      py[q] = y;
      pz[q] = z;
    }
    for (let q = 0; q < M; q++) {
      const o = q * 6;
      const a = next[o + 3];
      const b = next[o + 4];
      const c = next[o + 5];
      const div = px[q] - (a < 0 ? 0 : px[a]) + py[q] - (b < 0 ? 0 : py[b]) + pz[q] - (c < 0 ? 0 : pz[c]);
      const was = u[q];
      const v = was + tau * div - s * pull[q];
      // The middle of all votes, drawn towards v
      let r = v + s * all[q];
      let mark = -1;
      if (r > -1) {
        let S = 0;
        const base = q * BINS;
        for (let k = 0; k < BINS; k++, mark += gap) {
          S += votes[base + k];
          r = v + s * (all[q] - 2 * S);
          if (r < mark) {
            r = mark;
            break;
          }
          if (r <= mark + gap) break;
        }
      }
      r = r > 1 ? 1 : r < -1 ? -1 : r;
      u[q] = r;
      uu[q] = 2 * r - was;
    }
  }
  return u;
}

/** Values of a coarser level where a finer one has its cells */
function finer(from: Level, u: Float32Array, to: Level): Float32Array {
  const { n, id } = from;
  const out = new Float32Array(to.at.length);
  const k = to.voxel / from.voxel;
  const o = to.corner.map((c, i) => (c - from.corner[i]) / from.voxel);
  const val = (c: number) => (id[c] < 0 ? 1 : u[id[c]]);
  for (let q = 0; q < out.length; q++) {
    const c = to.at[q];
    const x = Math.max(0, Math.min(n - 1.001, o[0] + (c % to.n) * k));
    const y = Math.max(0, Math.min(n - 1.001, o[1] + (((c / to.n) | 0) % to.n) * k));
    const z = Math.max(0, Math.min(n - 1.001, o[2] + ((c / (to.n * to.n)) | 0) * k));
    const a = x | 0;
    const b = y | 0;
    const d = z | 0;
    const f = x - a;
    const g = y - b;
    const h = z - d;
    let s = 0;
    for (let e = 0; e < 8; e++) s += val((d + (e >> 2)) * n * n + (b + ((e >> 1) & 1)) * n + a + (e & 1)) * (e & 1 ? f : 1 - f) * ((e >> 1) & 1 ? g : 1 - g) * (e >> 2 ? h : 1 - h);
    out[q] = s;
  }
  return out;
}

/** The skin as triangles: a corner in every cell the skin passes through (surface nets) */
function skin(L: Level, u: Float32Array): { pos: Float32Array; tri: Uint32Array } {
  const { n, id, voxel, corner } = L;
  const val = (c: number) => (id[c] < 0 ? 1 : u[id[c]]);
  const N2 = n * n;
  const node = new Map<number, number>();
  const pos: number[] = [];
  const tri: number[] = [];
  const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const v = new Float64Array(8);
  const at = (c: number): number => {
    const have = node.get(c);
    if (have !== undefined) return have;
    for (let e = 0; e < 8; e++) v[e] = val(c + (e & 1) + ((e >> 1) & 1) * n + (e >> 2) * N2);
    let x = 0, y = 0, z = 0, m = 0;
    for (const [a, b] of E) {
      if (v[a] < 0 === v[b] < 0) continue;
      const f = v[a] / (v[a] - v[b]);
      x += (a & 1) + f * ((b & 1) - (a & 1));
      y += ((a >> 1) & 1) + f * (((b >> 1) & 1) - ((a >> 1) & 1));
      z += (a >> 2) + f * ((b >> 2) - (a >> 2));
      m++;
    }
    const k = pos.length / 3;
    pos.push(corner[0] + ((c % n) + x / m) * voxel, corner[1] + ((((c / n) | 0) % n) + y / m) * voxel, corner[2] + (((c / N2) | 0) + z / m) * voxel);
    node.set(c, k);
    return k;
  };
  for (let q = 0; q < L.at.length; q++) {
    const c = L.at[q];
    const inside = u[q] < 0;
    // Every step from inside to outside crosses the skin once: a square of the four cells round it
    for (const [d, a, b] of [[1, n, N2], [n, N2, 1], [N2, 1, n]]) {
      for (const way of [1, -1]) {
        const o = c + way * d;
        // Pairs of two listed cells are met from both ends, so they are only taken from the front
        if (id[o] >= 0 && way < 0) continue;
        const other = val(o) < 0;
        if (inside === other) continue;
        const low = way > 0 ? c : o;
        const f = [at(low), at(low - a), at(low - a - b), at(low - b)];
        // Towards the outside
        const out = (way > 0) === inside;
        if (out) tri.push(f[0], f[1], f[2], f[0], f[2], f[3]);
        else tri.push(f[0], f[2], f[1], f[0], f[3], f[2]);
      }
    }
  }
  return { pos: Float32Array.from(pos), tri: Uint32Array.from(tri) };
}

const ballOf = (r: number): number => (4 / 3) * Math.PI * r ** 3;
/** If the outlines leave more than this part of the ball they are looked for in, they say too little */
const NO_IDEA = 0.82;

/** Whether a shape says anything, or is only the ball it was cut from */
export function tellsNothing(pos: Float32Array, tri: Uint32Array, radius: number): boolean {
  let v = 0;
  for (let t = 0; t < tri.length; t += 3) {
    const [a, b, c] = [tri[t] * 3, tri[t + 1] * 3, tri[t + 2] * 3];
    v += pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1]) + pos[a + 1] * (pos[b + 2] * pos[c] - pos[b] * pos[c + 2]) + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]);
  }
  return Math.abs(v) / 6 > NO_IDEA * ballOf(radius * 1.1);
}

/** How far a place lies where nothing of the item can be, as at least two pictures show; 0 or less where it can */
export function emptyBy(shadows: Shadow[]): (x: number, y: number, z: number) => number {
  return (X, Y, Z) => {
    let first = -Infinity;
    let second = -Infinity;
    for (const s of shadows) {
      const r = s.rot;
      const x = X - s.position[0];
      const y = Y - s.position[1];
      const z = Z - s.position[2];
      const d = -(r[6] * x + r[7] * y + r[8] * z);
      if (d < 1e-3) continue;
      const f = s.n / 2 / s.tan / d;
      const u = Math.max(0, Math.min(s.n - 1.001, s.n / 2 - 0.5 + (r[0] * x + r[1] * y + r[2] * z) * f));
      const v = Math.max(0, Math.min(s.n - 1.001, s.n / 2 - 0.5 - (r[3] * x + r[4] * y + r[5] * z) * f));
      const a = u | 0;
      const b = v | 0;
      const g = u - a;
      const h = v - b;
      const q = b * s.n + a;
      const e = -((s.way[q] * (1 - g) + s.way[q + 1] * g) * (1 - h) + (s.way[q + s.n] * (1 - g) + s.way[q + s.n + 1] * g) * h) / 8 / f;
      if (e > first) {
        second = first;
        first = e;
      } else if (e > second) second = e;
    }
    return second;
  };
}

/** The shape the outlines leave, on its own: what at least `need` pictures prove empty is gone */
export function outlineSkin(shadows: Shadow[], centre: V3, radius: number, voxel: number, need: number): { pos: Float32Array; tri: Uint32Array } | null {
  const half = Math.ceil((radius * 1.1) / voxel) + 1;
  const n = 2 * half + 1;
  const corner = centre.map((c) => c - half * voxel) as V3;
  const id = new Int32Array(n * n * n).fill(-1);
  const at: number[] = [];
  const val: number[] = [];
  const band = 4 * voxel;
  const top = new Float64Array(need);
  const S = shadows.map((s) => ({ ...s, f: s.n / 2 / s.tan, m: s.n / 2 - 0.5, end: s.n - 1.001 }));
  for (let k = 1; k < n - 1; k++) for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
    const X = corner[0] + i * voxel;
    const Y = corner[1] + j * voxel;
    const Z = corner[2] + k * voxel;
    if ((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2 > (radius * 1.1) ** 2) continue;
    // The few strongest proofs that it is empty here
    top.fill(-band);
    for (const s of S) {
      const r = s.rot;
      const x = X - s.position[0];
      const y = Y - s.position[1];
      const z = Z - s.position[2];
      const d = -(r[6] * x + r[7] * y + r[8] * z);
      if (d < 1e-3) continue;
      const f = s.f / d;
      const u = Math.max(0, Math.min(s.end, s.m + (r[0] * x + r[1] * y + r[2] * z) * f));
      const v = Math.max(0, Math.min(s.end, s.m - (r[3] * x + r[4] * y + r[5] * z) * f));
      const a = u | 0;
      const b = v | 0;
      const g = u - a;
      const h = v - b;
      const q = b * s.n + a;
      let e = (-((s.way[q] * (1 - g) + s.way[q + 1] * g) * (1 - h) + (s.way[q + s.n] * (1 - g) + s.way[q + s.n + 1] * g) * h) / 8) / f;
      if (e <= top[need - 1]) continue;
      if (e > band) e = band;
      let p = need - 1;
      for (; p > 0 && top[p - 1] < e; p--) top[p] = top[p - 1];
      top[p] = e;
      if (top[need - 1] >= band) break;
    }
    if (top[need - 1] >= band) continue;
    id[(k * n + j) * n + i] = at.length;
    at.push((k * n + j) * n + i);
    val.push(top[need - 1] / band);
  }
  if (!at.length) return null;
  const none = new Float32Array(0);
  return skin({ n, voxel, corner, at: Int32Array.from(at), id, votes: none, pull: none, rim: none, band }, Float32Array.from(val));
}

const both = (a: Float32Array, b: Float32Array): Float32Array => {
  const c = new Float32Array(a.length + b.length);
  c.set(a);
  c.set(b, a.length);
  return c;
};

export function buildSolid(views: SolidView[], shadows: Shadow[], spots: Float32Array, centre: V3, radius: number, options: SolidOptions = {}): { pos: Float32Array; tri: Uint32Array; voxel: number } | null {
  const trust = options.trust ?? 0.15;
  const full = options.full ?? 0.15;
  const fine = radius / (options.detail ?? 60);
  let t = Date.now();
  const lap = () => {
    const d = Date.now() - t;
    t = Date.now();
    return `${d} ms`;
  };
  const rough = openLevel(shadows, centre, radius, fine * 2, fine * 5, full);
  tell('rough cells', rough.at.length, 'of', rough.n ** 3, lap());
  if (!rough.at.length) return null;
  // Without any room in sight the outlines rule nothing out, and what would be left is a ball
  let within = 0;
  for (const v of rough.rim) if (v < 0) within++;
  if (within * rough.voxel ** 3 > NO_IDEA * ballOf(radius * 1.1)) return null;
  let seen = views.map(weigh);
  const fixed = both(spots, notSeenThrough(rimSpots(rough, shadows, centre, radius), seen, 0.12 * radius));
  let u0 = settle(rough, count(rough, seen, fixed, rough.votes), trust * 2, null, 150);
  tell('settled', lap());
  for (let round = 0; round < 3 && seen.length; round++) {
    seen = settleViews(rough, u0, seen, fine);
    u0 = settle(rough, count(rough, seen, fixed, rough.votes), trust * 2, u0, 60);
  }
  tell('views set right', lap());
  const sharp = openLevel(shadows, centre, radius, fine, fine * 5, full);
  tell('fine cells', sharp.at.length, 'of', sharp.n ** 3, lap());
  const edge = notSeenThrough(rimSpots(sharp, shadows, centre, radius), seen, 0.12 * radius);
  tell('outline spots', edge.length / 7, lap());
  const v1 = count(sharp, seen, both(spots, edge), sharp.votes);
  tell('votes', lap());
  const u1 = settle(sharp, v1, trust, finer(rough, u0, sharp), 60);
  tell('settled', lap());
  const u2 = hollow(sharp, u1, seen, both(spots, edge), radius, trust);
  if (u2) tell('hollow', lap());
  const s = skin(sharp, u2 ?? u1);
  tell('skin', s.tri.length / 3, lap());
  return { ...s, voxel: fine };
}

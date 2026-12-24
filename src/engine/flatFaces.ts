import { tell } from './log';

/**
 * Lays the flat faces of an item exactly flat, and those of a box at right angles.
 *
 * A scan leaves waves of about a hundredth of the item's size on everything. On a box, a phone or a motor the eye sees
 * them at once, because it knows that such a face is flat. So large faces are looked for, and what lies within the waves
 * of one is moved onto its plane. Real steps, such as a rim or a socket, stand out further and stay.
 */

type V3 = [number, number, number];

interface Skin {
  pos: Float32Array;
  ghost: Uint8Array;
  tri: Uint32Array;
}

interface Face {
  /** Outwards */
  n: V3;
  d: number;
  /** The plane it is moved to */
  toN: V3;
  toD: number;
  area: number;
  on: Int32Array;
  /** How far its direction turns from the middle to the rim: hardly at all if it is really flat */
  turns: number;
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>, o = 0): number => a[0] * b[o] + a[1] * b[o + 1] + a[2] * b[o + 2];
const unit = (v: V3): V3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The direction in which a cloud of points, given by its sums of products, is thinnest */
function thinnest(C: number[]): V3 {
  // Largest direction of (trace - C), by repeating
  const t = C[0] + C[3] + C[5];
  let v: V3 = [0.5, 0.6, 0.62];
  const M = [t - C[0], -C[1], -C[2], t - C[3], -C[4], t - C[5]];
  for (let it = 0; it < 200; it++) {
    const w: V3 = [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[1] * v[0] + M[3] * v[1] + M[4] * v[2], M[2] * v[0] + M[4] * v[1] + M[5] * v[2]];
    const u = unit(w);
    const near = Math.abs(dot(u, v));
    v = u;
    if (near > 1 - 1e-12) break;
  }
  return v;
}

/** Surface around each corner, and its direction averaged over a few steps around */
function facing(pos: Float32Array, tri: Uint32Array, rounds: number): { nor: Float32Array; size: Float32Array } {
  const n = pos.length / 3;
  const raw = new Float32Array(n * 3);
  const size = new Float32Array(n);
  for (let t = 0; t < tri.length; t += 3) {
    const [a, b, c] = [tri[t] * 3, tri[t + 1] * 3, tri[t + 2] * 3];
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const s = Math.hypot(x, y, z) / 6;
    for (const i of [a, b, c]) {
      raw[i] += x;
      raw[i + 1] += y;
      raw[i + 2] += z;
      size[i / 3] += s;
    }
  }
  let nor = raw;
  for (let r = 0; r < rounds; r++) {
    const next = nor.slice();
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) {
      const a = tri[t + e] * 3;
      const b = tri[t + ((e + 1) % 3)] * 3;
      for (let k = 0; k < 3; k++) {
        next[a + k] += nor[b + k];
        next[b + k] += nor[a + k];
      }
    }
    nor = next;
  }
  for (let i = 0; i < n; i++) {
    const l = Math.hypot(nor[i * 3], nor[i * 3 + 1], nor[i * 3 + 2]) || 1;
    for (let k = 0; k < 3; k++) nor[i * 3 + k] /= l;
  }
  return { nor, size };
}

/** A face of a box may turn this much, as the scan's own waves add to it */
const SLIGHT = 0.33;
/** But where nothing else says that a side is flat, this much is a gentle curve. Made flat, it would get ridges along its rim */
const FLAT = 0.235;

function findFaces(pos: Float32Array, nor: Float32Array, size: Float32Array, tri: Uint32Array, grain: number): Face[] {
  const n = size.length;
  const total = size.reduce((s, v) => s + v, 0);
  const free = Uint8Array.from(size, (v) => (v > 0 ? 1 : 0));
  // Points to try, taken in a mixed but always equal order, larger pieces of surface more often
  let state = 17;
  const dice = () => ((state = (state * 48271) % 2147483647) - 1) / 2147483646;
  const some: number[] = [];
  const step = Math.max(1, Math.floor(n / 9000));
  for (let i = 0; i < n; i += step) if (free[i]) some.push(i);
  const out: Face[] = [];
  for (let round = 0; round < 14; round++) {
    const left = some.filter((i) => free[i]);
    if (left.length < 60) break;
    let best = -1;
    let most = 0;
    for (let k = 0; k < 260; k++) {
      const i = left[(dice() * left.length) | 0];
      const N: V3 = [nor[i * 3], nor[i * 3 + 1], nor[i * 3 + 2]];
      const d = dot(N, pos, i * 3);
      let s = 0;
      for (const j of left) if (dot(N, nor, j * 3) > 0.9 && Math.abs(dot(N, pos, j * 3) - d) < 2 * grain) s += size[j];
      if (s > most) {
        most = s;
        best = i;
      }
    }
    if (best < 0 || most * step < total * 0.02) break;
    let N: V3 = [nor[best * 3], nor[best * 3 + 1], nor[best * 3 + 2]];
    let d = dot(N, pos, best * 3);
    let on: number[] = [];
    let mu: V3 = [0, 0, 0];
    for (let it = 0; it < 12; it++) {
      on = [];
      let W = 0;
      const m = [0, 0, 0];
      const w: number[] = [];
      for (let i = 0; i < n; i++) {
        if (!free[i] || dot(N, nor, i * 3) < 0.88) continue;
        const e = dot(N, pos, i * 3) - d;
        if (Math.abs(e) > 3.2 * grain) continue;
        const k = size[i] / (1 + (e / (1.5 * grain)) ** 2);
        on.push(i);
        w.push(k);
        W += k;
        for (let c = 0; c < 3; c++) m[c] += k * pos[i * 3 + c];
      }
      if (on.length < 40) break;
      mu = [m[0] / W, m[1] / W, m[2] / W];
      const C = [0, 0, 0, 0, 0, 0];
      on.forEach((i, q) => {
        const x = pos[i * 3] - mu[0], y = pos[i * 3 + 1] - mu[1], z = pos[i * 3 + 2] - mu[2];
        C[0] += w[q] * x * x;
        C[1] += w[q] * x * y;
        C[2] += w[q] * x * z;
        C[3] += w[q] * y * y;
        C[4] += w[q] * y * z;
        C[5] += w[q] * z * z;
      });
      const next = thinnest(C);
      const s = Math.sign(dot(next, N)) || 1;
      N = [next[0] * s, next[1] * s, next[2] * s];
      d = dot(N, mu);
    }
    // Only the largest connected patch is a face; the same plane may cut something else elsewhere
    const patch = largestPatch(on, tri, n, size);
    for (const i of on) free[i] = 0;
    const area = patch.reduce((s, i) => s + size[i], 0);
    if (area < total * 0.025) continue;
    const turns = bend(patch, pos, nor, size, N, mu);
    if (turns > SLIGHT) continue;
    out.push({ n: N, d, toN: N, toD: d, area: area / total, on: Int32Array.from(patch), turns });
  }
  return out;
}

function largestPatch(on: number[], tri: Uint32Array, n: number, size: Float32Array): number[] {
  const top = new Int32Array(n).fill(-1);
  for (const i of on) top[i] = i;
  const find = (a: number): number => {
    while (top[a] !== a) a = top[a] = top[top[a]];
    return a;
  };
  for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) {
    const a = tri[t + e];
    const b = tri[t + ((e + 1) % 3)];
    if (top[a] >= 0 && top[b] >= 0) top[find(b)] = find(a);
  }
  const area = new Map<number, number>();
  for (const i of on) area.set(find(i), (area.get(find(i)) ?? 0) + size[i]);
  let best = -1;
  let most = 0;
  for (const [r, a] of area) if (a > most) {
    most = a;
    best = r;
  }
  return on.filter((i) => find(i) === best);
}

/** A round side looks flat too where it is cut short. But its direction changes steadily from one end to the other */
function bend(on: number[], pos: Float32Array, nor: Float32Array, size: Float32Array, N: V3, mu: V3): number {
  const u = unit(cross(N, Math.abs(N[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0]));
  const v = cross(N, u);
  // Directions as a straight-line function of the place: the slope tells how much it is bent
  const S = [0, 0, 0];
  const G = [0, 0, 0, 0];
  let W = 0;
  const m = [0, 0, 0, 0];
  for (const i of on) {
    const p: V3 = [pos[i * 3] - mu[0], pos[i * 3 + 1] - mu[1], pos[i * 3 + 2] - mu[2]];
    const w = size[i];
    W += w;
    m[0] += w * dot(p, u);
    m[1] += w * dot(p, v);
    m[2] += w * dot(u, nor, i * 3);
    m[3] += w * dot(v, nor, i * 3);
  }
  for (let k = 0; k < 4; k++) m[k] /= W;
  for (const i of on) {
    const p: V3 = [pos[i * 3] - mu[0], pos[i * 3 + 1] - mu[1], pos[i * 3 + 2] - mu[2]];
    const a = dot(p, u) - m[0];
    const b = dot(p, v) - m[1];
    const x = dot(u, nor, i * 3) - m[2];
    const y = dot(v, nor, i * 3) - m[3];
    const w = size[i] / W;
    S[0] += w * a * a;
    S[1] += w * a * b;
    S[2] += w * b * b;
    G[0] += w * a * x;
    G[1] += w * b * x;
    G[2] += w * a * y;
    G[3] += w * b * y;
  }
  const det = S[0] * S[2] - S[1] * S[1];
  if (!(det > 1e-20)) return Infinity;
  // Slope of the direction, as a symmetric table; its largest value times the half width is the turn at the rim
  const xx = (G[0] * S[2] - G[1] * S[1]) / det;
  const xy = (G[1] * S[0] - G[0] * S[1]) / det;
  const yx = (G[2] * S[2] - G[3] * S[1]) / det;
  const yy = (G[3] * S[0] - G[2] * S[1]) / det;
  const c = (xy + yx) / 2;
  const mid = (xx + yy) / 2;
  const off = Math.hypot((xx - yy) / 2, c);
  const turn = (k: number, x: number, y: number) => Math.abs(k) * 1.7 * Math.sqrt(Math.max(0, S[0] * x * x + 2 * S[1] * x * y + S[2] * y * y));
  const th = 0.5 * Math.atan2(2 * c, xx - yy);
  // Bulging out like a can counts in full, a dent less: those are mostly the scan's own
  const worst = Math.max(...[[mid + off, Math.cos(th), Math.sin(th)], [mid - off, -Math.sin(th), Math.cos(th)]].map(([k, x, y]) => turn(k, x, y) * (k > 0 ? 1 : 0.6)));
  tell(`face ${N.map((v) => v.toFixed(2))} turns by ${worst.toFixed(2)} (${(mid + off).toFixed(2)} ${(mid - off).toFixed(2)})`);
  return worst;
}

/** Faces that are nearly at right angles to each other, as on a box, are put exactly so */
function square(faces: Face[]): boolean {
  if (faces.length < 3) return false;
  let best: { Q: V3[]; area: number; own: [Face, number, number][] } | null = null;
  for (const a of faces) for (const b of faces) {
    if (Math.abs(dot(a.n, b.n)) > 0.2) continue;
    let Q: V3[] = [a.n, unit(cross(cross(a.n, b.n), a.n)), unit(cross(a.n, b.n))];
    let own: [Face, number, number][] = [];
    for (let it = 0; it < 4; it++) {
      own = [];
      for (const f of faces) {
        const c = Q.map((q) => dot(q, f.n));
        const k = [0, 1, 2].reduce((p, q) => (Math.abs(c[q]) > Math.abs(c[p]) ? q : p));
        if (Math.abs(c[k]) > 0.978) own.push([f, k, Math.sign(c[k])]);
      }
      // Each axis is the average of its faces, then all three are set at right angles again
      const sum: V3[] = Q.map(() => [0, 0, 0]);
      for (const [f, k, s] of own) for (let c = 0; c < 3; c++) sum[k][c] += s * f.area * f.n[c];
      const weight = sum.map((s) => Math.hypot(...s));
      Q = Q.map((q, k) => (weight[k] > 0 ? unit(sum[k]) : q));
      for (let r = 0; r < 30; r++) {
        const next = Q.map((q) => q.slice() as V3);
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
          if (i === j) continue;
          const share = (weight[j] + 0.01) / (weight[i] + weight[j] + 0.02);
          const e = dot(Q[i], Q[j]) * share;
          for (let c = 0; c < 3; c++) next[i][c] -= e * Q[j][c];
        }
        Q = next.map(unit);
      }
    }
    const area = own.reduce((s, o) => s + o[0].area, 0);
    if (!best || area > best.area) best = { Q, area, own };
  }
  if (!best || best.area < 0.42 || best.own.length < 4 || new Set(best.own.map((o) => o[1])).size < 2) return false;
  if (best.own.length < 5 && new Set(best.own.map((o) => o[1])).size < 3) return false;
  for (const [f, k, s] of best.own) f.toN = best.Q[k].map((v) => v * s) as V3;
  return true;
}

/**
 * @param empty how far a place lies where nothing of the item can be, in units of length; 0 or less where it can
 */
export function layFlat<T extends Skin>(skin: T, grain: number, empty?: (x: number, y: number, z: number) => number): { skin: T | Skin; sides: V3[]; box: boolean } {
  const { pos, tri } = skin;
  const n = pos.length / 3;
  const { nor, size } = facing(pos, tri, 7);
  let faces = findFaces(pos, nor, size, tri, grain);
  const box = square(faces);
  if (!box) faces = faces.filter((f) => f.turns <= FLAT);
  if (!faces.length) return { skin, sides: [], box };
  for (const f of faces) {
    // As far out as most of the face lies
    const h: [number, number][] = [];
    for (const i of f.on) h.push([dot(f.toN, pos, i * 3), size[i]]);
    h.sort((a, b) => a[0] - b[0]);
    const half = h.reduce((s, v) => s + v[1], 0) / 2;
    let s = 0;
    for (const [v, w] of h) {
      s += w;
      if (s >= half) {
        f.toD = v;
        break;
      }
    }
  }
  const move = new Float32Array(n * 3);
  const firm = new Uint8Array(n);
  const ON = 3.2 * grain;
  const own = new Int32Array(n).fill(-1);
  faces.forEach((f, k) => f.on.forEach((i) => (own[i] = k)));
  // Out to where the next face begins: the scan rounds edges off a little
  const next = new Set<number>();
  for (let ring = 0; ring < 6; ring++) {
    const found: [number, number][] = [];
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) {
      const a = tri[t + e];
      const b = tri[t + ((e + 1) % 3)];
      for (const [i, j] of [[a, b], [b, a]]) {
        if (own[i] < 0 || own[j] >= 0) continue;
        const f = faces[own[i]];
        const e2 = dot(f.n, pos, j * 3) - f.d;
        if (Math.abs(e2) < ON && dot(f.n, nor, j * 3) > 0.62) found.push([j, own[i]]);
      }
    }
    for (const [j, k] of found) {
      const better = own[j] < 0 || Math.abs(dot(faces[k].n, pos, j * 3) - faces[k].d) < Math.abs(dot(faces[own[j]].n, pos, j * 3) - faces[own[j]].d);
      if (better && (own[j] < 0 || next.has(j))) {
        own[j] = k;
        next.add(j);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const f = faces[own[i]];
    if (!f) continue;
    const e = Math.abs(dot(f.n, pos, i * 3) - f.d);
    // What stands out by more than the waves is really there; in between it goes over gently
    const k = e < ON * 0.62 ? 1 : Math.max(0, 1 - (e - ON * 0.62) / (ON * 0.38));
    if (k <= 0) continue;
    const h = (f.toD - dot(f.toN, pos, i * 3)) * k;
    let share = 1;
    if (empty && h > 0) {
      const at = (s: number) => empty(pos[i * 3] + f.toN[0] * h * s, pos[i * 3 + 1] + f.toN[1] * h * s, pos[i * 3 + 2] + f.toN[2] * h * s);
      if (at(1) > 0.8 * grain) for (share = 0.75; share > 0 && at(share) > 0.8 * grain; ) share -= 0.25;
    }
    for (let c = 0; c < 3; c++) move[i * 3 + c] = f.toN[c] * h * share;
    firm[i] = 1;
  }
  // The rest goes along with the faces around it, so no step appears where they meet
  const near: number[][] = Array.from({ length: n }, () => []);
  for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) {
    const a = tri[t + e];
    const b = tri[t + ((e + 1) % 3)];
    if (!firm[a]) near[a].push(b);
    if (!firm[b]) near[b].push(a);
  }
  const loose = Array.from({ length: n }, (_, i) => i).filter((i) => near[i].length);
  for (let round = 0; round < 60; round++)
    for (let q = 0; q < loose.length; q++) {
      const i = loose[round % 2 ? loose.length - 1 - q : q];
      for (let k = 0; k < 3; k++) {
        let sum = 0;
        for (const c of near[i]) sum += move[c * 3 + k];
        // A light pull back to its own place, so that far from any face nothing moves
        move[i * 3 + k] += 1.6 * ((0.997 * sum) / near[i].length - move[i * 3 + k]);
      }
    }
  const out = pos.slice();
  for (let i = 0; i < out.length; i++) out[i] += move[i];
  return { skin: { pos: out, ghost: skin.ghost, tri }, sides: faces.map((f) => f.toN), box };
}

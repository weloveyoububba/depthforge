import { edgeSpots, outlineSkin, tellsNothing, type Shadow } from './solidItem';
import { tell } from './log';

/**
 * Puts the pictures of a turned item exactly in place by its outlines.
 *
 * How the item was turned comes from spots followed over it. On a plain thing there are few of those, and after a quick
 * flip a whole part of the recording can sit some degrees off. But the outline is sharp in every picture, and all outlines
 * belong to one and the same shape. So a shape is made from all outlines, then every picture is moved a little until its own
 * outline fits that shape, and so on in turns. Pictures that share many spots hold on to each other while they move, so a
 * part that is off moves as one.
 */
export interface AlignInput {
  /** Where each picture was taken by the first guess, and what it proves */
  shadows: Shadow[];
  /** Pairs of pictures and how many spots both show */
  links: [number, number, number][];
  centre: [number, number, number];
  radius: number;
}

export interface Aligned {
  /** `good` is false for a picture that contradicts all others */
  placed: { position: [number, number, number]; rot: Float64Array; good: boolean }[];
  /** The middle of the item and the ball that just holds it */
  centre: [number, number, number];
  radius: number;
  /** For each picture, how far away the shape is that the outlines leave: across and down from 0 to 1, 1 / distance */
  depth: Float32Array[];
  /** Likewise: the places on it that the outlines fix exactly, where this picture shows them */
  edges: Float32Array[];
  /** 1 / distance of the shape, n x n as the shadows, 0 beside it: the surface can't be nearer than this */
  first: Float32Array[];
  /** Nor farther than this: a little before the line of sight leaves the shape again */
  last: Float32Array[];
}

/** The thinnest wall a cup or the like is given, as a share of the item's radius */
const WALL = 0.067;

/** Turn by a small amount about the world's axes, w: an angle vector */
function turnBy(w: ArrayLike<number>): number[] {
  const a = Math.hypot(w[0], w[1], w[2]);
  const s = a < 1e-9 ? 1 : Math.sin(a) / a;
  const k = a < 1e-9 ? 0.5 : (1 - Math.cos(a)) / (a * a);
  const [x, y, z] = [w[0], w[1], w[2]];
  return [1 - k * (y * y + z * z), k * x * y - s * z, k * x * z + s * y, k * x * y + s * z, 1 - k * (x * x + z * z), k * y * z - s * x, k * x * z - s * y, k * y * z + s * x, 1 - k * (x * x + y * y)];
}

/** Solves A x = b for a symmetric positive A, in place */
function cholesky(A: Float64Array, b: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    let d = A[j * n + j];
    for (let k = 0; k < j; k++) d -= A[j * n + k] ** 2;
    if (!(d > 0)) return false;
    d = Math.sqrt(d);
    A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = s / d;
    }
  }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k];
    b[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
    b[i] = s / A[i * n + i];
  }
  return true;
}

/** How a shape shows in one picture: the way from each cell inside to its rim, in cells; 0 outside */
function castOf(s: Shadow, pos: Float32Array, tri: Uint32Array, uv: Float32Array, map: Float32Array): void {
  const { rot: r, position: p, n } = s;
  const nv = pos.length / 3;
  for (let i = 0; i < nv; i++) {
    const x = pos[i * 3] - p[0];
    const y = pos[i * 3 + 1] - p[1];
    const z = pos[i * 3 + 2] - p[2];
    const d = -(r[6] * x + r[7] * y + r[8] * z);
    const f = n / 2 / s.tan / d;
    uv[i * 3] = n / 2 - 0.5 + (r[0] * x + r[1] * y + r[2] * z) * f;
    uv[i * 3 + 1] = n / 2 - 0.5 - (r[3] * x + r[4] * y + r[5] * z) * f;
    uv[i * 3 + 2] = d;
  }
  map.fill(0);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
    const x0 = uv[a], y0 = uv[a + 1], x1 = uv[b], y1 = uv[b + 1], x2 = uv[c], y2 = uv[c + 1];
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    // The far side casts the same shape as the near side
    if (!(area > 0)) continue;
    const X0 = Math.max(0, Math.ceil(Math.min(x0, x1, x2))), X1 = Math.min(n - 1, Math.floor(Math.max(x0, x1, x2)));
    const Y0 = Math.max(0, Math.ceil(Math.min(y0, y1, y2))), Y1 = Math.min(n - 1, Math.floor(Math.max(y0, y1, y2)));
    for (let y = Y0; y <= Y1; y++) for (let x = X0; x <= X1; x++) {
      if ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0) < 0) continue;
      if ((x2 - x1) * (y - y1) - (x - x1) * (y2 - y1) < 0) continue;
      if ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2) < 0) continue;
      map[y * n + x] = 1;
    }
  }
  // Way to the rim in two sweeps, good to a few percent
  const D = Math.SQRT2;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x;
    if (!map[i]) continue;
    let v = 1e3;
    if (x > 0) v = Math.min(v, map[i - 1] + 1);
    if (y > 0) v = Math.min(v, map[i - n] + 1);
    if (x > 0 && y > 0) v = Math.min(v, map[i - n - 1] + D);
    if (x < n - 1 && y > 0) v = Math.min(v, map[i - n + 1] + D);
    map[i] = v;
  }
  for (let y = n - 1; y >= 0; y--) for (let x = n - 1; x >= 0; x--) {
    const i = y * n + x;
    if (!map[i]) continue;
    let v = map[i];
    if (x < n - 1) v = Math.min(v, map[i + 1] + 1);
    if (y < n - 1) v = Math.min(v, map[i + n] + 1);
    if (x < n - 1 && y < n - 1) v = Math.min(v, map[i + n + 1] + D);
    if (x > 0 && y < n - 1) v = Math.min(v, map[i + n - 1] + D);
    map[i] = v;
  }
}

/** Places on the rim of a shape as a picture shows it, and how far off the picture's own outline is there */
interface Rim {
  /** Corners of the shape at its rim, all of them */
  count: number;
  /** For every one that can be compared: cells off (positive: the outline lies further out), weight, and how that changes when the item turns and shifts */
  off: number[];
  weight: number[];
  slope: number[];
}

function rimOf(s: Shadow, pos: Float32Array, tri: Uint32Array, c: ArrayLike<number>, radius: number, reach: number, soft: number, uv: Float32Array): Rim {
  const { n, rot: r, way } = s;
  const nv = pos.length / 3;
  const cast = new Float32Array(n * n);
  castOf(s, pos, tri, uv, cast);
  const seen = new Uint8Array(n * n);
  const out: Rim = { count: 0, off: [], weight: [], slope: [] };
  for (let i = 0; i < nv; i++) {
    const u = uv[i * 3];
    const v = uv[i * 3 + 1];
    const d = uv[i * 3 + 2];
    const x = Math.round(u);
    const y = Math.round(v);
    if (x < 2 || y < 2 || x > n - 3 || y > n - 3) continue;
    const at = y * n + x;
    if (!(cast[at] > 0 && cast[at] < 1.5) || seen[at]) continue;
    seen[at] = 1;
    out.count++;
    const x0 = u | 0;
    const y0 = v | 0;
    const q = y0 * n + x0;
    const fx = u - x0;
    const fy = v - y0;
    const e = ((way[q] * (1 - fx) + way[q + 1] * fx) * (1 - fy) + (way[q + n] * (1 - fx) + way[q + n + 1] * fx) * fy) / 8 - 0.8;
    if (e > reach || e < -15) continue;
    // Which way the room lies, by the picture and by the shape
    const gx = (way[q + 1] - way[q - 1] + way[q + n + 1] - way[q + n - 1]) / 32;
    const gy = (way[q + n] - way[q - n] + way[q + n + 1] - way[q - n + 1]) / 32;
    const hx = cast[q + 1] - cast[q - 1] + cast[q + n + 1] - cast[q + n - 1];
    const hy = cast[q + n] - cast[q - n] + cast[q + n + 1] - cast[q - n + 1];
    const fit = (gx * hx + gy * hy) / (Math.hypot(gx, gy) * Math.hypot(hx, hy) + 1e-6);
    if (fit < 0.5) continue;
    // How the spot moves in the picture when the item turns and shifts, in the world's directions
    const f = n / 2 / s.tan / d;
    const X = (u - (n / 2 - 0.5)) / f;
    const Y = -(v - (n / 2 - 0.5)) / f;
    const a = gx * f;
    const b = -gy * f;
    const k = (gx * f * X - gy * f * Y) / d;
    const wx = r[0] * a + r[3] * b + r[6] * k;
    const wy = r[1] * a + r[4] * b + r[7] * k;
    const wz = r[2] * a + r[5] * b + r[8] * k;
    const px = pos[i * 3] - c[0];
    const py = pos[i * 3 + 1] - c[1];
    const pz = pos[i * 3 + 2] - c[2];
    out.off.push(e);
    out.weight.push((fit * fit) / (1 + (e / soft) ** 2));
    out.slope.push(py * wz - pz * wy, pz * wx - px * wz, px * wy - py * wx, wx * radius, wy * radius, wz * radius);
  }
  return out;
}

/** The item turned and shifted by x looks the same from here as if the camera went the other way */
function step(s: Shadow, x: ArrayLike<number>, c: ArrayLike<number>, radius: number): Shadow {
  const M = turnBy(x);
  const r = s.rot;
  const R = new Float64Array(9);
  for (let a = 0; a < 3; a++) for (let g = 0; g < 3; g++) R[a * 3 + g] = r[a * 3] * M[g] + r[a * 3 + 1] * M[3 + g] + r[a * 3 + 2] * M[6 + g];
  const v = [0, 1, 2].map((a) => s.position[a] - c[a] - x[3 + a] * radius);
  return { ...s, rot: R, position: [0, 1, 2].map((a) => c[a] + M[a] * v[0] + M[3 + a] * v[1] + M[6 + a] * v[2]) as [number, number, number] };
}

/** Pictures that hold firmly together, as they share many spots */
function partsOf(n: number, links: [number, number, number][], firm: number): number[][] {
  const top = Array.from({ length: n }, (_, i) => i);
  const find = (a: number): number => {
    while (top[a] !== a) a = top[a] = top[top[a]];
    return a;
  };
  for (const [i, j, k] of links) if (k >= firm) top[find(i)] = find(j);
  const out = new Map<number, number[]>();
  for (let i = 0; i < n; i++) out.set(find(i), [...(out.get(find(i)) ?? []), i]);
  return [...out.values()].sort((a, b) => b.length - a.length);
}

/**
 * A part that hangs on the rest by a few spots only can be many degrees off, too far to slide into place by itself. So it is
 * tried in several directions against the shape that the outlines of all others leave. Returns how to move it, or null.
 */
function retry(
  own: Shadow[],
  shape: { pos: Float32Array; tri: Uint32Array },
  c: [number, number, number],
  radius: number,
  /** In every direction, not just nearby: for a part that is plainly wrong */
  anywhere = false,
  /** How believable it is that the item stood like this just then, 0 to 1 */
  likely: (move: number[][]) => number = () => 1
): { move: Shadow[]; by: number[]; from: number; to: number } | null {
  const uv = new Float32Array(shape.pos.length);
  const few = (most: number) => own.filter((_, i) => i % Math.max(1, Math.ceil(own.length / most)) === 0);
  let some = few(7);
  /** Slides the part into place from where it is; the lower the score the better it fits */
  const slide = (start: number[][], rounds: number): { x: number[][]; score: number } => {
    const steps = start.slice();
    let now = some.map((s) => start.reduce((p, x) => step(p, x, c, radius), s));
    let score = Infinity;
    for (let it = 0; it <= rounds; it++) {
      const A = new Float64Array(36);
      const b = new Float64Array(6);
      let sum = 0;
      let all = 0;
      for (const s of now) {
        const rim = rimOf(s, shape.pos, shape.tri, c, radius, 14, 3, uv);
        all += rim.count;
        sum += 0.3 * (rim.count - rim.off.length);
        rim.off.forEach((e, k) => {
          // Beyond its own outline the shape may stand out, where only this part can tell that nothing is there. But it can't fall short
          const say = e > 0 ? 1 : 0.35;
          sum += say * Math.min(1, (e / 4) ** 2);
          const w = say * rim.weight[k];
          for (let p = 0; p < 6; p++) {
            b[p] -= w * rim.slope[k * 6 + p] * e;
            for (let q = 0; q <= p; q++) A[p * 6 + q] += w * rim.slope[k * 6 + p] * rim.slope[k * 6 + q];
          }
        });
      }
      score = sum / Math.max(1, all);
      if (it === rounds) break;
      for (let p = 0; p < 6; p++) A[p * 7] = A[p * 7] * 1.02 + 20;
      if (!cholesky(A, b, 6)) break;
      const x = Array.from(b);
      steps.push(x);
      now = now.map((s) => step(s, x, c, radius));
    }
    return { x: steps, score };
  };
  const stay = slide([], 6);
  const a = 0.26;
  let starts: number[][] = [];
  for (let k = 0; k < 3; k++) for (const g of [-2 * a, -a, a, 2 * a]) starts.push([0, 1, 2].map((q) => (q === k ? g : 0)));
  for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) for (const g of [-a, a]) for (const h of [-a, a]) starts.push([0, 1, 2].map((k) => (k === p ? g : k === q ? h : 0)));
  if (anywhere) {
    // First a quick look at many directions with a few pictures, then a closer one at the most promising
    some = few(4);
    const all: { s: number[]; score: number }[] = [];
    for (let i = 0; i < 500; i++) {
      // Evenly spread over all turns there are (Shoemake), always the same ones
      const [u, v, w] = [(i + 0.5) / 500, (i * 0.7548776662) % 1, (i * 0.5698402909) % 1];
      const q = [Math.sqrt(1 - u) * Math.sin(2 * Math.PI * v), Math.sqrt(1 - u) * Math.cos(2 * Math.PI * v), Math.sqrt(u) * Math.sin(2 * Math.PI * w), Math.sqrt(u) * Math.cos(2 * Math.PI * w)];
      const g = q[3] < 0 ? -1 : 1;
      const half = Math.acos(Math.min(1, Math.abs(q[3])));
      const k = half < 1e-6 ? 2 : (2 * half) / Math.sin(half);
      const s = [q[0] * g * k, q[1] * g * k, q[2] * g * k, 0, 0, 0];
      all.push({ s, score: slide([s], 0).score });
    }
    all.sort((p, q) => p.score - q.score);
    some = few(7);
    starts = all.slice(0, 26).map((v) => v.s);
  }
  let best = stay;
  let worth = stay.score / (0.3 + 0.7 * likely([]));
  for (const s of starts) {
    const t = slide([[s[0], s[1], s[2], 0, 0, 0]], anywhere ? 9 : 4);
    const v = t.score / (0.3 + 0.7 * likely(t.x));
    if (v < worth) {
      best = t;
      worth = v;
    }
  }
  tell(`  part from ${own[0].time.toFixed(1)} s, ${own.length} pictures: ${stay.score.toFixed(3)} as it is, ${best.score.toFixed(3)} at best`);
  if (best === stay || best.score > 0.8 * stay.score) return null;
  const by = [0, 0, 0, 0, 0, 0];
  let move = own;
  for (const x of best.x) {
    move = move.map((s) => step(s, x, c, radius));
    x.forEach((v, k) => (by[k] += v));
  }
  return { move, by, from: stay.score, to: best.score };
}

/** How much of a shape lies where this picture clearly shows the room, as a part of what it covers there */
function denied(s: Shadow, pos: Float32Array, tri: Uint32Array, uv: Float32Array): number {
  const cast = new Float32Array(s.n * s.n);
  castOf(s, pos, tri, uv, cast);
  let red = 0;
  let all = 0;
  for (let i = 0; i < cast.length; i++) if (cast[i] > 1.2) {
    all++;
    if (s.way[i] < -2 * 8) red++;
  }
  return all ? red / all : 1;
}

export async function alignOutlines(m: AlignInput, onRound: (done: number, all: number) => Promise<boolean>): Promise<Aligned | null> {
  const { centre: c, radius } = m;
  let now: Shadow[] = m.shadows.slice();
  const N = now.length;
  const U = N * 6;
  /** What each picture has moved so far: turn, then shift in radii */
  const moved = new Float64Array(U);
  const parts = partsOf(N, m.links, 40);
  /** Pictures that contradict all others, as they are out of place or their outline is wrong. They follow along without a say */
  let good: boolean[] = new Array(N).fill(true);
  const ROUNDS = 14;
  let links = m.links;
  /** How far the item would have jumped between a part and what was filmed right before and after it */
  const jumpOf = (own: number[]) => (x: number[][]): number => {
    let worth = 1;
    const inside = own.slice().sort((a, b) => now[a].time - now[b].time);
    for (const [i, way] of [[inside[0], -1], [inside[inside.length - 1], 1]]) {
      let near = -1;
      now.forEach((s, j) => {
        if (own.includes(j) || !good[j] || (s.time - now[i].time) * way < 0) return;
        if (near < 0 || Math.abs(s.time - now[i].time) < Math.abs(now[near].time - now[i].time)) near = j;
      });
      if (near < 0) continue;
      const gap = Math.abs(now[near].time - now[i].time);
      if (gap > 1.5) continue;
      const r = x.reduce((p, v) => step(p, v, c, radius), now[i]).rot;
      let t = 0;
      for (let k = 0; k < 9; k++) t += r[k] * now[near].rot[k];
      worth *= 1 / (1 + (Math.acos(Math.max(-1, Math.min(1, (t - 1) / 2))) / (0.35 + 2 * gap)) ** 2);
    }
    return worth;
  };
  for (let round = 0; round < ROUNDS; round++) {
    if (!(await onRound(round, ROUNDS))) return null;
    if (round === 4 || round === 7 || round === 10) {
      // The largest part stays; the others may have to come a longer way
      for (const own of parts.slice(1)) {
        if (own.length < 2 || N - own.length < 12) continue;
        const rest = outlineSkin(now.filter((_, i) => good[i] && !own.includes(i)), c, radius, radius / 24, 2);
        if (!rest || rest.tri.length < 600) continue;
        const lost = own.length > 2 && own.filter((i) => !good[i]).length > own.length / 2;
        const better = retry(own.map((i) => now[i]), rest, c, radius, lost, lost ? jumpOf(own) : undefined);
        if (!better) continue;
        tell(`a part of ${own.length} pictures from ${now[own[0]].time.toFixed(1)} s turned by ${(Math.hypot(...better.by.slice(0, 3)) * 57.3).toFixed(0)} degrees, ${better.from.toFixed(3)} to ${better.to.toFixed(3)}`);
        own.forEach((i, k) => {
          now[i] = better.move[k];
          better.by.forEach((v, a) => (moved[i * 6 + a] += v));
          if (lost) good[i] = true;
        });
        if (lost) {
          // It was joined wrongly, so what tied it to the others was wrong too
          links = links.filter(([i, j]) => own.includes(i) === own.includes(j));
          own.forEach((i) => moved.fill(0, i * 6, i * 6 + 6));
        }
      }
    }
    const early = round < 9;
    const shape = outlineSkin(now.filter((_, i) => good[i]), c, radius, radius / (early ? 24 : 34), round < 4 ? 4 : 3);
    if (!shape || shape.tri.length < 600) return null;
    const uv = new Float32Array(shape.pos.length);
    if (round >= 5) {
      const no = now.map((s) => denied(s, shape.pos, shape.tri, uv));
      const usual = no.slice().sort((a, b) => a - b)[N >> 1];
      good = no.map((v) => v < Math.max(0.03, 4 * usual));
      if (good.filter(Boolean).length < N * 0.7) good = good.map(() => true);
      else if (good.includes(false)) tell(`  without a say: ${now.flatMap((s, i) => (good[i] ? [] : [`${s.time.toFixed(1)} s (${(no[i] * 100).toFixed(0)}%)`])).join(', ')}`);
    }
    const A = new Float64Array(U * U);
    const b = new Float64Array(U);
    let total = 0;
    let used = 0;
    now.forEach((s, k) => {
      const rim = rimOf(s, shape.pos, shape.tri, c, radius, early ? 14 : 7, early ? 3 : 1.5, uv);
      const share = 40 / Math.max(80, rim.count);
      const o = k * 6;
      rim.off.forEach((e, i) => {
        const w = share * rim.weight[i];
        for (let a = 0; a < 6; a++) {
          b[o + a] -= w * rim.slope[i * 6 + a] * e;
          for (let g = 0; g <= a; g++) A[(o + a) * U + o + g] += w * rim.slope[i * 6 + a] * rim.slope[i * 6 + g];
        }
        total += Math.abs(e) * w;
        used += w;
      });
    });
    tell(`outlines round ${round}: ${shape.tri.length / 3} triangles, off by ${(total / Math.max(1e-9, used)).toFixed(2)} cells`);
    for (const [i, j, count] of links) {
      const loose = 0.0025 * (1 + (60 / Math.max(1, count)) ** 2);
      const w = 1 / (loose * loose);
      for (let a = 0; a < 6; a++) {
        const p = i * 6 + a;
        const q = j * 6 + a;
        const g = moved[p] - moved[q];
        b[p] -= w * g;
        b[q] += w * g;
        A[p * U + p] += w;
        A[q * U + q] += w;
        A[Math.max(p, q) * U + Math.min(p, q)] -= w;
      }
    }
    // The whole must not wander off, and no picture jump
    for (let a = 0; a < U; a++) {
      const w = 1 / 0.5 ** 2;
      A[a * U + a] += w + 1 / 0.12 ** 2;
      b[a] -= w * moved[a];
    }
    if (!cholesky(A, b, U)) return null;
    now = now.map((s, k) => step(s, b.subarray(k * 6, k * 6 + 6), c, radius));
    for (let a = 0; a < U; a++) moved[a] += b[a];
  }
  const sure = now.filter((_, i) => good[i]);
  const last = outlineSkin(sure, c, radius, radius / 34, 2);
  if (!last || tellsNothing(last.pos, last.tri, radius)) return null;
  const ball = ballRound(last.pos, last.tri);
  const spots = edgeSpots(sure, ball.centre, ball.radius);
  const depth: Float32Array[] = [];
  const edges: Float32Array[] = [];
  const fronts: Float32Array[] = [];
  const ends: Float32Array[] = [];
  for (const s of now) {
    const near = depthOf(s, last.pos, last.tri, WALL * ball.radius);
    depth.push(near.loose);
    edges.push(edgesIn(s, spots, near.map, ball.radius));
    fronts.push(near.map);
    ends.push(near.last);
  }
  return { placed: now.map((s, i) => ({ position: s.position, rot: s.rot, good: good[i] })), ...ball, depth, edges, first: fronts, last: ends };
}

/** Of the exactly known places those that a picture shows, well spread */
function edgesIn(s: Shadow, spots: Float32Array, near: Float32Array, radius: number): Float32Array {
  const { n, rot: r, position: p } = s;
  const G = 26;
  const best = new Float32Array(G * G);
  const keep = new Float32Array(G * G * 3);
  for (let q = 0; q < spots.length; q += 7) {
    const x = spots[q] - p[0];
    const y = spots[q + 1] - p[1];
    const z = spots[q + 2] - p[2];
    const facing = -(x * spots[q + 3] + y * spots[q + 4] + z * spots[q + 5]) / Math.hypot(x, y, z);
    if (facing < 0.12) continue;
    const d = -(r[6] * x + r[7] * y + r[8] * z);
    const f = n / 2 / s.tan / d;
    const u = n / 2 + (r[0] * x + r[1] * y + r[2] * z) * f;
    const v = n / 2 - (r[3] * x + r[4] * y + r[5] * z) * f;
    if (u < 2 || v < 2 || u > n - 2 || v > n - 2) continue;
    const c = near[Math.floor(v) * n + Math.floor(u)];
    // Hidden behind something nearer
    if (!(c > 0) || d - 1 / c > 0.06 * radius) continue;
    // A place that turns towards this picture tells more than one at its rim
    const worth = spots[q + 6] * (0.2 + facing);
    const i = Math.floor((v / n) * G) * G + Math.floor((u / n) * G);
    if (worth <= best[i]) continue;
    best[i] = worth;
    keep.set([u / n, v / n, 1 / d], i * 3);
  }
  const out: number[] = [];
  for (let i = 0; i < best.length; i++) if (best[i] > 0) out.push(keep[i * 3], keep[i * 3 + 1], keep[i * 3 + 2]);
  return Float32Array.from(out);
}

/** The shape's distance in a loose grid over the item, away from its rim */
function depthOf(s: Shadow, pos: Float32Array, tri: Uint32Array, wall: number): { loose: Float32Array; map: Float32Array; last: Float32Array } {
  const { n } = s;
  const uv = new Float32Array((pos.length / 3) * 3);
  const cast = new Float32Array(n * n);
  castOf(s, pos, tri, uv, cast);
  const near = new Float32Array(n * n);
  // Where the line of sight first leaves the shape again
  const last = new Float32Array(n * n);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
    const x0 = uv[a], y0 = uv[a + 1], x1 = uv[b], y1 = uv[b + 1], x2 = uv[c], y2 = uv[c + 1];
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (Math.abs(area) < 1e-6) continue;
    for (let y = Math.max(0, Math.ceil(Math.min(y0, y1, y2))); y <= Math.min(n - 1, Math.max(y0, y1, y2)); y++)
      for (let x = Math.max(0, Math.ceil(Math.min(x0, x1, x2))); x <= Math.min(n - 1, Math.max(x0, x1, x2)); x++) {
        const w2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / area;
        const w0 = ((x2 - x1) * (y - y1) - (x - x1) * (y2 - y1)) / area;
        const w1 = 1 - w0 - w2;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const k = w0 / uv[a + 2] + w1 / uv[b + 2] + w2 / uv[c + 2];
        if (k > near[y * n + x]) near[y * n + x] = k;
        if (area > 0 && k > last[y * n + x]) last[y * n + x] = k;
      }
  }
  const out: number[] = [];
  for (let y = 3; y < n; y += 7) for (let x = 3; x < n; x += 7) {
    const i = y * n + x;
    if (near[i] > 0 && cast[i] > 5 && s.way[i] > 5 * 8) out.push((x + 0.5) / n, (y + 0.5) / n, near[i]);
  }
  for (let i = 0; i < last.length; i++) if (last[i] > 0) {
    const [front, back] = [1 / near[i], 1 / last[i]];
    last[i] = 1 / Math.max(back - wall, (front + back) / 2);
  }
  return { loose: Float32Array.from(out), map: near, last };
}

/** The smallest ball round the largest connected piece, near enough */
function ballRound(pos: Float32Array, tri: Uint32Array): { centre: [number, number, number]; radius: number } {
  const n = pos.length / 3;
  const top = Int32Array.from({ length: n }, (_, i) => i);
  const find = (a: number): number => {
    while (top[a] !== a) a = top[a] = top[top[a]];
    return a;
  };
  for (let t = 0; t < tri.length; t += 3) {
    top[find(tri[t + 1])] = find(tri[t]);
    top[find(tri[t + 2])] = find(tri[t]);
  }
  const size = new Map<number, number>();
  for (let i = 0; i < n; i++) size.set(find(i), (size.get(find(i)) ?? 0) + 1);
  const main = [...size].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  const own: number[] = [];
  for (let i = 0; i < n; i++) if (find(i) === main) own.push(i);
  const c = [0, 1, 2].map((k) => own.reduce((s, i) => s + pos[i * 3 + k], 0) / own.length) as [number, number, number];
  // Again and again a small step towards the farthest point, ever smaller
  let far = 0;
  for (let it = 1; it <= 200; it++) {
    let at = own[0];
    far = -1;
    for (const i of own) {
      const d = (pos[i * 3] - c[0]) ** 2 + (pos[i * 3 + 1] - c[1]) ** 2 + (pos[i * 3 + 2] - c[2]) ** 2;
      if (d > far) {
        far = d;
        at = i;
      }
    }
    if (it < 200) for (let k = 0; k < 3; k++) c[k] += (pos[at * 3 + k] - c[k]) / (it + 1);
  }
  return { centre: c, radius: Math.sqrt(far) * 1.02 };
}

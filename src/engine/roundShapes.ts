/**
 * Makes round things truly round.
 *
 * Every photo measures a surface a little too near here and a little too far there, so a scanned bottle, can, cup or
 * ball comes out lumpy. When an item clearly has a round body, that body is laid on the smooth shape that runs midway
 * between its dips and its bumps: one straight axis with a radius that may change along it, or one centre for a ball.
 * What really sticks out or is really dented on one side (a handle, a latch, a flat side) stays, and moves along with
 * the body it sits on. An item that is not clearly round is given back exactly as it came.
 */

export interface Skin {
  pos: Float32Array;
  /** 0 = measured surface; anything else was filled in and proves nothing */
  ghost: Uint8Array;
  tri: Uint32Array;
}

/** What a photo saw: enough to find the item's outline in it */
export interface Look {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  r: Float64Array;
  cam: { x: number; y: number; z: number };
  dist: Float32Array;
  clearTo?: Float32Array;
}

type V3 = [number, number, number];
const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

/** A line in space with two directions square to it, to measure "how far round" from */
interface Axis {
  c: V3;
  a: V3;
  x: V3;
  z: V3;
}
function axisOf(c: V3, along: V3): Axis {
  const a = unit(along);
  const x = unit(cross(a, Math.abs(a[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
  return { c, a, x, z: cross(x, a) };
}

/** Value below which the share `at` of the weight lies; a few thousand values tell it well enough */
function share(value: ArrayLike<number>, weight: ArrayLike<number> | null, at: number): number {
  const order: number[] = [];
  let have = value.length;
  if (weight) {
    have = 0;
    for (let i = 0; i < weight.length; i++) if (weight[i] > 0) have++;
  }
  if (!have) return 0;
  const step = Math.max(1, Math.floor(have / 4000));
  let all = 0;
  for (let i = 0, k = 0; i < value.length; i++) {
    if (weight && !(weight[i] > 0)) continue;
    if (k++ % step) continue;
    order.push(i);
    all += weight ? weight[i] : 1;
  }
  order.sort((p, q) => value[p] - value[q]);
  let sum = 0;
  for (const i of order) {
    sum += weight ? weight[i] : 1;
    if (sum >= all * at) return value[i];
  }
  return value[order[order.length - 1]];
}

/** Solves a small set of equations, or gives null when they do not settle the answer */
function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[p][k])) p = i;
    if (Math.abs(M[p][k]) < 1e-14) return null;
    [M[k], M[p]] = [M[p], M[k]];
    for (let i = k + 1; i < n; i++) {
      const f = M[i][k] / M[k][k];
      for (let j = k; j <= n; j++) M[i][j] -= f * M[k][j];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let k = n - 1; k >= 0; k--) {
    let s = M[k][n];
    for (let j = k + 1; j < n; j++) s -= M[k][j] * x[j];
    x[k] = s / M[k][k];
  }
  return x;
}

/** The three main directions of a symmetric 3 x 3 table, smallest value first */
function directions(m: number[][]): { value: number; v: V3 }[] {
  const a = m.map((r) => r.slice());
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 12; sweep++)
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (Math.abs(a[p][q]) < 1e-15) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (th < 0 ? -1 : 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const x = a[k][p];
        a[k][p] = c * x - s * a[k][q];
        a[k][q] = s * x + c * a[k][q];
      }
      for (let k = 0; k < 3; k++) {
        const x = a[p][k];
        a[p][k] = c * x - s * a[q][k];
        a[q][k] = s * x + c * a[q][k];
      }
      for (let k = 0; k < 3; k++) {
        const x = v[k][p];
        v[k][p] = c * x - s * v[k][q];
        v[k][q] = s * x + c * v[k][q];
      }
    }
  return [0, 1, 2].map((k) => ({ value: a[k][k], v: [v[0][k], v[1][k], v[2][k]] as V3 })).sort((p, q) => p.value - q.value);
}

/** The measured points of an item with the way each faces and how much skin it stands for */
interface Points {
  n: number;
  at: Float64Array;
  face: Float64Array;
  size: Float64Array;
}

function measured(skin: Skin): Points {
  const { pos, ghost, tri } = skin;
  const n = ghost.length;
  const at = Float64Array.from(pos);
  const size = new Float64Array(n);
  let face = new Float64Array(n * 3);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3;
    const b = tri[t + 1] * 3;
    const c = tri[t + 2] * 3;
    const ux = at[b] - at[a], uy = at[b + 1] - at[a + 1], uz = at[b + 2] - at[a + 2];
    const vx = at[c] - at[a], vy = at[c + 1] - at[a + 1], vz = at[c + 2] - at[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const s = Math.hypot(x, y, z) / 6;
    for (const q of [a, b, c]) {
      face[q] += x;
      face[q + 1] += y;
      face[q + 2] += z;
      size[q / 3] += s;
    }
  }
  // A single point faces almost anywhere on a rough skin; together with its neighbours it is a fair witness
  for (let round = 0; round < 4; round++) {
    for (let i = 0; i < n; i++) {
      const l = Math.hypot(face[i * 3], face[i * 3 + 1], face[i * 3 + 2]) || 1;
      for (let k = 0; k < 3; k++) face[i * 3 + k] /= l;
    }
    if (round === 3) break;
    const next = face.slice();
    for (let t = 0; t < tri.length; t += 3)
      for (let k = 0; k < 3; k++) {
        const sum = face[tri[t] * 3 + k] + face[tri[t + 1] * 3 + k] + face[tri[t + 2] * 3 + k];
        for (let e = 0; e < 3; e++) next[tri[t + e] * 3 + k] += sum;
      }
    face = next;
  }
  for (let i = 0; i < n; i++) if (ghost[i]) size[i] = 0;
  return { n, at, face, size };
}

/** Every so many points, for the steps that try many things */
function few(p: Points, most: number): Points {
  const step = Math.max(1, Math.floor(p.n / most));
  const ids: number[] = [];
  for (let i = 0; i < p.n; i += step) if (p.size[i] > 0) ids.push(i);
  const pick = (from: Float64Array) => Float64Array.from(ids.flatMap((i) => [from[i * 3], from[i * 3 + 1], from[i * 3 + 2]]));
  return { n: ids.length, at: pick(p.at), face: pick(p.face), size: Float64Array.from(ids, (i) => p.size[i]) };
}

/**
 * Lines that the skin turns around. On anything turned about an axis, the straight line out of the skin meets that axis
 * from every point; so look for the line that most of them meet.
 */
function likelyAxes(p: Points, starts: V3[]): { axis: Axis; score: number }[] {
  const mid: V3 = [0, 0, 0];
  let all = 0;
  for (let i = 0; i < p.n; i++) {
    all += p.size[i];
    for (let k = 0; k < 3; k++) mid[k] += p.at[i * 3 + k] * p.size[i];
  }
  for (let k = 0; k < 3; k++) mid[k] /= all || 1;
  let reach = 0;
  for (let i = 0; i < p.n; i++) reach += (p.size[i] * Math.hypot(p.at[i * 3] - mid[0], p.at[i * 3 + 1] - mid[1], p.at[i * 3 + 2] - mid[2])) / all;
  const rows = new Float64Array(p.n * 6);
  for (let i = 0; i < p.n; i++) {
    const q: V3 = [(p.at[i * 3] - mid[0]) / reach, (p.at[i * 3 + 1] - mid[1]) / reach, (p.at[i * 3 + 2] - mid[2]) / reach];
    const f: V3 = [p.face[i * 3], p.face[i * 3 + 1], p.face[i * 3 + 2]];
    rows.set([...cross(q, f), ...f], i * 6);
  }
  const fit = (weight: Float64Array): { v: V3; b: V3; value: number }[] => {
    const M = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
    for (let i = 0; i < p.n; i++) for (let r = 0; r < 6; r++) for (let c = r; c < 6; c++) M[r][c] += weight[i] * rows[i * 6 + r] * rows[i * 6 + c];
    for (let r = 0; r < 6; r++) for (let c = 0; c < r; c++) M[r][c] = M[c][r];
    const low = [0, 1, 2].map((r) => [0, 1, 2].map((c) => M[r + 3][c + 3] + (r === c ? 1e-3 * all : 0)));
    // The best place for a line of a given direction follows from that direction
    const to = [0, 1, 2].map((c) => solve(low, [0, 1, 2].map((r) => -M[r + 3][c]))!);
    const S = [0, 1, 2].map((r) => [0, 1, 2].map((c) => M[r][c] + [0, 1, 2].reduce((s, k) => s + M[r][k + 3] * to[c][k], 0)));
    for (let r = 0; r < 3; r++) for (let c = 0; c < r; c++) S[r][c] = S[c][r] = (S[r][c] + S[c][r]) / 2;
    return directions(S).map((d) => ({ v: d.v, value: d.value, b: [0, 1, 2].map((k) => to[0][k] * d.v[0] + to[1][k] * d.v[1] + to[2][k] * d.v[2]) as V3 }));
  };
  const miss = (v: V3, b: V3, i: number) => rows[i * 6] * v[0] + rows[i * 6 + 1] * v[1] + rows[i * 6 + 2] * v[2] + rows[i * 6 + 3] * b[0] + rows[i * 6 + 4] * b[1] + rows[i * 6 + 5] * b[2];
  const found: { axis: Axis; score: number }[] = [];
  const weight = new Float64Array(p.n);
  const placeFor = (v: V3): V3 => {
    // Middle of the skin's outline seen along v is a fair first guess of where the axis runs
    const ax = axisOf([0, 0, 0], v);
    const u = Array.from({ length: p.n }, (_, i) => dot([p.at[i * 3] - mid[0], p.at[i * 3 + 1] - mid[1], p.at[i * 3 + 2] - mid[2]], ax.x) / reach);
    const w = Array.from({ length: p.n }, (_, i) => dot([p.at[i * 3] - mid[0], p.at[i * 3 + 1] - mid[1], p.at[i * 3 + 2] - mid[2]], ax.z) / reach);
    const cu = (share(u, p.size, 0.05) + share(u, p.size, 0.95)) / 2;
    const cw = (share(w, p.size, 0.05) + share(w, p.size, 0.95)) / 2;
    return cross([ax.x[0] * cu + ax.z[0] * cw, ax.x[1] * cu + ax.z[1] * cw, ax.x[2] * cu + ax.z[2] * cw], ax.a);
  };
  const plain = fit(p.size);
  const tries = [...plain.map((d) => ({ v: d.v, b: d.b })), ...starts.map((v) => ({ v: unit(v), b: placeFor(unit(v)) }))];
  for (const start of tries) {
    let { v, b } = start;
    for (let round = 0; round < 10; round++) {
      for (let i = 0; i < p.n; i++) weight[i] = p.size[i] / (1 + (miss(v, b, i) / 0.22) ** 2) ** 2;
      // Stay with this direction: the solutions come three at a time
      const next = fit(weight).reduce((s, d) => (Math.abs(dot(d.v, v)) > Math.abs(dot(s.v, v)) ? d : s));
      const sign = dot(next.v, v) < 0 ? -1 : 1;
      const turn = 1 - Math.abs(dot(next.v, v));
      v = next.v.map((q) => q * sign) as V3;
      b = next.b.map((q) => q * sign) as V3;
      if (turn < 1e-7) break;
    }
    let good = 0;
    for (let i = 0; i < p.n; i++) if (Math.abs(miss(v, b, i)) < 0.3) good += p.size[i];
    const at = cross(v, b);
    const c: V3 = [mid[0] + at[0] * reach, mid[1] + at[1] * reach, mid[2] + at[2] * reach];
    // The same line may be found from several starts
    if (found.some((f) => Math.abs(dot(f.axis.a, v)) > 0.996 && Math.hypot(...cross([c[0] - f.axis.c[0], c[1] - f.axis.c[1], c[2] - f.axis.c[2]], v)) < 0.08 * reach)) continue;
    found.push({ axis: axisOf(c, v), score: good / all });
  }
  return found.sort((a, b) => b.score - a.score);
}

/**
 * The core of a round body: the part of its axis (in a flat thing, a disc across it) that lies equally deep under the
 * skin everywhere. Looking out from the core, the skin's outline becomes one line: along the bottom from the middle to
 * the edge, round the corner, up the side, and over the top to the middle again.
 */
class Core {
  /** How deep the core lies, where its straight part starts and ends, how wide it is, and how long the outline is */
  deep: number;
  low: number;
  high: number;
  wide: number;
  corner: number;
  long: number;
  constructor(h0: number, h1: number, radius: number) {
    this.deep = Math.min(radius, (h1 - h0) / 2);
    this.low = h0 + this.deep;
    this.high = Math.max(this.low, h1 - this.deep);
    this.wide = Math.max(0, radius - this.deep);
    this.corner = (this.deep * Math.PI) / 2;
    this.long = 2 * this.wide + 2 * this.corner + (this.high - this.low);
  }
  /** For a point at a radius and a height: how far along the outline, how far out, and which way "out" is */
  place(rho: number, h: number, out: Float64Array): void {
    const side = rho - this.wide;
    if (h < this.low || (h <= this.low && side <= 0)) {
      const down = this.low - h;
      if (side <= 0) out.set([rho, down, 0, -1]);
      else {
        const t = Math.hypot(side, down);
        out.set([this.wide + this.deep * Math.atan2(side, down), t, side / t, -down / t]);
      }
    } else if (h > this.high) {
      const up = h - this.high;
      if (side <= 0) out.set([this.long - rho, up, 0, 1]);
      else {
        const t = Math.hypot(side, up);
        out.set([this.long - this.wide - this.deep * Math.atan2(side, up), t, side / t, up / t]);
      }
    } else out.set([this.wide + this.corner + h - this.low, side, 1, 0]);
  }
  /** The other way round: the point of the core and the way out for a place along the outline */
  from(s: number, out: Float64Array): void {
    const past = this.wide + this.corner;
    if (s < this.wide) out.set([s, this.low, 0, -1]);
    else if (s < past) out.set([this.wide, this.low, Math.sin((s - this.wide) / this.deep), -Math.cos((s - this.wide) / this.deep)]);
    else if (s <= this.long - past) out.set([this.wide, this.low + s - past, 1, 0]);
    else if (s <= this.long - this.wide) {
      const turn = (this.long - this.wide - s) / this.deep;
      out.set([this.wide, this.high, Math.sin(turn), Math.cos(turn)]);
    } else out.set([Math.max(0, this.long - s), this.high, 0, 1]);
  }
}

/** A round body: its axis and the outline that is turned about it */
interface Body {
  axis: Axis;
  core: Core;
  radius: number;
  /** Outline points (radius, height), evenly spaced along the core's line, with the way out at each */
  step: number;
  n: number;
  line: Float64Array;
  out: Float64Array;
  /** 1 where the item is round all the way about */
  held: Uint8Array;
  /** Typical size of the bumps and dips */
  lumps: number;
  /** Slow drifts of the scan about the round shape: columns round the axis, rows along the outline */
  cols: number;
  drift: Float64Array;
  /** Share of the outward skin that follows the round shape */
  part: number;
  /** How far it is oval (k = 2), three-sided, four-sided and so on all the way up, as part of the radius */
  lean: { k: number; size: number; doubt: number }[];
}

/** Midway between the dips and the bumps: the average dip and the average bump, averaged */
function midway(v: number[]): number {
  if (!v.length) return 0;
  v.sort((a, b) => a - b);
  // The outermost few are stray spikes and pits, which must not make a body fatter or thinner
  const skip = Math.floor(v.length * 0.04);
  const k = Math.max(1, Math.round(v.length * 0.3));
  let low = 0;
  let high = 0;
  let n = 0;
  for (let i = skip; i < Math.min(v.length - skip, skip + k); i++, n++) {
    low += v[i];
    high += v[v.length - 1 - i];
  }
  return n ? (low + high) / (2 * n) : v[v.length >> 1];
}

/** Fills a ring by ring map from the cells that have a value, smoothly over a given length */
function spread(value: Float64Array, sure: Float64Array, cols: number, rows: number, round: (row: number) => number, step: number, reach: number): Float64Array {
  const B = new Float64Array(cols * rows);
  let sum = 0;
  let all = 0;
  for (let i = 0; i < B.length; i++) {
    sum += sure[i] * value[i];
    all += sure[i];
  }
  B.fill(all > 0 ? sum / all : 0);
  const along = (reach / step) ** 2;
  for (let it = 0; it < 70; it++)
    for (let j = 0; j < rows; j++) {
      const wide = Math.max(round(j) / cols, step / 3);
      const about = (reach / wide) ** 2;
      for (let q = 0; q < cols; q++) {
        const i = j * cols + q;
        let num = sure[i] * value[i] + about * (B[j * cols + ((q + 1) % cols)] + B[j * cols + ((q + cols - 1) % cols)]);
        let den = sure[i] + 2 * about;
        if (j > 0) {
          num += along * B[i - cols];
          den += along;
        }
        if (j < rows - 1) {
          num += along * B[i + cols];
          den += along;
        }
        B[i] += 1.7 * (num / den - B[i]);
      }
    }
  return B;
}

/**
 * Draws the outline with as few clean strokes as the measurements allow, straight or gently bent. That irons out the
 * waves the bumps leave along the height, and keeps a real edge (a cap, a neck, a foot) an edge.
 * `error` is how far off a single node may be; nodes closer together than `apart` are off together. Between strokes that
 * run the same way, a step lower than `edge` is taken for the scan's doing.
 */
function strokes(line: Float64Array, weight: Float64Array, from: number, to: number, error: number, apart: number, edge: number): Float64Array {
  const n = to - from + 1;
  const out = line.slice(from * 2, (to + 1) * 2);
  if (n < 3) return out;
  const X = (i: number) => line[(from + i) * 2];
  const Y = (i: number) => line[(from + i) * 2 + 1];
  const W = (i: number) => weight[from + i];
  const unitCost = 1 / (error * error * apart);
  const STRAIGHT = 14;
  const BENT = 20;
  interface Stroke {
    cost: number;
    mx: number;
    my: number;
    ux: number;
    uy: number;
    /** Offset, slope and bend across the stroke's own direction */
    bend: number[];
  }
  const fit = (a: number, b: number, sums: number[]): Stroke => {
    const [w, x, y, xx, xy, yy] = sums;
    const mx = x / w;
    const my = y / w;
    const cxx = xx / w - mx * mx;
    const cxy = xy / w - mx * my;
    const cyy = yy / w - my * my;
    const half = (cxx - cyy) / 2;
    const root = Math.hypot(half, cxy);
    const thin = Math.max(0, (cxx + cyy) / 2 - root);
    const angle = Math.atan2(2 * cxy, cxx - cyy) / 2;
    const s: Stroke = { cost: STRAIGHT + thin * w * unitCost, mx, my, ux: Math.cos(angle), uy: Math.sin(angle), bend: [0, 0, 0] };
    if (b - a < 4 || s.cost < BENT) return s;
    // A bent stroke: the same direction, with a hollow or a belly
    const M = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    const v = [0, 0, 0];
    let vv = 0;
    for (let i = a; i <= b; i++) {
      const p = (X(i) - mx) * s.ux + (Y(i) - my) * s.uy;
      const q = (Y(i) - my) * s.ux - (X(i) - mx) * s.uy;
      const f = [1, p, p * p];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) M[r][c] += W(i) * f[r] * f[c];
        v[r] += W(i) * f[r] * q;
      }
      vv += W(i) * q * q;
    }
    const k = solve(M, v);
    if (!k) return s;
    const left = Math.max(0, vv - k[0] * v[0] - k[1] * v[1] - k[2] * v[2]);
    const cost = BENT + left * unitCost;
    return cost < s.cost ? { ...s, cost, bend: k } : s;
  };
  const best = new Float64Array(n + 1).fill(Infinity);
  const start = new Int32Array(n + 1);
  best[0] = 0;
  for (let a = 0; a < n; a++) {
    if (best[a] === Infinity) continue;
    const sums = [0, 0, 0, 0, 0, 0];
    for (let b = a; b < n; b++) {
      const x = X(b);
      const y = Y(b);
      const w = W(b);
      sums[0] += w;
      sums[1] += w * x;
      sums[2] += w * y;
      sums[3] += w * x * x;
      sums[4] += w * x * y;
      sums[5] += w * y * y;
      if (b - a < 1 && !(a === n - 1)) continue;
      const cost = best[a] + fit(a, b, sums).cost;
      if (cost < best[b + 1]) {
        best[b + 1] = cost;
        start[b + 1] = a;
      }
      // Once one stroke is far worse than several, a longer one will not do either
      if (cost > best[b + 1] + 400) break;
    }
  }
  const cuts: number[] = [];
  for (let b = n; b > 0; b = start[b]) cuts.unshift(start[b]);
  cuts.push(n);
  const parts: { a: number; b: number; s: Stroke }[] = [];
  for (let k = 0; k + 1 < cuts.length; k++) {
    const sums = [0, 0, 0, 0, 0, 0];
    for (let i = cuts[k]; i < cuts[k + 1]; i++) {
      const add = [1, X(i), Y(i), X(i) * X(i), X(i) * Y(i), Y(i) * Y(i)];
      for (let q = 0; q < 6; q++) sums[q] += W(i) * add[q];
    }
    parts.push({ a: cuts[k], b: cuts[k + 1] - 1, s: fit(cuts[k], cuts[k + 1] - 1, sums) });
  }
  const onto = (i: number, { mx, my, ux, uy, bend }: Stroke): [number, number] => {
    const p = (X(i) - mx) * ux + (Y(i) - my) * uy;
    const q = bend[0] + bend[1] * p + bend[2] * p * p;
    return [mx + p * ux - q * uy, my + p * uy + q * ux];
  };
  for (const { a, b, s } of parts) for (let i = a; i <= b; i++) out.set(onto(i, s), i * 2);
  // Where two strokes nearly meet, one flows into the other; where they don't, there is an edge
  for (let k = 0; k + 1 < parts.length; k++) {
    const A = parts[k];
    const B = parts[k + 1];
    const near = (i: number): boolean => {
      const p = onto(i, A.s);
      const q = onto(i, B.s);
      return Math.hypot(p[0] - q[0], p[1] - q[1]) < 1.6 * error;
    };
    let reach = 0;
    const p0 = onto(B.a, A.s);
    const q0 = onto(B.a, B.s);
    const flows = Math.abs(A.s.ux * B.s.ux + A.s.uy * B.s.uy) > 0.97 && Math.hypot(p0[0] - q0[0], p0[1] - q0[1]) < edge;
    const most = Math.min(Math.round(apart), B.a - A.a, B.b - B.a + 1);
    while (reach < most && (flows || (near(B.a - 1 - reach) && near(B.a + reach)))) reach++;
    for (let i = B.a - reach; i < B.a + reach; i++) {
      const f = (i - (B.a - reach) + 0.5) / (2 * reach);
      const w = f * f * (3 - 2 * f);
      const p = onto(i, A.s);
      const q = onto(i, B.s);
      out[i * 2] = p[0] + (q[0] - p[0]) * w;
      out[i * 2 + 1] = p[1] + (q[1] - p[1]) * w;
    }
  }
  return out;
}

/** When the outline is part of a circle about a point on the axis, the thing is a ball: one centre, one radius */
function asBall(line: Float64Array, held: Uint8Array, weight: Float64Array, radius: number, slack: number): void {
  const use = Array.from(held, (_, j) => j).filter((j) => held[j]);
  let part = use;
  for (let round = 0; round < 6; round++) {
    // (h - m)^2 + r^2 = R^2, with m the height of the centre
    let w = 0, x = 0, y = 0, xx = 0, xy = 0;
    for (const j of part) {
      const h = line[j * 2 + 1];
      const q = line[j * 2] ** 2 + h * h;
      w += weight[j];
      x += weight[j] * h;
      y += weight[j] * q;
      xx += weight[j] * h * h;
      xy += weight[j] * h * q;
    }
    const den = w * xx - x * x;
    if (!(den > 1e-12)) return;
    const m = (w * xy - x * y) / den / 2;
    const R = Math.sqrt(Math.max(0, (y - 2 * m * x) / w + m * m));
    const close = Math.max(slack, 0.03 * radius);
    const next = use.filter((j) => Math.abs(Math.hypot(line[j * 2], line[j * 2 + 1] - m) - R) < close);
    if (round === 5) {
      let low = Infinity, high = -Infinity;
      for (const j of next) {
        low = Math.min(low, line[j * 2 + 1] - m);
        high = Math.max(high, line[j * 2 + 1] - m);
      }
      // Most of the thing, and most of a ball from pole to pole; a bulging vase is neither
      if (next.length < 0.75 * use.length || high - low < 1.5 * R) return;
      for (const j of use) {
        if (j < next[0] || j > next[next.length - 1]) continue;
        const d = Math.hypot(line[j * 2], line[j * 2 + 1] - m) || 1;
        line[j * 2] *= R / d;
        line[j * 2 + 1] = m + ((line[j * 2 + 1] - m) * R) / d;
      }
      return;
    }
    if (next.length < 6) return;
    part = next;
  }
}

function turned(p: Points, first: Axis, grain: number): Body | null {
  let axis = first;
  const { n, at, face, size } = p;
  const RHO = new Float64Array(n), H = new Float64Array(n), ROUND = new Float64Array(n);
  const S = new Float64Array(n), T = new Float64Array(n), DR = new Float64Array(n), DH = new Float64Array(n);
  const wants = new Float64Array(n);
  const faces = new Uint8Array(n);
  const one = new Float64Array(4);
  // Finding the axis takes many rounds, and a few thousand points settle it
  let hop = Math.max(1, Math.floor(n / 5000));
  let core = new Core(0, 1, 1);
  let radius = 1;
  let step = grain;
  let rows = 0;
  let depth = new Float64Array(0);
  let out = new Float64Array(0);

  /** How far each point faces along a direction given as (away from the axis, along it) */
  const facing = (i: number, dr: number, dh: number): number => {
    const u = Math.cos(ROUND[i]) * dr;
    const v = Math.sin(ROUND[i]) * dr;
    let f = 0;
    for (let k = 0; k < 3; k++) f += face[i * 3 + k] * (axis.x[k] * u + axis.z[k] * v + axis.a[k] * dh);
    return f;
  };
  const unroll = (): void => {
    for (let i = 0; i < n; i += hop) {
      const q: V3 = [at[i * 3] - axis.c[0], at[i * 3 + 1] - axis.c[1], at[i * 3 + 2] - axis.c[2]];
      const u = dot(q, axis.x);
      const v = dot(q, axis.z);
      RHO[i] = Math.hypot(u, v);
      H[i] = dot(q, axis.a);
      ROUND[i] = Math.atan2(v, u);
    }
    // The side wall tells how wide it is; everything measured tells how tall
    for (let i = 0; i < n; i += hop) wants[i] = facing(i, 1, 0) > 0.5 ? size[i] : 0;
    radius = share(RHO, wants, 0.75);
    core = new Core(share(H, size, 0.004), share(H, size, 0.996), radius);
    rows = Math.max(8, Math.round(core.long / Math.max(grain, core.long / 220)) + 1);
    step = core.long / (rows - 1);
    for (let i = 0; i < n; i += hop) {
      core.place(RHO[i], H[i], one);
      S[i] = one[0] / step;
      T[i] = one[1];
      DR[i] = one[2];
      DH[i] = one[3];
      faces[i] = facing(i, DR[i], DH[i]) > 0.25 ? 1 : 0;
    }
  };
  const row = (i: number): number => Math.max(0, Math.min(rows - 1, Math.round(S[i])));
  /** The way square out of the outline at every node, from the run of the outline around it */
  const slopes = (): void => {
    out = new Float64Array(rows * 2);
    const R = new Float64Array(rows), Y = new Float64Array(rows);
    for (let j = 0; j < rows; j++) {
      core.from(j * step, one);
      R[j] = one[0] + depth[j] * one[2];
      Y[j] = one[1] + depth[j] * one[3];
    }
    for (let j = 0; j < rows; j++) {
      let dr = 0;
      let dh = 0;
      for (let k = 1; k <= 3; k++) {
        dr += R[Math.min(rows - 1, j + k)] - R[Math.max(0, j - k)];
        dh += Y[Math.min(rows - 1, j + k)] - Y[Math.max(0, j - k)];
      }
      const l = Math.hypot(dr, dh) || 1;
      out[j * 2] = dh / l;
      out[j * 2 + 1] = -dr / l;
    }
  };
  const depthAt = (s: number): number => {
    const j = Math.max(0, Math.min(rows - 2, Math.floor(s)));
    const f = Math.max(0, Math.min(1, s - j));
    return depth[j] * (1 - f) + depth[j + 1] * f;
  };
  /** Typical depth of every ring: the middle one, which a handle on one side does not move */
  const rings = (): void => {
    const list: number[][] = Array.from({ length: rows }, () => []);
    for (let i = 0; i < n; i += hop) {
      if (!faces[i] || !(size[i] > 0)) continue;
      const j = Math.floor(S[i]);
      if (j >= 0 && j < rows) list[j].push(T[i]);
      if (j + 1 >= 0 && j + 1 < rows) list[j + 1].push(T[i]);
    }
    depth = new Float64Array(rows);
    let last = -1;
    for (let j = 0; j < rows; j++) {
      if (list[j].length < 3) continue;
      list[j].sort((a, b) => a - b);
      depth[j] = list[j][list[j].length >> 1];
      for (let k = last + 1; k < j; k++) depth[k] = last < 0 ? depth[j] : depth[last] + ((depth[j] - depth[last]) * (k - last)) / (j - last);
      last = j;
    }
    for (let k = last + 1; k < rows; k++) depth[k] = last < 0 ? core.deep : depth[last];
  };

  // --- 1. where the axis runs: slide and tilt it until every ring sits evenly round it
  const off = new Float64Array(n);
  let lumps = 0;
  const measure = (): void => {
    for (let i = 0; i < n; i += hop) {
      const j = row(i);
      off[i] = (T[i] - depthAt(S[i])) * Math.max(0, DR[i] * out[j * 2] + DH[i] * out[j * 2 + 1]);
      wants[i] = faces[i] ? size[i] : 0;
    }
  };
  for (let round = 0; round < 12; round++) {
    unroll();
    rings();
    slopes();
    measure();
    lumps = 1.4826 * share(off.map(Math.abs), wants, 0.5);
    const M = [0, 0, 0, 0].map(() => [0, 0, 0, 0]);
    const v = [0, 0, 0, 0];
    const soft = 2 * Math.max(lumps, 0.01 * radius);
    for (let i = 0; i < n; i += hop) {
      if (!wants[i]) continue;
      const j = row(i);
      const cu = Math.cos(ROUND[i]), cv = Math.sin(ROUND[i]);
      const lean = out[j * 2] * H[i] - out[j * 2 + 1] * RHO[i];
      const f = [out[j * 2] * cu, out[j * 2] * cv, lean * cu, lean * cv];
      const w = size[i] / (1 + (off[i] / soft) ** 2) ** 2;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) M[r][c] += w * f[r] * f[c];
        v[r] -= w * f[r] * off[i];
      }
    }
    // A ball or a disc leaves some of these open: hold those still
    for (let r = 0; r < 4; r++) M[r][r] *= 1.0005;
    const d = solve(M, v);
    if (!d || !d.every(Number.isFinite)) return null;
    axis = axisOf(
      axis.c.map((q, k) => q - d[0] * axis.x[k] - d[1] * axis.z[k]) as V3,
      axis.a.map((q, k) => q - d[2] * axis.x[k] - d[3] * axis.z[k]) as V3
    );
    if (Math.hypot(d[0], d[1]) < 2e-4 * radius && Math.hypot(d[2], d[3]) < 1e-4) break;
  }

  // --- 2. the scan as a map: how far each spot lies off the round shape, ring by ring
  hop = 1;
  unroll();
  rings();
  const cols = Math.max(24, Math.min(90, Math.round((2 * Math.PI * radius) / (1.6 * grain))));
  const good = new Uint8Array(n);
  const value = new Float64Array(cols * rows);
  const sure = new Float64Array(cols * rows);
  const about = (j: number): number => {
    core.from(j * step, one);
    return 2 * Math.PI * Math.max(0, one[0] + depth[j] * one[2]);
  };
  let drift: Float64Array = new Float64Array(cols * rows);
  const cell = (i: number): number => row(i) * cols + (Math.floor((ROUND[i] / (2 * Math.PI) + 1) * cols) % cols);
  const chart = (): void => {
    slopes();
    measure();
    value.fill(0);
    sure.fill(0);
    lumps = 1.4826 * share(off.map((q, i) => Math.abs(q - drift[cell(i)])), wants, 0.5);
    for (let i = 0; i < n; i++) {
      good[i] = wants[i] && Math.abs(off[i] - drift[cell(i)]) < Math.max(3 * lumps, 0.04 * radius) && Math.abs(off[i]) < 0.3 * radius ? 1 : 0;
      if (!good[i]) continue;
      value[cell(i)] += size[i] * (T[i] - depthAt(S[i]));
      sure[cell(i)] += size[i];
    }
    for (let c = 0; c < value.length; c++)
      if (sure[c]) {
        value[c] /= sure[c];
        sure[c] = 1;
      }
    drift = spread(value, sure, cols, rows, about, step, 0.25 * radius);
  };
  for (let round = 0; round < 4; round++) {
    chart();
    for (let j = 0; j < rows; j++) depth[j] += midway(Array.from({ length: cols }, (_, q) => (sure[j * cols + q] ? value : drift)[j * cols + q]));
  }
  chart();
  let follows = 0;
  let outward = 0;
  for (let i = 0; i < n; i++) {
    outward += wants[i];
    if (good[i]) follows += size[i];
  }
  // A ring counts when it is there most of the way about. Tiny rings near the middle go with their neighbour
  const held = new Uint8Array(rows);
  const cover = new Float64Array(rows);
  for (let j = 0; j < rows; j++) {
    const parts = Math.max(1, Math.min(24, Math.round(about(j) / (2 * grain))));
    const seen = new Uint8Array(parts);
    for (let k = Math.max(0, j - 1); k <= Math.min(rows - 1, j + 1); k++) for (let q = 0; q < cols; q++) if (sure[k * cols + q]) seen[Math.floor(((q + 0.5) / cols) * parts)] = 1;
    cover[j] = seen.reduce((s, q) => s + q, 0) / parts;
    held[j] = parts >= 6 && cover[j] >= 0.6 ? 1 : 0;
  }
  for (let j = 1; j < rows; j++) if (!held[j] && held[j - 1] && about(j) < 12 * grain && cover[j] > 0) held[j] = 1;
  for (let j = rows - 2; j >= 0; j--) if (!held[j] && held[j + 1] && about(j) < 12 * grain && cover[j] > 0) held[j] = 1;

  // --- 3. the clean outline
  const line = new Float64Array(rows * 2);
  const weight = new Float64Array(rows);
  for (let j = 0; j < rows; j++) {
    core.from(j * step, one);
    line[j * 2] = Math.max(0, one[0] + depth[j] * one[2]);
    line[j * 2 + 1] = one[1] + depth[j] * one[3];
    weight[j] = Math.max(0.05, Math.min(1, line[j * 2] / radius)) * Math.max(0.2, cover[j]);
  }
  const error = Math.max(lumps * 0.3, 0.0025 * radius, 0.04 * grain);
  for (let a = 0; a < rows; a++) {
    if (!held[a]) continue;
    let b = a;
    while (b + 1 < rows && (held[b + 1] || (b + 2 < rows && held[b + 2]))) b++;
    if (b - a >= 4) {
      line.set(strokes(line, weight, a, b, error, Math.max(1, (0.35 * radius) / step), Math.max(0.045 * radius, 1.5 * lumps)), a * 2);
      for (let j = a; j <= b; j++) held[j] = 1;
    }
    a = b;
  }
  asBall(line, held, weight, radius, 2 * error);
  for (let j = 0; j < rows; j++) line[j * 2] = Math.max(0, line[j * 2]);

  // --- 4. does it keep one side long and another short all the way up? Then it is oval or has corners, not lumps
  const lean: { k: number; size: number; doubt: number }[] = [];
  for (let k = 2; k <= 8; k++) {
    const bands: [number, number][] = [];
    for (let b = 0; b < 6; b++) {
      let re = 0, im = 0, all = 0;
      for (let j = Math.floor((rows * b) / 6); j < Math.floor((rows * (b + 1)) / 6); j++) {
        core.from(j * step, one);
        if (!held[j] || out[j * 2] < 0.7 || line[j * 2] < 0.4 * radius) continue;
        for (let q = 0; q < cols; q++) {
          const v = sure[j * cols + q] ? value[j * cols + q] : drift[j * cols + q];
          re += v * Math.cos((2 * Math.PI * k * (q + 0.5)) / cols);
          im += v * Math.sin((2 * Math.PI * k * (q + 0.5)) / cols);
          all++;
        }
      }
      if (all > cols * 2) bands.push([(2 * re) / all / radius, (2 * im) / all / radius]);
    }
    if (!bands.length) continue;
    const re = bands.reduce((s, b) => s + b[0], 0) / bands.length;
    const im = bands.reduce((s, b) => s + b[1], 0) / bands.length;
    const apart = Math.sqrt(bands.reduce((s, b) => s + (b[0] - re) ** 2 + (b[1] - im) ** 2, 0) / bands.length);
    lean.push({ k, size: Math.hypot(re, im), doubt: apart / Math.sqrt(bands.length) });
  }
  return { axis, core, radius, step, n: rows, line, out, held, lumps, cols, drift, part: outward > 0 ? follows / outward : 0, lean };
}

/**
 * How oval the item looks in the photos themselves, as part of its radius; null when they can't tell. A drifting scan
 * can turn a round bottle oval, but a round thing is equally wide from every side, and photos show that sharply.
 */
function ovalInPhotos(b: Body, looks: Look[]): number | null {
  const { axis, line, held, out, radius, n } = b;
  const seen: { turn: number; wide: number }[] = [];
  for (const v of looks) {
    const q: V3 = [v.cam.x - axis.c[0], v.cam.y - axis.c[1], v.cam.z - axis.c[2]];
    const cu = dot(q, axis.x), cv = dot(q, axis.z), ch = dot(q, axis.a);
    const far = Math.hypot(cu, cv);
    const toward = Math.atan2(cv, cu);
    const sides: number[][] = [[], []];
    for (let j = 0; j < n; j += 2) {
      const rho = line[j * 2];
      const h = line[j * 2 + 1];
      // Only the side wall, seen from about level
      if (!held[j] || out[j * 2] < 0.9 || rho < 0.4 * radius || far < 1.5 * rho || Math.abs(ch - h) > far) continue;
      const lean = out[j * 2 + 1] / out[j * 2];
      for (const side of [0, 1]) {
        let edge = 0;
        for (let f = 0.5; f < 1.7 && !edge; f += 0.01) {
          const r = rho * f;
          const c = (r - lean * (ch - h)) / far;
          if (Math.abs(c) >= 1) break;
          const at = toward + (side ? 1 : -1) * Math.acos(c);
          const x: V3 = [0, 1, 2].map((k) => axis.c[k] + h * axis.a[k] + r * (Math.cos(at) * axis.x[k] + Math.sin(at) * axis.z[k])) as V3;
          const d: V3 = [x[0] - v.cam.x, x[1] - v.cam.y, x[2] - v.cam.z];
          const z = -(v.r[6] * d[0] + v.r[7] * d[1] + v.r[8] * d[2]);
          if (z < 0.05) break;
          const px = Math.round(((v.r[0] * d[0] + v.r[1] * d[1] + v.r[2] * d[2]) / (z * v.tanX) + 1) * 0.5 * (v.w - 1));
          const py = Math.round((1 - (v.r[3] * d[0] + v.r[4] * d[1] + v.r[5] * d[2]) / (z * v.tanY)) * 0.5 * (v.h - 1));
          if (px < 0 || py < 0 || px >= v.w || py >= v.h) break;
          if (v.dist[py * v.w + px] > z + 0.35 * radius) {
            if (f < 0.55) break;
            edge = f;
          }
        }
        // Standing out this far it is a handle or a spout, not the body's own side
        if (edge && edge < 1.2) sides[side].push(edge);
      }
    }
    // A hand in front makes the item look narrower here and there, never wider
    if (sides[0].length > 7 && sides[1].length > 7) seen.push({ turn: toward, wide: (share(sides[0], null, 0.75) + share(sides[1], null, 0.75)) / 2 });
  }
  if (seen.length < 10) return null;
  const half = new Uint8Array(9);
  for (const s of seen) half[Math.floor((((s.turn / Math.PI) % 1) + 1) * 9) % 9] = 1;
  if (half.reduce((a, q) => a + q, 0) < 6) return null;
  const mid = share(seen.map((s) => s.wide), null, 0.5);
  const spreadOut = 1.4826 * share(seen.map((s) => Math.abs(s.wide - mid)), null, 0.5);
  let k: number[] | null = [mid, 0, 0];
  for (let round = 0; round < 8 && k; round++) {
    const M = [0, 0, 0].map(() => [0, 0, 0]);
    const v = [0, 0, 0];
    for (const s of seen) {
      const f = [1, Math.cos(2 * s.turn), Math.sin(2 * s.turn)];
      const w = 1 / (1 + ((s.wide - k[0] - k[1] * f[1] - k[2] * f[2]) / Math.max(0.015, spreadOut)) ** 2);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) M[r][c] += w * f[r] * f[c];
        v[r] += w * f[r] * s.wide;
      }
    }
    k = solve(M, v);
  }
  return k && Math.hypot(k[1], k[2]) + (spreadOut > 0.03 ? spreadOut : 0);
}

/** Is it round beyond doubt? */
function isRound(b: Body, facing: number, looks: Look[]): boolean {
  let held = 0;
  let all = 0;
  for (let j = 0; j < b.n; j++) {
    all += b.line[j * 2];
    if (b.held[j]) held += b.line[j * 2];
  }
  if (facing < 0.78 || b.part < 0.84 || held < 0.6 * all || b.lumps > 0.05 * b.radius || !b.lean.length) return false;
  // What is left of oval or corners once the scan's own wobble along the item is taken off
  if (b.lean.every((q) => q.size < 0.02 || (q.size < 0.07 && q.size - 1.5 * q.doubt < 0.018))) return true;
  // Slightly oval or three-sided may be the scan's own doing, if the photos show it equally wide all round
  if (b.lean.some((q) => q.size > 0.07 || (q.k > 3 && q.size - 1.5 * q.doubt > 0.018))) return false;
  const oval = ovalInPhotos(b, looks);
  // The rougher the scan, the less a trace of oval matters next to its lumps
  return oval !== null && oval < Math.max(0.018, Math.min(0.04, (0.8 * b.lumps) / b.radius));
}

function layOn(skin: Skin, p: Points, b: Body, grain: number): Skin {
  const { tri } = skin;
  const n = skin.ghost.length;
  const { axis, core, line, held, radius, step, cols, drift, lumps } = b;
  const one = new Float64Array(4);
  const move = new Float64Array(n * 3);
  const left = new Float64Array(n).fill(Infinity);
  const spot = new Float64Array(n * 3);
  const strong = new Uint8Array(n);
  const high = Math.max(3.3 * lumps, 0.04 * radius);
  for (let i = 0; i < n; i++) {
    const q: V3 = [p.at[i * 3] - axis.c[0], p.at[i * 3 + 1] - axis.c[1], p.at[i * 3 + 2] - axis.c[2]];
    const u = dot(q, axis.x), v = dot(q, axis.z), h = dot(q, axis.a);
    const rho = Math.hypot(u, v) || 1e-9;
    core.place(rho, h, one);
    const mid = one[0] / step;
    // The nearest place on the outline, a little way up and down from here
    let best = Infinity;
    let R = 0, Y = 0, nr = 0, nh = 0, end = false;
    for (let j = Math.max(0, Math.floor(mid) - 5); j < Math.min(b.n - 1, Math.floor(mid) + 6); j++) {
      if (!held[j] || !held[j + 1]) continue;
      const ax = line[j * 2], ay = line[j * 2 + 1];
      const ex = line[j * 2 + 2] - ax, ey = line[j * 2 + 3] - ay;
      const l2 = ex * ex + ey * ey;
      if (l2 < 1e-16) continue;
      const f = ((rho - ax) * ex + (h - ay) * ey) / l2;
      const t = Math.max(0, Math.min(1, f));
      const d = Math.hypot(rho - ax - t * ex, h - ay - t * ey);
      if (d >= best) continue;
      best = d;
      R = ax + t * ex;
      Y = ay + t * ey;
      const l = Math.sqrt(l2);
      nr = ey / l;
      nh = -ex / l;
      // Beyond the last round ring there is nothing to lie on
      end = (f < -0.6 && j > 0 && !held[j - 1]) || (f > 1.6 && j + 2 < b.n && !held[j + 2]);
    }
    strong[i] = 1;
    if (best === Infinity || end) continue;
    const cu = u / rho, cv = v / rho;
    let f = 0;
    for (let k = 0; k < 3; k++) f += p.face[i * 3 + k] * ((axis.x[k] * cu + axis.z[k] * cv) * nr + axis.a[k] * nh);
    const off = (rho - R) * nr + (h - Y) * nh >= 0 ? best : -best;
    const row = Math.max(0, Math.min(b.n - 1, Math.round(mid)));
    left[i] = off - drift[row * cols + (Math.floor((Math.atan2(v, u) / (2 * Math.PI) + 1) * cols) % cols)];
    for (let k = 0; k < 3; k++) spot[i * 3 + k] = axis.c[k] + (axis.x[k] * cu + axis.z[k] * cv) * R + axis.a[k] * Y - p.at[i * 3 + k];
    if (f > -0.2 && best < 0.3 * radius && (skin.ghost[i] || Math.abs(left[i]) < high)) strong[i] = 0;
  }

  // What leaves the round shape over a connected area is part of the item; a lone spike or pit is not
  const parent = new Int32Array(n).map((_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) a = parent[a] = parent[parent[a]];
    return a;
  };
  const area = new Float64Array(n);
  for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) if (strong[tri[t + e]] && strong[tri[t + ((e + 1) % 3)]]) parent[find(tri[t + e])] = find(tri[t + ((e + 1) % 3)]);
  // Something real stands out to one side; where the scan was torn, bits lie in front and behind by turns
  const lean = new Float64Array(n);
  const rough = new Float64Array(n);
  for (let i = 0; i < n; i++) if (strong[i]) {
    const r = find(i);
    area[r] += p.size[i];
    if (Number.isFinite(left[i])) {
      lean[r] += p.size[i] * left[i];
      rough[r] += p.size[i] * Math.abs(left[i]);
    }
  }
  // A shallow hollow or swelling is the scan's own too: shine and plain color leave those, a grip or a latch goes further
  const torn = (r: number): boolean => {
    const height = lean[r] / area[r];
    return area[r] < 0.6 * radius * radius && (Math.abs(lean[r]) < 0.75 * rough[r] || (Math.abs(height) < 0.15 * radius));
  };
  const keep = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (strong[i] && ((area[find(i)] > 0.1 * radius * radius && !torn(find(i))) || !Number.isFinite(left[i]) || Math.abs(left[i]) > 0.35 * radius)) keep[i] = 1;
  // It reaches down to where it meets the body, not just to where it stands out clearly
  for (let ring = 0; ring < Math.min(8, (0.25 * radius) / grain); ring++) {
    const next: number[] = [];
    for (let t = 0; t < tri.length; t += 3) {
      if (!keep[tri[t]] && !keep[tri[t + 1]] && !keep[tri[t + 2]]) continue;
      for (let e = 0; e < 3; e++) if (!keep[tri[t + e]] && Math.abs(left[tri[t + e]]) > 1.3 * lumps) next.push(tri[t + e]);
    }
    if (!next.length) break;
    for (const i of next) keep[i] = 1;
  }
  for (let i = 0; i < n; i++) if (!keep[i]) for (let k = 0; k < 3; k++) move[i * 3 + k] = spot[i * 3 + k];
  // The rest moves along with the body it sits on, so no step appears where they meet
  const near: number[][] = Array.from({ length: n }, () => []);
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = tri[t + e], c = tri[t + ((e + 1) % 3)];
      if (keep[a]) near[a].push(c);
      if (keep[c]) near[c].push(a);
    }
  const loose = Array.from({ length: n }, (_, i) => i).filter((i) => near[i].length);
  for (let round = 0; round < 80; round++)
    for (let q = 0; q < loose.length; q++) {
      const i = loose[round % 2 ? loose.length - 1 - q : q];
      for (let k = 0; k < 3; k++) {
        let sum = 0;
        for (const c of near[i]) sum += move[c * 3 + k];
        move[i * 3 + k] += 1.7 * (sum / near[i].length - move[i * 3 + k]);
      }
    }
  const pos = skin.pos.slice();
  for (let i = 0; i < pos.length; i++) pos[i] += move[i];
  return { pos, ghost: skin.ghost, tri };
}

/**
 * Lays the round body of an item on its smooth shape. Gives back the very same skin when nothing is clearly round.
 * `grain` is the size of the scan's own detail, `up` a likely direction for the axis. The axis comes back with a new skin.
 */
export function smoothRound<T extends Skin>(skin: T, grain: number, looks: Look[], up: V3): T | (Skin & { axis: V3 }) {
  const p = measured(skin);
  const best = likelyAxes(few(p, 3000), [up])[0];
  if (!best || best.score < 0.78) return skin;
  const b = turned(p, best.axis, grain);
  if (!b || !isRound(b, best.score, looks)) return skin;
  return { ...layOn(skin, p, b, grain), axis: b.axis.a };
}

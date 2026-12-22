/**
 * How something turned and moved between two pictures of it, from spots found in both.
 * Camera axes here: x right, y down, z forward. A point X seen by the second camera is R X + t in the first one's axes
 * turned: x2 ~ R x1 z + t. The length of t can't be known from two pictures alone.
 */

/** Real roots of a polynomial, coefficients from the constant up, within +-limit */
export function realRoots(c: ArrayLike<number>, degree: number, limit: number): number[] {
  let n = degree;
  let big = 0;
  for (let i = 0; i <= n; i++) big = Math.max(big, Math.abs(c[i]));
  while (n > 0 && Math.abs(c[n]) < 1e-14 * big) n--;
  if (n < 1) return [];
  if (n === 1) {
    const r = -c[0] / c[1];
    return Math.abs(r) <= limit ? [r] : [];
  }
  // Between two turning points a curve crosses zero at most once
  const d = new Float64Array(n);
  for (let i = 1; i <= n; i++) d[i - 1] = i * c[i];
  const turns = realRoots(d, n - 1, limit);
  const at = (x: number): number => {
    let v = c[n];
    for (let i = n - 1; i >= 0; i--) v = v * x + c[i];
    return v;
  };
  const ends = [-limit, ...turns, limit];
  const out: number[] = [];
  let fa = at(ends[0]);
  for (let k = 0; k + 1 < ends.length; k++) {
    let a = ends[k];
    let b = ends[k + 1];
    const fb = at(b);
    if (fa === 0) out.push(a);
    else if (fa < 0 !== fb < 0) {
      let fl = fa;
      // Halving to get close, then Newton's steps, kept between the two ends
      let x = (a + b) / 2;
      for (let it = 0; it < 60; it++) {
        const fx = at(x);
        if (fx === 0) break;
        if (fx < 0 === fl < 0) {
          a = x;
          fl = fx;
        } else b = x;
        let s = d[n - 1];
        for (let i = n - 2; i >= 0; i--) s = s * x + d[i];
        let y = x - fx / s;
        if (!(y > a && y < b)) y = (a + b) / 2;
        if (Math.abs(y - x) < 1e-13 * Math.max(1, Math.abs(x))) {
          x = y;
          break;
        }
        x = y;
      }
      out.push(x);
    }
    fa = fb;
  }
  return out;
}

// Where the product of two of x, y, z, 1 goes among [xx xy xz yy yz zz x y z 1]
const QUAD = [0, 1, 2, 6, 1, 3, 4, 7, 2, 4, 5, 8, 6, 7, 8, 9];
// And one of those times one of x, y, z, 1, among the cubic terms in the order the elimination wants:
// xxx yyy xxy xyy xxz xx yyz yy xyz xy | xzz xz x yzz yz y zzz zz z 1
const CUBE: number[] = (() => {
  const name = ['xxx', 'yyy', 'xxy', 'xyy', 'xxz', 'xx', 'yyz', 'yy', 'xyz', 'xy', 'xzz', 'xz', 'x', 'yzz', 'yz', 'y', 'zzz', 'zz', 'z', ''];
  const quad = ['xx', 'xy', 'xz', 'yy', 'yz', 'zz', 'x', 'y', 'z', ''];
  const one = ['x', 'y', 'z', ''];
  return quad.flatMap((q) => one.map((o) => name.indexOf([...(q + o)].sort().join(''))));
})();

const Q = new Float64Array(5 * 9);
const basis = new Float64Array(4 * 9);
const EE = new Float64Array(6 * 10);
const M = new Float64Array(10 * 20);
const quad = new Float64Array(10);

/** All movements that five shared spots allow (Nister's method). Each answer is a 3x3 matrix, row by row */
export function fivePoint(a: Float64Array, b: Float64Array, pick: ArrayLike<number>, out: Float64Array[]): number {
  for (let i = 0; i < 5; i++) {
    const p = pick[i] * 2;
    const x = a[p], y = a[p + 1], u = b[p], v = b[p + 1];
    Q.set([u * x, u * y, u, v * x, v * y, v, x, y, 1], i * 9);
  }
  // --- the four matrices orthogonal to all five: elimination with full pivoting
  const col = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  for (let r = 0; r < 5; r++) {
    let best = 0;
    let pr = r;
    let pc = r;
    for (let i = r; i < 5; i++) for (let j = r; j < 9; j++) if (Math.abs(Q[i * 9 + j]) > best) {
      best = Math.abs(Q[i * 9 + j]);
      pr = i;
      pc = j;
    }
    if (best < 1e-10) return 0;
    if (pr !== r) for (let j = 0; j < 9; j++) {
      const t = Q[r * 9 + j];
      Q[r * 9 + j] = Q[pr * 9 + j];
      Q[pr * 9 + j] = t;
    }
    if (pc !== r) {
      for (let i = 0; i < 5; i++) {
        const t = Q[i * 9 + r];
        Q[i * 9 + r] = Q[i * 9 + pc];
        Q[i * 9 + pc] = t;
      }
      const t = col[r];
      col[r] = col[pc];
      col[pc] = t;
    }
    const inv = 1 / Q[r * 9 + r];
    for (let j = r; j < 9; j++) Q[r * 9 + j] *= inv;
    for (let i = 0; i < 5; i++) {
      if (i === r) continue;
      const f = Q[i * 9 + r];
      if (f) for (let j = r; j < 9; j++) Q[i * 9 + j] -= f * Q[r * 9 + j];
    }
  }
  basis.fill(0);
  for (let k = 0; k < 4; k++) {
    for (let r = 0; r < 5; r++) basis[k * 9 + col[r]] = -Q[r * 9 + 5 + k];
    basis[k * 9 + col[5 + k]] = 1;
    // Made orthogonal and of length one, which keeps the numbers further on well behaved
    for (let j = 0; j < k; j++) {
      let s = 0;
      for (let i = 0; i < 9; i++) s += basis[k * 9 + i] * basis[j * 9 + i];
      for (let i = 0; i < 9; i++) basis[k * 9 + i] -= s * basis[j * 9 + i];
    }
    let l = 0;
    for (let i = 0; i < 9; i++) l += basis[k * 9 + i] ** 2;
    l = 1 / Math.sqrt(l);
    for (let i = 0; i < 9; i++) basis[k * 9 + i] *= l;
  }
  // E = x B0 + y B1 + z B2 + B3. Ten conditions make it a real movement
  M.fill(0);
  const e = (i: number, k: number) => basis[k * 9 + i];
  EE.fill(0);
  const pair = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];
  pair.forEach(([r, s], q) => {
    for (let c = 0; c < 3; c++)
      for (let m = 0; m < 4; m++) for (let n = 0; n < 4; n++) EE[q * 10 + QUAD[m * 4 + n]] += e(r * 3 + c, m) * e(s * 3 + c, n);
  });
  const at = [0, 1, 2, 1, 3, 4, 2, 4, 5];
  const half = new Float64Array(10);
  for (let i = 0; i < 10; i++) half[i] = (EE[i] + EE[30 + i] + EE[50 + i]) / 2;
  // 2 E E' E - trace(E E') E = 0, nine conditions
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) {
      const row = (r * 3 + c) * 20;
      for (let k = 0; k < 3; k++) {
        const o = at[r * 3 + k] * 10;
        for (let q = 0; q < 10; q++) {
          const v = EE[o + q] - (r === k ? half[q] : 0);
          if (v) for (let m = 0; m < 4; m++) M[row + CUBE[q * 4 + m]] += v * e(k * 3 + c, m);
        }
      }
    }
  // and its determinant is nothing
  for (const [i, j, k, l, m, sg] of [[0, 4, 8, 0, 0, 1], [0, 5, 7, 0, 0, -1], [1, 5, 6, 0, 0, 1], [1, 3, 8, 0, 0, -1], [2, 3, 7, 0, 0, 1], [2, 4, 6, 0, 0, -1]]) {
    void l; void m;
    quad.fill(0);
    for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) quad[QUAD[p * 4 + q]] += e(i, p) * e(j, q);
    for (let q = 0; q < 10; q++) for (let p = 0; p < 4; p++) M[180 + CUBE[q * 4 + p]] += sg * quad[q] * e(k, p);
  }
  for (let r = 0; r < 10; r++) {
    let best = 0;
    let pr = r;
    for (let i = r; i < 10; i++) if (Math.abs(M[i * 20 + r]) > best) {
      best = Math.abs(M[i * 20 + r]);
      pr = i;
    }
    if (best < 1e-12) return 0;
    if (pr !== r) for (let j = r; j < 20; j++) {
      const t = M[r * 20 + j];
      M[r * 20 + j] = M[pr * 20 + j];
      M[pr * 20 + j] = t;
    }
    const inv = 1 / M[r * 20 + r];
    for (let j = r; j < 20; j++) M[r * 20 + j] *= inv;
    for (let i = 0; i < 10; i++) {
      if (i === r) continue;
      const f = M[i * 20 + r];
      if (f) for (let j = r; j < 20; j++) M[i * 20 + j] -= f * M[r * 20 + j];
    }
  }
  // Rows xxz, yyz, xyz less z times rows xx, yy, xy: three conditions with only x, y and powers of z
  const P: Float64Array[] = [];
  for (const [p, q] of [[4, 5], [6, 7], [8, 9]]) {
    const A = (i: number) => M[p * 20 + 10 + i];
    const B = (i: number) => M[q * 20 + 10 + i];
    P.push(Float64Array.from([A(2), A(1) - B(2), A(0) - B(1), -B(0)]));
    P.push(Float64Array.from([A(5), A(4) - B(5), A(3) - B(4), -B(3)]));
    P.push(Float64Array.from([A(9), A(8) - B(9), A(7) - B(8), A(6) - B(7), -B(6)]));
  }
  const mul = (p: Float64Array, q: Float64Array): Float64Array => {
    const o = new Float64Array(p.length + q.length - 1);
    for (let i = 0; i < p.length; i++) for (let j = 0; j < q.length; j++) o[i + j] += p[i] * q[j];
    return o;
  };
  const det = new Float64Array(11);
  const add = (p: Float64Array, s: number) => {
    for (let i = 0; i < p.length; i++) det[i] += s * p[i];
  };
  const minor = (r: number, s: number, c: number, d: number): Float64Array => {
    const x = mul(P[r * 3 + c], P[s * 3 + d]);
    const y = mul(P[r * 3 + d], P[s * 3 + c]);
    return x.map((v, i) => v - y[i]);
  };
  add(mul(P[2], minor(1, 2, 0, 1)), 1);
  add(mul(P[5], minor(0, 2, 0, 1)), -1);
  add(mul(P[8], minor(0, 1, 0, 1)), 1);
  let found = 0;
  const val = (p: Float64Array, z: number): number => {
    let v = 0;
    for (let i = p.length - 1; i >= 0; i--) v = v * z + p[i];
    return v;
  };
  for (const z of realRoots(det, 10, 60)) {
    const B = P.map((p) => val(p, z));
    // x and y from the two rows that say it most clearly
    let top = 0;
    let x = 0;
    let y = 0;
    for (const [r, s] of [[0, 1], [0, 2], [1, 2]]) {
      const d = B[r * 3] * B[s * 3 + 1] - B[r * 3 + 1] * B[s * 3];
      if (Math.abs(d) <= Math.abs(top)) continue;
      top = d;
      x = (-B[r * 3 + 2] * B[s * 3 + 1] + B[r * 3 + 1] * B[s * 3 + 2]) / d;
      y = (-B[r * 3] * B[s * 3 + 2] + B[r * 3 + 2] * B[s * 3]) / d;
    }
    if (!top) continue;
    const E = out[found] ?? (out[found] = new Float64Array(9));
    let l = 0;
    for (let i = 0; i < 9; i++) l += (E[i] = x * basis[i] + y * basis[9 + i] + z * basis[18 + i] + basis[27 + i]) ** 2;
    if (!(l > 0 && l < Infinity)) continue;
    l = 1 / Math.sqrt(l);
    for (let i = 0; i < 9; i++) E[i] *= l;
    if (++found >= 10) break;
  }
  return found;
}

/** Squared distance of a pair of spots from what a movement allows, in units of the coordinates (first-order) */
export function offBy(E: Float64Array, a: Float64Array, b: Float64Array, i: number): number {
  const x = a[i * 2], y = a[i * 2 + 1], u = b[i * 2], v = b[i * 2 + 1];
  const p = E[0] * x + E[1] * y + E[2];
  const q = E[3] * x + E[4] * y + E[5];
  const r = E[6] * x + E[7] * y + E[8];
  const s = E[0] * u + E[3] * v + E[6];
  const t = E[1] * u + E[4] * v + E[7];
  const c = u * p + v * q + r;
  return (c * c) / (p * p + q * q + s * s + t * t + 1e-300);
}

/** The movement's turn and direction of travel, in the one of four ways that puts the spots in front of both pictures */
export function takeApart(E: Float64Array, a: Float64Array, b: Float64Array, use: ArrayLike<number>): { R: Float64Array; t: number[]; front: number; angle: number } {
  // t is what E' sends to nothing: the longest cross product of two columns
  const c = [0, 1, 2].map((k) => [E[k], E[3 + k], E[6 + k]]);
  const X = (p: number[], q: number[]) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const all = [X(c[0], c[1]), X(c[1], c[2]), X(c[2], c[0])].sort((p, q) => Math.hypot(...q) - Math.hypot(...p));
  const l = Math.hypot(...all[0]);
  const T = all[0].map((v) => v / l);
  // For E = [t]x R of any length: R ~ cofactors(E) - [t]x E, up to that length
  const n = Math.sqrt(E.reduce((s, v) => s + v * v, 0) / 2);
  let best: { R: Float64Array; t: number[]; front: number; angle: number } | null = null;
  for (const sg of [1, -1]) {
    const S = Float64Array.from(E, (v) => (v / n) * sg);
    const r = [0, 1, 2].map((k) => [S[k * 3], S[k * 3 + 1], S[k * 3 + 2]]);
    const co = [X(r[1], r[2]), X(r[2], r[0]), X(r[0], r[1])];
    const R = new Float64Array(9);
    const tx = [0, -T[2], T[1], T[2], 0, -T[0], -T[1], T[0], 0];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += tx[i * 3 + k] * S[k * 3 + j];
      R[i * 3 + j] = co[i][j] - s;
    }
    straighten(R);
    for (const way of [1, -1]) {
      const t = T.map((v) => v * way);
      let front = 0;
      const angles: number[] = [];
      for (let q = 0; q < use.length; q++) {
        const i = use[q];
        const z = depths(R, t, a[i * 2], a[i * 2 + 1], b[i * 2], b[i * 2 + 1]);
        if (z[0] > 0 && z[1] > 0) {
          front++;
          angles.push(z[2]);
        }
      }
      if (!best || front > best.front) {
        angles.sort((p, q) => p - q);
        best = { R, t, front, angle: angles[angles.length >> 1] ?? 0 };
      }
    }
  }
  return best!;
}

/** Distances along both lines of sight to where they pass closest, and the angle between them */
export function depths(R: Float64Array, t: ArrayLike<number>, x: number, y: number, u: number, v: number): [number, number, number] {
  const p = R[0] * x + R[1] * y + R[2];
  const q = R[3] * x + R[4] * y + R[5];
  const r = R[6] * x + R[7] * y + R[8];
  const aa = p * p + q * q + r * r;
  const bb = u * u + v * v + 1;
  const ab = p * u + q * v + r;
  const at = p * t[0] + q * t[1] + r * t[2];
  const bt = u * t[0] + v * t[1] + t[2];
  const d = aa * bb - ab * ab;
  if (d < 1e-14 * aa * bb) return [-1, -1, 0];
  return [(ab * bt - bb * at) / d, (aa * bt - ab * at) / d, Math.acos(Math.min(1, ab / Math.sqrt(aa * bb)))];
}

/** Nearest pure turn */
export function straighten(R: Float64Array): void {
  for (let it = 0; it < 8; it++) {
    // Average with the inverse transposed, which settles on the nearest turn
    const c0 = R[4] * R[8] - R[5] * R[7], c1 = R[5] * R[6] - R[3] * R[8], c2 = R[3] * R[7] - R[4] * R[6];
    const det = R[0] * c0 + R[1] * c1 + R[2] * c2;
    if (Math.abs(det) < 1e-12) return;
    const I = [c0, c1, c2, R[2] * R[7] - R[1] * R[8], R[0] * R[8] - R[2] * R[6], R[1] * R[6] - R[0] * R[7], R[1] * R[5] - R[2] * R[4], R[2] * R[3] - R[0] * R[5], R[0] * R[4] - R[1] * R[3]];
    let moved = 0;
    for (let i = 0; i < 9; i++) {
      const v = (R[i] + I[i] / det) / 2;
      moved += Math.abs(v - R[i]);
      R[i] = v;
    }
    if (moved < 1e-14) break;
  }
}

/** Camera placements from three known points: each answer is R (9) then t (3), with x_camera = R X + t */
export function threePoint(world: Float64Array, seen: Float64Array, pick: ArrayLike<number>, out: Float64Array[]): number {
  const w = [0, 1, 2].map((k) => [world[pick[k] * 3], world[pick[k] * 3 + 1], world[pick[k] * 3 + 2]]);
  const f = [0, 1, 2].map((k) => {
    const x = seen[pick[k] * 2], y = seen[pick[k] * 2 + 1];
    const l = 1 / Math.sqrt(x * x + y * y + 1);
    return [x * l, y * l, l];
  });
  const d2 = (p: number[], q: number[]) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  const dot = (p: number[], q: number[]) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const a2 = d2(w[1], w[2]);
  const b2 = d2(w[0], w[2]);
  const c2 = d2(w[0], w[1]);
  if (Math.min(a2, b2, c2) < 1e-16) return 0;
  const ca = dot(f[1], f[2]);
  const cb = dot(f[0], f[2]);
  const cg = dot(f[0], f[1]);
  // Grunert's equation for the ratio of two of the distances
  const p = (a2 - c2) / b2;
  const q = (a2 + c2) / b2;
  const c = [
    (1 + p) ** 2 - ((4 * a2) / b2) * cg * cg,
    4 * (-p * (1 + p) * cb + ((2 * a2) / b2) * cg * cg * cb - (1 - q) * ca * cg),
    2 * (p * p - 1 + 2 * p * p * cb * cb + ((2 * (b2 - c2)) / b2) * ca * ca - 4 * q * ca * cb * cg + ((2 * (b2 - a2)) / b2) * cg * cg),
    4 * (p * (1 - p) * cb - (1 - q) * ca * cg + ((2 * c2) / b2) * ca * ca * cb),
    (p - 1) ** 2 - ((4 * c2) / b2) * ca * ca,
  ];
  let n = 0;
  for (const v of realRoots(c, 4, 1000)) {
    if (v <= 0) continue;
    const den = 2 * (cg - v * ca);
    if (Math.abs(den) < 1e-10) continue;
    const u = ((p - 1) * v * v - 2 * p * cb * v + 1 + p) / den;
    if (u <= 0) continue;
    const s = b2 / (1 + v * v - 2 * v * cb);
    if (!(s > 0)) continue;
    const s1 = Math.sqrt(s);
    const g = [f[0].map((k) => k * s1), f[1].map((k) => k * s1 * u), f[2].map((k) => k * s1 * v)];
    // The turn that lays one triangle on the other
    const frame = (t: number[][]): number[][] | null => {
      const x = t[1].map((k, i) => k - t[0][i]);
      const lx = Math.hypot(...x);
      const e = x.map((k) => k / lx);
      const y = t[2].map((k, i) => k - t[0][i]);
      const z = [e[1] * y[2] - e[2] * y[1], e[2] * y[0] - e[0] * y[2], e[0] * y[1] - e[1] * y[0]];
      const lz = Math.hypot(...z);
      if (lz < 1e-12) return null;
      const h = z.map((k) => k / lz);
      return [e, [h[1] * e[2] - h[2] * e[1], h[2] * e[0] - h[0] * e[2], h[0] * e[1] - h[1] * e[0]], h];
    };
    const A = frame(w);
    const B = frame(g);
    if (!A || !B) continue;
    const o = out[n] ?? (out[n] = new Float64Array(12));
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = B[0][i] * A[0][j] + B[1][i] * A[1][j] + B[2][i] * A[2][j];
    for (let i = 0; i < 3; i++) o[9 + i] = g[0][i] - (o[i * 3] * w[0][0] + o[i * 3 + 1] * w[0][1] + o[i * 3 + 2] * w[0][2]);
    if (++n >= 4) break;
  }
  return n;
}

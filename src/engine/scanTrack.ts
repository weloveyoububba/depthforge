import * as THREE from 'three';

/**
 * Follows the phone through every picture of a scan.
 *
 * Neighbouring pictures are only a few degrees apart, and the motion sensor says how the phone turned in
 * between, so each detail can be followed with little room for error. That matters on tiles, rugs and
 * planks: matching pictures taken far apart happily locks one tile over and builds everything twice.
 * All camera positions and points are then solved together, and places seen again later (the end of a
 * circle, a second lap) are recognised and pulled together, so more laps make the result better.
 */

export interface TrackPicture {
  /** Brightness, 0 to 255 */
  gray: Float32Array;
  /** How the phone was held (camera to world), when the sensor gave it */
  quat: THREE.Quaternion | null;
  /** Relative nearness from the AI, same grid as gray. Only the pictures the model is built from have it. */
  near?: Float32Array;
}

export interface TrackedScan {
  position: THREE.Vector3[];
  quaternion: THREE.Quaternion[];
  /** Pictures that were placed */
  placed: boolean[];
  fovLongDeg: number;
  /** Typical miss of a solved point, in pixels */
  medianPx: number;
  points: number;
  /** How many points are shared between pictures taken at different times */
  revisits: number;
  /** nearness * a + b = 1 / distance, for pictures that have it */
  scale: ([number, number] | null)[];
  /** Solved points seen in each picture: x, y, 1 / distance */
  seen: Float32Array[];
}

interface Track {
  /** Where the point is; meaningless until ready */
  x: number;
  y: number;
  z: number;
  ready: boolean;
  /** cam, u, v triples */
  obs: number[];
}

const HALF = 4;
const SN = (2 * HALF + 1) ** 2;

const rowsOf = (q: THREE.Quaternion, out: Float64Array, at: number) => {
  const e = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
  for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) out[at + c * 3 + k] = e[c * 4 + k];
};

const bil = (g: Float32Array, w: number, x: number, y: number): number => {
  const x0 = x | 0;
  const y0 = y | 0;
  const fx = x - x0;
  const fy = y - y0;
  const p = y0 * w + x0;
  return (g[p] * (1 - fx) + g[p + 1] * fx) * (1 - fy) + (g[p + w] * (1 - fx) + g[p + w + 1] * fx) * fy;
};

function soften(g: Float32Array, w: number, h: number): Float32Array {
  const t = g.slice();
  for (let y = 0; y < h; y++) for (let x = 1; x < w - 1; x++) t[y * w + x] = (g[y * w + x - 1] + 2 * g[y * w + x] + g[y * w + x + 1]) / 4;
  const o = t.slice();
  for (let y = 1; y < h - 1; y++) for (let x = 0; x < w; x++) o[y * w + x] = (t[(y - 1) * w + x] + 2 * t[y * w + x] + t[(y + 1) * w + x]) / 4;
  return o;
}

function quarter(g: Float32Array, w: number, h: number): Float32Array {
  const W = w >> 2;
  const H = h >> 2;
  const o = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) s += g[(y * 4 + j) * w + x * 4 + i];
      o[y * W + x] = s / 16;
    }
  return o;
}

function corners(g: Float32Array, w: number, h: number, cell: number, taken: Uint8Array): [number, number][] {
  const out: [number, number][] = [];
  const m = 10;
  const C = Math.ceil(w / cell);
  for (let cy = 0; cy * cell < h; cy++)
    for (let cx = 0; cx < C; cx++) {
      if (taken[cy * C + cx]) continue;
      let best = 14;
      let at: [number, number] | null = null;
      for (let y = Math.max(m, cy * cell); y < Math.min(h - m, (cy + 1) * cell); y += 1)
        for (let x = Math.max(m, cx * cell); x < Math.min(w - m, (cx + 1) * cell); x += 1) {
          let a = 0;
          let b = 0;
          let c = 0;
          for (let j = -2; j <= 2; j += 2)
            for (let i = -2; i <= 2; i += 2) {
              const p = (y + j) * w + x + i;
              const gx = g[p + 1] - g[p - 1];
              const gy = g[p + w] - g[p - w];
              a += gx * gx;
              b += gx * gy;
              c += gy * gy;
            }
          const s = (a + c - Math.sqrt((a - c) ** 2 + 4 * b * b)) / 2;
          if (s > best) {
            best = s;
            at = [x, y];
          }
        }
      if (at) out.push(at);
    }
  return out;
}

export async function trackScan(
  pictures: TrackPicture[],
  w: number,
  h: number,
  startFovDeg: number,
  onStage: (text: string) => Promise<boolean>
): Promise<TrackedScan | null> {
  const n = pictures.length;
  if (n < 6) return null;
  // Without a motion sensor (blocked in some browsers' frames) the turns are read from the pictures,
  // and the first picture is taken as held upright
  const blind = pictures.some((p) => !p.quat);
  const gray = pictures.map((p) => soften(p.gray, w, h));
  const small = gray.map((g) => quarter(g, w, h));
  const W = w >> 2;
  const H = h >> 2;
  const cx = (w - 1) / 2;
  const cy = (h - 1) / 2;
  let F = (Math.max(w, h) - 1) / 2 / Math.tan((startFovDeg * Math.PI) / 360);
  const F0 = F;
  /** Sensor rotation, world to camera, row by row */
  const G = new Float64Array(n * 9);
  pictures.forEach((p, i) => rowsOf(blind ? new THREE.Quaternion() : p.quat!, G, i * 9));
  const R = G.slice();
  const C = new Float64Array(n * 3);
  const placed = new Array<boolean>(n).fill(false);

  // --- Following details from picture to picture -------------------------------------------------
  const tracks: Track[] = [];
  const cell = Math.max(12, Math.round(Math.sqrt((w * h) / 380)));
  const COLS = Math.ceil(w / cell);
  const tpl = new Float32Array(SN);
  const rel = new Float64Array(9);
  const relative = (i: number, j: number, from: Float64Array) => {
    // camera i -> camera j
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) rel[a * 3 + b] = from[j * 9 + a * 3] * from[i * 9 + b * 3] + from[j * 9 + a * 3 + 1] * from[i * 9 + b * 3 + 1] + from[j * 9 + a * 3 + 2] * from[i * 9 + b * 3 + 2];
  };
  const turnTo = (u: number, v: number, out: number[]): boolean => {
    const x = (u - cx) / F;
    const y = (cy - v) / F;
    const z = -(rel[6] * x + rel[7] * y - rel[8]);
    if (z < 0.2) return false;
    out[0] = cx + (F * (rel[0] * x + rel[1] * y - rel[2])) / z;
    out[1] = cy - (F * (rel[3] * x + rel[4] * y - rel[5])) / z;
    return true;
  };
  const p0 = [0, 0];
  const p1 = [0, 0];
  const p2 = [0, 0];
  const ox = new Float32Array(SN);
  const oy = new Float32Array(SN);

  /** Finds where patch (u, v) of picture i went in picture j, starting from a guess. Score 0 = not found */
  const refineAt = (i: number, j: number, u: number, v: number, gu: number, gv: number, M: number[], span: number, out: number[], stride = 1): number => {
    const A = gray[i];
    const B = gray[j];
    const m = HALF * stride + 2;
    if (u < m || v < m || u > w - 1 - m || v > h - 1 - m) return 0;
    let mean = 0;
    for (let r = -HALF, q = 0; r <= HALF; r++)
      for (let c = -HALF; c <= HALF; c++, q++) {
        mean += tpl[q] = bil(A, w, u + c * stride, v + r * stride);
        ox[q] = (M[0] * c + M[1] * r) * stride;
        oy[q] = (M[2] * c + M[3] * r) * stride;
      }
    mean /= SN;
    let dev = 0;
    for (let q = 0; q < SN; q++) dev += (tpl[q] -= mean) ** 2;
    if (dev < SN * 6) return 0;
    dev = Math.sqrt(dev);
    const far = Math.max(Math.abs(ox[0]), Math.abs(ox[SN - 1]), Math.abs(ox[2 * HALF]), Math.abs(oy[0]), Math.abs(oy[SN - 1]), Math.abs(oy[2 * HALF])) + 1.5;
    const ncc = (a: number, b: number): number => {
      if (a < far || b < far || a > w - 1 - far || b > h - 1 - far) return -1;
      let s = 0;
      let s2 = 0;
      let c = 0;
      for (let q = 0; q < SN; q++) {
        const g = bil(B, w, a + ox[q], b + oy[q]);
        s += g;
        s2 += g * g;
        c += g * tpl[q];
      }
      const vr = s2 - (s * s) / SN;
      return vr > SN * 4 ? c / (dev * Math.sqrt(vr)) : -1;
    };
    let best = ncc(gu, gv);
    let bu = gu;
    let bv = gv;
    if (span > 0)
      for (let dv = -span; dv <= span; dv += 1.5)
        for (let du = -span; du <= span; du += 1.5) {
          const s = ncc(gu + du, gv + dv);
          if (s > best) {
            best = s;
            bu = gu + du;
            bv = gv + dv;
          }
        }
    if (best < 0.45) return 0;
    for (let st = 0.8; st >= 0.05; st /= 2)
      for (let it = 0; it < 4; it++) {
        let moved = false;
        for (let d = 0; d < 4; d++) {
          const a = bu + (d === 0 ? st : d === 1 ? -st : 0);
          const b = bv + (d === 2 ? st : d === 3 ? -st : 0);
          const s = ncc(a, b);
          if (s > best) {
            best = s;
            bu = a;
            bv = b;
            moved = true;
          }
        }
        if (!moved) break;
      }
    out[0] = bu;
    out[1] = bv;
    return best;
  };

  /** Coarse search on the small picture: the best few places the patch could have gone */
  const coarse = (i: number, j: number, u: number, v: number, gu: number, gv: number, M: number[], reach: number): [number, number, number][] => {
    const A = small[i];
    const B = small[j];
    const T = 2;
    const N = 25;
    const t = new Float32Array(N);
    const ax = new Float32Array(N);
    const ay = new Float32Array(N);
    const us = (u - 1.5) / 4;
    const vs = (v - 1.5) / 4;
    if (us < 3 || vs < 3 || us > W - 4 || vs > H - 4) return [];
    let mean = 0;
    for (let r = -T, q = 0; r <= T; r++)
      for (let c = -T; c <= T; c++, q++) {
        mean += t[q] = bil(A, W, us + c, vs + r);
        ax[q] = M[0] * c + M[1] * r;
        ay[q] = M[2] * c + M[3] * r;
      }
    mean /= N;
    let dev = 0;
    for (let q = 0; q < N; q++) dev += (t[q] -= mean) ** 2;
    if (dev < N * 6) return [];
    dev = Math.sqrt(dev);
    const ou = (gu - 1.5) / 4;
    const ov = (gv - 1.5) / 4;
    const S = 2 * reach + 1;
    const map = new Float32Array(S * S).fill(-1);
    for (let dy = -reach; dy <= reach; dy++)
      for (let dx = -reach; dx <= reach; dx++) {
        const a = ou + dx;
        const b = ov + dy;
        if (a < 3 || b < 3 || a > W - 5 || b > H - 5) continue;
        let s = 0;
        let s2 = 0;
        let c = 0;
        for (let q = 0; q < N; q++) {
          const g = B[((b + ay[q] + 0.5) | 0) * W + ((a + ax[q] + 0.5) | 0)];
          s += g;
          s2 += g * g;
          c += g * t[q];
        }
        const vr = s2 - (s * s) / N;
        map[(dy + reach) * S + dx + reach] = vr > N * 3 ? c / (dev * Math.sqrt(vr)) : -1;
      }
    const peaks: [number, number, number][] = [];
    for (let y = 0; y < S; y++)
      for (let x = 0; x < S; x++) {
        const s = map[y * S + x];
        if (s < 0.6) continue;
        let top = true;
        for (let r = -1; r <= 1 && top; r++)
          for (let c = -1; c <= 1; c++) {
            const Y = y + r;
            const X = x + c;
            if ((r || c) && Y >= 0 && X >= 0 && Y < S && X < S && map[Y * S + X] > s) {
              top = false;
              break;
            }
          }
        if (top) peaks.push([s, (ou + x - reach) * 4 + 1.5, (ov + y - reach) * 4 + 1.5]);
      }
    return peaks.sort((a, b) => b[0] - a[0]).slice(0, 4);
  };

  const local = (u: number, v: number): number[] | null => {
    if (!turnTo(u, v, p0) || !turnTo(u + 6, v, p1) || !turnTo(u, v + 6, p2)) return null;
    return [(p1[0] - p0[0]) / 6, (p2[0] - p0[0]) / 6, (p1[1] - p0[1]) / 6, (p2[1] - p0[1]) / 6];
  };

  /**
   * The one movement between two pictures that explains most matches: a small correction to the sensed
   * turn and a direction of travel. `miss` is how far each match is from what that movement allows.
   */
  const explain = (pairs: number[][], T: Float64Array): { t: number[]; turned: Float64Array; score: number; miss: number[]; travel: number } => {
    const A = pairs.map((p) => [(p[0] - cx) / F, (cy - p[1]) / F, -1]);
    const B = pairs.map((p) => [(p[2] - cx) / F, (cy - p[3]) / F, -1]);
    const turned = T.slice();
    const N = new Float64Array(pairs.length * 4);
    const prepare = (M: Float64Array) => {
      for (let i = 0; i < A.length; i++) {
        const a = A[i];
        const y = B[i];
        const r0 = M[0] * a[0] + M[1] * a[1] + M[2] * a[2];
        const r1 = M[3] * a[0] + M[4] * a[1] + M[5] * a[2];
        const r2 = M[6] * a[0] + M[7] * a[1] + M[8] * a[2];
        // n . t = 0 for the direction of travel t; scaled so n . t is a distance in pixels
        const n0 = r1 * y[2] - r2 * y[1];
        const n1 = r2 * y[0] - r0 * y[2];
        const n2 = r0 * y[1] - r1 * y[0];
        const slip = Math.hypot(r0 / -r2 - y[0], r1 / -r2 - y[1]) * F;
        const k = slip / Math.max(1e-9, Math.hypot(n0, n1, n2));
        N[i * 4] = n0 * k;
        N[i * 4 + 1] = n1 * k;
        N[i * 4 + 2] = n2 * k;
        N[i * 4 + 3] = slip;
      }
    };
    const rate = (t: number[], sg: number) => {
      let s = 0;
      for (let i = 0; i < N.length; i += 4) {
        const e = (N[i] * t[0] + N[i + 1] * t[1] + N[i + 2] * t[2]) / sg;
        s += 1 / (1 + e * e);
      }
      return s / A.length;
    };
    prepare(turned);
    let t = [0, 0, 1];
    let top = -1;
    for (let i = 0; i < 300; i++) {
      const z = 1 - (i + 0.5) / 300;
      const r = Math.sqrt(1 - z * z);
      const c = [r * Math.cos(i * 2.39996), r * Math.sin(i * 2.39996), z];
      const s = rate(c, 2);
      if (s > top) {
        top = s;
        t = c;
      }
    }
    const axis = new Float64Array(9);
    for (const sg of [2, 1, 0.6]) {
      top = rate(t, sg);
      const step = [0.05, 0.05, 0.006, 0.006, 0.006];
      for (let it = 0; it < 24; it++) {
        let moved = false;
        for (let p = 0; p < 5; p++)
          for (const d of [1, -1]) {
            let c = t;
            if (p < 2) {
              // Two directions across the current one
              const o = Math.abs(t[0]) < 0.7 ? [1, 0, 0] : [0, 1, 0];
              let u = [t[1] * o[2] - t[2] * o[1], t[2] * o[0] - t[0] * o[2], t[0] * o[1] - t[1] * o[0]];
              if (p === 1) u = [t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]];
              const l = Math.hypot(...u);
              c = t.map((v, k) => v + (d * step[p] * u[k]) / l);
              const m = Math.hypot(...c);
              c = c.map((v) => v / m);
            } else {
              axis.set(turned);
              turn(axis, 0, p === 2 ? d * step[p] : 0, p === 3 ? d * step[p] : 0, p === 4 ? d * step[p] : 0);
              prepare(axis);
            }
            const s = rate(c, sg);
            if (s > top + 1e-7) {
              top = s;
              t = c;
              if (p >= 2) turned.set(axis);
              moved = true;
              break;
            }
            if (p >= 2) prepare(turned);
          }
        if (!moved) {
          for (let p = 0; p < 5; p++) step[p] *= 0.5;
          if (step[0] < 0.001) break;
        }
      }
    }
    const missed = A.map((_, i) => Math.abs(N[i * 4] * t[0] + N[i * 4 + 1] * t[1] + N[i * 4 + 2] * t[2]));
    const slips = A.map((_, i) => N[i * 4 + 3]).filter((_, i) => missed[i] < 2).sort((a, b) => a - b);
    return { t, turned, score: top, miss: missed, travel: slips[slips.length >> 1] ?? 0 };
  };

  /**
   * Turn between two pictures with no sensor to start from. Two pictures alone barely tell a turn from a
   * sideways step, so the farther apart they are the better; the classic eight-point fit, made robust by
   * trying many small sets of matches. Null when the matches don't settle it.
   */
  const twoViews = (pairs: number[][]): Float64Array | null => {
    const m = pairs.length;
    if (m < 30) return null;
    const A = pairs.map((p) => [(p[0] - cx) / F, (cy - p[1]) / F, -1]);
    const B = pairs.map((p) => [(p[2] - cx) / F, (cy - p[3]) / F, -1]);
    const fit = (use: number[]): number[] => {
      const M = new Array<number>(81).fill(0);
      const r = new Array<number>(9);
      for (const i of use) {
        for (let a = 0; a < 3; a++) for (let c = 0; c < 3; c++) r[a * 3 + c] = B[i][a] * A[i][c];
        for (let a = 0; a < 9; a++) for (let c = 0; c < 9; c++) M[a * 9 + c] += r[a] * r[c];
      }
      const { values, vectors } = eigen(M, 9);
      const k = values.indexOf(Math.min(...values));
      return vectors.map((v) => v[k]);
    };
    const miss = (E: number[], i: number): number => {
      const a = A[i];
      const b = B[i];
      const ea = [0, 1, 2].map((r) => E[r * 3] * a[0] + E[r * 3 + 1] * a[1] + E[r * 3 + 2] * a[2]);
      const eb = [0, 1, 2].map((c) => E[c] * b[0] + E[3 + c] * b[1] + E[6 + c] * b[2]);
      const e = b[0] * ea[0] + b[1] * ea[1] + b[2] * ea[2];
      return (Math.abs(e) / Math.sqrt(ea[0] ** 2 + ea[1] ** 2 + eb[0] ** 2 + eb[1] ** 2 + 1e-18)) * F;
    };
    let seed = 12345;
    const pick = () => ((seed = (seed * 16807) % 2147483647) % m);
    let best: number[] = [];
    for (let it = 0; it < 250; it++) {
      const set = new Set<number>();
      while (set.size < 8) set.add(pick());
      const E = fit([...set]);
      const ins: number[] = [];
      for (let i = 0; i < m; i++) if (miss(E, i) < 1.5) ins.push(i);
      if (ins.length > best.length) best = ins;
    }
    if (best.length < Math.max(25, m * 0.4)) return null;
    const E = fit(best);
    // E = [t]x R: split it, and keep the turn that puts the most points in front of both pictures
    const { values, vectors } = eigen([0, 1, 2].flatMap((a) => [0, 1, 2].map((c) => E[a] * E[c] + E[3 + a] * E[3 + c] + E[6 + a] * E[6 + c])), 3);
    const order = [0, 1, 2].sort((p, q) => values[q] - values[p]);
    const V = order.map((k) => vectors.map((v) => v[k]));
    const cross = (p: number[], q: number[]) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    V[2] = cross(V[0], V[1]);
    const U = [0, 1].map((k) => {
      const u = [0, 1, 2].map((r) => E[r * 3] * V[k][0] + E[r * 3 + 1] * V[k][1] + E[r * 3 + 2] * V[k][2]);
      const l = Math.hypot(...u);
      return u.map((x) => x / l);
    });
    U.push(cross(U[0], U[1]));
    let top = -1;
    let out: Float64Array | null = null;
    for (const sw of [1, -1]) {
      // R = U W V' with W a quarter turn either way
      const T = new Float64Array(9);
      for (let r = 0; r < 3; r++)
        for (let c = 0; c < 3; c++) T[r * 3 + c] = sw * (-U[0][r] * V[1][c] + U[1][r] * V[0][c]) + U[2][r] * V[2][c];
      for (const sg of [1, -1]) {
        const t = U[2].map((x) => x * sg);
        let front = 0;
        for (const i of best) {
          const ra = [0, 1, 2].map((r) => T[r * 3] * A[i][0] + T[r * 3 + 1] * A[i][1] + T[r * 3 + 2] * A[i][2]);
          const b = B[i];
          // la * ra + t = lb * b
          const aa = ra[0] ** 2 + ra[1] ** 2 + ra[2] ** 2;
          const ab = ra[0] * b[0] + ra[1] * b[1] + ra[2] * b[2];
          const bb = b[0] ** 2 + b[1] ** 2 + b[2] ** 2;
          const ta = t[0] * ra[0] + t[1] * ra[1] + t[2] * ra[2];
          const tb = t[0] * b[0] + t[1] * b[1] + t[2] * b[2];
          const d = aa * bb - ab * ab;
          if (d < 1e-12) continue;
          const la = (ab * tb - bb * ta) / d;
          const lb = (aa * tb - ab * ta) / d;
          if (la > 0 && lb > 0) front++;
        }
        if (front > top) {
          top = front;
          out = T;
        }
      }
    }
    return top > best.length * 0.6 ? out : null;
  };

  /** Turn from i to j guessed from a few details searched widely, starting from `from`. Leaves it in rel. */
  const guessTurn = (i: number, j: number, live: number[], from: Float64Array): boolean => {
    rel.set(from);
    const found: number[][] = [];
    const out = [0, 0];
    const every = Math.max(1, Math.floor(live.length / 70));
    for (let l = 0; l < live.length; l += every) {
      const o = tracks[live[l]].obs;
      const u = o[o.length - 2];
      const v = o[o.length - 1];
      const M = local(u, v);
      if (!M) continue;
      const gu = p0[0];
      const gv = p0[1];
      const peaks = coarse(i, j, u, v, gu, gv, M, 20);
      if (!peaks.length || peaks[0][0] < 0.75 || (peaks[1] && peaks[1][0] > peaks[0][0] - 0.03)) continue;
      if (refineAt(i, j, u, v, peaks[0][1], peaks[0][2], M, 2, out) > 0.82) found.push([u, v, out[0], out[1], out[0] - gu, out[1] - gv]);
    }
    // Most of them moved alike; the odd ones out were mistaken
    let best: number[][] = [];
    for (const f of found) {
      const g = found.filter((o) => Math.hypot(o[4] - f[4], o[5] - f[5]) < 14);
      if (g.length > best.length) best = g;
    }
    if (best.length < Math.max(8, found.length * 0.3)) return false;
    const T = new Float64Array(rel);
    for (let it = 0; it < 10; it++) {
      const H = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      const g = [0, 0, 0];
      for (const [u, v, a, b] of best) {
        let x = (u - cx) / F;
        let y = (cy - v) / F;
        let l = Math.hypot(x, y, 1);
        const p = [(T[0] * x + T[1] * y - T[2]) / l, (T[3] * x + T[4] * y - T[5]) / l, (T[6] * x + T[7] * y - T[8]) / l];
        x = (a - cx) / F;
        y = (cy - b) / F;
        l = Math.hypot(x, y, 1);
        const r = [x / l - p[0], y / l - p[1], -1 / l - p[2]];
        const e = (Math.hypot(...r) * F) / 3;
        const wt = 1 / (1 + e * e);
        // r = -[p]x w for a small turn w
        const K = [0, -p[2], p[1], p[2], 0, -p[0], -p[1], p[0], 0];
        for (let c = 0; c < 3; c++) {
          for (let d = 0; d < 3; d++) H[c * 3 + d] += wt * (K[c] * K[d] + K[3 + c] * K[3 + d] + K[6 + c] * K[6 + d]);
          g[c] -= wt * (K[c] * r[0] + K[3 + c] * r[1] + K[6 + c] * r[2]);
        }
      }
      const m = new THREE.Matrix3().set(H[0], H[1], H[2], H[3], H[4], H[5], H[6], H[7], H[8]);
      if (Math.abs(m.determinant()) < 1e-12) return false;
      const step = new THREE.Vector3(...g).applyMatrix3(m.invert());
      turn(T, 0, step.x, step.y, step.z);
      if (step.length() < 1e-5) break;
    }
    rel.set(T);
    return true;
  };
  /** The last turn read from the pictures: the phone tends to keep turning alike */
  const lastTurn = Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const setTurn = (i: number, j: number, T: Float64Array) => {
    for (let a = 0; a < 3; a++)
      for (let d = 0; d < 3; d++) G[j * 9 + a * 3 + d] = T[a * 3] * G[i * 9 + d] + T[a * 3 + 1] * G[i * 9 + 3 + d] + T[a * 3 + 2] * G[i * 9 + 6 + d];
    // Keep it a pure turn, however many are chained
    const r = [0, 1, 2].map((k) => new THREE.Vector3(G[j * 9 + k * 3], G[j * 9 + k * 3 + 1], G[j * 9 + k * 3 + 2]));
    r[0].normalize();
    r[1].addScaledVector(r[0], -r[1].dot(r[0])).normalize();
    r[2].crossVectors(r[0], r[1]);
    r.forEach((v, k) => v.toArray(G, j * 9 + k * 3));
  };
  let live: number[] = [];
  /** Median leftover motion after taking out the turn, per step */
  const shared: number[] = [0];
  if (!(await onStage('Following the phone'))) return null;
  for (let i = 0; i < n; i++) {
    const taken = new Uint8Array(COLS * Math.ceil(h / cell));
    // One detail per cell; where several drifted together the longest known one stays
    live.sort((a, b) => tracks[b].obs.length - tracks[a].obs.length);
    live = live.filter((k) => {
      const o = tracks[k].obs;
      const c = ((o[o.length - 1] / cell) | 0) * COLS + ((o[o.length - 2] / cell) | 0);
      return taken[c] ? false : (taken[c] = 1);
    });
    for (const [x, y] of corners(gray[i], w, h, cell, taken)) {
      live.push(tracks.length);
      tracks.push({ x: 0, y: 0, z: 0, ready: false, obs: [i, x, y] });
    }
    if (i === n - 1) break;
    const j = i + 1;
    let lost = false;
    if (blind) {
      lost = !guessTurn(i, j, live, lastTurn);
      setTurn(i, j, rel);
    }
    relative(i, j, G);
    // Every detail proposes where it may have gone; neighbours moved alike, so let them vote
    // Walking round something shifts it by about as much as the phone turned
    const swing = Math.acos(Math.max(-1, Math.min(1, (rel[0] + rel[4] + rel[8] - 1) / 2)));
    const reach = lost ? 22 : Math.max(9, Math.min(26, Math.ceil((swing * F) / 4) + 6));
    const cand: { k: number; u: number; v: number; M: number[]; gu: number; gv: number; peaks: [number, number, number][] }[] = [];
    for (const k of live) {
      const o = tracks[k].obs;
      const u = o[o.length - 2];
      const v = o[o.length - 1];
      const M = local(u, v);
      if (!M) continue;
      const gu = p0[0];
      const gv = p0[1];
      const peaks = coarse(i, j, u, v, gu, gv, M, reach);
      if (peaks.length) cand.push({ k, u, v, M, gu, gv, peaks });
    }
    const next: number[] = [];
    const out = [0, 0];
    const raw: { c: (typeof cand)[0]; u: number; v: number; s: number }[] = [];
    for (const c of cand) {
      let pick: [number, number, number] | null = null;
      let top = -1;
      for (const p of c.peaks) {
        const du = p[1] - c.gu;
        const dv = p[2] - c.gv;
        let votes = 0;
        let seen = 0;
        for (const o of cand) {
          const near = Math.hypot(o.u - c.u, o.v - c.v);
          if (o === c || near > 70) continue;
          const g = Math.exp(-near / 35);
          seen += g;
          let hit = 0;
          for (const q of o.peaks) hit = Math.max(hit, Math.exp(-(Math.hypot(q[1] - o.gu - du, q[2] - o.gv - dv) ** 2) / 50) * (q[0] >= o.peaks[0][0] - 0.02 ? 1 : 0.7));
          votes += g * hit;
        }
        const s = p[0] * 0.5 + (seen > 0.2 ? votes / seen : 0.3);
        if (s > top) {
          top = s;
          pick = p;
        }
      }
      if (!pick) continue;
      const s = refineAt(i, j, c.u, c.v, pick[1], pick[2], c.M, 3, out);
      if (s > 0.78) raw.push({ c, u: out[0], v: out[1], s });
    }
    // Wrong matches rarely fit the one movement the phone really made
    const why = raw.length >= 20 ? explain(raw.map((r) => [r.c.u, r.c.v, r.u, r.v]), rel) : null;
    // Without a sensor keep the turn that best explains how the picture slid: the fit above can't tell a
    // turn from a sideways step, and its mistakes would pile up from picture to picture
    if (blind) lastTurn.set(rel);
    // Fast turns smear and skew a phone picture (its rows are read one after another), which no single
    // movement explains to the pixel: then allow what most matches miss by
    const typical = why ? why.miss.slice().sort((x, y) => x - y)[why.miss.length >> 1] : 0;
    const allow = typical > 1 ? Math.min(4, 2.5 * typical) : 1.6;
    for (const [q, r] of raw.entries()) {
      if (why && why.miss[q] > allow) continue;
      tracks[r.c.k].obs.push(j, r.u, r.v);
      next.push(r.c.k);
    }
    shared.push(next.length);
    live = next;
    if (i % 10 === 9 && !(await onStage(`Following the phone, picture ${i + 1} of ${n}`))) return null;
  }
  
  let used = tracks.filter((t) => t.obs.length >= 9);

  // --- Solving -------------------------------------------------------------------------------------
  const seenBy: number[][] = Array.from({ length: n }, () => []);
  const index = () => {
    for (const s of seenBy) s.length = 0;
    used.forEach((t, k) => {
      for (let q = 0; q < t.obs.length; q += 3) seenBy[t.obs[q]].push(k);
    });
  };
  index();

  const toCam = (c: number, X: number, Y: number, Z: number, o: number[] | Float64Array) => {
    const a = X - C[c * 3];
    const b = Y - C[c * 3 + 1];
    const d = Z - C[c * 3 + 2];
    const r = c * 9;
    o[0] = R[r] * a + R[r + 1] * b + R[r + 2] * d;
    o[1] = R[r + 3] * a + R[r + 4] * b + R[r + 5] * d;
    o[2] = -(R[r + 6] * a + R[r + 7] * b + R[r + 8] * d);
  };
  const cam = [0, 0, 0];
  const miss = (t: Track, c: number, u: number, v: number): number => {
    toCam(c, t.x, t.y, t.z, cam);
    if (cam[2] < 0.02) return 1e3;
    return Math.hypot(cx + (F * cam[0]) / cam[2] - u, cy - (F * cam[1]) / cam[2] - v);
  };

  /** Where the lines of sight meet. False when they are too parallel to say, or miss each other */
  const triangulate = (t: Track, minAngle: number, limit: number): boolean => {
    let a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
    let m = 0;
    const D: number[] = [];
    for (let q = 0; q < t.obs.length; q += 3) {
      const c = t.obs[q];
      if (!placed[c]) continue;
      const x = (t.obs[q + 1] - cx) / F;
      const y = (cy - t.obs[q + 2]) / F;
      const r = c * 9;
      let dx = R[r] * x + R[r + 3] * y - R[r + 6];
      let dy = R[r + 1] * x + R[r + 4] * y - R[r + 7];
      let dz = R[r + 2] * x + R[r + 5] * y - R[r + 8];
      const l = Math.hypot(dx, dy, dz);
      dx /= l;
      dy /= l;
      dz /= l;
      D.push(dx, dy, dz);
      const [X, Y, Z] = [C[c * 3], C[c * 3 + 1], C[c * 3 + 2]];
      a00 += 1 - dx * dx; a01 -= dx * dy; a02 -= dx * dz; a11 += 1 - dy * dy; a12 -= dy * dz; a22 += 1 - dz * dz;
      const s = dx * X + dy * Y + dz * Z;
      b0 += X - dx * s; b1 += Y - dy * s; b2 += Z - dz * s;
      m++;
    }
    if (m < 2) return false;
    let low = 1;
    for (let i = 0; i < D.length; i += 3) low = Math.min(low, D[0] * D[i] + D[1] * D[i + 1] + D[2] * D[i + 2]);
    if (low > Math.cos(minAngle)) return false;
    const c00 = a11 * a22 - a12 * a12;
    const c01 = a02 * a12 - a01 * a22;
    const c02 = a01 * a12 - a02 * a11;
    const det = a00 * c00 + a01 * c01 + a02 * c02;
    if (Math.abs(det) < 1e-12) return false;
    t.x = (c00 * b0 + c01 * b1 + c02 * b2) / det;
    t.y = (c01 * b0 + (a00 * a22 - a02 * a02) * b1 + (a01 * a02 - a00 * a12) * b2) / det;
    t.z = (c02 * b0 + (a01 * a02 - a00 * a12) * b1 + (a00 * a11 - a01 * a01) * b2) / det;
    const e: number[] = [];
    for (let q = 0; q < t.obs.length; q += 3) if (placed[t.obs[q]]) e.push(miss(t, t.obs[q], t.obs[q + 1], t.obs[q + 2]));
    e.sort((a, b) => a - b);
    return e[(e.length * 0.7) | 0] < limit;
  };

  const scale: ([number, number] | null)[] = new Array(n).fill(null);
  const nearAt = (c: number, u: number, v: number) => bil(pictures[c].near!, w, Math.max(0, Math.min(w - 2, u)), Math.max(0, Math.min(h - 2, v)));
  /** How the AI's relative nearness in each picture maps to real distance, from points already solved */
  const fitScale = (c: number): void => {
    if (!pictures[c].near || !placed[c]) return;
    const d: number[] = [];
    const g: number[] = [];
    for (const k of seenBy[c]) {
      const t = used[k];
      if (!t.ready) continue;
      for (let q = 0; q < t.obs.length; q += 3)
        if (t.obs[q] === c) {
          toCam(c, t.x, t.y, t.z, cam);
          if (cam[2] > 0.05) {
            d.push(nearAt(c, t.obs[q + 1], t.obs[q + 2]));
            g.push(1 / cam[2]);
          }
        }
    }
    if (d.length < 14) return;
    let wt = d.map(() => 1);
    let a = 0;
    let b = 0;
    for (let it = 0; it < 12; it++) {
      let s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let i = 0; i < d.length; i++) {
        s += wt[i]; sx += wt[i] * d[i]; sy += wt[i] * g[i]; sxx += wt[i] * d[i] * d[i]; sxy += wt[i] * d[i] * g[i];
      }
      const den = s * sxx - sx * sx;
      if (den < 1e-9 * s * s) return;
      a = (s * sxy - sx * sy) / den;
      b = (sy - a * sx) / s;
      const e = d.map((v, i) => Math.abs(a * v + b - g[i]) / Math.max(1e-6, g[i]));
      const mid = e.slice().sort((p, q) => p - q)[e.length >> 1] + 1e-4;
      wt = e.map((v) => 1 / (1 + (v / (1.5 * mid)) ** 2));
    }
    if (a > 0) scale[c] = [a, b];
  };

  /** How much the AI's distances count. Vital while points are few, only a nudge once they are well solved */
  let lean = 0.5;
  /**
   * Cameras, points and lens solved together. `only` limits which cameras may move.
   * Points' share of the equations is eliminated first, so it stays quick with hundreds of cameras.
   */
  const bundle = (iterations: number, freeLens: boolean, sigma = 1.2, only: Set<number> | null = null, enough = 1e-3): number => {
    const ids: number[] = [];
    const slot = new Int32Array(n).fill(-1);
    let frozen = 0;
    for (let i = 0; i < n; i++)
      if (placed[i]) {
        if ((!only || only.has(i)) && (frozen > 0 || only)) {
          slot[i] = ids.length;
          ids.push(i);
        } else frozen++;
      }
    const m = ids.length;
    if (m === 0) return 0;
    const N = m * 6 + (freeLens ? 1 : 0);
    // The best-connected points carry the solution; the rest only cost time and are worked out again after
    const full = new Int32Array(n);
    const pts: Track[] = [];
    const rest: Track[] = [];
    for (const t of used.filter((t) => t.ready).sort((a, b) => Math.min(b.obs.length, 18) - Math.min(a.obs.length, 18))) {
      let moves = false;
      let wanted = false;
      for (let q = 0; q < t.obs.length; q += 3) {
        const c = t.obs[q];
        if (slot[c] < 0) continue;
        moves = true;
        if (full[c] < (enough < 1e-3 ? 160 : 70)) wanted = true;
      }
      if (!moves) continue;
      if (!wanted) {
        rest.push(t);
        continue;
      }
      pts.push(t);
      for (let q = 0; q < t.obs.length; q += 3) full[t.obs[q]]++;
    }
    let lambda = 1e-4;
    const J = new Float64Array(2 * 6);
    const cost = (): number => {
      let s = 0;
      for (const t of pts)
        for (let q = 0; q < t.obs.length; q += 3) {
          const c = t.obs[q];
          if (!placed[c]) continue;
          const e = miss(t, c, t.obs[q + 1], t.obs[q + 2]) / sigma;
          s += Math.log1p(Math.min(1e6, e * e));
          if (scale[c]) {
            const g = nearAt(c, t.obs[q + 1], t.obs[q + 2]) * scale[c]![0] + scale[c]![1];
            const d = (1 / Math.max(0.02, cam[2]) / Math.max(1e-3, g) - 1) / 0.1;
            s += lean * Math.log1p(d * d);
          }
        }
      return s + prior(null, null);
    };
    const prior = (A: Float64Array | null, b: Float64Array | null): number => {
      let s = 0;
      for (let k = 1; k < n; k++) {
        const i = k - 1;
        if (!placed[i] || !placed[k]) continue;
        // Turn between neighbours, as solved against as sensed
        relative(i, k, R);
        const P = rel.slice();
        relative(i, k, G);
        const e = [0, 0, 0];
        const E = [0, 0, 0, 0, 0, 0, 0, 0, 0];
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) E[r * 3 + c] = P[r * 3] * rel[c * 3] + P[r * 3 + 1] * rel[c * 3 + 1] + P[r * 3 + 2] * rel[c * 3 + 2];
        e[0] = (E[7] - E[5]) / 2;
        e[1] = (E[2] - E[6]) / 2;
        e[2] = (E[3] - E[1]) / 2;
        const sg = 0.03;
        const q = (e[0] ** 2 + e[1] ** 2 + e[2] ** 2) / (sg * sg);
        // Turns read from the pictures are no independent evidence: only a real sensor counts here
        if (blind) continue;
        s += 4 * Math.log1p(q);
        if (!A || !b) continue;
        const wt = 4 / (sg * sg * (1 + q));
        const [a, c] = [slot[i], slot[k]];
        for (let r = 0; r < 3; r++) {
          if (c >= 0) {
            A[(c * 6 + r) * N + c * 6 + r] += wt;
            b[c * 6 + r] -= wt * e[r];
          }
          if (a >= 0)
            for (let t = 0; t < 3; t++) {
              b[a * 6 + t] += wt * P[r * 3 + t] * e[r];
              if (c >= 0) {
                A[(c * 6 + r) * N + a * 6 + t] -= wt * P[r * 3 + t];
                A[(a * 6 + t) * N + c * 6 + r] -= wt * P[r * 3 + t];
              }
            }
          if (a >= 0) A[(a * 6 + r) * N + a * 6 + r] += wt;
        }
      }
      return s;
    };
    let now = cost();
    const A = new Float64Array(N * N);
    const b = new Float64Array(N);
    const L = freeLens ? N - 1 : -1;
    for (let it = 0; it < iterations; it++) {
      A.fill(0);
      b.fill(0);
      prior(A, b);
      const keep: { V: Float64Array; g: Float64Array; B: Float64Array; at: Int32Array }[] = [];
      for (const t of pts) {
        const V = new Float64Array(9);
        const g = new Float64Array(3);
        const at: number[] = [];
        const Bs: number[][] = [];
        const lens = [0, 0, 0];
        for (let q = 0; q < t.obs.length; q += 3) {
          const c = t.obs[q];
          if (!placed[c]) continue;
          toCam(c, t.x, t.y, t.z, cam);
          const z = cam[2];
          if (z < 0.02) continue;
          const k = F / z;
          const pu = k * cam[0];
          const pv = -k * cam[1];
          const eu = cx + pu - t.obs[q + 1];
          const ev = cy + pv - t.obs[q + 2];
          const wt = 1 / (sigma * sigma * (1 + (eu * eu + ev * ev) / (sigma * sigma)));
          const r = c * 9;
          // Against the point in camera axes, with the third axis pointing back at the viewer
          const j = [k, 0, pu / z, 0, -k, pv / z];
          const jx = [0, 0, 0, 0, 0, 0];
          for (let a = 0; a < 2; a++) for (let d = 0; d < 3; d++) jx[a * 3 + d] = j[a * 3] * R[r + d] + j[a * 3 + 1] * R[r + 3 + d] + j[a * 3 + 2] * R[r + 6 + d];
          const [x, y] = [cam[0], cam[1]];
          const Z = -z;
          for (let a = 0; a < 2; a++) {
            J[a * 6] = j[a * 3 + 1] * -Z + j[a * 3 + 2] * y;
            J[a * 6 + 1] = j[a * 3] * Z - j[a * 3 + 2] * x;
            J[a * 6 + 2] = j[a * 3] * -y + j[a * 3 + 1] * x;
            for (let d = 0; d < 3; d++) J[a * 6 + 3 + d] = -jx[a * 3 + d];
          }
          const rows: [number, number, number[]][] = [
            [eu, wt, [J[0], J[1], J[2], J[3], J[4], J[5], jx[0], jx[1], jx[2], pu]],
            [ev, wt, [J[6], J[7], J[8], J[9], J[10], J[11], jx[3], jx[4], jx[5], pv]],
          ];
          if (scale[c]) {
            const gd = Math.max(1e-3, nearAt(c, t.obs[q + 1], t.obs[q + 2]) * scale[c]![0] + scale[c]![1]);
            const e = (1 / z / gd - 1) / 0.1;
            const dz = 1 / (z * z * gd * 0.1); // along the third axis
            const f = [R[r + 6] * dz, R[r + 7] * dz, R[r + 8] * dz];
            rows.push([e, lean / (1 + e * e), [dz * y, -dz * x, 0, -f[0], -f[1], -f[2], f[0], f[1], f[2], 0]]);
          }
          const s = slot[c];
          const B = new Array<number>(18).fill(0);
          for (const [e, wr, jr] of rows) {
            for (let a = 0; a < 3; a++) {
              g[a] += wr * jr[6 + a] * e;
              for (let d = 0; d < 3; d++) V[a * 3 + d] += wr * jr[6 + a] * jr[6 + d];
              if (L >= 0) lens[a] += wr * jr[6 + a] * jr[9];
            }
            if (L >= 0) {
              A[L * N + L] += wr * jr[9] * jr[9];
              b[L] -= wr * jr[9] * e;
            }
            if (s < 0) continue;
            for (let a = 0; a < 6; a++) {
              b[s * 6 + a] -= wr * jr[a] * e;
              for (let d = a; d < 6; d++) A[(s * 6 + a) * N + s * 6 + d] += wr * jr[a] * jr[d];
              for (let d = 0; d < 3; d++) B[a * 3 + d] += wr * jr[a] * jr[6 + d];
              if (L >= 0) A[(s * 6 + a) * N + L] += wr * jr[a] * jr[9];
            }
          }
          if (s >= 0) {
            at.push(s);
            Bs.push(B);
          }
        }
        for (let a = 0; a < 3; a++) V[a * 4] = V[a * 4] * (1 + lambda) + 1e-9;
        const det = V[0] * (V[4] * V[8] - V[5] * V[7]) - V[1] * (V[3] * V[8] - V[5] * V[6]) + V[2] * (V[3] * V[7] - V[4] * V[6]);
        const I = new Float64Array(9);
        if (Math.abs(det) > 1e-30) {
          I[0] = (V[4] * V[8] - V[5] * V[7]) / det; I[1] = (V[2] * V[7] - V[1] * V[8]) / det; I[2] = (V[1] * V[5] - V[2] * V[4]) / det;
          I[3] = I[1]; I[4] = (V[0] * V[8] - V[2] * V[6]) / det; I[5] = (V[2] * V[3] - V[0] * V[5]) / det;
          I[6] = I[2]; I[7] = I[5]; I[8] = (V[0] * V[4] - V[1] * V[3]) / det;
        }
        const B = new Float64Array(at.length * 18 + 3);
        Bs.forEach((q, i) => B.set(q, i * 18));
        B.set(lens, at.length * 18);
        // Take the point out of the equations
        const Y = new Float64Array(18);
        for (let i = 0; i < at.length; i++) {
          for (let a = 0; a < 6; a++)
            for (let d = 0; d < 3; d++) Y[a * 3 + d] = B[i * 18 + a * 3] * I[d] + B[i * 18 + a * 3 + 1] * I[3 + d] + B[i * 18 + a * 3 + 2] * I[6 + d];
          const row = at[i] * 6;
          for (let a = 0; a < 6; a++) {
            b[row + a] += Y[a * 3] * g[0] + Y[a * 3 + 1] * g[1] + Y[a * 3 + 2] * g[2];
            if (L >= 0) A[(row + a) * N + L] -= Y[a * 3] * lens[0] + Y[a * 3 + 1] * lens[1] + Y[a * 3 + 2] * lens[2];
          }
          for (let k = 0; k < at.length; k++) {
            const col = at[k] * 6;
            if (col < row) continue;
            const o = k * 18;
            for (let a = 0; a < 6; a++) {
              const y0 = Y[a * 3], y1 = Y[a * 3 + 1], y2 = Y[a * 3 + 2];
              const base = (row + a) * N + col;
              for (let d = 0; d < 6; d++) A[base + d] -= y0 * B[o + d * 3] + y1 * B[o + d * 3 + 1] + y2 * B[o + d * 3 + 2];
            }
          }
        }
        if (L >= 0) {
          const y = [0, 1, 2].map((d) => lens[0] * I[d] + lens[1] * I[3 + d] + lens[2] * I[6 + d]);
          A[L * N + L] -= y[0] * lens[0] + y[1] * lens[1] + y[2] * lens[2];
          b[L] += y[0] * g[0] + y[1] * g[1] + y[2] * g[2];
        }
        keep.push({ V: I, g, B, at: Int32Array.from(at) });
      }
      if (L >= 0) A[L * N + L] += 1 / (0.04 * 0.04);
      const S = A.slice();
      for (let i = 0; i < N; i++) S[i * N + i] = S[i * N + i] * (1 + lambda) + 1e-7;
      // Cholesky on the upper triangle
      let fine = true;
      for (let i = 0; i < N && fine; i++) {
        for (let k = Math.max(0, i - N); k < i; k++) {
          const f = S[k * N + i];
          if (f === 0) continue;
          for (let j = i; j < N; j++) S[i * N + j] -= f * S[k * N + j];
        }
        const d = S[i * N + i];
        if (!(d > 1e-14)) {
          fine = false;
          break;
        }
        const q = 1 / Math.sqrt(d);
        for (let j = i; j < N; j++) S[i * N + j] *= q;
      }
      if (!fine) {
        lambda = Math.max(1e-6, lambda * 10);
        if (lambda > 1e4) break;
        continue;
      }
      const x = b.slice();
      for (let i = 0; i < N; i++) {
        x[i] /= S[i * N + i];
        for (let j = i + 1; j < N; j++) x[j] -= S[i * N + j] * x[i];
      }
      for (let i = N - 1; i >= 0; i--) {
        let s = x[i];
        for (let j = i + 1; j < N; j++) s -= S[i * N + j] * x[j];
        x[i] = s / S[i * N + i];
      }
      const was = { R: R.slice(), C: C.slice(), F, p: pts.map((t) => [t.x, t.y, t.z]) };
      pts.forEach((t, i) => {
        const { V, g, B, at } = keep[i];
        const r = [-g[0], -g[1], -g[2]];
        for (let k = 0; k < at.length; k++)
          for (let a = 0; a < 6; a++) for (let d = 0; d < 3; d++) r[d] -= B[k * 18 + a * 3 + d] * x[at[k] * 6 + a];
        if (L >= 0) for (let d = 0; d < 3; d++) r[d] -= B[at.length * 18 + d] * x[L];
        t.x += V[0] * r[0] + V[1] * r[1] + V[2] * r[2];
        t.y += V[3] * r[0] + V[4] * r[1] + V[5] * r[2];
        t.z += V[6] * r[0] + V[7] * r[1] + V[8] * r[2];
      });
      ids.forEach((c, s) => {
        turn(R, c, x[s * 6], x[s * 6 + 1], x[s * 6 + 2]);
        for (let d = 0; d < 3; d++) C[c * 3 + d] += x[s * 6 + 3 + d];
      });
      if (L >= 0) F *= Math.exp(Math.max(-0.1, Math.min(0.1, x[L])));
      // Without a sensor little pins the lens down (a narrower lens and a flatter scene look alike), so it
      // may only settle near the usual phone lens
      if (blind) F = Math.max(F0 / 1.08, Math.min(F0 * 1.08, F));
      const after = cost();
      if (after < now) {
        const gain = (now - after) / now;
        now = after;
        lambda = Math.max(1e-7, lambda * 0.2);
        if (gain < enough) break;
      } else {
        R.set(was.R);
        C.set(was.C);
        F = was.F;
        pts.forEach((t, i) => ([t.x, t.y, t.z] = was.p[i]));
        lambda = Math.max(1e-6, lambda * 8);
        if (lambda > 1e5) break;
      }
    }
    for (const t of rest) {
      const was = [t.x, t.y, t.z];
      if (!triangulate(t, 0.015, 8)) [t.x, t.y, t.z] = was;
    }
    return now;
  };

  /** Drops single sightings that don't fit, and points left with too few */
  const tidy = (limit: number) => {
    for (const t of used) {
      if (!t.ready) continue;
      const o: number[] = [];
      let ok = 0;
      for (let q = 0; q < t.obs.length; q += 3) {
        if (!placed[t.obs[q]]) {
          o.push(t.obs[q], t.obs[q + 1], t.obs[q + 2]);
          continue;
        }
        if (miss(t, t.obs[q], t.obs[q + 1], t.obs[q + 2]) > limit) continue;
        o.push(t.obs[q], t.obs[q + 1], t.obs[q + 2]);
        ok++;
      }
      t.obs = o;
      if (ok < 2) t.ready = false;
    }
    used = used.filter((t) => t.obs.length >= 6);
    index();
  };

  const grow = (minAngle: number, limit: number) => {
    for (const t of used) if (!t.ready && triangulate(t, minAngle, limit)) {
      let ok = true;
      for (let q = 0; q < t.obs.length && ok; q += 3)
        if (placed[t.obs[q]]) {
          toCam(t.obs[q], t.x, t.y, t.z, cam);
          if (cam[2] < 0.03) ok = false;
        }
      t.ready = ok;
    }
  };

  // First step: two pictures far enough apart, with the sensor's turn and an unknown direction of travel
  const common = (a: number, b: number): number[][] => {
    const o: number[][] = [];
    for (const k of seenBy[a]) {
      const t = used[k];
      let p: number[] | null = null;
      let q: number[] | null = null;
      for (let i = 0; i < t.obs.length; i += 3) {
        if (t.obs[i] === a) p = [t.obs[i + 1], t.obs[i + 2]];
        if (t.obs[i] === b) q = [t.obs[i + 1], t.obs[i + 2]];
      }
      if (p && q) o.push([p[0], p[1], q[0], q[1], k]);
    }
    return o;
  };
  const starts: { a: number; b: number; t: number[]; turned: Float64Array; score: number }[] = [];
  const tryStart = (a: number) => {
    let b = -1;
    let pairs: number[][] = [];
    for (let j = a + 1; j < Math.min(n, a + 12); j++) {
      const c = common(a, j);
      if (c.length < 60) break;
      relative(a, j, G);
      const leftover = c.map((p) => (turnTo(p[0], p[1], p0) ? Math.hypot(p0[0] - p[2], p0[1] - p[3]) : 0)).sort((x, y) => x - y);
      b = j;
      pairs = c;
      if (leftover[leftover.length >> 1] > 22) break;
    }
    if (b < 0) return;
    relative(a, b, G);
    if (blind) {
      const T = twoViews(pairs);
      if (!T) return;
      rel.set(T);
    }
    const { t: best, turned, score: top, travel } = explain(pairs, rel);
    // A far-off start, with little sideways motion, is worth less
    const score = top * Math.min(1, travel / 14) * Math.min(1, pairs.length / 120);
    starts.push({ a, b, t: best, turned, score });
  };
  for (let a = 0; a < n - 2; a += Math.max(1, Math.round(n / 24))) tryStart(a);
  starts.sort((p, q) => q.score - p.score);
  let most = 0;
  let kept: { R: Float64Array; C: Float64Array; F: number; placed: boolean[]; pts: [Track, number, number, number][]; obs: Map<Track, number[]> } | null = null;
  const original = used.map((t) => [t, t.obs.slice()] as const);
  const lens = F;
  for (let attempt = 0; attempt < Math.min(5, starts.length); attempt++) {
  const { a: A0, b: B0, t: T0, turned: TT } = starts[attempt];
  F = lens;
  scale.fill(null);
  used = original.map(([t, o]) => {
    t.obs = o.slice();
    return t;
  });
  index();
  for (const sign of [1, -1]) {
    placed.fill(false);
    R.set(G);
    C.fill(0);
    for (let a = 0; a < 3; a++)
      for (let d = 0; d < 3; d++) R[B0 * 9 + a * 3 + d] = TT[a * 3] * R[A0 * 9 + d] + TT[a * 3 + 1] * R[A0 * 9 + 3 + d] + TT[a * 3 + 2] * R[A0 * 9 + 6 + d];
    // T0 is in camera b's axes: the direction from b's point of view
    for (let d = 0; d < 3; d++) C[B0 * 3 + d] = sign * 0.15 * (R[B0 * 9 + d] * T0[0] + R[B0 * 9 + 3 + d] * T0[1] + R[B0 * 9 + 6 + d] * T0[2]);
    placed[A0] = placed[B0] = true;
    let front = 0;
    let back = 0;
    for (const t of used) {
      t.ready = false;
      if (!triangulate(t, 0.01, 6)) continue;
      toCam(A0, t.x, t.y, t.z, cam);
      if (cam[2] > 0.02) {
        front++;
        t.ready = true;
      } else back++;
    }
    if (front > back) break;
  }
  bundle(12, false);
  for (const t of used) t.ready = false;
  grow(0.006, 3);

  /** Points seen with too little sideways motion borrow their distance from the AI's depth picture */
  const borrow = (c: number) => {
    const s = scale[c];
    if (!s) return;
    for (const k of seenBy[c]) {
      const t = used[k];
      if (t.ready) continue;
      for (let q = 0; q < t.obs.length; q += 3)
        if (t.obs[q] === c) {
          const g = nearAt(c, t.obs[q + 1], t.obs[q + 2]) * s[0] + s[1];
          if (g < 0.02) break;
          const z = 1 / g;
          const x = ((t.obs[q + 1] - cx) / F) * z;
          const y = ((cy - t.obs[q + 2]) / F) * z;
          const r = c * 9;
          t.x = C[c * 3] + R[r] * x + R[r + 3] * y - R[r + 6] * z;
          t.y = C[c * 3 + 1] + R[r + 1] * x + R[r + 4] * y - R[r + 7] * z;
          t.z = C[c * 3 + 2] + R[r + 2] * x + R[r + 5] * y - R[r + 8] * z;
          t.ready = true;
          break;
        }
    }
  };

  /** Places one picture from the points it shares with those already placed */
  const place = (c: number, from: number): boolean => {
    // Turned as the sensor says, starting from where the neighbour was
    relative(from, c, G);
    for (let a = 0; a < 3; a++)
      for (let d = 0; d < 3; d++) R[c * 9 + a * 3 + d] = rel[a * 3] * R[from * 9 + d] + rel[a * 3 + 1] * R[from * 9 + 3 + d] + rel[a * 3 + 2] * R[from * 9 + 6 + d];
    for (let d = 0; d < 3; d++) C[c * 3 + d] = C[from * 3 + d];
    const pts: [Track, number, number][] = [];
    for (const k of seenBy[c]) {
      const t = used[k];
      if (t.ready) for (let q = 0; q < t.obs.length; q += 3) if (t.obs[q] === c) pts.push([t, t.obs[q + 1], t.obs[q + 2]]);
    }
    if (pts.length < 9) return false;
    // Position first, keeping the sensed turn, then everything
    for (const [free, sg, rounds] of [[false, 12, 10], [true, 5, 10], [true, 2, 10]] as [boolean, number, number][])
      for (let it = 0; it < rounds; it++) {
        const M = Array.from({ length: 6 }, () => new Float64Array(7));
        for (const [t, u, v] of pts) {
          toCam(c, t.x, t.y, t.z, cam);
          const z = Math.max(0.03, cam[2]);
          const k = F / z;
          const pu = k * cam[0];
          const pv = -k * cam[1];
          const eu = cx + pu - u;
          const ev = cy + pv - v;
          const wt = 1 / (1 + (eu * eu + ev * ev) / (sg * sg));
          const j = [[k, 0, pu / z], [0, -k, pv / z]];
          for (let a = 0; a < 2; a++) {
            const r = c * 9;
            const row = [j[a][1] * z + j[a][2] * cam[1], -j[a][0] * z - j[a][2] * cam[0], -j[a][0] * cam[1] + j[a][1] * cam[0], 0, 0, 0];
            for (let d = 0; d < 3; d++) row[3 + d] = -(j[a][0] * R[r + d] + j[a][1] * R[r + 3 + d] + j[a][2] * R[r + 6 + d]);
            const e = a ? ev : eu;
            for (let p = 0; p < 6; p++) {
              for (let q = 0; q < 6; q++) M[p][q] += wt * row[p] * row[q];
              M[p][6] -= wt * row[p] * e;
            }
          }
        }
        for (let p = 0; p < 6; p++) M[p][p] = M[p][p] * 1.0001 + (p < 3 ? (free || blind ? pts.length * 2 : 1e12) : 1e-6);
        for (let p = 0; p < 6; p++) {
          const d = M[p][p];
          for (let q = p; q < 7; q++) M[p][q] /= d;
          for (let r = 0; r < 6; r++) if (r !== p) {
            const f = M[r][p];
            if (f) for (let q = p; q < 7; q++) M[r][q] -= f * M[p][q];
          }
        }
        turn(R, c, M[0][6], M[1][6], M[2][6]);
        for (let d = 0; d < 3; d++) C[c * 3 + d] += M[3 + d][6];
        if (Math.hypot(...M.map((r) => r[6])) < 1e-6) break;
      }
    const e = pts.map(([t, u, v]) => miss(t, c, u, v));

    const good = e.filter((v) => v < 4).length;
    if (good < 8 || good < pts.length * (pts.length < 20 ? 0.6 : 0.4)) return false;
    // The solved turn must agree with what the phone felt
    relative(from, c, G);
    const P = rel.slice();
    relative(from, c, R);
    let tr = 0;
    for (let k = 0; k < 9; k++) tr += P[k] * rel[k];
    return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) < (blind ? 0.3 : 0.14);
  };

  let lo = A0;
  let hi = A0;
  for (let i = A0 + 1; i < B0; i++) if (place(i, i - 1 >= A0 && placed[i - 1] ? i - 1 : A0)) placed[i] = true;
  while (hi + 1 < n && placed[hi + 1]) hi++;
  hi = Math.max(hi, B0);
  grow(0.02, 2.5);
  bundle(10, false);
  let since = 0;
  let settled = 0;
  const gaps = { hi: 0, lo: 0 };
  while (lo > 0 || hi < n - 1) {
    let moved = false;
    for (const dir of [1, -1]) {
      const at = dir > 0 ? hi : lo;
      const c = at + dir;
      if (c < 0 || c >= n) continue;
      const key = dir > 0 ? 'hi' : 'lo';
      let from = at;
      while (from >= 0 && from < n && !placed[from]) from -= dir;
      for (let i = 0; i < 5; i++) {
        const p = from - dir * i;
        if (p < 0 || p >= n || !placed[p] || !pictures[p].near) continue;
        fitScale(p);
        borrow(p);
      }
      const ok = place(c, from);
      placed[c] = ok;
      if (dir > 0) hi = c;
      else lo = c;
      gaps[key] = ok ? 0 : gaps[key] + 1;
      if (gaps[key] > 5) {
        if (dir > 0) hi = n - 1;
        else lo = 0;
        continue;
      }
      moved = true;
      if (ok) {
        grow(0.012, 2);
        since++;
      }
    }
    if (since >= 6) {
      since = 0;
      const done = placed.filter(Boolean).length;
      if (done < 30 || done - settled > 36) {
        bundle(5, done > 24);
        settled = done;
      } else {
        // Between full solves only the newest pictures at both ends need to move
        const ends = new Set<number>();
        for (let i = lo; i < lo + 9; i++) if (lo > 0 && placed[i]) ends.add(i);
        for (let i = hi; i > hi - 9; i--) if (hi < n - 1 && placed[i]) ends.add(i);
        bundle(4, false, 1.2, ends);
      }
      for (let c = 0; c < n; c++) fitScale(c);
      tidy(8);
      grow(0.012, 2);
      if (!(await onStage(`Retracing your steps, ${done} of ${n}`))) return null;
    }
    if (!moved) break;
  }
  const reached = placed.filter(Boolean).length;

  if (reached > most) {
    most = reached;
    kept = { R: R.slice(), C: C.slice(), F, placed: placed.slice(), pts: used.filter((t) => t.ready).map((t) => [t, t.x, t.y, t.z]), obs: new Map(used.map((t) => [t, t.obs])) };
  }
  if (reached > n * 0.9) break;
  }
  if (!kept || most < Math.max(5, n * 0.3)) return null;
  // Carry on from the best start
  lean = 0.01;
  {
    const b = kept as NonNullable<typeof kept>;
    R.set(b.R);
    C.set(b.C);
    F = b.F;
    b.placed.forEach((p, i) => (placed[i] = p));
    used = [...b.obs.keys()];
    for (const t of used) {
      t.obs = b.obs.get(t)!;
      t.ready = false;
    }
    for (const [t, x, y, z] of b.pts) Object.assign(t, { x, y, z, ready: true });
    index();
  }
  for (let round = 0; round < 2; round++) {
    for (let c = 0; c < n; c++) fitScale(c);
    bundle(16, true, 1.2, null, 3e-4);
    tidy(round ? 3 : 5);
    grow(0.03, 2.5);
  }

  // --- Places seen again later ---------------------------------------------------------------------
  let revisits = 0;
  const bits = (c: number, axis: number) => new THREE.Vector3(R[c * 9 + axis * 3], R[c * 9 + axis * 3 + 1], R[c * 9 + axis * 3 + 2]);
  for (const [reach, least] of [[34, 0.74], [12, 0.78], [5, 0.8]] as [number, number][]) {
    if (!(await onStage('Recognising places seen twice'))) return null;
    const depth: number[] = [];
    for (let c = 0; c < n; c++) {
      const z: number[] = [];
      if (placed[c]) for (const k of seenBy[c]) if (used[k].ready) {
        toCam(c, used[k].x, used[k].y, used[k].z, cam);
        z.push(cam[2]);
      }
      z.sort((a, b) => a - b);
      depth.push(z.length ? z[z.length >> 1] : 1);
    }
    const added: [Track, number, number, number][] = [];
    for (let j = 0; j < n; j++) {
      if (!placed[j]) continue;
      const fj = bits(j, 2);
      const partners: { i: number; s: number }[] = [];
      for (let i = 0; i < n; i++) {
        if (!placed[i] || Math.abs(i - j) < 6) continue;
        const turnBy = bits(i, 2).angleTo(fj);
        const move = Math.hypot(C[i * 3] - C[j * 3], C[i * 3 + 1] - C[j * 3 + 1], C[i * 3 + 2] - C[j * 3 + 2]) / Math.min(depth[i], depth[j]);
        if (turnBy > 0.6 || move > 0.9) continue;
        partners.push({ i, s: turnBy + move * 0.6 + (Math.abs(i - j) < 12 ? 0.25 : 0) });
      }
      partners.sort((a, b) => a.s - b.s);
      const chosen: number[] = [];
      for (const p of partners) if (chosen.length < 4 && chosen.every((c) => Math.abs(c - p.i) > 2)) chosen.push(p.i);
      for (const i of chosen) {
        const have = new Set(seenBy[j]);
        const found: { t: Track; u: number; v: number; du: number; dv: number }[] = [];
        const list = seenBy[i].filter((k) => used[k].ready && !have.has(k)).sort((a, b) => used[b].obs.length - used[a].obs.length).slice(0, 110);
        const step = 1;
        // How the surface patch looks from the other place: flat and facing halfway between the two
        for (let l = 0; l < list.length; l += step) {
          const t = used[list[l]];
          let u = 0;
          let v = 0;
          for (let q = 0; q < t.obs.length; q += 3) if (t.obs[q] === i) {
            u = t.obs[q + 1];
            v = t.obs[q + 2];
          }
          toCam(i, t.x, t.y, t.z, cam);
          const zi = cam[2];
          toCam(j, t.x, t.y, t.z, cam);
          if (cam[2] < 0.05) continue;
          const gu = cx + (F * cam[0]) / cam[2];
          const gv = cy - (F * cam[1]) / cam[2];
          if (gu < 12 || gv < 12 || gu > w - 13 || gv > h - 13) continue;
          const nrm = bits(i, 2).add(fj).normalize();
          const M = [0, 0, 0, 0];
          for (let s = 0; s < 2; s++) {
            const ax = bits(i, s).multiplyScalar(s ? -1 : 1);
            // Slide along the line of sight back onto the patch
            const ray = new THREE.Vector3(t.x - C[i * 3], t.y - C[i * 3 + 1], t.z - C[i * 3 + 2]).normalize();
            ax.addScaledVector(ray, -ax.dot(nrm) / Math.min(-0.2, ray.dot(nrm)));
            const st = (6 * zi) / F;
            toCam(j, t.x + ax.x * st, t.y + ax.y * st, t.z + ax.z * st, cam);
            if (cam[2] < 0.05) continue;
            M[s] = (cx + (F * cam[0]) / cam[2] - gu) / 6;
            M[2 + s] = (cy - (F * cam[1]) / cam[2] - gv) / 6;
          }
          const det = M[0] * M[3] - M[1] * M[2];
          if (det < 0.3 || det > 3.3) continue;
          const out = [0, 0];
          let s = 0;
          if (reach > 14) {
            const peaks = coarse(i, j, u, v, gu, gv, M, Math.round(reach / 4));
            if (!peaks.length || (peaks[1] && peaks[1][0] > peaks[0][0] - 0.03)) continue;
            s = refineAt(i, j, u, v, peaks[0][1], peaks[0][2], M, 3, out);
          } else s = refineAt(i, j, u, v, gu, gv, M, reach, out);
          if (s > least) found.push({ t, u: out[0], v: out[1], du: out[0] - gu, dv: out[1] - gv });
        }
        if (found.length < 12) continue;
        // One shared slip explains a true revisit; anything else is chance or a repeating pattern
        let best: typeof found = [];
        for (const f of found) {
          const g = found.filter((o) => Math.hypot(o.du - f.du, o.dv - f.dv) < (reach > 14 ? 9 : 4));
          if (g.length > best.length) best = g;
        }
        if (best.length < Math.max(12, found.length * 0.45)) continue;
        for (const f of best) added.push([f.t, j, f.u, f.v]);
      }
    }
    const once = new Set<string>();
    const ids = new Map<Track, number>();
    used.forEach((t, k) => ids.set(t, k));
    for (const [t, j, u, v] of added) {
      const key = `${ids.get(t)},${j}`;
      if (once.has(key)) continue;
      once.add(key);
      t.obs.push(j, u, v);
    }
    revisits = once.size;
    index();
    if (added.length === 0) break;
    bundle(reach > 14 ? 20 : 12, true, reach > 14 ? 4 : 1.5, null, 3e-4);
    tidy(reach > 14 ? 8 : 3);
    for (let c = 0; c < n; c++) fitScale(c);
    grow(0.03, 2.5);
  }
  bundle(20, true, 0.8, null, 1e-4);
  tidy(2.5);
  for (let c = 0; c < n; c++) fitScale(c);

  const errs: number[] = [];
  let count = 0;
  for (const t of used) {
    if (!t.ready) continue;
    count++;
    for (let q = 0; q < t.obs.length; q += 3) if (placed[t.obs[q]]) errs.push(miss(t, t.obs[q], t.obs[q + 1], t.obs[q + 2]));
  }
  errs.sort((a, b) => a - b);
  const mat = new THREE.Matrix4();
  return {
    position: Array.from({ length: n }, (_, c) => new THREE.Vector3(C[c * 3], C[c * 3 + 1], C[c * 3 + 2])),
    quaternion: Array.from({ length: n }, (_, c) => {
      const r = R.subarray(c * 9, c * 9 + 9);
      mat.set(r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, 0, 0, 0, 1);
      return new THREE.Quaternion().setFromRotationMatrix(mat).normalize();
    }),
    placed,
    fovLongDeg: (2 * Math.atan((Math.max(w, h) - 1) / 2 / F) * 180) / Math.PI,
    medianPx: errs[errs.length >> 1] ?? 99,
    points: count,
    revisits,
    scale,
    seen: Array.from({ length: n }, (_, c) => {
      const o: number[] = [];
      if (placed[c])
        for (const k of seenBy[c]) {
          const t = used[k];
          if (!t.ready || t.obs.length < 9) continue;
          toCam(c, t.x, t.y, t.z, cam);
          if (cam[2] > 0.03) for (let q = 0; q < t.obs.length; q += 3) if (t.obs[q] === c) o.push(t.obs[q + 1], t.obs[q + 2], 1 / cam[2]);
        }
      return Float32Array.from(o);
    }),
  };
}

/** Turns camera c by a small rotation given in its own axes */
function turn(R: Float64Array, c: number, x: number, y: number, z: number): void {
  const a = Math.hypot(x, y, z);
  if (a < 1e-12) return;
  const s = Math.sin(a) / a;
  const k = (1 - Math.cos(a)) / (a * a);
  const m = [
    1 - k * (y * y + z * z), k * x * y - s * z, k * x * z + s * y,
    k * x * y + s * z, 1 - k * (x * x + z * z), k * y * z - s * x,
    k * x * z - s * y, k * y * z + s * x, 1 - k * (x * x + y * y),
  ];
  const r = c * 9;
  const o = R.slice(r, r + 9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) R[r + i * 3 + j] = m[i * 3] * o[j] + m[i * 3 + 1] * o[3 + j] + m[i * 3 + 2] * o[6 + j];
}

/** Eigenvalues and eigenvectors (as columns: vectors[row][k]) of a symmetric n x n matrix, by Jacobi turns */
function eigen(M: number[], n: number): { values: number[]; vectors: number[][] } {
  const a = M.slice();
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j): number => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const x = a[k * n + p];
          const y = a[k * n + q];
          a[k * n + p] = c * x - s * y;
          a[k * n + q] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = a[p * n + k];
          const y = a[q * n + k];
          a[p * n + k] = c * x - s * y;
          a[q * n + k] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = v[k][p];
          const y = v[k][q];
          v[k][p] = c * x - s * y;
          v[k][q] = s * x + c * y;
        }
      }
  }
  return { values: Array.from({ length: n }, (_, i) => a[i * n + i]), vectors: v };
}

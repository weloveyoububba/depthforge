/**
 * Details that can be found again in another picture of the same thing: spots that stand out from their surroundings,
 * at the size they stand out most, each with a short description of the pattern around it. Works however the thing has
 * been turned in the picture and at different distances, and up to about a third of a quarter turn round its other axes.
 * (The classic scale-space method, SIFT, whose patent has run out.)
 */

export interface PictureMarks {
  n: number;
  /** x, y in picture pixels */
  xy: Float32Array;
  /** Size of the spot in pixels, and its direction */
  size: Float32Array;
  angle: Float32Array;
  /** 128 numbers each, 0 to 255 */
  look: Uint8Array;
}

const SCALES = 3;
const SIGMA = 1.6;

function gaussian(sigma: number): Float32Array {
  const r = Math.max(1, Math.ceil(sigma * 3.5));
  const k = new Float32Array(r + 1);
  let s = 0;
  for (let i = 0; i <= r; i++) {
    k[i] = Math.exp(-(i * i) / (2 * sigma * sigma));
    s += i ? 2 * k[i] : k[i];
  }
  for (let i = 0; i <= r; i++) k[i] /= s;
  return k;
}

function blurred(src: Float32Array, w: number, h: number, sigma: number, tmp: Float32Array): Float32Array {
  const k = gaussian(sigma);
  const r = k.length - 1;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      let s = k[0] * src[o + x];
      if (x >= r && x < w - r) for (let i = 1; i <= r; i++) s += k[i] * (src[o + x - i] + src[o + x + i]);
      else for (let i = 1; i <= r; i++) s += k[i] * (src[o + Math.max(0, x - i)] + src[o + Math.min(w - 1, x + i)]);
      tmp[o + x] = s;
    }
  }
  // Down the columns, row by row, which is kinder to the memory
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) out[o + x] = k[0] * tmp[o + x];
    for (let i = 1; i <= r; i++) {
      const a = Math.max(0, y - i) * w;
      const b = Math.min(h - 1, y + i) * w;
      const f = k[i];
      for (let x = 0; x < w; x++) out[o + x] += f * (tmp[a + x] + tmp[b + x]);
    }
  }
  return out;
}

/**
 * @param mask where to look (non-zero), same size as the picture
 * @param most keep at most this many, the ones that stand out most
 * @param faint how little a spot may stand out, in brightness steps of 255
 */
export const findPictureMarks = (gray: ArrayLike<number>, w: number, h: number, mask: Uint8Array | null, most = 900, faint = 0.64): PictureMarks =>
  lookForMarks(gray, w, h, mask, faint)(() => true, most);

const NO_MARKS = (): PictureMarks => ({ n: 0, xy: new Float32Array(0), size: new Float32Array(0), angle: new Float32Array(0), look: new Uint8Array(0) });

/**
 * Finds the spots once, and gives back a way to describe just those wanted: finding is the slow part, and which of them
 * matter is often only known later.
 */
export function lookForMarks(gray: ArrayLike<number>, w: number, h: number, mask: Uint8Array | null, faint = 0.64): (want: (x: number, y: number) => boolean, most: number) => PictureMarks {
  // --- only the part that matters
  let x0 = 0, y0 = 0, x1 = w - 1, y1 = h - 1;
  if (mask) {
    x0 = w; y0 = h; x1 = -1; y1 = -1;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (mask[y * w + x]) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    if (x1 < 0) return NO_MARKS;
    x0 = Math.max(0, x0 - 14);
    y0 = Math.max(0, y0 - 14);
    x1 = Math.min(w - 1, x1 + 14);
    y1 = Math.min(h - 1, y1 + 14);
  }
  const cw = x1 - x0 + 1;
  const ch = y1 - y0 + 1;
  // Twice the size, so the finest print counts too
  let W = cw * 2;
  let H = ch * 2;
  let base: Float32Array = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(ch - 1.001, y / 2);
    const iy = sy | 0;
    const fy = sy - iy;
    const a = (y0 + iy) * w + x0;
    const b = a + (iy + 1 < ch ? w : 0);
    for (let x = 0; x < W; x++) {
      const sx = Math.min(cw - 1.001, x / 2);
      const ix = sx | 0;
      const fx = sx - ix;
      base[y * W + x] = (gray[a + ix] * (1 - fx) + gray[a + ix + 1] * fx) * (1 - fy) + (gray[b + ix] * (1 - fx) + gray[b + ix + 1] * fx) * fy;
    }
  }
  const step = 2 ** (1 / SCALES);
  let tmp = new Float32Array(W * H);
  base = blurred(base, W, H, Math.sqrt(SIGMA * SIGMA - 1), tmp);
  interface Spot { o: number; s: number; x: number; y: number; layer: number; strength: number }
  const spots: Spot[] = [];
  const levels: { g: Float32Array[]; w: number; h: number; unit: number }[] = [];
  let unit = 0.5; // picture pixels per pixel of this level
  for (let octave = 0; octave < 6 && Math.min(W, H) >= 24; octave++) {
    const g: Float32Array[] = [base];
    let have = SIGMA;
    for (let i = 1; i < SCALES + 3; i++) {
      const want = SIGMA * step ** i;
      g.push(blurred(g[i - 1], W, H, Math.sqrt(want * want - have * have), tmp));
      have = want;
    }
    const d = g.slice(1).map((b, i) => {
      const a = g[i];
      const o = new Float32Array(b.length);
      for (let q = 0; q < o.length; q++) o[q] = b[q] - a[q];
      return o;
    });
    const limit = faint * 0.8;
    for (let l = 1; l <= SCALES; l++) {
      const A = d[l - 1];
      const B = d[l];
      const C = d[l + 1];
      for (let y = 5; y < H - 5; y++)
        for (let x = 5; x < W - 5; x++) {
          const i = y * W + x;
          const v = B[i];
          if (v < limit && v > -limit) continue;
          let top = true;
          if (v > 0) {
            top = v > B[i - 1] && v > B[i + 1] && v > B[i - W] && v > B[i + W] && v > B[i - W - 1] && v > B[i - W + 1] && v > B[i + W - 1] && v > B[i + W + 1] &&
              v > A[i] && v > C[i] && v > A[i - 1] && v > A[i + 1] && v > A[i - W] && v > A[i + W] && v > C[i - 1] && v > C[i + 1] && v > C[i - W] && v > C[i + W] &&
              v > A[i - W - 1] && v > A[i - W + 1] && v > A[i + W - 1] && v > A[i + W + 1] && v > C[i - W - 1] && v > C[i - W + 1] && v > C[i + W - 1] && v > C[i + W + 1];
          } else {
            top = v < B[i - 1] && v < B[i + 1] && v < B[i - W] && v < B[i + W] && v < B[i - W - 1] && v < B[i - W + 1] && v < B[i + W - 1] && v < B[i + W + 1] &&
              v < A[i] && v < C[i] && v < A[i - 1] && v < A[i + 1] && v < A[i - W] && v < A[i + W] && v < C[i - 1] && v < C[i + 1] && v < C[i - W] && v < C[i + W] &&
              v < A[i - W - 1] && v < A[i - W + 1] && v < A[i + W - 1] && v < A[i + W + 1] && v < C[i - W - 1] && v < C[i - W + 1] && v < C[i + W - 1] && v < C[i + W + 1];
          }
          if (!top) continue;
          // Exact place and size, from the curve through its neighbours
          let X = x, Y = y, L = l;
          let dx = 0, dy = 0, ds = 0, peak = v;
          let ok = false;
          for (let it = 0; it < 5; it++) {
            const j = Y * W + X;
            const P = d[L - 1], Q = d[L], R = d[L + 1];
            const gx = (Q[j + 1] - Q[j - 1]) / 2;
            const gy = (Q[j + W] - Q[j - W]) / 2;
            const gs = (R[j] - P[j]) / 2;
            const c = Q[j];
            const xx = Q[j + 1] + Q[j - 1] - 2 * c;
            const yy = Q[j + W] + Q[j - W] - 2 * c;
            const ss = R[j] + P[j] - 2 * c;
            const xy = (Q[j + W + 1] - Q[j + W - 1] - Q[j - W + 1] + Q[j - W - 1]) / 4;
            const xs = (R[j + 1] - R[j - 1] - P[j + 1] + P[j - 1]) / 4;
            const ys = (R[j + W] - R[j - W] - P[j + W] + P[j - W]) / 4;
            const c0 = yy * ss - ys * ys;
            const c1 = xs * ys - xy * ss;
            const c2 = xy * ys - xs * yy;
            const det = xx * c0 + xy * c1 + xs * c2;
            if (Math.abs(det) < 1e-12) break;
            dx = -(c0 * gx + c1 * gy + c2 * gs) / det;
            dy = -(c1 * gx + (xx * ss - xs * xs) * gy + (xy * xs - xx * ys) * gs) / det;
            ds = -(c2 * gx + (xy * xs - xx * ys) * gy + (xx * yy - xy * xy) * gs) / det;
            if (Math.abs(dx) < 0.6 && Math.abs(dy) < 0.6 && Math.abs(ds) < 0.6) {
              peak = c + (gx * dx + gy * dy + gs * ds) / 2;
              // Along a line a spot can slide: no good for finding it again
              const tr = xx + yy;
              const dt = xx * yy - xy * xy;
              ok = Math.abs(peak) >= faint && dt > 0 && (tr * tr) / dt < 12.1;
              break;
            }
            X += dx > 0.6 ? 1 : dx < -0.6 ? -1 : 0;
            Y += dy > 0.6 ? 1 : dy < -0.6 ? -1 : 0;
            L += ds > 0.6 ? 1 : ds < -0.6 ? -1 : 0;
            if (L < 1 || L > SCALES || X < 5 || Y < 5 || X >= W - 5 || Y >= H - 5) break;
          }
          if (!ok) continue;
          const px = x0 + (X + dx) * unit;
          const py = y0 + (Y + dy) * unit;
          if (mask) {
            const mx = Math.max(0, Math.min(w - 1, Math.round(px)));
            const my = Math.max(0, Math.min(h - 1, Math.round(py)));
            if (!mask[my * w + mx]) continue;
          }
          spots.push({ o: octave, s: L + ds, x: X + dx, y: Y + dy, layer: Math.max(0, Math.min(SCALES + 2, Math.round(L + ds))), strength: Math.abs(peak) });
        }
    }
    levels.push({ g, w: W, h: H, unit });
    // Half the size for the next round
    const from = g[SCALES];
    const w2 = W >> 1;
    const h2 = H >> 1;
    const next = new Float32Array(w2 * h2);
    for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) next[y * w2 + x] = from[y * 2 * W + x * 2];
    base = next;
    W = w2;
    H = h2;
    unit *= 2;
    tmp = new Float32Array(W * H);
  }
  // --- the strongest, but not all from one corner
  spots.sort((a, b) => b.strength - a.strength);
  return (want, most) => {
  const chosen: Spot[] = [];
  for (const p of spots) {
    if (chosen.length >= most) break;
    if (want(x0 + p.x * levels[p.o].unit, y0 + p.y * levels[p.o].unit)) chosen.push(p);
  }

  const xy: number[] = [];
  const size: number[] = [];
  const angle: number[] = [];
  const looks: Uint8Array[] = [];
  const hist = new Float64Array(36);
  const smooth = new Float64Array(36);
  for (const p of chosen) {
    const { g, w: lw, h: lh, unit: u } = levels[p.o];
    const G = g[p.layer];
    const sigma = SIGMA * step ** p.s;
    // --- which way the pattern points
    const ws = 1.5 * sigma;
    const R = Math.round(3 * ws);
    const cx = Math.round(p.x);
    const cy = Math.round(p.y);
    hist.fill(0);
    for (let y = Math.max(1, cy - R); y <= Math.min(lh - 2, cy + R); y++)
      for (let x = Math.max(1, cx - R); x <= Math.min(lw - 2, cx + R); x++) {
        const dx = x - p.x;
        const dy = y - p.y;
        const r2 = dx * dx + dy * dy;
        if (r2 > R * R) continue;
        const i = y * lw + x;
        const gx = G[i + 1] - G[i - 1];
        const gy = G[i + lw] - G[i - lw];
        const m = Math.sqrt(gx * gx + gy * gy) * Math.exp(-r2 / (2 * ws * ws));
        let b = (Math.atan2(gy, gx) / (2 * Math.PI)) * 36;
        if (b < 0) b += 36;
        const b0 = Math.floor(b);
        const f = b - b0;
        hist[b0 % 36] += m * (1 - f);
        hist[(b0 + 1) % 36] += m * f;
      }
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < 36; i++) smooth[i] = (hist[(i + 35) % 36] + hist[i] + hist[(i + 1) % 36]) / 3;
      hist.set(smooth);
    }
    let peak = 0;
    for (let i = 0; i < 36; i++) if (hist[i] > peak) peak = hist[i];
    if (!(peak > 0)) continue;
    let ways = 0;
    for (let i = 0; i < 36 && ways < 2; i++) {
      const v = hist[i];
      const a = hist[(i + 35) % 36];
      const b = hist[(i + 1) % 36];
      if (v < 0.8 * peak || v <= a || v < b) continue;
      ways++;
      const th = ((i + (0.5 * (a - b)) / Math.min(-1e-12, a - 2 * v + b)) / 36) * 2 * Math.PI;
      const look = describe(G, lw, lh, p.x, p.y, sigma, th);
      if (!look) continue;
      xy.push(x0 + p.x * u, y0 + p.y * u);
      size.push(sigma * u);
      angle.push(th);
      looks.push(look);
    }
  }
  const n = looks.length;
  const look = new Uint8Array(n * 128);
  looks.forEach((l, i) => look.set(l, i * 128));
  return { n, xy: Float32Array.from(xy), size: Float32Array.from(size), angle: Float32Array.from(angle), look };
  };
}

const cells = new Float64Array(6 * 6 * 8);

function describe(G: Float32Array, w: number, h: number, x: number, y: number, sigma: number, th: number): Uint8Array | null {
  const bin = 3 * sigma;
  const R = Math.min(60, Math.round(bin * Math.SQRT2 * 2.5));
  const c = Math.cos(th) / bin;
  const s = Math.sin(th) / bin;
  cells.fill(0);
  const cx = Math.round(x);
  const cy = Math.round(y);
  const TAU = 2 * Math.PI;
  for (let py = Math.max(1, cy - R); py <= Math.min(h - 2, cy + R); py++)
    for (let px = Math.max(1, cx - R); px <= Math.min(w - 2, cx + R); px++) {
      const dx = px - x;
      const dy = py - y;
      const a = c * dx + s * dy; // in cells, along and across the direction
      const b = -s * dx + c * dy;
      const fa = a + 2.5; // 0.5 .. 4.5 are the cells, with a rim to share into
      const fb = b + 2.5;
      if (fa <= 0 || fb <= 0 || fa >= 5 || fb >= 5) continue;
      const i = py * w + px;
      const gx = G[i + 1] - G[i - 1];
      const gy = G[i + w] - G[i - w];
      const m = Math.sqrt(gx * gx + gy * gy) * Math.exp(-(a * a + b * b) / 8);
      let o = ((Math.atan2(gy, gx) - th) / TAU) * 8;
      o -= Math.floor(o / 8) * 8;
      const a0 = fa | 0;
      const b0 = fb | 0;
      const o0 = o | 0;
      const da = fa - a0;
      const db = fb - b0;
      const dO = o - o0;
      const o1 = (o0 + 1) & 7;
      const oo = o0 & 7;
      const at = (b0 * 6 + a0) * 8;
      const m00 = m * (1 - da) * (1 - db);
      const m10 = m * da * (1 - db);
      const m01 = m * (1 - da) * db;
      const m11 = m * da * db;
      cells[at + oo] += m00 * (1 - dO);
      cells[at + o1] += m00 * dO;
      cells[at + 8 + oo] += m10 * (1 - dO);
      cells[at + 8 + o1] += m10 * dO;
      cells[at + 48 + oo] += m01 * (1 - dO);
      cells[at + 48 + o1] += m01 * dO;
      cells[at + 56 + oo] += m11 * (1 - dO);
      cells[at + 56 + o1] += m11 * dO;
    }
  const v = new Float64Array(128);
  let sum = 0;
  for (let b = 0; b < 4; b++)
    for (let a = 0; a < 4; a++)
      for (let o = 0; o < 8; o++) {
        const q = cells[((b + 1) * 6 + a + 1) * 8 + o];
        v[(b * 4 + a) * 8 + o] = q;
        sum += q * q;
      }
  if (!(sum > 0)) return null;
  // No single strong edge may rule the description
  const top = 0.2 * Math.sqrt(sum);
  sum = 0;
  for (let i = 0; i < 128; i++) sum += v[i] = Math.min(top, v[i]);
  const out = new Uint8Array(128);
  // Square roots of shares: comparing these compares the patterns' make-up, which is steadier than comparing strengths
  for (let i = 0; i < 128; i++) out[i] = Math.min(255, Math.round(Math.sqrt(v[i] / sum) * 512));
  return out;
}

/**
 * Pairs of marks that look alike in both pictures and like nothing else there. `near` limits how far a mark can have
 * moved, in pixels, when the pictures are known to be close in time. Returns index pairs a, b, a, b...
 */
export function matchPictureMarks(A: PictureMarks, B: PictureMarks, near = Infinity, ratio = 0.8): Int32Array {
  const n = A.n;
  const m = B.n;
  if (!n || !m) return new Int32Array(0);
  const best = new Int32Array(n).fill(-1);
  const b1 = new Int32Array(n);
  const b2 = new Int32Array(n);
  const back = new Int32Array(m).fill(-1);
  const c1 = new Int32Array(m);
  const a = A.look;
  const b = B.look;
  const r2 = near * near;
  for (let i = 0; i < n; i++) {
    const o = i * 128;
    const x = A.xy[i * 2];
    const y = A.xy[i * 2 + 1];
    let t1 = 0;
    let t2 = 0;
    let at = -1;
    for (let j = 0; j < m; j++) {
      const dx = B.xy[j * 2] - x;
      const dy = B.xy[j * 2 + 1] - y;
      if (dx * dx + dy * dy > r2) continue;
      const p = j * 128;
      let s = 0;
      for (let k = 0; k < 128; k += 8)
        s += a[o + k] * b[p + k] + a[o + k + 1] * b[p + k + 1] + a[o + k + 2] * b[p + k + 2] + a[o + k + 3] * b[p + k + 3] +
          a[o + k + 4] * b[p + k + 4] + a[o + k + 5] * b[p + k + 5] + a[o + k + 6] * b[p + k + 6] + a[o + k + 7] * b[p + k + 7];
      if (s > t1) {
        // A second description of the very same spot is no rival
        if (at < 0 || Math.abs(B.xy[at * 2] - B.xy[j * 2]) > 2 || Math.abs(B.xy[at * 2 + 1] - B.xy[j * 2 + 1]) > 2) t2 = t1;
        t1 = s;
        at = j;
      } else if (s > t2 && (Math.abs(B.xy[at * 2] - B.xy[j * 2]) > 2 || Math.abs(B.xy[at * 2 + 1] - B.xy[j * 2 + 1]) > 2)) t2 = s;
      if (s > c1[j]) {
        c1[j] = s;
        back[j] = i;
      }
    }
    best[i] = at;
    b1[i] = t1;
    b2[i] = t2;
  }
  const out: number[] = [];
  const unit = 512 * 512;
  for (let i = 0; i < n; i++) {
    const j = best[i];
    if (j < 0 || back[j] !== i) continue;
    const d1 = Math.acos(Math.min(1, b1[i] / unit));
    const d2 = Math.acos(Math.min(1, b2[i] / unit));
    if (d1 < 0.7 && d1 < ratio * d2) out.push(i, j);
  }
  return Int32Array.from(out);
}

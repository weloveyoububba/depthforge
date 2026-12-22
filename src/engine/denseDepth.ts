/**
 * Measures distance from the pictures themselves.
 *
 * The AI's depth picture has fine shape but is only a guess: lumpy, and off by up to a fifth in places.
 * Once it is known exactly where each picture was taken, distance can be measured: slide the AI's surface
 * a little nearer and farther, and see where the neighbouring pictures line up best. Plain areas, which
 * look the same everywhere, take over the correction of the textured areas around them.
 */

export interface PosedPicture {
  gray: Float32Array;
  /** World to camera, row by row */
  rot: Float64Array;
  pos: [number, number, number];
  /** Focal length in pixels */
  f: number;
  /** Taken from close by */
  detail?: boolean;
  /** An item that was turned by hand */
  turned?: boolean;
  /** Something big and most likely shiny, like a car */
  big?: boolean;
}

// How little contrast already counts as something to measure with, and how strongly neighbours are held together.
// The keen setting brings out raised print from close by. From farther off it follows picture noise: it ate dark corners
const STEADY = { faint: 25, hold: 1, least: 8, passes: 4 };
const KEEN = { faint: 2, hold: 0.4, least: 1, passes: 2 };

// Paint and windows of a car show the sky and the trees, and matching those puts dents into it. So only strong edges count
const SHINY = { faint: 1500, hold: 2, least: 8, passes: 4 };

const LABELS = 21;
const MID = (LABELS - 1) / 2;

function boxed(src: Float32Array, w: number, h: number, r: number, out: Float32Array, tmp: Float32Array): void {
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let s = 0;
    for (let x = -r; x <= r; x++) s += src[o + (x < 0 ? 0 : x)];
    for (let x = 0; x < w; x++) {
      tmp[o + x] = s;
      s += src[o + (x + r + 1 < w ? x + r + 1 : w - 1)] - src[o + (x - r > 0 ? x - r : 0)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let y = -r; y <= r; y++) s += tmp[(y < 0 ? 0 : y) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s;
      s += tmp[(y + r + 1 < h ? y + r + 1 : h - 1) * w + x] - tmp[(y - r > 0 ? y - r : 0) * w + x];
    }
  }
}

/**
 * Corrects one picture's inverse distances in place, using the others.
 */
export function measureDepth(
  own: PosedPicture,
  w: number,
  h: number,
  inverse: Float32Array,
  /** Same size as this one */
  others: PosedPicture[],
  /** How far each try moves, in pixels, and how many pixels are skipped in between */
  reach = 1,
  STRIDE = 2
): Float32Array | null {
  const some: number[] = [];
  for (let i = 0; i < inverse.length; i += 37) some.push(inverse[i]);
  some.sort((a, b) => a - b);
  const z0 = 1 / Math.max(1e-3, some[some.length >> 1]);
  const R = own.rot;
  const { faint, hold, least, passes } = own.detail ? KEEN : own.big ? SHINY : STEADY;
  const ocx = (w - 1) / 2;
  const ocy = (h - 1) / 2;
  const ow = w;
  const oh = h;

  // Helpers: a step to the side of about a seventh of the distance, some on either side
  const pool = others
    .map((o) => {
      const d = [0, 1, 2].map((k) => o.pos[k] - own.pos[k]);
      const b = Math.hypot(...d) / z0;
      const look = R[6] * o.rot[6] + R[7] * o.rot[7] + R[8] * o.rot[8];
      const side = (d[0] * R[0] + d[1] * R[1] + d[2] * R[2]) / Math.max(1e-9, b * z0);
      const up = (d[0] * R[3] + d[1] * R[4] + d[2] * R[5]) / Math.max(1e-9, b * z0);
      return { o, b, look, side, up, s: Math.abs(Math.log(b / 0.15)) + Math.acos(Math.min(1, look)) * 0.7 };
    })
    .filter((p) => p.b > 0.05 && p.b < 0.4 && p.look > 0.86)
    .sort((a, b) => a.s - b.s);
  const helpers: typeof pool = [];
  for (const p of pool) {
    if (helpers.length >= 6) break;
    // No more than three from the same side
    if (helpers.filter((q) => q.side * p.side + q.up * p.up > 0.5).length >= 3) continue;
    helpers.push(p);
  }
  if (helpers.length < 2) return null;
  const typical = helpers.map((p) => p.b * z0).sort((a, b) => a - b)[helpers.length >> 1];
  const step = reach / (own.f * typical);

  const W = Math.floor(w / STRIDE);
  const H = Math.floor(h / STRIDE);
  const N = W * H;
  const A = new Float32Array(N);
  const D = new Float32Array(N);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      A[y * W + x] = own.gray[y * STRIDE * w + x * STRIDE];
      D[y * W + x] = inverse[y * STRIDE * w + x * STRIDE];
    }
  const r = 2;
  const n = (2 * r + 1) ** 2;
  const tmp = new Float32Array(N);
  const sA = new Float32Array(N);
  const sAA = new Float32Array(N);
  const prod = new Float32Array(N);
  boxed(A, W, H, r, sA, tmp);
  for (let i = 0; i < N; i++) prod[i] = A[i] * A[i];
  boxed(prod, W, H, r, sAA, tmp);
  const firm = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const v = Math.max(0, sAA[i] - (sA[i] * sA[i]) / n) / n;
    firm[i] = v / (v + faint);
    sAA[i] = v * n;
  }

  // Just behind the edge of something nearer, as inside a cup along its rim, only that edge is seen to line up, and it would
  // pull what lies behind it forward: a cup would get a lid
  if (own.turned) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    let most = 0;
    for (let b = -r - 1; b <= r + 1; b++) for (let a = -r - 1; a <= r + 1; a++) {
      const X = x + a;
      const Y = y + b;
      if (X >= 0 && Y >= 0 && X < W && Y < H && D[Y * W + X] > most) most = D[Y * W + X];
    }
    if (most > D[i] * 1.04) firm[i] = 0;
  }

  const B = new Float32Array(N);
  const sB = new Float32Array(N);
  const sBB = new Float32Array(N);
  const sAB = new Float32Array(N);
  const m = helpers.length;
  const all = new Float32Array(N * m);
  const cost = new Float32Array(N * LABELS);
  const maps = helpers.map(({ o }) => {
    const M = new Float64Array(9);
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) M[a * 3 + b] = o.rot[a * 3] * R[b * 3] + o.rot[a * 3 + 1] * R[b * 3 + 1] + o.rot[a * 3 + 2] * R[b * 3 + 2];
    const t = [0, 1, 2].map((a) => [0, 1, 2].reduce((s, k) => s + o.rot[a * 3 + k] * (own.pos[k] - o.pos[k]), 0));
    return { M, t, g: o.gray, f: o.f };
  });
  const list = new Float32Array(m);
  for (let l = 0; l < LABELS; l++) {
    const shift = (l - MID) * step;
    for (let q = 0; q < m; q++) {
      const { M, t, g, f } = maps[q];
      for (let y = 0; y < H; y++) {
        const ry = (ocy - y * STRIDE) / own.f;
        const a0 = M[1] * ry - M[2];
        const a1 = M[4] * ry - M[5];
        const a2 = M[7] * ry - M[8];
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const rx = (x * STRIDE - ocx) / own.f;
          const k = D[i] + shift;
          const Z = -(M[6] * rx + a2 + t[2] * k);
          let v = -1;
          if (Z > 0.05 && k > 0) {
            const u = ocx + (f * (M[0] * rx + a0 + t[0] * k)) / Z;
            const s = ocy - (f * (M[3] * rx + a1 + t[1] * k)) / Z;
            if (u >= 1 && s >= 1 && u < ow - 2 && s < oh - 2) {
              const x0 = u | 0;
              const y0 = s | 0;
              const fx = u - x0;
              const fy = s - y0;
              const p = y0 * ow + x0;
              v = (g[p] * (1 - fx) + g[p + 1] * fx) * (1 - fy) + (g[p + ow] * (1 - fx) + g[p + ow + 1] * fx) * fy;
            }
          }
          B[i] = v;
        }
      }
      boxed(B, W, H, r, sB, tmp);
      for (let i = 0; i < N; i++) prod[i] = B[i] * B[i];
      boxed(prod, W, H, r, sBB, tmp);
      for (let i = 0; i < N; i++) prod[i] = A[i] * B[i];
      boxed(prod, W, H, r, sAB, tmp);
      for (let i = 0; i < N; i++) {
        if (B[i] < 0) {
          all[i * m + q] = 9;
          continue;
        }
        const vb = sBB[i] - (sB[i] * sB[i]) / n;
        const c = (sAB[i] - (sA[i] * sB[i]) / n) / Math.sqrt((sAA[i] + least) * (Math.max(0, vb) + least));
        all[i * m + q] = 1 - c;
      }
    }
    // Something may hide a spot from some helpers, so only the better half of them counts
    for (let i = 0; i < N; i++) {
      let have = 0;
      for (let q = 0; q < m; q++) {
        const v = all[i * m + q];
        if (v > 5) continue;
        let p = have++;
        while (p > 0 && list[p - 1] > v) {
          list[p] = list[p - 1];
          p--;
        }
        list[p] = v;
      }
      const use = (have + 1) >> 1;
      let s = 0;
      for (let p = 0; p < use; p++) s += list[p];
      const c = use > 0 ? Math.min(1, s / use) : 0.5;
      cost[i * LABELS + l] = have >= 2 ? c * firm[i] + 0.012 * Math.abs(l - MID) * 0.1 : 0.0012 * Math.abs(l - MID);
    }
  }

  // Neighbours should need about the same correction, except across the edge of something
  const total = new Float32Array(N * LABELS);
  const was = new Float32Array(LABELS);
  const line = new Float32Array(LABELS);
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) {
    const path = new Float32Array(N * LABELS);
    const ys = dy >= 0 ? 0 : H - 1;
    const xs = dx >= 0 ? 0 : W - 1;
    for (let b = 0, y = ys; b < H; b++, y += dy >= 0 ? 1 : -1)
      for (let a = 0, x = xs; a < W; a++, x += dx >= 0 ? 1 : -1) {
        const i = y * W + x;
        const px = x - dx;
        const py = y - dy;
        const at = i * LABELS;
        if (px < 0 || py < 0 || px >= W || py >= H) {
          for (let l = 0; l < LABELS; l++) path[at + l] = cost[at + l];
          continue;
        }
        const j = py * W + px;
        let low = Infinity;
        for (let l = 0; l < LABELS; l++) {
          was[l] = path[j * LABELS + l];
          if (was[l] < low) low = was[l];
        }
        const jump = Math.abs(D[i] - D[j]) / Math.max(1e-4, D[i]);
        const ease = 1 / (1 + (jump / 0.02) ** 2);
        const P1 = hold * (0.015 + 0.05 * ease);
        const P2 = hold * (0.05 + 0.4 * ease);
        for (let l = 0; l < LABELS; l++) {
          let v = was[l];
          if (l > 0 && was[l - 1] + P1 < v) v = was[l - 1] + P1;
          if (l < LABELS - 1 && was[l + 1] + P1 < v) v = was[l + 1] + P1;
          if (low + P2 < v) v = low + P2;
          line[l] = cost[at + l] + v - low;
        }
        for (let l = 0; l < LABELS; l++) path[at + l] = line[l];
      }
    for (let i = 0; i < total.length; i++) total[i] += path[i];
  }
  let fix: Float32Array = new Float32Array(N);
  const trust = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const at = i * LABELS;
    let best = 0;
    for (let l = 1; l < LABELS; l++) if (total[at + l] < total[at + best]) best = l;
    let sub = 0;
    if (best > 0 && best < LABELS - 1) {
      const a = total[at + best - 1];
      const b = total[at + best];
      const c = total[at + best + 1];
      const den = a - 2 * b + c;
      if (den > 1e-6) sub = Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / den));
    }
    fix[i] = best + sub - MID;
    const c = cost[at + best];
    trust[i] = firm[i] > 0.05 ? (firm[i] * Math.max(0.02, 1 - (c / firm[i]) * 2) + 0.01) * (best > 0 && best < LABELS - 1 ? 1 : 0.1) : 0.01;
  }
  for (let pass = 0; pass < passes; pass++) {
    const out = new Float32Array(N);
    const g = pass < 2 ? 1 : 2;
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let s = 0;
        let ws = 0;
        for (let b = -2; b <= 2; b++)
          for (let a = -2; a <= 2; a++) {
            const X = x + a * g;
            const Y = y + b * g;
            if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
            const j = Y * W + X;
            const e = (D[j] - D[i]) / (0.025 * D[i]);
            const k = trust[j] / (1 + e * e);
            s += k * fix[j];
            ws += k;
          }
        out[i] = s / ws;
      }
    fix = out;
  }
  const result = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = Math.min(H - 1.001, y / STRIDE);
    const y0 = fy | 0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const fx = Math.min(W - 1.001, x / STRIDE);
      const x0 = fx | 0;
      let s = 0;
      let ws = 0;
      for (let b = 0; b < 2; b++)
        for (let a = 0; a < 2; a++) {
          const j = (y0 + b) * W + x0 + a;
          const e = (D[j] - inverse[i]) / (0.02 * Math.max(1e-4, inverse[i]));
          const k = ((a ? fx - x0 : 1 - fx + x0) * (b ? fy - y0 : 1 - fy + y0) + 0.001) / (1 + e * e);
          s += k * fix[j];
          ws += k;
        }
      result[i] = Math.max(inverse[i] * 0.4, inverse[i] + (s / ws) * step);
    }
  }
  return result;
}

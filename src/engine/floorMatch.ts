import { withLens, type Lens } from './sideDepth';
import { blur, clamp, pixelX, pixelY, sample, type Outline, type SideCamera } from './fourSides';

/**
 * The surface the item stands on is in every photo: the same scratches, grain and crumbs, seen from four sides.
 * Finding the same spots again ties the photos together far more exactly than the outlines can, and says where
 * the surface itself is. Works only if the person walked around the item (or turned it together with what it
 * stands on); otherwise nothing matches, and nothing is returned.
 */
export interface FloorPair {
  a: number;
  b: number;
  /** FLOOR numbers each */
  spots: Float64Array;
}

/** Numbers kept per floor spot: ray in a (2), ray in b (2), worth, direction across the pattern (2), how well known across it and along it */
export const FLOOR = 9;

/** A photo laid flat on the table, as seen from straight above, contrast evened out */
interface Sheet {
  light: Float32Array;
  known: Uint8Array;
}

interface Source {
  light: Float32Array;
  w: number;
  h: number;
}

function sourceOf(o: Outline): Source {
  // Four thirds of the working picture is plenty for a pattern this coarse
  const d = o.view.detail;
  const light = new Float32Array(o.w * o.h);
  for (let y = 0; y < o.h; y++)
    for (let x = 0; x < o.w; x++) {
      const i = y * o.w + x;
      if (d) {
        const X = Math.round((x / (o.w - 1)) * (d.width - 1));
        const Y = Math.round((y / (o.h - 1)) * (d.height - 1));
        light[i] = d.light[Y * d.width + X];
      } else light[i] = 0.3 * o.view.rgb[i * 3] + 0.6 * o.view.rgb[i * 3 + 1] + 0.1 * o.view.rgb[i * 3 + 2];
    }
  return { light: blur(light, o.w, o.h, 1), w: o.w, h: o.h };
}

function layFlat(o: Outline, src: Source, cam: SideCamera, ground: number, centre: [number, number], half: number, N: number, coarse: number): Sheet {
  const { rot: R, shift: S } = cam;
  const light = new Float32Array(N * N);
  const known = new Uint8Array(N * N);
  for (let b = 0; b < N; b++)
    for (let a = 0; a < N; a++) {
      const x = centre[0] + ((a + 0.5) / N - 0.5) * 2 * half;
      const z = centre[1] + ((b + 0.5) / N - 0.5) * 2 * half;
      const far = -(R[6] * x + R[7] * ground + R[8] * z + S[2]);
      if (far < 0.1) continue;
      const u = pixelX(o, (R[0] * x + R[1] * ground + R[2] * z + S[0]) / far);
      const v = pixelY(o, (R[3] * x + R[4] * ground + R[5] * z + S[1]) / far);
      if (u < 3 || v < 3 || u > o.w - 4 || v > o.h - 4) continue;
      if (sample(o.edge, o.w, o.h, u, v) < 5) continue;
      light[b * N + a] = sample(src.light, src.w, src.h, u, v);
      known[b * N + a] = 1;
    }
  // Shadows and lamps come and go; grain and scratches stay
  const even = (times: number) => {
    const s = blur(Float32Array.from(light, (v, i) => (known[i] ? v : 0)), N, N, times);
    const m = blur(Float32Array.from(known), N, N, times);
    return s.map((v, i) => v / Math.max(0.05, m[i]));
  };
  const fine = even(coarse);
  const wide = even(coarse * 12 + 12);
  const diff = fine.map((v, i) => (known[i] ? (v - wide[i]) / (wide[i] + 12) : 0));
  return { light: diff, known };
}

export function matchFloor(plain: Outline[], cameras: SideCamera[], ground: number, centre: [number, number], half: number, level: number, lens: Lens, pair: (a: number, b: number) => boolean = () => true): FloorPair[] {
  const outlines = withLens(plain, lens);
  const n = outlines.length;
  const N = level === 0 ? 112 : level === 1 ? 176 : 256;
  const coarse = level === 0 ? 3 : 2;
  const sources = outlines.map(sourceOf);
  const sheets = outlines.map((o, k) => layFlat(o, sources[k], cameras[k], ground, centre, half, N, coarse));
  const R = level === 0 ? 10 : level === 1 ? 11 : 12;
  const reach = level === 0 ? 14 : level === 1 ? 9 : 5;
  const out: FloorPair[] = [];
  const step = Math.max(5, Math.round(N / 20));
  // Unknown spots as zeros, so the search below needs no branches: known (0/1) and light × known
  const has = sheets.map((s) => Float32Array.from(s.known));
  const lit = sheets.map((s) => s.light.map((v, i) => (s.known[i] ? v : 0)));
  const W = 2 * reach + 1;
  const all = (2 * R + 1) ** 2;
  const M = N + 1;
  // Running totals over the whole sheet, one set per shift: any patch's sums are then four look-ups
  const sums = Array.from({ length: 6 }, () => new Float64Array(M * M));
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      if (!pair(a, b)) continue;
      const A = sheets[a];
      const spots: number[] = [];
      // The patches in a that have something to match
      const cxs: number[] = [];
      const cys: number[] = [];
      for (let cy = R + 1; cy < N - R - 1; cy += step)
        for (let cx = R + 1; cx < N - R - 1; cx += step) {
          let count = 0;
          let mean = 0;
          let power = 0;
          for (let y = -R; y <= R; y++)
            for (let x = -R; x <= R; x++) {
              const i = (cy + y) * N + cx + x;
              if (!A.known[i]) continue;
              count++;
              mean += A.light[i];
              power += A.light[i] * A.light[i];
            }
          if (count < all * 0.6) continue;
          mean /= count;
          if (power / count - mean * mean < 4e-5) continue;
          cxs.push(cx);
          cys.push(cy);
        }
      const P = cxs.length;
      if (!P) continue;
      const scores = new Float32Array(P * W * W).fill(-1);
      const hA = has[a], lA = lit[a], hB = has[b], lB = lit[b];
      const [sm, sa, sb, saa, sbb, sab] = sums;
      for (let dy = -reach; dy <= reach; dy++)
        for (let dx = -reach; dx <= reach; dx++) {
          for (let y = 0; y < N; y++) {
            const yb = y + dy;
            const row = (y + 1) * M;
            const up = y * M;
            let rm = 0, ra = 0, rb = 0, raa = 0, rbb = 0, rab = 0;
            sm[row] = sa[row] = sb[row] = saa[row] = sbb[row] = sab[row] = 0;
            for (let x = 0; x < N; x++) {
              const xb = x + dx;
              if (yb >= 0 && yb < N && xb >= 0 && xb < N) {
                const i = y * N + x;
                const j = yb * N + xb;
                const kb = hB[j], ka = hA[i];
                const p = lA[i] * kb, q = lB[j] * ka;
                rm += ka * kb;
                ra += p;
                rb += q;
                raa += p * p;
                rbb += q * q;
                rab += p * q;
              }
              const o = row + x + 1;
              sm[o] = sm[up + x + 1] + rm;
              sa[o] = sa[up + x + 1] + ra;
              sb[o] = sb[up + x + 1] + rb;
              saa[o] = saa[up + x + 1] + raa;
              sbb[o] = sbb[up + x + 1] + rbb;
              sab[o] = sab[up + x + 1] + rab;
            }
          }
          const q = (dy + reach) * W + dx + reach;
          for (let t = 0; t < P; t++) {
            const x0 = cxs[t] - R, x1 = cxs[t] + R + 1, y0 = cys[t] - R, y1 = cys[t] + R + 1;
            const box = (s: Float64Array) => s[y1 * M + x1] - s[y0 * M + x1] - s[y1 * M + x0] + s[y0 * M + x0];
            const m = box(sm);
            if (m < all * 0.55 - 1e-6) continue;
            const SA = box(sa), SB = box(sb);
            const va = box(saa) - (SA * SA) / m;
            const vb = box(sbb) - (SB * SB) / m;
            if (vb / m < 2e-5 || va / m < 2e-5) continue;
            scores[t * W * W + q] = (box(sab) - (SA * SB) / m) / Math.sqrt(va * vb);
          }
        }
      for (let t = 0; t < P; t++) {
        const cx = cxs[t];
        const cy = cys[t];
        const score = scores.subarray(t * W * W, (t + 1) * W * W);
          let best = -1;
          let at = 0;
          for (let q = 0; q < W * W; q++)
            if (score[q] > best) {
              best = score[q];
              at = q;
            }
          const px = at % W;
          const py = (at / W) | 0;
          if (best < 0.45 || px === 0 || py === 0 || px === W - 1 || py === W - 1) continue;
          // The hill around the peak: round for a scratch or a crumb, a long ridge for wood grain
          const hill = new Uint8Array(W * W);
          const level_ = best - Math.max(0.12, (best - 0.2) * 0.3);
          const stack = [at];
          hill[at] = 1;
          let [hx, hy, xx, yy, xy, mass] = [0, 0, 0, 0, 0, 0];
          while (stack.length > 0) {
            const q = stack.pop()!;
            const [x, y] = [q % W, (q / W) | 0];
            const m = score[q] - level_;
            hx += m * x;
            hy += m * y;
            xx += m * x * x;
            yy += m * y * y;
            xy += m * x * y;
            mass += m;
            for (const [ox, oy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
              const [X, Y] = [x + ox, y + oy];
              const j = Y * W + X;
              if (X < 0 || Y < 0 || X >= W || Y >= W || hill[j] || score[j] < level_) continue;
              hill[j] = 1;
              stack.push(j);
            }
          }
          let second = -1;
          for (let y = 0; y < W; y++)
            for (let x = 0; x < W; x++) {
              if (Math.hypot(x - px, y - py) < 3.5 || score[y * W + x] <= second) continue;
              let close = false;
              for (let oy = -2; oy <= 2 && !close; oy++)
                for (let ox = -2; ox <= 2 && !close; ox++) close = x + ox >= 0 && y + oy >= 0 && x + ox < W && y + oy < W && hill[(y + oy) * W + x + ox] === 1;
              if (!close) second = score[y * W + x];
            }
          const sure = best - Math.max(0, second);
          if (sure < 0.1) continue;
          hx /= mass;
          hy /= mass;
          const [vx, vy, vxy] = [xx / mass - hx * hx + 0.15, yy / mass - hy * hy + 0.15, xy / mass - hx * hy];
          const turn = 0.5 * Math.atan2(2 * vxy, vx - vy);
          const mid = (vx + vy) / 2;
          const arm = Math.hypot((vx - vy) / 2, vxy);
          const wide2 = mid + arm;
          const thin = Math.max(0.15, mid - arm);
          if (thin > 12) continue;
          // Only what is known across the ridge counts
          const along = clamp(1.2 / Math.sqrt(wide2) - 0.15, 0, 1);
          const across = clamp(1.2 / Math.sqrt(thin) - 0.15, 0.1, 1);
          const bend = (l: number, c: number, r: number) => clamp((l - r) / (2 * Math.min(-1e-6, l - 2 * c + r)), -0.5, 0.5);
          const dx = px - reach + bend(score[at - 1], best, score[at + 1]);
          const dy = py - reach + bend(score[at - W], best, score[at + W]);
          const spot = (gx: number, gy: number, k: number): [number, number] => {
            const x = centre[0] + ((gx + 0.5) / N - 0.5) * 2 * half;
            const z = centre[1] + ((gy + 0.5) / N - 0.5) * 2 * half;
            const { rot: Q, shift: T } = cameras[k];
            const far = -(Q[6] * x + Q[7] * ground + Q[8] * z + T[2]);
            return [((Q[0] * x + Q[1] * ground + Q[2] * z + T[0]) / far - lens.shift[k][0]) / lens.zoom, ((Q[3] * x + Q[4] * ground + Q[5] * z + T[1]) / far - lens.shift[k][1]) / lens.zoom];
          };
          spots.push(...spot(cx, cy, a), ...spot(cx + dx, cy + dy, b), Math.min(1, (best - 0.35) * 2) * Math.min(1, sure * 3), -Math.sin(turn), Math.cos(turn), across, along);
        }
      if (spots.length >= FLOOR * 6) out.push({ a, b, spots: Float64Array.from(spots) });
    }
  return out;
}

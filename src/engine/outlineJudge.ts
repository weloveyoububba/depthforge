import type { HandTrack } from './handTrack';
import { SMALL_SIDE, type Small } from './itemOutline';

/** A picture whose outline is known */
export interface Outlined {
  at: number;
  small: Small;
}

/** Cells along each side of the block the shape is carved from */
const CELLS = 44;
/** Fingers hide a part of the item in some pictures, so this share of them may miss a place that belongs to it */
const HIDDEN = 0.15;

/**
 * How much of each picture's outline lies outside the shape that all outlines together allow, 0 to 1; NaN for pictures that are
 * not placed. Where every picture sits right this is next to nothing, whatever the item looks like. A part of the recording
 * that was joined the wrong way round stands out, as its outlines don't belong to the same shape.
 *
 * @param by the pictures that carve the shape; all placed ones if left out
 * @param of the pictures that are asked about; all placed ones if left out
 */
export function strays(pictures: Outlined[], track: HandTrack, width: number, height: number, by?: (at: number) => boolean, of?: (at: number) => boolean): Float64Array {
  const out = new Float64Array(pictures.length).fill(NaN);
  const cx = width / 2 - 0.5;
  const cy = height / 2 - 0.5;
  const N = SMALL_SIDE;
  const own = pictures.filter((p) => track.placed[p.at] && (!by || by(p.at)));
  if (own.length < 6) return out;
  // --- the block: its middle lies in the middle of all outlines, and it holds the largest of them
  const sum = [0, 0, 0, 0, 0, 0];
  const side = [0, 0, 0];
  for (const { at, small } of own) {
    const o = at * 9;
    const d = [(small.x + small.side / 2 - cx) / track.f, (small.y + small.side / 2 - cy) / track.f, 1];
    const l = Math.hypot(d[0], d[1], 1);
    const w = [0, 1, 2].map((c) => (track.R[o + c] * d[0] + track.R[o + 3 + c] * d[1] + track.R[o + 6 + c] * d[2]) / l);
    const q = [0, 1, 2].map((c) => -(track.R[o + c] * track.t[at * 3] + track.R[o + 3 + c] * track.t[at * 3 + 1] + track.R[o + 6 + c] * track.t[at * 3 + 2]));
    const m = [1 - w[0] * w[0], -w[0] * w[1], -w[0] * w[2], 1 - w[1] * w[1], -w[1] * w[2], 1 - w[2] * w[2]];
    m.forEach((v, k) => (sum[k] += v));
    side[0] += m[0] * q[0] + m[1] * q[1] + m[2] * q[2];
    side[1] += m[1] * q[0] + m[3] * q[1] + m[4] * q[2];
    side[2] += m[2] * q[0] + m[4] * q[1] + m[5] * q[2];
  }
  const [a, b, c, d, e, f] = sum;
  const det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
  if (Math.abs(det) < 1e-9) return out;
  const mid = [
    ((d * f - e * e) * side[0] + (c * e - b * f) * side[1] + (b * e - c * d) * side[2]) / det,
    ((c * e - b * f) * side[0] + (a * f - c * c) * side[1] + (b * c - a * e) * side[2]) / det,
    ((b * e - c * d) * side[0] + (b * c - a * e) * side[1] + (a * d - b * b) * side[2]) / det,
  ];
  const depth = (at: number) => track.R[at * 9 + 6] * mid[0] + track.R[at * 9 + 7] * mid[1] + track.R[at * 9 + 8] * mid[2] + track.t[at * 3 + 2];
  const sizes = own.map(({ at, small }) => (depth(at) * small.side) / track.f).sort((p, q) => p - q);
  const half = sizes[Math.floor(sizes.length * 0.9)] * 0.62;
  if (!(half > 0)) return out;
  // --- each cell: in how many pictures it lies on the item, and in how many beside it
  const yes = new Uint16Array(CELLS ** 3);
  const no = new Uint16Array(CELLS ** 3);
  const step = (2 * half) / CELLS;
  const each = ({ at, small }: Outlined, use: (cell: number, x: number, y: number, z: number) => void): void => {
    const o = at * 9;
    const R = track.R;
    const k = N / small.side;
    for (let i = 0, cell = 0; i < CELLS; i++) for (let j = 0; j < CELLS; j++) for (let g = 0; g < CELLS; g++, cell++) {
      const X = mid[0] - half + (i + 0.5) * step;
      const Y = mid[1] - half + (j + 0.5) * step;
      const Z = mid[2] - half + (g + 0.5) * step;
      const z = R[o + 6] * X + R[o + 7] * Y + R[o + 8] * Z + track.t[at * 3 + 2];
      if (!(z > 0)) continue;
      const x = cx + (track.f * (R[o] * X + R[o + 1] * Y + R[o + 2] * Z + track.t[at * 3])) / z;
      const y = cy + (track.f * (R[o + 3] * X + R[o + 4] * Y + R[o + 5] * Z + track.t[at * 3 + 1])) / z;
      if (x < 0 || y < 0 || x > width - 1 || y > height - 1) continue;
      use(cell, (x - small.x) * k, (y - small.y) * k, z);
    }
  };
  for (const p of own) each(p, (cell, x, y) => {
    const on = x >= 0 && y >= 0 && x < N && y < N && p.small.data[((y | 0) * N + (x | 0)) * 4 + 3];
    if (on) yes[cell]++;
    else no[cell]++;
  });
  const full = Uint8Array.from(yes, (v, i) => (v > 2 && no[i] <= HIDDEN * (v + no[i]) ? 1 : 0));
  // --- what of each outline the shape does not cover
  const hit = new Uint8Array(N * N);
  pictures.forEach((p, n) => {
    if (!track.placed[p.at] || (of && !of(p.at))) return;
    hit.fill(0);
    each(p, (cell, x, y, z) => {
      if (!full[cell]) return;
      const r = ((0.75 * step * track.f) / z) * (N / p.small.side);
      for (let v = Math.max(0, Math.floor(y - r)); v <= Math.min(N - 1, y + r); v++) for (let u = Math.max(0, Math.floor(x - r)); u <= Math.min(N - 1, x + r); u++) hit[v * N + u] = 1;
    });
    let all = 0;
    let bare = 0;
    for (let i = 0; i < N * N; i++) if (p.small.data[i * 4 + 3]) {
      all++;
      if (!hit[i]) bare++;
    }
    if (all) out[n] = bare / all;
  });
  return out;
}

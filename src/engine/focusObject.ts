/**
 * Focus mode, picture side: from one tap, work out which pixels belong to the item.
 *
 * The AI depth map does the heavy lifting. A flat surface is an exact plane in that map, so whatever
 * the item stands on can be fitted and subtracted; what rises out of it around the tap, up to the
 * next depth edge, is the item.
 */
export interface FocusMask {
  width: number;
  height: number;
  /** 1 = item */
  data: Uint8Array;
  /** The surface it stands on, if found: depth = a + b * x + c * y on this grid */
  table?: [number, number, number] | null;
}

const median = (v: number[]): number => v.sort((a, b) => a - b)[v.length >> 1] ?? 0;

/** Small fixed-seed generator so the same tap always gives the same outline */
function randomizer(seed = 7): () => number {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646;
}

/**
 * depth: larger = nearer, unclipped. (tapX, tapY) in pixels.
 * Returns null when nothing around the tap stands apart from what is behind it.
 */
export function findTappedItem(
  depth: Float32Array,
  w: number,
  h: number,
  tapX: number,
  tapY: number
): FocusMask | null {
  const size = Math.max(w, h);
  const cx = Math.max(3, Math.min(w - 4, Math.round(tapX)));
  const cy = Math.max(3, Math.min(h - 4, Math.round(tapY)));

  const all: number[] = [];
  for (let i = 0; i < depth.length; i += 37) all.push(depth[i]);
  all.sort((a, b) => a - b);
  const range = all[Math.floor(all.length * 0.97)] - all[Math.floor(all.length * 0.03)];
  if (!(range > 1e-4)) return null;

  const around: number[] = [];
  for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) around.push(depth[(cy + y) * w + cx + x]);
  const tap = median(around);

  // The surface underneath: the best plane through the area beside and below the tap
  const rnd = randomizer();
  const reach = size * 0.42;
  const px: number[] = [];
  for (let y = 2; y < h - 2; y += 4)
    for (let x = 2; x < w - 2; x += 4) if (Math.abs(x - cx) < reach && y > cy - size * 0.12 && y < cy + reach) px.push(y * w + x);
  let tol = range * 0.02;
  let plane: [number, number, number] | null = null;
  let most = 0;
  for (let k = 0; k < 500 && px.length > 50; k++) {
    const [a, b, c] = [0, 0, 0].map(() => px[(rnd() * px.length) | 0]);
    const ax = a % w, ay = (a / w) | 0, bx = (b % w) - ax, by = ((b / w) | 0) - ay, ex = (c % w) - ax, ey = ((c / w) | 0) - ay;
    const det = bx * ey - by * ex;
    if (Math.abs(det) < size * size * 0.004) continue;
    const db = depth[b] - depth[a];
    const dc = depth[c] - depth[a];
    const gx = (db * ey - dc * by) / det;
    const gy = (bx * dc - ex * db) / det;
    // A floor or tabletop gets nearer towards the bottom of the picture
    if (gy < -range * 0.05 / h) continue;
    const g0 = depth[a] - gx * ax - gy * ay;
    if (tap - (g0 + gx * cx + gy * cy) < tol * 1.2) continue;
    let n = 0;
    for (const i of px) if (Math.abs(depth[i] - (g0 + gx * (i % w) + gy * ((i / w) | 0))) < tol) n++;
    if (n > most) {
      most = n;
      plane = [g0, gx, gy];
    }
  }
  if (plane && most < px.length * 0.12) plane = null;
  if (plane) {
    // Settle the plane on the surface right around the tap, and learn how bumpy its depth is
    for (let it = 0; it < 4; it++) {
      const m = new Float64Array(9);
      const v = new Float64Array(3);
      for (const i of px) {
        const x = (i % w) - cx;
        const y = ((i / w) | 0) - cy;
        const e = depth[i] - (plane[0] + plane[1] * (x + cx) + plane[2] * (y + cy));
        if (Math.abs(e) > tol * 1.5) continue;
        const wt = Math.exp(-(x * x + y * y) / (2 * (size * 0.2) ** 2)) + 0.05;
        const q = [1, x, y];
        for (let a = 0; a < 3; a++) {
          v[a] += wt * q[a] * e;
          for (let b = 0; b < 3; b++) m[a * 3 + b] += wt * q[a] * q[b];
        }
      }
      const [a, b, c, , d, e, , , f] = m;
      const det = a * (d * f - e * e) - b * (b * f - e * c) + c * (b * e - d * c);
      if (Math.abs(det) < 1e-6) break;
      const s0: number = ((d * f - e * e) * v[0] + (c * e - b * f) * v[1] + (b * e - c * d) * v[2]) / det;
      const s1: number = ((c * e - b * f) * v[0] + (a * f - c * c) * v[1] + (b * c - a * e) * v[2]) / det;
      const s2: number = ((b * e - c * d) * v[0] + (b * c - a * e) * v[1] + (a * d - b * b) * v[2]) / det;
      plane = [plane[0] + s0 - s1 * cx - s2 * cy, plane[1] + s1, plane[2] + s2];
    }
    const fitted = plane;
    const off = px
      .map((i) => depth[i] - (fitted[0] + fitted[1] * (i % w) + fitted[2] * ((i / w) | 0)))
      .filter((e) => Math.abs(e) < tol * 1.5)
      .map(Math.abs);
    tol = Math.max(range * 0.014, Math.min(range * 0.04, median(off) * 3.2));
  }

  // How far behind the tap still counts as the same item: half way to the background
  const ring: number[] = [];
  for (let k = 0; k < 64; k++) {
    const r = size * (0.2 + 0.08 * (k % 4));
    const x = Math.round(cx + r * Math.cos(k * 0.4));
    const y = Math.round(cy + r * Math.sin(k * 0.4));
    if (x >= 0 && y >= 0 && x < w && y < h) ring.push(depth[y * w + x]);
  }
  ring.sort((a, b) => a - b);
  const behind = ring[Math.floor(ring.length * 0.2)] ?? all[0];
  const floor = tap - Math.max(range * 0.07, (tap - Math.min(tap, behind)) * (plane ? 0.85 : 0.55));
  const ceil = tap + range * 0.3;

  // Depth edges: places where the picture jumps between near and far within a few pixels
  const D = Math.max(1, Math.round(size / 220));
  const jump = range * 0.045;
  const good = new Uint8Array(w * h);
  for (let y = D; y < h - D; y++)
    for (let x = D; x < w - D; x++) {
      const i = y * w + x;
      const d = depth[i];
      if (d < floor || d > ceil) continue;
      if (plane && d - (plane[0] + plane[1] * x + plane[2] * y) < tol * 0.9) continue;
      const sx = Math.abs(depth[i + D] - depth[i - D]);
      const sy = Math.abs(depth[i + D * w] - depth[i - D * w]);
      if (Math.max(sx, sy) > jump) continue;
      good[i] = 1;
    }
  // Start from the nearest usable pixel, in case the tap landed right on an edge
  let start = -1;
  for (let r = 0; r <= size * 0.04 && start < 0; r++)
    for (let y = cy - r; y <= cy + r && start < 0; y++)
      for (let x = cx - r; x <= cx + r; x++)
        if (x >= 0 && y >= 0 && x < w && y < h && good[y * w + x]) {
          start = y * w + x;
          break;
        }
  if (start < 0) return null;

  const grow = (src: Uint8Array, from: number): { mask: Uint8Array; n: number } => {
    const mask = new Uint8Array(w * h);
    const queue = [from];
    mask[from] = 1;
    for (let q = 0; q < queue.length; q++) {
      const i = queue[q];
      const x = i % w;
      for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
        if (j >= 0 && j < mask.length && src[j] && !mask[j]) {
          mask[j] = 1;
          queue.push(j);
        }
    }
    return { mask, n: queue.length };
  };
  const spread = (src: Uint8Array, r: number, value: 0 | 1): Uint8Array => {
    let a = src;
    for (let k = 0; k < r; k++) {
      const b = a.slice();
      for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (a[i] !== value && (a[i - 1] === value || a[i + 1] === value || a[i - w] === value || a[i + w] === value)) b[i] = value;
        }
      a = b;
    }
    return a;
  };

  // Cut hair-thin bridges to neighbouring things, keep the piece under the tap, then restore its size
  let { mask, n } = grow(good, start);
  const seen = mask;
  const neck = Math.max(2, Math.min(9, Math.round(Math.sqrt(n) * 0.07)));
  const thin = spread(mask, neck, 0);
  if (thin[start]) {
    const solid = grow(thin, start);
    if (solid.n > n * 0.15) mask = solid.mask;
  }
  mask = spread(mask, (mask === seen ? 0 : neck) + D + 1, 1);
  if (plane) {
    // Growing back must not creep onto the table
    for (let i = 0; i < mask.length; i++)
      if (mask[i] && depth[i] - (plane[0] + plane[1] * (i % w) + plane[2] * ((i / w) | 0)) < tol * 0.45) mask[i] = 0;
  }
  if (plane) {
    // On a clear tabletop, whatever rises out of it in one connected piece belongs together: the folded
    // blades of a knife, a lid's lower rim, the keys on a ring. Only a thing that stands alone counts.
    const [p0, p1, p2] = plane;
    const over = (i: number) => depth[i] - (p0 + p1 * (i % w) + p2 * ((i / w) | 0));
    const own: number[] = [];
    for (let i = 0; i < mask.length; i += 5) if (mask[i]) own.push(over(i));
    const bar = Math.max(tol * 1.3, median(own) * 0.28);
    const rising = new Uint8Array(w * h);
    for (let i = 0; i < rising.length; i++) if (over(i) > bar) rising[i] = 1;
    if (rising[start]) {
      const whole = grow(rising, start);
      let had = 0;
      let border = 0;
      for (let i = 0; i < mask.length; i++) {
        if (mask[i]) had++;
        if (whole.mask[i] && (i % w === 0 || i % w === w - 1 || i < w || i >= mask.length - w)) border++;
      }
      if (border === 0 && whole.n < had * 2.6) for (let i = 0; i < mask.length; i++) if (whole.mask[i]) mask[i] = 1;
    }
  }
  // Fill holes: anything the outside can't reach
  const out = new Uint8Array(w * h).map((_, i) => (mask[i] ? 0 : 1));
  const reachMask = new Uint8Array(w * h);
  const queue: number[] = [];
  for (let x = 0; x < w; x++) for (const i of [x, (h - 1) * w + x]) if (out[i]) queue.push(i);
  for (let y = 0; y < h; y++) for (const i of [y * w, y * w + w - 1]) if (out[i]) queue.push(i);
  for (const i of queue) reachMask[i] = 1;
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q];
    const x = i % w;
    for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
      if (j >= 0 && j < out.length && out[j] && !reachMask[j]) {
        reachMask[j] = 1;
        queue.push(j);
      }
  }
  n = 0;
  for (let i = 0; i < mask.length; i++) if ((mask[i] = reachMask[i] ? 0 : 1)) n++;
  if (n < w * h * 0.002 || n > w * h * 0.7) return null;
  return { width: w, height: h, data: mask, table: plane };
}

/** The middle of what was outlined, from 0 to 1 across the picture, moved onto it if the shape is hollow there */
export function middleOf(mask: FocusMask): { x: number; y: number } | undefined {
  const { width: w, height: h, data } = mask;
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let i = 0; i < data.length; i++)
    if (data[i]) {
      sx += i % w;
      sy += (i / w) | 0;
      n++;
    }
  if (!n) return undefined;
  let best = -1;
  let near = Infinity;
  for (let i = 0; i < data.length; i++)
    if (data[i]) {
      const d = Math.hypot((i % w) - sx / n, ((i / w) | 0) - sy / n);
      if (d < near) {
        near = d;
        best = i;
      }
    }
  return { x: (best % w) / (w - 1), y: ((best / w) | 0) / (h - 1) };
}

/** Outline overlay as a picture: dimmed surroundings and a bright line around the item. */
export function drawFocusOverlay(mask: FocusMask, canvas: HTMLCanvasElement): void {
  const { width: w, height: h, data } = mask;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(w, h);
  const R = Math.max(1, Math.round(Math.max(w, h) / 200));
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const o = i * 4;
      if (data[i]) continue;
      let edge = false;
      for (let j = -R; j <= R && !edge; j++)
        for (let k = -R; k <= R; k++) {
          const X = x + k;
          const Y = y + j;
          if (X >= 0 && Y >= 0 && X < w && Y < h && data[Y * w + X]) {
            edge = true;
            break;
          }
        }
      if (edge) {
        img.data[o] = 34;
        img.data[o + 1] = 211;
        img.data[o + 2] = 238;
        img.data[o + 3] = 255;
      } else {
        img.data[o + 3] = 150;
      }
    }
  ctx.putImageData(img, 0, 0);
}

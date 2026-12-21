import { blur, clamp, holesOf, reachOf, pixelX, pixelY, sample, type Outline, type SideCamera } from './fourSides';
import { srgbToLinear } from './meshBuilder';

/**
 * Paints a solid from photos taken around it. Every triangle gets its fine detail from one photo, joins run
 * where two photos look alike, and the broad light is shared between all photos so no side stands out.
 */
export interface SidePaint {
  /** Photo each triangle is painted from */
  label: Int8Array;
  /** Where each point lands in each photo: x, y, distance */
  spots: Float32Array[];
  /** How well each photo sees each point; 0 = not at all */
  score: Float32Array[];
  /** Multiply photo k by this at point v (linear light): light[k][v * 3 + c] */
  light: Float32Array[];
  /** How much of photo k to show at point v; the rest is `color` */
  share: Float32Array[];
  /** Finished color per point, linear light */
  color: Float32Array;
}

const LINEAR = Float32Array.from({ length: 256 }, (_, v) => srgbToLinear(v / 255));

export function paintFromSides(outlines: Outline[], cameras: SideCamera[], own: Float64Array, nor: Float32Array, tri: Uint32Array, nv: number, span: number): SidePaint {
  const n = outlines.length;
  const nt = tri.length / 3;

  // --- What each photo can see, and how well
  const spots = outlines.map((o, k) => placeIn(o, cameras[k], own, nv));
  const clean = outlines.map(cleanOf);
  const score = outlines.map((o, k) => seenBy(o, cameras[k], spots[k], clean[k], own, nor, tri, nv, span));
  const look = outlines.map((o, k) => {
    const out = new Float32Array(nv * 3);
    for (let c = 0; c < 3; c++) {
      const plane = new Float32Array(o.w * o.h);
      for (let i = 0; i < plane.length; i++) plane[i] = LINEAR[o.view.rgb[i * 3 + c]];
      const soft = blur(plane, o.w, o.h, 1);
      for (let v = 0; v < nv; v++) if (score[k][v] > 0) out[v * 3 + c] = sample(soft, o.w, o.h, spots[k][v * 3], spots[k][v * 3 + 1]);
    }
    return out;
  });
  dropStrangers(look, score, nv);

  // --- Even light: photos that show the same spot should agree on how bright it is
  const light = matchLight(look, score, own, tri, nv, span);
  look.forEach((from, k) => {
    for (let i = 0; i < from.length; i++) from[i] *= light[k][i];
  });

  // --- Which photo paints what
  const label = choose(look, score, tri, nv, nt);
  const mine = outlines.map(() => new Float32Array(nv));
  for (let t = 0; t < nt; t++) for (let e = 0; e < 3; e++) mine[label[t]][tri[t * 3 + e]] = 1;
  const good = score.map((s) => Float32Array.from(s, (v) => (v > 0 ? 1 : 0)));

  // Broad light fades from photo to photo over a wide strip, fine detail over a narrow one
  const broad = look.map((from, k) => smoothOver(from, 3, good[k], tri, nv, 10));
  const wide = mine.map((m, k) => weightsOf(m, good[k], tri, nv, 24));
  const narrow = mine.map((m, k) => weightsOf(m, good[k], tri, nv, 3));
  const color = new Float32Array(nv * 3);
  /** How far each spot's color can be trusted to fill its surroundings */
  const known = new Float32Array(nv);
  for (let v = 0; v < nv; v++) {
    const target = [0, 0, 0];
    let sum = 0;
    for (let k = 0; k < n; k++) {
      if (wide[k][v] <= 0) continue;
      sum += wide[k][v];
      for (let c = 0; c < 3; c++) target[c] += wide[k][v] * broad[k][v * 3 + c];
    }
    let used = 0;
    for (let k = 0; k < n; k++) {
      if (sum > 0 && good[k][v] > 0)
        for (let c = 0; c < 3; c++) {
          const even = clamp((target[c] / sum + 0.004) / (broad[k][v * 3 + c] + 0.004), 0.6, 1.6);
          light[k][v * 3 + c] *= even;
          look[k][v * 3 + c] *= even;
        }
      const w = narrow[k][v];
      if (w <= 0) continue;
      used += w;
      for (let c = 0; c < 3; c++) color[v * 3 + c] += w * look[k][v * 3 + c];
    }
    if (used > 1e-4) {
      let best = 0;
      for (let k = 0; k < n; k++) if (narrow[k][v] > 0) best = Math.max(best, score[k][v]);
      known[v] = 0.001 + best * best;
      for (let c = 0; c < 3; c++) color[v * 3 + c] /= used;
    }
  }
  fillUnseen(color, known, own, tri, nv, span);

  // Show the photo itself away from joins and unseen spots, the blended color close to them
  const share = mine.map((m, k) => {
    const only = new Float32Array(nv);
    for (let v = 0; v < nv; v++) {
      let others = 0;
      for (let j = 0; j < n; j++) if (j !== k) others = Math.max(others, mine[j][v]);
      only[v] = m[v] > 0 && good[k][v] > 0 && others === 0 ? 1 : 0;
    }
    // Rings away from the nearest join: 0 at the join, 1 from the third ring on
    let from: Float32Array = only;
    const sum = only.slice();
    for (let it = 0; it < 3; it++) {
      from = shrink(from, tri);
      for (let v = 0; v < nv; v++) sum[v] += from[v];
    }
    for (let v = 0; v < nv; v++) sum[v] /= 4;
    return sum;
  });
  return { label, spots, score, light, share, color };
}

/** Where every point lands in one photo: x, y, distance */
function placeIn(o: Outline, cam: SideCamera, own: Float64Array, nv: number): Float32Array {
  const { rot: R, shift: S } = cam;
  const out = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; i += 3) {
    const [x, y, z] = [own[i], own[i + 1], own[i + 2]];
    const far = -(R[6] * x + R[7] * y + R[8] * z + S[2]);
    out[i] = pixelX(o, (R[0] * x + R[1] * y + R[2] * z + S[0]) / far);
    out[i + 1] = pixelY(o, (R[3] * x + R[4] * y + R[5] * z + S[1]) / far);
    out[i + 2] = far;
  }
  return out;
}

/** Carries the value of the marked pixels on to the nearest others */
function nearest(from: Uint8Array, w: number, h: number): Int32Array {
  const to = new Int32Array(w * h).fill(-1);
  const line = new Int32Array(w * h);
  let end = 0;
  for (let i = 0; i < to.length; i++)
    if (from[i]) {
      to[i] = i;
      line[end++] = i;
    }
  for (let at = 0; at < end; at++) {
    const i = line[at];
    const x = i % w;
    for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
      if (j >= 0 && j < to.length && to[j] < 0) {
        to[j] = to[i];
        line[end++] = j;
      }
  }
  return to;
}

/**
 * How surely each pixel shows the item itself. Along the outline the floor or the wall may be mixed in: there a
 * pixel counts only as far as it looks like the item a bit further in, and not like what lies just outside.
 */
function cleanOf(o: Outline): Float32Array {
  const { w, h, edge } = o;
  const band = Math.max(4, Math.max(w, h) * 0.02);
  const inner = new Uint8Array(w * h);
  const outer = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const e = edge[i];
      if (e > 3) outer[i] = 1;
      else if (e < -band) inner[i] = 1;
      else if (e < -1.5 && e <= edge[i - 1] && e <= edge[i + 1] && e <= edge[i - w] && e <= edge[i + w]) inner[i] = 1;
    }
  const plane = [0, 1, 2].map((c) => Float32Array.from({ length: w * h }, (_, i) => o.view.rgb[i * 3 + c] / 255));
  const soft = (on: Uint8Array) => {
    const mass = blur(Float32Array.from(on), w, h, 6);
    return plane.map((p) => {
      const sum = blur(Float32Array.from(p, (v, i) => (on[i] ? v : 0)), w, h, 6);
      for (let i = 0; i < sum.length; i++) sum[i] /= Math.max(1e-4, mass[i]);
      return sum;
    });
  };
  const inside = soft(inner);
  const outside = soft(outer);
  const toIn = nearest(inner, w, h);
  const toOut = nearest(outer, w, h);
  const thin = plane.map((p) => blur(p, w, h, 1));
  const out = new Float32Array(w * h);
  const rim: number[] = [];
  for (let i = 0; i < out.length; i++) {
    const e = edge[i];
    if (e >= -0.5) continue;
    if (inner[i] || toIn[i] < 0 || toOut[i] < 0) {
      out[i] = 1;
      continue;
    }
    let along = 0;
    let apart = 0;
    let here = 0;
    let further = 0;
    let off = 0;
    for (let c = 0; c < 3; c++) {
      const floor = outside[c][toOut[i]];
      const item = inside[c][toIn[i]];
      const d = item - floor;
      apart += d * d;
      along += d * (thin[c][i] - floor);
      here += thin[c][i];
      further += item;
      off += (thin[c][i] - floor) ** 2;
    }
    let same = apart > 0.006 ? Math.max(clamp((along / apart - 0.55) / 0.3, 0, 1), clamp((Math.sqrt(off) - 0.14) / 0.12, 0, 1) * clamp((hueGap(thin, i, outside, toOut[i]) - 0.02) / 0.02, 0, 1)) : 1;
    // The dark line where it stands on the table is shadow, not paint
    if (toOut[i] - i > w * 2 && i / w > o.box[3] - (o.box[3] - o.box[1]) * 0.3) same *= clamp((here / Math.max(0.05, further) - 0.45) / 0.2, 0, 1);
    out[i] = same * clamp((-e - 0.5) / 2, 0, 1);
    rim.push(i);
  }
  // Whatever lies between a foreign pixel and the outline is foreign too
  rim.sort((a, b) => edge[a] - edge[b]);
  for (const i of rim) {
    let deeper = i;
    for (const j of [i - 1, i + 1, i - w, i + w]) if (j >= 0 && j < out.length && edge[j] < edge[deeper]) deeper = j;
    if (deeper !== i && !inner[deeper]) out[i] = Math.min(out[i], out[deeper] + 0.05);
  }
  return out;
}

/** How different two colors are apart from their brightness */
function hueGap(a: Float32Array[], i: number, b: Float32Array[], j: number): number {
  const p = a[0][i] + a[1][i] + a[2][i] + 0.15;
  const q = b[0][j] + b[1][j] + b[2][j] + 0.15;
  return Math.hypot((a[0][i] - a[1][i]) / p - (b[0][j] - b[1][j]) / q, (a[1][i] - a[2][i]) / p - (b[1][j] - b[2][j]) / q);
}

/** Smallest (or largest) value within r pixels */
function within(src: Float32Array, w: number, h: number, r: number, pick: (a: number, b: number) => number): Float32Array {
  const a = new Float32Array(src.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let m = src[y * w + x];
      for (let d = Math.max(0, x - r); d <= Math.min(w - 1, x + r); d++) m = pick(m, src[y * w + d]);
      a[y * w + x] = m;
    }
  const b = new Float32Array(src.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let m = a[y * w + x];
      for (let d = Math.max(0, y - r); d <= Math.min(h - 1, y + r); d++) m = pick(m, a[d * w + x]);
      b[y * w + x] = m;
    }
  return b;
}

function seenBy(o: Outline, cam: SideCamera, spot: Float32Array, clean: Float32Array, own: Float64Array, nor: Float32Array, tri: Uint32Array, nv: number, span: number): Float32Array {
  const W = o.w;
  const H = o.h;
  // Nearest surface at every pixel, so what hides behind something else is known
  const NONE = 1e9;
  const front = new Float32Array(W * H).fill(NONE);
  for (let t = 0; t < tri.length; t += 3) {
    const [a, b, c] = [tri[t] * 3, tri[t + 1] * 3, tri[t + 2] * 3];
    const x0 = Math.max(0, Math.floor(Math.min(spot[a], spot[b], spot[c])));
    const x1 = Math.min(W - 1, Math.ceil(Math.max(spot[a], spot[b], spot[c])));
    const y0 = Math.max(0, Math.floor(Math.min(spot[a + 1], spot[b + 1], spot[c + 1])));
    const y1 = Math.min(H - 1, Math.ceil(Math.max(spot[a + 1], spot[b + 1], spot[c + 1])));
    const z = (spot[a + 2] + spot[b + 2] + spot[c + 2]) / 3;
    if ((x1 - x0) * (y1 - y0) > 200) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (z < front[y * W + x]) front[y * W + x] = z;
  }
  const r = Math.max(2, Math.round(Math.max(W, H) * 0.008));
  const before = within(front, W, H, r, Math.min);
  const behind = within(Float32Array.from(front, (v) => (v === NONE ? 0 : v)), W, H, r, Math.max);
  const { rot: R, shift: S } = cam;
  const eye = [0, 1, 2].map((c) => -(R[c] * S[0] + R[3 + c] * S[1] + R[6 + c] * S[2]));
  const out = new Float32Array(nv);
  // The rim of a see-through hole is where outlines are least exact
  const holes = holesOf(o.on, W, H);
  const toHole = holes && reachOf(Uint8Array.from(holes, (h) => 1 - h), W, H);
  const rim = Math.max(3.5, Math.sqrt((o.box[2] - o.box[0]) * (o.box[3] - o.box[1])) * 0.014);
  for (let i = 0; i < nv; i++) {
    const [u, v, far] = [spot[i * 3], spot[i * 3 + 1], spot[i * 3 + 2]];
    if (!(u >= 1 && v >= 1 && u <= W - 2 && v <= H - 2)) continue;
    const [dx, dy, dz] = [eye[0] - own[i * 3], eye[1] - own[i * 3 + 1], eye[2] - own[i * 3 + 2]];
    const cos = (dx * nor[i * 3] + dy * nor[i * 3 + 1] + dz * nor[i * 3 + 2]) / Math.hypot(dx, dy, dz);
    if (cos < 0.08) continue;
    const at = Math.round(v) * W + Math.round(u);
    if (far - front[at] > span * 0.025) continue;
    const sure = sample(clean, W, H, u, v);
    if (sure < 0.6) continue;
    // Right next to something in front of it (or behind it) the photo may well show that instead
    const slope = (1.5 * r * o.px * far * Math.sqrt(1 - cos * cos)) / cos + span * 0.03;
    const jump = Math.max(far - before[at] - slope, (behind[at] - far - slope) * 0.6) / (span * 0.03);
    const line = sample(o.edge, W, H, u, v);
    // On the line or past it, the photo shows the floor
    if (line > -1.5 || (toHole && sample(toHole, W, H, u, v) < rim)) continue;
    const edge = clamp((-line - 1.5) / 6, 0, 1);
    // Sharper where the photo was taken closer
    out[i] = ((cos * -S[2]) / far) * (0.4 + 0.6 * edge) * sure * (1 - 0.85 * clamp(jump, 0, 1));
  }
  return out;
}

/**
 * Photos of the same spot should show the same color. Where one shows something else (the body instead of the
 * cap, the floor through a handle), it is looking past the real surface: leave it out.
 */
function dropStrangers(look: Float32Array[], score: Float32Array[], nv: number): void {
  const n = look.length;
  const hue = new Float32Array(n * 2);
  const who: number[] = [];
  for (let v = 0; v < nv; v++) {
    who.length = 0;
    for (let k = 0; k < n; k++) {
      if (score[k][v] <= 0) continue;
      const [r, g, b] = [Math.sqrt(look[k][v * 3]), Math.sqrt(look[k][v * 3 + 1]), Math.sqrt(look[k][v * 3 + 2])];
      const sum = r + g + b + 0.16;
      hue[k * 2] = (r - g) / sum;
      hue[k * 2 + 1] = (g - b) / sum;
      who.push(k);
    }
    if (who.length < 2) continue;
    const cut: number[] = [];
    for (const k of who) {
      let agree = score[k][v];
      let against = 0;
      for (const j of who) {
        if (j === k) continue;
        if (Math.hypot(hue[k * 2] - hue[j * 2], hue[k * 2 + 1] - hue[j * 2 + 1]) < 0.1) agree += score[j][v];
        else against += score[j][v];
      }
      if (against > agree) cut.push(k);
    }
    for (const k of cut) score[k][v] *= 0.2;
  }
}

/** Averages each point with its neighbours, counting only the points switched on */
function smoothOver(src: Float32Array, width: number, on: Float32Array, tri: Uint32Array, nv: number, rounds: number): Float32Array {
  const cur = new Float32Array(src);
  const sum = new Float32Array(src.length);
  const many = new Float32Array(nv);
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) if (on[tri[t + ((e + 1) % 3)]] > 0) many[tri[t + e]]++;
  for (let it = 0; it < rounds; it++) {
    sum.fill(0);
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const b = tri[t + ((e + 1) % 3)];
        if (on[b] <= 0) continue;
        const a = tri[t + e] * width;
        for (let c = 0; c < width; c++) sum[a + c] += cur[b * width + c];
      }
    for (let v = 0; v < nv; v++)
      if (on[v] > 0 && many[v] > 0) for (let c = 0; c < width; c++) cur[v * width + c] = (cur[v * width + c] + sum[v * width + c] / many[v]) / 2;
  }
  return cur;
}

/** Spreads the area a photo paints softly past its border, but only onto spots that photo sees */
function weightsOf(mine: Float32Array, good: Float32Array, tri: Uint32Array, nv: number, rounds: number): Float32Array {
  const on = new Float32Array(nv).fill(1);
  const out = smoothOver(mine, 1, on, tri, nv, rounds);
  for (let v = 0; v < nv; v++) if (good[v] <= 0) out[v] = 0;
  return out;
}

/** Switches off every point with a neighbour that is off */
function shrink(on: Float32Array, tri: Uint32Array): Float32Array {
  const out = on.slice();
  for (let t = 0; t < tri.length; t += 3) {
    const m = Math.min(on[tri[t]], on[tri[t + 1]], on[tri[t + 2]]);
    if (m < 1) out[tri[t]] = out[tri[t + 1]] = out[tri[t + 2]] = 0;
  }
  return out;
}

/** Groups points into small cubes: a coarse copy of the surface to spread things over quickly */
function cubes(own: Float64Array, tri: Uint32Array, nv: number, cell: number): { of: Int32Array; count: number; pairs: Int32Array } {
  const lo = [Infinity, Infinity, Infinity];
  for (let i = 0; i < nv * 3; i++) if (own[i] < lo[i % 3]) lo[i % 3] = own[i];
  const ids = new Map<number, number>();
  const of = new Int32Array(nv);
  for (let v = 0; v < nv; v++) {
    const [x, y, z] = [0, 1, 2].map((c) => Math.floor((own[v * 3 + c] - lo[c]) / cell));
    const key = (x * 1024 + y) * 1024 + z;
    let id = ids.get(key);
    if (id === undefined) ids.set(key, (id = ids.size));
    of[v] = id;
  }
  const count = ids.size;
  const links = new Set<number>();
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = of[tri[t + e]];
      const b = of[tri[t + ((e + 1) % 3)]];
      if (a !== b) links.add(Math.min(a, b) * count + Math.max(a, b));
    }
  const pairs = new Int32Array(links.size * 2);
  let at = 0;
  for (const key of links) {
    pairs[at++] = Math.floor(key / count);
    pairs[at++] = key % count;
  }
  return { of, count, pairs };
}

/**
 * Photos differ in brightness and tone, and the light falls differently in each. First one overall step per
 * photo, then a slow drift over the surface, both read off every spot that two photos see.
 */
function matchLight(look: Float32Array[], score: Float32Array[], own: Float64Array, tri: Uint32Array, nv: number, span: number): Float32Array[] {
  const n = look.length;
  const log = (k: number, i: number) => Math.log(look[k][i] + 0.01);
  const overall = Array.from({ length: n }, () => [0, 0, 0]);
  const SEEN = 0.12;
  for (let c = 0; c < 3; c++) {
    const step = new Float64Array(n * n);
    const firm = new Float64Array(n * n);
    for (let a = 0; a < n; a++)
      for (let b = a + 1; b < n; b++) {
        const d: number[] = [];
        for (let v = 0; v < nv; v++) if (score[a][v] > SEEN && score[b][v] > SEEN) d.push(log(a, v * 3 + c) - log(b, v * 3 + c));
        if (d.length < 60) continue;
        d.sort((p, q) => p - q);
        // Middle half: spots out of line count for nothing
        let m = 0;
        const [from, to] = [d.length >> 2, d.length - (d.length >> 2)];
        for (let i = from; i < to; i++) m += d[i] / (to - from);
        step[a * n + b] = m;
        step[b * n + a] = -m;
        firm[a * n + b] = firm[b * n + a] = Math.min(1, d.length / 2000) / (1 + ((d[to - 1] - d[from]) / 0.3) ** 2);
      }
    for (let it = 0; it < 300; it++)
      for (let a = 0; a < n; a++) {
        let sum = 0;
        let weight = 0.02;
        for (let b = 0; b < n; b++) {
          sum += firm[a * n + b] * (overall[b][c] - step[a * n + b]);
          weight += firm[a * n + b];
        }
        overall[a][c] = sum / weight;
      }
  }
  for (const o of overall) {
    const bright = (o[0] + o[1] + o[2]) / 3;
    for (let c = 0; c < 3; c++) o[c] = clamp(bright, -0.9, 0.9) + clamp((o[c] - bright) * 0.4, -0.07, 0.07);
  }

  // What is left differs from place to place
  const { of, count, pairs } = cubes(own, tri, nv, span / 40);
  const many = new Float32Array(count);
  for (let i = 0; i < pairs.length; i++) many[pairs[i]]++;
  const drift = look.map(() => new Float32Array(count * 3));
  const ties: { a: number; b: number; firm: Float32Array; step: Float32Array }[] = [];
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      const firm = new Float32Array(count);
      const step = new Float32Array(count * 3);
      for (let v = 0; v < nv; v++) {
        const w = Math.min(score[a][v], score[b][v]) - SEEN / 2;
        if (w <= 0) continue;
        const d = [0, 1, 2].map((c) => log(a, v * 3 + c) + overall[a][c] - log(b, v * 3 + c) - overall[b][c]);
        const bright = (d[0] + d[1] + d[2]) / 3;
        const tone = Math.hypot(d[0] - bright, d[1] - bright, d[2] - bright);
        // Big differences are not light but two different things
        const trust = w / (1 + (bright / 0.35) ** 4 + (tone / 0.15) ** 4);
        firm[of[v]] += trust;
        for (let c = 0; c < 3; c++) step[of[v] * 3 + c] += trust * (bright + (d[c] - bright) * 0.5);
      }
      for (let p = 0; p < count; p++) if (firm[p] > 0) for (let c = 0; c < 3; c++) step[p * 3 + c] /= firm[p];
      for (let p = 0; p < count; p++) firm[p] = Math.min(4, firm[p] * 0.5);
      ties.push({ a, b, firm, step });
    }
  const HOLD = 1.5;
  const REST = 0.01;
  const sum = look.map(() => new Float32Array(count * 3));
  const weight = look.map(() => new Float32Array(count));
  for (let it = 0; it < 150; it++) {
    for (let k = 0; k < n; k++) {
      const d = drift[k];
      const s = sum[k].fill(0);
      for (let q = 0; q < pairs.length; q += 2) {
        const a = pairs[q] * 3;
        const b = pairs[q + 1] * 3;
        for (let c = 0; c < 3; c++) {
          s[a + c] += HOLD * d[b + c];
          s[b + c] += HOLD * d[a + c];
        }
      }
      for (let p = 0; p < count; p++) weight[k][p] = HOLD * many[p] + REST;
    }
    for (const { a, b, firm, step } of ties)
      for (let p = 0; p < count; p++) {
        if (firm[p] <= 0) continue;
        weight[a][p] += firm[p];
        weight[b][p] += firm[p];
        for (let c = 0; c < 3; c++) {
          const i = p * 3 + c;
          sum[a][i] += firm[p] * (drift[b][i] - step[i]);
          sum[b][i] += firm[p] * (drift[a][i] + step[i]);
        }
      }
    for (let k = 0; k < n; k++) for (let i = 0; i < count * 3; i++) drift[k][i] += 0.9 * (sum[k][i] / weight[k][(i / 3) | 0] - drift[k][i]);
  }
  const all = new Float32Array(nv).fill(1);
  return drift.map((d, k) => {
    const fine = new Float32Array(nv * 3);
    for (let v = 0; v < nv; v++) for (let c = 0; c < 3; c++) fine[v * 3 + c] = d[of[v] * 3 + c];
    // Smooth away the cubes themselves
    const even = smoothOver(fine, 3, all, tri, nv, 24);
    for (let i = 0; i < even.length; i++) even[i] = Math.exp(clamp(even[i], -0.7, 0.7) + overall[k][i % 3]);
    return even;
  });
}

/**
 * Gives every triangle a photo: one that sees it well, with as few joins as possible, and those where both
 * photos show the same. Neighbours pass on what each photo would cost them until it settles.
 */
function choose(lit: Float32Array[], score: Float32Array[], tri: Uint32Array, nv: number, nt: number): Int8Array {
  const n = lit.length;
  // Triangle across each side
  const first = new Int32Array(nv + 1);
  for (let i = 0; i < tri.length; i++) first[tri[i] + 1]++;
  for (let v = 0; v < nv; v++) first[v + 1] += first[v];
  const fill = first.slice();
  const touch = new Int32Array(tri.length);
  for (let i = 0; i < tri.length; i++) touch[fill[tri[i]]++] = i;
  const across = new Int32Array(tri.length).fill(-1);
  for (let i = 0; i < tri.length; i++) {
    const a = tri[i];
    const b = tri[i - (i % 3) + ((i + 1) % 3)];
    for (let q = first[b]; q < first[b + 1]; q++) {
      const j = touch[q];
      if (tri[j - (j % 3) + ((j + 1) % 3)] === a) {
        across[i] = j;
        break;
      }
    }
  }
  const cost = new Float32Array(nt * n);
  for (let t = 0; t < nt; t++) {
    const s = [];
    let best = 0;
    for (let k = 0; k < n; k++) {
      const [a, b, c] = [score[k][tri[t * 3]], score[k][tri[t * 3 + 1]], score[k][tri[t * 3 + 2]]];
      const v = Math.min(a, b, c) > 0 ? (a + b + c) / 3 : 0;
      s.push(v);
      best = Math.max(best, v);
    }
    if (best > 0) for (let k = 0; k < n; k++) cost[t * n + k] = s[k] > 0 ? 1.6 * (1 - s[k] / best) : 12;
  }
  // What a join between photos a and b would cost at a point
  const pair = new Int32Array(n * n);
  let kinds = 0;
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) pair[a * n + b] = pair[b * n + a] = kinds++;
  const differ = new Float32Array(nv * kinds);
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++)
      for (let v = 0; v < nv; v++) {
        let d = 0.5;
        if (score[a][v] > 0 && score[b][v] > 0) {
          d = 0;
          for (let c = 0; c < 3; c++) d += Math.abs(Math.sqrt(lit[a][v * 3 + c]) - Math.sqrt(lit[b][v * 3 + c]));
        }
        differ[v * kinds + pair[a * n + b]] = (0.5 + 5 * Math.min(0.6, d)) / 2;
      }
  const said = new Float32Array(tri.length * n);
  const total = new Float32Array(n);
  const tell = new Float32Array(n);
  // Back and forth over the surface, so news travels far in few rounds
  for (let it = 0; it < 12; it++)
    for (let s = 0; s < nt; s++) {
      const t = it % 2 === 0 ? s : nt - 1 - s;
      for (let k = 0; k < n; k++) total[k] = cost[t * n + k] + said[t * 3 * n + k] + said[(t * 3 + 1) * n + k] + said[(t * 3 + 2) * n + k];
      for (let e = 0; e < 3; e++) {
        const i = t * 3 + e;
        const j = across[i];
        if (j < 0) continue;
        const p = tri[i] * kinds;
        const q = tri[t * 3 + ((e + 1) % 3)] * kinds;
        let least = Infinity;
        for (let k = 0; k < n; k++) {
          let m = total[k] - said[i * n + k];
          for (let l = 0; l < n; l++) {
            if (l === k) continue;
            const other = total[l] - said[i * n + l] + differ[p + pair[l * n + k]] + differ[q + pair[l * n + k]];
            if (other < m) m = other;
          }
          tell[k] = m;
          if (m < least) least = m;
        }
        for (let k = 0; k < n; k++) said[j * n + k] = 0.3 * said[j * n + k] + 0.7 * (tell[k] - least);
      }
    }
  const label = new Int8Array(nt);
  for (let t = 0; t < nt; t++) {
    let least = Infinity;
    for (let k = 0; k < n; k++) {
      const m = cost[t * n + k] + said[t * 3 * n + k] + said[(t * 3 + 1) * n + k] + said[(t * 3 + 2) * n + k];
      if (m < least) {
        least = m;
        label[t] = k;
      }
    }
  }
  return label;
}

/** Spots no photo saw take on the color around them, evenly and without streaks */
function fillUnseen(color: Float32Array, known: Float32Array, own: Float64Array, tri: Uint32Array, nv: number, span: number): void {
  if (!known.some((v) => v === 0)) return;
  const { of, count, pairs } = cubes(own, tri, nv, span / 60);
  const sum = new Float32Array(count * 3);
  const held = new Float32Array(count);
  for (let v = 0; v < nv; v++)
    if (known[v] > 0) {
      held[of[v]] += known[v];
      for (let c = 0; c < 3; c++) sum[of[v] * 3 + c] += known[v] * color[v * 3 + c];
    }
  // Outwards from what is known, then evened out
  const value = new Float32Array(count * 3);
  let set = new Uint8Array(count);
  for (let p = 0; p < count; p++)
    if (held[p] > 0) {
      set[p] = 1;
      for (let c = 0; c < 3; c++) value[p * 3 + c] = sum[p * 3 + c] / held[p];
    }
  const many = new Float32Array(count);
  for (let it = 0; it < 400; it++) {
    sum.fill(0);
    many.fill(0);
    let open = 0;
    for (let q = 0; q < pairs.length; q += 2)
      for (const [a, b] of [[pairs[q], pairs[q + 1]], [pairs[q + 1], pairs[q]]]) {
        if (!set[b]) continue;
        many[a]++;
        for (let c = 0; c < 3; c++) sum[a * 3 + c] += value[b * 3 + c];
      }
    const now = set.slice();
    for (let p = 0; p < count; p++) {
      if (held[p] > 0) continue;
      if (many[p] > 0) {
        now[p] = 1;
        for (let c = 0; c < 3; c++) value[p * 3 + c] = sum[p * 3 + c] / many[p];
      } else open++;
    }
    set = now;
    if (open > 0 && it === 399) break;
  }
  const loose = new Float32Array(nv);
  for (let v = 0; v < nv; v++)
    if (known[v] === 0) {
      loose[v] = 1;
      for (let c = 0; c < 3; c++) color[v * 3 + c] = value[of[v] * 3 + c];
    }
  // Meet the painted part without a step
  const next = new Float32Array(nv * 3);
  const near = new Float32Array(nv);
  for (let it = 0; it < 40; it++) {
    next.fill(0);
    near.fill(0);
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tri[t + e];
        if (loose[a] === 0) continue;
        const b = tri[t + ((e + 1) % 3)];
        near[a]++;
        for (let c = 0; c < 3; c++) next[a * 3 + c] += color[b * 3 + c];
      }
    for (let v = 0; v < nv; v++) if (loose[v] > 0 && near[v] > 0) for (let c = 0; c < 3; c++) color[v * 3 + c] = next[v * 3 + c] / near[v];
  }
}

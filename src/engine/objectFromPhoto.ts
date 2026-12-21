import * as THREE from 'three';
import type { CombinedBuiltGeometryData } from './sceneFusion';
import { sampleDepthColormap, srgbToLinear } from './meshBuilder';
import type { FocusMask } from './focusObject';

/**
 * One photo in, one complete closed object out.
 *
 * The photo rules out a lot: everything outside the outline, and everything in front of the surface
 * the AI measured, is known to be empty. What remains is the item plus the unseen space behind it.
 * Most things are symmetrical, so if the mirror image of a spot is known to be empty, that spot is
 * empty too. Carving with both, down to the table it stands on, leaves a solid whose hidden sides
 * follow from its visible ones; they also borrow their colors from there.
 */
export interface PhotoObjectInput {
  width: number;
  height: number;
  /** Nearness from the AI; larger = nearer */
  nearness: Float32Array;
  /** Nearness value that means "infinitely far" in the same units */
  farValue: number;
  rgb: Uint8ClampedArray;
  mask: FocusMask;
  /** Tangent of half the angle the picture spans, along its longer side */
  tanLong: number;
  /** Where the picture's centre lies relative to the lens axis, in tangents (x right, y up) */
  centre?: [number, number];
  /** Surface the item stands on, as nearness = a + b * x + c * y in pixels */
  table?: [number, number, number] | null;
  /** Brightness of the same picture at higher resolution, for fine surface detail */
  detail?: { width: number; height: number; light: Uint8Array };
}

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

function blur(src: Float32Array, w: number, h: number, times: number): Float32Array {
  let a = src;
  for (let k = 0; k < times; k++) {
    const b = new Float32Array(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        b[i] = (a[x > 0 ? i - 1 : i] + 2 * a[i] + a[x < w - 1 ? i + 1 : i]) / 4;
      }
    const c = new Float32Array(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        c[i] = (b[y > 0 ? i - w : i] + 2 * b[i] + b[y < h - 1 ? i + w : i]) / 4;
      }
    a = c;
  }
  return a;
}

/** Distance to the nearest pixel outside the mask, in pixels. */
function edgeDistance(mask: Uint8Array, w: number, h: number): Float32Array {
  const d = new Float32Array(w * h);
  const R = Math.SQRT2;
  for (let i = 0; i < d.length; i++) d[i] = mask[i] ? 1e6 : 0;
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : d[y * w + x]);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (d[i]) d[i] = Math.min(d[i], at(x - 1, y) + 1, at(x, y - 1) + 1, at(x - 1, y - 1) + R, at(x + 1, y - 1) + R);
    }
  for (let y = h - 1; y >= 0; y--)
    for (let x = w - 1; x >= 0; x--) {
      const i = y * w + x;
      if (d[i]) d[i] = Math.min(d[i], at(x + 1, y) + 1, at(x, y + 1) + 1, at(x + 1, y + 1) + R, at(x - 1, y + 1) + R);
    }
  return d;
}

/**
 * Solves laplacian(u) = -source over free pixels with the others held fixed, coarse to fine.
 * source = 0 stretches a smooth membrane over the gaps; source > 0 inflates it like a balloon.
 */
function relax(fixed: Uint8Array, value: Float32Array, w: number, h: number, source: number): Float32Array {
  let u: Float32Array;
  if (Math.min(w, h) > 20) {
    const W = (w + 1) >> 1;
    const H = (h + 1) >> 1;
    const f = new Uint8Array(W * H);
    const v = new Float32Array(W * H);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        let s = 0;
        let n = 0;
        let free = 0;
        for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
          const X = Math.min(w - 1, x * 2 + a);
          const Y = Math.min(h - 1, y * 2 + b);
          if (fixed[Y * w + X]) {
            s += value[Y * w + X];
            n++;
          } else free++;
        }
        if (n > free || (n > 0 && n === free)) {
          f[y * W + x] = 1;
          v[y * W + x] = s / n;
        }
      }
    const c = relax(f, v, W, H, source * 4);
    u = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const fx = clamp((x - 0.5) / 2, 0, W - 1.001);
        const fy = clamp((y - 0.5) / 2, 0, H - 1.001);
        const i = (fy | 0) * W + (fx | 0);
        const a = fx - (fx | 0);
        const b = fy - (fy | 0);
        u[y * w + x] = (c[i] * (1 - a) + c[i + 1] * a) * (1 - b) + (c[i + W] * (1 - a) + c[i + W + 1] * a) * b;
      }
  } else u = new Float32Array(w * h);
  for (let i = 0; i < u.length; i++) if (fixed[i]) u[i] = value[i];
  const sweeps = Math.min(w, h) > 20 ? 40 : 200;
  for (let k = 0; k < sweeps; k++)
    for (let y = 1; y < h - 1; y++)
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        if (fixed[i]) continue;
        const r = (u[i - 1] + u[i + 1] + u[i - w] + u[i + w] + source) / 4 - u[i];
        u[i] += 1.7 * r;
      }
  return u;
}

/** How a spot on the item maps to its twin: half a turn about the upright axis, or a mirror plane */
interface Twin {
  /** Lying items: the underside repeats the top, mirrored at this height */
  flip?: number;
  turn: boolean;
  /** Direction of the mirror plane's normal, in the ground plane (radians from "toward camera") */
  angle: number;
  /** Where the axis or plane sits, toward the camera from the item's front */
  depth: number;
  /** Sideways position of the axis */
  at: number;
}

export function buildPhotoObject(input: PhotoObjectInput, linearColors = true): CombinedBuiltGeometryData | null {
  const { width: w, height: h, nearness, rgb } = input;
  const size = Math.max(w, h);
  let soft: Float32Array = new Float32Array(w * h);
  for (let y = 2; y < h - 2; y++)
    for (let x = 2; x < w - 2; x++) {
      const X = Math.round((x / (w - 1)) * (input.mask.width - 1));
      const Y = Math.round((y / (h - 1)) * (input.mask.height - 1));
      soft[y * w + x] = input.mask.data[Y * input.mask.width + X];
    }
  soft = blur(soft, w, h, Math.max(2, Math.round(size / 130)));
  const m = new Uint8Array(w * h);
  const off = new Uint8Array(w * h);
  let area = 0;
  let x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (let i = 0; i < m.length; i++)
    if (soft[i] > 0.5) {
      m[i] = 1;
      area++;
      x0 = Math.min(x0, i % w);
      x1 = Math.max(x1, i % w);
      y0 = Math.min(y0, (i / w) | 0);
      y1 = Math.max(y1, (i / w) | 0);
    } else off[i] = 1;
  if (area < 150) return null;
  const far = edgeDistance(m, w, h);
  const out = edgeDistance(off, w, h);
  let widest = 0;
  for (const v of far) widest = Math.max(widest, v);

  // Bottles, cups, vases: an outline that is the same left and right of an upright line. These are round,
  // and being round says far more than the AI can measure through glass or clear plastic.
  let turned: { cx: number; slope: number; half: Float32Array; sink: number; topRow?: number } | null = null;
  if (y1 - y0 > (x1 - x0) * 1.25) {
    const centres: number[] = [];
    const half = new Float32Array(h);
    let solid = 0;
    let boxed = 0;
    for (let y = y0; y <= y1; y++) {
      let l = -1;
      let r = -1;
      for (let x = x0; x <= x1; x++)
        if (m[y * w + x]) {
          if (l < 0) l = x;
          r = x;
          solid++;
        }
      if (l < 0) continue;
      boxed += r - l + 1;
      half[y] = (r - l) / 2 + 0.5;
      centres.push((l + r) / 2);
    }
    // The line may lean a little: phones are rarely held dead level
    const n = centres.length;
    const my = (n - 1) / 2;
    const mc = centres.reduce((s, v) => s + v, 0) / n;
    let num = 0;
    let den = 0;
    centres.forEach((v, i) => {
      num += (i - my) * (v - mc);
      den += (i - my) ** 2;
    });
    const slope = num / den;
    const wander = centres.reduce((s, v, i) => s + Math.abs(v - mc - slope * (i - my)), 0) / n;
    const usual = boxed / n / 2;
    if (wander < usual * 0.1 && Math.abs(slope) < 0.3 && solid > boxed * 0.95) {
      // Seen from above, round ends show as ellipses; how tall their arcs are gives the camera's tilt
      const arc = (from: number, dir: 1 | -1): number => {
        const reach = Math.round((y1 - y0) * 0.16);
        let most = 0;
        for (let k = 0; k <= reach; k++) most = Math.max(most, half[from + dir * k]);
        let k = 0;
        while (k < reach && half[from + dir * k] < most * 0.97) k++;
        return k / most;
      };
      turned = { cx: mc, slope, half, sink: clamp(Math.min(arc(y0, 1), arc(y1, -1)), 0.03, 0.8) };
    }
  }

  // Round, but with something sticking out of it: a carry loop, a latch, a mug's handle. The narrower side
  // of each row gives the round part; whatever falls outside that is built separately.
  const bulky = roundWithExtras(m, w, x0, x1, y0, y1);
  if (bulky) turned = bulky;

  // Depth smears at the outline: trust it a little inside, and continue it outward from there
  const inset = Math.min(widest * 0.35, Math.max(2, size * 0.012));
  const held = new Uint8Array(w * h);
  const seen = new Float32Array(w * h);
  const inside: number[] = [];
  for (let i = 0; i < m.length; i++)
    if (far[i] > inset) {
      held[i] = 1;
      seen[i] = nearness[i];
      inside.push(nearness[i]);
    }
  if (inside.length < 60) return null;
  inside.sort((a, b) => a - b);
  const mid = inside[inside.length >> 1];
  const lowest = inside[Math.floor(inside.length * 0.02)];
  const near = blur(relax(held, seen, w, h, 0), w, h, 2);

  const tanX = w >= h ? input.tanLong : (input.tanLong * w) / h;
  const tanY = w >= h ? (input.tanLong * h) / w : input.tanLong;
  const [ox, oy] = input.centre ?? [0, 0];
  const rayX = (x: number) => ox + ((x / (w - 1)) * 2 - 1) * tanX;
  const rayY = (y: number) => oy + (1 - (y / (h - 1)) * 2) * tanY;
  /** World point of a pixel: the lens is the origin, looking along -z, the item about 1 away */
  const lift = (x: number, y: number, n: number, zero: number, to: THREE.Vector3) => {
    const z = (mid - zero) / Math.max((mid - zero) * 0.12, n - zero);
    return to.set(rayX(x) * z, rayY(y) * z, -z);
  };

  // --- The AI's nearness has an unknown zero point, which decides how deep everything looks. Things on
  // a table have upright sides and level tops, so pick the zero that makes this one most so.
  const table = input.table ?? null;
  const upFor = (zero: number): THREE.Vector3 => {
    if (!table) return new THREE.Vector3(0, 1, 0);
    const cx = (x0 + x1) / 2;
    const r = Math.max(8, (x1 - x0) / 2);
    const q = [[cx - r, y1 - r], [cx + r, y1 - r], [cx, y1 + r * 0.3]].map(([x, y]) =>
      lift(x, y, table[0] + table[1] * x + table[2] * y, zero, new THREE.Vector3())
    );
    const n = q[1].clone().sub(q[0]).cross(q[2].clone().sub(q[0])).normalize();
    if (n.y < 0) n.negate();
    return n;
  };
  const D = Math.max(2, Math.round(size * 0.012));
  const basis = mid - input.farValue;
  // Where this AI's readings usually land when nothing in the photo settles it
  let zero = mid - basis * Math.exp(1.4);
  let up = upFor(zero);
  {
    const hard = Math.min(lowest, mid) - 1e-3;
    let best = 0.3;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), e = new THREE.Vector3();
    const spots: number[] = [];
    for (let y = y0; y < y1; y += 3) for (let x = x0; x < x1; x += 3) if (far[y * w + x] >= inset + D) spots.push(y * w + x);
    for (let k = 0; k <= 27; k++) {
      const z = mid - basis * Math.exp(k * 0.1);
      if (mid - z < (mid - hard) * 1.3) continue;
      const base = upFor(z);
      if (base.y < 0.25) continue;
      const dirs: number[] = [];
      for (const i of spots) {
        const x = i % w;
        const y = (i / w) | 0;
        lift(x - D, y, near[i - D], z, a);
        lift(x + D, y, near[i + D], z, b).sub(a);
        lift(x, y - D, near[i - D * w], z, c);
        lift(x, y + D, near[i + D * w], z, e).sub(c);
        e.cross(b).normalize();
        dirs.push(e.x, e.y, e.z);
      }
      // The table under an item is mostly hidden, so its measured tilt is rough: let the item's own sides
      // and top correct it
      for (let tilt = -6; tilt <= 6; tilt++)
        for (let roll = -2; roll <= 2; roll++) {
          const u = base
            .clone()
            .applyAxisAngle(a.set(1, 0, 0), tilt * 0.06)
            .applyAxisAngle(a.set(0, 0, 1), roll * 0.05);
          let plumb = 0, walls = 0, level = 0, tops = 0;
          for (let i = 0; i < dirs.length; i += 3) {
            const t = Math.abs(dirs[i] * u.x + dirs[i + 1] * u.y + dirs[i + 2] * u.z);
            if (t > 0.75) {
              tops++;
              level += Math.exp(-(((1 - t) / 0.05) ** 2));
            } else {
              walls++;
              plumb += Math.exp(-((t / 0.2) ** 2));
            }
          }
          const n = walls + tops;
          if (walls < n * 0.15) continue;
          const s =
            plumb / walls +
            0.6 * (tops > n * 0.1 ? level / tops : 0.5) -
            0.0006 * (k - 14) ** 2 -
            0.006 * tilt * tilt -
            0.02 * roll * roll;
          if (s > best) {
            best = s;
            zero = z;
            up = u;
          }
        }
    }
  }
  // Tilt is read off flat sides and tops, which a round thing lacks: assume a gentler look down at it
  if (turned) {
    // With the right tilt, every band around it (a label edge, a seam) sits at one height all the way
    // across. Try tilts and keep the one that makes the colors along each ring agree best.
    let s = turned.sink;
    const { cx, half } = turned;
    // A rounded foot looks like a very steep view: then only the rings count
    const rounded = turned.sink > 0.72;
    let least = Infinity;
    for (let k = 1; k <= 26; k++) {
      const t = k * 0.03;
      let odd = 0;
      let all = 0;
      let n = 0;
      for (let y = (turned.topRow ?? y0) + 4; y < y1 - 4; y += 2) {
        const r = half[y];
        if (r < 4) continue;
        const ring: number[][] = [];
        for (let a = -4; a <= 4; a++) {
          const X = Math.round(cx + turned.slope * (y - (y0 + y1) / 2) + r * 0.94 * Math.sin(a * 0.3));
          const Y = Math.round(y + r * t * Math.cos(a * 0.3));
          if (X < 0 || Y < 0 || X >= w || Y >= h || !m[Y * w + X]) break;
          const q = (Y * w + X) * 3;
          ring.push([rgb[q], rgb[q + 1], rgb[q + 2]]);
        }
        if (ring.length < 9) continue;
        for (let c = 0; c < 3; c++) {
          const v = ring.map((o) => o[c]).sort((a, b) => a - b);
          odd += ring.reduce((sum, o) => sum + Math.min(40, Math.abs(o[c] - v[4])), 0);
        }
        all += 27;
        n++;
      }
      if (n < (y1 - y0) * 0.15) continue;
      const score = odd / all + (rounded ? 0.8 * Math.abs(t - 0.48) : 2.5 * Math.abs(t - turned.sink));
      if (score < least) {
        least = score;
        s = t;
      }
    }
    up = new THREE.Vector3(0, Math.sqrt(1 - s * s), s).applyAxisAngle(new THREE.Vector3(0, 0, 1), Math.atan(turned.slope));
  }
  // Something lying on a table lies level. The AI tends to tip long things slightly, so read the true
  // "up" off the item's own broad top, if that comes out close to the table's.
  if (!turned && table) {
    const broad: THREE.Vector3[] = [];
    const a = new THREE.Vector3();
    for (let y = y0; y <= y1; y += 2)
      for (let x = x0; x <= x1; x += 2) if (far[y * w + x] > widest * 0.5) broad.push(lift(x, y, near[y * w + x], zero, new THREE.Vector3()));
    const all: number[] = [];
    let reach = 0;
    for (let y = y0; y <= y1; y += 4)
      for (let x = x0; x <= x1; x += 4)
        if (m[y * w + x]) {
          lift(x, y, near[y * w + x], zero, a);
          all.push(a.dot(up));
          reach = Math.max(reach, a.distanceTo(broad[broad.length >> 1] ?? a));
        }
    all.sort((p, q) => p - q);
    const rise = all[Math.floor(all.length * 0.97)] - all[Math.floor(all.length * 0.03)];
    if (broad.length > 60 && rise < reach * 0.45) {
      // Least-squares plane through the broad top, as height over the table against two level directions
      const u = new THREE.Vector3(1, 0, 0).addScaledVector(up, -up.x).normalize();
      const v = new THREE.Vector3().crossVectors(up, u);
      let use = broad;
      let gx = 0;
      let gy = 0;
      for (let it = 0; it < 6; it++) {
        const o = use.reduce((s2, q) => s2.add(q), new THREE.Vector3()).multiplyScalar(1 / use.length);
        let sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
        for (const q of use) {
          a.copy(q).sub(o);
          const p1 = a.dot(u), p2 = a.dot(v), p3 = a.dot(up);
          sxx += p1 * p1;
          sxy += p1 * p2;
          syy += p2 * p2;
          sxz += p1 * p3;
          syz += p2 * p3;
        }
        const det = sxx * syy - sxy * sxy;
        if (Math.abs(det) < 1e-12) break;
        gx = (sxz * syy - syz * sxy) / det;
        gy = (syz * sxx - sxz * sxy) / det;
        const err = (q: THREE.Vector3) => {
          a.copy(q).sub(o);
          return Math.abs(a.dot(up) - gx * a.dot(u) - gy * a.dot(v));
        };
        const e = broad.map(err).sort((p, q) => p - q);
        const lim = Math.max(1e-5, e[e.length >> 1] * 2.5);
        use = broad.filter((q) => err(q) < lim);
      }
      const tip = Math.atan(Math.hypot(gx, gy));
      if (tip < 0.35) up = up.clone().addScaledVector(u, -gx).addScaledVector(v, -gy).normalize();
    }
  }
  const fwd = new THREE.Vector3(-rayX((x0 + x1) / 2), -rayY((y0 + y1) / 2), 1);
  fwd.addScaledVector(up, -fwd.dot(up)).normalize(); // level, toward the camera
  const side = new THREE.Vector3().crossVectors(up, fwd);

  // --- What the photo says about any point in space: above 0 = known empty (by how much), below = may be solid
  const zAt = new Float32Array(w * h);
  for (let i = 0; i < zAt.length; i++) zAt[i] = (mid - zero) / Math.max((mid - zero) * 0.12, near[i] - zero);
  const tableD = table
    ? lift((x0 + x1) / 2, y1, table[0] + (table[1] * (x0 + x1)) / 2 + table[2] * y1, zero, new THREE.Vector3()).dot(up)
    : -Infinity;
  const bil = (g: Float32Array, u: number, v: number): number => {
    const a = clamp(u, 0, w - 1.001);
    const b = clamp(v, 0, h - 1.001);
    const i = (b | 0) * w + (a | 0);
    const fx = a - (a | 0);
    const fy = b - (b | 0);
    return (g[i] * (1 - fx) + g[i + 1] * fx) * (1 - fy) + (g[i + w] * (1 - fx) + g[i + w + 1] * fx) * fy;
  };
  const signed = new Float32Array(w * h);
  for (let i = 0; i < signed.length; i++) signed[i] = m[i] ? -far[i] + 0.5 : out[i] - 0.5;
  const outline = blur(signed, w, h, 2);
  const pxSize = (2 * input.tanLong) / (size - 1);
  const empty = (x: number, y: number, z: number): number => {
    if (z > -0.05) return 9;
    const u = (((x / -z - ox) / tanX + 1) / 2) * (w - 1);
    const v = ((1 - (y / -z - oy) / tanY) / 2) * (h - 1);
    let s = bil(outline, u, v);
    // Beyond the picture's edge: emptier the farther out
    s += Math.max(0, -u, u - (w - 1)) + Math.max(0, -v, v - (h - 1));
    const rim = s * pxSize * -z;
    const ahead = bil(zAt, u, v) + z; // surface distance minus this distance
    return Math.max(rim, ahead);
  };

  // The item's own frame: x sideways, y up, z toward the camera, starting at its nearest front point
  const pts: THREE.Vector3[] = [];
  const p = new THREE.Vector3();
  let lo = [9, 9, 9], hi = [-9, -9, -9];
  for (let y = y0; y <= y1; y += 2)
    for (let x = x0; x <= x1; x += 2) {
      const i = y * w + x;
      if (far[i] < 1.5) continue;
      p.set(rayX(x), rayY(y), -1).multiplyScalar(zAt[i]);
      const q = new THREE.Vector3(p.dot(side), p.dot(up), p.dot(fwd));
      pts.push(q);
    }
  let axis: { x: number; z: number; bottom: number; top: number; radius: (b: number) => number } | null = null;
  if (turned) {
    const { cx, half } = turned;
    const start = new THREE.Vector3(rayX(cx), rayY((y0 + y1) / 2), -1);
    const ax = start.dot(side);
    const az = start.dot(fwd);
    const sink = Math.max(0, up.z); // how much the camera looks down
    const toOwn = (a: number, b: number, c: number) =>
      p.set(side.x * a + up.x * b + fwd.x * c, side.y * a + up.y * b + fwd.y * c, side.z * a + up.z * b + fwd.z * c);
    const rowOf = (b: number): [number, number] => {
      toOwn(ax, b, az);
      return [((1 - (p.y / -p.z - oy) / tanY) / 2) * (h - 1), -p.z];
    };
    // Looking down on it, the outline's ends are the near and far rims of round ends, not the axis itself
    const footR = Math.max(...half.slice(Math.max(y0, y1 - Math.round((y1 - y0) * 0.12)), y1 + 1));
    const headR = Math.max(...half.slice(y0, y0 + Math.max(2, Math.round((y1 - y0) * 0.05))));
    const lastRow = y1 - footR * sink;
    const firstRow = turned.topRow ?? y0 + headR * sink;
    const find = (row: number, at: (b: number) => number = (b) => rowOf(b)[0]): number => {
      let a = start.dot(up) - 2;
      let b = start.dot(up) + 2;
      for (let k = 0; k < 40; k++) {
        const c = (a + b) / 2;
        if (at(c) > row) a = c;
        else b = c;
      }
      return (a + b) / 2;
    };
    const smooth = blur(half, 1, h, 2);
    axis = {
      x: ax,
      z: az,
      // The lowest thing in view is the near edge of the foot, which is closer than the axis and so looks lower
      bottom: find(y1, (b) => {
        const z = az + footR * pxSize * rowOf(b)[1];
        toOwn(ax, b, z);
        return ((1 - (p.y / -p.z - oy) / tanY) / 2) * (h - 1);
      }),
      top: find(firstRow),
      radius: (b) => {
        const [row, dist] = rowOf(b);
        const y = clamp(Math.round(row), y0 + 1, y1 - 1);
        const r = row > lastRow - footR * 0.25 * sink ? Math.max(smooth[y], footR * 0.97) : smooth[y];
        return r * pxSize * dist;
      },
    };
    pts.length = 0;
    let most = 0;
    for (let k = 0; k <= 60; k++) most = Math.max(most, axis.radius(axis.bottom + ((axis.top - axis.bottom) * k) / 60));
    for (const a of [-1, 1]) for (const b of [axis.bottom, axis.top]) for (const c of [-1, 1]) pts.push(new THREE.Vector3(ax + a * most, b, az + c * most));
    if (turned.topRow !== undefined)
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++)
          if (m[y * w + x]) {
            // Where the pixel meets the upright plane through the middle
            p.set(rayX(x), rayY(y), -1);
            const t = az / p.dot(fwd);
            const q = new THREE.Vector3(p.dot(side) * t, p.dot(up) * t, az);
            if (q.y > axis.bottom && (q.y > axis.top || Math.abs(q.x - ax) > most)) pts.push(q);
          }
  }
  for (let c = 0; c < 3; c++) {
    const v = pts.map((q) => q.getComponent(c)).sort((a, b) => a - b);
    lo[c] = v[axis ? 0 : Math.floor(v.length * 0.004)];
    hi[c] = v[axis ? v.length - 1 : Math.floor(v.length * 0.996)];
  }
  const floorY = axis ? axis.bottom : table ? Math.min(lo[1] + (hi[1] - lo[1]) * 0.12, Math.max(tableD, lo[1] - (hi[1] - lo[1]) * 0.15)) : -Infinity;
  const wide = hi[0] - lo[0];
  const tall = hi[1] - lo[1];
  const midX = (lo[0] + hi[0]) / 2;
  const toWorld = (a: number, b: number, c: number) =>
    p.set(side.x * a + up.x * b + fwd.x * c, side.y * a + up.y * b + fwd.y * c, side.z * a + up.z * b + fwd.z * c);
  const emptyAt = (a: number, b: number, c: number): number => {
    toWorld(a, b, c);
    return empty(p.x, p.y, p.z);
  };
  const twinOf = (t: Twin, a: number, b: number, c: number, to: number[]) => {
    if (t.flip !== undefined) {
      to[0] = a;
      to[1] = 2 * t.flip - b;
      to[2] = c;
      return;
    }
    const cz = hi[2] - t.depth;
    if (t.turn) {
      to[0] = 2 * t.at - a;
      to[1] = b;
      to[2] = 2 * cz - c;
      return;
    }
    const nx = Math.sin(t.angle);
    const nz = Math.cos(t.angle);
    const d = 2 * ((a - t.at) * nx + (c - cz) * nz);
    to[0] = a - d * nx;
    to[1] = b;
    to[2] = c - d * nz;
  };

  // --- Lying flat: a knife, a key, a pen, a phone. What shows is the top; it is as thick as it rises above
  // the table, and the underside repeats the top.
  const deep = hi[2] - lo[2];
  const lying = !axis && table !== null && tall < 0.42 * Math.max(wide, deep);

  // --- Which symmetry explains the photo? The visible surface must survive its own mirror image, and
  // among those that manage, the most compact solid wins.
  let twin: Twin = { turn: true, angle: 0, depth: wide / 2, at: midX };
  if (lying) {
    // Ends count: a blade tip is a tiny share of the points but very much part of the item
    for (const c of [0, 2]) {
      lo[c] = Math.min(...pts.map((q) => q.getComponent(c)));
      hi[c] = Math.max(...pts.map((q) => q.getComponent(c)));
    }
  }
  if (lying) twin = { turn: true, angle: 0, depth: 0, at: midX, flip: floorY + tall / 2 };
  else if (axis) twin = { turn: true, angle: 0, depth: hi[2] - axis.z, at: axis.x };
  else {
    const step = Math.max(1, Math.floor(pts.length / 500));
    const some = pts.filter((_, i) => i % step === 0);
    const reachZ = Math.max(wide, hi[2] - lo[2]);
    const N = 22;
    const cell = Math.max(wide, tall) / N;
    const open: number[][] = [];
    // Spots the photo leaves open, as a coarse cloud behind the visible surface
    for (let a = lo[0] + cell / 2; a < hi[0]; a += cell)
      for (let b = Math.max(lo[1], floorY) + cell / 2; b < hi[1]; b += cell)
        for (let c = hi[2] - reachZ * 2.4; c < hi[2]; c += cell) if (emptyAt(a, b, c) < 0) open.push([a, b, c]);
    const to = [0, 0, 0];
    const ideal = area * pxSize * pxSize * Math.min(wide, tall) * 0.8;
    let best = Infinity;
    const tryTwin = (t: Twin) => {
      let clash = 0;
      for (const q of some) {
        twinOf(t, q.x, q.y, q.z, to);
        clash += Math.min(1, Math.max(0, emptyAt(to[0], to[1], to[2]) - wide * 0.025) / (wide * 0.1));
      }
      clash /= some.length;
      let vol = 0;
      for (const o of open) {
        twinOf(t, o[0], o[1], o[2], to);
        if (emptyAt(to[0], to[1], to[2]) < 0) vol++;
      }
      const bulk = (vol * cell ** 3) / ideal;
      const s = clash * 3 + 0.4 * bulk + (bulk < 0.35 ? (0.35 - bulk) * 3 : 0) + (t.turn ? 0 : 0.15 + 0.15 * Math.abs(t.angle));
      if (s < best) {
        best = s;
        twin = t;
      }
    };
    for (let k = 0; k < 16; k++) {
      const depth = wide * 0.15 + (Math.max(reachZ, wide * 0.5) * 1.05 * k) / 15;
      for (const s of [-0.06, 0, 0.06]) tryTwin({ turn: true, angle: 0, depth, at: midX + s * wide });
      for (let a = -4; a <= 4; a++) tryTwin({ turn: false, angle: a * 0.24, depth, at: midX });
    }
    const first = { ...twin };
    for (const dd of [-0.04, -0.02, 0, 0.02, 0.04])
      for (const ds of [-0.03, 0, 0.03])
        for (const da of first.turn ? [0] : [-0.12, 0, 0.12])
          tryTwin({ turn: first.turn, depth: first.depth + wide * dd, angle: first.angle + da, at: first.at + ds * wide });
  }

  // Parts the symmetry can't explain (a spout, a handle) still exist: keep the visible surface, about as
  // thick as it is wide, whatever its twin says
  const balloon = relax(off, new Float32Array(w * h), w, h, 3);
  for (let i = 0; i < balloon.length; i++) balloon[i] = Math.sqrt(Math.max(0, balloon[i]));
  const shell = (): number => {
    const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
    const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
    return -p.z - bil(zAt, u, v) - bil(balloon, u, v) * pxSize * 1.25 * -p.z;
  };

  // --- What sticks out of a round item stands in the upright plane through its middle, as thick as it is wide
  let extra: { reach: Float32Array; thick: Float32Array } | null = null;
  if (axis && turned?.topRow !== undefined) {
    const { x: ax, z: az, bottom, top, radius } = axis;
    let most = 0;
    for (let k = 0; k <= 40; k++) most = Math.max(most, radius(bottom + ((top - bottom) * k) / 40));
    const loose = new Uint8Array(w * h);
    const eyeUp = new THREE.Vector3();
    for (let i = 0; i < loose.length; i++) {
      if (!m[i]) continue;
      p.set(rayX(i % w), rayY((i / w) | 0), -1);
      eyeUp.set(p.dot(side), p.dot(up), p.dot(fwd));
      const mid = (ax * eyeUp.x + az * eyeUp.z) / (eyeUp.x ** 2 + eyeUp.z ** 2);
      const half = (most * 1.05) / Math.hypot(eyeUp.x, eyeUp.z);
      let least = 9;
      for (let k = 0; k <= 48 && least > 0; k++) {
        const t = mid + half * (k / 24 - 1);
        const b = eyeUp.y * t;
        least = Math.min(least, Math.max(Math.hypot(eyeUp.x * t - ax, eyeUp.z * t - az) - radius(b), bottom - b, b - top));
      }
      if (least > 2.5 * pxSize) loose[i] = 1;
    }
    // Something standing behind it is not part of it: cut where the distance jumps, then keep only what
    // still touches the round part
    const solid = m.map((v, i) => (v && !loose[i] ? 1 : 0));
    const body = edgeDistance(solid.map((v) => (v ? 0 : 1)), w, h);
    for (let y = 3; y < h - 3; y++)
      for (let x = 3; x < w - 3; x++) {
        const i = y * w + x;
        if (loose[i] && Math.max(Math.abs(near[i - 3] - near[i + 3]), Math.abs(near[i - 3 * w] - near[i + 3 * w])) > 0.13 * mid) loose[i] = 2;
      }
    // The jump fades right at the outline, so carry each cut on to the edge
    const cut = edgeDistance(loose.map((v) => (v === 2 ? 0 : 1)), w, h);
    for (let i = 0; i < loose.length; i++) if (loose[i] && cut[i] <= 5) loose[i] = 2;
    const joined = new Uint8Array(w * h);
    const open: number[] = [];
    for (let i = 0; i < joined.length; i++)
      if (loose[i] === 1 && body[i] <= 4) {
        joined[i] = 1;
        open.push(i);
      }
    for (let i = open.pop(); i !== undefined; i = open.pop())
      for (const j of [i - 1, i + 1, i - w, i + w])
        if (loose[j] === 1 && !joined[j]) {
          joined[j] = 1;
          open.push(j);
        }
    // Give the kept side its half of the cut back
    const back = edgeDistance(joined.map((v) => (v ? 0 : 1)), w, h);
    const neighbour = loose.slice();
    for (let i = 0; i < loose.length; i++) loose[i] = joined[i] || (loose[i] === 2 && back[i] <= 7) ? 1 : 0;
    // Slivers along the outline are just rounding; a real part is thick somewhere
    const depth = edgeDistance(loose, w, h);
    const seeds: number[] = [];
    const thickEnough = Math.max(3, (x1 - x0) * 0.022);
    for (let i = 0; i < depth.length; i++) if (depth[i] >= thickEnough) seeds.push(i);
    const part = new Uint8Array(w * h);
    for (const i of seeds) part[i] = 1;
    for (let i = seeds.pop(); i !== undefined; i = seeds.pop())
      for (const j of [i - 1, i + 1, i - w, i + w])
        if (loose[j] && !part[j]) {
          part[j] = 1;
          seeds.push(j);
        }
    const count = part.reduce((sum, v) => sum + v, 0);
    if (count > area * 0.004) {
      // Root it in the body, so the two grow together
      // What stands on top starts in the middle of it, which the photo shows lower than its far rim
      const base = Math.min(h - 1, Math.round(turned.topRow + (x1 - x0) * 0.03));
      for (let x = x0; x <= x1; x++) {
        let on = false;
        for (let y = y0; y <= base; y++) {
          const i = y * w + x;
          if (part[i]) on = true;
          else if (on && m[i]) part[i] = 1;
        }
      }
      const away = edgeDistance(part.map((v) => (v ? 0 : 1)), w, h);
      const root = (x1 - x0) * 0.05;
      const both = new Uint8Array(w * h);
      for (let i = 0; i < both.length; i++) both[i] = m[i] && away[i] <= root && (part[i] || !neighbour[i]) ? 1 : 0;
      const gone = both.map((v) => (v ? 0 : 1));
      const inn = edgeDistance(both, w, h);
      const ex = edgeDistance(gone, w, h);
      const reach = new Float32Array(w * h);
      for (let i = 0; i < reach.length; i++) reach[i] = both[i] ? 0.5 - inn[i] : ex[i] - 0.5;
      const thick = relax(gone, new Float32Array(w * h), w, h, 3);
      for (let i = 0; i < thick.length; i++) thick[i] = Math.min(Math.sqrt(Math.max(0, thick[i])), (x1 - x0) * 0.16);
      extra = { reach: blur(reach, w, h, 2), thick: blur(thick, w, h, 2) };
    }
  }
  const extraAt = (a: number, b: number, c: number): number => {
    if (!extra || !axis) return 9;
    // Same outline from front and back: look the spot up where it meets the middle plane
    toWorld(a, b, axis.z);
    const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
    const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
    const k = pxSize * -p.z;
    const past = Math.max(0, -u, u - (w - 1), -v, v - (h - 1));
    return Math.max((bil(extra.reach, u, v) + past) * k, Math.abs(c - axis.z) - bil(extra.thick, u, v) * k);
  };

  // --- Carve the solid on a fine grid
  const to = [0, 0, 0];
  const cz = hi[2] - twin.depth;
  let zMin = lying ? lo[2] : cz, zMax = hi[2];
  if (!lying) for (const q of pts) {
    twinOf(twin, q.x, q.y, q.z, to);
    zMin = Math.min(zMin, q.z, to[2]);
    zMax = Math.max(zMax, to[2]);
  }
  zMax = Math.min(zMax, hi[2] + wide * 0.1);
  zMin = Math.max(zMin, hi[2] - Math.max(wide, hi[2] - lo[2]) * 2.4);
  const span = Math.max(wide, tall, zMax - zMin);
  // Lying things are shallow, so the same effort buys a much finer grid
  const g = lying ? span / 300 : span / 150;
  const pad = 4;
  const gx0 = Math.min(lo[0], 2 * twin.at - hi[0]) - pad * g;
  const gy0 = Math.max(lo[1], floorY) - pad * g;
  const gz0 = zMin - pad * g;
  const nx = Math.ceil((Math.max(hi[0], 2 * twin.at - lo[0]) + pad * g - gx0) / g) + 1;
  const ny = Math.ceil((hi[1] + pad * g - gy0) / g) + 1;
  const nz = Math.ceil((zMax + pad * g - gz0) / g) + 1;
  // A level top with nothing but hidden space all the way down to the table is the roof of a solid block:
  // a jar lid, a box, a tin. Its walls then simply follow the edge of that top.
  const roof = new Uint8Array(nx * nz);
  let roofArea = 0;
  for (let k = 1; k < nz - 1; k++)
    for (let i = 1; i < nx - 1; i++) {
      const a = gx0 + i * g;
      const c = gz0 + k * g;
      let top = -1;
      let clear = true;
      for (let j = ny - 2; j >= 1; j--) {
        const b = gy0 + j * g;
        if (b < floorY + 2 * g) break;
        const e = emptyAt(a, b, c);
        if (top < 0) {
          if (e >= 0) continue;
          const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
          const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
          if (bil(outline, u, v) > -1.5) break;
          top = j;
        } else if (e > 0.5 * g) {
          clear = false;
          break;
        }
      }
      if (top > 0 && clear && gy0 + top * g > floorY + tall * 0.25) {
        roof[k * nx + i] = 1;
        roofArea++;
      }
    }
  const block = !axis && !lying && table !== null && tall < wide * 1.35 && roofArea * g * g > 0.4 * wide * wide;
  let walls = new Float32Array(nx * nz);
  let behind = -Infinity;
  if (block) {
    let a = 0;
    let c = 0;
    for (let i = 0; i < roof.length; i++)
      if (roof[i]) {
        a += i % nx;
        c += (i / nx) | 0;
      }
    behind = gz0 + (c / roofArea) * g;
    twin = { turn: true, angle: 0, depth: hi[2] - behind, at: gx0 + (a / roofArea) * g };
    const inn = edgeDistance(roof, nx, nz);
    const ex = edgeDistance(roof.map((v) => (v ? 0 : 1)), nx, nz);
    for (let i = 0; i < walls.length; i++) walls[i] = (roof[i] ? 0.5 - inn[i] : ex[i] - 0.5) * g - 1.2 * g;
    walls = blur(walls, nx, nz, 6) as Float32Array<ArrayBuffer>;
  }
  // Height of the top and of the underside over the table, for lying things
  const crest = new Float32Array(nx * nz);
  let under = new Float32Array(nx * nz);
  let edge = new Float32Array(nx * nz);
  const flat = new Uint8Array(nx * nz);
  if (lying) {
    const on = new Uint8Array(nx * nz);
    for (let k = 0; k < nz; k++)
      for (let i = 0; i < nx; i++) {
        const a = gx0 + i * g;
        const c = gz0 + k * g;
        for (let j = ny - 1; j >= 0; j--) {
          const b = gy0 + j * g;
          if (b < floorY) break;
          if (emptyAt(a, b, c) >= 0) continue;
          const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
          const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
          // Entering through the outline means this is only the unseen space behind the item
          if (bil(outline, u, v) > -1.2) break;
          on[k * nx + i] = 1;
          crest[k * nx + i] = b - floorY;
          break;
        }
      }
    const heights: number[] = [];
    for (let i = 0; i < on.length; i++) if (on[i]) heights.push(crest[i]);
    heights.sort((a, b) => a - b);
    const body = heights[Math.floor(heights.length * 0.85)] ?? tall;
    twin = { ...twin, flip: floorY + body / 2 };
    // A part held clearly lower than the main body, and level (an open blade), is a thin piece in mid-air
    const R = Math.max(2, Math.round(nx * 0.008));
    const level = new Uint8Array(nx * nz);
    for (let k = R; k < nz - R; k++)
      for (let i = R; i < nx - R; i++) {
        const q = k * nx + i;
        if (!on[q] || !on[q - R] || !on[q + R] || !on[q - R * nx] || !on[q + R * nx]) continue;
        const rise = Math.max(Math.abs(crest[q + R] - crest[q - R]), Math.abs(crest[q + R * nx] - crest[q - R * nx])) / (2 * R * g);
        if (rise < 0.55 && crest[q] > body * 0.22 && crest[q] < body * 0.8) level[q] = 1;
      }
    const inn = edgeDistance(on, nx, nz);
    const own = edgeDistance(level, nx, nz);
    const thin = new Uint8Array(nx * nz);
    let widestThin = 0;
    for (let i = 0; i < own.length; i++) widestThin = Math.max(widestThin, own[i]);
    if (widestThin > nx * 0.012) {
      // Spread each level patch back out to its own edges
      let front: number[] = [];
      for (let i = 0; i < own.length; i++) if (own[i] > Math.max(2, widestThin * 0.45)) front.push(i);
      for (const i of front) thin[i] = 1;
      for (let step = 0; step < widestThin * 1.6 + R * 2; step++) {
        const next: number[] = [];
        for (const i of front)
          for (const j of [i - 1, i + 1, i - nx, i + nx])
            if (on[j] && !thin[j] && crest[j] < body * 0.82 && Math.abs(crest[j] - crest[i]) < g * 1.6) {
              thin[j] = 1;
              next.push(j);
            }
        front = next;
      }
    }
    // Blades are flat: depth always sags toward an outline, so true each thin piece up to its own plane
    {
      const piece = new Uint8Array(nx * nz);
      let onN = 0;
      for (const v of on) onN += v;
      for (let s0 = 0; s0 < thin.length; s0++) {
        if (!thin[s0] || piece[s0]) continue;
        const cells = [s0];
        piece[s0] = 1;
        for (let q = 0; q < cells.length; q++)
          for (const j of [cells[q] - 1, cells[q] + 1, cells[q] - nx, cells[q] + nx])
            if (thin[j] && !piece[j]) {
              piece[j] = 1;
              cells.push(j);
            }
        // A blade sticks out: it meets the body only along a narrow neck. A low corner of the body itself
        // (a rounded end) meets it across its whole width.
        let touch = 0;
        let rimN = 0;
        for (const q of cells)
          for (const j of [q - 1, q + 1, q - nx, q + nx]) {
            if (thin[j]) continue;
            if (on[j]) touch++;
            else rimN++;
          }
        if (touch > (touch + rimN) * 0.5 || cells.length < onN * 0.04) {
          for (const q of cells) thin[q] = 0;
          continue;
        }
        let core = cells.filter((q) => level[q] && inn[q] > Math.min(R + 1, widestThin * 0.5));
        if (core.length < 40) continue;
        let plane = [0, 0, 0];
        for (let it = 0; it < 5; it++) {
          let n0 = 0, mx = 0, mz = 0, mh = 0;
          for (const q of core) {
            n0++;
            mx += q % nx;
            mz += (q / nx) | 0;
            mh += crest[q];
          }
          mx /= n0;
          mz /= n0;
          mh /= n0;
          let xx = 0, xz = 0, zz = 0, xh = 0, zh = 0;
          for (const q of core) {
            const x = (q % nx) - mx;
            const z = ((q / nx) | 0) - mz;
            const v = crest[q] - mh;
            xx += x * x;
            xz += x * z;
            zz += z * z;
            xh += x * v;
            zh += z * v;
          }
          const det = xx * zz - xz * xz || 1;
          const sx = (xh * zz - zh * xz) / det;
          const sz = (zh * xx - xh * xz) / det;
          plane = [mh - sx * mx - sz * mz, sx, sz];
          const err = (q: number) => Math.abs(crest[q] - plane[0] - sx * (q % nx) - sz * ((q / nx) | 0));
          const e = core.map(err).sort((p1, p2) => p1 - p2);
          const lim = Math.max(g * 0.3, e[e.length >> 1] * 2.2);
          core = core.filter((q) => err(q) < lim);
          if (core.length < 40) break;
        }
        for (const q of cells) {
          const v = plane[0] + plane[1] * (q % nx) + plane[2] * ((q / nx) | 0);
          // Where it runs up into the body, leave the real shape alone
          if (crest[q] > v + 2.5 * g) continue;
          crest[q] = clamp(v, g, body);
          flat[q] = 1;
        }
        // Carry the plane a little past the rim, so the photo's own smooth outline can do the cutting
        let ring = cells.filter((q) => flat[q]);
        for (let step = 0; step < 6; step++) {
          const next: number[] = [];
          for (const q of ring)
            for (const j of [q - 1, q + 1, q - nx, q + nx]) {
              if (j < 0 || j >= on.length || on[j] || flat[j]) continue;
              flat[j] = 1;
              crest[j] = clamp(plane[0] + plane[1] * (j % nx) + plane[2] * ((j / nx) | 0), g, body);
              under[j] = crest[j] - 2.6 * g;
              next.push(j);
            }
          ring = next;
        }
      }
    }
    for (let i = 0; i < on.length; i++) {
      if (!on[i]) continue;
      if (!thin[i]) {
        // The body's lower edge is rounded like its upper one
        const r = body * 0.4;
        const d = 1 - Math.min(1, (inn[i] * g) / r);
        under[i] = Math.min(crest[i] * 0.5, r * (1 - Math.sqrt(Math.max(0, 1 - d * d))));
        continue;
      }
      // Thickest along the spine, a fine edge at the rim
      const t = Math.max(2.6 * g, Math.min(crest[i], widestThin * g * 0.24, 2 * g + inn[i] * g * 0.2));
      under[i] = crest[i] - t;
    }
    const ex = edgeDistance(on.map((v) => (v ? 0 : 1)), nx, nz);
    for (let i = 0; i < edge.length; i++) edge[i] = (on[i] ? 0.5 - inn[i] : ex[i] - 0.5) * g - 0.8 * g;
    edge = blur(edge, nx, nz, 5) as Float32Array<ArrayBuffer>;
    for (let i = 0; i < edge.length; i++) {
      if (!flat[i]) continue;
      toWorld(gx0 + (i % nx) * g, floorY + crest[i], gz0 + ((i / nx) | 0) * g);
      const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
      const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
      edge[i] = (bil(outline, u, v) + 1) * pxSize * -p.z;
    }
    under = blur(under, nx, nz, 1) as Float32Array<ArrayBuffer>;
  }
  let field: Float32Array = new Float32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const a = gx0 + i * g;
        const b = gy0 + j * g;
        const c = gz0 + k * g;
        let f = axis
          ? Math.min(Math.max(Math.hypot(a - axis.x, c - axis.z) - axis.radius(b), axis.bottom - b, b - axis.top), extraAt(a, b, c))
          : Math.max(emptyAt(a, b, c), floorY - b);
        if (lying && flat[k * nx + i]) f = Math.max(edge[k * nx + i], b - floorY - crest[k * nx + i], floorY + under[k * nx + i] - b);
        else if (lying) f = Math.max(f, edge[k * nx + i], floorY + under[k * nx + i] - b);
        else if (!axis && f < 4 * g) {
          toWorld(a, b, c);
          const keep = block && c < behind + 0.1 * wide ? 9 : shell();
          twinOf(twin, a, b, c, to);
          f = Math.max(f, Math.min(keep, block ? walls[k * nx + i] : emptyAt(to[0], to[1], to[2])));
        }
        if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) f = Math.max(f, g);
        field[(k * ny + j) * nx + i] = clamp(f, -4 * g, 4 * g);
      }
  // Creases where two carvings meet are sharper than real edges: soften them slightly
  for (let pass = 0; pass < (lying ? 1 : 2); pass++)
    for (const [stride, count] of [[1, nx], [nx, ny], [nx * ny, nz]] as const) {
      const src = field;
      const dst = src.slice();
      for (let i = 0; i < src.length; i++) {
        const at = ((i / stride) | 0) % count;
        if (at > 0 && at < count - 1) dst[i] = (src[i - stride] + 2 * src[i] + src[i + stride]) / 4;
      }
      field = dst;
    }

  const coarse = surfaceOf(field, nx, ny, nz);
  // Fine carving needs points closer together than the solid itself does
  const skin = input.detail && coarse.tri.length < 450000 ? finer(coarse) : coarse;
  if (skin.tri.length < 300) return null;
  const tri = biggestPiece(skin.tri, skin.pos.length / 3, lying ? 0.02 : 0.15);
  const nv = skin.pos.length / 3;
  const own = new Float64Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    own[i * 3] = gx0 + skin.pos[i * 3] * g;
    own[i * 3 + 1] = gy0 + skin.pos[i * 3 + 1] * g;
    own[i * 3 + 2] = gz0 + skin.pos[i * 3 + 2] * g;
  }
  fair(own, tri, nv, 5);
  const nor = new Float32Array(nv * 3);
  {
    const A = new THREE.Vector3(), B = new THREE.Vector3(), C = new THREE.Vector3();
    for (let t = 0; t < tri.length; t += 3) {
      A.fromArray(own, tri[t] * 3);
      B.fromArray(own, tri[t + 1] * 3).sub(A);
      C.fromArray(own, tri[t + 2] * 3).sub(A);
      B.cross(C);
      for (let e = 0; e < 3; e++) {
        nor[tri[t + e] * 3] += B.x;
        nor[tri[t + e] * 3 + 1] += B.y;
        nor[tri[t + e] * 3 + 2] += B.z;
      }
    }
    for (let i = 0; i < nor.length; i += 3) {
      const l = Math.hypot(nor[i], nor[i + 1], nor[i + 2]) || 1;
      nor[i] /= l;
      nor[i + 1] /= l;
      nor[i + 2] /= l;
    }
  }

  // A front-to-back mirror meets itself exactly where the visible half ends, so no seam shows
  if (!lying && (axis || block)) twin = { ...twin, turn: false, angle: 0 };

  // --- Color. A spot the camera saw uses its own pixel; a hidden one uses its twin's
  const eye = [0, 0, 0]; // the lens is the origin of both frames
  const uvOf = (a: number, b: number, c: number): [number, number] => {
    toWorld(a, b, c);
    return [(((p.x / -p.z - ox) / tanX + 1) / 2) * (w - 1), ((1 - (p.y / -p.z - oy) / tanY) / 2) * (h - 1)];
  };
  const facing = (a: number, b: number, c: number, na: number, nb: number, nc: number): number => {
    const l = Math.hypot(a, b, c);
    const cos = ((eye[0] - a) * na + (eye[1] - b) * nb + (eye[2] - c) * nc) / l;
    if (cos <= 0.02) return cos - 1;
    if (axis) {
      // Behind a loop or handle the photo shows the loop, not this spot
      if (extra && c < axis.z - g && b <= axis.top + g) {
        toWorld(a, b, c);
        const u = ((p.x / -p.z - ox) / tanX + 1) * 0.5 * (w - 1);
        const v = (1 - (p.y / -p.z - oy) / tanY) * 0.5 * (h - 1);
        if (bil(extra.reach, u, v) < 1.5) return -0.6;
      }
      return cos;
    }
    const e = emptyAt(a, b, c);
    return e > -span * 0.02 ? cos : cos * 0.2 - 0.5;
  };
  const seenAt = [new Float32Array(nv), new Float32Array(nv)];
  for (let i = 0; i < nv; i++) {
    const [a, b, c] = [own[i * 3], own[i * 3 + 1], own[i * 3 + 2]];
    const [na, nb, nc] = [nor[i * 3], nor[i * 3 + 1], nor[i * 3 + 2]];
    // On a lying item only the underside should borrow: anything facing up or sideways has its own pixel
    seenAt[0][i] = facing(a, b, c, na, nb, nc) + (lying ? (nb > -0.35 ? 1.5 : 0) : 0.12);
    twinOf(twin, a, b, c, to);
    const q = [...to];
    twinOf(twin, a + na, b + nb, c + nc, to);
    seenAt[1][i] = facing(q[0], q[1], q[2], to[0] - q[0], to[1] - q[1], to[2] - q[2]);
  }
  const nt = tri.length / 3;
  let label = new Uint8Array(nt);
  for (let t = 0; t < nt; t++) {
    const s = [0, 1].map((k) => seenAt[k][tri[t * 3]] + seenAt[k][tri[t * 3 + 1]] + seenAt[k][tri[t * 3 + 2]]);
    label[t] = s[1] > s[0] ? 1 : 0;
    if (Math.max(s[0], s[1]) <= 0.15) label[t] = 2;
  }
  // Spots that neither the camera nor its mirror image saw continue whatever surrounds them
  for (let it = 0; it < 200; it++) {
    const near = new Uint8Array(nv).fill(2);
    let left = 0;
    for (let t = 0; t < nt; t++) if (label[t] < 2) for (let e = 0; e < 3; e++) near[tri[t * 3 + e]] = label[t];
    for (let t = 0; t < nt; t++)
      if (label[t] === 2) {
        const v = [0, 1, 2].map((e) => near[tri[t * 3 + e]]).find((k) => k < 2);
        if (v !== undefined) label[t] = v;
        else left++;
      }
    if (left === 0) break;
  }
  label = label.map((v) => (v === 2 ? 0 : v));
  // Let neighbours vote so each source covers one clean area
  for (let it = 0; it < 40; it++) {
    const vote = new Float32Array(nv);
    const total = new Float32Array(nv);
    for (let t = 0; t < nt; t++)
      for (let e = 0; e < 3; e++) {
        vote[tri[t * 3 + e]] += label[t];
        total[tri[t * 3 + e]]++;
      }
    label = label.map((_, t) => {
      let v = 0;
      let n = 0;
      for (let e = 0; e < 3; e++) {
        v += vote[tri[t * 3 + e]];
        n += total[tri[t * 3 + e]];
      }
      return v * 2 > n ? 1 : 0;
    });
  }

  // --- Round sides. Near its outline a round item shows only a few, badly stretched pixels, so its sides and
  // back get a skin of their own: the photo carried on a little way, then the item's own plain color.
  const toEye = axis ? Math.atan2(-axis.x, -axis.z) : 0;
  const turnOf = (a: number, c: number): number => {
    if (!axis) return 0;
    const d = Math.atan2(a - axis.x, c - axis.z) - toEye;
    return d - 2 * Math.PI * Math.round(d / (2 * Math.PI));
  };
  const wrap = axis ? wrapSkin(axis, toEye, uvOf, rgb, far, w, h, pxSize) : null;
  if (axis && wrap) {
    const onBody = (v: number): boolean => {
      const [a, b, c] = [own[v * 3], own[v * 3 + 1], own[v * 3 + 2]];
      const off = Math.hypot(a - axis.x, c - axis.z) - axis.radius(b);
      // On the wall itself: not on a handle, and not in the crease where one meets the lid
      return !extra || b < axis.bottom + 4 * g || Math.abs(off) < 2.5 * g;
    };
    for (let t = 0; t < nt; t++) {
      let turn = 0;
      let rise = 0;
      let body = true;
      for (let e = 0; e < 3; e++) {
        const v = tri[t * 3 + e];
        turn = Math.max(turn, Math.abs(turnOf(own[v * 3], own[v * 3 + 2])));
        rise += nor[v * 3 + 1] / 3;
        body = body && onBody(v) && own[v * 3 + 1] < axis.top + 2 * g;
      }
      if (!body) continue;
      if (rise < -0.75) label[t] = 3;
      else if (rise < 0.8 && turn > WRAP_FROM) label[t] = 2;
    }
  }

  const pull = Math.max(2, size * 0.012);
  /** For every pixel, the nearest one safely inside the item: colors at the outline are mixed with the background */
  const safe = new Int32Array(w * h).fill(-1);
  {
    let ring: number[] = [];
    for (let i = 0; i < safe.length; i++)
      if (far[i] >= Math.min(pull, widest * 0.6)) {
        safe[i] = i;
        ring.push(i);
      }
    while (ring.length > 0) {
      const next: number[] = [];
      for (const i of ring) {
        const x = i % w;
        for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) {
          if (j < 0 || j >= safe.length) continue;
          const d = (k: number) => ((k % w) - (j % w)) ** 2 + (((k / w) | 0) - ((j / w) | 0)) ** 2;
          if (safe[j] < 0) next.push(j);
          else if (safe[j] === j || d(safe[j]) <= d(safe[i])) continue;
          safe[j] = safe[i];
        }
      }
      ring = next;
    }
  }
  const tuck = (x: number, y: number): [number, number] => {
    const i = clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1);
    return safe[i] === i || safe[i] < 0 ? [x, y] : [safe[i] % w, (safe[i] / w) | 0];
  };

  const WORK = 3.15;
  // One copy of a point per source: photo, its mirror, the wrapped skin, the underside
  const ids = [0, 1, 2, 3].map(() => new Int32Array(nv).fill(-1));
  const wrapped: number[] = [];
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const tint: number[] = [];
  const shadeD = new Float32Array(3);
  const depthColors: number[] = [];
  const conv = linearColors ? srgbToLinear : (x: number) => x;
  const indices = new Uint32Array(tri.length);
  for (let t = 0; t < nt; t++)
    for (let e = 0; e < 3; e++) {
      const v = tri[t * 3 + e];
      const k = label[t];
      // The skin starts and ends at the front, where the photo itself is used, so it has no visible seam
      const turn = (turnOf(own[v * 3], own[v * 3 + 2]) + 2 * Math.PI) % (2 * Math.PI);
      let id = ids[k][v];
      if (id < 0) {
        id = ids[k][v] = positions.length / 3;
        const [a, b, c] = [own[v * 3], own[v * 3 + 1], own[v * 3 + 2]];
        toWorld(a, b, c);
        positions.push(p.x * WORK, p.y * WORK, p.z * WORK);
        toWorld(nor[v * 3], nor[v * 3 + 1], nor[v * 3 + 2]);
        normals.push(p.x, p.y, p.z);
        if (k >= 2 && axis && wrap) {
          const along = clamp((b - axis.bottom) / (axis.top - axis.bottom), 0, 1);
          const [s, up01] = k === 3 ? [0.5, 0.012] : [clamp(turn / (2 * Math.PI), 0, 1), clamp(along, 0.004, 0.996)];
          wrapped.push(id);
          uvs.push(s, up01);
          const q = wrap.plainAt(s, up01);
          for (let n = 0; n < 3; n++) colors.push(conv(wrap.plain[q + n] / 255));
          tint.push(1, 1, 1, 1);
          sampleDepthColormap(clamp((c - zMin) / Math.max(1e-6, zMax - zMin), 0, 1), shadeD, 0);
          depthColors.push(shadeD[0], shadeD[1], shadeD[2]);
          indices[t * 3 + e] = id;
          continue;
        }
        if (k) twinOf(twin, a, b, c, to);
        const [x, y] = tuck(...(k ? uvOf(to[0], to[1], to[2]) : uvOf(a, b, c)));
        uvs.push(clamp(x / (w - 1), 0, 1), 1 - clamp(y / (h - 1), 0, 1));
        const q = (clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1)) * 3;
        for (let n = 0; n < 3; n++) colors.push(conv(rgb[q + n] / 255));
        tint.push(1, 1, 1, 1);
        sampleDepthColormap(clamp((c - zMin) / Math.max(1e-6, zMax - zMin), 0, 1), shadeD, 0);
        depthColors.push(shadeD[0], shadeD[1], shadeD[2]);
      }
      indices[t * 3 + e] = id;
    }

  // Copies of one point on either side of a color seam must move together, or the skin would tear
  const weld = new Uint32Array(positions.length / 3);
  for (const set of ids) for (let v = 0; v < nv; v++) if (set[v] >= 0) weld[set[v]] = v;
  const relief = new Float32Array(positions.length / 3);
  if (input.detail) {
    const { width: dw, height: dh } = input.detail;
    const cut = carvings(input.detail, axis !== null);
    const skin = new Uint8Array(relief.length);
    for (const i of wrapped) skin[i] = 1;
    for (let i = 0; i < relief.length; i++) {
      if (skin[i]) continue;
      const x = uvs[i * 2] * (dw - 1);
      const y = (1 - uvs[i * 2 + 1]) * (dh - 1);
      const X = Math.min(dw - 2, x | 0);
      const Y = Math.min(dh - 2, y | 0);
      const q = Y * dw + X;
      const fx = x - X;
      const fy = y - Y;
      const v = (cut[q] * (1 - fx) + cut[q + 1] * fx) * (1 - fy) + (cut[q + dw] * (1 - fx) + cut[q + dw + 1] * fx) * fy;
      // Fade out next to the outline, where dark means background and not depth
      const inside = bil(far, x * ((w - 1) / (dw - 1)), y * ((h - 1) / (dh - 1)));
      relief[i] = v * size * pxSize * WORK * clamp((inside - pull) / pull, 0, 1);
      if (wrap) {
        const v = weld[i];
        relief[i] *= clamp((WRAP_FROM - Math.abs(turnOf(own[v * 3], own[v * 3 + 2]))) / 0.2, 0, 1);
      }
    }
  }
  {
    const least = new Float32Array(nv).fill(Infinity);
    for (let i = 0; i < relief.length; i++) least[weld[i]] = Math.min(least[weld[i]], relief[i]);
    for (let i = 0; i < relief.length; i++) relief[i] = least[weld[i]];
  }
  const n = positions.length / 3;
  return {
    width: n,
    height: 1,
    positions: Float32Array.from(positions),
    normals: Float32Array.from(normals),
    uvs: Float32Array.from(uvs),
    colors: Float32Array.from(colors),
    depthColors: Float32Array.from(depthColors),
    indices,
    pointCount: n,
    triangleCount: nt,
    diffusedDepth: new Float32Array(0),
    viewGroups: [{ frameIndex: 0, start: 0, count: indices.length }],
    textureTint: Float32Array.from(tint),
    item: 'isolated',
    flat: lying,
    relief,
    weld,
    up: [up.x, up.y, up.z],
    skin: wrap && wrapped.length > 0 ? { points: Uint32Array.from(wrapped), cols: wrap.cols, rows: wrap.rows, from: wrap.from, share: wrap.share, plain: wrap.plain } : undefined,
  };
}

/** How far round from the camera's side the photo itself is still good enough, in radians */
const WRAP_FROM = 0.75;

/**
 * The colors all the way around a round item. Returns a small map the full-size skin is painted from:
 * where in the photo each spot comes from, how much of it to use, and the plain color underneath.
 */
function wrapSkin(
  axis: { x: number; z: number; bottom: number; top: number; radius: (b: number) => number },
  toEye: number,
  uvOf: (a: number, b: number, c: number) => [number, number],
  rgb: Uint8ClampedArray,
  far: Float32Array,
  w: number,
  h: number,
  pxSize: number
) {
  const cols = 181;
  const rows = 257;
  const FADE = 0.48;
  const from = new Float32Array(cols * rows * 2);
  const share = new Float32Array(cols * rows);
  const plain = new Uint8ClampedArray(cols * rows * 3);
  const spot = (turn: number, b: number): [number, number] => {
    const r = Math.max(pxSize * 2, axis.radius(b));
    return uvOf(axis.x + Math.sin(turn + toEye) * r, b, axis.z + Math.cos(turn + toEye) * r);
  };
  const heightOf = (j: number) => axis.bottom + ((axis.top - axis.bottom) * clamp(j / (rows - 1), 0.012, 0.985));

  // The item's own color at each height, on its left and on its right, with print and lines left out
  const sides = [new Float32Array(rows * 3), new Float32Array(rows * 3)];
  let odd = 0;
  let all = 0;
  const middle = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1];
  for (const [n, sign] of [[0, 1], [1, -1]] as const)
    for (let j = 0; j < rows; j++) {
      const found: number[][] = [[], [], []];
      for (let k = 0; k <= 16; k++) {
        const [x, y] = spot(sign * (0.15 + (k / 16) * (WRAP_FROM - 0.1)), heightOf(j));
        const i = clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1);
        if (far[i] < 2) continue;
        for (let c = 0; c < 3; c++) found[c].push(rgb[i * 3 + c]);
      }
      const own = found[0].length > 0 ? found.map((v) => middle([...v])) : null;
      for (let c = 0; c < 3; c++) sides[n][j * 3 + c] = own ? own[c] : -1;
      if (own)
        for (let k = 0; k < found[0].length; k++) {
          all++;
          if (Math.abs(found[0][k] - own[0]) + Math.abs(found[1][k] - own[1]) + Math.abs(found[2][k] - own[2]) > 90) odd++;
        }
    }
  for (const s of sides) {
    // Heights the photo shows too little of take the nearest one it does show
    let last = -1;
    for (let pass = 0; pass < 2; pass++)
      for (let k = 0; k < rows; k++) {
        const j = pass ? rows - 1 - k : k;
        if (s[j * 3] >= 0) last = j;
        else if (last >= 0) for (let c = 0; c < 3; c++) s[j * 3 + c] = s[last * 3 + c];
      }
    // Lines that run around the item cover most of their own height: look past them
    const src = s.slice();
    const reach = 5;
    for (let j = 0; j < rows; j++)
      for (let c = 0; c < 3; c++) {
        const v: number[] = [];
        for (let k = -reach; k <= reach; k++) v.push(src[clamp(j + k, 0, rows - 1) * 3 + c]);
        s[j * 3 + c] = middle(v);
      }
    // Even out what the print left behind, but keep real changes of color sharp
    for (let pass = 0; pass < 2; pass++) {
      const now = s.slice();
      for (let j = 0; j < rows; j++) {
        const sum = [0, 0, 0, 0];
        for (let k = Math.max(0, j - 22); k <= Math.min(rows - 1, j + 22); k++) {
          const d = (now[k * 3] - now[j * 3]) ** 2 + (now[k * 3 + 1] - now[j * 3 + 1]) ** 2 + (now[k * 3 + 2] - now[j * 3 + 2]) ** 2;
          const wt = Math.exp(-((k - j) ** 2) / 250 - d / 900);
          for (let c = 0; c < 3; c++) sum[c] += now[k * 3 + c] * wt;
          sum[3] += wt;
        }
        for (let c = 0; c < 3; c++) s[j * 3 + c] = sum[c] / sum[3];
      }
    }
  }
  // A can or a wrapped label is busy all over: a plain back would look unfinished, so it shows its front again
  const busy = odd > all * 0.4;

  for (let j = 0; j < rows; j++)
    for (let i = 0; i < cols; i++) {
      const at = j * cols + i;
      let turn = (i / (cols - 1)) * 2 * Math.PI;
      if (turn > Math.PI) turn -= 2 * Math.PI;
      const right = (1 + Math.sin(clamp(turn, -Math.PI / 2, Math.PI / 2))) / 2;
      const back = Math.abs(turn) > Math.PI / 2 ? (1 + Math.sin(turn)) / 2 : right;
      for (let c = 0; c < 3; c++) plain[at * 3 + c] = sides[0][j * 3 + c] * back + sides[1][j * 3 + c] * (1 - back);
      let look = turn;
      if (busy && Math.abs(turn) > Math.PI / 2) look = turn - Math.sign(turn) * Math.PI;
      const keep = clamp((WRAP_FROM + FADE - Math.abs(look)) / FADE, 0, 1);
      const [x, y] = spot(clamp(look, -WRAP_FROM - FADE, WRAP_FROM + FADE), heightOf(j));
      from[at * 2] = x / (w - 1);
      from[at * 2 + 1] = y / (h - 1);
      const safe = clamp((far[clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1)] - 1.5) / 3, 0, 1);
      share[at] = keep * keep * (3 - 2 * keep) * safe;
    }
  const plainAt = (s: number, up01: number) => (Math.round(up01 * (rows - 1)) * cols + Math.round(s * (cols - 1))) * 3;
  return { cols, rows, from, share, plain, plainAt };
}

/** Paints the wrapped skin at full size from the photo (RGBA). Row 0 is the item's top. */
export function paintSkin(
  skin: NonNullable<CombinedBuiltGeometryData['skin']>,
  photo: { width: number; height: number; data: Uint8ClampedArray },
  width: number,
  height: number
): Uint8ClampedArray<ArrayBuffer> {
  const { cols, rows, from, share, plain } = skin;
  const out = new Uint8ClampedArray(width * height * 4);
  const { width: W, height: H, data } = photo;
  for (let y = 0; y < height; y++) {
    const gy = (1 - y / (height - 1)) * (rows - 1);
    const j = Math.min(rows - 2, gy | 0);
    const fy = gy - j;
    for (let x = 0; x < width; x++) {
      const gx = (x / (width - 1)) * (cols - 1);
      const i = Math.min(cols - 2, gx | 0);
      const fx = gx - i;
      const q = j * cols + i;
      const k0 = (1 - fx) * (1 - fy);
      const k1 = fx * (1 - fy);
      const k2 = (1 - fx) * fy;
      const k3 = fx * fy;
      const o = (y * width + x) * 4;
      const s = share[q] * k0 + share[q + 1] * k1 + share[q + cols] * k2 + share[q + cols + 1] * k3;
      let X = 0;
      let Y = 0;
      if (s > 0) {
        const f = (n: number) => from[q * 2 + n] * k0 + from[q * 2 + 2 + n] * k1 + from[(q + cols) * 2 + n] * k2 + from[(q + cols) * 2 + 2 + n] * k3;
        X = clamp(f(0) * (W - 1), 0, W - 1.001);
        Y = clamp(f(1) * (H - 1), 0, H - 1.001);
      }
      const b = ((Y | 0) * W + (X | 0)) * 4;
      const ux = X - (X | 0);
      const uy = Y - (Y | 0);
      for (let c = 0; c < 3; c++) {
        const base = plain[q * 3 + c] * k0 + plain[q * 3 + 3 + c] * k1 + plain[(q + cols) * 3 + c] * k2 + plain[(q + cols) * 3 + 3 + c] * k3;
        const seen = s > 0 ? (data[b + c] * (1 - ux) + data[b + 4 + c] * ux) * (1 - uy) + (data[b + W * 4 + c] * (1 - ux) + data[b + W * 4 + 4 + c] * ux) * uy : 0;
        out[o + c] = base + (seen - base) * s;
      }
      out[o + 3] = 255;
    }
  }
  return out;
}

/** Moves texture positions over to one picture holding the photo on the left and the skin on the right. */
export function placeSkin(object: CombinedBuiltGeometryData, photoWidth: number, gap: number, skinWidth: number): CombinedBuiltGeometryData {
  if (!object.skin) return object;
  const total = photoWidth + gap + skinWidth;
  const on = new Uint8Array(object.pointCount);
  for (const i of object.skin.points) on[i] = 1;
  const uvs = object.uvs.slice();
  for (let i = 0; i < on.length; i++)
    uvs[i * 2] = on[i] ? (photoWidth + gap + 0.5 + uvs[i * 2] * (skinWidth - 1)) / total : (uvs[i * 2] * photoWidth) / total;
  return { ...object, uvs, skin: undefined };
}

/**
 * Finds a round, upright body even when something sticks out of it. Null when the outline is plainly
 * round already, or when no single upright line explains most of it.
 */
function roundWithExtras(m: Uint8Array, w: number, x0: number, x1: number, y0: number, y1: number) {
  const rows: { y: number; l: number; r: number }[] = [];
  for (let y = y0; y <= y1; y++) {
    let l = -1;
    let r = -1;
    for (let x = x0; x <= x1; x++)
      if (m[y * w + x]) {
        if (l < 0) l = x;
        r = x;
      }
    if (l >= 0) rows.push({ y, l, r });
  }
  const n = rows.length;
  if (n < 40) return null;
  const mid = (o: { l: number; r: number }) => (o.l + o.r) / 2;
  const widths = rows.map((o) => o.r - o.l + 1).sort((a, b) => a - b);
  const usual = widths[n >> 1] / 2;
  if (n < usual * 2 * 0.9) return null;
  // The line most rows agree on
  const yc = (y0 + y1) / 2;
  let slope = 0;
  let cx = 0;
  let most = 0;
  const close = Math.max(1.5, usual * 0.035);
  for (let a = 0; a < n; a += 5)
    for (let b = a + (n >> 2); b < n; b += 5) {
      const s = (mid(rows[b]) - mid(rows[a])) / (rows[b].y - rows[a].y);
      if (Math.abs(s) > 0.3) continue;
      const c = mid(rows[a]) + s * (yc - rows[a].y);
      let k = 0;
      for (let i = 0; i < n; i += 3) if (Math.abs(mid(rows[i]) - c - s * (rows[i].y - yc)) < close) k++;
      if (k > most) {
        most = k;
        slope = s;
        cx = c;
      }
    }
  const off = rows.map((o) => Math.abs(mid(o) - cx - slope * (o.y - yc)));
  const fits = off.filter((v) => v < close).length;
  const sticksOut = off.filter((v) => v > usual * 0.08).length;
  if (sticksOut < n * 0.04 || fits < n * 0.55) return null;
  // The body's lower part must be clean: that is what it stands on
  for (let i = n - 1; i > n * 0.85; i--) if (off[i] > usual * 0.12) return null;
  const half = new Float32Array(y1 + 2);
  for (const o of rows) {
    const c = cx + slope * (o.y - yc);
    half[o.y] = Math.max(1, Math.min(c - o.l, o.r - c) + 0.5);
  }
  // Where the two sides disagree, the round part is no wider than the nearest rows where they do agree
  const near = Math.max(3, Math.round(n * 0.05));
  for (let i = n - 1; i >= 0; i--) {
    if (off[i] < close) continue;
    const agreed: number[] = [];
    for (let k = i + 1; k < n && agreed.length < near; k++) if (off[k] < close) agreed.push(half[rows[k].y]);
    if (agreed.length > 0) half[rows[i].y] = Math.min(half[rows[i].y], agreed.sort((a, b) => a - b)[agreed.length >> 1] * 1.015);
  }
  // The round part ends where even its narrower side falls away
  let topRow = y0;
  const span = Math.round(n * 0.25);
  for (let y = y0; y < y1 - span; y++) {
    let widest = 0;
    for (let k = 1; k <= span; k++) widest = Math.max(widest, half[y + k]);
    if (half[y] >= 0.94 * widest) {
      topRow = y;
      break;
    }
  }
  if (topRow > y0 + n * 0.5) return null;
  // Whatever sticks out on both sides right at the rim is not a flared lid
  const rim = Math.max(2, Math.round(n * 0.05));
  const below = Array.from(half.slice(topRow + rim, topRow + rim * 3)).sort((a, b) => a - b);
  for (let y = topRow; y < topRow + rim; y++) half[y] = Math.min(half[y], below[below.length >> 1] * 1.01);
  const full = new Float32Array(m.length / w);
  full.set(half.subarray(0, Math.min(full.length, half.length)));
  for (let y = 0; y < topRow; y++) full[y] = half[topRow];
  let k = 0;
  let foot = 0;
  const reach = Math.round(n * 0.16);
  for (let i = 0; i <= reach; i++) foot = Math.max(foot, half[y1 - i]);
  while (k < reach && half[y1 - k] < foot * 0.97) k++;
  return { cx, slope, half: full, sink: clamp(k / foot, 0.03, 0.8), topRow };
}

/**
 * How deep each spot looks carved, as a share of the picture's longer side. Grooves, engravings and
 * seams hold shadow, so they read as narrow streaks darker than the surface on both sides.
 */
export function carvings(d: { width: number; height: number; light: Uint8Array }, printed: boolean): Float32Array {
  const { width: w, height: h } = d;
  const size = Math.max(w, h);
  let tone: Float32Array = new Float32Array(w * h);
  for (let i = 0; i < tone.length; i++) tone[i] = Math.log(d.light[i] + 18);
  tone = blur(tone, w, h, 2);
  const slide = (src: Float32Array, r: number, max: boolean): Float32Array => {
    const pass = (a: Float32Array, stride: number, count: number, lines: number, jump: number): Float32Array => {
      const o = new Float32Array(a.length);
      const q = new Int32Array(count);
      for (let l = 0; l < lines; l++) {
        const base = l * jump;
        let head = 0;
        let tail = 0;
        for (let i = 0; i < count + r; i++) {
          if (i < count) {
            const v = a[base + i * stride];
            while (tail > head && (max ? a[base + q[tail - 1] * stride] <= v : a[base + q[tail - 1] * stride] >= v)) tail--;
            q[tail++] = i;
          }
          if (i >= r) {
            while (q[head] < i - 2 * r) head++;
            o[base + (i - r) * stride] = a[base + q[head] * stride];
          }
        }
      }
      return o;
    };
    return pass(pass(src, 1, w, h, w), w, h, w, 1);
  };
  const out = new Float32Array(w * h);
  // Bottles and cans carry print. Compared with a surface's usual brightness, a groove is darker than
  // that; the gaps between bright printed letters are not, and print is flat.
  const step = Math.max(1, Math.round(size / 200));
  const sw = Math.max(2, Math.ceil(w / step));
  const sh = Math.max(2, Math.ceil(h / step));
  const small = new Float32Array(sw * sh);
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) small[y * sw + x] = tone[Math.min(h - 1, y * step) * w + Math.min(w - 1, x * step)];
  const usual = new Float32Array(sw * sh);
  if (printed) {
    // Middle value of a window that slides along each row, kept as a count per brightness step
    const R = 7;
    const BINS = 160;
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of small) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    const scale = (BINS - 1) / Math.max(1e-6, hi - lo);
    const bin = Uint8Array.from(small, (v) => (v - lo) * scale);
    const tally = new Int32Array(BINS);
    for (let y = 0; y < sh; y++) {
      const top = Math.max(0, y - R);
      const end = Math.min(sh - 1, y + R);
      tally.fill(0);
      let n = 0;
      const column = (x: number, by: 1 | -1) => {
        if (x < 0 || x >= sw) return;
        for (let b = top; b <= end; b++) tally[bin[b * sw + x]] += by;
        n += by * (end - top + 1);
      };
      for (let x = 0; x < R; x++) column(x, 1);
      for (let x = 0; x < sw; x++) {
        column(x + R, 1);
        column(x - R - 1, -1);
        let k = 0;
        for (let sum = tally[0]; sum <= n >> 1; sum += tally[k]) k++;
        usual[y * sw + x] = lo + (k + 0.5) / scale;
      }
    }
  }
  const darkerThanUsual = (i: number): number => {
    const x = Math.min(sw - 1.001, (i % w) / step);
    const y = Math.min(sh - 1.001, ((i / w) | 0) / step);
    const q = (y | 0) * sw + (x | 0);
    const fx = x - (x | 0);
    const fy = y - (y | 0);
    const u = (usual[q] * (1 - fx) + usual[q + 1] * fx) * (1 - fy) + (usual[q + sw] * (1 - fx) + usual[q + sw + 1] * fx) * fy;
    return clamp((u - tone[i] - 0.05) / 0.12, 0, 1);
  };
  // Sharp photos hold even finer engraving
  for (const share of size > 1700 ? [0.003, 0.006, 0.013] : [0.006, 0.013]) {
    const r = Math.max(2, Math.round(size * share));
    // Fill every dark streak narrower than the window; what was filled in is the groove
    const filled = slide(slide(tone, r, true), r, false);
    for (let i = 0; i < out.length; i++) {
      const dark = filled[i] - tone[i] - 0.07;
      if (dark > 0) out[i] = Math.max(out[i], Math.min(1, dark / 0.55) * share * 0.62 * (printed ? darkerThanUsual(i) : 1));
    }
  }
  return blur(out, w, h, 2);
}

/** Presses the photo's grooves into the surface. strength 1 = as deep as they look. */
export function engrave(object: CombinedBuiltGeometryData, strength: number): CombinedBuiltGeometryData {
  const { relief, weld, positions, normals, indices } = object;
  if (!relief || !weld || strength <= 0) return object;
  const n = relief.length;
  const pos = new Float32Array(positions.length);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) pos[i * 3 + c] = positions[i * 3 + c] - normals[i * 3 + c] * relief[i] * strength;
  // Point numbers run past the points in use when stray bits were dropped
  let points = 0;
  for (let i = 0; i < n; i++) points = Math.max(points, weld[i] + 1);
  const nor = new Float32Array(points * 3);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3;
    const b = indices[t + 1] * 3;
    const c = indices[t + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const e of [a, b, c]) {
      const v = weld[e / 3] * 3;
      nor[v] += x;
      nor[v + 1] += y;
      nor[v + 2] += z;
    }
  }
  const out = new Float32Array(normals.length);
  for (let i = 0; i < n; i++) {
    const v = weld[i] * 3;
    const l = Math.hypot(nor[v], nor[v + 1], nor[v + 2]) || 1;
    // Untouched spots keep their original normal, so color seams stay invisible
    const keep = relief[i] < 1e-6;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = keep ? normals[i * 3 + c] : nor[v + c] / l;
  }
  return { ...object, positions: pos, normals: out };
}

/** Surface where the field crosses zero (below = solid), one point per crossed cell. */
export function surfaceOf(f: Float32Array, nx: number, ny: number, nz: number): { pos: Float32Array; tri: Uint32Array } {
  const id = new Int32Array(f.length).fill(-1);
  const pos: number[] = [];
  const step = [1, nx, nx * ny];
  const corner = [0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1];
  for (let z = 0; z < nz - 1; z++)
    for (let y = 0; y < ny - 1; y++)
      for (let x = 0; x < nx - 1; x++) {
        const c = (z * ny + y) * nx + x;
        let mask = 0;
        for (let k = 0; k < 8; k++) if (f[c + corner[k]] < 0) mask |= 1 << k;
        if (mask === 0 || mask === 255) continue;
        let sx = 0, sy = 0, sz = 0, n = 0;
        for (let a = 0; a < 8; a++)
          for (let b = 0; b < 3; b++) {
            const o = a | (1 << b);
            if (o === a || ((mask >> a) & 1) === ((mask >> o) & 1)) continue;
            const va = f[c + corner[a]];
            const t = va / (va - f[c + corner[o]]);
            sx += (a & 1) + (b === 0 ? t : 0);
            sy += ((a >> 1) & 1) + (b === 1 ? t : 0);
            sz += ((a >> 2) & 1) + (b === 2 ? t : 0);
            n++;
          }
        id[c] = pos.length / 3;
        pos.push(x + sx / n, y + sy / n, z + sz / n);
      }
  const tri: number[] = [];
  for (let z = 0; z < nz - 1; z++)
    for (let y = 0; y < ny - 1; y++)
      for (let x = 0; x < nx - 1; x++) {
        const c = (z * ny + y) * nx + x;
        const at = [x, y, z];
        for (let d = 0; d < 3; d++) {
          if (at[(d + 1) % 3] === 0 || at[(d + 2) % 3] === 0) continue;
          const solid = f[c] < 0;
          if (solid === f[c + step[d]] < 0) continue;
          const u = step[(d + 1) % 3];
          const v = step[(d + 2) % 3];
          const q = [id[c - u - v], id[c - v], id[c], id[c - u]];
          if (q.some((i) => i < 0)) continue;
          if (solid) tri.push(q[0], q[1], q[2], q[0], q[2], q[3]);
          else tri.push(q[0], q[2], q[1], q[0], q[3], q[2]);
        }
      }
  return { pos: Float32Array.from(pos), tri: Uint32Array.from(tri) };
}

/** Splits every triangle in four */
export function finer(m: { pos: Float32Array; tri: Uint32Array }): { pos: Float32Array; tri: Uint32Array } {
  const nv = m.pos.length / 3;
  const pos = Array.from(m.pos);
  const mid = new Map<number, number>();
  const between = (a: number, b: number): number => {
    const k = a < b ? a * nv + b : b * nv + a;
    let id = mid.get(k);
    if (id === undefined) {
      id = pos.length / 3;
      for (let c = 0; c < 3; c++) pos.push((m.pos[a * 3 + c] + m.pos[b * 3 + c]) / 2);
      mid.set(k, id);
    }
    return id;
  };
  const tri = new Uint32Array(m.tri.length * 4);
  for (let t = 0, o = 0; t < m.tri.length; t += 3) {
    const [a, b, c] = [m.tri[t], m.tri[t + 1], m.tri[t + 2]];
    const x = between(a, b);
    const y = between(b, c);
    const z = between(c, a);
    for (const v of [a, x, z, x, b, y, z, y, c, x, y, z]) tri[o++] = v;
  }
  return { pos: Float32Array.from(pos), tri };
}

export function biggestPiece(tri: Uint32Array, nv: number, share: number): Uint32Array {
  const parent = new Int32Array(nv).map((_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) a = parent[a] = parent[parent[a]];
    return a;
  };
  for (let t = 0; t < tri.length; t += 3) {
    parent[find(tri[t + 1])] = find(tri[t]);
    parent[find(tri[t + 2])] = find(tri[t]);
  }
  const n = new Int32Array(nv);
  for (let t = 0; t < tri.length; t += 3) n[find(tri[t])]++;
  let top = 0;
  for (let i = 0; i < nv; i++) if (n[i] > n[top]) top = i;
  return tri.filter((_, i) => n[find(tri[i - (i % 3)])] > n[top] * share);
}

/** Smooths without shrinking. */
export function fair(pos: Float64Array, tri: Uint32Array, nv: number, rounds: number): void {
  const sum = new Float64Array(nv * 3);
  const cnt = new Float64Array(nv);
  for (let k = 0; k < rounds * 2; k++) {
    const step = k % 2 ? -0.52 : 0.5;
    sum.fill(0);
    cnt.fill(0);
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tri[t + e];
        const b = tri[t + ((e + 1) % 3)];
        for (let c = 0; c < 3; c++) {
          sum[a * 3 + c] += pos[b * 3 + c];
          sum[b * 3 + c] += pos[a * 3 + c];
        }
        cnt[a]++;
        cnt[b]++;
      }
    for (let i = 0; i < nv; i++) if (cnt[i]) for (let c = 0; c < 3; c++) pos[i * 3 + c] += step * (sum[i * 3 + c] / cnt[i] - pos[i * 3 + c]);
  }
}

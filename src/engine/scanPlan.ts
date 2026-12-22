import * as THREE from 'three';
import type { TrackedScan } from './scanTrack';

/** What was scanned, and which pictures to build it from */
export interface ScanPlan {
  /** The item fills most of the circle walked round it, like a car */
  big?: boolean;
  /** Walked around something: its middle and size. Null for a room or a sweep. */
  item: { centre: [number, number, number]; radius: number; up: [number, number, number]; floor: number } | null;
  /** Pictures the model is built from */
  views: number[];
  /** More pictures that only help to measure distance */
  helpers: number[];
  /** Pictures taken from close by, for print and small shapes, each with the spot it shows */
  details?: { id: number; at: [number, number, number] }[];
  /** Pictures from close by that only help to measure those */
  detailHelpers?: { id: number; at: [number, number, number] }[];
  up: [number, number, number];
}

const median = (a: number[]): number => (a.length ? a.sort((p, q) => p - q)[a.length >> 1] : 0);

/** How far from its middle a thing may reach that was walked all the way round, as a share of the distance walked at */
const LARGE = 0.8;

export function planScan(
  track: TrackedScan,
  nears: Map<number, Float32Array>,
  w: number,
  h: number,
  sharpness: number[],
  limits: { item: number; room: number; helpers: number; details?: number },
  /** Where the tapped item sits in the first picture, 0 to 1 */
  tapped?: { x: number; y: number }
): ScanPlan {
  const ids = track.placed.map((p, i) => (p ? i : -1)).filter((i) => i >= 0);
  const f = (Math.max(w, h) - 1) / 2 / Math.tan((track.fovLongDeg * Math.PI) / 360);
  const at = track.position;
  const look = track.quaternion.map((q) => new THREE.Vector3(0, 0, -1).applyQuaternion(q));
  const back = new THREE.Vector3();
  for (const i of ids) back.add(new THREE.Vector3(0, 1, 0.6).applyQuaternion(track.quaternion[i]));
  let up = back.clone().normalize();

  // Distance of everything in the pictures the AI has looked at
  const cloud: THREE.Vector3[] = [];
  const deep = new Map<number, (x: number, y: number) => number>();
  for (const [c, near] of nears) {
    const s = track.scale[c];
    if (!track.placed[c] || !s) continue;
    const z = (x: number, y: number) => 1 / Math.max(1e-3, near[Math.round(y) * w + Math.round(x)] * s[0] + s[1]);
    deep.set(c, z);
    for (let y = 6; y < h - 6; y += 5)
      for (let x = 6; x < w - 6; x += 5) {
        const d = z(x, y);
        // Skip the smeared rim of things
        if (Math.abs(z(x + 4, y) - d) > d * 0.06 || Math.abs(z(x, y + 4) - d) > d * 0.06) continue;
        cloud.push(new THREE.Vector3(((x - (w - 1) / 2) / f) * d, (((h - 1) / 2 - y) / f) * d, -d).applyQuaternion(track.quaternion[c]).add(at[c]));
      }
  }
  const reach = median([...deep.values()].map((z) => z(w / 2, h / 2)));

  /** Set when the item fills most of the circle walked round it */
  let big = false;
  const findItem = (): ScanPlan['item'] => {
    // The point all pictures were aimed at
    const A = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0);
    const b = new THREE.Vector3();
    const e = A.elements;
    for (const i of ids) {
      const l = look[i];
      const v = [l.x, l.y, l.z];
      const p = [at[i].x, at[i].y, at[i].z];
      const g = [0, 0, 0];
      for (let r = 0; r < 3; r++)
        for (let c = 0; c < 3; c++) {
          const m = (r === c ? 1 : 0) - v[r] * v[c];
          e[c * 3 + r] += m;
          g[r] += m * p[c];
        }
      b.add(new THREE.Vector3(g[0], g[1], g[2]));
    }
    if (Math.abs(A.determinant()) < 1e-9) return null;
    const P = b.applyMatrix3(A.invert());
    if (tapped && track.placed[0]) {
      const z = deep.get(0) ?? [...deep.entries()].sort((p, q) => p[0] - q[0])[0]?.[1];
      if (z) {
        const x = tapped.x * (w - 1);
        const y = tapped.y * (h - 1);
        const d = z(x, y);
        P.set(((x - (w - 1) / 2) / f) * d, (((h - 1) / 2 - y) / f) * d, -d).applyQuaternion(track.quaternion[0]).add(at[0]);
      }
    }
    const away = ids.map((i) => P.clone().sub(at[i]));
    let far = median(away.map((v) => v.length()));
    // Someone who also moved in close: go by the walk round it, not by the close looks
    const walk = away.map((v) => v.length()).sort((a, b) => a - b);
    const wide = walk[Math.floor(walk.length * 0.8)];
    if (far < wide * 0.72) far = median(walk.filter((d) => d > wide * 0.72));
    /** Walked all the way round it: then it may fill most of the circle, like a car */
    let circled = false;
    if (!tapped) {
      const off = median(ids.map((i, k) => Math.hypot(away[k].length() ** 2 - away[k].dot(look[i]) ** 2 > 0 ? Math.sqrt(away[k].length() ** 2 - away[k].dot(look[i]) ** 2) : 0) / Math.max(1e-6, away[k].length())));
      if (off > 0.2) return null;
      // Standing still and looking round also has one such point: the phone itself
      const side = new THREE.Vector3(1, 0, 0);
      side.addScaledVector(up, -side.dot(up)).normalize();
      const other = new THREE.Vector3().crossVectors(up, side);
      const slices = new Set(away.map((v) => Math.floor((Math.atan2(v.dot(other), v.dot(side)) / Math.PI + 1) * 12)));
      if (slices.size < 5) return null;
      circled = slices.size >= 20;
      // Is there something at that point, or do the pictures look right past it?
      const there: number[] = [];
      for (const [c, z] of deep) {
        const q = P.clone().sub(at[c]).applyQuaternion(track.quaternion[c].clone().invert());
        if (q.z > -0.01) continue;
        const x = (w - 1) / 2 + (f * q.x) / -q.z;
        const y = (h - 1) / 2 - (f * q.y) / -q.z;
        if (x > 8 && y > 8 && x < w - 8 && y < h - 8) there.push(z(x, y) / -q.z);
      }
      const r = median(there);
      if (!(r > 0.5 && r < 1.25)) return null;
    }
    const close = cloud.filter((p) => p.distanceTo(P) < far * 0.75);
    if (close.length < 200) return null;

    // The surface it stands on
    let state = 7;
    const any = () => close[((((state = (state * 16807) % 2147483647) - 1) / 2147483646) * close.length) | 0];
    const tol = far * 0.012;
    const some = close.filter((_, i) => i % Math.max(1, Math.floor(close.length / 2500)) === 0);
    let most = some.length * 0.12;
    let floor = NaN;
    for (let k = 0; k < 700; k++) {
      const [p, q, r] = [any(), any(), any()];
      const n = q.clone().sub(p).cross(r.clone().sub(p));
      if (n.length() < far * far * 0.004) continue;
      n.normalize();
      if (n.dot(back) < 0) n.negate();
      if (n.dot(back.clone().normalize()) < 0.7) continue;
      const d = n.dot(p);
      if (ids.some((i) => n.dot(at[i]) < d + far * 0.1)) continue;
      let c = 0;
      for (const s of some) if (Math.abs(n.dot(s) - d) < tol) c++;
      if (c > most) {
        most = c;
        floor = d;
        up = n;
      }
    }
    if (Number.isNaN(floor)) return tapped ? { centre: [P.x, P.y, P.z], radius: far * 0.3, up: [up.x, up.y, up.z], floor: -1e3 } : null;

    // What stands there: everything joined together above that surface, nearest the middle
    const side = new THREE.Vector3(1, 0, 0);
    if (Math.abs(side.dot(up)) > 0.8) side.set(0, 0, 1);
    side.addScaledVector(up, -side.dot(up)).normalize();
    const other = new THREE.Vector3().crossVectors(up, side);
    const cell = far * 0.025;
    const key = (a: number, b: number, c: number) => `${a},${b},${c}`;
    const p0 = [P.dot(side), P.dot(other)];
    const found = (span: number): { lo: number[]; hi: number[]; size: number[] } | null => {
      const cells = new Map<string, number>();
      for (const p of cloud) {
        const z = up.dot(p) - floor;
        const x = p.dot(side) - p0[0];
        const y = p.dot(other) - p0[1];
        if (z < far * 0.03 || Math.hypot(x, y) > far * span) continue;
        const k = key(Math.round(x / cell), Math.round(y / cell), Math.round(z / cell));
        cells.set(k, (cells.get(k) ?? 0) + 1);
      }
      const least = Math.max(2, deep.size / 5);
      for (const [k, c] of cells) if (c < least) cells.delete(k);
      let best: string[] = [];
      let score = 0;
      const done = new Set<string>();
      for (const k of cells.keys()) {
        if (done.has(k)) continue;
        const group = [k];
        done.add(k);
        for (let q = 0; q < group.length; q++) {
          const [a, b2, c] = group[q].split(',').map(Number);
          for (let i = -1; i <= 1; i++)
            for (let j = -1; j <= 1; j++)
              for (let l = -1; l <= 1; l++) {
                const m = key(a + i, b2 + j, c + l);
                if (cells.has(m) && !done.has(m)) {
                  done.add(m);
                  group.push(m);
                }
              }
        }
        const mid = group.reduce((m, g) => {
          const [a, b2] = g.split(',').map(Number);
          return Math.min(m, Math.hypot(a, b2) * cell);
        }, Infinity);
        const s = group.length / (1 + (mid / (far * 0.08)) ** 2);
        if (group.length >= 6 && s > score) {
          score = s;
          best = group;
        }
      }
      if (best.length === 0) return null;
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (const g of best) g.split(',').map(Number).forEach((v, d) => {
        lo[d] = Math.min(lo[d], (v - 0.5) * cell);
        hi[d] = Math.max(hi[d], (v + 0.5) * cell);
      });
      return { lo, hi, size: [hi[0] - lo[0], hi[1] - lo[1], hi[2]] };
    };
    let whole = found(0.62);
    // Too big to have been walked around: that's furniture along a wall, or the room itself
    const large = Boolean(whole) && Math.max(whole!.size[0], whole!.size[1]) > far * 0.95;
    if (large && circled) whole = found(LARGE);
    if (!whole || (!tapped && large && (!circled || Math.max(whole.size[0], whole.size[1]) > far * 1.5))) return null;
    const { lo, hi, size } = whole;
    big = large && circled;
    const mid = new THREE.Vector3()
      .addScaledVector(side, (lo[0] + hi[0]) / 2 + p0[0])
      .addScaledVector(other, (lo[1] + hi[1]) / 2 + p0[1])
      .addScaledVector(up, floor + hi[2] / 2);
    const radius = Math.min(far * (big ? LARGE : 0.62), Math.max(far * 0.08, Math.hypot(...size) / 2 + far * 0.025));
    return { centre: [mid.x, mid.y, mid.z], radius, up: [up.x, up.y, up.z], floor };
  };

  /** Solved points on the item in picture i: x, y in pixels, distance, and where they are */
  const onItem = (i: number, item: NonNullable<ScanPlan['item']>) => {
    const s = track.seen[i];
    const out: { x: number; y: number; z: number; p: THREE.Vector3 }[] = [];
    const c = new THREE.Vector3(...item.centre);
    const u = new THREE.Vector3(...item.up);
    for (let q = 0; q < s.length; q += 3) {
      const z = 1 / s[q + 2];
      if (!(z > 0)) continue;
      const p = new THREE.Vector3(((s[q] - (w - 1) / 2) / f) * z, (((h - 1) / 2 - s[q + 1]) / f) * z, -z).applyQuaternion(track.quaternion[i]).add(at[i]);
      if (p.distanceTo(c) < item.radius * 1.05 && p.dot(u) > item.floor + item.radius * 0.04) out.push({ x: s[q], y: s[q + 1], z, p });
    }
    return out;
  };

  /** Pictures taken clearly nearer to the item than those of the walk round it, with their distance as a share of the usual one */
  const closeLooks = (item: NonNullable<ScanPlan['item']>, usual: number[]): Map<number, number> => {
    const reachOf = (i: number) => {
      const z = onItem(i, item).map((q) => q.z);
      return z.length >= 10 ? median(z) : NaN;
    };
    const norm = median(usual.map(reachOf).filter((z) => z > 0));
    const out = new Map<number, number>();
    if (norm > 0 && usual.length >= 8)
      for (const i of ids) {
        const z = reachOf(i);
        if (z < norm * 0.68) out.set(i, z / norm);
      }
    return out;
  };

  /** The fewest close pictures that together bring the most of the item nearer */
  const pickDetails = (item: NonNullable<ScanPlan['item']>, near: Map<number, number>, most: number): Pick<ScanPlan, 'details' | 'detailHelpers'> => {
    if (most < 1 || near.size < 4) return {};
    const cell = item.radius / 8;
    const usual = median([...near.keys()].map((i) => sharpness[i])) || 1;
    // Only a square of each picture is used, so say which one: the start, middle or end of its long side
    const side = Math.min(w, h);
    const looks = [...near].flatMap(([id, share]) => {
      const pts = onItem(id, item);
      const crisp = Math.min(1.15, 0.2 + 0.8 * (sharpness[id] / usual));
      const reach = median(pts.map((q) => q.z));
      return [0, 0.25, 0.5, 0.75, 1].map((along) => {
        const cx = side / 2 + (w - side) * along;
        const cy = side / 2 + (h - side) * along;
        // What sits near the rim counts for less: it would be cut off, or have nothing beside it to be measured with
        const cells = new Map<string, number>();
        for (const q of pts) {
          const say = Math.min(1, (0.5 - Math.max(Math.abs(q.x - cx), Math.abs(q.y - cy)) / side) * 5);
          const key = q.p.toArray().map((v) => Math.round(v / cell)).join();
          if (say > 0.2) cells.set(key, Math.max(cells.get(key) ?? 0, say));
        }
        const spot = new THREE.Vector3(((cx - w / 2) / f) * reach, ((h / 2 - cy) / f) * reach, -reach).applyQuaternion(track.quaternion[id]).add(at[id]);
        return { id, share, cells, at: spot.toArray() as [number, number, number], crisp };
      });
    });
    const got = new Map<string, number>();
    const picked: typeof looks = [];
    let first = 0;
    while (picked.length < most) {
      let best: (typeof looks)[number] | null = null;
      let top = 0;
      for (const l of looks) {
        if (picked.includes(l)) continue;
        let gain = 0;
        for (const [c, say] of l.cells) gain += say * Math.max(0, Math.log((got.get(c) ?? 0.85) / l.share));
        gain *= l.crisp;
        if (gain > top) {
          top = gain;
          best = l;
        }
      }
      first ||= top;
      if (!best || top < Math.max(1.2, first * 0.12)) break;
      picked.push(best);
      for (const [c, say] of best.cells) if (say > 0.6) got.set(c, Math.min(got.get(c) ?? 0.85, best.share));
    }
    if (!picked.length) return {};
    // Pictures from a little to the side of a chosen one, aimed at the same spot, are what its distances are measured with
    const used = new Set(picked.map((p) => p.id));
    const beside: { id: number; at: [number, number, number] }[] = [];
    for (const id of near.keys()) {
      if (used.has(id)) continue;
      let best = Infinity;
      let spot = picked[0].at;
      for (const p of picked) {
        const step = at[id].distanceTo(at[p.id]) / Math.max(1e-6, at[p.id].distanceTo(new THREE.Vector3(...p.at)));
        const off = Math.abs(Math.log(step / 0.15)) + look[id].angleTo(look[p.id]);
        if (step > 0.04 && step < 0.42 && look[id].angleTo(look[p.id]) < 0.6 && off < best) {
          best = off;
          spot = p.at;
        }
      }
      if (best < Infinity) beside.push({ id, at: spot });
    }
    const every = Math.max(1, beside.length / 32);
    const helpers = beside.filter((_, i) => Math.floor(i / every) !== Math.floor((i - 1) / every));
    return { details: picked.map(({ id, at }) => ({ id, at })), detailHelpers: helpers };
  };

  const item = findItem();
  const ref = median(ids.map((i) => sharpness[i])) || 1;
  const crisp = (i: number) => Math.min(1.15, 0.35 + 0.65 * (sharpness[i] / ref));
  const spread = (pool: number[], apart: (a: number, b: number) => number, most: number, least: number): number[] => {
    if (pool.length === 0) return [];
    const out = [pool.reduce((a, b) => (crisp(b) > crisp(a) ? b : a))];
    const gap = new Map(pool.map((i) => [i, apart(i, out[0])]));
    while (out.length < most) {
      let pick = -1;
      let top = 0;
      for (const i of pool) {
        const s = gap.get(i)! * crisp(i);
        if (s > top) {
          top = s;
          pick = i;
        }
      }
      if (pick < 0 || gap.get(pick)! < least) break;
      out.push(pick);
      for (const i of pool) gap.set(i, Math.min(gap.get(i)!, apart(i, pick)));
    }
    return out.sort((a, b) => a - b);
  };

  if (item) {
    const P = new THREE.Vector3(...item.centre);
    // Only pictures that show it whole
    const whole = (i: number, m: number) => {
      const q = P.clone().sub(at[i]).applyQuaternion(track.quaternion[i].clone().invert());
      if (q.z > -item.radius) return false;
      const r = (f * item.radius * m) / -q.z;
      const x = (w - 1) / 2 + (f * q.x) / -q.z;
      const y = (h - 1) / 2 - (f * q.y) / -q.z;
      return x > r && y > r && x < w - r && y < h - r;
    };
    const near = closeLooks(item, ids.filter((i) => whole(i, 0.85)));
    const round = ids.filter((i) => !near.has(i));
    let pool = round.filter((i) => whole(i, 0.85));
    if (pool.length < round.length * 0.4) pool = round.filter((i) => whole(i, 0.5));
    if (pool.length < 6) pool = round;
    // Few pictures show a car whole from its side, and without the others that side would have none
    if (big) {
      const way = (i: number) => at[i].clone().sub(P).normalize();
      const known = pool.map(way);
      pool = round.filter((i) => pool.includes(i) || (whole(i, 0.05) && known.every((v) => v.angleTo(way(i)) > 0.1)));
    }
    const from = new Map(pool.map((i) => [i, at[i].clone().sub(P).normalize()]));
    const views = spread(pool, (a, b) => from.get(a)!.angleTo(from.get(b)!), big ? limits.room : limits.item, 0.09);
    const rest = pool.filter((i) => !views.includes(i));
    const helpers = spread(rest, (a, b) => from.get(a)!.angleTo(from.get(b)!), limits.helpers, 0.02);
    return { item, views, helpers, ...pickDetails(item, near, limits.details ?? 0), up: item.up, big };
  }
  const apart = (a: number, b: number) => look[a].angleTo(look[b]) + at[a].distanceTo(at[b]) / Math.max(1e-6, reach);
  return { item: null, views: spread(ids, apart, limits.room, 0.12), helpers: [], up: [up.x, up.y, up.z] };
}

import * as THREE from 'three';
import type { TrackedScan } from './scanTrack';

/** What was scanned, and which pictures to build it from */
export interface ScanPlan {
  /** Walked around something: its middle and size. Null for a room or a sweep. */
  item: { centre: [number, number, number]; radius: number; up: [number, number, number]; floor: number } | null;
  /** Pictures the model is built from */
  views: number[];
  /** More pictures that only help to measure distance */
  helpers: number[];
  up: [number, number, number];
}

const median = (a: number[]): number => (a.length ? a.sort((p, q) => p - q)[a.length >> 1] : 0);

export function planScan(
  track: TrackedScan,
  nears: Map<number, Float32Array>,
  w: number,
  h: number,
  sharpness: number[],
  limits: { item: number; room: number; helpers: number },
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
    const far = median(away.map((v) => v.length()));
    if (!tapped) {
      const off = median(ids.map((i, k) => Math.hypot(away[k].length() ** 2 - away[k].dot(look[i]) ** 2 > 0 ? Math.sqrt(away[k].length() ** 2 - away[k].dot(look[i]) ** 2) : 0) / Math.max(1e-6, away[k].length())));
      if (off > 0.2) return null;
      // Standing still and looking round also has one such point: the phone itself
      const side = new THREE.Vector3(1, 0, 0);
      side.addScaledVector(up, -side.dot(up)).normalize();
      const other = new THREE.Vector3().crossVectors(up, side);
      const slices = new Set(away.map((v) => Math.floor((Math.atan2(v.dot(other), v.dot(side)) / Math.PI + 1) * 12)));
      if (slices.size < 5) return null;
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
    const cells = new Map<string, number>();
    const p0 = [P.dot(side), P.dot(other)];
    for (const p of cloud) {
      const z = up.dot(p) - floor;
      const x = p.dot(side) - p0[0];
      const y = p.dot(other) - p0[1];
      if (z < far * 0.03 || Math.hypot(x, y) > far * 0.62) continue;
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
    const size = [hi[0] - lo[0], hi[1] - lo[1], hi[2]];
    // Too big to have been walked around: that's furniture along a wall, or the room itself
    if (!tapped && Math.max(size[0], size[1]) > far * 0.95) return null;
    const mid = new THREE.Vector3()
      .addScaledVector(side, (lo[0] + hi[0]) / 2 + p0[0])
      .addScaledVector(other, (lo[1] + hi[1]) / 2 + p0[1])
      .addScaledVector(up, floor + hi[2] / 2);
    const radius = Math.min(far * 0.62, Math.max(far * 0.08, Math.hypot(...size) / 2 + far * 0.025));
    return { centre: [mid.x, mid.y, mid.z], radius, up: [up.x, up.y, up.z], floor };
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
    let pool = ids.filter((i) => whole(i, 0.85));
    if (pool.length < ids.length * 0.4) pool = ids.filter((i) => whole(i, 0.5));
    if (pool.length < 6) pool = ids;
    const from = new Map(pool.map((i) => [i, at[i].clone().sub(P).normalize()]));
    const views = spread(pool, (a, b) => from.get(a)!.angleTo(from.get(b)!), limits.item, 0.09);
    const rest = pool.filter((i) => !views.includes(i));
    const helpers = spread(rest, (a, b) => from.get(a)!.angleTo(from.get(b)!), limits.helpers, 0.02);
    return { item, views, helpers, up: item.up };
  }
  const apart = (a: number, b: number) => look[a].angleTo(look[b]) + at[a].distanceTo(at[b]) / Math.max(1e-6, reach);
  return { item: null, views: spread(ids, apart, limits.room, 0.12), helpers: [], up: [up.x, up.y, up.z] };
}

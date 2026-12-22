/**
 * Turns an item's surface into a sealed solid that can be 3D printed or cut.
 *
 * A scanned surface has openings (at the least where it stood), folds and loose bits; a printer needs one closed skin
 * with a clear inside. So the item is asked, point by point, "how much does the surface wrap around here?" (its winding
 * number, which stays sensible across holes). Where it mostly does is inside. A new skin is then laid along that
 * border, on the scanned surface itself wherever there is one.
 */

export interface SolidMesh {
  positions: Float32Array;
  indices: Uint32Array;
  /** Enclosed volume, in cubic units of the input */
  volume: number;
}

export interface SolidOptions {
  /** Cells along the longest side */
  detail?: number;
  /** The item's own up, so it stands upright in the file */
  up?: [number, number, number];
  /** The floor an item open at the bottom stood on: it gets a flat base there */
  base?: { up: [number, number, number]; floor: number };
}

/** Triangles grouped in boxes within boxes; far groups are summed up as one, which makes asking fast */
class Wrap {
  private node: Float64Array; // per node: centre xyz, reach, area-weighted normal xyz
  private child: Int32Array; // left, right (or -1), from, to
  private order: Uint32Array;
  private count = 0;
  constructor(private pos: Float32Array, private tri: Uint32Array) {
    const n = tri.length / 3;
    this.order = new Uint32Array(n);
    const mid = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      this.order[i] = i;
      for (let k = 0; k < 3; k++) mid[i * 3 + k] = (pos[tri[i * 3] * 3 + k] + pos[tri[i * 3 + 1] * 3 + k] + pos[tri[i * 3 + 2] * 3 + k]) / 3;
    }
    const most = Math.max(4, Math.ceil(n / 4) * 4);
    this.node = new Float64Array(most * 7);
    this.child = new Int32Array(most * 4);
    this.build(0, n, mid);
  }
  private build(from: number, to: number, mid: Float32Array): number {
    const id = this.count++;
    const { pos, tri, order } = this;
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    let area = 0;
    const c = [0, 0, 0];
    const nn = [0, 0, 0];
    for (let i = from; i < to; i++) {
      const t = order[i];
      const a = tri[t * 3] * 3;
      const b = tri[t * 3 + 1] * 3;
      const d = tri[t * 3 + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[d] - pos[a], vy = pos[d + 1] - pos[a + 1], vz = pos[d + 2] - pos[a + 2];
      const x = (uy * vz - uz * vy) / 2, y = (uz * vx - ux * vz) / 2, z = (ux * vy - uy * vx) / 2;
      const s = Math.hypot(x, y, z);
      area += s;
      nn[0] += x;
      nn[1] += y;
      nn[2] += z;
      for (let k = 0; k < 3; k++) {
        const m = mid[t * 3 + k];
        c[k] += m * s;
        if (m < lo[k]) lo[k] = m;
        if (m > hi[k]) hi[k] = m;
      }
    }
    for (let k = 0; k < 3; k++) c[k] = area > 0 ? c[k] / area : (lo[k] + hi[k]) / 2;
    let reach = 0;
    for (let i = from; i < to; i++)
      for (let e = 0; e < 3; e++) {
        const v = tri[order[i] * 3 + e] * 3;
        reach = Math.max(reach, Math.hypot(pos[v] - c[0], pos[v + 1] - c[1], pos[v + 2] - c[2]));
      }
    this.node.set([c[0], c[1], c[2], reach, nn[0], nn[1], nn[2]], id * 7);
    this.child.set([-1, -1, from, to], id * 4);
    if (to - from > 6) {
      const wide = [0, 1, 2].reduce((a, b) => (hi[b] - lo[b] > hi[a] - lo[a] ? b : a), 0);
      const part = Array.from(order.subarray(from, to)).sort((a, b) => mid[a * 3 + wide] - mid[b * 3 + wide]);
      order.set(part, from);
      const half = (from + to) >> 1;
      const l = this.build(from, half, mid);
      const r = this.build(half, to, mid);
      this.child[id * 4] = l;
      this.child[id * 4 + 1] = r;
    }
    return id;
  }
  private stack = new Int32Array(128);
  /** 1 well inside, 0 well outside, in between near an opening */
  at(x: number, y: number, z: number): number {
    const { node, child, pos, tri, order, stack } = this;
    let sum = 0;
    let top = 0;
    stack[top++] = 0;
    while (top) {
      const id = stack[--top];
      const o = id * 7;
      const dx = node[o] - x, dy = node[o + 1] - y, dz = node[o + 2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      const reach = node[o + 3];
      if (d2 > reach * reach * 5.3) {
        sum += (dx * node[o + 4] + dy * node[o + 5] + dz * node[o + 6]) / (d2 * Math.sqrt(d2));
        continue;
      }
      const l = child[id * 4];
      if (l >= 0) {
        stack[top++] = l;
        stack[top++] = child[id * 4 + 1];
        continue;
      }
      for (let i = child[id * 4 + 2]; i < child[id * 4 + 3]; i++) {
        const t = order[i] * 3;
        const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
        const ax = pos[a] - x, ay = pos[a + 1] - y, az = pos[a + 2] - z;
        const bx = pos[b] - x, by = pos[b + 1] - y, bz = pos[b + 2] - z;
        const cx = pos[c] - x, cy = pos[c + 1] - y, cz = pos[c + 2] - z;
        const la = Math.sqrt(ax * ax + ay * ay + az * az);
        const lb = Math.sqrt(bx * bx + by * by + bz * bz);
        const lc = Math.sqrt(cx * cx + cy * cy + cz * cz);
        const det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
        const under = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb;
        sum += 2 * Math.atan2(det, under);
      }
    }
    return sum / (4 * Math.PI);
  }
}

/** Squared distance from a point to a triangle */
function toTriangle(p: Float32Array, a: number, b: number, c: number, x: number, y: number, z: number): number {
  const abx = p[b] - p[a], aby = p[b + 1] - p[a + 1], abz = p[b + 2] - p[a + 2];
  const acx = p[c] - p[a], acy = p[c + 1] - p[a + 1], acz = p[c + 2] - p[a + 2];
  const apx = x - p[a], apy = y - p[a + 1], apz = z - p[a + 2];
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  const end = (v: number, w: number): number => (apx - v * abx - w * acx) ** 2 + (apy - v * aby - w * acy) ** 2 + (apz - v * abz - w * acz) ** 2;
  if (d1 <= 0 && d2 <= 0) return end(0, 0);
  const bpx = x - p[b], bpy = y - p[b + 1], bpz = z - p[b + 2];
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return end(1, 0);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return end(d1 / (d1 - d3), 0);
  const cpx = x - p[c], cpy = y - p[c + 1], cpz = z - p[c + 2];
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return end(0, 1);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return end(0, d2 / (d2 - d6));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return end(1 - w, w);
  }
  const k = 1 / (va + vb + vc);
  return end(vb * k, vc * k);
}

/**
 * An item is cut loose a little above its floor. This carries that lower rim straight down to the floor (y = 0), where
 * the wrap alone would round the sides inwards, as if the item stood on a smaller foot.
 */
function rimToFloor(pos: Float32Array, tri: Uint32Array, reach: number): { pos: Float32Array; tri: Uint32Array } {
  const count = pos.length / 3;
  const sides = new Set<number>();
  for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) sides.add(tri[t + e] * count + tri[t + ((e + 1) % 3)]);
  const low = (v: number): boolean => pos[v * 3 + 1] > 0 && pos[v * 3 + 1] < reach;
  const rim: number[] = []; // pairs of points
  const foot = new Map<number, number>();
  for (const side of sides) {
    const a = Math.floor(side / count);
    const b = side % count;
    if (sides.has(b * count + a) || !low(a) || !low(b)) continue;
    rim.push(a, b);
    for (const v of [a, b]) if (!foot.has(v)) foot.set(v, foot.size);
  }
  const points = new Float32Array(foot.size * 3);
  for (const [v, f] of foot) {
    const y = pos[v * 3 + 1];
    // Where the rim lifts off the floor, like the toe of a shoe, the sides stop short bit by bit and the wrap takes over
    points.set([pos[v * 3], y * Math.max(0, Math.min(1, (y / reach - 0.5) * 2)), pos[v * 3 + 2]], f * 3);
  }
  const walls: number[] = [];
  for (let i = 0; i < rim.length; i += 2) {
    const a = rim[i], b = rim[i + 1];
    const fa = count + foot.get(a)!, fb = count + foot.get(b)!;
    walls.push(b, a, fa, b, fa, fb);
  }
  const allPos = new Float32Array(pos.length + points.length);
  allPos.set(pos);
  allPos.set(points, pos.length);
  const allTri = new Uint32Array(tri.length + walls.length);
  allTri.set(tri);
  allTri.set(walls, tri.length);
  return { pos: allPos, tri: allTri };
}

export function makeSolid(positions: Float32Array, indices: Uint32Array, options: SolidOptions = {}): SolidMesh | null {
  if (indices.length < 30) return null;
  // --- work upright: the item's own up becomes y, with the base at 0
  const up = options.base?.up ?? options.up ?? [0, 1, 0];
  const ul = Math.hypot(...up) || 1;
  const Y = up.map((v) => v / ul);
  const pick = Math.abs(Y[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  let X = [pick[1] * Y[2] - pick[2] * Y[1], pick[2] * Y[0] - pick[0] * Y[2], pick[0] * Y[1] - pick[1] * Y[0]];
  const xl = Math.hypot(...X);
  X = X.map((v) => v / xl);
  const Z = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];
  const floor = options.base ? options.base.floor / ul : 0;
  const nv = positions.length / 3;
  let pos: Float32Array = new Float32Array(nv * 3);
  const used = new Uint8Array(nv);
  for (let i = 0; i < indices.length; i++) used[indices[i]] = 1;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < nv; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    pos[i * 3] = X[0] * x + X[1] * y + X[2] * z;
    pos[i * 3 + 1] = Y[0] * x + Y[1] * y + Y[2] * z - floor;
    pos[i * 3 + 2] = Z[0] * x + Z[1] * y + Z[2] * z;
    if (used[i])
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], pos[i * 3 + k]);
        hi[k] = Math.max(hi[k], pos[i * 3 + k]);
      }
  }
  const reach = 0.08 * Math.max(hi[0] - lo[0], hi[1], hi[2] - lo[2]);
  if (options.base) {
    lo[1] = 0;
    const down = rimToFloor(pos, indices, reach);
    pos = down.pos;
    indices = down.tri;
  }
  const h = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / (options.detail ?? 170);
  if (!(h > 0)) return null;
  const PAD = 3;
  const n = [0, 1, 2].map((k) => Math.ceil((hi[k] - lo[k]) / h) + 1 + PAD * 2);
  // Half a cell off the base, so the flat side falls between two layers
  const org = [lo[0] - PAD * h, lo[1] - (PAD - 0.5) * h, lo[2] - PAD * h];
  const [nx, ny, nz] = n;
  const sy = nx;
  const sz = nx * ny;
  const total = nx * ny * nz;

  // --- distance to the scanned surface, close to it
  const FAR = 1e9;
  const near = new Float32Array(total).fill(FAR);
  const BAND = 1.8;
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const from = [0, 0, 0];
    const to = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      from[k] = Math.max(0, Math.ceil((Math.min(pos[a + k], pos[b + k], pos[c + k]) - org[k]) / h - BAND));
      to[k] = Math.min(n[k] - 1, Math.floor((Math.max(pos[a + k], pos[b + k], pos[c + k]) - org[k]) / h + BAND));
    }
    for (let z = from[2]; z <= to[2]; z++)
      for (let y = from[1]; y <= to[1]; y++)
        for (let x = from[0]; x <= to[0]; x++) {
          const d = toTriangle(pos, a, b, c, org[0] + x * h, org[1] + y * h, org[2] + z * h);
          const i = z * sz + y * sy + x;
          if (d < near[i]) near[i] = d;
        }
  }

  // --- inside or outside. Close to the surface every point is asked; elsewhere the answer hardly changes from one
  //     point to the next, so a coarse net of questions does
  const wrap = new Wrap(pos, indices);
  const closed = !options.base;
  const ask = (x: number, y: number, z: number): number => {
    const py = org[1] + y * h;
    if (!closed && py < 0) return 0;
    const px = org[0] + x * h;
    const pz = org[2] + z * h;
    // With its own reflection under the floor an item open at the bottom is closed, and exactly flat at the base
    return wrap.at(px, py, pz) + (closed ? 0 : wrap.at(px, -py, pz));
  };
  const S = 4;
  const cx = Math.ceil((nx - 1) / S) + 1, cy = Math.ceil((ny - 1) / S) + 1, cz = Math.ceil((nz - 1) / S) + 1;
  const coarse = new Float32Array(cx * cy * cz);
  for (let z = 0; z < cz; z++) for (let y = 0; y < cy; y++) for (let x = 0; x < cx; x++) coarse[(z * cy + y) * cx + x] = ask(x * S, y * S, z * S);
  // Below 0 inside. It takes the place of the distances, point by point: a phone has little room for a second copy
  const value = near;
  // Surfaces wound the wrong way round give the opposite sign
  let deep = 0;
  for (const w of coarse) if (Math.abs(w) > Math.abs(deep)) deep = w;
  const turn = deep < 0 ? -1 : 1;
  for (let bz = 0; bz < cz - 1; bz++)
    for (let by = 0; by < cy - 1; by++)
      for (let bx = 0; bx < cx - 1; bx++) {
        let least = Infinity;
        let most = -Infinity;
        for (let c = 0; c < 8; c++) {
          const w = turn * coarse[((bz + (c >> 2)) * cy + by + ((c >> 1) & 1)) * cx + bx + (c & 1)];
          least = Math.min(least, w);
          most = Math.max(most, w);
        }
        const x1 = Math.min(nx, bx * S + S), y1 = Math.min(ny, by * S + S), z1 = Math.min(nz, bz * S + S);
        let plain = least > 0.75 || most < 0.25;
        for (let z = bz * S; plain && z < z1; z++) for (let y = by * S; plain && y < y1; y++) for (let x = bx * S; x < x1; x++) if (near[z * sz + y * sy + x] < FAR) {
          plain = false;
          break;
        }
        for (let z = bz * S; z < z1; z++)
          for (let y = by * S; y < y1; y++)
            for (let x = bx * S; x < x1; x++) {
              const i = z * sz + y * sy + x;
              const w = plain ? (least > 0.5 ? 1 : 0) : turn * ask(x, y, z);
              const d = near[i] < FAR ? Math.sqrt(near[i]) / h : BAND;
              // Along an opening there is no surface to measure to; there the wrap itself says how close the border is
              value[i] = w > 0.5 ? -Math.max(0.02, Math.min(d, (w - 0.5) * 8)) : Math.max(0.02, Math.min(d, (0.5 - w) * 8));
            }
      }
  // An empty rim, and an exact base
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = z * sz + y * sy + x;
    if (x === 0 || y === 0 || z === 0 || x === nx - 1 || y === ny - 1 || z === nz - 1) value[i] = 1;
    else if (!closed && y <= PAD - 1) value[i] = 0.5;
    else if (!closed && y === PAD && value[i] < 0) value[i] = Math.max(value[i], -0.5);
  }

  // --- one piece, without sealed hollows
  const label = new Int32Array(total);
  const spread = (start: number, end: number, inside: boolean): number[] => {
    label.fill(0);
    const sizes = [0];
    for (let s = start; s < end; s++) {
      if (label[s] || value[s] < 0 !== inside) continue;
      const id = sizes.length;
      let size = 0;
      let edge = [s];
      label[s] = id;
      while (edge.length) {
        const next: number[] = [];
        const go = (j: number): void => {
          if (!label[j] && value[j] < 0 === inside) {
            label[j] = id;
            next.push(j);
          }
        };
        for (const i of edge) {
          const x = i % nx;
          const y = ((i / nx) | 0) % ny;
          const z = (i / sz) | 0;
          if (x > 0) go(i - 1);
          if (x < nx - 1) go(i + 1);
          if (y > 0) go(i - sy);
          if (y < ny - 1) go(i + sy);
          if (z > 0) go(i - sz);
          if (z < nz - 1) go(i + sz);
        }
        size += edge.length;
        edge = next;
      }
      sizes.push(size);
    }
    return sizes;
  };
  const fillHollows = (): number => {
    spread(0, 1, false);
    let filled = 0;
    for (let i = 0; i < total; i++)
      if (value[i] >= 0 && !label[i]) {
        value[i] = -1;
        filled++;
      }
    return filled;
  };
  const tidy = (): boolean => {
    const sizes = spread(0, total, true);
    if (sizes.length < 2) return false;
    let main = 1;
    for (let k = 2; k < sizes.length; k++) if (sizes[k] > sizes[main]) main = k;
    for (let i = 0; i < total; i++) if (value[i] < 0 && label[i] !== main) value[i] = 1;
    fillHollows();
    return true;
  };
  if (!tidy()) return null;
  // Cells that touch only along an edge or at a corner would pinch the skin there, which printers reject: fill them in
  const pinch = [
    [1, sy],
    [1, sz],
    [sy, sz],
  ];
  for (let round = 0; round < 24; round++) {
    let changed = 0;
    for (let z = 1; z < nz - 2; z++)
      for (let y = 1; y < ny - 2; y++)
        for (let x = 1; x < nx - 2; x++) {
          const i = z * sz + y * sy + x;
          const fill = (j: number): void => {
            value[j] = -0.02;
            changed++;
          };
          for (const [u, v] of pinch) {
            const a = value[i] < 0, b = value[i + u] < 0, c = value[i + v] < 0, d = value[i + u + v] < 0;
            if (a === d && b === c && a !== b) fill(a ? i + u : i);
          }
          for (let k = 0; k < 4; k++) {
            const p = i + (k & 1) + (k & 2 ? sy : 0);
            const q = i + (1 - (k & 1)) + (k & 2 ? 0 : sy) + sz;
            const all = [i, i + 1, i + sy, i + 1 + sy, i + sz, i + 1 + sz, i + sy + sz, i + 1 + sy + sz];
            const ps = value[p] < 0;
            if (value[q] < 0 !== ps) continue;
            if (all.every((j) => j === p || j === q || value[j] < 0 !== ps)) fill(ps ? p + (q > p ? sz : -sz) : p);
          }
        }
    // Filling a pinch can seal off a tiny hollow, and filling that can make a new pinch
    if (!changed && !fillHollows()) break;
  }

  // --- lay the skin: one point per crossed cell, one quad per crossed edge
  const cell = label.fill(-1);
  const out: number[] = [];
  const corner = [0, 1, sy, sy + 1, sz, sz + 1, sz + sy, sz + sy + 1];
  const edges = [0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 1, 3, 4, 6, 5, 7, 0, 4, 1, 5, 2, 6, 3, 7];
  for (let z = 0; z < nz - 1; z++)
    for (let y = 0; y < ny - 1; y++)
      for (let x = 0; x < nx - 1; x++) {
        const i = z * sz + y * sy + x;
        let inside = 0;
        for (const c of corner) if (value[i + c] < 0) inside++;
        if (!inside || inside === 8) continue;
        let px = 0;
        let py = 0;
        let pz = 0;
        let k = 0;
        for (let e = 0; e < 24; e += 2) {
          const a = edges[e], b = edges[e + 1];
          const va = value[i + corner[a]], vb = value[i + corner[b]];
          if (va < 0 === vb < 0) continue;
          const t = va / (va - vb);
          px += (a & 1) + ((b & 1) - (a & 1)) * t;
          py += ((a >> 1) & 1) + (((b >> 1) & 1) - ((a >> 1) & 1)) * t;
          pz += (a >> 2) + ((b >> 2) - (a >> 2)) * t;
          k++;
        }
        cell[i] = out.length / 3;
        out.push(org[0] + (x + px / k) * h, org[1] + (y + py / k) * h, org[2] + (z + pz / k) * h);
      }
  const tri: number[] = [];
  const quad = (a: number, b: number, c: number, d: number, flip: boolean): void => {
    // Split along the shorter way across, for a smoother skin
    const l = (p: number, q: number): number => (out[p * 3] - out[q * 3]) ** 2 + (out[p * 3 + 1] - out[q * 3 + 1]) ** 2 + (out[p * 3 + 2] - out[q * 3 + 2]) ** 2;
    const [p, q, r, s] = flip ? [d, c, b, a] : [a, b, c, d];
    if (l(p, r) <= l(q, s)) tri.push(p, q, r, p, r, s);
    else tri.push(p, q, s, q, r, s);
  };
  for (let z = 1; z < nz - 1; z++)
    for (let y = 1; y < ny - 1; y++)
      for (let x = 1; x < nx - 1; x++) {
        const i = z * sz + y * sy + x;
        const a = value[i] < 0;
        if (a !== value[i + 1] < 0) quad(cell[i - sy - sz], cell[i - sz], cell[i], cell[i - sy], !a);
        if (a !== value[i + sy] < 0) quad(cell[i - 1 - sz], cell[i - 1], cell[i], cell[i - sz], !a);
        if (a !== value[i + sz] < 0) quad(cell[i - 1 - sy], cell[i - sy], cell[i], cell[i - 1], !a);
      }
  if (!tri.length) return null;
  if (options.base) {
    // The cut above the floor is a little ragged, and carried down every notch became a groove: even out that strip,
    // sideways only, so the base stays flat
    const count = out.length / 3;
    const hold = new Float32Array(count);
    for (let i = 0; i < count; i++) hold[i] = Math.max(0, Math.min(1, 2 - (2 * out[i * 3 + 1]) / reach));
    for (let round = 0; round < 10; round++) {
      const sum = new Float32Array(count * 3);
      for (let t = 0; t < tri.length; t++) {
        const a = tri[t];
        const b = tri[t % 3 === 2 ? t - 2 : t + 1];
        if (!hold[a]) continue;
        sum[a * 3] += out[b * 3];
        sum[a * 3 + 1]++;
        sum[a * 3 + 2] += out[b * 3 + 2];
      }
      for (let i = 0; i < count; i++) {
        if (!sum[i * 3 + 1]) continue;
        const w = 0.6 * hold[i];
        out[i * 3] += (sum[i * 3] / sum[i * 3 + 1] - out[i * 3]) * w;
        out[i * 3 + 2] += (sum[i * 3 + 2] / sum[i * 3 + 1] - out[i * 3 + 2]) * w;
      }
    }
  }
  let volume = 0;
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
    volume +=
      (out[a] * (out[b + 1] * out[c + 2] - out[b + 2] * out[c + 1]) +
        out[a + 1] * (out[b + 2] * out[c] - out[b] * out[c + 2]) +
        out[a + 2] * (out[b] * out[c + 1] - out[b + 1] * out[c])) / 6;
  }
  // Printers and CAD count z as up: stand it on z = 0, centred. Measured on the solid itself, as loose bits are gone
  const least = [Infinity, Infinity, Infinity];
  const most = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < out.length; i++) {
    least[i % 3] = Math.min(least[i % 3], out[i]);
    most[i % 3] = Math.max(most[i % 3], out[i]);
  }
  const result = new Float32Array(out.length);
  for (let i = 0; i < out.length; i += 3) {
    result[i] = out[i] - (least[0] + most[0]) / 2;
    result[i + 1] = -(out[i + 2] - (least[2] + most[2]) / 2);
    result[i + 2] = out[i + 1] - least[1];
  }
  return { positions: result, indices: Uint32Array.from(tri), volume };
}

/** The solid as a binary STL file, sizes multiplied by `scale` (to millimetres) */
export function solidToStl(solid: SolidMesh, scale: number): ArrayBuffer {
  const { positions: p, indices: t } = solid;
  const count = t.length / 3;
  const buffer = new ArrayBuffer(84 + count * 50);
  const view = new DataView(buffer);
  'DepthForge 3D solid, millimetres'.split('').forEach((c, i) => view.setUint8(i, c.charCodeAt(0)));
  view.setUint32(80, count, true);
  let o = 84;
  for (let i = 0; i < t.length; i += 3) {
    const v = [t[i] * 3, t[i + 1] * 3, t[i + 2] * 3].map((a) => [Math.fround(p[a] * scale), Math.fround(p[a + 1] * scale), Math.fround(p[a + 2] * scale)]);
    const u = v[1].map((q, k) => q - v[0][k]);
    const w = v[2].map((q, k) => q - v[0][k]);
    const nrm = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const l = Math.hypot(...nrm) || 1;
    for (const q of [nrm.map((k) => k / l), ...v]) for (const k of q) {
      view.setFloat32(o, k, true);
      o += 4;
    }
    o += 2;
  }
  return buffer;
}

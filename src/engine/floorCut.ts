/**
 * Lifts an item off what it stands on, also when that is soft: a blanket or a cushion is never flat, and what bulges
 * above a flat cut would stay behind as scraps round the item. So the ground is followed as a gently bending sheet,
 * and only what rises clearly out of it, in one piece, is the item.
 */
export interface Ground {
  centre: ArrayLike<number>;
  radius: number;
  up: ArrayLike<number>;
  floor: number;
}

/** Triangles of the item, or null when nothing stands out clearly */
export function liftOffGround(pos: Float32Array, tri: Uint32Array, spot: Ground, above: number): Uint32Array | null {
  const l = Math.hypot(spot.up[0], spot.up[1], spot.up[2]);
  const up = [spot.up[0] / l, spot.up[1] / l, spot.up[2] / l];
  const s = Math.abs(up[0]) < 0.8 ? [1, 0, 0] : [0, 0, 1];
  let a = [s[1] * up[2] - s[2] * up[1], s[2] * up[0] - s[0] * up[2], s[0] * up[1] - s[1] * up[0]];
  const la = Math.hypot(a[0], a[1], a[2]);
  a = a.map((v) => v / la);
  const b = [up[1] * a[2] - up[2] * a[1], up[2] * a[0] - up[0] * a[2], up[0] * a[1] - up[1] * a[0]];
  const { radius } = spot;
  const nv = pos.length / 3;
  const N = 56;
  const cell = (radius * 2.6) / N;
  const X = new Float32Array(nv);
  const Y = new Float32Array(nv);
  const H = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    const x = pos[i * 3] - spot.centre[0];
    const y = pos[i * 3 + 1] - spot.centre[1];
    const z = pos[i * 3 + 2] - spot.centre[2];
    X[i] = (x * a[0] + y * a[1] + z * a[2]) / cell + N / 2;
    Y[i] = (x * b[0] + y * b[1] + z * b[2]) / cell + N / 2;
    H[i] = pos[i * 3] * up[0] + pos[i * 3 + 1] * up[1] + pos[i * 3 + 2] * up[2] - spot.floor;
  }
  // --- the top of whatever is there, cell by cell
  const top = new Float32Array(N * N).fill(-Infinity);
  for (let i = 0; i < nv; i++) {
    const x = Math.floor(X[i]);
    const y = Math.floor(Y[i]);
    if (x >= 0 && y >= 0 && x < N && y < N && H[i] > top[y * N + x]) top[y * N + x] = H[i];
  }
  const known: number[] = [];
  for (let i = 0; i < N * N; i++) if (top[i] > -Infinity) known.push(i);
  if (known.length < 60) return null;
  // --- a stiff sheet laid over the ground. What rises above it pulls less and less, so it settles underneath the item
  const sheet = new Float64Array(N * N);
  const pull = new Float64Array(N * N);
  const tol = radius * 0.03;
  const stiff = 60;
  for (let round = 0; round < 14; round++) {
    for (let i = 0; i < N * N; i++) {
      if (top[i] === -Infinity) {
        pull[i] = 0;
        continue;
      }
      const e = top[i] - sheet[i];
      pull[i] = e > 0 ? 1 / (1 + (e / tol) ** 2) ** 2 : 1 / (1 + (e / (3 * tol)) ** 2);
    }
    for (let it = 0; it < 220; it++)
      for (let y = 0; y < N; y++)
        for (let x = 0; x < N; x++) {
          const i = y * N + x;
          // Bending, not slope, costs: each spot wants to lie on the straight line through its neighbours
          let sum = 0;
          let n = 0;
          if (x > 0 && x < N - 1) {
            sum += (sheet[i - 1] + sheet[i + 1]) / 2;
            n++;
          } else {
            const d = x ? -1 : 1;
            sum += 2 * sheet[i + d] - sheet[i + 2 * d];
            n++;
          }
          if (y > 0 && y < N - 1) {
            sum += (sheet[i - N] + sheet[i + N]) / 2;
            n++;
          } else {
            const d = y ? -N : N;
            sum += 2 * sheet[i + d] - sheet[i + 2 * d];
            n++;
          }
          const w = pull[i];
          sheet[i] += 0.9 * ((w * (w ? top[i] : 0) + (stiff / 100) * (sum / n)) / (w + stiff / 100) - sheet[i]);
        }
  }
  const ground = (i: number): number => {
    const x = Math.max(0, Math.min(N - 1.001, X[i] - 0.5));
    const y = Math.max(0, Math.min(N - 1.001, Y[i] - 0.5));
    const x0 = x | 0;
    const y0 = y | 0;
    const fx = x - x0;
    const fy = y - y0;
    const j = y0 * N + x0;
    return (sheet[j] * (1 - fx) + sheet[j + 1] * fx) * (1 - fy) + (sheet[j + N] * (1 - fx) + sheet[j + N + 1] * fx) * fy;
  };
  const rise = new Float32Array(nv);
  for (let i = 0; i < nv; i++) rise[i] = H[i] - ground(i);
  const reach = (radius * 1.1) / cell;
  const ok = (i: number): boolean => rise[i] > above && Math.hypot(X[i] - N / 2, Y[i] - N / 2) < reach;
  const keep: number[] = [];
  for (let t = 0; t < tri.length; t += 3) if (ok(tri[t]) && ok(tri[t + 1]) && ok(tri[t + 2])) keep.push(tri[t], tri[t + 1], tri[t + 2]);
  // --- one piece: the biggest, by volume above the ground rather than by area, as scraps are flat
  const parent = Int32Array.from({ length: nv }, (_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let t = 0; t < keep.length; t += 3) {
    parent[find(keep[t + 1])] = find(keep[t]);
    parent[find(keep[t + 2])] = find(keep[t]);
  }
  const bulk = new Map<number, number>();
  for (let t = 0; t < keep.length; t += 3) {
    const r = find(keep[t]);
    bulk.set(r, (bulk.get(r) ?? 0) + rise[keep[t]]);
  }
  let main = -1;
  let most = 0;
  for (const [r, v] of bulk) if (v > most) {
    most = v;
    main = r;
  }
  if (main < 0) return null;
  // Parts of the item that hang on by a gap (a strap, a thin handle) are nearly as bulky as they are tall; scraps are not
  const out: number[] = [];
  for (let t = 0; t < keep.length; t += 3) {
    const r = find(keep[t]);
    if (r === main || bulk.get(r)! > most * 0.2) out.push(keep[t], keep[t + 1], keep[t + 2]);
  }
  return out.length > 300 ? Uint32Array.from(out) : null;
}

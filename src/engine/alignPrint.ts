import * as THREE from 'three';

/**
 * Puts the pictures of a hand-turned item exactly in place by its printing.
 *
 * How the item was turned is followed from picture to picture, and small slips add up: the same letter can lie a few
 * pixels beside itself in two pictures taken seconds apart. On the model that shows as doubled or torn print. Here
 * every pair of pictures that see the same side is compared: a bit of print is looked up in the other picture, on the
 * item's surface, and all the small shifts found are settled together by moving and turning the cameras a little.
 */

export interface PrintView {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  /** space -> camera, row by row */
  r: Float64Array;
  cam: THREE.Vector3;
  /** Distance of each pixel, and how sure it is (0 = not the item) */
  dist: Float32Array;
  conf: Float32Array;
  rgb: Uint8ClampedArray;
}

/** Corners of the print: places whose surroundings change in every direction */
function corners(g: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  const xx = new Float32Array(w * h);
  const xy = new Float32Array(w * h);
  const yy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const a = (g[i + 1] - g[i - 1]) / 2;
      const b = (g[i + w] - g[i - w]) / 2;
      xx[i] = a * a;
      xy[i] = a * b;
      yy[i] = b * b;
    }
  for (let y = 4; y < h - 4; y++)
    for (let x = 4; x < w - 4; x++) {
      let a = 0;
      let b = 0;
      let c = 0;
      for (let dy = -3; dy <= 3; dy++)
        for (let j = (y + dy) * w + x - 3; j <= (y + dy) * w + x + 3; j++) {
          a += xx[j];
          b += xy[j];
          c += yy[j];
        }
      out[y * w + x] = Math.sqrt(Math.max(0, (a + c) / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b)) / 49);
    }
  return out;
}

function soften(g: Float32Array, w: number, h: number): Float32Array {
  const a = new Float32Array(g.length);
  const b = g.slice();
  for (let y = 0; y < h; y++) for (let x = 1; x < w - 1; x++) a[y * w + x] = (g[y * w + x - 1] + 2 * g[y * w + x] + g[y * w + x + 1]) / 4;
  for (let y = 1; y < h - 1; y++) for (let x = 0; x < w; x++) b[y * w + x] = (a[(y - 1) * w + x] + 2 * a[y * w + x] + a[(y + 1) * w + x]) / 4;
  return b;
}

interface Match {
  k: number;
  l: number;
  i: number;
  /** Where the other picture has it, along the surface, in pixels */
  x: number;
  y: number;
  sure: number;
}

export function alignPrint(views: PrintView[], pos: Float32Array, nor: Float32Array): void {
  const K = views.length;
  const nv = pos.length / 3;
  const gray = views.map(({ rgb, w, h }) => {
    const g = new Float32Array(w * h);
    for (let i = 0; i < g.length; i++) g[i] = 0.3 * rgb[i * 3] + 0.59 * rgb[i * 3 + 1] + 0.11 * rgb[i * 3 + 2];
    return g;
  });
  const soft = gray.map((g, k) => soften(soften(g, views[k].w, views[k].h), views[k].w, views[k].h));
  // --- which picture sees which bit of surface, and how much is printed there
  const seen: Float32Array[] = [];
  const at = (v: PrintView, x: number, y: number, z: number, o: Float64Array) => {
    const X = x - v.cam.x;
    const Y = y - v.cam.y;
    const Z = z - v.cam.z;
    const cz = -(v.r[6] * X + v.r[7] * Y + v.r[8] * Z);
    o[0] = ((v.r[0] * X + v.r[1] * Y + v.r[2] * Z) / (cz * v.tanX) + 1) * 0.5 * (v.w - 1);
    o[1] = (1 - (v.r[3] * X + v.r[4] * Y + v.r[5] * Z) / (cz * v.tanY)) * 0.5 * (v.h - 1);
    o[2] = cz;
  };
  const o = new Float64Array(3);
  const facing = (v: PrintView, i: number): number => {
    const X = pos[i * 3] - v.cam.x;
    const Y = pos[i * 3 + 1] - v.cam.y;
    const Z = pos[i * 3 + 2] - v.cam.z;
    return -(nor[i * 3] * X + nor[i * 3 + 1] * Y + nor[i * 3 + 2] * Z) / Math.hypot(X, Y, Z);
  };
  let pixel = 0;
  views.forEach((v, k) => {
    const s = new Float32Array(nv);
    const c = corners(gray[k], v.w, v.h);
    let n = 0;
    let sum = 0;
    for (let i = 0; i < nv; i++) {
      if (facing(v, i) < 0.35) continue;
      at(v, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], o);
      const x = Math.round(o[0]);
      const y = Math.round(o[1]);
      if (x < 12 || y < 12 || x > v.w - 13 || y > v.h - 13) continue;
      const p = y * v.w + x;
      if (!(v.conf[p] > 0) || Math.abs(v.dist[p] - o[2]) > 0.03 * o[2]) continue;
      // The whole piece looked at must be item, not hand or background
      if (!(v.conf[p - 6] > 0 && v.conf[p + 6] > 0 && v.conf[p - 6 * v.w] > 0 && v.conf[p + 6 * v.w] > 0)) continue;
      s[i] = 1 + c[p];
      sum += o[2];
      n++;
    }
    seen.push(s);
    pixel += n ? (((sum / n) * 2 * v.tanX) / (v.w - 1)) / K : 0;
  });
  // --- pairs of pictures that see the same side from about the same direction
  const pairs: [number, number][] = [];
  for (let k = 0; k < K; k++)
    for (let l = k + 1; l < K; l++) {
      let both = 0;
      let a = 0;
      let b = 0;
      for (let i = 0; i < nv; i += 3) {
        if (seen[k][i]) a++;
        if (seen[l][i]) b++;
        if (seen[k][i] && seen[l][i]) both++;
      }
      if (both > 0.25 * Math.min(a, b) && both > 60) pairs.push([k, l]);
    }
  // --- what is looked up: the most telling spots of each pair, spread out
  const t1 = new THREE.Vector3();
  const t2 = new THREE.Vector3();
  const nn = new THREE.Vector3();
  const frame = (i: number) => {
    nn.fromArray(nor, i * 3);
    t1.set(1, 0, 0);
    if (Math.abs(nn.x) > 0.7) t1.set(0, 1, 0);
    t1.addScaledVector(nn, -t1.dot(nn)).normalize();
    t2.crossVectors(nn, t1);
  };
  /** The surface around vertex i as picture k shows it: a square grid with `step` pixels between readings */
  const piece = (k: number, i: number, half: number, step: number, img: Float32Array, out: Float32Array, dx = 0, dy = 0): boolean => {
    const v = views[k];
    let j = 0;
    for (let b = -half; b <= half; b++)
      for (let a = -half; a <= half; a++, j++) {
        const A = (a * step + dx) * pixel;
        const B = (b * step + dy) * pixel;
        at(v, pos[i * 3] + t1.x * A + t2.x * B, pos[i * 3 + 1] + t1.y * A + t2.y * B, pos[i * 3 + 2] + t1.z * A + t2.z * B, o);
        const x = Math.floor(o[0]);
        const y = Math.floor(o[1]);
        if (!(x >= 0 && y >= 0 && x < v.w - 1 && y < v.h - 1)) return false;
        const fx = o[0] - x;
        const fy = o[1] - y;
        const p = y * v.w + x;
        out[j] = (img[p] * (1 - fx) + img[p + 1] * fx) * (1 - fy) + (img[p + v.w] * (1 - fx) + img[p + v.w + 1] * fx) * fy;
      }
    return true;
  };
  /** Best place of a small piece inside a bigger one: likeness of every shift, then the peak to a fraction of a step */
  const look = (small: Float32Array, hs: number, big: Float32Array, hb: number, map: Float32Array): { x: number; y: number; like: number; other: number } => {
    const n = 2 * hs + 1;
    const m = 2 * hb + 1;
    const R = hb - hs;
    const N = 2 * R + 1;
    let mean = 0;
    for (let j = 0; j < n * n; j++) mean += small[j];
    mean /= n * n;
    let ss = 0;
    for (let j = 0; j < n * n; j++) ss += (small[j] - mean) ** 2;
    let best = 0;
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        let sb = 0;
        let sbb = 0;
        let sab = 0;
        for (let b = 0; b < n; b++) {
          let q = (y + b) * m + x;
          let j = b * n;
          for (let a = 0; a < n; a++, q++, j++) {
            const c = big[q];
            sb += c;
            sbb += c * c;
            sab += c * (small[j] - mean);
          }
        }
        const vb = sbb - (sb * sb) / (n * n);
        const c = sab / Math.sqrt(Math.max(1e-6, ss * vb));
        map[y * N + x] = c;
        if (c > map[best]) best = y * N + x;
      }
    const bx = best % N;
    const by = (best / N) | 0;
    let other = -1;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (Math.max(Math.abs(x - bx), Math.abs(y - by)) > 2) other = Math.max(other, map[y * N + x]);
    const peak = (l: number, c: number, r: number) => (l - r) / Math.min(-1e-6, 2 * (l - 2 * c + r));
    const edge = bx === 0 || by === 0 || bx === N - 1 || by === N - 1;
    return {
      x: bx - R + (edge ? 0 : peak(map[best - 1], map[best], map[best + 1])),
      y: by - R + (edge ? 0 : peak(map[best - N], map[best], map[best + N])),
      like: edge ? 0 : map[best],
      other,
    };
  };
  const small = new Float32Array(400);
  const big = new Float32Array(1600);
  const map = new Float32Array(900);
  const wanted: { k: number; l: number; i: number }[] = [];
  const taken = new Int32Array(1 << 16);
  let mark = 0;
  for (const [k, l] of pairs) {
    const c: number[] = [];
    for (let i = 0; i < nv; i++) if (seen[k][i] > 5 && seen[l][i] > 5) c.push(i);
    c.sort((a, b) => Math.min(seen[k][b], seen[l][b]) - Math.min(seen[k][a], seen[l][a]));
    mark++;
    let n = 0;
    for (const i of c) {
      if (n >= 40) break;
      at(views[k], pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], o);
      const cx = Math.floor(o[0] / 9);
      const cy = Math.floor(o[1] / 9);
      let free = true;
      for (let y = -1; y <= 1 && free; y++) for (let x = -1; x <= 1 && free; x++) if (taken[((cy + y) * 128 + cx + x) & 65535] === mark) free = false;
      if (!free) continue;
      taken[(cy * 128 + cx) & 65535] = mark;
      wanted.push({ k, l, i });
      n++;
    }
  }

  // --- find, settle, and look again from the better places
  const move = new Float64Array(6);
  for (let round = 0; round < 3; round++) {
    const found: Match[] = [];
    for (const { k, l, i } of wanted) {
      frame(i);
      let dx = 0;
      let dy = 0;
      if (round === 0) {
        if (!piece(k, i, 4, 2, soft[k], small) || !piece(l, i, 10, 2, soft[l], big)) continue;
        const a = look(small, 4, big, 10, map);
        if (a.like < 0.75 || a.like - a.other < 0.06) continue;
        dx = Math.round(a.x * 2);
        dy = Math.round(a.y * 2);
      }
      const R = round === 0 ? 3 : 4;
      if (!piece(k, i, 6, 1, gray[k], small) || !piece(l, i, 6 + R, 1, gray[l], big, dx, dy)) continue;
      const a = look(small, 6, big, 6 + R, map);
      if (a.like < 0.8) continue;
      found.push({ k, l, i, x: dx + a.x, y: dy + a.y, sure: a.like });
    }
    if (found.length < 20) return;
    // Each camera may turn (3) and move (3). What that does to the place on the surface a pixel points at:
    const n = K * 6;
    const slide = (v: PrintView, i: number, out: Float64Array) => {
      const d = [pos[i * 3] - v.cam.x, pos[i * 3 + 1] - v.cam.y, pos[i * 3 + 2] - v.cam.z];
      const nd = nn.x * d[0] + nn.y * d[1] + nn.z * d[2];
      for (let c = 0; c < 6; c++) {
        let qx: number;
        let qy: number;
        let qz: number;
        if (c < 3) {
          // a turn about the camera itself
          qx = c === 1 ? d[2] : c === 2 ? -d[1] : 0;
          qy = c === 0 ? -d[2] : c === 2 ? d[0] : 0;
          qz = c === 0 ? d[1] : c === 1 ? -d[0] : 0;
        } else {
          qx = c === 3 ? 1 : 0;
          qy = c === 4 ? 1 : 0;
          qz = c === 5 ? 1 : 0;
        }
        const s = (nn.x * qx + nn.y * qy + nn.z * qz) / nd;
        qx -= d[0] * s;
        qy -= d[1] * s;
        qz -= d[2] * s;
        out[c] = (t1.x * qx + t1.y * qy + t1.z * qz) / pixel;
        out[6 + c] = (t2.x * qx + t2.y * qy + t2.z * qz) / pixel;
      }
    };
    const sk = new Float64Array(found.length * 12);
    const sl = new Float64Array(found.length * 12);
    const tmp = new Float64Array(12);
    found.forEach((m, j) => {
      frame(m.i);
      slide(views[m.k], m.i, tmp);
      sk.set(tmp, j * 12);
      slide(views[m.l], m.i, tmp);
      sl.set(tmp, j * 12);
    });
    // Without print to say so a camera stays where it is
    const rest = new Float64Array(n * n);
    views.forEach((v, k) => {
      let c = 0;
      for (let i = 0; i < nv; i += 11) if (seen[k][i]) c++;
      for (let i = 0; i < nv; i += 11) {
        if (!seen[k][i]) continue;
        frame(i);
        slide(v, i, tmp);
        for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++) rest[(k * 6 + a) * n + k * 6 + b] += ((tmp[a] * tmp[b] + tmp[6 + a] * tmp[6 + b]) * 0.5) / c;
      }
      for (let a = 0; a < 6; a++) rest[(k * 6 + a) * n + k * 6 + a] += 1e-3 / pixel;
    });
    const x = new Float64Array(n);
    for (let it = 0; it < 12; it++) {
      const A = rest.slice();
      const B = new Float64Array(n);
      const slack = Math.max(0.6, 3 * 0.7 ** it);
      for (let j = 0; j < found.length; j++) {
        const m = found[j];
        const a = m.k * 6;
        const b = m.l * 6;
        const e = [-m.x, -m.y];
        for (let r = 0; r < 2; r++) for (let c = 0; c < 6; c++) e[r] += sk[j * 12 + r * 6 + c] * x[a + c] - sl[j * 12 + r * 6 + c] * x[b + c];
        const w = m.sure / (1 + (e[0] * e[0] + e[1] * e[1]) / (slack * slack)) ** 2;
        for (let r = 0; r < 2; r++) {
          const want = r ? m.y : m.x;
          for (let c = 0; c < 6; c++) {
            const p = sk[j * 12 + r * 6 + c] * w;
            const q = -sl[j * 12 + r * 6 + c] * w;
            for (let d = 0; d < 6; d++) {
              A[(a + c) * n + a + d] += p * sk[j * 12 + r * 6 + d];
              A[(a + c) * n + b + d] -= p * sl[j * 12 + r * 6 + d];
              A[(b + c) * n + a + d] += q * sk[j * 12 + r * 6 + d];
              A[(b + c) * n + b + d] -= q * sl[j * 12 + r * 6 + d];
            }
            B[a + c] += p * want;
            B[b + c] += q * want;
          }
        }
      }
      // plain elimination: the matrix is symmetric and positive
      for (let p = 0; p < n; p++) {
        const d = A[p * n + p];
        for (let r = p + 1; r < n; r++) {
          const f = A[r * n + p] / d;
          if (!f) continue;
          for (let c = p; c < n; c++) A[r * n + c] -= f * A[p * n + c];
          B[r] -= f * B[p];
        }
      }
      for (let r = n - 1; r >= 0; r--) {
        let v = B[r];
        for (let c = r + 1; c < n; c++) v -= A[r * n + c] * x[c];
        x[r] = v / A[r * n + r];
      }
    }
    views.forEach((v, k) => {
      for (let c = 0; c < 6; c++) move[c] = x[k * 6 + c];
      const q = new THREE.Quaternion();
      const turn = new THREE.Vector3(move[0], move[1], move[2]);
      const angle = turn.length();
      if (angle > 0) q.setFromAxisAngle(turn.multiplyScalar(1 / angle), angle);
      const rows = [0, 3, 6].map((a) => new THREE.Vector3(v.r[a], v.r[a + 1], v.r[a + 2]).applyQuaternion(q));
      rows.forEach((row, a) => {
        v.r[a * 3] = row.x;
        v.r[a * 3 + 1] = row.y;
        v.r[a * 3 + 2] = row.z;
      });
      v.cam = v.cam.clone().add(new THREE.Vector3(move[3], move[4], move[5]));
    });
  }
}

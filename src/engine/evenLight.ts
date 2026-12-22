/**
 * Even light for an item that was turned by hand in front of the phone.
 *
 * The phone and the lamps stood still while the item turned, so the same spot is bright in one picture and dark in
 * another. Pasted together, such pictures give light and dark patches. But how much light a spot gets depends only on
 * which way the surface faces AS SEEN FROM THE PHONE, and that rule is the same in every picture:
 *
 *   look(picture, spot) = own colour(spot) x light(direction as seen from the phone) x exposure(picture)
 *
 * Every spot seen in two or more pictures says something about the light, whatever its own colour is. Solved over the
 * whole item this gives the light, and dividing it out leaves the item's own colours, as in soft light from all sides.
 */

/** Smooth functions of a direction (x right, y up, z towards the phone): enough for lamps, windows and bright walls */
const SHAPES = 8;
const shapes = (x: number, y: number, z: number, out: Float64Array): void => {
  out[0] = x;
  out[1] = y;
  out[2] = z;
  out[3] = x * y;
  out[4] = y * z;
  out[5] = z * x;
  out[6] = x * x - y * y;
  out[7] = 3 * z * z - 1;
};

/** Solves A x = B for a symmetric positive A (n x n) and several right-hand sides, in place; the answer ends up in B */
function solve(A: Float64Array, n: number, B: Float64Array, sides: number): void {
  for (let p = 0; p < n; p++) {
    const d = A[p * n + p];
    for (let r = p + 1; r < n; r++) {
      const f = A[r * n + p] / d;
      if (!f) continue;
      for (let c = p; c < n; c++) A[r * n + c] -= f * A[p * n + c];
      for (let s = 0; s < sides; s++) B[r * sides + s] -= f * B[p * sides + s];
    }
  }
  for (let r = n - 1; r >= 0; r--)
    for (let s = 0; s < sides; s++) {
      let v = B[r * sides + s];
      for (let c = r + 1; c < n; c++) v -= A[r * n + c] * B[c * sides + s];
      B[r * sides + s] = v / A[r * n + r];
    }
}

export interface LitPicture {
  w: number;
  h: number;
  /** Turns a direction in space into one seen from the phone, row by row */
  r: Float64Array;
}

/**
 * For every picture, vertex and colour, the factor that takes the light out ((k * nv + i) * 3 + c), or null when too
 * little was seen twice. `weight`, `tone`, `vu`, `vv`: how well each picture shows each vertex, its colour there (0-255)
 * and where in the picture that is.
 */
export function evenLight(
  views: LitPicture[],
  nor: Float32Array,
  weight: Float32Array,
  tone: ArrayLike<number>,
  vu: Float32Array,
  vv: Float32Array
): Float32Array | null {
  const nv = nor.length / 3;
  const K = views.length;
  const n = SHAPES + K;
  // --- the samples: each vertex with the pictures that show it well enough
  const at = new Int32Array(nv + 1);
  const who: number[] = [];
  for (let i = 0; i < nv; i++) {
    let best = 0;
    for (let k = 0; k < K; k++) best = Math.max(best, weight[k * nv + i]);
    for (let k = 0; k < K; k++) if (weight[k * nv + i] > best * 0.02) who.push(k);
    at[i + 1] = who.length;
  }
  const S = who.length;
  const look = new Float32Array(S * 3);
  const form = new Float32Array(S * SHAPES);
  const say = new Float32Array(S);
  const trust = new Float32Array(S).fill(1);
  const b = new Float64Array(SHAPES);
  let twice = 0;
  for (let i = 0; i < nv; i++) {
    if (at[i + 1] - at[i] > 1) twice++;
    for (let s = at[i]; s < at[i + 1]; s++) {
      const q = who[s] * nv + i;
      const { r } = views[who[s]];
      const x = nor[i * 3];
      const y = nor[i * 3 + 1];
      const z = nor[i * 3 + 2];
      shapes(r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z, b);
      form.set(b, s * SHAPES);
      let top = 0;
      for (let c = 0; c < 3; c++) {
        look[s * 3 + c] = Math.log(tone[q * 3 + c] + 4);
        top = Math.max(top, tone[q * 3 + c]);
      }
      // Many fair pictures should outvote one very good one; burnt-out spots don't tell how bright they were
      say[s] = Math.sqrt(weight[q]) * (top > 250 ? 0.1 : 1);
    }
  }
  if (twice < 200) return null;

  // --- 1. The light, the same for all pictures, and each picture's exposure
  const light = new Float64Array(n * 3);
  const mb = new Float64Array(SHAPES);
  const ml = new Float64Array(3);
  for (let round = 0; round < 12; round++) {
    const A = new Float64Array(n * n);
    const B = new Float64Array(n * 3);
    let all = 0;
    for (let i = 0; i < nv; i++) {
      const s0 = at[i];
      const s1 = at[i + 1];
      if (s1 - s0 < 2) continue;
      let ws = 0;
      mb.fill(0);
      ml.fill(0);
      for (let s = s0; s < s1; s++) {
        const w = say[s] * trust[s];
        ws += w;
        for (let a = 0; a < SHAPES; a++) mb[a] += w * form[s * SHAPES + a];
        for (let c = 0; c < 3; c++) ml[c] += w * look[s * 3 + c];
      }
      if (!(ws > 0)) continue;
      all += ws;
      for (let a = 0; a < SHAPES; a++) mb[a] /= ws;
      for (let c = 0; c < 3; c++) ml[c] /= ws;
      // The spot's own colour is unknown, so only differences between its pictures count
      for (let s = s0; s < s1; s++) {
        const w = say[s] * trust[s];
        const k = SHAPES + who[s];
        for (let a = 0; a < SHAPES; a++) {
          const d = w * (form[s * SHAPES + a] - mb[a]);
          for (let e = 0; e < SHAPES; e++) A[a * n + e] += d * (form[s * SHAPES + e] - mb[e]);
          A[a * n + k] += d;
          A[k * n + a] += d;
          for (let c = 0; c < 3; c++) B[a * 3 + c] += d * (look[s * 3 + c] - ml[c]);
        }
        A[k * n + k] += w;
        for (let t = s0; t < s1; t++) A[k * n + SHAPES + who[t]] -= (w * say[t] * trust[t]) / ws;
        for (let c = 0; c < 3; c++) B[k * 3 + c] += w * (look[s * 3 + c] - ml[c]);
      }
    }
    // What the pictures can't tell stays at "no change"
    for (let a = 0; a < n; a++) A[a * n + a] += all * (a < SHAPES ? 1e-3 : 1e-2);
    solve(A, n, B, 3);
    light.set(B);
    for (let i = 0; i < nv; i++) {
      const s0 = at[i];
      const s1 = at[i + 1];
      if (s1 - s0 < 2) continue;
      settle(s0, s1);
    }
  }

  /** How far each look at a vertex is from the usual one, once the light is out; odd ones lose their say */
  function settle(s0: number, s1: number): void {
    ml.fill(0);
    let ws = 0;
    for (let s = s0; s < s1; s++) {
      const w = say[s] * trust[s];
      ws += w;
      for (let c = 0; c < 3; c++) ml[c] += w * plain(s, c);
    }
    for (let s = s0; s < s1; s++) {
      let e = 0;
      for (let c = 0; c < 3; c++) e += (plain(s, c) - ml[c] / ws) ** 2;
      trust[s] = 1 / (1 + e / 3 / 0.0144);
    }
  }
  function plain(s: number, c: number): number {
    let v = look[s * 3 + c] - light[(SHAPES + who[s]) * 3 + c];
    for (let a = 0; a < SHAPES; a++) v -= form[s * SHAPES + a] * light[a * 3 + c];
    return v;
  }

  // Each spot's own colour, agreed on by its pictures
  const own = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    let ws = 0;
    for (let s = at[i]; s < at[i + 1]; s++) {
      const w = say[s] * trust[s];
      ws += w;
      for (let c = 0; c < 3; c++) own[i * 3 + c] += w * plain(s, c);
    }
    if (ws > 0) for (let c = 0; c < 3; c++) own[i * 3 + c] /= ws;
  }

  // --- 2. What the rule can't explain (a hand's shadow, a shine, a lamp close by) differs from the agreed colour over a
  // whole area. A coarse map over each picture catches that and leaves the print alone. Where a picture is far off it
  // loses its say; the rest is evened out softly, so that no picture stands out from its neighbours
  const out = new Float32Array(K * nv * 3);
  const mean = new Float64Array(3);
  let mw = 0;
  for (let i = 0; i < nv; i++)
    for (let s = at[i]; s < at[i + 1]; s++) {
      const w = weight[who[s] * nv + i];
      mw += w;
      for (let c = 0; c < 3; c++) mean[c] += w * (look[s * 3 + c] - plain(s, c));
    }
  const maps = views.map(({ w, h }) => new SoftMap(w, h, 14, 4));
  const d = new Float32Array(4);
  for (let i = 0; i < nv; i++)
    for (let s = at[i]; s < at[i + 1]; s++) {
      d[3] = 0;
      for (let c = 0; c < 3; c++) {
        d[c] = Math.max(-0.6, Math.min(0.6, own[i * 3 + c] - plain(s, c)));
        d[3] += (d[c] * d[c]) / 3;
      }
      maps[who[s]].add(vu[who[s] * nv + i], vv[who[s] * nv + i], say[s], d);
    }
  for (let k = 0; k < K; k++) {
    const { r } = views[k];
    maps[k].soften(2);
    for (let i = 0; i < nv; i++) {
      const q = k * nv + i;
      const x = nor[i * 3];
      const y = nor[i * 3 + 1];
      const z = nor[i * 3 + 2];
      shapes(r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z, b);
      d.fill(0);
      if (weight[q] > 0) maps[k].read(vu[q], vv[q], d, 0.02);
      for (let c = 0; c < 3; c++) {
        let v = light[(SHAPES + k) * 3 + c] - mean[c] / mw;
        for (let a = 0; a < SHAPES; a++) v += b[a] * light[a * 3 + c];
        out[q * 3 + c] = Math.exp(d[c] - v);
      }
      weight[q] /= (1 + d[3] / 0.015) ** 2;
    }
  }
  return out;
}

/**
 * A photo can be sharp at one end and smeared at the other, because the item was turning. Compares how much fine
 * contrast each photo keeps with what the others show on the same spots, area by area, and lets the sharp ones win.
 */
export function preferSharp(
  views: { w: number; h: number; rgb: Uint8ClampedArray }[],
  weight: Float32Array,
  vu: Float32Array,
  vv: Float32Array,
  even: Float32Array
): void {
  const K = views.length;
  const nv = weight.length / K;
  const CELL = 32;
  const contrast = new Float32Array(weight.length);
  for (let k = 0; k < K; k++) {
    const { rgb, w, h } = views[k];
    for (let i = 0; i < nv; i++) {
      const q = k * nv + i;
      const x = Math.round(vu[q]);
      const y = Math.round(vv[q]);
      if (!(weight[q] > 0) || x < 3 || y < 3 || x > w - 4 || y > h - 4) continue;
      let e = 0;
      for (let b = -1; b <= 1; b++)
        for (let a = -1; a <= 1; a++) {
          const o = ((y + b) * w + x + a) * 3 + 1;
          e += (rgb[o + 3] - rgb[o - 3]) ** 2 + (rgb[o + w * 3] - rgb[o - w * 3]) ** 2;
        }
      contrast[q] = Math.log(Math.sqrt(e / 18) * even[q * 3 + 1] + 2);
    }
  }
  const usual = new Float32Array(nv);
  const telling = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    let ws = 0;
    let m = 0;
    for (let k = 0; k < K; k++) {
      const q = k * nv + i;
      if (!contrast[q]) continue;
      ws += weight[q];
      m += weight[q] * contrast[q];
    }
    if (!(ws > 0)) continue;
    usual[i] = m / ws;
    // Plain areas say nothing about sharpness
    telling[i] = Math.max(0, Math.exp(usual[i]) - 6);
  }
  const maps = views.map(({ w, h }, k) => {
    const map = new SoftMap(w, h, CELL, 1);
    for (let i = 0; i < nv; i++) {
      const q = k * nv + i;
      if (contrast[q] && telling[i]) map.add(vu[q], vv[q], telling[i], [contrast[q] - usual[i]]);
    }
    map.soften(2);
    return map;
  });
  const sharp = new Float32Array(1);
  for (let i = 0; i < nv; i++) {
    let top = -Infinity;
    for (let k = 0; k < K; k++) {
      const q = k * nv + i;
      if (!(weight[q] > 0)) continue;
      maps[k].read(vu[q], vv[q], sharp, 20);
      contrast[q] = sharp[0];
      top = Math.max(top, sharp[0]);
    }
    for (let k = 0; k < K; k++) {
      const q = k * nv + i;
      if (weight[q] > 0) weight[q] *= Math.exp(3 * (contrast[q] - top)) / Math.max(1, even[q * 3 + 1]);
    }
  }
}

/** A coarse map over a picture: gathers readings, spreads them softly, and gives the local average back anywhere */
class SoftMap {
  private cells: Float32Array;
  private gw: number;
  private gh: number;
  constructor(w: number, h: number, private cell: number, private n: number) {
    this.gw = Math.ceil(w / cell) + 2;
    this.gh = Math.ceil(h / cell) + 2;
    this.cells = new Float32Array(this.gw * this.gh * (n + 1));
  }
  /** The four cells round a place, and each one's part */
  private each(u: number, v: number, f: (cell: number, part: number) => void): void {
    const x = Math.max(0, Math.min(this.gw - 1.001, u / this.cell + 0.5));
    const y = Math.max(0, Math.min(this.gh - 1.001, v / this.cell + 0.5));
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const p = y0 * this.gw + x0;
    const s = this.n + 1;
    f(p * s, (1 - x + x0) * (1 - y + y0));
    f((p + 1) * s, (x - x0) * (1 - y + y0));
    f((p + this.gw) * s, (1 - x + x0) * (y - y0));
    f((p + this.gw + 1) * s, (x - x0) * (y - y0));
  }
  add(u: number, v: number, weight: number, value: ArrayLike<number>): void {
    this.each(u, v, (c, part) => {
      this.cells[c] += part * weight;
      for (let j = 0; j < this.n; j++) this.cells[c + 1 + j] += part * weight * value[j];
    });
  }
  soften(times: number): void {
    const { gw, gh } = this;
    const s = this.n + 1;
    for (let t = 0; t < times * 2; t++) {
      const step = t % 2 ? gw : 1;
      const from = this.cells;
      const to = from.slice();
      for (let y = 0; y < gh; y++)
        for (let x = 0; x < gw; x++) {
          if (t % 2 ? y === 0 || y === gh - 1 : x === 0 || x === gw - 1) continue;
          const p = (y * gw + x) * s;
          for (let j = 0; j < s; j++) to[p + j] = 0.25 * from[p - step * s + j] + 0.5 * from[p + j] + 0.25 * from[p + step * s + j];
        }
      this.cells = to;
    }
  }
  /** `doubt`: how much weight of "nothing to report" is mixed in, so a few stray readings don't count for much */
  read(u: number, v: number, out: Float32Array, doubt: number): void {
    let w = doubt;
    out.fill(0);
    this.each(u, v, (c, part) => {
      w += part * this.cells[c];
      for (let j = 0; j < this.n; j++) out[j] += part * this.cells[c + 1 + j];
    });
    for (let j = 0; j < this.n; j++) out[j] /= w;
  }
}

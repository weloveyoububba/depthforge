import { blur, clamp, reachOf } from './fourSides';

/**
 * The AI's outline can be off by a few percent: a strip of shadow under the item, a rounded-off corner. The
 * photo itself shows exactly where the item ends. Within a narrow band around the AI's line, this finds the
 * cheapest cut: along real edges in the picture, item colors inside, background colors outside.
 */
export function snapToPicture(rgb: Uint8ClampedArray, w: number, h: number, mask: Uint8Array): Uint8Array {
  const total = w * h;
  let area = 0;
  for (let i = 0; i < total; i++) area += mask[i];
  // Next to nothing, or no background to tell it apart from
  if (area < 400 || area > total * 0.93) return mask;
  const inn = reachOf(mask, w, h);
  const out = reachOf(Uint8Array.from(mask, (v) => 1 - v), w, h);
  const band = clamp(Math.sqrt(area) * 0.033, 4, 14);

  // Handles, spouts, antennas: the cheapest cut would simply lop them off
  const core = reachOf(Uint8Array.from(inn, (v) => (v > band * 0.9 ? 0 : 1)), w, h);
  const thin = (i: number) => mask[i] === 1 && core[i] > band * 0.9 + 1.5;

  // Softened a little: carpet and wood grain are not edges
  const lab = [0, 1, 2].map((c) => blur(Float32Array.from({ length: total }, (_, i) => Math.sqrt(rgb[i * 3 + c]) * 16), w, h, 1));
  const id = new Int32Array(total).fill(-1);
  const at: number[] = [];
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (inn[i] < band && out[i] < band) {
        id[i] = at.length;
        at.push(i);
      }
    }
  const n = at.length;
  if (n > 120_000) return mask;

  // --- Item colors and background colors near each part of the line
  const cell = Math.max(16, Math.round(band * 2.2));
  const gw = Math.ceil(w / cell);
  const gh = Math.ceil(h / cell);
  const bins = 10;
  const bin = (i: number) => {
    const [a, b, c] = lab.map((l) => clamp(Math.floor((l[i] / 256) * bins), 0, bins - 1));
    return (a * bins + b) * bins + c;
  };
  const B = bins ** 3;
  const inside: (Map<number, number> | undefined)[] = new Array(gw * gh);
  const outside: (Map<number, number> | undefined)[] = new Array(gw * gh);
  const add = (store: (Map<number, number> | undefined)[], i: number) => {
    const g = Math.floor(((i / w) | 0) / cell) * gw + Math.floor((i % w) / cell);
    const m = (store[g] ??= new Map());
    const b = bin(i);
    m.set(b, (m.get(b) ?? 0) + 1);
  };
  for (let i = 0; i < total; i++) {
    // Skip the uncertain strip right next to the line
    if (inn[i] > band * 0.45 && inn[i] < band * 4) add(inside, i);
    else if (out[i] > band * 0.45 && out[i] < band * 4) add(outside, i);
  }
  const share = (store: (Map<number, number> | undefined)[], i: number, b: number): number => {
    const gx = Math.floor((i % w) / cell);
    const gy = Math.floor(((i / w) | 0) / cell);
    let hit = 0;
    let all = 0;
    for (let y = Math.max(0, gy - 1); y <= Math.min(gh - 1, gy + 1); y++)
      for (let x = Math.max(0, gx - 1); x <= Math.min(gw - 1, gx + 1); x++) {
        const m = store[y * gw + x];
        if (!m) continue;
        for (const [k, v] of m) {
          all += v;
          if (k === b) hit += v;
          else if (Math.abs(((k / bins / bins) | 0) - ((b / bins / bins) | 0)) + Math.abs((((k / bins) | 0) % bins) - (((b / bins) | 0) % bins)) + Math.abs((k % bins) - (b % bins)) === 1) hit += v * 0.35;
        }
      }
    return (hit + 0.5) / (all + B * 0.02);
  };

  // --- The cut
  let contrast = 0;
  let pairs = 0;
  const step = (i: number, j: number) => (lab[0][i] - lab[0][j]) ** 2 + (lab[1][i] - lab[1][j]) ** 2 + (lab[2][i] - lab[2][j]) ** +(process.env.PW??2);
  for (const i of at) {
    contrast += step(i, i + 1) + step(i, i + w);
    pairs += 2;
  }
  const soft = Math.max(4, (contrast / Math.max(1, pairs)) * 1.2);
  const dirs = [1, w, w + 1, w - 1];
  const D = 8;
  const to = new Int32Array(n * D).fill(-1);
  const cap = new Float32Array(n * D);
  const s = new Float32Array(n);
  const PULL = 9;
  for (let k = 0; k < n; k++) {
    const i = at[k];
    // Positive = belongs to the item
    const far = inn[i] > 0 ? inn[i] : -out[i];
    const b = bin(i);
    const tint = clamp(Math.log(share(inside, i, b) / share(outside, i, b)), -2.5, 2.5);
    // The AI rarely draws the line too far out, except where a shadow helped it
    s[k] = tint * 0.15 + 3 * (far > 0 ? 2 : -1) * (Math.abs(far) / band) + (thin(i) ? 8 : 0);
    for (let d = 0; d < 4; d++) {
      const j = i + dirs[d];
      const v = (PULL * Math.exp(-step(i, j) / (2 * soft)) + 0.25) * (d < 2 ? 1 : 0.7071);
      const q = j >= 0 && j < total ? id[j] : -1;
      if (q >= 0) {
        to[k * D + d] = q;
        to[q * D + d + 4] = k;
        cap[k * D + d] = v;
        cap[q * D + d + 4] = v;
      } else s[k] += (mask[j] ? 1 : -1) * 20;
      const j2 = i - dirs[d];
      if (id[j2] < 0) s[k] += (mask[j2] ? 1 : -1) * 20;
    }
  }
  const side = minimumCut(n, D, to, cap, s);
  const result = new Uint8Array(total);
  for (let i = 0; i < total; i++) result[i] = id[i] >= 0 ? side[id[i]] : mask[i];
  // Something went wrong if it changed a lot: keep the AI's
  let same = 0;
  let either = 0;
  for (let i = 0; i < total; i++) {
    same += mask[i] & result[i];
    either += mask[i] | result[i];
  }
  // Is the new line clearly stronger than the grain all around? Otherwise the picture is no better a guide than the AI
  let [line, lines, plain, plains] = [0, 0, 0, 0];
  for (const i of at)
    for (const j of [i + 1, i + w]) {
      const v = Math.sqrt(step(i, j));
      if (result[i] !== result[j]) {
        line += v;
        lines++;
      } else {
        plain += v;
        plains++;
      }
    }
  if (line * plains < 4.5 * plain * lines) return mask;
  return same / either > 0.8 ? result : mask;
}

/** Dinic's algorithm on the band; `s` > 0 pulls toward the item, < 0 toward the background. Returns 1 for item. */
function minimumCut(n: number, D: number, to: Int32Array, cap: Float32Array, s: Float32Array): Uint8Array {
  const back = (d: number) => (d < 4 ? d + 4 : d - 4);
  const level = new Int32Array(n);
  const queue = new Int32Array(n);
  const next = new Uint8Array(n);
  const path = new Int32Array(n + 1);
  const way = new Uint8Array(n + 1);
  const EPS = 1e-4;
  for (let round = 0; round < 200; round++) {
    level.fill(-1);
    let head = 0;
    let tail = 0;
    for (let k = 0; k < n; k++)
      if (s[k] > EPS) {
        level[k] = 0;
        queue[tail++] = k;
      }
    let reached = false;
    while (head < tail) {
      const k = queue[head++];
      if (s[k] < -EPS) reached = true;
      for (let d = 0; d < D; d++) {
        const j = to[k * D + d];
        if (j >= 0 && level[j] < 0 && cap[k * D + d] > EPS) {
          level[j] = level[k] + 1;
          queue[tail++] = j;
        }
      }
    }
    if (!reached) break;
    next.fill(0);
    for (let q = 0; q < tail; q++) {
      const root = queue[q];
      if (level[root] !== 0) break;
      while (s[root] > EPS) {
        let length = 0;
        path[0] = root;
        let found = false;
        while (length >= 0) {
          const k = path[length];
          if (s[k] < -EPS) {
            found = true;
            break;
          }
          let moved = false;
          while (next[k] < D) {
            const d = next[k];
            const j = to[k * D + d];
            if (j >= 0 && level[j] === level[k] + 1 && cap[k * D + d] > EPS) {
              way[length] = d;
              path[++length] = j;
              moved = true;
              break;
            }
            next[k]++;
          }
          if (!moved) {
            length--;
            if (length >= 0) next[path[length]]++;
          }
        }
        if (!found) break;
        let flow = Math.min(s[root], -s[path[length]]);
        for (let e = 0; e < length; e++) flow = Math.min(flow, cap[path[e] * D + way[e]]);
        for (let e = 0; e < length; e++) {
          cap[path[e] * D + way[e]] -= flow;
          cap[path[e + 1] * D + back(way[e])] += flow;
        }
        s[root] -= flow;
        s[path[length]] += flow;
      }
    }
  }
  return Uint8Array.from(level, (v) => (v >= 0 ? 1 : 0));
}

import { boxOf, DETAIL_LONG, isOn, type Outline, type Picture, type View } from './itemOutline';

/**
 * Follows spots on the item from picture to picture, with a small AI (LocoTrack) that has learned how real things move.
 *
 * Comparing two pictures on their own is not enough in the hand: a plain metal box shows hardly anything to compare, and
 * its sides look alike. This AI sees more than a second of the turning at once, so a corner stays that corner while it
 * wanders across the picture. It is rough, about half a percent of the item's size, but it is seldom wrong.
 */

/** Side of the pictures the AI takes in, how many at a time, and how many spots it follows in them */
export const SPOT_SIGHT = 256;
export const SPOT_SPAN = 32;
export const SPOTS = 112;
/**
 * Every run begins this many pictures after the one before. All spots of a run are chosen in one picture in its middle and
 * followed both ways: many spots from one picture carry across a quick flip much better than a few from each of several.
 */
const STEP = 8;
/** So many runs more where few spots carry across a moment, and how few that is */
const MOST_EXTRA = 14;
const ENOUGH = 45;
/** A phone without a usable graphics chip has to make do with half as many runs */
const SLOW_STEP = 16;

export interface SpotAnswer {
  /** x and y in pixels of the AI's pictures, for every spot (first) in every picture */
  places: Float32Array;
  /** Above 0: the spot is covered or out of sight; above 0: the AI isn't sure where it is */
  hidden: Float32Array;
  unsure: Float32Array;
}

/** pictures: SPOT_SPAN of them, or fewer when short runs are possible, red, green and blue one after the other, -1 to 1. spots: picture, y and x of each */
/** `names` tells the pictures apart, so that work on one that was there in the last run need not be done again */
export type SpotAi = (pictures: Float32Array, spots: Float32Array, names?: string[]) => Promise<SpotAnswer>;

/** One spot of the item, wherever it was seen */
export interface Spot {
  /** Numbers of the pictures, ascending */
  at: number[];
  /** x and y in each, in pixels of a picture DETAIL_LONG long */
  xy: number[];
  /** How far off those may be, in the same pixels */
  off: number;
}

/** Where to look in every picture: the item always in the middle and always about the same size */
export function views(outlines: (Outline | null)[], sizes: { width: number; height: number }[]): View[] {
  const n = outlines.length;
  // As parts of the picture's long side, because pictures come in two sizes
  const known: { i: number; b: number[] }[] = [];
  outlines.forEach((o, i) => {
    const b = o && boxOf(o);
    const k = 1 / Math.max(sizes[i].width, sizes[i].height);
    if (b) known.push({ i, b: b.map((v) => v * k) });
  });
  let q = 0;
  const box = Array.from({ length: n }, (_, i) => {
    while (q + 1 < known.length && known[q + 1].i <= i) q++;
    const a = known[q];
    const b = known[Math.min(q + 1, known.length - 1)];
    const f = b.i > a.i ? Math.max(0, Math.min(1, (i - a.i) / (b.i - a.i))) : 0;
    return a.b.map((v, c) => v * (1 - f) + b.b[c] * f);
  });
  const long = box.map((b) => Math.max(b[2] - b[0], b[3] - b[1]));
  return box.map((b, i) => {
    let s = 0;
    let w = 0;
    for (let j = Math.max(0, i - 20); j <= Math.min(n - 1, i + 20); j++) {
      const g = Math.exp(-((j - i) ** 2) / 128);
      s += g * long[j];
      w += g;
    }
    const k = Math.max(sizes[i].width, sizes[i].height);
    const side = Math.max((s / w) * 1.3, long[i] * 1.08) * k;
    return { x: ((b[0] + b[2]) / 2) * k - side / 2, y: ((b[1] + b[3]) / 2) * k - side / 2, side };
  });
}

/** A spot to follow, and how far off it may be found, in pixels of the AI's picture */
interface Chosen {
  x: number;
  y: number;
  off: number;
}

/**
 * How far off a spot may be, from how firmly it stands out. Print, edges and corners go along with the item. A smooth part
 * has only its shading, and that stays behind when the item turns, as the light does not turn with it.
 */
export const vague = (strength: number): number => 0.8 * Math.max(1, Math.min(7, (15000 / Math.max(1, strength)) ** 0.7));

/** Spots well spread over the item: corners first, as they are found most exactly, then plain parts */
export function choose(rgba: Uint8ClampedArray, on: (x: number, y: number) => boolean, most: number): Chosen[] {
  const n = SPOT_SIGHT;
  const g = new Float32Array(n * n);
  for (let i = 0; i < g.length; i++) g[i] = 0.3 * rgba[i * 4] + 0.59 * rgba[i * 4 + 1] + 0.11 * rgba[i * 4 + 2];
  // Not at the rim: there it is half item, half background
  const mask = new Uint8Array(n * n);
  for (let y = 2; y < n - 2; y++) for (let x = 2; x < n - 2; x++) mask[y * n + x] = on(x, y) ? 1 : 0;
  const inside = (x: number, y: number) => mask[y * n + x] && mask[y * n + x - 2] && mask[y * n + x + 2] && mask[(y - 2) * n + x] && mask[(y + 2) * n + x];
  const found: [number, number, number][] = [];
  const score = new Float32Array(n * n);
  let top = 0;
  for (let y = 4; y < n - 4; y++)
    for (let x = 4; x < n - 4; x++) {
      if (!inside(x, y)) continue;
      let xx = 0, xy = 0, yy = 0;
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const q = (y + j) * n + x + i;
        const a = g[q + 1 - n] + 2 * g[q + 1] + g[q + 1 + n] - g[q - 1 - n] - 2 * g[q - 1] - g[q - 1 + n];
        const b = g[q + n - 1] + 2 * g[q + n] + g[q + n + 1] - g[q - n - 1] - 2 * g[q - n] - g[q - n + 1];
        xx += a * a;
        xy += a * b;
        yy += b * b;
      }
      const s = (xx + yy) / 2 - Math.sqrt(((xx - yy) / 2) ** 2 + xy * xy);
      score[y * n + x] = s;
      if (s > top) top = s;
    }
  for (let y = 4; y < n - 4; y++)
    for (let x = 4; x < n - 4; x++) {
      const i = y * n + x;
      const s = score[i];
      if (s > top * 0.004 && s >= score[i - 1] && s > score[i + 1] && s >= score[i - n] && s > score[i + n]) found.push([x, y, s]);
    }
  found.sort((a, b) => b[2] - a[2]);
  const out: Chosen[] = [];
  const clear = (x: number, y: number, by: number) => out.every((p) => (p.x - x) ** 2 + (p.y - y) ** 2 >= by * by);
  for (const [x, y, s] of found) {
    if (out.length >= most * 0.75) break;
    if (clear(x, y, 7)) out.push({ x, y, off: vague(s) });
  }
  // The rest from a loose grid, taken in a mixed but always equal order
  const grid: [number, number][] = [];
  for (let y = 6; y < n - 6; y += 13) for (let x = 6; x < n - 6; x += 13) if (inside(x, y)) grid.push([x, y]);
  let dice = 7;
  for (let i = grid.length - 1; i > 0; i--) {
    dice = (dice * 48271) % 2147483647;
    const j = dice % (i + 1);
    [grid[i], grid[j]] = [grid[j], grid[i]];
  }
  for (const [x, y] of grid) {
    if (out.length >= most) break;
    if (!clear(x, y, 9)) continue;
    let s = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) s = Math.max(s, score[(y + j) * n + x + i]);
    out.push({ x, y, off: vague(s) });
  }
  return out;
}

export interface SpotTools {
  ai: SpotAi;
  /** Another one that can work at the same time */
  second?: SpotAi;
  /** Pictures from two moments are compared in runs of half the length. For an AI that takes those, where time is short */
  brief?: boolean;
  onStep: (done: number, all: number) => void;
  stopped: () => boolean;
  slow?: boolean;
}

/** Fine contrast on the item: the higher, the crisper the picture */
function crispness(rgba: Uint8ClampedArray, on: (x: number, y: number) => boolean): number {
  const n = SPOT_SIGHT;
  const g = (i: number) => 0.3 * rgba[i * 4] + 0.59 * rgba[i * 4 + 1] + 0.11 * rgba[i * 4 + 2];
  let s = 0;
  let c = 0;
  for (let y = 6; y < n - 6; y += 2) for (let x = 6; x < n - 6; x += 2) {
    if (!on(x, y) || !on(x - 4, y) || !on(x + 4, y) || !on(x, y - 4) || !on(x, y + 4)) continue;
    const i = y * n + x;
    s += (4 * g(i) - g(i - 1) - g(i + 1) - g(i - n) - g(i + n)) ** 2;
    c++;
  }
  return c ? Math.sqrt(s / c) : 0;
}

/** Two moments that may show the same side of the item */
export interface Moments {
  a: number;
  b: number;
  /** How far the item is tilted in b compared with a, in radians within the picture */
  turn: number;
}

/** The spots of one moment that were found again in another, out of how many */
export interface Crossed {
  spots: Spot[];
  of: number;
}

export interface SpotWatch {
  /** Spots followed from beginning to end */
  follow: () => Promise<Spot[]>;
  /**
   * The spots of picture a followed on into b, as if one came right after the other. If both show the same side, most of
   * them carry across; if not, hardly any do. Null when these two can't be compared.
   */
  across: (m: Moments) => Promise<Crossed | null>;
}

/**
 * @param outlines the item in each picture, null where it wasn't looked for; at least one in every few
 */
export function watchSpots(
  sizes: { width: number; height: number }[],
  load: (i: number) => Promise<Picture>,
  outlines: (Outline | null)[],
  tools: SpotTools
): SpotWatch {
  const n = sizes.length;
  if (n < SPOT_SPAN || !outlines.some(Boolean)) return { follow: async () => [], across: async () => null };
  const look = views(outlines, sizes);
  const size = 3 * SPOT_SIGHT * SPOT_SIGHT;
  const chosen = new Map<number, Chosen[]>();
  const crisp = new Map<number, number>();
  const used = new Set<number>();
  // Each AI is handed out to one at a time
  const idle = tools.second ? [tools.ai, tools.second] : [tools.ai];
  const queue: ((ai: SpotAi) => void)[] = [];
  const withAi = async <T>(use: (ai: SpotAi) => Promise<T>): Promise<T> => {
    const ai = idle.shift() ?? (await new Promise<SpotAi>((got) => queue.push(got)));
    try {
      return await use(ai);
    } finally {
      const next = queue.shift();
      if (next) next(ai);
      else idle.push(ai);
    }
  };
  const numbers = (px: Uint8ClampedArray): Float32Array => {
    const own = new Float32Array(size);
    for (let c = 0; c < 3; c++) for (let q = 0, k = c, o = (c * size) / 3; q < size / 3; q++, k += 4, o++) own[o] = px[k] / 127.5 - 1;
    return own;
  };
  const prepare = (i: number, px: Uint8ClampedArray): void => {
    if (!outlines[i] || chosen.has(i)) return;
    const v = look[i];
    const k = v.side / SPOT_SIGHT;
    const on = (x: number, y: number) => isOn(outlines[i]!, v.x + (x + 0.5) * k, v.y + (y + 0.5) * k);
    chosen.set(i, choose(px, on, SPOTS));
    crisp.set(i, crispness(px, on));
  };
  /** Where the spots chosen in one of these pictures are in all of them */
  const ask = async (ai: SpotAi, feed: Float32Array, list: { x: number; y: number }[], at: number, names: string[]): Promise<{ x: number; y: number; ok: boolean }[][]> => {
    const spots = new Float32Array(SPOTS * 3);
    list.forEach((s, k) => spots.set([at, s.y + 0.5, s.x + 0.5], k * 3));
    // Always the same number, as the model file is made for that
    for (let k = list.length; k < SPOTS; k++) spots.copyWithin(k * 3, 0, 3);
    const a = await ai(feed, spots, names);
    const span = names.length;
    return list.map((_, k) =>
      Array.from({ length: span }, (_, t) => {
        const q = k * span + t;
        return { x: a.places[q * 2], y: a.places[q * 2 + 1], ok: 1 / (1 + Math.exp(a.hidden[q])) / (1 + Math.exp(a.unsure[q])) > 0.5 };
      })
    );
  };
  /** How much one pixel of the AI's picture i is, in pixels of a picture DETAIL_LONG long */
  const scale = (i: number): number => (look[i].side / SPOT_SIGHT) * (DETAIL_LONG / Math.max(sizes[i].width, sizes[i].height));
  /** A place in the AI's picture as one in the whole picture. Marks count from the middle of the first pixel */
  const whole = (i: number, x: number, y: number, turn = 0): [number, number] => {
    const k = DETAIL_LONG / Math.max(sizes[i].width, sizes[i].height);
    const v = look[i];
    const u = (x / SPOT_SIGHT - 0.5) * v.side;
    const w = (y / SPOT_SIGHT - 0.5) * v.side;
    const c = Math.cos(turn);
    const s = Math.sin(turn);
    return [(v.x + v.side / 2 + u * c - w * s) * k - 0.5, (v.y + v.side / 2 + u * s + w * c) * k - 0.5];
  };

  const across = ({ a, b, turn }: Moments): Promise<Crossed | null> => withAi(async (ai) => {
    const half = SPOT_SPAN / (tools.brief ? 4 : 2);
    // Up to a and on from b, or the other way round where the recording begins or ends
    const before = Array.from({ length: half }, (_, k) => (a >= half - 1 ? a - half + 1 + k : a + half - 1 - k));
    const after = Array.from({ length: half }, (_, k) => (b + half <= n ? b + k : b - k));
    const ids = [...before, ...after];
    if (ids.some((i) => i < 0 || i >= n)) return null;
    const feed = new Float32Array(size * half * 2);
    for (const [t, i] of ids.entries()) {
      const px = (await load(i)).square(t < half ? look[i] : { ...look[i], turn }, SPOT_SIGHT);
      if (t < half) prepare(i, px);
      feed.set(numbers(px), t * size);
    }
    const list = chosen.get(a);
    if (!list?.length) return null;
    const got = await ask(ai, feed, list, half - 1, ids.map((i, t) => (t < half || !turn ? `${i}` : `${i} turned ${turn}`)));
    const out: Spot[] = [];
    got.forEach((way, k) => {
      const spot: Spot = { at: [], xy: [], off: scale(a) * list[k].off };
      const where = new Map<number, [number, number]>();
      way.forEach((p, t) => p.ok && !where.has(ids[t]) && where.set(ids[t], whole(ids[t], p.x, p.y, t < half ? 0 : turn)));
      if (before.filter((i) => where.has(i)).length < 2 || after.filter((i) => where.has(i)).length < 2) return;
      for (const i of [...where.keys()].sort((p, q) => p - q)) {
        spot.at.push(i);
        spot.xy.push(...where.get(i)!);
      }
      out.push(spot);
    });
    return { spots: out, of: list.length };
  });

  const follow = async (): Promise<Spot[]> => {
    /** The crispest picture near this one that has an outline, to choose spots in */
    const outlined = (i: number, from: number, to: number): number => {
      let best = -1;
      let most = -1;
      for (let j = Math.max(from, i - 7); j < Math.min(to, i + 8); j++) {
        const c = crisp.get(j);
        if (c === undefined) continue;
        const far = Math.abs(j - i);
        // Farther off only if there is no other
        const v = far <= 2 ? c * (1 - 0.03 * far) : -far * 1e-3;
        if (v > most) {
          most = v;
          best = j;
        }
      }
      return best;
    };
    /** From each choice of spots: where they went, one list for every run that began from them */
    const parts = new Map<number, { x: Float32Array; y: Float32Array; ok: Uint8Array; from: number }[]>();
    /** What an AI is given, and the pictures in it that serve the next run as well */
    const desk = () => ({ feed: new Float32Array(size * SPOT_SPAN), seen: new Map<number, Float32Array>() });
    /** Follows the spots of one picture through the run that begins at `start` */
    const run = async (ai: SpotAi, { feed, seen }: ReturnType<typeof desk>, start: number, pick: () => number): Promise<void> => {
      for (const i of seen.keys()) if (i < start || i >= start + SPOT_SPAN) seen.delete(i);
      for (let i = start; i < start + SPOT_SPAN; i++) {
        let own = seen.get(i);
        if (!own) {
          const px = (await load(i)).square(look[i], SPOT_SIGHT);
          own = numbers(px);
          seen.set(i, own);
          prepare(i, px);
        }
        feed.set(own, (i - start) * size);
      }
      const from = pick();
      const list = from < 0 ? [] : chosen.get(from)!;
      if (!list.length) return;
      used.add(from);
      (await ask(ai, feed, list, from - start, Array.from({ length: SPOT_SPAN }, (_, t) => `${start + t}`))).forEach((way, k) => {
        const part = { x: Float32Array.from(way, (p) => p.x), y: Float32Array.from(way, (p) => p.y), ok: Uint8Array.from(way, (p) => (p.ok ? 1 : 0)), from: start };
        const id = from * 1000 + k;
        parts.set(id, [...(parts.get(id) ?? []), part]);
      });
    };
    const starts: number[] = [];
    for (let s = 0; s + SPOT_SPAN < n; s += tools.slow ? SLOW_STEP : STEP) starts.push(s);
    starts.push(n - SPOT_SPAN);
    const extra = tools.slow ? 4 : MOST_EXTRA;
    // With two of them each takes one half of the recording, as runs right after each other share many pictures
    const both = tools.second ? [tools.second, tools.ai] : [tools.ai];
    const desks = both.map(desk);
    let count = 0;
    tools.onStep(0, starts.length + extra);
    await Promise.all(
      both.map(async (ai, w) => {
        for (const start of starts.slice(Math.round((starts.length * w) / both.length), Math.round((starts.length * (w + 1)) / both.length))) {
          if (tools.stopped()) return;
          await run(ai, desks[w], start, () => outlined(start + SPOT_SPAN / 2, start, start + SPOT_SPAN));
          tools.onStep(++count, starts.length + extra);
        }
      })
    );
    // --- where the item was flipped quickly only a few spots carry across. There, more are chosen right before and right after
    const done = new Set<number>();
    for (let r = 0; r < extra; ) {
      let weak = -1;
      let least = ENOUGH;
      for (let m = 3; m < n - 4; m++) {
        if ([...done].some((d) => Math.abs(d - m) < 4)) continue;
        let k = 0;
        for (const runs of parts.values()) {
          let before = 0;
          let after = 0;
          for (const p of runs) {
            for (let i = Math.max(m - 6, p.from); i <= m && i < p.from + SPOT_SPAN; i++) before += p.ok[i - p.from];
            for (let i = Math.max(m + 1, p.from); i <= m + 7 && i < p.from + SPOT_SPAN; i++) after += p.ok[i - p.from];
          }
          if (before > 1 && after > 1) k++;
        }
        if (k < least) {
          least = k;
          weak = m;
        }
      }
      if (weak < 0) break;
      done.add(weak);
      const start = Math.max(0, Math.min(n - SPOT_SPAN, weak - SPOT_SPAN / 2 + 1));
      if (tools.stopped()) return [];
      tools.onStep(starts.length + r, starts.length + extra);
      r += 2;
      const side = (ai: SpotAi, d: ReturnType<typeof desk>, side: number[]) =>
        run(ai, d, start, () => {
          let best = -1;
          for (let j = Math.max(start, side[0]); j <= Math.min(start + SPOT_SPAN - 1, side[1]); j++) if (crisp.has(j) && !used.has(j) && (best < 0 || crisp.get(j)! > crisp.get(best)!)) best = j;
          return best;
        });
      const before = side(both[0], desks[0], [weak - 4, weak]);
      if (both.length < 2) await before;
      await Promise.all([before, side(both[both.length - 1], desks[desks.length - 1], [weak + 1, weak + 5])]);
    }
    // --- runs that began from the same spot belong together; where they disagree neither counts
    const out: Spot[] = [];
    for (const [id, runs] of parts) {
      const from = Math.floor(id / 1000);
      const spot: Spot = { at: [], xy: [], off: scale(from) * chosen.get(from)![id % 1000].off };
      const first = Math.min(...runs.map((p) => p.from));
      const last = Math.max(...runs.map((p) => p.from)) + SPOT_SPAN;
      for (let i = first; i < last; i++) {
        const here = runs.filter((p) => i >= p.from && i < p.from + SPOT_SPAN && p.ok[i - p.from]);
        if (!here.length) continue;
        const x = here.reduce((s, p) => s + p.x[i - p.from], 0) / here.length;
        const y = here.reduce((s, p) => s + p.y[i - p.from], 0) / here.length;
        if (here.some((p) => Math.hypot(p.x[i - p.from] - x, p.y[i - p.from] - y) > 2)) continue;
        spot.at.push(i);
        spot.xy.push(...whole(i, x, y));
      }
      if (spot.at.length >= 4) out.push(spot);
    }
    return out;
  };

  return { follow, across };
}

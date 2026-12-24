import { SPOT_SIGHT, SPOT_SPAN, SPOTS, type SpotAi } from './spotTrack';

/** Named numbers in: their kind, the numbers and their dimensions */
export type Feed = [string, Float32Array | Int32Array | Uint8Array | Uint16Array, number[]];
export type Run = (feeds: Record<string, Feed>) => Promise<Record<string, Float32Array>>;

/** What the AI finds in one picture, at three sizes */
const FOUND = { low: [256, 32, 32], mid: [128, 64, 64], high: [64, 128, 128] } as const;
type Layer = keyof typeof FOUND;
const LAYERS = Object.keys(FOUND) as Layer[];
export const PARTS = ['look', 'query', 'start', 'match', 'blend'] as const;
export type Part = (typeof PARTS)[number];
/** Pictures and spots that go in at once. "blend" compares all pictures of a run, but only gets short notes about each */
const AT_ONCE = 4;
const SPOTS_AT_ONCE = 56;
const MIX_AT_ONCE = 28;
const ROUNDS = 4;
const NOTES = ['a', 'b', 'c'] as const;
const one = (l: Layer) => FOUND[l][0] * FOUND[l][1] * FOUND[l][2];

/**
 * The tracking AI in five parts, for the processor. In one piece it takes a gigabyte, which a phone may not have; this way it
 * takes an eighth of that, for the same answers. "look" finds what is in the pictures, which is kept at half precision and
 * serves the next run as well, as that shares many of them. "query" reads the spots in their own picture, "start" makes a first
 * guess in every other one, and then four times over "match" compares what lies around each guess and "blend" corrects it.
 *
 * It takes runs of any length up to SPOT_SPAN that is a multiple of 4.
 */
export function spotAiInParts(part: Record<Part, Run>): SpotAi {
  const kept = Object.fromEntries(LAYERS.map((l) => [l, new Uint16Array(one(l) * SPOT_SPAN)])) as Record<Layer, Uint16Array>;
  /** Which picture is in each place of `kept` */
  const held: (string | null)[] = new Array(SPOT_SPAN).fill(null);
  const some = Object.fromEntries(LAYERS.map((l) => [l, new Uint16Array(one(l) * AT_ONCE)])) as Record<Layer, Uint16Array>;
  /** What was found in these places, side by side as the AI wants it */
  const foundIn = (at: number[], layers = LAYERS): Record<string, Feed> =>
    Object.fromEntries(
      layers.map((l) => {
        at.forEach((p, i) => some[l].set(kept[l].subarray(p * one(l), (p + 1) * one(l)), i * one(l)));
        return [l, ['float16', some[l].subarray(0, at.length * one(l)), [at.length, ...FOUND[l]]]];
      })
    );
  const size = 3 * SPOT_SIGHT * SPOT_SIGHT;

  /** Looks at the pictures that were not there in the last run. Gives the place of each */
  const lookAt = async (pictures: Float32Array, want: string[]): Promise<number[]> => {
    const free = held.flatMap((h, p) => (h === null || !want.includes(h) ? [p] : []));
    const fresh = new Map<string, number>();
    const at = want.map((w, t) => {
      const p = held.indexOf(w);
      if (p >= 0) return p;
      const q = free.shift()!;
      held[q] = w;
      fresh.set(w, t);
      return q;
    });
    const todo = [...fresh];
    const batch = new Float32Array(size * AT_ONCE);
    try {
      for (let k = 0; k < todo.length; k += AT_ONCE) {
        const now = todo.slice(k, k + AT_ONCE);
        now.forEach(([, t], i) => batch.set(pictures.subarray(t * size, (t + 1) * size), i * size));
        const out = await part.look({ pictures: ['float32', batch, [AT_ONCE, 3, SPOT_SIGHT, SPOT_SIGHT]] });
        for (const l of LAYERS) {
          // Half precision comes as whole numbers or as a newer kind of list, depending on the browser. Only the bits matter
          const bits = new Uint16Array(out[l].buffer, out[l].byteOffset, out[l].length);
          now.forEach(([, t], i) => kept[l].set(bits.subarray(i * one(l), (i + 1) * one(l)), at[t] * one(l)));
        }
      }
    } catch (err) {
      held.fill(null);
      throw err;
    }
    return at;
  };

  let runs = 0;
  return async (pictures, spots, names) => {
    const T = pictures.length / size;
    runs++;
    const at = await lookAt(pictures, names ?? Array.from({ length: T }, (_, t) => `${runs} ${t}`));
    const places = new Float32Array(SPOTS * T * 2);
    const hidden = new Float32Array(SPOTS * T).fill(99);
    const unsure = new Float32Array(SPOTS * T).fill(99);
    const own = Math.round(spots[0]);
    for (let s = 0; s < SPOTS; s += SPOTS_AT_ONCE) {
      const n = SPOTS_AT_ONCE;
      const mine = spots.slice(s * 3, (s + n) * 3);
      // Fewer spots than the AI takes are filled up with the first one, and a part of only those tells nothing new
      if (s && mine.every((v, i) => v === spots[i % 3])) continue;
      const yx = new Float32Array(n * 2);
      for (let j = 0; j < n; j++) yx.set([mine[j * 3 + 1], mine[j * 3 + 2]], j * 2);
      const q = await part.query({ ...foundIn([at[own]]), spots: ['float32', yx, [n, 2]] });
      const near: Record<string, Feed> = {
        near_low: ['float32', q.near_low, [n, 49, FOUND.low[0]]],
        near_mid: ['float32', q.near_mid, [n, 49, FOUND.mid[0]]],
        near_high: ['float32', q.near_high, [n, 49, FOUND.high[0]]],
      };
      for (let t = 0; t < T; t += AT_ONCE) {
        const g = await part.start({ ...foundIn(at.slice(t, t + AT_ONCE), ['low', 'mid']), near_low: near.near_low, near_mid: near.near_mid });
        for (let i = 0; i < AT_ONCE; i++)
          for (let j = 0; j < n; j++) {
            const w = (s + j) * T + t + i;
            const v = (i * n + j) * 2;
            // In its own picture a spot is where it was put
            places[w * 2] = t + i === own ? mine[j * 3 + 2] : g.places[v];
            places[w * 2 + 1] = t + i === own ? mine[j * 3 + 1] : g.places[v + 1];
            hidden[w] = g.seen[v];
            unsure[w] = g.seen[v + 1];
          }
      }
      const N = FOUND.low[0];
      const notes = NOTES.map(() => new Float32Array(n * T * N));
      for (let round = 0; round < ROUNDS; round++) {
        for (let t = 0; t < T; t += AT_ONCE) {
          const where = new Float32Array(n * AT_ONCE * 2);
          for (let j = 0; j < n; j++) where.set(places.subarray(((s + j) * T + t) * 2, ((s + j) * T + t + AT_ONCE) * 2), j * AT_ONCE * 2);
          const m = await part.match({ ...foundIn(at.slice(t, t + AT_ONCE)), ...near, places: ['float32', where, [n, AT_ONCE, 2]] });
          NOTES.forEach((name, e) => {
            for (let j = 0; j < n; j++) notes[e].set(m[name].subarray(j * AT_ONCE * N, (j + 1) * AT_ONCE * N), (j * T + t) * N);
          });
        }
        for (let k = 0; k < n; k += MIX_AT_ONCE) {
          const M = MIX_AT_ONCE;
          const cut = (from: Float32Array, start: number, width: number): Feed => ['float32', from.slice(start * T * width, (start + M) * T * width), [M, T, width]];
          const { change } = await part.blend({
            places: cut(places, s + k, 2),
            hidden: cut(hidden, s + k, 1),
            unsure: cut(unsure, s + k, 1),
            ...Object.fromEntries(NOTES.map((name, e) => [name, cut(notes[e], k, N)])),
          });
          const wide = change.length / (M * T);
          for (let i = 0; i < M * T; i++) {
            const w = (s + k) * T + i;
            places[w * 2] += change[i * wide];
            places[w * 2 + 1] += change[i * wide + 1];
            hidden[w] += change[i * wide + 2];
            unsure[w] += change[i * wide + 3];
          }
        }
      }
    }
    return { places, hidden, unsure };
  };
}

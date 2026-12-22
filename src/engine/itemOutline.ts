import { lookForMarks, type PictureMarks } from './pictureMarks';
import type { Pixels } from './scanFlow';

/**
 * Keeps the outline of one item through a whole recording of it being turned in the hand.
 *
 * A small video AI (EdgeTAM) tells the item from the hand and the room. It is shown one picture after the other and goes
 * by what it remembers of the item: how it looked where it was tapped, and in the last few pictures. This file decides
 * which part of each picture the AI is shown, keeps that memory for it, and picks out the item's details, which later
 * tell how it was turned.
 */

/** Side of the picture the AI takes in, and of the outline it draws */
export const SIGHT = 1024;
export const OUTLINE_SIDE = 256;
const N = OUTLINE_SIDE;

/** What the AI notes down about one picture */
interface Note {
  /** 512 rows of 64 numbers, and where in the picture each belongs */
  note: Float32Array;
  note_at: Float32Array;
  /** The item in short: 4 rows of 64 numbers */
  pointer: Float32Array;
}

/** What one step of the AI is given. The names are those in the model file */
export interface AiFeeds {
  pixel_values: Float32Array;
  notes: Float32Array;
  notes_at: Float32Array;
  pointers: Float32Array;
  /** Begins afresh, from the points. Otherwise it goes by its notes, and there are no points */
  start: boolean;
  /** x and y of each, 0 to SIGHT */
  points: Float32Array;
  /** 1 on the item, 0 not on it, 2 and 3 the top left and bottom right corner around it, -1 no point */
  labels: Int32Array;
}

export interface AiAnswer extends Note {
  /** OUTLINE_SIDE squared: above 0 on the item, below 0 not */
  mask: Float32Array;
  /** How good it thinks its suggestions are, 0 to 1 */
  scores: Float32Array;
  /** Above 0 when the item is in the picture */
  there: number;
  /** Seven rows of 64: added to a note by how many pictures ago it was made. The last is for the picture with the taps */
  when: Float32Array;
}

export type OutlineAi = (feeds: AiFeeds) => Promise<AiAnswer>;

/** A square of a picture, in its pixels */
export interface View {
  x: number;
  y: number;
  side: number;
  /** Radians the square is turned by about its middle, for a picture that shows the item tilted. None when left out */
  turn?: number;
}

export interface Outline extends View {
  /** OUTLINE_SIDE squared: above 0 on the item, below 0 not, and the further from 0 the surer */
  data: Int8Array;
  /** How good the AI thinks the outline is, 0 to 1 */
  sure: number;
}

/** A spot the person touched, 0 to 1 across the picture */
export interface Tap {
  x: number;
  y: number;
  /** True for a spot that is not on the item */
  off?: boolean;
}

export interface Grey {
  g: Float32Array;
  w: number;
  h: number;
  /** Its pixels per pixel of the full picture */
  k: number;
}

/** A picture that can be looked at in parts */
export interface Picture {
  width: number;
  height: number;
  /** A square of it, `size` pixels wide, as red, green, blue, alpha. Beyond the picture it is plain */
  square: (v: View, size: number) => Uint8ClampedArray;
  /** Its brightness, at most `long` pixels long */
  grey: (long: number) => Grey;
}

/** The colour the AI takes for "nothing" */
export const PLAIN = [124, 116, 104];

/** A picture whose pixels are at hand */
export function asPicture(p: Pixels): Picture {
  const { data, width: W, height: H } = p;
  return {
    width: W,
    height: H,
    square: (v, size) => {
      const out = new Uint8ClampedArray(size * size * 4);
      const k = v.side / size;
      const n = Math.max(1, Math.min(4, Math.ceil(k / 1.3)));
      const c0 = Math.cos(v.turn ?? 0) * k;
      const s0 = Math.sin(v.turn ?? 0) * k;
      const X = (i: number, j: number) => (v.turn ? v.x + v.side / 2 + (i - size / 2) * c0 - (j - size / 2) * s0 : v.x + i * k);
      const Y = (i: number, j: number) => (v.turn ? v.y + v.side / 2 + (i - size / 2) * s0 + (j - size / 2) * c0 : v.y + j * k);
      for (let j = 0; j < size; j++)
        for (let i = 0; i < size; i++) {
          const o = (j * size + i) * 4;
          out[o + 3] = 255;
          const mx = X(i + 0.5, j + 0.5);
          const my = Y(i + 0.5, j + 0.5);
          if (mx < 0 || my < 0 || mx > W || my > H) {
            for (let c = 0; c < 3; c++) out[o + c] = PLAIN[c];
            continue;
          }
          let r = 0, g = 0, b = 0;
          for (let q = 0; q < n * n; q++) {
            const u = i + ((q % n) + 0.5) / n;
            const w = j + (((q / n) | 0) + 0.5) / n;
            const sx = Math.max(0, Math.min(W - 1.001, X(u, w) - 0.5));
            const sy = Math.max(0, Math.min(H - 1.001, Y(u, w) - 0.5));
            const x0 = sx | 0, y0 = sy | 0, fx = sx - x0, fy = sy - y0;
            const a = (y0 * W + x0) * 4;
            const d = a + W * 4;
            const w0 = (1 - fx) * (1 - fy), w1 = fx * (1 - fy), w2 = (1 - fx) * fy, w3 = fx * fy;
            r += data[a] * w0 + data[a + 4] * w1 + data[d] * w2 + data[d + 4] * w3;
            g += data[a + 1] * w0 + data[a + 5] * w1 + data[d + 1] * w2 + data[d + 5] * w3;
            b += data[a + 2] * w0 + data[a + 6] * w1 + data[d + 2] * w2 + data[d + 6] * w3;
          }
          out[o] = r / (n * n);
          out[o + 1] = g / (n * n);
          out[o + 2] = b / (n * n);
        }
      return out;
    },
    grey: (long) => {
      const k = Math.min(1, long / Math.max(W, H));
      const w = Math.round(W * k);
      const h = Math.round(H * k);
      const g = new Float32Array(w * h);
      for (let y = 0; y < h; y++) {
        const y0 = Math.floor(y / k);
        const y1 = Math.max(y0 + 1, Math.min(H, Math.floor((y + 1) / k)));
        for (let x = 0; x < w; x++) {
          const x0 = Math.floor(x / k);
          const x1 = Math.max(x0 + 1, Math.min(W, Math.floor((x + 1) / k)));
          let s = 0;
          for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) {
            const q = (j * W + i) * 4;
            s += 0.3 * data[q] + 0.59 * data[q + 1] + 0.11 * data[q + 2];
          }
          g[y * w + x] = s / ((y1 - y0) * (x1 - x0));
        }
      }
      return { g, w, h, k };
    },
  };
}

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
/** Pictures before this one that the AI looks at in full, and those of which it only keeps the short version */
const RECENT = 6;
const SHORT = 15;

/** Everything the AI remembers. It has no memory of its own: each step is given what it needs of this */
class Memory {
  private first: Note | null = null;
  private past: Note[] = [];
  private when: Float32Array | null = null;
  private pixels = new Float32Array(3 * SIGHT * SIGHT);

  /** Shows the AI a part of a picture. With taps it begins afresh from those */
  async show(ai: OutlineAi, p: Picture, v: View, taps: [number, number, number][] | null): Promise<AiAnswer> {
    const px = p.square(v, SIGHT);
    const n = SIGHT * SIGHT;
    for (let c = 0; c < 3; c++) {
      const scale = 1 / 255 / STD[c];
      const shift = MEAN[c] / STD[c];
      for (let i = 0, q = c, o = c * n; i < n; i++, q += 4, o++) this.pixels[o] = px[q] * scale - shift;
    }
    const answer = await ai({ pixel_values: this.pixels, ...(taps ? this.begin(taps) : this.recall()) });
    this.when ??= answer.when;
    const note: Note = { note: answer.note, note_at: answer.note_at, pointer: answer.pointer };
    if (taps) {
      this.first = note;
      this.past = [];
    } else this.past = [...this.past, note].slice(-SHORT);
    return answer;
  }

  private begin(taps: [number, number, number][]): Omit<AiFeeds, 'pixel_values'> {
    return {
      start: true,
      notes: new Float32Array(512 * 64),
      notes_at: new Float32Array(512 * 64),
      pointers: new Float32Array(4 * 64),
      points: Float32Array.from(taps.flatMap((t) => [t[0] * SIGHT, t[1] * SIGHT])),
      labels: Int32Array.from(taps, (t) => t[2]),
    };
  }

  private recall(): Omit<AiFeeds, 'pixel_values'> {
    const ago = (k: number): Note => this.past[this.past.length - k];
    const full: [Note, number][] = [[this.first!, 6]];
    for (let k = Math.min(RECENT, this.past.length); k > 0; k--) full.push([ago(k), k - 1]);
    const short = [this.first!];
    for (let k = 1; k <= this.past.length; k++) short.push(ago(k));
    const size = 512 * 64;
    const notes = new Float32Array(full.length * size);
    const notes_at = new Float32Array(full.length * size);
    full.forEach(([m, row], q) => {
      notes.set(m.note, q * size);
      for (let i = 0; i < size; i++) notes_at[q * size + i] = m.note_at[i] + this.when![row * 64 + (i & 63)];
    });
    const pointers = new Float32Array(short.length * 256);
    short.forEach((m, q) => pointers.set(m.pointer, q * 256));
    return { start: false, notes, notes_at, pointers, points: new Float32Array(2), labels: Int32Array.of(-1) };
  }
}

/** Whether a spot of the full picture lies on the item */
export function isOn(o: Outline, x: number, y: number): boolean {
  let u = ((x - o.x) / o.side) * N - 0.5;
  let v = ((y - o.y) / o.side) * N - 0.5;
  if (u < -0.5 || v < -0.5 || u > N - 0.5 || v > N - 0.5) return false;
  u = Math.max(0, Math.min(N - 1.001, u));
  v = Math.max(0, Math.min(N - 1.001, v));
  const i = (v | 0) * N + (u | 0);
  const fx = u - (u | 0);
  const fy = v - (v | 0);
  const { data: d } = o;
  return (d[i] * (1 - fx) + d[i + 1] * fx) * (1 - fy) + (d[i + N] * (1 - fx) + d[i + N + 1] * fx) * fy > 0;
}

/** Left, top, right and bottom of the item in the full picture; null when there is nothing */
export function boxOf(o: Outline): [number, number, number, number] | null {
  let x0 = N, y0 = N, x1 = -1, y1 = -1;
  for (let i = 0; i < o.data.length; i++) if (o.data[i] > 0) {
    const x = i % N;
    const y = (i / N) | 0;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  const k = o.side / N;
  return x1 < 0 ? null : [o.x + x0 * k, o.y + y0 * k, o.x + (x1 + 1) * k, o.y + (y1 + 1) * k];
}

/** Steps to the nearest cell off the item, up to `reach`; reach + 1 deeper inside */
function depthInside(d: Int8Array, reach: number): Uint8Array {
  const out = new Uint8Array(N * N);
  for (let i = 0; i < out.length; i++) out[i] = d[i] > 0 ? reach + 1 : 0;
  for (let r = 1; r <= reach; r++)
    for (let y = 0, i = 0; y < N; y++)
      for (let x = 0; x < N; x++, i++) {
        if (out[i] <= r) continue;
        const e = r - 1;
        if ((x > 0 && out[i - 1] === e) || (x < N - 1 && out[i + 1] === e) || (y > 0 && out[i - N] === e) || (y < N - 1 && out[i + N] === e)) out[i] = r;
      }
  return out;
}

/** Takes away crumbs far smaller than the item, and closes pinholes in it. The hole in a mug's handle is far larger */
function tidy(d: Int8Array): void {
  const id = new Int32Array(N * N);
  const parts: { on: boolean; cells: number[]; rim: boolean }[] = [];
  for (let s = 0; s < id.length; s++) {
    if (id[s]) continue;
    const on = d[s] > 0;
    const cells = [s];
    let rim = false;
    id[s] = parts.length + 1;
    for (let q = 0; q < cells.length; q++) {
      const i = cells[q];
      const x = i % N;
      if (x === 0 || x === N - 1 || i < N || i >= N * (N - 1)) rim = true;
      for (const j of [x > 0 ? i - 1 : -1, x < N - 1 ? i + 1 : -1, i - N, i + N])
        if (j >= 0 && j < id.length && !id[j] && d[j] > 0 === on) {
          id[j] = parts.length + 1;
          cells.push(j);
        }
    }
    parts.push({ on, cells, rim });
  }
  const main = Math.max(0, ...parts.map((p) => (p.on ? p.cells.length : 0)));
  for (const p of parts) {
    if (p.on ? p.cells.length < main * 0.015 : !p.rim && p.cells.length < main * 0.003) for (const i of p.cells) d[i] = p.on ? -20 : 20;
  }
}

/** Where the AI wavers it leaves a pattern of single cells, like a chessboard. Each cell asks its neighbours, and that is gone */
function evened(m: Float32Array): Float32Array {
  const a = new Float32Array(N * N);
  const b = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x;
    a[i] = 0.25 * m[x > 0 ? i - 1 : i] + 0.5 * m[i] + 0.25 * m[x < N - 1 ? i + 1 : i];
  }
  for (let i = 0; i < a.length; i++) b[i] = 0.25 * a[i >= N ? i - N : i] + 0.5 * a[i] + 0.25 * a[i < N * (N - 1) ? i + N : i];
  return b;
}

function asOutline(a: AiAnswer, v: View): Outline | null {
  if (!(a.there > 0)) return null;
  const data = new Int8Array(N * N);
  const mask = evened(a.mask);
  for (let i = 0; i < data.length; i++) {
    const q = Math.max(-127, Math.min(127, mask[i] * 8));
    // Never exactly 0, so on and off stay clear
    data[i] = q > 0 ? Math.ceil(q) : Math.min(-1, Math.floor(q));
  }
  tidy(data);
  let own = 0;
  for (const q of data) if (q > 0) own++;
  return own < 30 ? null : { ...v, data, sure: Math.max(0, Math.min(1, Math.max(...a.scores))) };
}

/** How much wider than the item the AI's view is: enough to see it move, and its outline as fine as can be */
const ROOM = 1.7;

/** The view that shows all of the item, inside the picture as far as that goes */
function viewOf(p: Picture, box: [number, number, number, number], side: number): View {
  const at = (from: number, to: number, size: number): number => {
    const q = (from + to) / 2 - side / 2;
    return side >= size ? (size - side) / 2 : Math.max(0, Math.min(size - side, q));
  };
  return { x: at(box[0], box[2], p.width), y: at(box[1], box[3], p.height), side };
}

const longOf = (b: [number, number, number, number]): number => Math.max(b[2] - b[0], b[3] - b[1]);
const wholeOf = (p: Picture): number => Math.max(p.width, p.height);

/** How much of its view an outline fills, 0 to 1 */
const sizeOf = (o: Outline | null): number => (o ? o.data.reduce((s, v) => s + (v > 0 ? 1 : 0), 0) / o.data.length : 0);

/** Begins with what the taps mean in one picture. First from afar, as its size isn't known, then with it filling the view */
async function begin(p: Picture, taps: Tap[], ai: OutlineAi): Promise<{ outline: Outline; memory: Memory } | null> {
  const memory = new Memory();
  const whole = wholeOf(p);
  let view = viewOf(p, [0, 0, p.width, p.height], whole);
  const asked = (v: View, box: [number, number, number, number] | null, more: [number, number][] = []): [number, number, number][] => {
    const at = (x: number, y: number, label: number): [number, number, number] => [(x - v.x) / v.side, (y - v.y) / v.side, label];
    return [...(box ? [at(box[0], box[1], 2), at(box[2], box[3], 3)] : []), ...taps.map((t) => at(t.x * p.width, t.y * p.height, t.off ? 0 : 1)), ...more.map(([x, y]) => at(x, y, 1))];
  };
  let far = asOutline(await memory.show(ai, p, view, asked(view, null)), view);
  // One tap can land on a letter or a screw, and then that is all it finds. A few spots around the tap mean the thing it is on
  if (taps.length === 1 && sizeOf(far) < 0.012) {
    for (const reach of [0.035, 0.06]) {
      const [x, y] = [taps[0].x * p.width, taps[0].y * p.height];
      const around = [[0, -1], [0, 1], [-1, 0], [1, 0]].map(([a, b]): [number, number] => [x + a * reach * whole, y + b * reach * whole]);
      const wide = asOutline(await memory.show(ai, p, view, asked(view, null, around)), view);
      if (!wide || wide.sure < 0.6 || sizeOf(wide) < 3 * sizeOf(far) || !around.every(([u, v]) => isOn(wide, u, v))) continue;
      far = wide;
      break;
    }
  }
  const box = far && boxOf(far);
  if (!far || !box) return null;
  const side = Math.min(whole, longOf(box) * ROOM);
  if (side > whole * 0.8) return { outline: far, memory };
  view = viewOf(p, box, side);
  const near = asOutline(await memory.show(ai, p, view, asked(view, box)), view);
  if (near) return { outline: near, memory };
  // From near it can't be told: stay with the view from afar
  view = far;
  await memory.show(ai, p, view, asked(view, null));
  return { outline: far, memory };
}

/** The outline of what was tapped, in one picture */
export const outlineAt = async (p: Picture, taps: Tap[], ai: OutlineAi): Promise<Outline | null> => (await begin(p, taps, ai))?.outline ?? null;

/** Long side of the pictures details are looked for in */
export const DETAIL_LONG = 960;
/** Details kept of every picture, to work out the turning with */
const MOST_MARKS = 1000;

/** The item's details: those well inside its outline, as at the rim the background shows in them too */
function detailsOf(b: Grey, o: Outline): PictureMarks {
  const box = boxOf(o)!;
  const deep = depthInside(o.data, 3);
  const cell = (x: number, y: number): number => {
    const u = Math.floor(((x / b.k - o.x) / o.side) * N);
    const v = Math.floor(((y / b.k - o.y) / o.side) * N);
    return u < 0 || v < 0 || u >= N || v >= N ? 0 : deep[v * N + u];
  };
  const m = new Uint8Array(b.w * b.h);
  for (let y = Math.max(0, Math.floor(box[1] * b.k)); y < Math.min(b.h, box[3] * b.k); y++) for (let x = Math.max(0, Math.floor(box[0] * b.k)); x < Math.min(b.w, box[2] * b.k); x++) m[y * b.w + x] = 1;
  return lookForMarks(b.g, b.w, b.h, m)((x, y) => cell(x, y) > 2, MOST_MARKS);
}

/** How crisp the item itself is: the background may be sharp while the item is a blur */
function crispness(b: Grey, o: Outline): number {
  const deep = depthInside(o.data, 4);
  let sum = 0;
  let n = 0;
  for (let y = Math.max(1, Math.floor(o.y * b.k)); y < Math.min(b.h - 1, (o.y + o.side) * b.k); y += 2)
    for (let x = Math.max(1, Math.floor(o.x * b.k)); x < Math.min(b.w - 1, (o.x + o.side) * b.k); x += 2) {
      const u = Math.floor(((x / b.k - o.x) / o.side) * N);
      const v = Math.floor(((y / b.k - o.y) / o.side) * N);
      if (u < 0 || v < 0 || u >= N || v >= N || deep[v * N + u] < 4) continue;
      const i = y * b.w + x;
      sum += (4 * b.g[i] - b.g[i - 1] - b.g[i + 1] - b.g[i - b.w] - b.g[i + b.w]) ** 2;
      n++;
    }
  return n > 30 ? Math.sqrt(sum / n) : 0;
}

/** Side of the small pictures */
export const SMALL_SIDE = 72;
/** The item in one picture, small: for telling whether two pictures show the same side of it */
export interface Small extends View {
  /** Red, green, blue and whether it is the item, for SMALL_SIDE squared. x, y and side are in pixels of a picture DETAIL_LONG long */
  data: Uint8Array;
}

export function smallOf(p: Picture, o: Outline): Small {
  const box = boxOf(o)!;
  const side = longOf(box) * 1.06;
  const v = { x: (box[0] + box[2]) / 2 - side / 2, y: (box[1] + box[3]) / 2 - side / 2, side };
  // Twice as large first and then halved, so fine print turns into an even tone
  const px = p.square(v, SMALL_SIDE * 2);
  const data = new Uint8Array(SMALL_SIDE * SMALL_SIDE * 4);
  for (let y = 0; y < SMALL_SIDE; y++)
    for (let x = 0; x < SMALL_SIDE; x++) {
      const i = (y * SMALL_SIDE + x) * 4;
      const q = (y * 2 * SMALL_SIDE * 2 + x * 2) * 4;
      for (let c = 0; c < 3; c++) data[i + c] = (px[q + c] + px[q + 4 + c] + px[q + SMALL_SIDE * 8 + c] + px[q + SMALL_SIDE * 8 + 4 + c]) / 4;
      data[i + 3] = isOn(o, v.x + ((x + 0.5) / SMALL_SIDE) * side, v.y + ((y + 0.5) / SMALL_SIDE) * side) ? 1 : 0;
    }
  const k = DETAIL_LONG / wholeOf(p);
  return { x: v.x * k, y: v.y * k, side: side * k, data };
}

/** A camera with small pictures has no more to give, but all sizes are told as if they were DETAIL_LONG long */
function scaled(m: PictureMarks | null, by: number): PictureMarks | null {
  if (!m || Math.abs(by - 1) < 1e-3) return m;
  // Places count from the middle of the first pixel
  return { ...m, xy: m.xy.map((v) => (v + 0.5) * by - 0.5), size: m.size.map((v) => v * by) };
}

export interface Followed {
  /** The item in every picture; null where it could not be seen */
  outlines: (Outline | null)[];
  /** The same in small */
  small: (Small | null)[];
  /** Details on the item in every picture, in pixels of a picture DETAIL_LONG long */
  marks: (PictureMarks | null)[];
  /** How crisp the item is in every picture, comparable within one recording */
  crisp: number[];
}

export interface FollowTools {
  ai: OutlineAi;
  onStep: (done: number, all: number) => void;
  stopped: () => boolean;
}

/** The outline of the item in every picture, from the taps in the first. Null when there is nothing at the taps */
export async function followItem(count: number, load: (i: number) => Promise<Picture>, taps: Tap[], tools: FollowTools): Promise<Followed | null> {
  const out: Followed = { outlines: new Array(count).fill(null), small: new Array(count).fill(null), marks: new Array(count).fill(null), crisp: new Array(count).fill(0) };
  const keep = (n: number, p: Picture, o: Outline) => {
    const b = p.grey(DETAIL_LONG);
    out.outlines[n] = o;
    out.marks[n] = scaled(detailsOf(b, o), DETAIL_LONG / (wholeOf(p) * b.k));
    out.crisp[n] = crispness(b, o);
    out.small[n] = smallOf(p, o);
  };
  const p0 = await load(0);
  const got = await begin(p0, taps, tools.ai);
  if (!got) return null;
  const { memory } = got;
  keep(0, p0, got.outline);
  // Pictures come in two sizes, so what is known about the last one is kept as parts of a whole picture
  let size = wholeOf(p0);
  let last: { box: [number, number, number, number]; side: number } = { box: boxOf(got.outline)!, side: got.outline.side };
  for (let n = 1; n < count && !tools.stopped(); n++) {
    tools.onStep(n, count);
    const p = await load(n);
    const k = wholeOf(p) / size;
    size = wholeOf(p);
    last = { box: last.box.map((v) => v * k) as typeof last.box, side: last.side * k };
    const view = viewOf(p, last.box, Math.min(size, last.side));
    const o = asOutline(await memory.show(tools.ai, p, view, null), view);
    const box = o && boxOf(o);
    if (!o || !box) {
      // Out of sight: look further round, until it comes back
      last.side = Math.min(size, last.side * 1.4);
      continue;
    }
    keep(n, p, o);
    const rim = view.side * 0.02;
    const cut =
      (box[0] < view.x + rim && view.x > 1) ||
      (box[1] < view.y + rim && view.y > 1) ||
      (box[2] > view.x + view.side - rim && view.x + view.side < p.width - 1) ||
      (box[3] > view.y + view.side - rim && view.y + view.side < p.height - 1);
    // It reaches beyond the view: widen at once. Otherwise the view changes slowly, as the AI compares it with the last ones
    const want = cut ? view.side * 1.4 : longOf(box) * ROOM;
    last = { box, side: Math.min(size, Math.max(size * 0.12, Math.max(view.side * 0.92, Math.min(view.side * (cut ? 1.4 : 1.12), want)))) };
  }
  return out;
}

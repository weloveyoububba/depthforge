/// <reference lib="webworker" />
import './wasmMemoryCap';
import { asPicture, followItem, isOn, outlineAt, PLAIN, SIGHT, type AiAnswer, type OutlineAi, type Picture } from './itemOutline';
import { SPOT_SIGHT, SPOT_SPAN, SPOTS, watchSpots, type SpotAi, type SpotWatch } from './spotTrack';

/**
 * The two AIs of the in-hand scan, away from the page: one cuts the item out of the hand that turns it, the other follows
 * spots on it from picture to picture. A worker holds one of them, and closing it hands all of its memory back.
 *
 * They are EdgeTAM (Meta, Apache-2.0) and LocoTrack (KAIST, Apache-2.0), see public/models.
 */
const LIBRARY = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm';
/** Folders below public/models. A new version of a file needs a new name, as phones keep the old one for good */
const MODELS = { outline: 'outline', spots: 'spots', look: 'spots-look', follow: 'spots-follow' };
type Model = keyof typeof MODELS;

const scope = self as unknown as DedicatedWorkerGlobalScope;

interface Loaded {
  lib: any;
  /** One run of the model: named numbers in, named numbers out */
  run: (feeds: Record<string, [string, Float32Array | Int32Array | Uint8Array, number[]]>) => Promise<Record<string, Float32Array>>;
}

async function load(which: Model, device: 'webgpu' | 'wasm'): Promise<Loaded> {
  const lib: any = await import(/* @vite-ignore */ LIBRARY);
  // They come with the app itself, not from the library's own model store
  lib.env.allowRemoteModels = false;
  lib.env.allowLocalModels = true;
  lib.env.localModelPath = new URL(`${import.meta.env.BASE_URL}models/`, scope.location.origin).href;
  lib.env.useBrowserCache = true;
  if (device === 'webgpu' && !(await (navigator as any).gpu?.requestAdapter?.())) throw new Error('no graphics adapter');
  const model = await lib.AutoModel.from_pretrained(MODELS[which], {
    device,
    dtype: 'fp32',
    // By default the engine keeps every piece of graphics memory it ever used, half a gigabyte for the outline AI. Phones close
    // the page for that. This way it gives back what is not needed any more; the answers stay the same
    session_options: device === 'webgpu' ? { enableCpuMemArena: false, executionProviders: [{ name: 'webgpu', storageBufferCacheMode: 'lazyRelease' }] } : { enableCpuMemArena: false },
    progress_callback: (info: any) => {
      if (info?.status === 'progress' && typeof info.progress === 'number') scope.postMessage({ type: 'progress', progress: info.progress });
    },
  });
  return {
    lib,
    run: async (feeds) => {
      const out = await model(Object.fromEntries(Object.entries(feeds).map(([k, [kind, data, dims]]) => [k, new lib.Tensor(kind, data, dims)])));
      // The answers may live in memory the next run writes over
      // On the processor they are a copy already, and another one of these sizes would only be waste
      const own = Object.fromEntries(Object.entries(out).map(([k, t]: [string, any]) => [k, device === 'wasm' ? (t.data as Float32Array) : Float32Array.from(t.data as Float32Array)]));
      for (const t of Object.values(out)) (t as any)?.dispose?.();
      return own;
    },
  };
}

const outlineAi =
  ({ run }: Loaded): OutlineAi =>
  async (f) => {
    const out = await run({
      pixel_values: ['float32', f.pixel_values, [1, 3, SIGHT, SIGHT]],
      notes: ['float32', f.notes, [f.notes.length / 64, 1, 64]],
      notes_at: ['float32', f.notes_at, [f.notes_at.length / 64, 1, 64]],
      pointers: ['float32', f.pointers, [f.pointers.length / 64, 1, 64]],
      start: ['bool', Uint8Array.of(f.start ? 1 : 0), [1]],
      points: ['float32', f.points, [1, 1, f.labels.length, 2]],
      labels: ['int32', f.labels, [1, 1, f.labels.length]],
    });
    return { ...out, there: out.there[0] } as unknown as AiAnswer;
  };

const spotAi =
  ({ run }: Loaded): SpotAi =>
  async (pictures, spots) => {
    const out = await run({ pictures: ['float32', pictures, [SPOT_SPAN, 3, SPOT_SIGHT, SPOT_SIGHT]], spots: ['float32', spots, [SPOTS, 3]] });
    return { places: out.places, hidden: out.hidden, unsure: out.unsure };
  };

/** What the first half finds in the pictures, at three sizes: numbers for each picture */
const FOUND = { low: [256, 32, 32], mid: [128, 64, 64], high: [64, 128, 128] } as const;
type Layer = keyof typeof FOUND;
const LAYERS = Object.keys(FOUND) as Layer[];
const LOOK_AT = 8;
const FOLLOW_AT = 28;

/**
 * The same AI in two halves, for the processor. In one piece it takes a gigabyte, which a phone may not have. The first half
 * looks at the pictures, 8 at a time, and what it finds is kept for the next run, which shares many of them. The second half
 * follows the spots, 28 at a time. The answers are the same to the last digit.
 */
const spotAiInParts = (look: Loaded, follow: Loaded): SpotAi => {
  const one = (l: Layer) => FOUND[l][0] * FOUND[l][1] * FOUND[l][2];
  const found = Object.fromEntries(LAYERS.map((l) => [l, new Float32Array(one(l) * SPOT_SPAN)])) as Record<Layer, Float32Array>;
  let held: (number | null)[] = new Array(SPOT_SPAN).fill(null);
  const size = 3 * SPOT_SIGHT * SPOT_SIGHT;
  return async (pictures, spots, names) => {
    const want: (number | null)[] = names ?? new Array(SPOT_SPAN).fill(null);
    // The next run begins some pictures further on: what both share moves to its new place
    const from = want.findIndex((w) => w !== null && held.includes(w));
    const by = from < 0 ? 0 : held.indexOf(want[from]) - from;
    const ready = want.map((w, t) => w !== null && from >= 0 && held[t + by] === w);
    const first = ready.indexOf(true);
    const last = ready.lastIndexOf(true);
    if (by && first >= 0) for (const l of LAYERS) found[l].copyWithin(first * one(l), (first + by) * one(l), (last + 1 + by) * one(l));
    // Not known until this run went well
    held = new Array(SPOT_SPAN).fill(null);
    const open = ready.flatMap((r, t) => (r && t >= first && t <= last ? [] : [t]));
    const batch = new Float32Array(size * LOOK_AT);
    for (let k = 0; k < open.length; k += LOOK_AT) {
      const some = open.slice(k, k + LOOK_AT);
      some.forEach((t, i) => batch.set(pictures.subarray(t * size, (t + 1) * size), i * size));
      const out = await look.run({ pictures: ['float32', batch, [LOOK_AT, 3, SPOT_SIGHT, SPOT_SIGHT]] });
      for (const l of LAYERS) some.forEach((t, i) => found[l].set(out[l].subarray(i * one(l), (i + 1) * one(l)), t * one(l)));
    }
    held = want;
    const answer = { places: new Float32Array(SPOTS * SPOT_SPAN * 2), hidden: new Float32Array(SPOTS * SPOT_SPAN).fill(99), unsure: new Float32Array(SPOTS * SPOT_SPAN).fill(99) };
    for (let k = 0; k < SPOTS; k += FOLLOW_AT) {
      const some = spots.slice(k * 3, (k + FOLLOW_AT) * 3);
      // Fewer spots than the AI takes are filled up with the first one, and a part of only those tells nothing new
      if (k && some.every((v, i) => v === spots[i % 3])) continue;
      const out = await follow.run({
        ...Object.fromEntries(LAYERS.map((l) => [l, ['float32', found[l], [SPOT_SPAN, ...FOUND[l]]] as [string, Float32Array, number[]]])),
        spots: ['float32', some, [FOLLOW_AT, 3]],
      });
      for (const name of ['places', 'hidden', 'unsure'] as const) answer[name].set(out[name], (k * answer[name].length) / SPOTS);
    }
    return answer;
  };
};

/**
 * One canvas for every size that is needed. Safari frees the old memory of a resized canvas only much later, and with several
 * sizes for each of a few hundred pictures that adds up until the phone closes the page.
 */
const pens = new Map<string, OffscreenCanvasRenderingContext2D>();
function penFor(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const key = `${w} ${h}`;
  let pen = pens.get(key);
  if (!pen) {
    if (pens.size > 5) {
      for (const old of pens.values()) old.canvas.width = old.canvas.height = 0;
      pens.clear();
    }
    pens.set(key, (pen = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })!));
    pen.imageSmoothingQuality = 'high';
  }
  return pen;
}
let shown: ImageBitmap | null = null;

/** One picture at a time: opening the next lets go of the last */
async function open(blob: Blob): Promise<Picture> {
  const b = await createImageBitmap(blob);
  shown?.close();
  shown = b;
  const { width, height } = b;
  const paint = (w: number, h: number, draw: (pen: OffscreenCanvasRenderingContext2D) => void): Uint8ClampedArray => {
    const pen = penFor(w, h);
    draw(pen);
    return pen.getImageData(0, 0, w, h).data;
  };
  return {
    width,
    height,
    square: (v, size) =>
      paint(size, size, (pen) => {
        pen.fillStyle = `rgb(${PLAIN.join(' ')})`;
        pen.fillRect(0, 0, size, size);
        const k = size / v.side;
        // A turned square reaches further at its corners
        const more = v.turn ? v.side * 0.21 : 0;
        // Only the part inside the picture is drawn: browsers disagree about what lies beyond it
        const x0 = Math.max(0, v.x - more);
        const y0 = Math.max(0, v.y - more);
        const x1 = Math.min(width, v.x + v.side + more);
        const y1 = Math.min(height, v.y + v.side + more);
        if (x1 <= x0 || y1 <= y0) return;
        if (v.turn) {
          pen.translate(size / 2, size / 2);
          pen.rotate(-v.turn);
          pen.translate(-size / 2, -size / 2);
        }
        pen.drawImage(b, x0, y0, x1 - x0, y1 - y0, (x0 - v.x) * k, (y0 - v.y) * k, (x1 - x0) * k, (y1 - y0) * k);
        pen.resetTransform();
      }),
    grey: (long) => {
      const k = Math.min(1, long / Math.max(width, height));
      const w = Math.round(width * k);
      const h = Math.round(height * k);
      const px = paint(w, h, (pen) => pen.drawImage(b, 0, 0, w, h));
      const g = new Float32Array(w * h);
      for (let i = 0, q = 0; i < g.length; i++, q += 4) g[i] = 0.3 * px[q] + 0.59 * px[q + 1] + 0.11 * px[q + 2];
      return { g, w, h, k };
    },
  };
}

/** A graphics chip can take a model and then answer nonsense: it has to follow a plain square from one picture to the next first */
async function proveOutline(a: OutlineAi): Promise<void> {
  const size = 640;
  const picture = (at: number): Picture => {
    const data = new Uint8ClampedArray(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      const x = i % size;
      const on = x > at && x < at + 200 && i > 200 * size && i < 430 * size;
      data.set(on ? [225, 190, 60, 255] : [60, 80, 105, 255], i * 4);
    }
    return asPicture({ data, width: size, height: size });
  };
  const places = [210, 235];
  const got = await followItem(places.length, async (i) => picture(places[i]), [{ x: 0.5, y: 0.5 }], { ai: a, onStep: () => {}, stopped: () => false });
  const fits = places.every((at, i) => {
    const o = got?.outlines[i];
    if (!o) return false;
    let both = 0;
    let either = 0;
    for (let y = 2; y < size; y += 4)
      for (let x = 2; x < size; x += 4) {
        const on = x > at && x < at + 200 && y > 200 && y < 430;
        const said = isOn(o, x, y);
        if (on && said) both++;
        if (on || said) either++;
      }
    return both / Math.max(1, either) > 0.8;
  });
  if (!fits) throw new Error('the outline AI answers wrongly on this chip');
}

/** The same for the other one: a chequered square slides across, and its corners have to be followed */
async function proveSpots(a: SpotAi): Promise<void> {
  const n = SPOT_SIGHT;
  const at = (t: number) => 60 + t * 2;
  const pictures = new Float32Array(SPOT_SPAN * 3 * n * n);
  for (let t = 0; t < SPOT_SPAN; t++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const u = x - at(t);
        const v = y - 80;
        const on = u >= 0 && v >= 0 && u < 96 && v < 96;
        const c = on ? (((u >> 4) * 5 + (v >> 4) * 3) % 7 < 3 ? [0.8, 0.5, -0.4] : [-0.2, 0.1, 0.6]) : [-0.5, -0.4, -0.3];
        for (let k = 0; k < 3; k++) pictures[(t * 3 + k) * n * n + y * n + x] = c[k];
      }
  const spots = new Float32Array(SPOTS * 3);
  for (let j = 0; j < SPOTS; j++) spots.set([6, 80 + 16 * (1 + (j % 5)), at(6) + 16 * (1 + (Math.floor(j / 5) % 5))], j * 3);
  const { places } = await a(pictures, spots);
  let good = 0;
  for (let j = 0; j < SPOTS; j++) {
    const end = (j * SPOT_SPAN + SPOT_SPAN - 1) * 2;
    if (Math.hypot(places[end] - (spots[j * 3 + 2] + at(SPOT_SPAN - 1) - at(6)), places[end + 1] - spots[j * 3 + 1]) < 4) good++;
  }
  if (good < SPOTS * 0.7) throw new Error('the tracking AI answers wrongly on this chip');
}

let outline: OutlineAi | null = null;
let spot: SpotAi | null = null;
/** The pictures whose spots were followed, for the questions that come up while the turning is worked out */
let watch: SpotWatch | null = null;
/** Without the graphics chip everything takes many times as long */
let slow = false;

scope.onmessage = async (event: MessageEvent<any>) => {
  const m = event.data;
  const onStep = (done: number, all: number) => scope.postMessage({ type: 'step', done, all });
  try {
    if (m.type === 'load') {
      slow = m.device !== 'webgpu';
      const parts = m.which === 'spots' && slow;
      const got = await load(parts ? 'look' : m.which, m.device);
      // The model is in: the wait for the first run starts from here
      scope.postMessage({ type: 'alive' });
      const alive = <A extends unknown[], R>(f: (...a: A) => Promise<R>) => async (...a: A): Promise<R> => {
        const r = await f(...a);
        // Each run can be slow, so the page is told there is still life here
        scope.postMessage({ type: 'alive' });
        return r;
      };
      // Only a graphics chip needs proving, and on the processor it would add half a minute to every opening
      if (m.which === 'spots') {
        spot = parts ? spotAiInParts(got, await load('follow', m.device)) : spotAi(got);
        if (m.device === 'webgpu') await proveSpots(alive(spot));
      } else {
        outline = outlineAi(got);
        if (m.device === 'webgpu') await proveOutline(alive(outline));
      }
      scope.postMessage({ type: 'ready' });
    } else if (m.type === 'outline') {
      scope.postMessage({ type: 'done', value: await outlineAt(await open(m.blob), m.taps, outline!) });
    } else if (m.type === 'follow') {
      const blobs = m.blobs as Blob[];
      scope.postMessage({ type: 'done', value: await followItem(blobs.length, (i) => open(blobs[i]), m.taps, { ai: outline!, onStep, stopped: () => false }) });
    } else if (m.type === 'spots') {
      const blobs = m.blobs as Blob[];
      watch = watchSpots(m.sizes, (i) => open(blobs[i]), m.outlines, { ai: spot!, onStep, stopped: () => false, slow });
      scope.postMessage({ type: 'done', value: await watch.follow() });
    } else if (m.type === 'across') {
      scope.postMessage({ type: 'done', value: watch ? await watch.across(m.moments) : null });
    }
  } catch (err) {
    scope.postMessage({ type: 'failed', message: err instanceof Error ? err.message : String(err) });
  }
};

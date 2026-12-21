import type { FocusMask } from './focusObject';
import type { SideView } from './fourSides';
import type { RealSize } from './realSize';
import { buildFromSides, type FourSidesResult } from './fourSidesObject';

/** Where to stand for each photo, in degrees to the right of the front. The four sides come first, then the corners. */
export const SPOTS = [
  { name: 'Front', turn: 0, hint: 'Take the front. Aim slightly down at the item' },
  { name: 'Right', turn: 90, hint: 'Walk a quarter of the way around to your right, then take this side' },
  { name: 'Back', turn: 180, hint: 'Keep going right to the back. Stay about as far away and as high as before' },
  { name: 'Left', turn: 270, hint: 'One more quarter turn to the right for the last side' },
  { name: 'Front right', turn: 45, hint: 'Stand halfway between your front and right photos' },
  { name: 'Back right', turn: 135, hint: 'Stand halfway between your right and back photos' },
  { name: 'Back left', turn: 225, hint: 'Stand halfway between your back and left photos' },
  { name: 'Front left', turn: 315, hint: 'Stand halfway between your left and front photos' },
];
/** The photos that are always needed */
export const MAIN = 4;

/** All eight in the order you meet them, walking around to the right */
export const AROUND = [0, 4, 1, 5, 2, 6, 3, 7];

export const hintFor = (at: number, eight: boolean): string => {
  if (!eight || at === 0) return SPOTS[at].hint;
  const step = AROUND.indexOf(at);
  return step === 1
    ? 'Walk a few steps to your right, halfway to the side, then take this one'
    : `Keep going right, the same small step again. Picture ${step + 1} of 8`;
};

export const spotName = (turn: number): string => SPOTS.find((s) => s.turn === turn)?.name.toLowerCase() ?? 'this';

/** Which spot each file belongs to when several are picked at once. Null when that can't be known. */
export function spotsFor(files: number, at: number, empty: boolean): number[] | null {
  if (files === 1) return [at];
  // All the way around in one go: eight photos are in walking order, so every second one is a corner
  if (files === SPOTS.length) return SPOTS.map((_, i) => SPOTS.findIndex((s) => s.turn === i * 45));
  if (files === MAIN) return [0, 1, 2, 3];
  return empty && files < MAIN ? Array.from({ length: files }, (_, i) => i) : null;
}

/** Someone who walked to the left: right and left trade places, and so do the corners next to them */
export const mirrored = <T>(spots: T[]): T[] => spots.map((_, i) => spots[SPOTS.findIndex((s) => s.turn === (360 - SPOTS[i].turn) % 360)]);

/** Photos in the order you meet them walking around, starting at the front. Throws when a main side is missing. */
export function inWalkingOrder<T extends { turn: number }>(photos: T[]): T[] {
  const byTurn = new Map<number, T>();
  for (const p of photos) byTurn.set(((p.turn % 360) + 360) % 360, p);
  for (const s of SPOTS.slice(0, MAIN)) if (!byTurn.has(s.turn)) throw new Error(`The ${s.name.toLowerCase()} photo is missing. Add it first.`);
  return [...byTurn].sort((a, b) => a[0] - b[0]).map(([turn, p]) => ({ ...p, turn }));
}

/** Which photos went into the object, by their place in the list */
export type SidesBuild = FourSidesResult;

/** The same photo in fewer pixels, for a phone that is short of memory */
function lighter(view: SideView): SideView {
  const most = 448;
  const { width: w, height: h, table, detail } = view;
  const k = Math.min(1, most / Math.max(w, h));
  const W = Math.round(w * k);
  const H = Math.round(h * k);
  const from = new Int32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) from[y * W + x] = Math.round((y / (H - 1)) * (h - 1)) * w + Math.round((x / (W - 1)) * (w - 1));
  const nearness = new Float32Array(W * H);
  const rgb = new Uint8ClampedArray(W * H * 3);
  const data = new Uint8Array(W * H);
  from.forEach((i, j) => {
    nearness[j] = view.nearness[i];
    for (let c = 0; c < 3; c++) rgb[j * 3 + c] = view.rgb[i * 3 + c];
    data[j] = view.mask.data[Math.round((((i / w) | 0) / (h - 1)) * (view.mask.height - 1)) * view.mask.width + Math.round(((i % w) / (w - 1)) * (view.mask.width - 1))];
  });
  let less = detail;
  if (detail && Math.max(detail.width, detail.height) > 800) {
    const dw = detail.width >> 1;
    const dh = detail.height >> 1;
    const light = new Uint8Array(dw * dh);
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) light[y * dw + x] = detail.light[y * 2 * detail.width + x * 2];
    less = { width: dw, height: dh, light };
  }
  return {
    ...view,
    width: W,
    height: H,
    nearness,
    rgb,
    mask: { ...view.mask, width: W, height: H, data },
    table: table && [table[0], (table[1] * (w - 1)) / (W - 1), (table[2] * (h - 1)) / (H - 1)],
    detail: less,
  };
}

/** Builds from all the photos. If the corner photos spoil it, the four main ones still make an object. */
export function buildFromSpots(given: SideView[], stage: (text: string) => void, size?: RealSize, light = false): SidesBuild | null {
  const views = light ? given.map(lighter) : given;
  const all = views.map((_, i) => i);
  let trouble: unknown = null;
  try {
    const made = buildFromSides(views, true, stage, size, light);
    if (made) return made;
  } catch (err) {
    trouble = err;
  }
  const main = all.filter((i) => views[i].turn % 90 === 0);
  if (main.length < views.length) {
    stage("The corner photos didn't fit. Trying the four main ones");
    const made = buildFromSides(main.map((i) => views[i]), true, stage, size, light);
    return made && { ...made, used: main };
  }
  if (trouble) throw trouble;
  return null;
}

/** Something about a photo that will cost quality, worth a retake but no reason to stop. Null when all is well. */
export function photoWarning(mask: FocusMask, long: number, short: number): string | null {
  const { width: w, height: h, data } = mask;
  let cut = 0;
  for (let x = 0; x < w; x++) cut += (data[w + x] || data[x] ? 1 : 0) + (data[(h - 2) * w + x] || data[(h - 1) * w + x] ? 1 : 0);
  for (let y = 0; y < h; y++) cut += (data[y * w + 1] || data[y * w] ? 1 : 0) + (data[y * w + w - 2] || data[y * w + w - 1] ? 1 : 0);
  if (cut > Math.max(w, h) * 0.03) return 'The item runs off the edge of this photo. Step back and retake it if you can.';
  // Phones take 4:3 photos, or 16:9 at most
  if (long / short < 1.25) return 'This photo looks cropped. The full one gives a truer shape.';
  if (long / short > 2) return 'This looks like a screenshot. The original photo gives a truer shape.';
  return null;
}

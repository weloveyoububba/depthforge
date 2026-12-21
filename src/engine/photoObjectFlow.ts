import type { DepthFrame, StudioScene } from '../types/studio';
import { estimateFrameDepth, releaseAi, resampleDepthBilinear } from './depthEngine';
import { findTappedItem, type FocusMask } from './focusObject';
import { buildPhotoObjectInBackground, buildSidesInBackground } from './fusionClient';
import type { SideView } from './fourSides';
import { MAIN, inWalkingOrder, spotName } from './photoSides';
import { giveRealSize, type RealSize } from './realSize';
import { paintSkin, placeSkin } from './objectFromPhoto';

/** Most phone main cameras: about 66 degrees along the longer side */
const PHOTO_TAN = 0.7;
const GRID = 640;

export interface Measured {
  width: number;
  height: number;
  rgb: Uint8ClampedArray;
  /** Raw AI output; larger = nearer */
  nearness: Float32Array;
  /** Brightness at higher resolution: carries the engravings */
  detail: { width: number; height: number; light: Uint8Array };
}

/** Runs the AI on part of a picture (all values 0..1) at full detail. Null when the AI isn't available. */
export async function measureRegion(
  picture: HTMLCanvasElement,
  region: Region,
  sharpest = 2400
): Promise<Measured | null> {
  const sx = region.x * picture.width;
  const sy = region.y * picture.height;
  const sw = region.w * picture.width;
  const sh = region.h * picture.height;
  const long = Math.max(sw, sh);
  const draw = (max: number): HTMLCanvasElement => {
    const c = document.createElement('canvas');
    c.width = Math.max(32, Math.round((sw / long) * max));
    c.height = Math.max(32, Math.round((sh / long) * max));
    const ctx = c.getContext('2d', { willReadFrequently: true })!;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(picture, sx, sy, sw, sh, 0, 0, c.width, c.height);
    return c;
  };
  const small = draw(GRID);
  const { width, height } = small;
  const px = small.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, width, height).data;
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
    rgb[j] = px[i];
    rgb[j + 1] = px[i + 1];
    rgb[j + 2] = px[i + 2];
  }
  small.width = 0;
  const large = draw(Math.max(GRID, Math.min(sharpest, Math.round(long))));
  const lp = large.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, large.width, large.height).data;
  const detail = { width: large.width, height: large.height, light: new Uint8Array(large.width * large.height) };
  for (let i = 0; i < detail.light.length; i++) detail.light[i] = 0.3 * lp[i * 4] + 0.59 * lp[i * 4 + 1] + 0.11 * lp[i * 4 + 2];
  large.width = 0;
  const ai = draw(518);
  const url = ai.toDataURL('image/jpeg', 0.94);
  ai.width = 0;
  const res = await estimateFrameDepth(url, rgb, width, height, 'auto', undefined, true);
  if (res.source !== 'ai' || !res.rawModel) return null;
  return { width, height, rgb, detail, nearness: resampleDepthBilinear(res.rawModel.data, res.rawModel.width, res.rawModel.height, width, height) };
}

function spreadMask(src: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let a = src;
  for (let k = 0; k < r; k++) {
    const b = a.slice();
    for (let y = 1; y < h - 1; y++)
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        if (!a[i] && (a[i - 1] || a[i + 1] || a[i - w] || a[i + w])) b[i] = 1;
      }
    a = b;
  }
  return a;
}

/** Closes the thin seams left between parts that were tapped separately */
export function bridge(mask: FocusMask): FocusMask {
  const { width: w, height: h } = mask;
  const r = Math.max(3, Math.round(Math.max(w, h) * 0.012));
  let a = mask.data;
  for (const value of [1, 0])
    for (let k = 0; k < r; k++) {
      const b = a.slice();
      for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (a[i] !== value && (a[i - 1] === value || a[i + 1] === value || a[i - w] === value || a[i + w] === value)) b[i] = value;
        }
      a = b;
    }
  for (let i = 0; i < a.length; i++) if (mask.data[i]) a[i] = 1;
  return { ...mask, data: a };
}

/** Adds the part under a tap (0..1) to an outline. Null when nothing stands apart there. */
export function outlineTap(m: Measured, x: number, y: number, before: FocusMask | null): FocusMask | null {
  const mask = findTappedItem(m.nearness, m.width, m.height, x * (m.width - 1), y * (m.height - 1));
  if (!mask || !before) return mask;
  for (let i = 0; i < mask.data.length; i++) if (before.data[i]) mask.data[i] = 1;
  mask.table = before.table ?? mask.table;
  return bridge(mask);
}

/** Deepest point inside the outline, for when the taps themselves are not known */
function heart(mask: FocusMask): [number, number] {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let i = 0; i < mask.data.length; i++)
    if (mask.data[i]) {
      sx += i % mask.width;
      sy += (i / mask.width) | 0;
      n++;
    }
  sx /= n || 1;
  sy /= n || 1;
  let best: [number, number] = [sx, sy];
  let near = Infinity;
  for (let i = 0; i < mask.data.length; i += 3) {
    const x = i % mask.width;
    const y = (i / mask.width) | 0;
    const r = 3;
    if (x < r || y < r || x >= mask.width - r || y >= mask.height - r) continue;
    if (![i, i - r, i + r, i - r * mask.width, i + r * mask.width].every((k) => mask.data[k])) continue;
    const d = (x - sx) ** 2 + (y - sy) ** 2;
    if (d < near) {
      near = d;
      best = [x, y];
    }
  }
  return [best[0] / (mask.width - 1), best[1] / (mask.height - 1)];
}

interface Region {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Looks at the item a second time up close, since the AI sees far more detail when the item fills its view. */
async function closeUp(
  picture: HTMLCanvasElement,
  rough: FocusMask,
  taps: [number, number][],
  sharpest = 2400,
  again = true,
  /** The whole outline was looked at and approved: sharpen it, but never settle for just a part of it */
  whole = false
): Promise<{ m: Measured; mask: FocusMask; region: Region } | null> {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < rough.data.length; i++)
    if (rough.data[i]) {
      const x = (i % rough.width) / (rough.width - 1);
      const y = ((i / rough.width) | 0) / (rough.height - 1);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
    }
  if (x1 <= x0 || y1 <= y0) return null;
  // Room all round, most of it below: the table in front tells which way is up
  // ...but no more than needed, since every bit of room costs detail on the item itself
  const iw = (x1 - x0) * picture.width;
  const ih = (y1 - y0) * picture.height;
  const pad = ih > iw * 1.15 ? 0.45 * ih : 0.45 * Math.min(iw, ih) + 0.06 * Math.max(iw, ih);
  const px = pad / picture.width;
  const py = pad / picture.height;
  const region = { x: Math.max(0, x0 - px), y: Math.max(0, y0 - py * 0.6), w: 0, h: 0 };
  region.w = Math.min(1, x1 + px) - region.x;
  region.h = Math.min(1, y1 + py) - region.y;

  const m = await measureRegion(picture, region, sharpest);
  if (!m) return null;

  const scaled: FocusMask = { width: m.width, height: m.height, data: new Uint8Array(m.width * m.height), table: null };
  let roughN = 0;
  for (let y = 0; y < m.height; y++)
    for (let x = 0; x < m.width; x++) {
      const X = Math.round((region.x + (x / (m.width - 1)) * region.w) * (rough.width - 1));
      const Y = Math.round((region.y + (y / (m.height - 1)) * region.h) * (rough.height - 1));
      if (rough.data[Y * rough.width + X]) {
        scaled.data[y * m.width + x] = 1;
        roughN++;
      }
    }
  let fine: FocusMask | null = null;
  for (const [tx, ty] of taps.length > 0 ? taps : [heart(rough)]) {
    const part = outlineTap(m, (tx - region.x) / region.w, (ty - region.y) / region.h, fine);
    if (part) fine = part;
  }
  let mask = scaled;
  const alike = (a: Uint8Array, b: Uint8Array) => {
    let both = 0;
    let any = 0;
    for (let i = 0; i < a.length; i++) {
      both += a[i] & b[i];
      any += a[i] | b[i];
    }
    return both / Math.max(1, any);
  };
  if (whole && fine && alike(scaled.data, fine.data) < 0.85) {
    // The tap may have landed inside a cup or on a lid. The middle of the item is a better place to ask
    const [hx, hy] = heart(rough);
    const part = outlineTap(m, (hx - region.x) / region.w, (hy - region.y) / region.h, null);
    if (part && alike(scaled.data, part.data) > alike(scaled.data, fine.data)) fine = part;
  }
  if (fine) {
    // The close-up may sharpen the outline you approved, never grow past it
    const room = spreadMask(scaled.data, m.width, m.height, Math.round(Math.max(m.width, m.height) * 0.022));
    for (let i = 0; i < room.length; i++) if (!room[i]) fine.data[i] = 0;
    let both = 0;
    let any = 0;
    for (let i = 0; i < scaled.data.length; i++) {
      if (scaled.data[i] && fine.data[i]) both++;
      if (scaled.data[i] || fine.data[i]) any++;
    }
    // The close-up outline is sharper, unless it found something else entirely
    const fineN = fine.data.reduce((s, v) => s + v, 0);
    // ...or, from up close, it can tell the tapped item from a neighbour it was lumped together with
    const within = both / Math.max(1, fineN) > 0.85 && fineN > roughN * 0.04 && fineN > 400;
    if (!whole && again && within && both / any <= 0.55) {
      // Start over with just that item filling the view, so it gets the AI's full attention
      const own: FocusMask = { width: 800, height: Math.round((800 * picture.height) / picture.width), data: new Uint8Array(0), table: null };
      own.data = new Uint8Array(own.width * own.height);
      for (let y = 0; y < own.height; y++)
        for (let x = 0; x < own.width; x++) {
          const X = Math.round(((x / (own.width - 1) - region.x) / region.w) * (m.width - 1));
          const Y = Math.round(((y / (own.height - 1) - region.y) / region.h) * (m.height - 1));
          if (X >= 0 && Y >= 0 && X < m.width && Y < m.height && fine.data[Y * m.width + X]) own.data[y * own.width + x] = 1;
        }
      return closeUp(picture, own, taps, sharpest, false);
    }
    if (roughN > 0 && (whole ? both / any > 0.85 : both / any > 0.55 || within)) mask = fine;
    else mask.table = fine.table;
  }
  return { m, mask, region };
}

/** How much of the world a crop spans and where it sits. The shorter side is the one phones and crops leave alone. */
function lensOf(picture: HTMLCanvasElement, region: Region): { tanLong: number; centre: [number, number]; loose: [number, number] } {
  const short = Math.min(picture.width, picture.height);
  const long = Math.max(picture.width, picture.height);
  const unit = PHOTO_TAN / ((short * 4) / 3);
  // Phones take 4:3 pictures. A squarer one was cropped, and nobody knows where its middle used to be
  const off = long < short * 1.31 ? (((short * 4) / 3 - long) / 2) * unit * 0.6 : 0;
  return {
    loose: picture.width < picture.height ? [0, off] : [off, off > 0 && long < short * 1.05 ? off : 0],
    tanLong: unit * Math.max(region.w * picture.width, region.h * picture.height),
    centre: [((region.x + region.w / 2) * 2 - 1) * unit * picture.width, (1 - (region.y + region.h / 2) * 2) * unit * picture.height],
  };
}

/** Picture + rough outline -> finished 3D object. */
export async function makeObject(
  picture: HTMLCanvasElement,
  rough: FocusMask,
  taps: [number, number][],
  title: string,
  size?: RealSize | null
): Promise<StudioScene | null> {
  const close = await closeUp(picture, rough, taps);
  if (!close) return null;
  const { m, mask, region } = close;
  const cropW = region.w * picture.width;
  const cropH = region.h * picture.height;
  let geometry = await buildPhotoObjectInBackground({
    width: m.width,
    height: m.height,
    nearness: m.nearness,
    farValue: 0,
    rgb: m.rgb,
    mask,
    ...lensOf(picture, region),
    table: mask.table,
    detail: m.detail,
  });
  if (!geometry) return null;

  // One photo says little about depth, so a known size may change it a lot
  if (size) geometry = giveRealSize(geometry, size, 2).object;

  const hd = document.createElement('canvas');
  const SKIN = geometry.skin ? 1536 : 0;
  const GAP = geometry.skin ? 8 : 0;
  const k = Math.min(1, (4096 - SKIN - GAP) / cropW, 4096 / cropH);
  const photoW = Math.max(32, Math.round(cropW * k));
  hd.width = photoW + GAP + SKIN;
  hd.height = Math.max(32, Math.round(cropH * k));
  const ink = hd.getContext('2d', { willReadFrequently: SKIN > 0 })!;
  ink.drawImage(picture, region.x * picture.width, region.y * picture.height, cropW, cropH, 0, 0, photoW, hd.height);
  if (geometry.skin) {
    const painted = paintSkin(geometry.skin, ink.getImageData(0, 0, photoW, hd.height), SKIN, hd.height);
    ink.putImageData(new ImageData(painted, SKIN, hd.height), photoW + GAP, 0);
    geometry = placeSkin(geometry, photoW, GAP, SKIN);
  }
  const blob = await new Promise<Blob | null>((r) => hd.toBlob(r, 'image/jpeg', 0.94));
  const drawn: [number, number] = [hd.width, hd.height];
  hd.width = 0;
  const frame: DepthFrame = {
    width: m.width,
    height: m.height,
    rgb: m.rgb,
    rawDepth: new Float32Array(m.width * m.height).fill(0.5),
    timestamp: 0,
    source: 'ai',
    focusMask: mask,
    photoObject: geometry,
    hdTextureUrl: blob ? URL.createObjectURL(blob) : undefined,
    hdWidth: drawn[0],
    hdHeight: drawn[1],
  };
  return {
    id: `object-${Date.now()}`,
    title,
    kind: 'photo',
    aspectRatio: m.width / m.height,
    frames: [frame],
    fps: 1,
    duration: 0,
  };
}

export interface SidePhoto {
  file: File;
  outline: FocusMask;
  taps: [number, number][];
  /** Degrees to the right of the front */
  turn: number;
}

/** One photo could not be used. Says which, so the screen can go there */
export class SidePhotoProblem extends Error {
  constructor(readonly turn: number, message: string) {
    super(message);
  }
}

export interface SidesProgress {
  text: string;
  /** How far along this step starts and ends, 0..1 */
  from: number;
  to: number;
  /** Roughly how long this step takes */
  seconds: number;
}

/** Share of the building time each step takes, and seconds per photo, measured on a slow processor */
const STEPS: [share: number, seconds: number][] = [[0.12, 3], [0.78, 20], [0.04, 1], [0.06, 2]];
const LOOKING = 0.15;

const SIDE_PHOTO = 3200;

/** A first outline without a tap: the item is whatever stands out in the middle of the photo */
export function outlineMiddle(m: Measured): { mask: FocusMask; tap: [number, number] } | null {
  let best: { mask: FocusMask; tap: [number, number]; worth: number } | null = null;
  for (const tap of [[0.5, 0.5], [0.5, 0.42], [0.5, 0.6], [0.42, 0.5], [0.58, 0.5]] as [number, number][]) {
    const mask = outlineTap(m, tap[0], tap[1], null);
    if (!mask) continue;
    let area = 0;
    let rim = 0;
    for (let i = 0; i < mask.data.length; i++) {
      if (!mask.data[i]) continue;
      area++;
      const x = i % mask.width;
      const y = (i / mask.width) | 0;
      if (x < 3 || y < 3 || x > mask.width - 4 || y > mask.height - 4) rim++;
    }
    const share = area / mask.data.length;
    if (share < 0.004 || share > 0.75) continue;
    const worth = share - rim / Math.sqrt(area);
    if (!best || worth > best.worth) best = { mask, tap, worth };
  }
  return best;
}

/** Opens one side's photo at a size a phone's memory can take */
export const sidePicture = (file: File) => pictureFrom(file, SIDE_PHOTO);

/** Four photos from all sides, plus any corner photos -> one object with real sides all round. */
export async function makeFromSides(
  given: SidePhoto[],
  title: string,
  onStage: (step: SidesProgress) => void,
  size?: RealSize | null,
  signal?: AbortSignal
): Promise<{ scene: StudioScene; misfit: number; turned: boolean; sizeFits?: boolean; photos: number; leftOut: string[]; lighter?: string } | null> {
  const photos = inWalkingOrder(given);
  const views: SideView[] = [];
  let frames: DepthFrame[] = [];
  const leftOut: string[] = [];
  const letGo = (some: DepthFrame[]) => {
    for (const f of some) if (f.hdTextureUrl) URL.revokeObjectURL(f.hdTextureUrl);
  };
  // More photos share the same room: each one then covers less of the item, so it needs less of it too
  const sharpest = Math.round(2400 * Math.sqrt(Math.min(1, MAIN / photos.length)));
  try {
    for (let i = 0; i < photos.length; i++) {
      const { file, outline, taps, turn } = photos[i];
      onStage({
        text: `Looking closely at photo ${i + 1} of ${photos.length}`,
        from: (LOOKING * i) / photos.length,
        to: (LOOKING * (i + 1)) / photos.length,
        seconds: 4,
      });
      let picture: HTMLCanvasElement | null = null;
      try {
        picture = await sidePicture(file);
        const close = await closeUp(picture, outline, taps, 1400, false, true);
        if (signal?.aborted) throw new Error('Stopped');
        if (!close) throw new Error('nothing found');
        const { m, mask, region } = close;
        const cropW = region.w * picture.width;
        const cropH = region.h * picture.height;
        const k = Math.min(1, sharpest / Math.max(cropW, cropH));
        const hd = document.createElement('canvas');
        hd.width = Math.max(32, Math.round(cropW * k));
        hd.height = Math.max(32, Math.round(cropH * k));
        hd.getContext('2d')!.drawImage(picture, region.x * picture.width, region.y * picture.height, cropW, cropH, 0, 0, hd.width, hd.height);
        const blob = await new Promise<Blob | null>((r) => hd.toBlob(r, 'image/jpeg', 0.93));
        views.push({
          width: m.width,
          height: m.height,
          nearness: m.nearness,
          rgb: m.rgb,
          mask: { ...mask, table: null },
          table: mask.table,
          detail: m.detail,
          turn,
          ...lensOf(picture, region),
        });
        frames.push({
          width: m.width,
          height: m.height,
          rgb: m.rgb,
          rawDepth: new Float32Array(m.width * m.height).fill(0.5),
          timestamp: i,
          source: 'ai',
          focusMask: mask,
          hdTextureUrl: blob ? URL.createObjectURL(blob) : undefined,
          hdWidth: hd.width,
          hdHeight: hd.height,
        });
        hd.width = 0;
      } catch (err) {
        if (signal?.aborted) throw err;
        console.warn(`The ${spotName(turn)} photo could not be used:`, err);
        // A corner is a bonus: carry on without it
        if (turn % 90 === 0) throw new SidePhotoProblem(turn, `Couldn't read the ${spotName(turn)} photo. Try taking that one again.`);
        leftOut.push(spotName(turn));
      } finally {
        if (picture) picture.width = 0;
      }
    }
    // The AI is done. Its memory is better spent on the shape
    releaseAi();
    let at = LOOKING;
    let step = 0;
    const made = await buildSidesInBackground(
      views,
      (text) => {
        // It started over, or is about to
        if (text.startsWith('Working out')) {
          at = LOOKING;
          step = 0;
        } else if (/again|Once more/.test(text)) {
          onStage({ text, from: LOOKING, to: LOOKING, seconds: 1 });
          return;
        }
        const [share, seconds] = STEPS[step++] ?? [0.3 * (1 - at), 5];
        const to = Math.min(0.98, at + share * (1 - LOOKING));
        onStage({ text, from: at, to, seconds: seconds * views.length });
        at = to;
      },
      size ?? undefined,
      signal
    );
    if (!made) {
      letGo(frames);
      return null;
    }
    letGo(frames.filter((_, i) => !made.used.includes(i)));
    views.forEach((v, i) => !made.used.includes(i) && leftOut.push(spotName(v.turn)));
    frames = made.used.map((i) => frames[i]);
    frames[0].photoObject = made.geometry;
    return {
      scene: { id: `sides-${Date.now()}`, title, kind: 'photo', aspectRatio: frames[0].width / frames[0].height, frames, fps: 1, duration: 0 },
      misfit: made.misfit,
      turned: made.turned,
      sizeFits: made.sizeFits,
      photos: frames.length,
      lighter: made.lighter,
      leftOut,
    };
  } catch (err) {
    letGo(frames);
    throw err;
  }
}

export async function pictureFrom(source: File | string, longest = 4096): Promise<HTMLCanvasElement> {
  const url = typeof source === 'string' ? source : URL.createObjectURL(source);
  const img = new Image();
  try {
    if (/^https?:/.test(url)) img.crossOrigin = 'anonymous';
    await new Promise<void>((ok, bad) => {
      img.onload = () => ok();
      img.onerror = () => bad(new Error('This picture could not be opened.'));
      img.src = url;
    });
    const k = Math.min(1, longest / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.round(img.naturalWidth * k);
    c.height = Math.round(img.naturalHeight * k);
    c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height);
    return c;
  } finally {
    // Lets go of the full-size picture right away: a 48-megapixel photo takes up close to 200 MB
    img.onload = img.onerror = null;
    img.removeAttribute('src');
    if (typeof source !== 'string') URL.revokeObjectURL(url);
  }
}

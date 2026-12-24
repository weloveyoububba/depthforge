import * as THREE from 'three';
import type { HandPicture } from './handScan';
import { HandWatch, VIEW_LONG, type Grey, type Look } from './handWatch';
import type { Pixels } from './scanFlow';

/**
 * Keeps the pictures of an item being turned in front of the phone.
 *
 * Following the item needs many pictures but not large ones: it can turn 10 degrees between two of them, so a
 * missing picture hurts more than a small one. The colours come from a few dozen, which should be as large as
 * possible. So most are kept at half size, and every few at full size. All stay packed as JPEG until needed.
 */

/** Pictures a second */
export const RATE = 15;
/** One in this many is kept at full size */
const FULL_EVERY = 5;
/** What a phone can hold next to the AI and the 3D builder. About a minute and a half */
const MOST_BYTES = 170_000_000;
/** More than this many still being packed means the phone can't keep up; then a picture is let go */
const MOST_WAITING = 4;
/** Side of the piece around the item that is checked for blur, in half-size pixels */
const PIECE = 256;

export interface HandShot {
  time: number;
  quat: THREE.Quaternion | null;
  sharp: number;
  speed: number;
  width: number;
  height: number;
  blob: Blob | null;
}

const canvasOf = (w: number, h: number): HTMLCanvasElement => {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
};

/** Safari frees a canvas only some time after it is dropped; an empty one is free at once */
const drop = (c: HTMLCanvasElement | null): void => {
  if (c) c.width = c.height = 0;
};

/** Packed pictures that can be opened when they are needed */
export function withLoad(list: Omit<HandPicture, 'load'>[]): HandPicture[] {
  // One for each of the two sizes: a canvas that changes its size all the time leaves its old memory behind on an iPhone
  const pens = new Map<number, CanvasRenderingContext2D>();
  const penFor = (w: number, h: number) => {
    let pen = pens.get(w);
    if (!pen || pen.canvas.height !== h) pens.set(w, (pen = canvasOf(w, h).getContext('2d', { willReadFrequently: true })!));
    return pen;
  };
  // One at a time: two full pictures at once would be a waste of memory
  let turn: Promise<unknown> = Promise.resolve();
  const open = async (s: Omit<HandPicture, 'load'>): Promise<Pixels> => {
    const url = URL.createObjectURL(s.blob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const pen = penFor(s.width, s.height);
      pen.drawImage(img, 0, 0, s.width, s.height);
      return { data: pen.getImageData(0, 0, s.width, s.height).data, width: s.width, height: s.height };
    } finally {
      URL.revokeObjectURL(url);
    }
  };
  return list.map((s) => ({
    ...s,
    load: () => {
      const mine = turn.then(() => open(s));
      turn = mine.catch(() => {});
      return mine;
    },
  }));
}

export class HandRecorder {
  shots: HandShot[] = [];
  bytes = 0;
  /** Pictures let go because the phone was still busy with earlier ones */
  missed = 0;
  readonly watch = new HandWatch();
  private waiting: Promise<void>[] = [];
  private busy = 0;
  private canvases: { full: HTMLCanvasElement; half: HTMLCanvasElement; view: HTMLCanvasElement; piece: HTMLCanvasElement } | null = null;

  /** 0 to 1: how much of what the phone can hold is used */
  get filled(): number {
    return this.bytes / MOST_BYTES;
  }

  /** Takes the picture the camera shows right now. Null when there is none, or the phone is still busy. */
  take(video: HTMLVideoElement, time: number, quat: THREE.Quaternion | null): Look | null {
    const w = video.videoWidth & ~1;
    const h = video.videoHeight & ~1;
    if (video.readyState < 2 || !w || !h) return null;
    if (this.busy >= MOST_WAITING) {
      this.missed++;
      return null;
    }
    const first = this.shots.find((s) => s.width === w || s.width === w >> 1);
    if (this.shots.length && !first) return null; // The camera changed size, as when the phone is tipped over
    const c = this.prepare(w, h);
    const large = this.shots.length % FULL_EVERY === 0;
    // Everything about a picture comes from one drawing of the camera, as a second one may already be the next picture
    if (large) c.full.getContext('2d')!.drawImage(video, 0, 0, w, h);
    c.half.getContext('2d')!.drawImage(large ? c.full : video, 0, 0, c.half.width, c.half.height);
    const look = this.inspect(c, time);
    const from = large ? c.full : c.half;
    const shot: HandShot = { time, quat, sharp: look.sharp, speed: look.speed, width: from.width, height: from.height, blob: null };
    this.shots.push(shot);
    this.busy++;
    this.waiting.push(
      new Promise<void>((done) =>
        from.toBlob(
          (b) => {
            this.busy--;
            if (b) {
              shot.blob = b;
              this.bytes += b.size;
            }
            done();
          },
          'image/jpeg',
          large ? 0.88 : 0.82
        )
      )
    );
    return look;
  }

  /** Looks without keeping anything, for advice before the recording begins */
  peek(video: HTMLVideoElement, time: number): Look | null {
    const w = video.videoWidth & ~1;
    const h = video.videoHeight & ~1;
    if (video.readyState < 2 || !w || !h) return null;
    const c = this.prepare(w, h);
    c.half.getContext('2d')!.drawImage(video, 0, 0, c.half.width, c.half.height);
    return this.inspect(c, time);
  }

  private prepare(w: number, h: number) {
    if (this.canvases && this.canvases.full.width === w && this.canvases.full.height === h) return this.canvases;
    this.release();
    const k = VIEW_LONG / Math.max(w, h);
    // Whole squares only, see HandWatch
    const fit = (v: number) => Math.max(24, Math.round((v * k) / 6) * 6);
    const size = Math.min(PIECE, w >> 1, h >> 1);
    this.canvases = { full: canvasOf(w, h), half: canvasOf(w >> 1, h >> 1), view: canvasOf(fit(w), fit(h)), piece: canvasOf(size, size) };
    // Exactly half needs no help, but far smaller would flicker without it
    this.canvases.view.getContext('2d')!.imageSmoothingQuality = 'high';
    return this.canvases;
  }

  private inspect(c: NonNullable<HandRecorder['canvases']>, time: number): Look {
    const { half, view, piece } = c;
    const grey = (from: HTMLCanvasElement): Grey => {
      const px = from.getContext('2d')!.getImageData(0, 0, from.width, from.height).data;
      const data = new Uint8Array(from.width * from.height);
      for (let i = 0, j = 0; i < data.length; i++, j += 4) data[i] = 0.3 * px[j] + 0.59 * px[j + 1] + 0.11 * px[j + 2];
      return { data, width: from.width, height: from.height };
    };
    view.getContext('2d')!.drawImage(half, 0, 0, view.width, view.height);
    const n = piece.width;
    const x = Math.max(0, Math.min(half.width - n, Math.round(this.watch.spot.x * half.width - n / 2)));
    const y = Math.max(0, Math.min(half.height - n, Math.round(this.watch.spot.y * half.height - n / 2)));
    piece.getContext('2d')!.drawImage(half, x, y, n, n, 0, 0, n, n);
    const at = { x: (x + n / 2) / half.width, y: (y + n / 2) / half.height };
    return this.watch.look(grey(view), grey(piece), at, n / half.width, n / half.height, time);
  }

  /** Waits for the last pictures to be packed, then hands over everything that made it */
  async pictures(): Promise<HandPicture[]> {
    await Promise.all(this.waiting);
    this.waiting = [];
    this.release();
    return withLoad(this.shots.filter((s) => s.blob).map((s) => ({ ...s, blob: s.blob! })));
  }

  private release(): void {
    if (this.canvases) Object.values(this.canvases).forEach(drop);
    this.canvases = null;
  }

  /** Forgets everything, for a fresh start or on leaving */
  clear(): void {
    this.shots = [];
    this.bytes = 0;
    this.missed = 0;
    this.waiting = [];
    this.release();
  }
}

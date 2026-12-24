import type { HandPicture } from './handScan';
import type { Tap } from './itemOutline';
import { journal } from './journal';

/**
 * A recording of an item turned in the hand, as one file for testing: "DFHAND01", the length of a JSON header, the
 * header, then the pictures (JPEG) one after another. The app never sends it anywhere; the person decides where it goes.
 */
const MAGIC = 'DFHAND01';
/** Chat uploads stop at around 30 MB */
const MOST_BYTES = 28_000_000;

/** A smaller copy, still good enough to follow the item in */
async function smaller(p: HandPicture, canvas: HTMLCanvasElement): Promise<HandPicture> {
  const k = Math.min(1, 960 / Math.max(p.width, p.height));
  const width = Math.round(p.width * k);
  const height = Math.round(p.height * k);
  const b = await createImageBitmap(p.blob);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const pen = canvas.getContext('2d')!;
  pen.imageSmoothingQuality = 'high';
  pen.drawImage(b, 0, 0, width, height);
  b.close();
  const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, 'image/jpeg', 0.62));
  return blob && blob.size < p.blob.size ? { ...p, width, height, blob } : p;
}

/** `stopped`: the step an earlier try at building it stopped at. `over`: whether the file is still wanted */
export async function packHand(pictures: HandPicture[], taps: Tap[], app: string, stopped?: number, over: () => boolean = () => false): Promise<Blob> {
  let list = pictures;
  const size = () => list.reduce((s, p) => s + p.blob.size, 0);
  // Too much to send: a gap between two pictures would hurt more than smaller ones do
  // Some large ones stay for their colours, if there is room
  const large = Math.max(...pictures.map((p) => p.width));
  const canvas = document.createElement('canvas');
  for (const spare of [3, 0]) {
    if (size() <= MOST_BYTES) break;
    const out: HandPicture[] = [];
    let turn = 0;
    for (const p of list) {
      if (over()) throw new Error('not needed any more');
      out.push(spare && p.width === large && turn++ % spare === 0 ? p : await smaller(p, canvas));
    }
    list = out;
  }
  canvas.width = 0;
  // Still too much: some go, evenly spread, but never the tapped first one
  const share = MOST_BYTES / Math.max(1, size());
  if (share < 1) list = list.filter((_, i) => i === 0 || Math.floor(i * share) !== Math.floor((i - 1) * share));
  const head = new TextEncoder().encode(
    JSON.stringify({
      app,
      made: new Date().toISOString(),
      agent: navigator.userAgent,
      taps,
      stopped,
      journal: journal(),
      pictures: list.map((p) => ({ time: p.time, width: p.width, height: p.height, sharp: p.sharp, speed: p.speed, bytes: p.blob.size, quat: p.quat && [p.quat.x, p.quat.y, p.quat.z, p.quat.w] })),
    })
  );
  const length = new Uint8Array(4);
  new DataView(length.buffer).setUint32(0, head.length, true);
  return new Blob([new TextEncoder().encode(MAGIC), length, head, ...list.map((p) => p.blob)], { type: 'application/octet-stream' });
}

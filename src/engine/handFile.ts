import type { HandPicture } from './handScan';
import type { Tap } from './itemOutline';

/**
 * A recording of an item turned in the hand, as one file for testing: "DFHAND01", the length of a JSON header, the
 * header, then the pictures (JPEG) one after another. The app never sends it anywhere; the person decides where it goes.
 */
const MAGIC = 'DFHAND01';
/** Chat uploads stop at around 30 MB */
const MOST_BYTES = 24_000_000;

/** `stopped`: the step an earlier try at building it stopped at */
export function packHand(pictures: HandPicture[], taps: Tap[], app: string, stopped?: number): Blob {
  let list = pictures;
  let bytes = list.reduce((s, p) => s + p.blob.size, 0);
  // Too much to send: every other one goes, starting with the full-size ones, but never the tapped first picture
  for (const large of [true, false, false]) {
    if (bytes <= MOST_BYTES) break;
    const size = Math.max(...list.map((p) => p.width));
    let turn = 0;
    list = list.filter((p, i) => i === 0 || (large && p.width < size) || turn++ % 2 === 1);
    bytes = list.reduce((s, p) => s + p.blob.size, 0);
  }
  const head = new TextEncoder().encode(
    JSON.stringify({
      app,
      made: new Date().toISOString(),
      agent: navigator.userAgent,
      taps,
      stopped,
      pictures: list.map((p) => ({ time: p.time, width: p.width, height: p.height, sharp: p.sharp, bytes: p.blob.size, quat: p.quat && [p.quat.x, p.quat.y, p.quat.z, p.quat.w] })),
    })
  );
  const size = new Uint8Array(4);
  new DataView(size.buffer).setUint32(0, head.length, true);
  return new Blob([new TextEncoder().encode(MAGIC), size, head, ...list.map((p) => p.blob)], { type: 'application/octet-stream' });
}

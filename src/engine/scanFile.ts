/**
 * One file holding exactly what a live scan captured, so a scan that went wrong on a phone can be
 * replayed elsewhere. It is only ever handed to the person who made the scan; nothing here sends it.
 *
 * Layout: 6 bytes "DFSCAN", version (uint16), header length (uint32), header (JSON, UTF-8), then the
 * pieces the header points at, back to back. All numbers little-endian; offsets count from the first
 * byte after the header.
 *
 * The brightness pictures are stored as well, without loss, although they were made from the pictures.
 * They were taken from the camera frame itself, before JPEG, by the phone's own way of shrinking.
 * Making them again from the JPEG gives different values, and tracking runs on nothing but these.
 */

const MAGIC = 'DFSCAN';
const VERSION = 1;
const LEAD = MAGIC.length + 2 + 4;
/** Chat uploads stop at around 30 MB; this leaves room to spare */
const MOST_BYTES = 24_000_000;

/** Where a piece sits: offset and length in bytes */
type Span = [number, number];

export interface ScanFileInfo {
  /** App version, e.g. "v27" */
  app: string;
  depthScale: number;
  /** Long-side field of view the scanner assumed, in degrees */
  fovLongDeg: number;
  /** The item tapped in Focus mode, from 0 to 1 across the first view */
  tapped: { x: number; y: number } | null;
  /** Whether the AI ran on the graphics chip: the scan flow uses more views then */
  fast: boolean;
}

export interface ScanFileHeader extends ScanFileInfo {
  /** When the file was made */
  made: string;
  device: { agent: string; screen: [number, number]; pixelRatio: number };
  /** Size the pictures were captured at, and size they are stored at */
  captured: [number, number];
  stored: [number, number];
  /** True when the pictures are the captured JPEGs byte for byte, false when made smaller to fit */
  untouched: boolean;
  /** Size of the brightness pictures */
  gray: [number, number];
  /** Pictures the scanner itself would skip too (no picture or no brightness) */
  leftOut: number;
  pictures: {
    time: number;
    /** Motion sensor, x y z w, or null without a reading */
    quat: [number, number, number, number] | null;
    jpeg: Span;
    /** Null on a browser that can't compress; the replay then makes them from the pictures */
    gray: Span | null;
  }[];
}

export interface PictureToSave {
  url: string | undefined;
  time: number;
  quat: { x: number; y: number; z: number; w: number } | null;
  gray: { gray: Uint8Array; w: number; h: number } | undefined;
}

export interface OpenedScan {
  header: ScanFileHeader;
  pictures: { time: number; quat: [number, number, number, number] | null; jpeg: Uint8Array; gray: Uint8Array | null }[];
}

/** Each pixel as the difference from what its neighbours suggest (PNG's Paeth rule), which packs far tighter */
function guess(left: number, up: number, corner: number): number {
  const p = left + up - corner;
  const a = Math.abs(p - left);
  const b = Math.abs(p - up);
  const c = Math.abs(p - corner);
  return a <= b && a <= c ? left : b <= c ? up : corner;
}

function toDifferences(g: Uint8Array, w: number, h: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(w * h);
  for (let y = 0, i = 0; y < h; y++)
    for (let x = 0; x < w; x++, i++)
      out[i] = g[i] - guess(x ? g[i - 1] : 0, y ? g[i - w] : 0, x && y ? g[i - w - 1] : 0);
  return out;
}

function fromDifferences(d: Uint8Array, w: number, h: number): Uint8Array {
  const g = new Uint8Array(w * h);
  for (let y = 0, i = 0; y < h; y++)
    for (let x = 0; x < w; x++, i++)
      g[i] = d[i] + guess(x ? g[i - 1] : 0, y ? g[i - w] : 0, x && y ? g[i - w - 1] : 0);
  return g;
}

const through = (data: Uint8Array<ArrayBuffer>, how: CompressionStream | DecompressionStream) =>
  new Response(new Blob([data]).stream().pipeThrough(how));

const toJpeg = (c: HTMLCanvasElement, quality: number) =>
  new Promise<Blob>((ok, no) => c.toBlob((b) => (b ? ok(b) : no(new Error('The phone could not save a picture'))), 'image/jpeg', quality));

/** From barely touched to small: long side (0 = as captured) and JPEG quality */
const STEPS: [number, number][] = [
  [0, 0.8],
  [0, 0.7],
  [0, 0.6],
  [1600, 0.7],
  [1280, 0.7],
  [1280, 0.55],
  [1120, 0.6],
  [960, 0.6],
];

/**
 * Packs a scan. Works through one picture at a time and keeps only finished pieces, as Blobs, so the
 * phone never holds more than one unpacked picture. Null when stopped or when there is nothing to save.
 */
export async function packScan(
  all: PictureToSave[],
  info: ScanFileInfo,
  onProgress: (share: number) => void,
  stopped: () => boolean
): Promise<Blob | null> {
  // The same pictures the scan flow would use
  const first = all[0]?.gray;
  if (!first) return null;
  const { w, h } = first;
  const pics = all.filter((p) => p.url && p.gray && p.gray.w === w && p.gray.h === h);

  const grays: (Blob | null)[] = [];
  for (const p of pics) {
    grays.push(
      typeof CompressionStream === 'undefined'
        ? null
        : await through(toDifferences(p.gray!.gray, w, h), new CompressionStream('deflate')).blob()
    );
    if (stopped()) return null;
    onProgress((0.15 * grays.length) / pics.length);
  }
  // 200 bytes a picture is more than the header takes
  const room = MOST_BYTES - 4000 - pics.length * 200 - grays.reduce((s, g) => s + (g?.size ?? 0), 0);

  // As captured if that fits
  const originals: Blob[] = [];
  let size = 0;
  for (const p of pics) {
    const b = await (await fetch(p.url!)).blob();
    if (stopped()) return null;
    size += b.size;
    if (size > room) break;
    originals.push(b);
  }
  const untouched = size <= room;
  if (!untouched) originals.length = 0;

  const canvas = document.createElement('canvas');
  const pen = canvas.getContext('2d');
  if (!pen) return null;
  const captured: [number, number] = [0, 0];
  /** Draws a picture with the given long side, 0 for its own size */
  const draw = async (p: PictureToSave, long: number) => {
    const img = new Image();
    img.src = p.url!;
    await img.decode();
    captured[0] = img.naturalWidth;
    captured[1] = img.naturalHeight;
    const k = long ? Math.min(1, long / Math.max(...captured)) : 1;
    // Assigning a size also wipes and reallocates the canvas, so only when it differs
    const cw = Math.round((captured[0] * k) / 2) * 2;
    const ch = Math.round((captured[1] * k) / 2) * 2;
    if (canvas.width !== cw) canvas.width = cw;
    if (canvas.height !== ch) canvas.height = ch;
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(img, 0, 0, cw, ch);
  };

  let jpegs = originals;
  if (untouched) await draw(pics[0], 0);
  else {
    // Try a few pictures to find the least loss that fits. One size for all, as the scan flow expects.
    const share = room / pics.length;
    const tries = [0.1, 0.4, 0.65, 0.9].map((t) => pics[Math.floor(t * pics.length)]);
    let [long, quality] = STEPS[STEPS.length - 1];
    for (const [l, q] of STEPS) {
      let sum = 0;
      for (const p of tries) {
        await draw(p, l);
        sum += (await toJpeg(canvas, q)).size;
        if (stopped()) return null;
      }
      if (sum / tries.length < share * 0.93) {
        [long, quality] = [l, q];
        break;
      }
    }
    jpegs = [];
    let left = room;
    for (const [i, p] of pics.entries()) {
      await draw(p, long);
      // Busy pictures may borrow from plain ones, as long as every later one keeps most of its share
      const most = left - (pics.length - 1 - i) * share * 0.75;
      let b = await toJpeg(canvas, quality);
      for (let q = quality - 0.1; b.size > most && q > 0.15; q -= 0.1) b = await toJpeg(canvas, q);
      left -= b.size;
      jpegs.push(b);
      if (stopped()) return null;
      onProgress(0.2 + (0.8 * (i + 1)) / pics.length);
    }
  }
  const stored: [number, number] = [canvas.width, canvas.height];
  canvas.width = canvas.height = 0;

  const pieces: Blob[] = [];
  let at = 0;
  const add = (b: Blob): Span => {
    pieces.push(b);
    at += b.size;
    return [at - b.size, b.size];
  };
  const header: ScanFileHeader = {
    ...info,
    made: new Date().toISOString(),
    device: { agent: navigator.userAgent, screen: [screen.width, screen.height], pixelRatio: devicePixelRatio },
    captured,
    stored,
    untouched,
    gray: [w, h],
    leftOut: all.length - pics.length,
    pictures: pics.map((p, i) => {
      const g = grays[i];
      return {
        time: p.time,
        quat: p.quat ? [p.quat.x, p.quat.y, p.quat.z, p.quat.w] : null,
        jpeg: add(jpegs[i]),
        gray: g ? add(g) : null,
      };
    }),
  };
  const text = new TextEncoder().encode(JSON.stringify(header));
  const lead = new Uint8Array(LEAD);
  lead.set(new TextEncoder().encode(MAGIC));
  const view = new DataView(lead.buffer);
  view.setUint16(MAGIC.length, VERSION, true);
  view.setUint32(MAGIC.length + 2, text.length, true);
  onProgress(1);
  return new Blob([lead, text, ...pieces], { type: 'application/octet-stream' });
}

/** Opens a file made by packScan. Needs no browser, so the test tools can use it too. */
export async function openScan(file: Uint8Array): Promise<OpenedScan> {
  if (file.length < LEAD || new TextDecoder().decode(file.subarray(0, MAGIC.length)) !== MAGIC) throw new Error('Not a scan file');
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const version = view.getUint16(MAGIC.length, true);
  if (version !== VERSION) throw new Error(`Scan file version ${version}, but this reads version ${VERSION}`);
  const start = LEAD + view.getUint32(MAGIC.length + 2, true);
  if (start > file.length) throw new Error('The scan file is cut short');
  const header = JSON.parse(new TextDecoder().decode(file.subarray(LEAD, start))) as ScanFileHeader;
  const [w, h] = header.gray;
  const piece = ([from, size]: Span) => {
    // A half-finished upload should say so, not give a broken scan
    if (!(from >= 0 && size > 0 && start + from + size <= file.length)) throw new Error('The scan file is cut short');
    return file.slice(start + from, start + from + size);
  };
  const pictures: OpenedScan['pictures'] = [];
  for (const p of header.pictures) {
    let gray: Uint8Array | null = null;
    if (p.gray) {
      const d = new Uint8Array(await through(piece(p.gray), new DecompressionStream('deflate')).arrayBuffer());
      if (d.length !== w * h) throw new Error('A brightness picture has the wrong size');
      gray = fromDifferences(d, w, h);
    }
    pictures.push({ time: p.time, quat: p.quat, jpeg: piece(p.jpeg), gray });
  }
  return { header, pictures };
}

/**
 * The saved scan with what was built from it behind it. Readers of the scan stop before the extra part, so older tools
 * still open the file. The last 12 bytes say where it starts: "DFMODEL1" and its length.
 */
export function withResult(scan: Blob, note: Record<string, unknown>, model: { positions: Float32Array; indices: Uint32Array; colors: Float32Array } | null): Blob {
  const parts = model ? [model.positions, model.indices, model.colors] : [];
  const head = new TextEncoder().encode(JSON.stringify({ ...note, sizes: parts.map((p) => p.byteLength) }));
  const size = new Uint8Array(4);
  new DataView(size.buffer).setUint32(0, head.length, true);
  const total = 4 + head.length + parts.reduce((n, p) => n + p.byteLength, 0);
  const end = new Uint8Array(12);
  end.set(new TextEncoder().encode('DFMODEL1'));
  new DataView(end.buffer).setUint32(8, total, true);
  return new Blob([scan, size, head, ...parts.map((p) => p as Float32Array<ArrayBuffer>), end], { type: scan.type });
}

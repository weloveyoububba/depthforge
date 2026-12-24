import { jot } from './journal';
import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import type { Across, TurnInput } from './handSolve';
import type { HandTrack } from './handTrack';
import { boxOf, DETAIL_LONG, isOn, type Followed, type Outline, type Tap } from './itemOutline';
import { BASE_LOOK_DIST, cameraDistToNormDepth } from './sceneFusion';
import { aim, asFrame, cutOut, shrink, toGray, type CloseUp, type Pixels, type ScanTools } from './scanFlow';
import { tell } from './log';
import { NOTHING, type MeasureRequest, type MeasureView } from './scanMeasure';
import { shadowOf, type Shadow } from './solidItem';
import type { AlignInput, Aligned } from './outlineAlign';
import type { Spot } from './spotTrack';

type V3 = [number, number, number];

/**
 * Builds an item that was picked up and turned in front of the phone, from all the pictures taken meanwhile.
 *
 * Seen from the item, that is the phone travelling round it. So once it is known how the item was turned in every
 * picture this is an ordinary scan of a thing seen from all sides, with two differences: everything that is not the item
 * moved differently and must be left out, and the hand hides parts of it, now here, now there.
 */

export interface HandPicture {
  /** Seconds since the recording began. A pause shows as a gap */
  time: number;
  /** The picture itself, full size or half size */
  load: () => Promise<Pixels>;
  /** The same, still packed */
  blob: Blob;
  width: number;
  height: number;
  /** How the phone itself was turned just then, from its motion sensor. Null without one */
  quat: THREE.Quaternion | null;
  /** Fine detail around the item: higher is crisper, comparable within one recording only */
  sharp: number;
  /** How fast the item moved just then, in picture widths a second. Not known in older recordings */
  speed?: number;
}

export interface Spotted {
  spots: Spot[];
  /** For looking again at two moments that may show the same side, until `done` is called */
  across?: Across;
  done?: () => void;
}

export interface HandCapture {
  pictures: HandPicture[];
  /** Where the item was tapped, from 0 to 1 across the first picture */
  taps: Tap[];
}

/** The same meaning as in ScanTools, and three that belong to this way of scanning */
export interface HandScanTools {
  ai: ScanTools['ai'];
  measure: ScanTools['measure'];
  keep: ScanTools['keep'];
  rest: () => void;
  /** Cuts the item out of these pictures */
  follow: (pictures: HandPicture[], taps: Tap[], onStep: (done: number, all: number) => void) => Promise<Followed | null>;
  /** Follows spots on the item through all pictures; none when that can't be done on this phone */
  spots: (pictures: HandPicture[], outlines: (Outline | null)[], onStep: (done: number, all: number) => void) => Promise<Spotted>;
  /** Works out how the item was turned */
  solve: (input: TurnInput, onStep: (label: string, share: number) => void, across?: Across) => Promise<HandTrack | null>;
  /** Puts the pictures exactly in place by their outlines. Null when that can't be done */
  align: (input: AlignInput, onStep: (share: number) => void) => Promise<Aligned | null>;
  onStep: (step: 1 | 2 | 3 | 4 | 5, label: string, share: number) => void;
  stopped: () => boolean;
  /** The depth AI runs on the graphics chip */
  fast: boolean;
  /** The AIs that cut the item out and follow it do too */
  fastHand: boolean;
}

export interface HandResult {
  frames: DepthFrame[];
  /** How many pictures were filmed, and in how many of them the item could be followed */
  filmed: number;
  followed: number;
}

/** The turning is followed through this many pictures at most. A longer recording is thinned out evenly */
const MOST_PICTURES = 480;
/** The same without a usable graphics chip, where 16 pictures take half a minute */
const SLOW_PICTURES = 240;
/** The item is cut out of this many at most, and about so many a second: between two of those it can't have changed much */
const MOST_CUT_OUT = 220;
const CUT_OUT_RATE = 7.5;
/** The same without a usable graphics chip, where every picture takes five seconds */
const SLOW_CUT_OUT = 70;
/** Field of view of a phone's main camera over the long side, to begin with; the solving corrects it */
const HAND_FOV = 69;

const middle = (a: number[], at = 0.5): number => (a.length ? a.slice().sort((p, q) => p - q)[Math.min(a.length - 1, Math.floor(a.length * at))] : 0);

const why = (reason: string): null => {
  jot(`gave up: ${reason}`);
  console.warn(`In-hand scan gave up: ${reason}`);
  return null;
};

/** Longer than this between two pictures is a pause, as between the tap and Start */
const PAUSE = 0.25;

/** The crispest picture of every moment, `most` moments in all and at most `rate` a second. The first one always */
export function pickPictures(all: HandPicture[], rate: number, most: number): HandPicture[] {
  if (!all.length) return [];
  // Pauses are left out of the count: a minute spent on the tapped picture must not thin out the filming
  const gaps = all.map((p, i) => (i ? Math.min(PAUSE, p.time - all[i - 1].time) : 0));
  const filmed = gaps.reduce((s, v) => s + v, 0);
  // When a long recording has to be thinned out, more stays where the item was flipped quickly and less where it hardly moved
  const thin = filmed * rate > most && all.length > most;
  const speeds = all.map((p) => 1 + 8 * Math.min(0.5, p.speed ?? 0));
  const usual = speeds.reduce((s, v) => s + v, 0) / speeds.length;
  let clock = 0;
  const at = gaps.map((v, i) => (clock += thin ? v * Math.max(0.5, Math.min(2.5, speeds[i] / usual)) : v));
  const worth = (q: HandPicture) => q.sharp * (Math.max(q.width, q.height) > DETAIL_LONG * 1.3 ? 1.15 : 1);
  const choose = (step: number): HandPicture[] => {
    const out: HandPicture[] = [all[0]];
    let slot = -1;
    all.forEach((p, i) => {
      if (!i) return;
      const now = Math.floor(at[i] / step + 1e-6);
      if (now !== slot) {
        slot = now;
        out.push(p);
      } else if (out.length > 1 && worth(p) > worth(out[out.length - 1])) out[out.length - 1] = p;
    });
    return out;
  };
  let step = Math.max(1 / rate, filmed / most);
  let best = choose(step);
  // Quick moments have fewer pictures than they could use, which leaves room for the others
  for (let k = 0; thin && k < 12; k++) {
    const more = choose((step *= 0.94));
    if (more.length > most) break;
    best = more;
  }
  return best;
}

export async function buildHandScan(capture: HandCapture, tools: HandScanTools, depthScale: number): Promise<HandResult | null> {
  // The camera gives a little under or over its rate, so nothing is thinned out just for that
  const moments = pickPictures(capture.pictures, 40, tools.fastHand ? MOST_PICTURES : SLOW_PICTURES);
  const pictures = pickPictures(moments, CUT_OUT_RATE, tools.fastHand ? MOST_CUT_OUT : SLOW_CUT_OUT);
  if (pictures.length < 12 || !capture.taps.length) return why('too few pictures');

  // --- 1. The item cut out of the hand and the room
  tools.onStep(1, 'Finding your item', 0);
  const found = await tools.follow(pictures, capture.taps, (done, all) => tools.onStep(1, `Cutting out your item, picture ${done} of ${all}`, done / all));
  if (tools.stopped()) return null;
  if (!found) return why('nothing found at the tap');
  if (found.outlines.filter(Boolean).length < 10) return why('the item was lost');

  // --- 2. Spots on it followed through every picture
  const outlines: (Outline | null)[] = moments.map((m) => {
    const i = pictures.indexOf(m);
    return i < 0 ? null : found.outlines[i];
  });
  tools.onStep(2, 'Following how it turns', 0);
  const { spots, across, done } = await tools.spots(moments, outlines, (done, all) => tools.onStep(2, 'Following how it turns', done / all));
  if (tools.stopped()) return null;

  // --- 3. How it was turned
  const k0 = DETAIL_LONG / Math.max(pictures[0].width, pictures[0].height);
  const DW = Math.round(pictures[0].width * k0);
  const DH = Math.round(pictures[0].height * k0);
  const detailed: TurnInput['detailed'] = [];
  const shown: number[] = [];
  pictures.forEach((p, i) => {
    if (!found.outlines[i] || !found.marks[i]?.n) return;
    detailed.push({ at: moments.indexOf(p), marks: found.marks[i]!, small: found.small[i]! });
    shown.push(i);
  });
  const track = await tools
    .solve(
      { count: moments.length, times: moments.map((m) => m.time), spots, detailed, width: DW, height: DH, f: Math.max(DW, DH) / 2 / Math.tan((HAND_FOV * Math.PI) / 360) },
      (label, share) => tools.onStep(3, label, share),
      across
    )
    .finally(done);
  if (tools.stopped()) return null;
  if (!track) return why('could not work out how it was turned');
  const shots: Shot[] = [];
  detailed.forEach(({ at }, n) => {
    const i = shown[n];
    if (track.placed[at]) shots.push({ picture: pictures[i], outline: found.outlines[i]!, crisp: found.crisp[i], ...poseOf(track, at), seen: track.seen[at] });
  });
  if (shots.length < 10) return why(`only ${shots.length} pictures could be placed`);
  const frames = await buildFrom(shots, track.f, DW, DH, tools, depthScale);
  const placed = track.placed.filter(Boolean).length;
  return frames && { frames, filmed: capture.pictures.length, followed: Math.round((placed / moments.length) * capture.pictures.length) };
}

interface Shot {
  picture: HandPicture;
  outline: Outline;
  crisp: number;
  /** The phone as seen from the item */
  at: THREE.Vector3;
  turn: THREE.Quaternion;
  /** x, y in detail pixels, 1 / distance, point; four numbers each */
  seen: Float32Array;
}

/** From "a point X is seen at R X + t, y down, looking along +z" to a camera with y up, looking along -z */
export function poseOf(track: HandTrack, i: number): { at: THREE.Vector3; turn: THREE.Quaternion } {
  const r = (a: number, b: number) => track.R[i * 9 + a * 3 + b];
  const t = [track.t[i * 3], track.t[i * 3 + 1], track.t[i * 3 + 2]];
  const m = new THREE.Matrix4().set(r(0, 0), -r(1, 0), -r(2, 0), 0, r(0, 1), -r(1, 1), -r(2, 1), 0, r(0, 2), -r(1, 2), -r(2, 2), 0, 0, 0, 0, 1);
  const at = new THREE.Vector3(...[0, 1, 2].map((k) => -(r(0, k) * t[0] + r(1, k) * t[1] + r(2, k) * t[2])));
  return { at, turn: new THREE.Quaternion().setFromRotationMatrix(m) };
}

/**
 * A close-up that just holds the item as this picture shows it. A long item seen at a slant, or half covered by the hand, takes
 * up far less of the picture than the ball round it would, and every pixel spent on the room is lost for the item.
 */
function closeUp(s: Shot, tanLong: number, centre: THREE.Vector3, radius: number): CloseUp {
  const ball = aim(s.at.toArray() as [number, number, number], s.turn, centre, radius);
  const b = boxOf(s.outline);
  if (!b) return ball;
  const half = Math.max(s.picture.width, s.picture.height) / 2;
  const [x0, x1, y0, y1] = [(b[0] - s.picture.width / 2) / half, (b[2] - s.picture.width / 2) / half, (s.picture.height / 2 - b[1]) / half, (s.picture.height / 2 - b[3]) / half].map((v) => v * tanLong);
  const rim = [x0, (x0 + x1) / 2, x1].flatMap((x) => [y0, (y0 + y1) / 2, y1].map((y) => new THREE.Vector3(x, y, -1).normalize()));
  const look = rim.reduce((sum, v) => sum.add(v), new THREE.Vector3()).normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, -1), look);
  const back = q.clone().invert();
  let tan = 0;
  for (const v of rim) {
    v.applyQuaternion(back);
    tan = Math.max(tan, Math.abs(v.x / v.z), Math.abs(v.y / v.z));
  }
  // A little of what lies around it shows where the item ends
  tan *= 1.12;
  return tan < ball.tan ? { position: ball.position, quat: s.turn.clone().multiply(q).normalize(), tan } : ball;
}

/** Cells along a side of what an outline proves */
const SHADOW = 160;

/** What this picture proves about where the item is not: wherever the room shows beside it */
function shadowIn(s: Shot, c: CloseUp, tanLong: number, near: Float32Array | null, size: number): Shadow {
  const m = SHADOW * 2;
  const on = new Uint8Array(m * m);
  const far = new Float32Array(m * m);
  const { width, height } = s.picture;
  const f = (Math.max(width, height) - 1) / 2 / tanLong;
  const R = new THREE.Matrix4().makeRotationFromQuaternion(s.turn.clone().invert().multiply(c.quat)).elements;
  for (let y = 0; y < m; y++)
    for (let x = 0; x < m; x++) {
      const a = (((x + 0.5) / m) * 2 - 1) * c.tan;
      const e = (1 - ((y + 0.5) / m) * 2) * c.tan;
      const Z = -(R[2] * a + R[6] * e - R[10]);
      const u = width / 2 + (f * (R[0] * a + R[4] * e - R[8])) / Z;
      const v = height / 2 - (f * (R[1] * a + R[5] * e - R[9])) / Z;
      const i = y * m + x;
      on[i] = u < 1 || v < 1 || u > width - 1 || v > height - 1 ? 2 : isOn(s.outline, u, v) ? 1 : 0;
      if (near) far[i] = near[Math.min(size - 1, Math.round(((y + 0.5) / m) * size - 0.5)) * size + Math.min(size - 1, Math.round(((x + 0.5) / m) * size - 0.5))];
    }
  // Without any room in sight it proves nothing, but it still belongs to the row
  const way = (near && shadowOf(on, far, m)) || new Int8Array(SHADOW * SHADOW).fill(127);
  const e = new THREE.Matrix4().makeRotationFromQuaternion(c.quat).elements;
  return { position: s.at.toArray() as [number, number, number], rot: Float64Array.of(e[0], e[1], e[2], e[4], e[5], e[6], e[8], e[9], e[10]), tan: c.tan, n: SHADOW, way, sure: s.outline.sure, time: s.picture.time };
}

async function buildFrom(shots: Shot[], f: number, W: number, H: number, tools: HandScanTools, depthScale: number): Promise<DepthFrame[] | null> {
  // --- Where the item is and how big: its outlines say it best, as plain parts have no solved points
  const cloud: THREE.Vector3[] = [];
  for (const s of shots) {
    const n = s.seen.length / 4;
    for (let q = 0; q < n; q += Math.max(1, Math.floor(n / 60))) {
      const z = 1 / s.seen[q * 4 + 2];
      cloud.push(new THREE.Vector3(((s.seen[q * 4] - W / 2) / f) * z, ((H / 2 - s.seen[q * 4 + 1]) / f) * z, -z).applyQuaternion(s.turn).add(s.at));
    }
  }
  if (cloud.length < 60) return why('too few solved points');
  let centre = new THREE.Vector3(...([0, 1, 2] as const).map((c) => middle(cloud.map((p) => p.getComponent(c)))));
  const whole = new Map<Shot, number>();
  const boxes: { s: Shot; x: number; y: number; r: number }[] = [];
  for (const s of shots) {
    const { x, y, side, data } = s.outline;
    const n = Math.sqrt(data.length);
    let x0 = n, x1 = -1, y0 = n, y1 = -1;
    for (let i = 0; i < data.length; i++) if (data[i] > 0) {
      x0 = Math.min(x0, i % n);
      x1 = Math.max(x1, i % n);
      y0 = Math.min(y0, (i / n) | 0);
      y1 = Math.max(y1, (i / n) | 0);
    }
    const k = Math.max(W, H) / Math.max(s.picture.width, s.picture.height);
    const px = (v: number, from: number) => (from + ((v + 0.5) / n) * side) * k;
    const b = [px(x0, x), px(y0, y), px(x1, x), px(y1, y)];
    const cut = b[0] < 4 || b[1] < 4 || b[2] > W - 4 || b[3] > H - 4;
    whole.set(s, cut ? 0.3 : 1);
    if (!cut && s.outline.sure > 0.7) boxes.push({ s, x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2, r: Math.hypot(b[2] - b[0], b[3] - b[1]) / 2 });
  }
  // The middle that lies in the middle of every outline
  if (boxes.length >= 4) {
    const A = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0);
    const b = new THREE.Vector3();
    for (const o of boxes) {
      const v = new THREE.Vector3((o.x - W / 2) / f, (H / 2 - o.y) / f, -1).normalize().applyQuaternion(o.s.turn).toArray();
      const q = o.s.at.toArray();
      for (let r = 0; r < 3; r++) {
        let g = 0;
        for (let c = 0; c < 3; c++) {
          const m = (r === c ? 1 : 0) - v[r] * v[c];
          A.elements[c * 3 + r] += m;
          g += m * q[c];
        }
        b.setComponent(r, b.getComponent(r) + g);
      }
    }
    if (Math.abs(A.determinant()) > 1e-6) centre = b.applyMatrix3(A.invert());
  }
  let radius = middle(boxes.map((o) => (o.r / f) * o.s.at.distanceTo(centre)), 0.85) * 1.12;
  if (!(radius > 0)) radius = middle(cloud.map((p) => p.distanceTo(centre)), 0.95) * 1.2;
  // The studio works at one viewing distance, so bring everything to that size
  const k = BASE_LOOK_DIST / middle(shots.map((s) => s.at.distanceTo(centre)));
  centre.multiplyScalar(k);
  radius *= k;
  for (const s of shots) s.at.multiplyScalar(k);

  // --- Which pictures to build from: from every side, the clearest ones
  const from = new Map(shots.map((s) => [s, s.at.clone().sub(centre).normalize()]));
  // A plain side never looks as crisp as one with print on it, so a picture is only compared with others of the same side
  const ref = new Map(shots.map((s) => {
    const near = shots.map((o) => ({ o, off: from.get(s)!.angleTo(from.get(o)!) })).sort((p, q) => p.off - q.off);
    return [s, middle(near.filter((v, i) => i < 9 || v.off < 0.35).map((v) => v.o.crisp), 0.6) || 1];
  }));
  const large = Math.max(...shots.map((s) => Math.max(s.picture.width, s.picture.height)));
  const worth = (s: Shot) =>
    Math.min(1.3, 0.1 + 0.9 * (s.crisp / ref.get(s)!)) * whole.get(s)! * (0.4 + 0.6 * s.outline.sure) * (Math.max(s.picture.width, s.picture.height) < large ? 0.75 : 1);
  const spread = (pool: Shot[], most: number, least: number): Shot[] => {
    if (!pool.length) return [];
    const out = [pool.reduce((a, b) => (worth(b) > worth(a) ? b : a))];
    const gap = new Map(pool.map((s) => [s, from.get(s)!.angleTo(from.get(out[0])!)]));
    while (out.length < most) {
      let pick: Shot | null = null;
      let top = 0;
      for (const s of pool) {
        const v = Math.min(0.7, gap.get(s)!) * worth(s);
        if (gap.get(s)! >= least && v > top) {
          top = v;
          pick = s;
        }
      }
      if (!pick) break;
      out.push(pick);
      for (const s of pool) gap.set(s, Math.min(gap.get(s)!, from.get(s)!.angleTo(from.get(pick)!)));
    }
    return out.sort((a, b) => a.picture.time - b.picture.time);
  };
  const pool = shots.filter((s) => worth(s) > 0.12);
  const views = spread(pool, tools.fast ? 28 : 20, 0.1);
  const helpers = spread(pool.filter((s) => !views.includes(s)), 44, 0.02);

  // --- Close-ups of the item
  const size = 448;
  const tanLong = Math.max(W, H) / 2 / f;
  const looks: Look[] = [];
  const all = views.length + helpers.length;
  for (const [n, s] of [...views, ...helpers].entries()) {
    const main = n < views.length;
    tools.onStep(4, main ? `Close-up ${n + 1} of ${views.length}` : 'Gathering more angles', (n * (main ? 1 : 0.6)) / (views.length + 0.6 * helpers.length || all));
    const p = await s.picture.load();
    if (tools.stopped()) return null;
    const c = closeUp(s, tanLong, centre, radius);
    // As many pixels as the original really has there, no more
    const real = ((Math.max(p.width, p.height) / 2) * c.tan * 2) / tanLong;
    const T = main ? Math.max(512, Math.min(1024, Math.round((real * 1.15) / 64) * 64)) : size;
    const big = cutOut(p, s.turn, tanLong, c, T);
    const inside = new Uint8Array(size * size);
    const rgb = main ? shrink(cutOut(p, s.turn, tanLong, c, size, inside), size, size) : shrink(big, size, size);
    const near = await tools.ai(big, rgb, size, size);
    if (tools.stopped()) return null;
    if (main && !near) continue;
    const shadow = shadowIn(s, c, tanLong, near, size);
    const look: Look = { s, c, shadow };
    if (main) {
      const valid = itemIn(s, c, tanLong, W, H, Math.max(p.width, p.height) / Math.max(W, H), size, inside);
      look.main = { rgb, near: near!, inside, valid, url: await tools.keep(big), T };
    } else look.gray = toGray(rgb);
    looks.push(look);
  }
  if (looks.filter((l) => l.main).length < 4) return why('too few close-ups');
  tools.rest();
  tell(`views ${looks.filter((l) => l.main).map((l) => l.s.picture.time.toFixed(1)).join(' ')}, helpers ${looks.filter((l) => !l.main).map((l) => l.s.picture.time.toFixed(1)).join(' ')}`);

  // --- Every picture put exactly in place by its outline
  tools.onStep(5, 'Fitting the outlines together', 0);
  const turns = looks.map((l) => l.s.turn.clone());
  const ats = looks.map((l) => l.s.at.clone());
  const fitted = await tools.align({ shadows: looks.map((l) => l.shadow), links: linksOf(looks), centre: centre.toArray() as V3, radius }, (share) => tools.onStep(5, 'Fitting the outlines together', 0.15 * share));
  if (tools.stopped()) return null;
  if (fitted) {
    looks.forEach((l, i) => {
      const { position, rot: r } = fitted.placed[i];
      const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, 0, 0, 0, 1));
      turns[i].premultiply(q.clone().multiply(l.c.quat.clone().invert())).normalize();
      ats[i].fromArray(position);
      l.c = { ...l.c, quat: q, position };
      l.shadow = { ...l.shadow, position, rot: r };
    });
    centre = new THREE.Vector3(...fitted.centre);
    radius = fitted.radius;
    tell(`outlines that don't fit: ${looks.filter((_, i) => !fitted.placed[i].good).map((l) => l.s.picture.time.toFixed(1)).join(' ')}`);
  } else console.warn('The outlines could not be fitted together');

  // --- True distances
  const spots = spotsOf(looks, turns, ats, f, W, H);
  const request: MeasureRequest = { w: size, h: size, turned: true, views: [], helpers: [] };
  const made: { frame: DepthFrame; clear: Uint8Array; view: MeasureView }[] = [];
  const v3 = new THREE.Vector3();
  for (const [i, { s, c, main, gray, shadow }] of looks.entries()) {
    if (fitted && !fitted.placed[i].good) continue;
    const F = (size - 1) / 2 / c.tan;
    const position = c.position as V3;
    const quat = c.quat.toArray() as [number, number, number, number];
    if (gray) request.helpers.push({ gray, position, quat, f: F });
    if (!main) continue;
    const { near, inside, valid } = main;
    // A pixel or two at the rim are a mix of item and background
    const firm = shave(valid, size, size, 2);
    const clear = clearIn(shadow, inside, grow(valid, size, size, 3), size);
    const dots: number[] = [];
    const inv = c.quat.clone().invert();
    const over = inv.clone().multiply(turns[i]);
    for (let q = 0; q < s.seen.length; q += 4) {
      const X = spots.get(s.seen[q + 3]);
      // Along the line of sight it was seen on, as far away as the spot is
      v3.set((s.seen[q] - W / 2) / f, (H / 2 - s.seen[q + 1]) / f, -1).applyQuaternion(over);
      const z = X ? -new THREE.Vector3(...X.at).sub(ats[i]).applyQuaternion(inv).z : (k / s.seen[q + 2]) * -v3.z;
      if (!(z > 0.01) || v3.z > -0.01) continue;
      const x = (size - 1) / 2 + (F * v3.x) / -v3.z;
      const y = (size - 1) / 2 - (F * v3.y) / -v3.z;
      if (x >= 0 && y >= 0 && x <= size - 1 && y <= size - 1 && firm[Math.round(y) * size + Math.round(x)]) dots.push(x, y, 1 / z);
    }
    const rims: number[] = [];
    const edges = fitted?.edges[i];
    if (edges) for (let q = 0; q < edges.length; q += 3) {
      const x = edges[q] * size - 0.5;
      const y = edges[q + 1] * size - 0.5;
      if (x >= 0 && y >= 0 && x <= size - 1 && y <= size - 1 && firm[Math.round(y) * size + Math.round(x)]) rims.push(x, y, edges[q + 2]);
    }
    const rough = fitted?.depth[i].map((v, q) => (q % 3 === 2 ? v : v * size - 0.5));
    const room = shadow.way.some((v) => v < 0);
    const view: MeasureView = { near, rgb: main.rgb, position, quat, f: F, dots: Float32Array.from(dots), edges: Float32Array.from(rims), rough, valid: firm };
    if (fitted) Object.assign(view, { first: fitted.first[i], last: fitted.last[i] });
    if (room) view.behind = 1 / (new THREE.Vector3(...position).distanceTo(centre) + radius);
    made.push({ view, frame: asFrame(size, size, main.rgb, s.picture.time, view, (Math.atan(c.tan) * 360) / Math.PI, main.url, main.T, main.T), clear });
  }
  request.views = made.map((m) => m.view);
  const distances = await tools.measure(request, (text) => {
    const at = /(\d+) of (\d+)/.exec(text);
    const share = at ? Number(at[1]) / Number(at[2]) : 1;
    tools.onStep(5, text, 0.15 + 0.85 * (/Comparing/.test(text) ? 0.6 + 0.4 * share : 0.6 * share));
  });
  if (tools.stopped()) return null;
  const upright = new THREE.Vector3(0, 1, 0).applyQuaternion(shots[0].turn);
  const spot = { centre: centre.toArray() as V3, radius, up: upright.toArray() as V3, floor: -1e3, allSides: true, turned: true };
  const frames: DepthFrame[] = [];
  made.forEach((m, i) => {
    const d = distances[i];
    if (!d) return;
    const hw = (size + 1) >> 1;
    const clearTo = new Float32Array(hw * hw);
    const far = new THREE.Vector3(...m.view.position).distanceTo(centre) + radius * 1.3;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (m.clear[y * size + x]) clearTo[(y >> 1) * hw + (x >> 1)] = far;
    m.frame.distance = d;
    m.frame.rawDepth = d.map((z) => (z < NOTHING / 2 ? Math.max(0, Math.min(1, cameraDistToNormDepth(z, depthScale))) : 0));
    m.frame.clearTo = clearTo;
    m.frame.scanItem = spot;
    frames.push(m.frame);
  });
  if (frames.length) {
    frames[0].shadows = looks.flatMap((l, i) => (fitted && !fitted.placed[i].good ? [] : [l.shadow]));
    frames[0].spots = Float32Array.from([...spots.values()].flatMap((s) => [...s.at, ...s.from, s.sure]));
  }
  return frames.length < 4 ? why('too few measured views') : frames;
}

/** Everything known about one picture that takes part in the building */
interface Look {
  s: Shot;
  c: CloseUp;
  shadow: Shadow;
  /** Only the pictures the surface is measured in and coloured from */
  main?: { rgb: Uint8ClampedArray; near: Float32Array; inside: Uint8Array; valid: Uint8Array; url: string; T: number };
  /** Only the others, which help with the measuring */
  gray?: Uint8Array;
}

/** Where the item is in a close-up */
function itemIn(s: Shot, c: CloseUp, tanLong: number, W: number, H: number, toPicture: number, size: number, inside: Uint8Array): Uint8Array {
  const mask: Pixels = { data: new Uint8ClampedArray(W * H * 4), width: W, height: H };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (isOn(s.outline, (x + 0.5) * toPicture, (y + 0.5) * toPicture)) mask.data[(y * W + x) * 4] = 255;
  const cut = cutOut(mask, s.turn, tanLong, c, size);
  return Uint8Array.from({ length: size * size }, (_, q) => (cut.data[q * 4] > 127 && inside[q] ? 1 : 0));
}

/** The pixels of a close-up that show the room, away from the item's rim */
function clearIn(shadow: Shadow, inside: Uint8Array, loose: Uint8Array, size: number): Uint8Array {
  const { n, way } = shadow;
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const q = y * size + x;
    out[q] = inside[q] && !loose[q] && way[Math.min(n - 1, Math.floor(((y + 0.5) / size) * n)) * n + Math.min(n - 1, Math.floor(((x + 0.5) / size) * n))] < 0 ? 1 : 0;
  }
  return out;
}

/** Pairs of pictures that show the same spots: neighbours in time, and others that share many */
function linksOf(looks: Look[]): [number, number, number][] {
  const sets = looks.map((l) => {
    const own = new Set<number>();
    for (let q = 3; q < l.s.seen.length; q += 4) own.add(l.s.seen[q]);
    return own;
  });
  const row = looks.map((_, i) => i).sort((a, b) => looks[a].s.picture.time - looks[b].s.picture.time);
  const out: [number, number, number][] = [];
  for (let a = 0; a < row.length; a++)
    for (let b = a + 1; b < row.length; b++) {
      let n = 0;
      for (const v of sets[row[a]]) if (sets[row[b]].has(v)) n++;
      if (n >= 6 && (b - a <= 3 || n >= 25)) out.push([row[a], row[b], n]);
    }
  return out;
}

interface FoundSpot {
  at: V3;
  /** The middle of the directions it was seen from */
  from: V3;
  /** 0 to 1 */
  sure: number;
}

/** Where the followed spots are on the item, now that the pictures are in place: where their lines of sight meet */
function spotsOf(looks: Look[], turns: THREE.Quaternion[], ats: THREE.Vector3[], f: number, W: number, H: number): Map<number, FoundSpot> {
  const rays = new Map<number, number[]>();
  const v = new THREE.Vector3();
  looks.forEach(({ s }, i) => {
    for (let q = 0; q < s.seen.length; q += 4) {
      v.set((s.seen[q] - W / 2) / f, (H / 2 - s.seen[q + 1]) / f, -1).normalize().applyQuaternion(turns[i]);
      const own = rays.get(s.seen[q + 3]);
      const ray = [v.x, v.y, v.z, ats[i].x, ats[i].y, ats[i].z];
      if (own) own.push(...ray);
      else rays.set(s.seen[q + 3], ray);
    }
  });
  const out = new Map<number, FoundSpot>();
  for (const [id, r] of rays) {
    const n = r.length / 6;
    if (n < 3) continue;
    let low = 1;
    for (let i = 1; i < n; i++) low = Math.min(low, r[0] * r[i * 6] + r[1] * r[i * 6 + 1] + r[2] * r[i * 6 + 2]);
    // Lines that run side by side don't say where they meet
    if (low > 0.996) continue;
    const w = new Float64Array(n).fill(1);
    let X: V3 = [0, 0, 0];
    let good = 0;
    for (let it = 0; it < 6; it++) {
      let a = 1e-9, b = 0, c = 0, d = 1e-9, e = 0, g = 1e-9, x = 0, y = 0, z = 0;
      for (let i = 0; i < n; i++) {
        const [p, q, s, ox, oy, oz] = r.slice(i * 6, i * 6 + 6);
        const k = w[i];
        const m = p * ox + q * oy + s * oz;
        a += k * (1 - p * p);
        b -= k * p * q;
        c -= k * p * s;
        d += k * (1 - q * q);
        e -= k * q * s;
        g += k * (1 - s * s);
        x += k * (ox - p * m);
        y += k * (oy - q * m);
        z += k * (oz - s * m);
      }
      const det = a * (d * g - e * e) - b * (b * g - c * e) + c * (b * e - c * d);
      if (!(Math.abs(det) > 1e-12)) break;
      X = [
        (x * (d * g - e * e) - b * (y * g - e * z) + c * (y * e - d * z)) / det,
        (a * (y * g - e * z) - x * (b * g - c * e) + c * (b * z - y * c)) / det,
        (a * (d * z - y * e) - b * (b * z - y * c) + x * (b * e - c * d)) / det,
      ];
      good = 0;
      for (let i = 0; i < n; i++) {
        const [p, q, s, ox, oy, oz] = r.slice(i * 6, i * 6 + 6);
        const [dx, dy, dz] = [X[0] - ox, X[1] - oy, X[2] - oz];
        const deep = dx * p + dy * q + dz * s;
        const off = (f * Math.hypot(dy * s - dz * q, dz * p - dx * s, dx * q - dy * p)) / Math.max(1e-6, deep);
        w[i] = deep > 0 ? 1 / (1 + (off / 2) ** 2) : 0;
        if (w[i] > 0.2) good++;
      }
    }
    if (good < 3 || good < n * 0.6) continue;
    const d = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) d[c] -= w[i] * r[i * 6 + c];
    const l = Math.hypot(...d);
    // The wider the angle between the lines and the more of them, the surer
    out.set(id, { at: X, from: [d[0] / l, d[1] / l, d[2] / l], sure: 0.3 * Math.min(1, (1 - low) / 0.12) * Math.min(1, good / 6) });
  }
  return out;
}

function shave(m: Uint8Array, w: number, h: number, by: number): Uint8Array {
  const inv = grow(Uint8Array.from(m, (v) => 1 - v), w, h, by);
  return Uint8Array.from(inv, (v) => 1 - v);
}

function grow(m: Uint8Array, w: number, h: number, by: number): Uint8Array {
  let a = m;
  for (let r = 0; r < by; r++) {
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

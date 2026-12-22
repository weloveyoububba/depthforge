import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import type { FocusMask } from './focusObject';
import { BASE_LOOK_DIST, DEFAULT_FOV_LONG_DEG, cameraDistToNormDepth } from './sceneFusion';
import { NOTHING, type MeasureRequest, type MeasureView, type TrackAnswer, type TrackRequest } from './scanMeasure';

/**
 * Turns everything filmed in a live scan into views ready to be merged into one surface.
 *
 * 1. The AI looks at a handful of pictures, and the phone is followed through all of them.
 * 2. Walked around something? Then sharp close-ups of it are made from every side, and all detail goes
 *    into that. Otherwise the whole place is built, from pictures spread evenly over it.
 * 3. The AI looks at those, and true distances are measured between the pictures.
 */

export interface Pixels {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

export interface ScanShot {
  /** Brightness on the working grid */
  gray: Uint8Array;
  quat: THREE.Quaternion | null;
  time: number;
  /** The full picture, RGBA */
  load: () => Promise<Pixels>;
}

export interface ScanTools {
  /** Nearness from the AI on a grid of gw x gh, for a picture given as RGBA. Null when the AI failed. */
  ai: (picture: Pixels, rgb: Uint8ClampedArray, gw: number, gh: number) => Promise<Float32Array | null>;
  /** Nearness for several neighbouring pictures at once, from a model that looks at them together */
  aiTogether?: (pictures: Pixels[], gw: number, gh: number) => Promise<(Float32Array | null)[]>;
  track: (m: TrackRequest, onStage: (text: string) => void) => Promise<TrackAnswer | null>;
  measure: (m: MeasureRequest, onStage: (text: string) => void) => Promise<(Float32Array | null)[]>;
  /** Stores a picture for use as texture */
  keep: (picture: Pixels) => Promise<string>;
  /** Called when the AI won't be needed for a while */
  rest?: () => void;
  onStep: (step: 1 | 2 | 3 | 4, label: string, share: number) => void;
  stopped: () => boolean;
  /** True where the AI is quick, so more views can be afforded */
  fast: boolean;
}

export interface FlowResult {
  frames: DepthFrame[];
  kind: 'item' | 'room';
  track: TrackAnswer;
  /** How many pictures were filmed, and how many could be placed */
  filmed: number;
  placed: number;
}

/** Straight reduction to a smaller grid, averaging */
export function shrink(p: Pixels, w: number, h: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(w * h * 3);
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor((y * p.height) / h);
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * p.height) / h));
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor((x * p.width) / w);
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * p.width) / w));
      let r = 0;
      let g = 0;
      let b = 0;
      for (let j = y0; j < y1; j++)
        for (let i = x0; i < x1; i++) {
          const q = (j * p.width + i) * 4;
          r += p.data[q];
          g += p.data[q + 1];
          b += p.data[q + 2];
        }
      const n = (y1 - y0) * (x1 - x0);
      const q = (y * w + x) * 3;
      out[q] = r / n;
      out[q + 1] = g / n;
      out[q + 2] = b / n;
    }
  }
  return out;
}

function resize(p: Pixels, w: number, h: number): Pixels {
  const rgb = shrink(p, w, h);
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    data[j] = rgb[i];
    data[j + 1] = rgb[i + 1];
    data[j + 2] = rgb[i + 2];
    data[j + 3] = 255;
  }
  return { data, width: w, height: h };
}

export interface CloseUp {
  position: [number, number, number];
  quat: THREE.Quaternion;
  /** Half the field of view, as a tangent */
  tan: number;
}

/** The same spot, but aimed straight at the item and zoomed in on it */
export function aim(position: [number, number, number], quat: THREE.Quaternion, centre: THREE.Vector3, radius: number): CloseUp {
  const to = centre.clone().sub(new THREE.Vector3(...position));
  const far = to.length();
  const look = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
  const q = new THREE.Quaternion().setFromUnitVectors(look, to.normalize()).multiply(quat).normalize();
  const a = Math.asin(Math.min(0.85, radius / far));
  return { position, quat: q, tan: Math.tan(a) * 1.06 };
}

/** From close by, only part of the item fits in the picture: as much of it as makes a square, round the spot it shows */
export function aimClose(position: [number, number, number], quat: THREE.Quaternion, at: THREE.Vector3, tanX: number, tanY: number, item: { centre: THREE.Vector3; radius: number }): CloseUp {
  const from = new THREE.Vector3(...position);
  const back = quat.clone().invert();
  const all = Math.tan(Math.asin(Math.min(0.85, item.radius / Math.max(1e-6, item.centre.distanceTo(from))))) * 1.06;
  const tan = Math.min(tanX, tanY, all) * 0.97;
  const to = at.clone().sub(from).applyQuaternion(back);
  const z = Math.max(1e-6, -to.z);
  const inside = (v: number, t: number) => Math.max(tan - t, Math.min(t - tan, v));
  const dir = new THREE.Vector3(inside(to.x / z, tanX), inside(to.y / z, tanY), -1).applyQuaternion(quat).normalize();
  const look = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
  return { position, quat: new THREE.Quaternion().setFromUnitVectors(look, dir).multiply(quat).normalize(), tan };
}

export function cutOut(p: Pixels, quat: THREE.Quaternion, tanLong: number, c: CloseUp, size: number, valid?: Uint8Array): Pixels {
  const out = new Uint8ClampedArray(size * size * 4);
  const R = new THREE.Matrix4().makeRotationFromQuaternion(quat.clone().invert().multiply(c.quat)).elements;
  const f = (Math.max(p.width, p.height) - 1) / 2 / tanLong;
  const cx = (p.width - 1) / 2;
  const cy = (p.height - 1) / 2;
  const { data, width: W } = p;
  // When the cut-out is smaller than the original, take a few samples per pixel
  const scale = (f * c.tan * 2) / size;
  const n = scale > 1.3 ? 2 : 1;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let ok = 1;
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const a = (((x + (i + 0.5) / n - 0.5) / (size - 1)) * 2 - 1) * c.tan;
          const e = (1 - ((y + (j + 0.5) / n - 0.5) / (size - 1)) * 2) * c.tan;
          const X = R[0] * a + R[4] * e - R[8];
          const Y = R[1] * a + R[5] * e - R[9];
          const Z = -(R[2] * a + R[6] * e - R[10]);
          let u = cx + (f * X) / Z;
          let v = cy - (f * Y) / Z;
          if (!(u > 0.5 && v > 0.5 && u < p.width - 1.5 && v < p.height - 1.5)) {
            ok = 0;
            u = Math.max(0, Math.min(p.width - 1.01, u));
            v = Math.max(0, Math.min(p.height - 1.01, v));
          }
          const x0 = u | 0;
          const y0 = v | 0;
          const fx = u - x0;
          const fy = v - y0;
          const q = (y0 * W + x0) * 4;
          const w00 = (1 - fx) * (1 - fy);
          const w10 = fx * (1 - fy);
          const w01 = (1 - fx) * fy;
          const w11 = fx * fy;
          const d = q + W * 4;
          r += data[q] * w00 + data[q + 4] * w10 + data[d] * w01 + data[d + 4] * w11;
          g += data[q + 1] * w00 + data[q + 5] * w10 + data[d + 1] * w01 + data[d + 5] * w11;
          b += data[q + 2] * w00 + data[q + 6] * w10 + data[d + 2] * w01 + data[d + 6] * w11;
        }
      const o = (y * size + x) * 4;
      out[o] = r / (n * n);
      out[o + 1] = g / (n * n);
      out[o + 2] = b / (n * n);
      out[o + 3] = 255;
      if (valid) valid[y * size + x] = ok;
    }
  return { data: out, width: size, height: size };
}

export const toGray = (rgb: Uint8ClampedArray): Uint8Array => {
  const g = new Uint8Array(rgb.length / 3);
  for (let i = 0; i < g.length; i++) g[i] = 0.3 * rgb[i * 3] + 0.59 * rgb[i * 3 + 1] + 0.11 * rgb[i * 3 + 2];
  return g;
};

/** Evenly spread over the walk, by turn and by time */
function firstLook(shots: ScanShot[], most: number): number[] {
  const way = [0];
  for (let i = 1; i < shots.length; i++) {
    const a = shots[i - 1].quat;
    const b = shots[i].quat;
    way.push(way[i - 1] + (a && b ? a.angleTo(b) : 0) + 0.02);
  }
  const end = way[way.length - 1];
  const out = new Set<number>();
  for (let k = 0; k < most; k++) {
    const at = (end * k) / Math.max(1, most - 1);
    let best = 0;
    for (let i = 0; i < way.length; i++) if (Math.abs(way[i] - at) < Math.abs(way[best] - at)) best = i;
    out.add(best);
  }
  return [...out].sort((a, b) => a - b);
}

const why = (reason: string): null => {
  console.warn(`New scan method gave up: ${reason}`);
  return null;
};

const breathe = () => new Promise<void>((r) => setTimeout(r, 0));

export async function buildScan(
  shots: ScanShot[],
  w: number,
  h: number,
  tools: ScanTools,
  depthScale: number,
  tapped?: { x: number; y: number }
): Promise<FlowResult | null> {
  // A few pictures without a sensor reading are left out. With hardly any (the motion sensor is blocked,
  // as inside some web pages' frames) the turns are read from the pictures themselves instead.
  const sensed = shots.filter((s) => s.quat);
  shots = sensed.length >= shots.length * 0.5 ? sensed : shots.map((s) => ({ ...s, quat: null }));
  if (shots.length < 8) return why('too few pictures');
  const { onStep, stopped, fast } = tools;

  // --- 1. A first look, and following the phone
  const first = firstLook(shots, Math.min(shots.length, fast ? 16 : 12));
  const nears: [number, Float32Array][] = [];
  const seenAlready = new Map<number, { near: Float32Array; rgb: Uint8ClampedArray }>();
  for (const [k, i] of first.entries()) {
    onStep(1, `First look, picture ${k + 1} of ${first.length}`, k / first.length);
    const p = await shots[i].load();
    const rgb = shrink(p, w, h);
    const near = await tools.ai(p, rgb, w, h);
    if (stopped()) return null;
    if (!near) return why('the AI could not read a picture');
    nears.push([i, near]);
    seenAlready.set(i, { near, rgb });
  }
  onStep(2, 'Following the phone', 0);
  const track = await tools.track(
    {
      w,
      h,
      grays: shots.map((s) => s.gray),
      quats: shots.map((s) => (s.quat ? [s.quat.x, s.quat.y, s.quat.z, s.quat.w] : null)),
      nears,
      limits: { item: fast ? 28 : 20, room: fast ? 36 : 24, helpers: 44, details: fast ? 9 : 6 },
      tapped,
      fov: DEFAULT_FOV_LONG_DEG,
    },
    (text) => {
      const at = /(\d+) of (\d+)/.exec(text);
      const share = at ? Number(at[1]) / Number(at[2]) : 0.9;
      onStep(2, text, /Following/.test(text) ? share * 0.4 : /Retracing/.test(text) ? 0.4 + share * 0.4 : 0.85);
    }
  );
  if (stopped()) return null;
  if (!track) return why('could not follow the phone');
  const placed = track.placed.filter(Boolean).length;
  if (track.plan.views.length < 4) return why('too few usable views');

  const tanLong = Math.tan((track.fovLongDeg * Math.PI) / 360);
  const { item, views, helpers } = track.plan;
  const quatOf = (i: number) => new THREE.Quaternion(...track.quats[i]);

  // --- 2. The pictures the model is made of
  const made: { view: MeasureView; frame: DepthFrame }[] = [];
  const request: MeasureRequest = { w, h, big: track.plan.big, views: [], helpers: [] };
  const waiting: { at: number; picture: Pixels }[] = [];
  if (item) {
    const size = 448;
    const centre = new THREE.Vector3(...item.centre);
    request.w = request.h = size;
    const framed = (i: number, p: Pixels, spot?: [number, number, number]): CloseUp => {
      const long = Math.max(p.width, p.height);
      return spot
        ? aimClose(track.positions[i], quatOf(i), new THREE.Vector3(...spot), (tanLong * p.width) / long, (tanLong * p.height) / long, { centre, radius: item.radius })
        : aim(track.positions[i], quatOf(i), centre, item.radius);
    };
    const whole = (id: number): { id: number; at?: [number, number, number] } => ({ id });
    const wanted = [...views.map(whole), ...(track.plan.details ?? [])];
    for (const [k, { id: i, at }] of wanted.entries()) {
      onStep(3, `Close-up ${k + 1} of ${wanted.length}`, k / wanted.length);
      const p = await shots[i].load();
      const c = framed(i, p, at);
      // As many pixels as the original really has there, no more
      const real = ((Math.max(p.width, p.height) / 2) * c.tan * 2) / tanLong;
      const T = Math.max(512, Math.min(1024, Math.round((real * 1.15) / 64) * 64));
      const big = cutOut(p, quatOf(i), tanLong, c, T);
      const valid = new Uint8Array(size * size);
      const rgb = shrink(cutOut(p, quatOf(i), tanLong, c, size, valid), size, size);
      const together = tools.aiTogether ? resize(big, 504, 504) : null;
      const near = together ? new Float32Array(0) : await tools.ai(big, rgb, size, size);
      if (stopped()) return null;
      if (!near) continue;
      if (together) waiting.push({ at: made.length, picture: together });
      const f = (size - 1) / 2 / c.tan;
      // Solved points of the whole picture, as they appear in the close-up
      const dots: number[] = [];
      const inv = c.quat.clone().invert().multiply(quatOf(i));
      const F = (Math.max(w, h) - 1) / 2 / tanLong;
      const s = track.seen[i];
      const v = new THREE.Vector3();
      for (let q = 0; q < s.length; q += 3) {
        const z = 1 / s[q + 2];
        v.set(((s[q] - (w - 1) / 2) / F) * z, (((h - 1) / 2 - s[q + 1]) / F) * z, -z).applyQuaternion(inv);
        if (v.z > -0.01) continue;
        const x = (size - 1) / 2 + (f * v.x) / -v.z;
        const y = (size - 1) / 2 - (f * v.y) / -v.z;
        if (x >= 0 && y >= 0 && x <= size - 1 && y <= size - 1) dots.push(x, y, 1 / -v.z);
      }
      const url = await tools.keep(big);
      const q: [number, number, number, number] = [c.quat.x, c.quat.y, c.quat.z, c.quat.w];
      const view: MeasureView = { near, rgb, position: track.positions[i], quat: q, f, dots: Float32Array.from(dots), valid, detail: Boolean(at) };
      const frame = asFrame(size, size, rgb, shots[i].time, view, (Math.atan(c.tan) * 360) / Math.PI, url, T, T);
      if (at) frame.detail = true;
      made.push({ view, frame });
      await breathe();
    }
    if (tools.aiTogether && waiting.length) {
      // Neighbouring views go in together, so the model sees how they fit
      const G = 4;
      for (let a = 0; a < waiting.length; a += G) {
        onStep(3, `Reading shape, views ${a + 1} to ${Math.min(waiting.length, a + G)} of ${waiting.length}`, a / waiting.length);
        const group = waiting.slice(a, a + G);
        while (group.length < Math.min(G, waiting.length)) group.unshift(waiting[a - (G - group.length)]);
        const got = await tools.aiTogether(group.map((g) => g.picture), size, size);
        if (stopped()) return null;
        group.forEach((g, k) => {
          if (got[k] && made[g.at].view.near.length === 0) made[g.at].view.near = got[k]!;
        });
      }
      for (let k = made.length - 1; k >= 0; k--) if (made[k].view.near.length === 0) made.splice(k, 1);
      for (const m of made) m.frame.rawDepth = m.view.near;
    }
    for (const [k, { id: i, at }] of [...helpers.map(whole), ...(track.plan.detailHelpers ?? [])].entries()) {
      if (k % 6 === 0) onStep(3, 'Gathering more angles', 1);
      const p = await shots[i].load();
      if (stopped()) return null;
      const c = framed(i, p, at);
      const g = toGray(shrink(cutOut(p, quatOf(i), tanLong, c, size), size, size));
      request.helpers.push({ gray: g, position: track.positions[i], quat: [c.quat.x, c.quat.y, c.quat.z, c.quat.w], f: (size - 1) / 2 / c.tan });
      await breathe();
    }
  } else {
    const f = (Math.max(w, h) - 1) / 2 / tanLong;
    for (const [k, i] of views.entries()) {
      onStep(3, `Looking closely at view ${k + 1} of ${views.length}`, k / views.length);
      const p = await shots[i].load();
      const known = seenAlready.get(i);
      const rgb = known?.rgb ?? shrink(p, w, h);
      const near = known?.near ?? (await tools.ai(p, rgb, w, h));
      if (stopped()) return null;
      if (!near) continue;
      // Dozens of full pictures would not fit in a phone's graphics memory
      const long = Math.min(Math.max(p.width, p.height), views.length > 26 ? 1024 : 1280);
      const k2 = long / Math.max(p.width, p.height);
      const tex = k2 < 1 ? resize(p, Math.round(p.width * k2), Math.round(p.height * k2)) : p;
      const url = await tools.keep(tex);
      const view: MeasureView = { near, rgb, position: track.positions[i], quat: track.quats[i], f, dots: track.seen[i] };
      made.push({ view, frame: asFrame(w, h, rgb, shots[i].time, view, track.fovLongDeg, url, tex.width, tex.height) });
      await breathe();
    }
    const chosen = new Set(views);
    track.placed.forEach((ok, i) => {
      if (ok && !chosen.has(i)) request.helpers.push({ gray: shots[i].gray, position: track.positions[i], quat: track.quats[i], f });
    });
  }
  if (made.length < 4) return why('too few close-ups');
  tools.rest?.();

  // --- 3. True distances
  onStep(4, 'Measuring true distances', 0);
  request.views = made.map((m) => m.view);
  const distances = await tools.measure(request, (text) => {
    const at = /(\d+) of (\d+)/.exec(text);
    const share = at ? Number(at[1]) / Number(at[2]) : 1;
    onStep(4, text, /Comparing/.test(text) ? 0.6 + 0.4 * share : 0.6 * share);
  });
  if (stopped()) return null;
  const frames: DepthFrame[] = [];
  made.forEach((m, i) => {
    const d = distances[i];
    if (!d) return;
    m.frame.distance = d;
    m.frame.rawDepth = d.map((z) => Math.max(0, Math.min(1, cameraDistToNormDepth(z, depthScale))));
    frames.push(m.frame);
  });
  if (frames.length < 4) return why('too few measured views');
  if (item) {
    // Mark the item on the picture that shows most of it, so it can be lifted off the floor
    let best = 0;
    let most = 0;
    let mask: FocusMask | null = null;
    frames.forEach((fr, i) => {
      const m = fr.detail ? null : markItem(fr, item);
      if (m && m.count > most) {
        most = m.count;
        best = i;
        mask = m.mask;
      }
    });
    if (mask) frames[best].focusMask = mask;
    for (const fr of frames) fr.scanItem = item;
  } else for (const fr of frames) fr.wholeRoom = true;
  return { frames, kind: item ? 'item' : 'room', track, filmed: shots.length, placed };
}

export function asFrame(w: number, h: number, rgb: Uint8ClampedArray, time: number, v: MeasureView, fov: number, url: string, hw: number, hh: number): DepthFrame {
  const q = new THREE.Quaternion(...v.quat);
  const look = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyQuaternion(q).add(new THREE.Vector3(...v.position));
  return {
    width: w,
    height: h,
    rgb,
    rawDepth: v.near,
    timestamp: time,
    source: 'ai',
    capturePose: {
      position: v.position,
      quaternion: v.quat,
      target: [look.x, look.y, look.z],
      depthCalibration: [1, 0],
      depthTilt: [0, 0],
      fovLongDeg: fov,
      confidence: 1,
    },
    hdTextureUrl: url,
    hdWidth: hw,
    hdHeight: hh,
  };
}

function markItem(fr: DepthFrame, item: NonNullable<TrackAnswer['plan']['item']>): { mask: FocusMask; count: number } | null {
  const { width: w, height: h, distance, capturePose: pose } = fr;
  if (!distance || !pose) return null;
  const q = new THREE.Quaternion(...pose.quaternion);
  const e = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
  const f = (Math.max(w, h) - 1) / 2 / Math.tan((pose.fovLongDeg! * Math.PI) / 360);
  const data = new Uint8Array(w * h);
  let count = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const z = distance[y * w + x];
      if (z >= NOTHING) continue;
      const a = ((x - (w - 1) / 2) / f) * z;
      const b = (((h - 1) / 2 - y) / f) * z;
      const X = e[0] * a + e[4] * b - e[8] * z + pose.position[0];
      const Y = e[1] * a + e[5] * b - e[9] * z + pose.position[1];
      const Z = e[2] * a + e[6] * b - e[10] * z + pose.position[2];
      if (X * item.up[0] + Y * item.up[1] + Z * item.up[2] - item.floor < item.radius * 0.07) continue;
      if (Math.hypot(X - item.centre[0], Y - item.centre[1], Z - item.centre[2]) > item.radius) continue;
      data[y * w + x] = 1;
      count++;
    }
  return count > w * h * 0.01 ? { mask: { width: w, height: h, data }, count } : null;
}

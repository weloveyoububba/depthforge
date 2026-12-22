import * as THREE from 'three';
import type { DepthFrame } from '@src/types/studio';
import { BASE_LOOK_DIST, cameraDistToNormDepth } from '@src/engine/sceneFusion';
import { NOTHING, type MeasureRequest, type MeasureView } from '@src/engine/scanMeasure';
import { aim, asFrame, cutOut, shrink, toGray, type Pixels } from '@src/engine/scanFlow';

/**
 * Builds an item that was turned in front of the phone. Seen from the item, that is the phone travelling round it, so
 * once it is known how the item was turned in every picture this is an ordinary scan of a thing seen from all sides,
 * with two differences: everything that is not the item moved differently and must be left out, and the hand hides
 * parts of it, now here, now there.
 */

export interface HandShot {
  time: number;
  load: () => Promise<Pixels>;
  /** 1 where the item is, on a grid of any size with the picture's proportions */
  outline: () => Promise<{ data: Uint8Array; width: number; height: number } | null>;
  /** The phone as seen from the item; null where the turning could not be followed */
  pose: { position: [number, number, number]; quat: [number, number, number, number] } | null;
  /** Solved points in the full picture: x, y, 1 / distance */
  seen: Float32Array;
}

export interface HandTools {
  ai: (picture: Pixels, rgb: Uint8ClampedArray, gw: number, gh: number) => Promise<Float32Array | null>;
  measure: (m: MeasureRequest, onStage: (text: string) => void) => Promise<(Float32Array | null)[]>;
  keep: (picture: Pixels) => Promise<string>;
  onStep: (label: string, share: number) => void;
  views: number;
  helpers: number;
}

const middle = (a: number[], at = 0.5): number => (a.length ? a.slice().sort((p, q) => p - q)[Math.min(a.length - 1, Math.floor(a.length * at))] : 0);

/** How crisp the item itself is in a picture; the background may be sharp while the item is a blur */
function crispness(p: Pixels, m: { data: Uint8Array; width: number; height: number }): number {
  const sx = p.width / m.width;
  const sy = p.height / m.height;
  const g = (x: number, y: number) => {
    const q = (y * p.width + x) * 4;
    return 0.3 * p.data[q] + 0.59 * p.data[q + 1] + 0.11 * p.data[q + 2];
  };
  let sum = 0;
  let n = 0;
  for (let y = 2; y < m.height - 2; y += 2)
    for (let x = 2; x < m.width - 2; x += 2) {
      const i = y * m.width + x;
      if (!m.data[i] || !m.data[i - 2] || !m.data[i + 2] || !m.data[i - 2 * m.width] || !m.data[i + 2 * m.width]) continue;
      const X = Math.max(1, Math.min(p.width - 2, Math.round((x + 0.5) * sx)));
      const Y = Math.max(1, Math.min(p.height - 2, Math.round((y + 0.5) * sy)));
      sum += (4 * g(X, Y) - g(X - 1, Y) - g(X + 1, Y) - g(X, Y - 1) - g(X, Y + 1)) ** 2;
      n++;
    }
  return n > 20 ? Math.sqrt(sum / n) : 0;
}

export async function buildHandheld(shots: HandShot[], f: number, tools: HandTools, depthScale: number): Promise<{ frames: DepthFrame[]; note: string } | null> {
  const ids = shots.map((s, i) => (s.pose ? i : -1)).filter((i) => i >= 0);
  if (ids.length < 12) return null;
  const at = new Map(ids.map((i) => [i, new THREE.Vector3(...shots[i].pose!.position)]));
  const turn = new Map(ids.map((i) => [i, new THREE.Quaternion(...shots[i].pose!.quat)]));
  const first = await shots[ids[0]].load();
  const W = first.width;
  const H = first.height;

  // --- 1. Where the item is and how big: its outlines say it best, as plain parts have no solved points
  const cloud: THREE.Vector3[] = [];
  for (const i of ids) {
    const s = shots[i].seen;
    for (let q = 0; q < s.length; q += 3 * Math.max(1, Math.floor(s.length / 3 / 60))) {
      const z = 1 / s[q + 2];
      cloud.push(new THREE.Vector3(((s[q] - W / 2) / f) * z, ((H / 2 - s[q + 1]) / f) * z, -z).applyQuaternion(turn.get(i)!).add(at.get(i)!));
    }
  }
  if (cloud.length < 60) return null;
  let centre = new THREE.Vector3(middle(cloud.map((p) => p.x)), middle(cloud.map((p) => p.y)), middle(cloud.map((p) => p.z)));
  const sample = ids.filter((_, k) => k % Math.max(1, Math.floor(ids.length / 40)) === 0);
  const boxes: { i: number; x: number; y: number; r: number }[] = [];
  const crisp = new Map<number, number>();
  const whole = new Map<number, number>();
  for (const [k, i] of ids.entries()) {
    if (k % 10 === 0) tools.onStep('Finding the clearest pictures', k / ids.length);
    const m = await shots[i].outline();
    if (!m) continue;
    let x0 = Infinity, x1 = -1, y0 = Infinity, y1 = -1, n = 0, edge = 0;
    for (let y = 0; y < m.height; y++)
      for (let x = 0; x < m.width; x++)
        if (m.data[y * m.width + x]) {
          n++;
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
          if (x < 2 || y < 2 || x > m.width - 3 || y > m.height - 3) edge++;
        }
    if (n < 100) continue;
    crisp.set(i, crispness(await shots[i].load(), m));
    whole.set(i, edge > Math.sqrt(n) * 0.25 ? 0.3 : 1);
    if (sample.includes(i) && edge === 0) boxes.push({ i, x: ((x0 + x1 + 1) / 2 / m.width) * W, y: ((y0 + y1 + 1) / 2 / m.height) * H, r: Math.hypot((x1 - x0) / m.width * W, (y1 - y0) / m.height * H) / 2 });
  }
  // The middle that lies in the middle of every outline
  if (boxes.length >= 4) {
    const A = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0);
    const b = new THREE.Vector3();
    for (const o of boxes) {
      const d = new THREE.Vector3((o.x - W / 2) / f, (H / 2 - o.y) / f, -1).normalize().applyQuaternion(turn.get(o.i)!);
      const p = at.get(o.i)!;
      const v = d.toArray();
      const q = p.toArray();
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
  let radius = middle(boxes.map((o) => (o.r / f) * at.get(o.i)!.distanceTo(centre)), 0.85) * 1.12;
  if (!(radius > 0)) radius = middle(cloud.map((p) => p.distanceTo(centre)), 0.95) * 1.2;
  // The studio works at one viewing distance, so bring everything to that size
  const k = BASE_LOOK_DIST / middle(ids.map((i) => at.get(i)!.distanceTo(centre)));
  centre.multiplyScalar(k);
  radius *= k;
  for (const p of at.values()) p.multiplyScalar(k);

  // --- 2. Which pictures to build from: from every side, the clearest ones
  const from = new Map(ids.map((i) => [i, at.get(i)!.clone().sub(centre).normalize()]));
  const ref = middle([...crisp.values()], 0.6) || 1;
  const worth = (i: number) => Math.min(1.3, 0.1 + 0.9 * ((crisp.get(i) ?? 0) / ref)) * (whole.get(i) ?? 0);
  const spread = (pool: number[], most: number, least: number): number[] => {
    if (!pool.length) return [];
    const out = [pool.reduce((a, b) => (worth(b) > worth(a) ? b : a))];
    const gap = new Map(pool.map((i) => [i, from.get(i)!.angleTo(from.get(out[0])!)]));
    while (out.length < most) {
      let pick = -1;
      let top = 0;
      for (const i of pool) {
        const s = Math.min(0.7, gap.get(i)!) * worth(i);
        if (gap.get(i)! >= least && s > top) {
          top = s;
          pick = i;
        }
      }
      if (pick < 0) break;
      out.push(pick);
      for (const i of pool) gap.set(i, Math.min(gap.get(i)!, from.get(i)!.angleTo(from.get(pick)!)));
    }
    return out.sort((a, b) => a - b);
  };
  const pool = ids.filter((i) => worth(i) > 0.12);
  const views = spread(pool, tools.views, 0.1);
  const helpers = spread(pool.filter((i) => !views.includes(i)), tools.helpers, 0.02);

  // --- 3. Close-ups of the item
  const size = 448;
  const tanLong = Math.max(W, H) / 2 / f;
  const request: MeasureRequest = { w: size, h: size, views: [], helpers: [] };
  const made: { view: MeasureView; frame: DepthFrame; clear: Uint8Array }[] = [];
  const v3 = new THREE.Vector3();
  for (const [n, i] of views.entries()) {
    tools.onStep(`Close-up ${n + 1} of ${views.length}`, n / views.length);
    const p = await shots[i].load();
    const pos = at.get(i)!.toArray() as [number, number, number];
    const c = aim(pos, turn.get(i)!, centre, radius);
    const real = ((Math.max(W, H) / 2) * c.tan * 2) / tanLong;
    const T = Math.max(512, Math.min(1024, Math.round((real * 1.15) / 64) * 64));
    const big = cutOut(p, turn.get(i)!, tanLong, c, T);
    const inside = new Uint8Array(size * size);
    const rgb = shrink(cutOut(p, turn.get(i)!, tanLong, c, size, inside), size, size);
    const near = await tools.ai(big, rgb, size, size);
    const m = await shots[i].outline();
    if (!near || !m) continue;
    const pic: Pixels = { data: new Uint8ClampedArray(m.width * m.height * 4), width: m.width, height: m.height };
    for (let q = 0; q < m.data.length; q++) pic.data[q * 4] = m.data[q] ? 255 : 0;
    const cut = cutOut(pic, turn.get(i)!, tanLong, c, size);
    const valid = new Uint8Array(size * size);
    for (let q = 0; q < valid.length; q++) valid[q] = cut.data[q * 4] > 127 && inside[q] ? 1 : 0;
    // A pixel or two at the rim are a mix of item and background
    const firm = shave(valid, size, size, 2);
    // Well behind the item is background, and proves that nothing of the item is in between. The hand is about as
    // near as the item, and what it hides stays unknown
    const own: number[] = [];
    for (let q = 0; q < firm.length; q += 7) if (firm[q]) own.push(near[q]);
    const lo = middle(own, 0.03);
    const hi = middle(own, 0.97);
    const clear = new Uint8Array(size * size);
    const loose = grow(valid, size, size, 3);
    for (let q = 0; q < clear.length; q++) clear[q] = inside[q] && !loose[q] && near[q] < lo - 0.35 * (hi - lo) - 0.03 ? 1 : 0;
    const F = (size - 1) / 2 / c.tan;
    const dots: number[] = [];
    const inv = c.quat.clone().invert().multiply(turn.get(i)!);
    const s = shots[i].seen;
    for (let q = 0; q < s.length; q += 3) {
      const z = k / s[q + 2];
      v3.set(((s[q] - W / 2) / f) * z, ((H / 2 - s[q + 1]) / f) * z, -z).applyQuaternion(inv);
      if (v3.z > -0.01) continue;
      const x = (size - 1) / 2 + (F * v3.x) / -v3.z;
      const y = (size - 1) / 2 - (F * v3.y) / -v3.z;
      if (x >= 0 && y >= 0 && x <= size - 1 && y <= size - 1 && firm[Math.round(y) * size + Math.round(x)]) dots.push(x, y, 1 / -v3.z);
    }
    const view: MeasureView = { near, rgb, position: pos, quat: [c.quat.x, c.quat.y, c.quat.z, c.quat.w], f: F, dots: Float32Array.from(dots), valid: firm };
    made.push({ view, frame: asFrame(size, size, rgb, shots[i].time, view, (Math.atan(c.tan) * 360) / Math.PI, await tools.keep(big), T, T), clear });
  }
  for (const i of helpers) {
    const pos = at.get(i)!.toArray() as [number, number, number];
    const c = aim(pos, turn.get(i)!, centre, radius);
    request.helpers.push({ gray: toGray(shrink(cutOut(await shots[i].load(), turn.get(i)!, tanLong, c, size), size, size)), position: pos, quat: [c.quat.x, c.quat.y, c.quat.z, c.quat.w], f: (size - 1) / 2 / c.tan });
  }
  if (made.length < 4) return null;

  // --- 4. True distances
  request.views = made.map((m) => m.view);
  const distances = await tools.measure(request, (text) => tools.onStep(text, 0.5));
  const frames: DepthFrame[] = [];
  const upright = new THREE.Vector3(0, 1, 0).applyQuaternion(turn.get(ids[0])!);
  const spot = { centre: centre.toArray() as [number, number, number], radius, up: upright.toArray() as [number, number, number], floor: -1e3, allSides: true };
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
  return { frames, note: `views ${views.length} (measured ${frames.length}), helpers ${helpers.length}, radius ${radius.toFixed(2)}, shots ${views.join(' ')}` };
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

import type { CombinedBuiltGeometryData } from './sceneFusion';

/** An item's real outer size in millimetres, the way it sits in the photos */
export interface RealSize {
  height: number;
  width: number;
  depth: number;
  name?: string;
}

/** The item's own box: up, its longer level side and its shorter one */
export interface OwnBox {
  up: [number, number, number];
  long: [number, number, number];
  short: [number, number, number];
  height: number;
  length: number;
  breadth: number;
}

type V3 = [number, number, number];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

/** Turns a box around the item until it fits tightest, so it doesn't matter how the item was turned */
export function ownBox(positions: ArrayLike<number>, upward: V3 = [0, 1, 0]): OwnBox {
  const up = unit(upward);
  const e1 = unit(cross(up, Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1]));
  const e2 = cross(up, e1);
  const n = positions.length / 3;
  const step = Math.max(1, Math.floor(n / 12000));
  const pts: V3[] = [];
  for (let i = 0; i < n; i += step) {
    const p: V3 = [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]];
    pts.push([dot(p, e1), dot(p, e2), dot(p, up)]);
  }
  const reach = (f: (p: V3) => number) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of pts) {
      const v = f(p);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    return hi - lo;
  };
  let best = { area: Infinity, a: 0, x: 1, y: 1 };
  for (let deg = 0; deg < 90; deg += 1.5) {
    const c = Math.cos((deg * Math.PI) / 180);
    const s = Math.sin((deg * Math.PI) / 180);
    const x = reach((p) => p[0] * c + p[1] * s);
    const y = reach((p) => p[1] * c - p[0] * s);
    if (x * y < best.area) best = { area: x * y, a: (deg * Math.PI) / 180, x, y };
  }
  const c = Math.cos(best.a);
  const s = Math.sin(best.a);
  const along: V3 = [e1[0] * c + e2[0] * s, e1[1] * c + e2[1] * s, e1[2] * c + e2[2] * s];
  const over: V3 = [e2[0] * c - e1[0] * s, e2[1] * c - e1[1] * s, e2[2] * c - e1[2] * s];
  const height = reach((p) => p[2]);
  return best.x >= best.y
    ? { up, long: along, short: over, height, length: best.x, breadth: best.y }
    : { up, long: over, short: along, height, length: best.y, breadth: best.x };
}

/** How far a shape's proportions are from the real ones: 0 = the same, 0.1 = about 10% off */
export function proportionGap(box: Pick<OwnBox, 'height' | 'length' | 'breadth'>, size: RealSize): number {
  const long = Math.max(size.width, size.depth);
  const short = Math.min(size.width, size.depth);
  const tall = Math.log(box.height / box.length) - Math.log(size.height / long);
  const flat = Math.log(box.breadth / box.length) - Math.log(short / long);
  return (Math.abs(tall) + Math.abs(flat)) / 2;
}

/**
 * Gives a finished object its real proportions and scale. `trust` is how much any one direction may change:
 * beyond that the size belongs to something else, and the shape from the photos is kept.
 */
export function giveRealSize(object: CombinedBuiltGeometryData, size: RealSize, trust: number): { object: CombinedBuiltGeometryData; fits: boolean } {
  const box = ownBox(object.positions, object.up ?? [0, 1, 0]);
  const want = [size.height, Math.max(size.width, size.depth), Math.min(size.width, size.depth)];
  const have = [box.height, box.length, box.breadth];
  const ratio = want.map((w, i) => w / Math.max(1e-9, have[i]));
  const mmPerUnit = Math.cbrt(ratio[0] * ratio[1] * ratio[2]);
  const stretch = ratio.map((r) => r / mmPerUnit);
  if (stretch.some((s) => !Number.isFinite(s) || s > trust || s < 1 / trust)) {
    return { object: { ...object, mmPerUnit: ratio[0] }, fits: false };
  }
  const axes = [box.up, box.long, box.short];
  const n = object.positions.length / 3;
  const positions = new Float32Array(object.positions.length);
  const normals = new Float32Array(object.normals.length);
  // Keep the middle where it is, so the view doesn't jump
  const mid: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) mid[c] += object.positions[i * 3 + c] / n;
  for (let i = 0; i < n; i++) {
    const p: V3 = [object.positions[i * 3] - mid[0], object.positions[i * 3 + 1] - mid[1], object.positions[i * 3 + 2] - mid[2]];
    const m: V3 = [object.normals[i * 3], object.normals[i * 3 + 1], object.normals[i * 3 + 2]];
    const q: V3 = [mid[0], mid[1], mid[2]];
    const k: V3 = [0, 0, 0];
    axes.forEach((a, j) => {
      const d = dot(p, a) * stretch[j];
      const e = dot(m, a) / stretch[j];
      for (let c = 0; c < 3; c++) {
        q[c] += a[c] * d;
        k[c] += a[c] * e;
      }
    });
    const l = Math.hypot(...k) || 1;
    for (let c = 0; c < 3; c++) {
      positions[i * 3 + c] = q[c];
      normals[i * 3 + c] = k[c] / l;
    }
  }
  return { object: { ...object, positions, normals, mmPerUnit }, fits: true };
}

export type SizeUnit = 'in' | 'cm';
const PER: Record<SizeUnit, number> = { in: 25.4, cm: 10 };
export const toUnit = (mm: number, unit: SizeUnit) => mm / PER[unit];
export const fromUnit = (v: number, unit: SizeUnit) => v * PER[unit];
/** "12 × 7.4 × 3.8 in", height first */
export const sizeText = (s: RealSize, unit: SizeUnit) =>
  `${[s.height, s.width, s.depth].map((v) => String(Math.round(toUnit(v, unit) * 10) / 10)).join(' × ')} ${unit}`;

/** Inches for people in the US, centimetres elsewhere, until they choose */
export function preferredUnit(): SizeUnit {
  try {
    const saved = localStorage.getItem('depthforge-size-unit');
    if (saved === 'in' || saved === 'cm') return saved;
  } catch {
    // Storage can be blocked inside AI Studio's preview
  }
  return /-US$/i.test(navigator.language) ? 'in' : 'cm';
}
export function rememberUnit(unit: SizeUnit): void {
  try {
    localStorage.setItem('depthforge-size-unit', unit);
  } catch {
    // Only a convenience
  }
}

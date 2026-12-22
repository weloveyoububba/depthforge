import * as THREE from 'three';
import { liftOffGround } from './floorCut';
import { smoothRound } from './roundShapes';
import { layFlat } from './flatFaces';
import { buildSolid, emptyBy } from './solidItem';
import type { DepthFrame, ReconstructionSettings } from '../types/studio';
import { diffuseDepthMap, snapDepthToColorSilhouettes } from './depthEngine';
import { alignPrint } from './alignPrint';
import { evenLight, preferSharp } from './evenLight';
import { sampleDepthColormap, srgbToLinear } from './meshBuilder';
import { layOutPhotos, printedEdges } from './photoBorders';
import {
  computeFrameWorldTransform,
  DEFAULT_FOV_LONG_DEG,
  depthToCameraDist,
  getFovTanXY,
  type CombinedBuiltGeometryData,
  type CombinedViewGroup,
} from './sceneFusion';
import { tell } from './log';

/**
 * Volumetric surface fusion.
 *
 * Every posed depth map votes into one shared signed-distance volume, so overlapping views AVERAGE
 * into a single skin where pasting per-photo sheets together left tears and z-fighting. Pipeline:
 *   1. per-view distance, confidence, and a "hidden layer" that continues the background behind
 *      foreground objects (a plane stays a plane, because its disparity is linear in the image)
 *   2. sparse signed-distance integration with free-space carving
 *   3. surface extraction (surface nets), island removal, small-hole closing, smoothing
 *   4. best-view texture assignment in large coherent regions, with color leveling across seams
 */

export type FuseSettings = Pick<
  ReconstructionSettings,
  'depthScale' | 'diffusionPasses' | 'edgeThreshold' | 'invertDepth'
> & { fillHoles?: boolean; fillHoleStrength?: number; trimBackground?: boolean; itemOnly?: boolean };

interface FusionView {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  /** world -> camera rotation rows + translation */
  r: Float64Array;
  cam: THREE.Vector3;
  dist: Float32Array;
  /** 0 = unusable pixel, up to 1 = front-facing, central, away from depth edges */
  conf: Float32Array;
  /** Distance to background continued behind foreground objects (0 = none) */
  hidden: Float32Array | null;
  hiddenRgb: Float32Array | null;
  rgb: Uint8ClampedArray;
  low: Float32Array;
  gain: [number, number, number];
  /** x, y, 1/distance triples triangulated from several photos */
  solved?: Float32Array;
  ground?: DepthFrame['ground'];
  clearTo?: Float32Array;
  /** Taken from close by: measured several times finer than the others */
  detail?: boolean;
}

/** How much more a picture from close by counts than one from the walk round the item */
const CLOSE_SAY = 5;
const BLOCK = 8;
const BLOCK3 = BLOCK * BLOCK * BLOCK;
const MAX_BLOCKS = 13000;
let roomyBlocks = MAX_BLOCKS;
const KEY_OFF = 4096;
const KEY_MUL = 8192;
const blockKey = (x: number, y: number, z: number) =>
  ((x + KEY_OFF) * KEY_MUL + (y + KEY_OFF)) * KEY_MUL + (z + KEY_OFF);

/** Marks surface made up to close a side that was never filmed (seen = 0, filled in = 1) */
const CAP = 2;

/** Relative depth step treated as an object edge, not a sloped surface */
const EDGE_STEP = 0.045;

const percentile = (values: number[], p: number): number => {
  if (values.length === 0) return 0;
  values.sort((a, b) => a - b);
  return values[Math.min(values.length - 1, Math.floor(values.length * p))];
};

export function boxBlurRgb(rgb: Uint8ClampedArray | Float32Array, w: number, h: number, radius: number): Float32Array {
  let src = Float32Array.from(rgb);
  let dst = new Float32Array(src.length);
  const pass = (n: number, stride: number, lines: number, lineStride: number) => {
    for (let l = 0; l < lines; l++) {
      for (let c = 0; c < 3; c++) {
        const o = l * lineStride + c;
        let sum = 0;
        for (let i = -radius; i <= radius; i++) sum += src[o + Math.max(0, Math.min(n - 1, i)) * stride];
        for (let i = 0; i < n; i++) {
          dst[o + i * stride] = sum / (2 * radius + 1);
          sum +=
            src[o + Math.min(n - 1, i + radius + 1) * stride] - src[o + Math.max(0, i - radius) * stride];
        }
      }
    }
    const t = src;
    src = dst;
    dst = t;
  };
  for (let k = 0; k < 2; k++) {
    pass(w, 3, h, w * 3);
    pass(h, w * 3, w, 3);
  }
  return src;
}

/**
 * Continues the background behind foreground objects. Starting at each depth edge, background
 * disparity spreads inward under the nearer object and stops where that object touches the surface
 * behind it. A Laplace solve then makes the patch as smooth as its surroundings allow.
 */
function buildHiddenLayer(
  dist: Float32Array,
  rgb: Uint8ClampedArray,
  w: number,
  h: number,
  maxSteps: number
): { hidden: Float32Array; hiddenRgb: Float32Array } | null {
  const n = w * h;
  const disp = new Float32Array(n);
  for (let i = 0; i < n; i++) disp[i] = dist[i] > 0 ? 1 / dist[i] : 0;
  const bg = new Float32Array(n);
  // Background slope carried along with the flood, so a receding tabletop keeps receding
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const slope = new Float32Array(n * 2);
  const slopeKnown = new Uint8Array(n);
  const seedFrom = new Int32Array(n);
  const slopeAt = (i: number) => {
    if (slopeKnown[i]) return;
    slopeKnown[i] = 1;
    const x0 = i % w;
    const y0 = (i / w) | 0;
    const R = 10;
    let sw = 0, sx = 0, sy = 0, sd = 0, sxx = 0, sxy = 0, syy = 0, sxd = 0, syd = 0;
    for (let y = Math.max(0, y0 - R); y <= Math.min(h - 1, y0 + R); y += 2)
      for (let x = Math.max(0, x0 - R); x <= Math.min(w - 1, x0 + R); x += 2) {
        const d = disp[y * w + x];
        if (!(d > 0) || Math.abs(d - disp[i]) > disp[i] * EDGE_STEP * 1.6) continue;
        const a = x - x0;
        const b = y - y0;
        sw++; sx += a; sy += b; sd += d; sxx += a * a; sxy += a * b; syy += b * b; sxd += a * d; syd += b * d;
      }
    if (sw < 25) return;
    const cxx = sxx - (sx * sx) / sw + 20;
    const cyy = syy - (sy * sy) / sw + 20;
    const cxy = sxy - (sx * sy) / sw;
    const cxd = sxd - (sx * sd) / sw;
    const cyd = syd - (sy * sd) / sw;
    const det = cxx * cyy - cxy * cxy;
    if (det < 1) return;
    slope[i * 2] = (cxd * cyy - cyd * cxy) / det;
    slope[i * 2 + 1] = (cyd * cxx - cxd * cxy) / det;
  };
  const step = new Int32Array(n).fill(-1);
  const val = new Float32Array(n * 4);
  let frontier: number[] = [];
  const nb = [1, -1, w, -w];

  const inside = (i: number, k: number) => {
    const x = i % w;
    if (k === 0) return x < w - 1;
    if (k === 1) return x > 0;
    if (k === 2) return i + w < n;
    return i - w >= 0;
  };

  // Seed from a few pixels outside the edge: depth right at a silhouette is a blur of both sides
  for (let i = 0; i < n; i++) {
    if (!(disp[i] > 0)) continue;
    for (let k = 0; k < 4; k++) {
      if (!inside(i, k)) continue;
      const j = i + nb[k];
      if (!(disp[j] > 0) || disp[i] < disp[j] * (1 + EDGE_STEP)) continue;
      let b = disp[j];
      let q = j;
      let from = j;
      for (let s = 0; s < 4 && inside(q, k); s++) {
        q += nb[k];
        if (disp[q] > 0 && disp[q] < b) {
          b = disp[q];
          from = q;
        }
      }
      if (step[i] < 0 || b < bg[i]) {
        slopeAt(from);
        gx[i] = slope[from * 2];
        gy[i] = slope[from * 2 + 1];
        for (let c = 0; c < 3; c++) val[i * 4 + c + 1] = rgb[from * 3 + c];
        seedFrom[i] = from;
        bg[i] = b + gx[i] * ((i % w) - (from % w)) + gy[i] * (((i / w) | 0) - ((from / w) | 0));
      }
      if (step[i] < 0) {
        step[i] = 0;
        frontier.push(i);
      }
    }
  }
  if (frontier.length === 0) return null;

  // One bad slope estimate would send its fill sliding off the object: use the local consensus
  {
    const sx = gx.slice();
    const sy = gy.slice();
    const mx: number[] = [];
    const my: number[] = [];
    for (const i of frontier) {
      const x0 = i % w;
      const y0 = (i / w) | 0;
      mx.length = 0;
      my.length = 0;
      for (let y = Math.max(0, y0 - 14); y <= Math.min(h - 1, y0 + 14); y++)
        for (let x = Math.max(0, x0 - 14); x <= Math.min(w - 1, x0 + 14); x++) {
          const j = y * w + x;
          // Same background surface only
          if (step[j] !== 0 || Math.abs(bg[j] - bg[i]) > bg[i] * 0.08) continue;
          mx.push(sx[j]);
          my.push(sy[j]);
        }
      const f = seedFrom[i];
      const b = bg[i] - sx[i] * (x0 - (f % w)) - sy[i] * (y0 - ((f / w) | 0));
      const lim = b * 0.008;
      gx[i] = Math.max(-lim, Math.min(lim, percentile(mx, 0.5)));
      gy[i] = Math.max(-lim, Math.min(lim, percentile(my, 0.5)));
      bg[i] = b + gx[i] * (x0 - (f % w)) + gy[i] * (y0 - ((f / w) | 0));
    }
  }

  const filled: number[] = frontier.slice();
  for (let s = 1; s <= maxSteps && frontier.length > 0; s++) {
    const next: number[] = [];
    for (const i of frontier) {
      for (let k = 0; k < 4; k++) {
        if (!inside(i, k)) continue;
        const j = i + nb[k];
        if (step[j] >= 0 || !(disp[j] > 0)) continue;
        const ahead =
          bg[i] + (k === 0 ? gx[i] : k === 1 ? -gx[i] : k === 2 ? gy[i] : -gy[i]);
        // Reached the surface itself (contact line): nothing is hidden here
        if (!(ahead > 0.05) || disp[j] < ahead * (1 + EDGE_STEP * 0.35)) continue;
        step[j] = s;
        bg[j] = ahead;
        gx[j] = gx[i];
        gy[j] = gy[i];
        val[j * 4 + 1] = val[i * 4 + 1];
        val[j * 4 + 2] = val[i * 4 + 2];
        val[j * 4 + 3] = val[i * 4 + 3];
        next.push(j);
        filled.push(j);
      }
    }
    frontier = next;
  }

  for (const i of filled) val[i * 4] = bg[i];
  for (let i = 0; i < n; i++) {
    if (step[i] >= 0) continue;
    val[i * 4] = disp[i];
    for (let c = 0; c < 3; c++) val[i * 4 + c + 1] = rgb[i * 3 + c];
  }
  // Successive over-relaxation converges in far fewer sweeps than plain averaging
  const sweeps = Math.min(90, 24 + maxSteps);
  for (let it = 0; it < sweeps; it++) {
    const fwd = it % 2 === 0;
    for (let q = 0; q < filled.length; q++) {
      const i = filled[fwd ? q : filled.length - 1 - q];
      let d = 0;
      let r = 0;
      let g = 0;
      let b = 0;
      let cnt = 0;
      let cc = 0;
      for (let k = 0; k < 4; k++) {
        if (!inside(i, k)) continue;
        const j = i + nb[k];
        // Unfilled pixels only act as boundary when they belong to the background side
        if (step[j] < 0 && !(disp[j] > 0 && disp[j] < bg[i] * (1 + EDGE_STEP * 2))) continue;
        d += val[j * 4];
        cnt++;
        // Where the object touches the surface, pixels still carry the object's own color
        if (step[j] < 0) continue;
        r += val[j * 4 + 1];
        g += val[j * 4 + 2];
        b += val[j * 4 + 3];
        cc++;
      }
      if (cnt === 0) continue;
      val[i * 4] += 1.7 * (d / cnt - val[i * 4]);
      if (cc === 0 || step[i] === 0) continue;
      val[i * 4 + 1] += (r / cc - val[i * 4 + 1]);
      val[i * 4 + 2] += (g / cc - val[i * 4 + 2]);
      val[i * 4 + 3] += (b / cc - val[i * 4 + 3]);
    }
  }

  const hidden = new Float32Array(n);
  const hiddenRgb = new Float32Array(n * 3);
  for (const i of filled) {
    const d = val[i * 4];
    if (!(d > 0.05) || d > disp[i] * 1.002) continue;
    hidden[i] = 1 / d;
    for (let c = 0; c < 3; c++) hiddenRgb[i * 3 + c] = Math.max(0, Math.min(255, val[i * 4 + 1 + c]));
  }
  return { hidden, hiddenRgb };
}

function prepareView(frame: DepthFrame, settings: FuseSettings): FusionView {
  const { width: w, height: h, rgb } = frame;
  const pose = frame.capturePose;
  const known = settings.invertDepth ? undefined : frame.distance;
  const depth = known ? frame.rawDepth : snapDepthToColorSilhouettes(
    diffuseDepthMap(frame.rawDepth, rgb, w, h, frame.source === 'ai' ? 1 : 2),
    rgb,
    w,
    h,
    1
  );
  const { tanX, tanY } = getFovTanXY(w, h, pose?.fovLongDeg ?? DEFAULT_FOV_LONG_DEG);
  const dist = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const v = 1 - (y / Math.max(1, h - 1)) * 2;
    for (let x = 0; x < w; x++) {
      const u = (x / Math.max(1, w - 1)) * 2 - 1;
      dist[y * w + x] = known ? known[y * w + x] : depthToCameraDist(
        depth[y * w + x],
        settings.depthScale,
        settings.invertDepth,
        pose?.depthCalibration,
        pose?.depthTilt,
        u,
        v,
        pose?.depthWarpGrid
      );
    }
  }

  const { modelMatrix, cameraPosition } = computeFrameWorldTransform(pose);
  const m = modelMatrix.elements;
  // Rotation transpose of camera-to-world
  const r = new Float64Array([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]);

  const conf = new Float32Array(w * h);

  return {
    w,
    h,
    tanX,
    tanY,
    r,
    cam: cameraPosition.clone(),
    dist,
    conf,
    hidden: null,
    hiddenRgb: null,
    rgb,
    low: boxBlurRgb(rgb, w, h, Math.max(3, Math.round(Math.max(w, h) / 70))),
    gain: [1, 1, 1],
    solved: frame.solvedPoints,
    ground: frame.ground,
    clearTo: frame.clearTo,
    detail: frame.detail,
  };
}

/** Confidence and hidden background layer, computed once the depth map is final. */
function finishView(view: FusionView, fill: boolean): void {
  const { w, h, tanX, tanY, dist, rgb } = view;
  const px = (2 * tanX) / Math.max(1, w - 1);
  const py = (2 * tanY) / Math.max(1, h - 1);
  const conf = view.conf;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const z = dist[i];
      if (!(z < 1e5)) continue;
      const l = dist[i - 1];
      const rr = dist[i + 1];
      const t = dist[i - w];
      const b = dist[i + w];
      const lim = z * EDGE_STEP;
      if (Math.abs(l - z) > lim || Math.abs(rr - z) > lim || Math.abs(t - z) > lim || Math.abs(b - z) > lim)
        continue;
      // Slope of the surface across one pixel gives the viewing angle
      const gx = (rr - l) / (2 * px * z);
      const gy = (b - t) / (2 * py * z);
      const cos = 1 / Math.sqrt(1 + gx * gx + gy * gy);
      if (cos < 0.13) continue;
      const edge = Math.min(x, y, w - 1 - x, h - 1 - y) / (0.06 * Math.min(w, h));
      conf[i] = cos * Math.min(1, 0.15 + 0.85 * edge);
    }
  }
  // Pixels next to a silhouette are half object, half background: fade them out
  const eroded = conf.slice();
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (conf[i] > 0 && (!conf[i - 1] || !conf[i + 1] || !conf[i - w] || !conf[i + w])) eroded[i] *= 0.2;
    }
  }

  view.conf = eroded;
  if (fill) addHiddenLayer(view);
}

function addHiddenLayer(view: FusionView): void {
  const { w, h, dist, rgb } = view;
  const layer = buildHiddenLayer(dist, rgb, w, h, Math.round(Math.max(w, h) * 0.3));
  view.hidden = layer?.hidden ?? null;
  view.hiddenRgb = layer?.hiddenRgb ?? null;
}

const LX = 14;
const LY = 18;
const LD = 7;

/**
 * Nudges every depth map toward what the other views say. Corrections live in a coarse lattice over
 * (x, y, disparity), so a chair can move without dragging the floor behind it, while fine detail is
 * carried along untouched. Returns the typical remaining disagreement as a fraction of distance.
 */
function agreeOnDepth(views: FusionView[]): number {
  const n = views.length;
  if (n < 2) return 0;
  let gap = 0;
  for (let round = 0; round < 5; round++) {
    const limit = round < 2 ? 0.1 : 0.06;
    const next: Float32Array[] = [];
    const gaps: number[] = [];
    for (let a = 0; a < n; a++) {
      const A = views[a];
      const { w, h, dist } = A;
      let lo = Infinity;
      let hi = 0;
      for (let i = 0; i < dist.length; i += 7) {
        if (dist[i] > 1e5) continue;
        const d = 1 / dist[i];
        if (d < lo) lo = d;
        if (d > hi) hi = d;
      }
      const span = Math.max(1e-3, hi - lo);
      let num: Float32Array = new Float32Array(LX * LY * LD);
      let den: Float32Array = new Float32Array(LX * LY * LD);
      for (let b = 0; b < n; b++) {
        if (b === a) continue;
        const B = views[b];
        // Only neighbours: from the far side, the back of an object is not a correction to its front
        if (A.r[6] * B.r[6] + A.r[7] * B.r[7] + A.r[8] * B.r[8] < 0.6) continue;
        // A picture from close by knows better: the others come to it, not the other way round
        const say = A.detail === B.detail ? 1 : B.detail ? CLOSE_SAY : 1 / CLOSE_SAY;
        // Splat B's surface into A
        for (let y = 3; y < B.h - 3; y += 3)
          for (let x = 3; x < B.w - 3; x += 3) {
            const i = y * B.w + x;
            const z = B.dist[i];
            if (z > 1e5) continue;
            if (Math.abs(B.dist[i + 2] - z) > z * EDGE_STEP || Math.abs(B.dist[i + 2 * B.w] - z) > z * EDGE_STEP)
              continue;
            const dx = ((x / (B.w - 1)) * 2 - 1) * B.tanX * z;
            const dy = (1 - (y / (B.h - 1)) * 2) * B.tanY * z;
            const X = B.r[0] * dx + B.r[3] * dy - B.r[6] * z + B.cam.x - A.cam.x;
            const Y = B.r[1] * dx + B.r[4] * dy - B.r[7] * z + B.cam.y - A.cam.y;
            const Z = B.r[2] * dx + B.r[5] * dy - B.r[8] * z + B.cam.z - A.cam.z;
            const cz = -(A.r[6] * X + A.r[7] * Y + A.r[8] * Z);
            if (cz < 0.2) continue;
            const u = ((A.r[0] * X + A.r[1] * Y + A.r[2] * Z) / (cz * A.tanX) + 1) * 0.5 * (w - 1);
            const v = (1 - (A.r[3] * X + A.r[4] * Y + A.r[5] * Z) / (cz * A.tanY)) * 0.5 * (h - 1);
            if (u < 2 || v < 2 || u > w - 3 || v > h - 3) continue;
            const p = Math.round(v) * w + Math.round(u);
            const own = dist[p];
            const rel = (own - cz) / own;
            if (Math.abs(rel) > limit) continue;
            if (Math.abs(dist[p + 2] - own) > own * EDGE_STEP || Math.abs(dist[p + 2 * w] - own) > own * EDGE_STEP)
              continue;
            if (((x + y) & 7) === 0) gaps.push(Math.abs(rel));
            const wt = say / (1 + (rel / 0.035) ** 2);
            const fx = (u / (w - 1)) * (LX - 1);
            const fy = (v / (h - 1)) * (LY - 1);
            const fd = Math.max(0, Math.min(LD - 1.001, ((1 / own - lo) / span) * (LD - 1)));
            const c = (Math.round(fd) * LY + Math.round(fy)) * LX + Math.round(fx);
            num[c] += wt * (1 / cz - 1 / own);
            den[c] += wt;
          }
      }
      // Points solved from parallax have exactly known distance: they outvote estimated depth
      if (A.solved) {
        for (let q = 0; q + 2 < A.solved.length; q += 3) {
          const p = Math.round(A.solved[q + 1]) * w + Math.round(A.solved[q]);
          const d = 1 / dist[p];
          const diff = A.solved[q + 2] - d;
          if (Math.abs(diff) > d * 0.15) continue;
          const fx: number = (A.solved[q] / (w - 1)) * (LX - 1);
          const fy: number = (A.solved[q + 1] / (h - 1)) * (LY - 1);
          const fd = Math.max(0, Math.min(LD - 1.001, ((d - lo) / span) * (LD - 1)));
          const c = (Math.round(fd) * LY + Math.round(fy)) * LX + Math.round(fx);
          const wt = 40 / (1 + (diff / d / 0.05) ** 2);
          num[c] += wt * diff;
          den[c] += wt;
        }
      }
      // Blur the lattice so corrections vary smoothly and empty cells borrow from neighbours
      const blur = (src: Float32Array): Float32Array => {
        let s = src;
        for (const [stride, len] of [
          [1, LX],
          [LX, LY],
          [LX * LY, LD],
        ]) {
          const o = new Float32Array(s.length);
          for (let i = 0; i < s.length; i++) {
            const c = Math.floor(i / stride) % len;
            o[i] = s[i] * 2 + (c > 0 ? s[i - stride] : s[i]) + (c < len - 1 ? s[i + stride] : s[i]);
          }
          s = o;
        }
        return s;
      };
      num = blur(num);
      den = blur(den);
      const floor = 64 * 4;
      for (let i = 0; i < num.length; i++) num[i] /= den[i] + floor;

      // Every view moves part-way at once, so together they meet in the middle
      const step = 0.7;
      const out = new Float32Array(dist.length);
      for (let y = 0; y < h; y++) {
        const fy = (y / (h - 1)) * (LY - 1);
        const y0 = Math.min(LY - 2, fy | 0);
        const ty = fy - y0;
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (dist[i] > 1e5) {
            // Unknown stays unknown: moved like the rest it would turn into "empty for a long way" and carve the item
            out[i] = dist[i];
            continue;
          }
          const d = 1 / dist[i];
          const fx = (x / (w - 1)) * (LX - 1);
          const x0 = Math.min(LX - 2, fx | 0);
          const tx = fx - x0;
          const fd = Math.max(0, Math.min(LD - 1.001, ((d - lo) / span) * (LD - 1)));
          const d0 = fd | 0;
          const td = fd - d0;
          const c = (d0 * LY + y0) * LX + x0;
          const at = (q: number) =>
            (num[q] * (1 - tx) + num[q + 1] * tx) * (1 - ty) + (num[q + LX] * (1 - tx) + num[q + LX + 1] * tx) * ty;
          out[i] = 1 / Math.max(0.1, d + step * (at(c) * (1 - td) + at(c + LX * LY) * td));
        }
      }
      next.push(out);
    }
    for (let a = 0; a < n; a++) views[a].dist = next[a];
    gap = percentile(gaps, 0.5);
  }
  return gap;
}

interface Volume {
  voxel: number;
  map: Map<number, number>;
  coords: Int32Array;
  count: number;
  value: Float32Array;
  /** 0 = never seen, 1 = seen by a camera, 2 = filled from a hidden layer */
  kind: Uint8Array;
}

/** Blend band: wide enough that surfaces which still disagree merge into one, not two */
let bandPerDepth = 0.02;
const truncation = (z: number, voxel: number) => Math.max(3.5 * voxel, bandPerDepth * z);

function allocateBlocks(
  views: FusionView[],
  voxel: number,
  far: number,
  within?: { centre: THREE.Vector3; radius: number }
): Volume | null {
  const map = new Map<number, number>();
  const coords: number[] = [];
  const size = voxel * BLOCK;
  let last = -1;
  for (const v of views) {
    const { r, cam, w, h } = v;
    for (let layer = 0; layer < 2; layer++) {
      const src = layer === 0 ? v.dist : v.hidden;
      if (!src) continue;
      for (let y = 0; y < h; y += 2) {
        for (let x = 0; x < w; x += 2) {
          const i = y * w + x;
          const z = src[i];
          if (!(z > 0) || z > far || (layer === 0 && v.conf[i] <= 0)) continue;
          const tr = truncation(z, voxel);
          const dx = ((x / (w - 1)) * 2 - 1) * v.tanX;
          const dy = (1 - (y / (h - 1)) * 2) * v.tanY;
          const wx = r[0] * dx + r[3] * dy - r[6];
          const wy = r[1] * dx + r[4] * dy - r[7];
          const wz = r[2] * dx + r[5] * dy - r[8];
          for (let t = -tr - voxel; t <= tr + voxel; t += size * 0.45) {
            const bx = Math.floor((cam.x + wx * (z + t)) / size);
            const by = Math.floor((cam.y + wy * (z + t)) / size);
            const bz = Math.floor((cam.z + wz * (z + t)) / size);
            const key = blockKey(bx, by, bz);
            if (key === last) continue;
            last = key;
            if (
              within &&
              Math.hypot((bx + 0.5) * size - within.centre.x, (by + 0.5) * size - within.centre.y, (bz + 0.5) * size - within.centre.z) >
                within.radius + size
            )
              continue;
            if (!map.has(key)) {
              map.set(key, map.size);
              coords.push(bx, by, bz);
              if (map.size > roomyBlocks) return null;
            }
          }
        }
      }
    }
  }
  const count = map.size;
  return {
    voxel,
    map,
    coords: Int32Array.from(coords),
    count,
    value: new Float32Array(count * BLOCK3),
    kind: new Uint8Array(count * BLOCK3),
  };
}

function integrate(vol: Volume, views: FusionView[], far: number): void {
  const { voxel, coords, count, value, kind } = vol;
  const size = voxel * BLOCK;
  const radius = size * 0.87;
  const acc = new Float32Array(BLOCK3);
  const wei = new Float32Array(BLOCK3);
  const gAcc = new Float32Array(BLOCK3);
  const gWei = new Float32Array(BLOCK3);

  for (let b = 0; b < count; b++) {
    acc.fill(0);
    wei.fill(0);
    gAcc.fill(0);
    gWei.fill(0);
    const ox = coords[b * 3] * size;
    const oy = coords[b * 3 + 1] * size;
    const oz = coords[b * 3 + 2] * size;

    for (const v of views) {
      const { r, cam, w, h, dist, conf, hidden } = v;
      const bx = ox - cam.x;
      const by = oy - cam.y;
      const bz = oz - cam.z;
      const c = size * 0.5;
      const mx = bx + c;
      const my = by + c;
      const mz = bz + c;
      const cz = -(r[6] * mx + r[7] * my + r[8] * mz);
      if (cz < 0.1 || cz - radius > far * 1.1) continue;
      const cx = r[0] * mx + r[1] * my + r[2] * mz;
      const cy = r[3] * mx + r[4] * my + r[5] * mz;
      if (Math.abs(cx) > v.tanX * cz + radius * 1.6 || Math.abs(cy) > v.tanY * cz + radius * 1.6) continue;

      const sx = (w - 1) / (2 * v.tanX);
      const sy = (h - 1) / (2 * v.tanY);
      const hx = (w - 1) / 2;
      const hy = (h - 1) / 2;
      // A camera takes what lies just behind a surface for solid. Under the floor the item stood on that is a guess,
      // and in a joined scan the other pictures really saw that side
      const g = v.ground;
      const [gx, gy, gz] = g ? g.up : [0, 0, 0];
      const deep = g ? g.floor - (cam.x * gx + cam.y * gy + cam.z * gz) : -Infinity;
      const finer = v.detail ? CLOSE_SAY : 1;
      let vi = 0;
      for (let k = 0; k < BLOCK; k++) {
        const pz = bz + k * voxel;
        for (let j = 0; j < BLOCK; j++) {
          const pyw = by + j * voxel;
          for (let i = 0; i < BLOCK; i++, vi++) {
            const pxw = bx + i * voxel;
            const z = -(r[6] * pxw + r[7] * pyw + r[8] * pz);
            if (z < 0.1) continue;
            if (g && pxw * gx + pyw * gy + pz * gz < deep) continue;
            const u = hx + ((r[0] * pxw + r[1] * pyw + r[2] * pz) / z) * sx;
            const t = hy - ((r[3] * pxw + r[4] * pyw + r[5] * pz) / z) * sy;
            if (u < 1 || t < 1 || u >= w - 2 || t >= h - 2) continue;
            const x0 = u | 0;
            const y0 = t | 0;
            const p = y0 * w + x0;
            const fx = u - x0;
            const fy = t - y0;
            const near = (fy > 0.5 ? p + w : p) + (fx > 0.5 ? 1 : 0);
            const cf = conf[near];
            const tr = truncation(z, voxel);

            const open = v.clearTo && dist[near] > 1e5 ? v.clearTo[((near / w) >> 1) * ((w + 1) >> 1) + ((near % w) >> 1)] : 0;
            if (open > 0) {
              // Looked past the item here: empty up to what it met, which is not part of the item
              if (open > z) {
                const wt = 0.35 / (z * z);
                acc[vi] += wt * Math.min(1, (open - z) / tr);
                wei[vi] += wt;
              }
              continue;
            }
            if (cf > 0) {
              const d00 = dist[p];
              const d10 = dist[p + 1];
              const d01 = dist[p + w];
              const d11 = dist[p + w + 1];
              let d = dist[near];
              const lo = Math.min(d00, d10, d01, d11);
              const hiD = Math.max(d00, d10, d01, d11);
              if (hiD - lo < lo * EDGE_STEP)
                d = (d00 * (1 - fx) + d10 * fx) * (1 - fy) + (d01 * (1 - fx) + d11 * fx) * fy;
              const sdf = (d - z) * Math.max(0.3, cf);
              if (sdf > -tr) {
                const carve = sdf > tr;
                const wt = ((cf * cf) / (z * z)) * (carve ? 0.35 : finer);
                acc[vi] += wt * (carve ? 1 : sdf / tr);
                wei[vi] += wt;
                continue;
              }
            }
            if (hidden) {
              const hd = hidden[near];
              if (hd > 0 && z > dist[near] + tr * 0.5) {
                const sdf = hd - z;
                if (sdf > -tr) {
                  const wt = 1 / (z * z);
                  gAcc[vi] += wt * Math.min(1, sdf / tr);
                  gWei[vi] += wt;
                }
              }
            }
          }
        }
      }
    }

    const base = b * BLOCK3;
    for (let i = 0; i < BLOCK3; i++) {
      if (wei[i] > 0.002) {
        value[base + i] = acc[i] / wei[i];
        kind[base + i] = 1;
      } else if (gWei[i] > 0) {
        value[base + i] = gAcc[i] / gWei[i];
        kind[base + i] = 2;
      }
    }
  }
}

interface RawMesh {
  pos: Float32Array;
  ghost: Uint8Array;
  tri: Uint32Array;
}

/** Naive surface nets: one vertex per crossed cell, one quad per crossed voxel edge. */
function extractSurface(vol: Volume): RawMesh {
  const { voxel, map, coords, count, value, kind } = vol;
  const cellVert = new Int32Array(count * BLOCK3).fill(-1);
  const pos: number[] = [];
  const ghost: number[] = [];

  const P = BLOCK + 1;
  const val = new Float32Array(P * P * P);
  const knd = new Uint8Array(P * P * P);
  const corner = [0, 1, P, P + 1, P * P, P * P + 1, P * P + P, P * P + P + 1];
  const edges = [0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 1, 3, 4, 6, 5, 7, 0, 4, 1, 5, 2, 6, 3, 7];
  // A genuine surface changes gradually; a jump from free space to "behind" is a silhouette gap
  const MAX_JUMP = 0.9;

  for (let b = 0; b < count; b++) {
    const bx = coords[b * 3];
    const by = coords[b * 3 + 1];
    const bz = coords[b * 3 + 2];
    for (let dz = 0; dz < 2; dz++)
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const nb = dx + dy + dz === 0 ? b : map.get(blockKey(bx + dx, by + dy, bz + dz));
          const x1 = dx ? 1 : BLOCK;
          const y1 = dy ? 1 : BLOCK;
          const z1 = dz ? 1 : BLOCK;
          for (let k = 0; k < z1; k++)
            for (let j = 0; j < y1; j++)
              for (let i = 0; i < x1; i++) {
                const o = ((k + dz * BLOCK) * P + j + dy * BLOCK) * P + i + dx * BLOCK;
                if (nb === undefined) {
                  knd[o] = 0;
                  continue;
                }
                const s = nb * BLOCK3 + (k * BLOCK + j) * BLOCK + i;
                val[o] = value[s];
                knd[o] = kind[s];
              }
        }

    for (let k = 0; k < BLOCK; k++)
      for (let j = 0; j < BLOCK; j++)
        for (let i = 0; i < BLOCK; i++) {
          const o = (k * P + j) * P + i;
          let neg = 0;
          let seen = 0;
          let gh = 0;
          for (let c = 0; c < 8; c++) {
            const q = o + corner[c];
            if (knd[q] === 0) continue;
            seen++;
            if (knd[q] === 2) gh++;
            if (val[q] < 0) neg++;
          }
          if (neg === 0 || neg === seen || seen < 5) continue;
          let sx = 0;
          let sy = 0;
          let sz = 0;
          let n = 0;
          for (let e = 0; e < 24; e += 2) {
            const a = edges[e];
            const c = edges[e + 1];
            const qa = o + corner[a];
            const qc = o + corner[c];
            if (!knd[qa] || !knd[qc]) continue;
            const va = val[qa];
            const vc = val[qc];
            if (va < 0 === vc < 0 || Math.abs(va - vc) > MAX_JUMP) continue;
            const t = va / (va - vc);
            sx += (a & 1) + t * ((c & 1) - (a & 1));
            sy += ((a >> 1) & 1) + t * (((c >> 1) & 1) - ((a >> 1) & 1));
            sz += ((a >> 2) & 1) + t * (((c >> 2) & 1) - ((a >> 2) & 1));
            n++;
          }
          if (n < 3) continue;
          cellVert[b * BLOCK3 + (k * BLOCK + j) * BLOCK + i] = ghost.length;
          pos.push(
            (bx * BLOCK + i + sx / n) * voxel,
            (by * BLOCK + j + sy / n) * voxel,
            (bz * BLOCK + k + sz / n) * voxel
          );
          ghost.push(gh * 2 >= seen ? 1 : 0);
        }
  }

  const lookup = (b: number, x: number, y: number, z: number): number => {
    let nb: number | undefined = b;
    const dx = x < 0 ? -1 : 0;
    const dy = y < 0 ? -1 : 0;
    const dz = z < 0 ? -1 : 0;
    if (dx || dy || dz) {
      nb = map.get(blockKey(coords[b * 3] + dx, coords[b * 3 + 1] + dy, coords[b * 3 + 2] + dz));
      if (nb === undefined) return -1;
    }
    return cellVert[nb * BLOCK3 + ((z - dz * BLOCK < 8 ? z + (dz ? BLOCK : 0) : z) * BLOCK + (y + (dy ? BLOCK : 0))) * BLOCK + (x + (dx ? BLOCK : 0))];
  };
  const voxelAt = (b: number, x: number, y: number, z: number): number => {
    let nb: number | undefined = b;
    const dx = x >= BLOCK ? 1 : 0;
    const dy = y >= BLOCK ? 1 : 0;
    const dz = z >= BLOCK ? 1 : 0;
    if (dx || dy || dz) {
      nb = map.get(blockKey(coords[b * 3] + dx, coords[b * 3 + 1] + dy, coords[b * 3 + 2] + dz));
      if (nb === undefined) return -1;
    }
    return nb * BLOCK3 + ((z & 7) * BLOCK + (y & 7)) * BLOCK + (x & 7);
  };

  const tri: number[] = [];
  for (let b = 0; b < count; b++)
    for (let k = 0; k < BLOCK; k++)
      for (let j = 0; j < BLOCK; j++)
        for (let i = 0; i < BLOCK; i++) {
          const s = b * BLOCK3 + (k * BLOCK + j) * BLOCK + i;
          if (!kind[s]) continue;
          const va = value[s];
          for (let ax = 0; ax < 3; ax++) {
            const q = voxelAt(b, i + (ax === 0 ? 1 : 0), j + (ax === 1 ? 1 : 0), k + (ax === 2 ? 1 : 0));
            if (q < 0 || !kind[q]) continue;
            const vb = value[q];
            if (va < 0 === vb < 0 || Math.abs(va - vb) > MAX_JUMP) continue;
            // The four cells around this edge, in order around the axis
            let c0: number;
            let c1: number;
            let c2: number;
            let c3: number;
            c0 = lookup(b, i, j, k);
            if (ax === 0) {
              c1 = lookup(b, i, j - 1, k);
              c2 = lookup(b, i, j - 1, k - 1);
              c3 = lookup(b, i, j, k - 1);
            } else if (ax === 1) {
              c1 = lookup(b, i, j, k - 1);
              c2 = lookup(b, i - 1, j, k - 1);
              c3 = lookup(b, i - 1, j, k);
            } else {
              c1 = lookup(b, i - 1, j, k);
              c2 = lookup(b, i - 1, j - 1, k);
              c3 = lookup(b, i, j - 1, k);
            }
            const flip = va < 0;
            const add = (p: number, q1: number, r1: number) => {
              if (p < 0 || q1 < 0 || r1 < 0) return;
              if (flip) tri.push(p, q1, r1);
              else tri.push(p, r1, q1);
            };
            if (c0 >= 0 && c2 >= 0) {
              add(c0, c1, c2);
              add(c0, c2, c3);
            } else {
              add(c0, c1, c3);
              add(c1, c2, c3);
            }
          }
        }
  return { pos: Float32Array.from(pos), ghost: Uint8Array.from(ghost), tri: Uint32Array.from(tri) };
}

/** Removes floating specks, closes pinholes, and compacts the vertex list. */
function cleanMesh(mesh: RawMesh, closeHoles: number, alsoClose?: (loop: number[]) => boolean): RawMesh {
  const nv = mesh.ghost.length;
  const parent = new Int32Array(nv).map((_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  };
  const { tri } = mesh;
  for (let t = 0; t < tri.length; t += 3) {
    const a = find(tri[t]);
    const b = find(tri[t + 1]);
    parent[b] = a;
    parent[find(tri[t + 2])] = a;
  }
  const faces = new Int32Array(nv);
  const real = new Int32Array(nv);
  for (let t = 0; t < tri.length; t += 3) {
    const r = find(tri[t]);
    faces[r]++;
    if (!mesh.ghost[tri[t]]) real[r]++;
  }
  let biggest = 0;
  for (let i = 0; i < nv; i++) biggest = Math.max(biggest, faces[i]);
  // Absolute size, not relative: a small object on a big table is still an object
  const minFaces = Math.min(220, Math.max(60, biggest * 0.004));

  const keep: number[] = [];
  for (let t = 0; t < tri.length; t += 3) {
    const r = find(tri[t]);
    // Filled-in surface is only worth showing when it is attached to something that was seen
    if (faces[r] < minFaces || real[r] < faces[r] * 0.15) continue;
    keep.push(tri[t], tri[t + 1], tri[t + 2]);
  }

  // Boundary loops: half-edges with no opposite
  const half = new Map<number, number>();
  for (let t = 0; t < keep.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = keep[t + e];
      const b = keep[t + ((e + 1) % 3)];
      half.set(a * nv + b, 1);
    }
  const nextOf = new Map<number, number[]>();
  for (const key of half.keys()) {
    const a = Math.floor(key / nv);
    const b = key - a * nv;
    if (half.has(b * nv + a)) continue;
    const list = nextOf.get(b);
    if (list) list.push(a);
    else nextOf.set(b, [a]);
  }
  const extraPos: number[] = [];
  const extraGhost: number[] = [];
  // Walk open edges; whenever the walk returns to a vertex it has visited, that stretch is one hole.
  // Holes that touch at a corner therefore come apart cleanly instead of blocking each other.
  const loops: number[][] = [];
  const strings: number[][] = [];
  for (const start of nextOf.keys()) {
    while (nextOf.get(start)!.length > 0) {
      const path: number[] = [start];
      const where = new Map<number, number>([[start, 0]]);
      let cur = start;
      for (;;) {
        const nx = nextOf.get(cur)?.pop();
        if (nx === undefined) {
          if (path.length > 1) strings.push(path);
          break;
        }
        const seenAt = where.get(nx);
        if (seenAt !== undefined) {
          const loop = path.splice(seenAt + 1);
          loop.unshift(nx);
          for (const v of loop) if (v !== nx) where.delete(v);
          loops.push(loop);
          cur = nx;
          if (path.length === 1 && nextOf.get(cur)!.length === 0) break;
        } else {
          where.set(nx, path.length);
          path.push(nx);
          cur = nx;
        }
      }
    }
  }
  if (alsoClose) {
    // One tangled edge breaks a rim, and a whole side would stay open for it: tie loose ends that all but meet
    const apart = (a: number, b: number) => Math.hypot(mesh.pos[a * 3] - mesh.pos[b * 3], mesh.pos[a * 3 + 1] - mesh.pos[b * 3 + 1], mesh.pos[a * 3 + 2] - mesh.pos[b * 3 + 2]);
    while (strings.length) {
      const s = strings.pop()!;
      let len = 0;
      for (let i = 1; i < s.length; i++) len += apart(s[i - 1], s[i]);
      const near = (4 * len) / (s.length - 1);
      const end = s[s.length - 1];
      let next = -1;
      let gap = s.length > 8 ? apart(end, s[0]) : Infinity;
      strings.forEach((o, i) => {
        const d = apart(end, o[0]);
        if (d < gap) {
          gap = d;
          next = i;
        }
      });
      if (gap > near) continue;
      if (next < 0) {
        if (s[0] === end) s.pop();
        loops.push(s);
      } else {
        const [o] = strings.splice(next, 1);
        strings.push(s.concat(o[0] === end ? o.slice(1) : o));
      }
    }
  }
  for (const loop of loops) {
    if (loop.length < 3 || (loop.length > closeHoles && !alsoClose?.(loop))) continue;
    let x = 0;
    let y = 0;
    let z = 0;
    let g = 0;
    for (const v of loop) {
      x += mesh.pos[v * 3];
      y += mesh.pos[v * 3 + 1];
      z += mesh.pos[v * 3 + 2];
      g += mesh.ghost[v];
    }
    const L = loop.length;
    const mid = [x / L, y / L, z / L];
    if (L > closeHoles) {
      // A side nobody filmed: close it with a plain lid. The inner ring keeps edge colors from smearing inwards
      const ring = nv + extraGhost.length;
      for (const v of loop) {
        for (let q = 0; q < 3; q++) extraPos.push(mid[q] + (mesh.pos[v * 3 + q] - mid[q]) * 0.94);
        extraGhost.push(CAP);
      }
      const c = nv + extraGhost.length;
      extraPos.push(...mid);
      extraGhost.push(CAP);
      for (let i = 0; i < L; i++) {
        const j = (i + 1) % L;
        keep.push(loop[i], loop[j], ring + j, loop[i], ring + j, ring + i, ring + i, ring + j, c);
      }
      continue;
    }
    const c = nv + extraGhost.length;
    extraPos.push(...mid);
    extraGhost.push(g * 2 > L ? 1 : 0);
    for (let i = 0; i < L; i++) keep.push(loop[i], loop[(i + 1) % L], c);
  }

  const remap = new Int32Array(nv + extraGhost.length).fill(-1);
  const pos: number[] = [];
  const ghost: number[] = [];
  const out = new Uint32Array(keep.length);
  for (let i = 0; i < keep.length; i++) {
    const v = keep[i];
    if (remap[v] < 0) {
      remap[v] = ghost.length;
      if (v < nv) {
        pos.push(mesh.pos[v * 3], mesh.pos[v * 3 + 1], mesh.pos[v * 3 + 2]);
        ghost.push(mesh.ghost[v]);
      } else {
        const e = v - nv;
        pos.push(extraPos[e * 3], extraPos[e * 3 + 1], extraPos[e * 3 + 2]);
        ghost.push(extraGhost[e]);
      }
    }
    out[i] = remap[v];
  }
  return { pos: Float32Array.from(pos), ghost: Uint8Array.from(ghost), tri: out };
}

/**
 * Filled-in surface exists only to close the gaps that open up as the viewer moves around. Any of it
 * that stays buried from every nearby viewpoint is an overshoot (fins under a tabletop): remove it.
 */
function cullBuriedFill(mesh: RawMesh, views: FusionView[], focus: number): RawMesh {
  const { pos, ghost, tri } = mesh;
  const nv = ghost.length;
  const nt = tri.length / 3;
  if (!ghost.some((g) => g === 1)) return mesh;

  const SIZE = 260;
  const depth = new Float32Array(SIZE * SIZE);
  const px = new Float32Array(nv);
  const py = new Float32Array(nv);
  const pz = new Float32Array(nv);
  const keepV = new Uint8Array(nv);

  const pick = views.length <= 3 ? views : [views[0], views[views.length >> 1], views[views.length - 1]];
  const offsets = [
    [0, 0],
    [0.5, 0],
    [-0.5, 0],
    [0.25, 0.25],
    [-0.25, 0.25],
    [0, 0.45],
  ];
  for (const v of pick) {
    const right = new THREE.Vector3(v.r[0], v.r[1], v.r[2]);
    const up = new THREE.Vector3(v.r[3], v.r[4], v.r[5]);
    const back = new THREE.Vector3(v.r[6], v.r[7], v.r[8]);
    const target = v.cam.clone().addScaledVector(back, -focus);
    for (const [yaw, pitch] of offsets) {
      const q = new THREE.Quaternion()
        .setFromAxisAngle(up, yaw)
        .multiply(new THREE.Quaternion().setFromAxisAngle(right, -pitch));
      const R = right.clone().applyQuaternion(q);
      const U = up.clone().applyQuaternion(q);
      const B = back.clone().applyQuaternion(q);
      const eye = target.clone().addScaledVector(B, focus);
      const f = SIZE / (2 * Math.max(v.tanX, v.tanY) * 1.15);
      for (let i = 0; i < nv; i++) {
        const x = pos[i * 3] - eye.x;
        const y = pos[i * 3 + 1] - eye.y;
        const z = pos[i * 3 + 2] - eye.z;
        const d = -(B.x * x + B.y * y + B.z * z);
        pz[i] = d;
        px[i] = SIZE / 2 + ((R.x * x + R.y * y + R.z * z) / d) * f;
        py[i] = SIZE / 2 - ((U.x * x + U.y * y + U.z * z) / d) * f;
      }
      depth.fill(Infinity);
      for (let t = 0; t < nt; t++) {
        const a = tri[t * 3];
        const b = tri[t * 3 + 1];
        const c = tri[t * 3 + 2];
        if (pz[a] < 0.1 || pz[b] < 0.1 || pz[c] < 0.1) continue;
        const z = Math.min(pz[a], pz[b], pz[c]);
        const x0 = Math.max(0, Math.floor(Math.min(px[a], px[b], px[c])));
        const x1 = Math.min(SIZE - 1, Math.floor(Math.max(px[a], px[b], px[c])));
        const y0 = Math.max(0, Math.floor(Math.min(py[a], py[b], py[c])));
        const y1 = Math.min(SIZE - 1, Math.floor(Math.max(py[a], py[b], py[c])));
        if (x1 - x0 > 12 || y1 - y0 > 12) continue;
        // Triangles are about a pixel here, so filling their box is accurate enough
        for (let y = y0; y <= y1; y++)
          for (let x = x0; x <= x1; x++) {
            const o = y * SIZE + x;
            if (z < depth[o]) {
              depth[o] = z;
            }
          }
      }
      const tol = focus * 0.02;
      for (let i = 0; i < nv; i++) {
        if (!ghost[i] || keepV[i] || pz[i] < 0.1) continue;
        const x = px[i] | 0;
        const y = py[i] | 0;
        if (x < 1 || y < 1 || x >= SIZE - 1 || y >= SIZE - 1) continue;
        if (pz[i] <= depth[y * SIZE + x] + tol) keepV[i] = 1;
      }
    }
  }

  // Grow a little so the kept patches still meet the surface around them
  for (let it = 0; it < 3; it++) {
    const grow: number[] = [];
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t];
      const b = tri[t + 1];
      const c = tri[t + 2];
      if ((ghost[a] && keepV[a]) || (ghost[b] && keepV[b]) || (ghost[c] && keepV[c])) grow.push(a, b, c);
    }
    for (const i of grow) keepV[i] = 1;
  }
  const out: number[] = [];
  for (let t = 0; t < tri.length; t += 3) {
    let ok = true;
    for (let e = 0; e < 3; e++) if (ghost[tri[t + e]] && !keepV[tri[t + e]]) ok = false;
    if (ok) out.push(tri[t], tri[t + 1], tri[t + 2]);
  }
  return { pos, ghost, tri: Uint32Array.from(out) };
}

/**
 * Cuts away what the scan only glimpsed: far-off surfaces, surfaces a single photo saw, and the thin
 * ragged strands they leave behind. The subject and whatever it stands on are kept whole.
 */
function trimBackground(mesh: RawMesh, views: FusionView[], focus: number, voxel: number): RawMesh {
  const { pos, ghost, tri } = mesh;
  const nv = ghost.length;
  const nt = tri.length / 3;
  const seen = new Uint8Array(nv);
  const near = new Float32Array(nv).fill(Infinity);
  for (const { r, cam, w, h, dist, conf, tanX, tanY } of views)
    for (let i = 0; i < nv; i++) {
      const x = pos[i * 3] - cam.x;
      const y = pos[i * 3 + 1] - cam.y;
      const z = pos[i * 3 + 2] - cam.z;
      const cz = -(r[6] * x + r[7] * y + r[8] * z);
      if (cz < 0.1) continue;
      const u = ((r[0] * x + r[1] * y + r[2] * z) / (cz * tanX) + 1) * 0.5 * (w - 1);
      const t = (1 - (r[3] * x + r[4] * y + r[5] * z) / (cz * tanY)) * 0.5 * (h - 1);
      if (u < 1 || t < 1 || u > w - 2 || t > h - 2) continue;
      const p = Math.round(t) * w + Math.round(u);
      if (conf[p] <= 0.05 || Math.abs(dist[p] - cz) > Math.max(0.045 * cz, 4 * voxel)) continue;
      seen[i]++;
      if (cz < near[i]) near[i] = cz;
    }
  const need = views.length >= 5 ? 2 : 1;
  const far = focus * 1.65;
  const ok = new Uint8Array(nv);
  for (let i = 0; i < nv; i++) ok[i] = ghost[i] || (seen[i] >= need && near[i] < far) ? 1 : 0;

  // Majority smoothing turns a speckled decision into clean edges
  const yes = new Float32Array(nv);
  const all = new Float32Array(nv);
  for (let it = 0; it < 10; it++) {
    yes.fill(0);
    all.fill(0);
    for (let t = 0; t < tri.length; t += 3) {
      const s = ok[tri[t]] + ok[tri[t + 1]] + ok[tri[t + 2]];
      for (let e = 0; e < 3; e++) {
        yes[tri[t + e]] += s;
        all[tri[t + e]] += 3;
      }
    }
    for (let i = 0; i < nv; i++) if (all[i]) ok[i] = yes[i] * 2 > all[i] ? 1 : 0;
  }
  let kept = 0;
  const keepT = new Uint8Array(nt);
  for (let t = 0; t < nt; t++)
    if (ok[tri[t * 3]] && ok[tri[t * 3 + 1]] && ok[tri[t * 3 + 2]]) {
      keepT[t] = 1;
      kept++;
    }
  // An unusual scan where this rule would gut the model: leave it alone
  if (kept < nt * 0.2) return mesh;

  const kept2: number[] = [];
  for (let t = 0; t < nt; t++) if (keepT[t]) kept2.push(tri[t * 3], tri[t * 3 + 1], tri[t * 3 + 2]);
  return { pos, ghost, tri: dropStrands(Uint32Array.from(kept2), nv, 4) };
}

/**
 * Peels a few rings off every open edge, then grows back. Strands thinner than that vanish, solid
 * areas return to their original outline.
 */
function dropStrands(tri: Uint32Array, nv: number, rings: number): Uint32Array {
  const nt = tri.length / 3;
  const edges = new Map<number, number>();
  for (let t = 0; t < nt; t++)
    for (let e = 0; e < 3; e++) {
      const a = tri[t * 3 + e];
      const b = tri[t * 3 + ((e + 1) % 3)];
      const k = a < b ? a * nv + b : b * nv + a;
      edges.set(k, (edges.get(k) ?? 0) + 1);
    }
  const edgeV = new Uint8Array(nv);
  for (const [k, c] of edges) {
    if (c !== 1) continue;
    const a = Math.floor(k / nv);
    edgeV[a] = 1;
    edgeV[k - a * nv] = 1;
  }
  const spread = (mark: Uint8Array, n: number) => {
    for (let r = 0; r < n; r++) {
      const prev = mark.slice();
      for (let t = 0; t < nt; t++) {
        const a = tri[t * 3];
        const b = tri[t * 3 + 1];
        const c = tri[t * 3 + 2];
        if (prev[a] || prev[b] || prev[c]) mark[a] = mark[b] = mark[c] = 1;
      }
    }
  };
  spread(edgeV, rings);
  const core = new Uint8Array(nv);
  for (let i = 0; i < nv; i++) core[i] = edgeV[i] ? 0 : 1;
  spread(core, rings + 2);
  const out: number[] = [];
  for (let t = 0; t < tri.length; t += 3)
    if (core[tri[t]] && core[tri[t + 1]] && core[tri[t + 2]]) out.push(tri[t], tri[t + 1], tri[t + 2]);
  return Uint32Array.from(out);
}

/** The flat surface a scene stands on: gives the viewer a true "up". */
function findUp(mesh: RawMesh, guess: THREE.Vector3, cams: THREE.Vector3[], tol: number): THREE.Vector3 {
  const { pos, ghost } = mesh;
  const pool: number[] = [];
  const step = Math.max(1, Math.floor(ghost.length / 6000));
  for (let i = 0; i < ghost.length; i += step) if (!ghost[i]) pool.push(i);
  let state = 5;
  const any = () => pool[((((state = (state * 16807) % 2147483647) - 1) / 2147483646) * pool.length) | 0];
  const P = [0, 1, 2].map(() => new THREE.Vector3());
  const n = new THREE.Vector3();
  let best = guess.clone();
  let most = pool.length * 0.12;
  for (let k = 0; k < 500 && pool.length > 200; k++) {
    for (const p of P) p.fromArray(pos, any() * 3);
    n.subVectors(P[1], P[0]).cross(P[2].clone().sub(P[0]));
    if (n.length() < 0.02) continue;
    n.normalize();
    if (n.dot(guess) < 0) n.negate();
    if (n.dot(guess) < 0.6) continue;
    const d = n.dot(P[0]);
    if (cams.some((c) => n.dot(c) < d)) continue;
    let c = 0;
    for (const i of pool) if (Math.abs(pos[i * 3] * n.x + pos[i * 3 + 1] * n.y + pos[i * 3 + 2] * n.z - d) < tol) c++;
    if (c > most) {
      most = c;
      best = n.clone();
    }
  }
  return best;
}

/** How much of the way round (in degrees) the cameras looked at a point from. */
function degreesAround(cams: THREE.Vector3[], centre: THREE.Vector3, up: THREE.Vector3): number {
  const side = new THREE.Vector3(1, 0, 0);
  if (Math.abs(side.dot(up)) > 0.8) side.set(0, 0, 1);
  side.addScaledVector(up, -side.dot(up)).normalize();
  const other = new THREE.Vector3().crossVectors(up, side);
  const seen = new Uint8Array(72);
  for (const c of cams) {
    const v = c.clone().sub(centre);
    const x = v.dot(side);
    const y = v.dot(other);
    // Straight overhead says nothing about which side was seen
    if (Math.hypot(x, y) < v.length() * 0.25) continue;
    const at = (THREE.MathUtils.radToDeg(Math.atan2(y, x)) + 360) / 5;
    // One picture shows a side well from about 35 degrees either way
    for (let k = -7; k <= 7; k++) seen[Math.round(at + k + 72) % 72] = 1;
  }
  return seen.reduce((a, b) => a + b, 0) * 5;
}

/**
 * Focus mode, 3D side. Starts from the surface under the picked pixels, finds the flat surface the
 * item rests on, and follows the item's own skin all the way round without stepping onto it.
 */
function isolateItem(
  mesh: RawMesh,
  view: FusionView,
  views: FusionView[],
  closeAll: boolean,
  mask: { width: number; height: number; data: Uint8Array },
  up: THREE.Vector3,
  cams: THREE.Vector3[],
  focus: number,
  voxel: number
): { mesh: RawMesh; centre: THREE.Vector3; radius: number; up: THREE.Vector3 | null } | null {
  const { pos, ghost, tri } = mesh;
  const nv = ghost.length;
  const { r, cam, w, h, dist, tanX, tanY } = view;
  // Keep away from the outline, where depth is least certain
  const rim = Math.max(1, Math.round(Math.max(mask.width, mask.height) / 130));
  const inside = (u: number, t: number): boolean => {
    const x = Math.round((u / (w - 1)) * (mask.width - 1));
    const y = Math.round((t / (h - 1)) * (mask.height - 1));
    for (const [i, j] of [[0, 0], [rim, 0], [-rim, 0], [0, rim], [0, -rim]]) {
      const X = x + i;
      const Y = y + j;
      if (X < 0 || Y < 0 || X >= mask.width || Y >= mask.height || !mask.data[Y * mask.width + X]) return false;
    }
    return true;
  };
  const seeds: number[] = [];
  const isSeed = new Uint8Array(nv);
  for (let i = 0; i < nv; i++) {
    if (ghost[i]) continue;
    const x = pos[i * 3] - cam.x;
    const y = pos[i * 3 + 1] - cam.y;
    const z = pos[i * 3 + 2] - cam.z;
    const cz = -(r[6] * x + r[7] * y + r[8] * z);
    if (cz < 0.1) continue;
    const u = ((r[0] * x + r[1] * y + r[2] * z) / (cz * tanX) + 1) * 0.5 * (w - 1);
    const t = (1 - (r[3] * x + r[4] * y + r[5] * z) / (cz * tanY)) * 0.5 * (h - 1);
    if (u < 1 || t < 1 || u > w - 2 || t > h - 2 || !inside(u, t)) continue;
    if (Math.abs(dist[Math.round(t) * w + Math.round(u)] - cz) > Math.max(0.03 * cz, 3 * voxel)) continue;
    seeds.push(i);
    isSeed[i] = 1;
  }
  if (seeds.length < 40) return null;

  const med = (c: number) => percentile(seeds.map((i) => pos[i * 3 + c]), 0.5);
  const centre = new THREE.Vector3(med(0), med(1), med(2));
  const from = (i: number) => Math.hypot(pos[i * 3] - centre.x, pos[i * 3 + 1] - centre.y, pos[i * 3 + 2] - centre.z);
  const size = Math.max(6 * voxel, percentile(seeds.map(from), 0.92));

  const adjStart = new Int32Array(nv + 1);
  for (let i = 0; i < tri.length; i++) adjStart[tri[i] + 1] += 2;
  for (let i = 0; i < nv; i++) adjStart[i + 1] += adjStart[i];
  const adj = new Int32Array(adjStart[nv]);
  const fillAt = adjStart.slice(0, nv);
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = tri[t + e];
      adj[fillAt[a]++] = tri[t + ((e + 1) % 3)];
      adj[fillAt[a]++] = tri[t + ((e + 2) % 3)];
    }

  const planes: { n: THREE.Vector3; d: number }[] = [];
  const cut = Math.max(1.6 * voxel, focus * 0.007);
  const limit = size * 2.6;
  const height = (i: number, p: { n: THREE.Vector3; d: number }) =>
    pos[i * 3] * p.n.x + pos[i * 3 + 1] * p.n.y + pos[i * 3 + 2] * p.n.z - p.d;

  const follow = (): { on: Uint8Array; list: number[]; edge: number } => {
    const on = new Uint8Array(nv);
    const ok = (i: number) => {
      const s = from(i);
      return s < limit && (!ghost[i] || s < size * 1.4) && planes.every((p) => height(i, p) > cut);
    };
    const list = seeds.filter((i) => from(i) < size * 1.6 && ok(i));
    for (const i of list) on[i] = 1;
    let edge = 0;
    for (let q = 0; q < list.length; q++) {
      const i = list[q];
      if (from(i) > limit * 0.93) edge++;
      for (let k = adjStart[i]; k < adjStart[i + 1]; k++) {
        const j = adj[k];
        if (!on[j] && ok(j)) {
          on[j] = 1;
          list.push(j);
        }
      }
    }
    return { on, list, edge };
  };

  // Up to three flat surfaces may need cutting away: the table, then perhaps a wall or a box behind it
  let found = follow();
  let seedState = 11;
  const rnd = () => ((seedState = (seedState * 16807) % 2147483647) - 1) / 2147483646;
  for (let round = 0; round < 3; round++) {
    const pool: number[] = [];
    if (round === 0) {
      for (let i = 0; i < nv; i++) if (!isSeed[i] && !ghost[i] && from(i) < size * 2.4) pool.push(i);
    } else {
      if (found.edge < 12) break;
      for (const i of found.list) if (!isSeed[i] && !ghost[i]) pool.push(i);
    }
    if (pool.length < 80) break;
    const test = Array.from({ length: Math.min(900, pool.length) }, () => pool[(rnd() * pool.length) | 0]);
    const some = Array.from({ length: Math.min(300, seeds.length) }, () => seeds[(rnd() * seeds.length) | 0]);
    const tol = Math.max(1.5 * voxel, focus * 0.008);
    const P = [0, 1, 2].map(() => new THREE.Vector3());
    const n = new THREE.Vector3();
    let best: { n: THREE.Vector3; d: number } | null = null;
    let most = 0;
    for (let k = 0; k < 600; k++) {
      for (const p of P) p.fromArray(pos, pool[(rnd() * pool.length) | 0] * 3);
      n.subVectors(P[1], P[0]).cross(P[2].clone().sub(P[0]));
      if (n.length() < size * size * 0.04) continue;
      n.normalize();
      if (n.dot(cams[0]) - n.dot(P[0]) < 0) n.negate();
      const d = n.dot(P[0]);
      if (cams.filter((c) => n.dot(c) > d).length < cams.length * 0.9) continue;
      const p = { n, d };
      let above = 0;
      for (const i of some) if (height(i, p) > cut) above++;
      if (above < some.length * 0.7) continue;
      let c = 0;
      for (const i of test) if (Math.abs(height(i, p)) < tol) c++;
      // The resting surface faces up and touches the item, unlike a wall somewhere behind it
      const low = percentile(some.map((i) => height(i, p)), 0.04);
      const score = (c / test.length) * (0.35 + 0.65 * Math.max(0, n.dot(up))) * (low < size * 0.35 ? 1 : 0.45);
      if (score > most && c > test.length * 0.12) {
        most = score;
        best = { n: n.clone(), d };
      }
    }
    if (!best) break;
    planes.push(best);
    found = follow();
  }
  if (found.list.length < Math.max(60, seeds.length * 0.35)) return null;

  // Depth maps round off the corner where item meets table, leaving a collar of tabletop on it. Follow
  // that collar up from the table while it looks like the table and slopes like a ramp.
  const shaved = new Uint8Array(nv);
  const floor = planes[0];
  let tall = 0;
  if (floor) {
    tall = percentile(found.list.map((i) => height(i, floor)), 0.97);
    const nor = vertexNormals(pos, tri);
    const colour = (i: number): [number, number, number] | null => {
      const sum = [0, 0, 0];
      let n = 0;
      for (const v of views) {
        const x = pos[i * 3] - v.cam.x;
        const y = pos[i * 3 + 1] - v.cam.y;
        const z = pos[i * 3 + 2] - v.cam.z;
        const cz = -(v.r[6] * x + v.r[7] * y + v.r[8] * z);
        if (cz < 0.1) continue;
        const u = ((v.r[0] * x + v.r[1] * y + v.r[2] * z) / (cz * v.tanX) + 1) * 0.5 * (v.w - 1);
        const t = (1 - (v.r[3] * x + v.r[4] * y + v.r[5] * z) / (cz * v.tanY)) * 0.5 * (v.h - 1);
        if (u < 1 || t < 1 || u > v.w - 2 || t > v.h - 2) continue;
        const p = Math.round(t) * v.w + Math.round(u);
        if (Math.abs(v.dist[p] - cz) > 0.03 * cz) continue;
        for (let c = 0; c < 3; c++) sum[c] += v.low[p * 3 + c];
        n++;
      }
      return n ? [sum[0] / n, sum[1] / n, sum[2] / n] : null;
    };
    const typical = (list: number[]): number[][] => {
      const step = Math.max(1, Math.floor(list.length / 160));
      return list.filter((_, k) => k % step === 0).map(colour).filter((c) => c !== null);
    };
    const nearTable: number[] = [];
    for (let i = 0; i < nv; i++) if (!found.on[i] && !ghost[i] && from(i) < size * 2 && Math.abs(height(i, floor)) < cut) nearTable.push(i);
    const table = typical(nearTable);
    const own = typical(found.list.filter((i) => isSeed[i] && height(i, floor) > tall * 0.4));
    if (table.length > 12 && own.length > 12) {
      const gap = (c: number[], set: number[][]) => percentile(set.map((o) => Math.hypot(c[0] - o[0], c[1] - o[1], c[2] - o[2])), 0.15);
      const tableLike = (i: number) => {
        const c = colour(i);
        return c !== null && gap(c, table) < gap(c, own) * 0.75;
      };
      const queue = found.list.filter((i) => height(i, floor) < cut * 2 && tableLike(i));
      for (const i of queue) shaved[i] = 1;
      for (let q = 0; q < queue.length; q++)
        for (let k = adjStart[queue[q]]; k < adjStart[queue[q] + 1]; k++) {
          const j = adj[k];
          if (shaved[j] || !found.on[j] || height(j, floor) > tall * 0.3) continue;
          const slope = nor[j * 3] * floor.n.x + nor[j * 3 + 1] * floor.n.y + nor[j * 3 + 2] * floor.n.z;
          if (slope < 0.3 || !tableLike(j)) continue;
          shaved[j] = 1;
          queue.push(j);
        }
      if (queue.length > found.list.length * 0.4) shaved.fill(0);
    }
  }

  // Cut exactly along the table line, through triangles, so the edge is straight and not a saw blade
  const extra: number[] = [];
  const extraGhost: number[] = [];
  const cutAt = new Map<number, number>();
  const above = (i: number) => {
    const h = Math.min(...planes.map((p) => height(i, p))) - cut;
    return shaved[i] ? Math.min(h, -cut * 0.5) : h;
  };
  const keepsV = (i: number) => found.on[i] === 1 && !shaved[i];
  const between = (a: number, b: number): number => {
    const k = a < b ? a * nv + b : b * nv + a;
    let id = cutAt.get(k);
    if (id === undefined) {
      const ha = above(a);
      const hb = above(b);
      const f = Math.max(0.05, Math.min(0.95, ha / (ha - hb)));
      id = nv + extraGhost.length;
      for (let c = 0; c < 3; c++) extra.push(pos[a * 3 + c] + (pos[b * 3 + c] - pos[a * 3 + c]) * f);
      extraGhost.push(0);
      cutAt.set(k, id);
    }
    return id;
  };
  let out: number[] = [];
  for (let t = 0; t < tri.length; t += 3) {
    const v = [tri[t], tri[t + 1], tri[t + 2]];
    const inn = v.map(keepsV);
    const n = inn.filter(Boolean).length;
    if (n === 3) out.push(...v);
    else if (n > 0 && planes.length > 0 && v.every((i, k) => inn[k] || above(i) <= 0)) {
      const poly: number[] = [];
      for (let e = 0; e < 3; e++) {
        const f = (e + 1) % 3;
        if (inn[e]) poly.push(v[e]);
        if (inn[e] !== inn[f]) poly.push(inn[e] ? between(v[e], v[f]) : between(v[f], v[e]));
      }
      for (let k = 2; k < poly.length; k++) out.push(poly[0], poly[k - 1], poly[k]);
    }
  }
  const total = nv + extraGhost.length;
  const allPos = new Float32Array(total * 3);
  allPos.set(pos);
  allPos.set(extra, nv * 3);
  const allGhost = new Uint8Array(total);
  allGhost.set(ghost);
  out = Array.from(dropStrands(Uint32Array.from(out), total, 2));

  // Only the main piece; specks left beside it are not the item
  const parent = new Int32Array(total).map((_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) a = parent[a] = parent[parent[a]];
    return a;
  };
  for (let t = 0; t < out.length; t += 3) {
    parent[find(out[t + 1])] = find(out[t]);
    parent[find(out[t + 2])] = find(out[t]);
  }
  const faces = new Map<number, number>();
  for (let t = 0; t < out.length; t += 3) faces.set(find(out[t]), (faces.get(find(out[t])) ?? 0) + 1);
  const most = Math.max(0, ...faces.values());
  if (most < 60) return null;
  const kept: number[] = [];
  for (let t = 0; t < out.length; t += 3) if (faces.get(find(out[t]))! >= most * 0.2) kept.push(out[t], out[t + 1], out[t + 2]);

  // The cut edge drops straight down onto the table, so nothing floats
  const isRim = (i: number) => i >= nv;
  if (floor)
    for (let i = nv; i < total; i++) {
      const h = allPos[i * 3] * floor.n.x + allPos[i * 3 + 1] * floor.n.y + allPos[i * 3 + 2] * floor.n.z - floor.d;
      if (h > Math.max(cut * 3, tall * 0.32)) continue;
      allPos[i * 3] -= floor.n.x * h;
      allPos[i * 3 + 1] -= floor.n.y * h;
      allPos[i * 3 + 2] -= floor.n.z * h;
    }
  const box = new THREE.Box3();
  const p = new THREE.Vector3();
  for (const i of kept) box.expandByPoint(p.fromArray(allPos, i * 3));
  const whole = cleanMesh({ pos: allPos, ghost: allGhost, tri: Uint32Array.from(kept) }, 40, (loop) =>
    closeAll || loop.filter(isRim).length > loop.length * 0.6
  );
  const mid = box.getCenter(new THREE.Vector3());
  return { mesh: whole, centre: mid, radius: box.getSize(p).length() / 2, up: floor?.n ?? null };
}

/**
 * The way up that sets down an item that was turned by hand, as there was no floor under it: upright or level along the
 * axis of a round one, and square on a flat side of any other.
 */
function setDown(up: THREE.Vector3, axis: [number, number, number] | null, sides: [number, number, number][], box: boolean): THREE.Vector3 {
  if (axis) {
    const a = new THREE.Vector3(...axis).normalize();
    const along = a.dot(up);
    if (Math.abs(along) > 0.7) return a.multiplyScalar(Math.sign(along));
    return up.clone().addScaledVector(a, -along).normalize();
  }
  let best = up;
  // A box always stands on one of its sides, anything else only when it nearly does already
  let most = box ? 0.5 : 0.8;
  for (const side of sides) {
    const s = new THREE.Vector3(...side);
    const d = s.dot(up);
    if (Math.abs(d) <= most) continue;
    most = Math.abs(d);
    best = s.multiplyScalar(Math.sign(d));
  }
  return best;
}

/** Without the crumbs beside the largest piece */
function mainPiece(tri: Uint32Array, nv: number): Uint32Array {
  const top = Int32Array.from({ length: nv }, (_, i) => i);
  const find = (a: number): number => {
    while (top[a] !== a) a = top[a] = top[top[a]];
    return a;
  };
  for (let t = 0; t < tri.length; t += 3) {
    top[find(tri[t + 1])] = find(tri[t]);
    top[find(tri[t + 2])] = find(tri[t]);
  }
  const faces = new Map<number, number>();
  for (let t = 0; t < tri.length; t += 3) faces.set(find(tri[t]), (faces.get(find(tri[t])) ?? 0) + 1);
  const most = Math.max(...faces.values());
  const main = [...faces].find((f) => f[1] === most)![0];
  const keep: number[] = [];
  for (let t = 0; t < tri.length; t += 3) if (find(tri[t]) === main) keep.push(tri[t], tri[t + 1], tri[t + 2]);
  return Uint32Array.from(keep);
}

/** Taubin smoothing (shrink-free) inside, plain smoothing along open edges to remove raggedness. */
function smoothMesh(mesh: RawMesh, iterations: number): void {
  const { pos, tri } = mesh;
  const nv = mesh.ghost.length;
  const edgeSeen = new Map<number, number>();
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = tri[t + e];
      const b = tri[t + ((e + 1) % 3)];
      const key = a < b ? a * nv + b : b * nv + a;
      edgeSeen.set(key, (edgeSeen.get(key) ?? 0) + 1);
    }
  const boundary = new Uint8Array(nv);
  const ea = new Uint32Array(edgeSeen.size);
  const eb = new Uint32Array(edgeSeen.size);
  const open = new Uint8Array(edgeSeen.size);
  let n = 0;
  for (const [key, c] of edgeSeen) {
    ea[n] = Math.floor(key / nv);
    eb[n] = key - ea[n] * nv;
    if (c === 1) {
      open[n] = 1;
      boundary[ea[n]] = 1;
      boundary[eb[n]] = 1;
    }
    n++;
  }
  const sum = new Float32Array(nv * 3);
  const cnt = new Float32Array(nv);
  const relax = (lambda: number, boundaryOnly: boolean) => {
    sum.fill(0);
    cnt.fill(0);
    for (let e = 0; e < n; e++) {
      const a = ea[e];
      const b = eb[e];
      for (let s = 0; s < 2; s++) {
        const p = s ? b : a;
        const q = s ? a : b;
        // Open-edge vertices follow only their neighbours along that edge
        if (boundary[p] ? !open[e] : boundaryOnly) continue;
        sum[p * 3] += pos[q * 3];
        sum[p * 3 + 1] += pos[q * 3 + 1];
        sum[p * 3 + 2] += pos[q * 3 + 2];
        cnt[p]++;
      }
    }
    for (let i = 0; i < nv; i++) {
      if (cnt[i] === 0) continue;
      for (let c = 0; c < 3; c++) pos[i * 3 + c] += lambda * (sum[i * 3 + c] / cnt[i] - pos[i * 3 + c]);
    }
  };
  for (let k = 0; k < iterations; k++) {
    relax(0.5, false);
    relax(-0.53, false);
  }
  for (let k = 0; k < 8; k++) relax(0.5, true);
}

/**
 * Plain surfaces give the pictures nothing to be matched by, and come out like gravel. Gravel is rough everywhere, while an
 * edge or raised print is a clean line with calm surface beside it: only the gravel is smoothed.
 */
function calmGravel(mesh: RawMesh): void {
  const { pos, tri } = mesh;
  const nv = mesh.ghost.length;
  const nt = tri.length / 3;
  const face = new Float32Array(nt * 3);
  for (let t = 0; t < nt; t++) {
    const [a, b, c] = [tri[t * 3] * 3, tri[t * 3 + 1] * 3, tri[t * 3 + 2] * 3];
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    for (let k = 0; k < 3; k++) face[t * 3 + k] = n[k] / l;
  }
  // How far the faces round each spot point different ways
  const mean = new Float32Array(nv * 3);
  const cnt = new Float32Array(nv);
  for (let t = 0; t < nt; t++)
    for (let e = 0; e < 3; e++) {
      const i = tri[t * 3 + e];
      cnt[i]++;
      for (let k = 0; k < 3; k++) mean[i * 3 + k] += face[t * 3 + k];
    }
  let rough = new Float32Array(nv);
  for (let i = 0; i < nv; i++) if (cnt[i]) rough[i] = 1 - Math.hypot(mean[i * 3], mean[i * 3 + 1], mean[i * 3 + 2]) / cnt[i];
  const spread = (src: Float32Array): Float32Array<ArrayBuffer> => {
    const sum = new Float32Array(nv);
    const n = new Float32Array(nv);
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tri[t + e], b = tri[t + ((e + 1) % 3)];
        sum[a] += src[b];
        sum[b] += src[a];
        n[a]++;
        n[b]++;
      }
    return sum.map((v, i) => (n[i] ? (v / n[i] + src[i]) / 2 : src[i]));
  };
  // A line of edge is thinned out by the calm around it, gravel is not. Square root so a few spikes do not make a patch
  rough = rough.map((v) => Math.sqrt(Math.max(0, v)));
  for (let k = 0; k < 14; k++) rough = spread(rough);
  const much = rough.map((v, i) => (mesh.ghost[i] === CAP ? 0 : Math.max(0, Math.min(1, (v - 0.06) / 0.08))));
  const sum = new Float32Array(nv * 3);
  for (let round = 0; round < 240; round++) {
    // One step in and a slightly bigger one out, so it gets smoother without getting smaller
    const step = round % 2 ? -0.51 : 0.5;
    sum.fill(0);
    cnt.fill(0);
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tri[t + e], b = tri[t + ((e + 1) % 3)];
        for (let k = 0; k < 3; k++) {
          sum[a * 3 + k] += pos[b * 3 + k];
          sum[b * 3 + k] += pos[a * 3 + k];
        }
        cnt[a]++;
        cnt[b]++;
      }
    for (let i = 0; i < nv; i++) if (much[i] > 0 && cnt[i]) for (let k = 0; k < 3; k++) pos[i * 3 + k] += much[i] * step * (sum[i * 3 + k] / cnt[i] - pos[i * 3 + k]);
  }
}

function vertexNormals(pos: Float32Array, tri: Uint32Array): Float32Array {
  const nor = new Float32Array(pos.length);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3;
    const b = tri[t + 1] * 3;
    const c = tri[t + 2] * 3;
    const ux = pos[b] - pos[a];
    const uy = pos[b + 1] - pos[a + 1];
    const uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a];
    const vy = pos[c + 1] - pos[a + 1];
    const vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const q of [a, b, c]) {
      nor[q] += nx;
      nor[q + 1] += ny;
      nor[q + 2] += nz;
    }
  }
  for (let i = 0; i < nor.length; i += 3) {
    const l = Math.hypot(nor[i], nor[i + 1], nor[i + 2]) || 1;
    nor[i] /= l;
    nor[i + 1] /= l;
    nor[i + 2] /= l;
  }
  return nor;
}

/** Distance of the finished surface itself as seen by a view, 0 where nothing is */
function surfaceDistance(view: FusionView, pos: Float32Array, tri: Uint32Array, scratch: Float32Array): Float32Array {
  const { w, h, r, cam, tanX, tanY } = view;
  const out = new Float32Array(w * h);
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i] - cam.x;
    const y = pos[i + 1] - cam.y;
    const z = pos[i + 2] - cam.z;
    const cz = -(r[6] * x + r[7] * y + r[8] * z);
    scratch[i] = ((r[0] * x + r[1] * y + r[2] * z) / (cz * tanX) + 1) * 0.5 * (w - 1);
    scratch[i + 1] = (1 - (r[3] * x + r[4] * y + r[5] * z) / (cz * tanY)) * 0.5 * (h - 1);
    scratch[i + 2] = cz;
  }
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3;
    const b = tri[t + 1] * 3;
    const c = tri[t + 2] * 3;
    const za = scratch[a + 2];
    const zb = scratch[b + 2];
    const zc = scratch[c + 2];
    if (za < 0.1 || zb < 0.1 || zc < 0.1) continue;
    const ax = scratch[a];
    const ay = scratch[a + 1];
    const ex = scratch[b] - ax;
    const ey = scratch[b + 1] - ay;
    const fx = scratch[c] - ax;
    const fy = scratch[c + 1] - ay;
    const area = ex * fy - ey * fx;
    if (Math.abs(area) < 1e-9) continue;
    const x0 = Math.max(0, Math.ceil(ax + Math.min(0, ex, fx)));
    const x1 = Math.min(w - 1, Math.floor(ax + Math.max(0, ex, fx)));
    const y0 = Math.max(0, Math.ceil(ay + Math.min(0, ey, fy)));
    const y1 = Math.min(h - 1, Math.floor(ay + Math.max(0, ey, fy)));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const m = ((x - ax) * fy - (y - ay) * fx) / area;
        const n = (ex * (y - ay) - ey * (x - ax)) / area;
        if (m < -1e-4 || n < -1e-4 || m + n > 1.0001) continue;
        const z = za + m * (zb - za) + n * (zc - za);
        const p = y * w + x;
        if (!out[p] || z < out[p]) out[p] = z;
      }
  }
  return out;
}

/** How far each pixel is from the nearest outline (a jump in distance), in pixels up to `reach` */
function outlineDistance(w: number, h: number, maps: Float32Array[], reach: number, jump: number): Float32Array {
  const out = new Float32Array(w * h).fill(reach);
  for (const d of maps)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        for (const q of [x + 1 < w ? p + 1 : -1, y + 1 < h ? p + w : -1]) {
          if (q < 0 || (!d[p] && !d[q])) continue;
          if (!d[p] || !d[q] || Math.abs(d[p] - d[q]) > Math.max(jump, Math.min(d[p], d[q]) * EDGE_STEP)) out[p] = out[q] = 0;
        }
      }
  const D = 1.4;
  for (let y = 1; y < h; y++)
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      out[p] = Math.min(out[p], out[p - 1] + 1, out[p - w] + 1, out[p - w - 1] + D, out[p - w + 1] + D);
    }
  for (let y = h - 2; y >= 0; y--)
    for (let x = w - 2; x > 0; x--) {
      const p = y * w + x;
      out[p] = Math.min(out[p], out[p + 1] + 1, out[p + w] + 1, out[p + w + 1] + D, out[p + w - 1] + D);
    }
  return out;
}

/** Normals averaged over the neighbourhood: small dents must not decide which photo is used */
function calmNormals(nor: Float32Array, tri: Uint32Array, rounds: number): Float32Array {
  let from = nor.slice();
  let to = new Float32Array(nor.length);
  for (let it = 0; it < rounds; it++) {
    to.set(from);
    for (let t = 0; t < tri.length; t += 3)
      for (let c = 0; c < 3; c++) {
        const a = tri[t] * 3 + c;
        const b = tri[t + 1] * 3 + c;
        const d = tri[t + 2] * 3 + c;
        const sum = from[a] + from[b] + from[d];
        to[a] += sum;
        to[b] += sum;
        to[d] += sum;
      }
    for (let i = 0; i < to.length; i += 3) {
      const l = Math.hypot(to[i], to[i + 1], to[i + 2]) || 1;
      to[i] /= l;
      to[i + 1] /= l;
      to[i + 2] /= l;
    }
    [from, to] = [to, from];
  }
  return from;
}

/** Cost of drawing a triangle from a photo that does not show it */
const UNSEEN = 20;

/**
 * Picks one photo per triangle so that good photos win AND patches stay large. Solved from coarse to
 * fine: neighbouring triangles are paired up again and again, whole clumps choose first, then their
 * parts may still change their mind. `seam` is how visible a border between two photos would be.
 */
function choosePhotos(
  cost: Float32Array,
  nViews: number,
  adj: Int32Array,
  stick: number,
  seam: (t: number, e: number, k: number, l: number) => number
): Int16Array {
  const nt = adj.length / 3;
  interface Level {
    n: number;
    cost: Float32Array;
    /** Neighbours of clump i: at[i]..at[i+1] in `to`, with the length of the shared border */
    at: Int32Array;
    to: Int32Array;
    len: Float32Array;
    up?: Int32Array;
  }
  const at0 = new Int32Array(nt + 1);
  for (let t = 0; t < nt; t++) at0[t + 1] = t * 3 + 3;
  const levels: Level[] = [{ n: nt, cost, at: at0, to: adj, len: new Float32Array(nt * 3).fill(1) }];
  while (levels.length < 9 && levels[levels.length - 1].n > 400) {
    const L = levels[levels.length - 1];
    const up = new Int32Array(L.n).fill(-1);
    let n = 0;
    for (let i = 0; i < L.n; i++) {
      if (up[i] >= 0) continue;
      let mate = -1;
      let most = 0;
      for (let q = L.at[i]; q < L.at[i + 1]; q++)
        if (L.to[q] >= 0 && L.to[q] !== i && up[L.to[q]] < 0 && L.len[q] > most) {
          most = L.len[q];
          mate = L.to[q];
        }
      up[i] = n;
      if (mate >= 0) up[mate] = n;
      n++;
    }
    if (n > L.n * 0.9) break;
    const sum = new Float32Array(n * nViews);
    const members: number[][] = Array.from({ length: n }, () => []);
    for (let i = 0; i < L.n; i++) {
      members[up[i]].push(i);
      for (let k = 0; k < nViews; k++) sum[up[i] * nViews + k] += L.cost[i * nViews + k];
    }
    const at = new Int32Array(n + 1);
    const to: number[] = [];
    const len: number[] = [];
    for (let i = 0; i < n; i++) {
      const start = to.length;
      for (const m of members[i])
        for (let q = L.at[m]; q < L.at[m + 1]; q++) {
          if (L.to[q] < 0 || up[L.to[q]] === i) continue;
          const j = up[L.to[q]];
          let s = start;
          while (s < to.length && to[s] !== j) s++;
          if (s === to.length) {
            to.push(j);
            len.push(0);
          }
          len[s] += L.len[q];
        }
      at[i + 1] = to.length;
    }
    L.up = up;
    levels.push({ n, cost: sum, at, to: Int32Array.from(to), len: Float32Array.from(len) });
  }

  let label = new Int16Array(0);
  for (let lv = levels.length - 1; lv >= 0; lv--) {
    const L = levels[lv];
    const own = new Int16Array(L.n);
    for (let i = 0; i < L.n; i++) {
      if (L.up) own[i] = label[L.up[i]];
      else
        for (let k = 1; k < nViews; k++) if (L.cost[i * nViews + k] < L.cost[i * nViews + own[i]]) own[i] = k;
    }
    label = own;
    for (let it = 0; it < 12; it++) {
      let moved = 0;
      for (let s = 0; s < L.n; s++) {
        const i = it % 2 ? L.n - 1 - s : s;
        let best = label[i];
        let least = Infinity;
        for (let k = 0; k < nViews; k++) {
          let en = L.cost[i * nViews + k] + (k === label[i] ? -1e-4 : 0);
          for (let q = L.at[i]; q < L.at[i + 1] && en < least; q++) {
            const l = L.to[q] < 0 ? k : label[L.to[q]];
            if (l !== k) en += stick * (lv ? 0.7 * L.len[q] : seam(i, q - L.at[i], k, l));
          }
          if (en < least) {
            least = en;
            best = k;
          }
        }
        if (best !== label[i]) {
          label[i] = best;
          moved++;
        }
      }
      if (moved < L.n * 0.001) break;
    }
  }
  return label;
}

const empty = (): CombinedBuiltGeometryData => ({
  width: 0,
  height: 0,
  positions: new Float32Array(0),
  normals: new Float32Array(0),
  uvs: new Float32Array(0),
  colors: new Float32Array(0),
  depthColors: new Float32Array(0),
  indices: new Uint32Array(0),
  pointCount: 0,
  triangleCount: 0,
  diffusedDepth: new Float32Array(0),
  viewGroups: [],
});

/** The most recent surface built in the background, reused only for exactly the same views and settings */
let prebuilt: { frames: DepthFrame[]; key: string; geometry: CombinedBuiltGeometryData } | null = null;
const settingsKey = (s: FuseSettings) =>
  [s.depthScale, s.diffusionPasses, s.edgeThreshold, s.invertDepth, s.fillHoles !== false, s.fillHoleStrength ?? 0.45, s.trimBackground !== false, s.itemOnly !== false].join('|');

export function rememberFusedSurface(frames: DepthFrame[], settings: FuseSettings, geometry: CombinedBuiltGeometryData): void {
  prebuilt = { frames: frames.slice(), key: settingsKey(settings), geometry };
}

export function recallFusedSurface(frames: DepthFrame[], settings: FuseSettings): CombinedBuiltGeometryData | null {
  return prebuilt &&
    prebuilt.key === settingsKey(settings) &&
    prebuilt.frames.length === frames.length &&
    prebuilt.frames.every((f, i) => f === frames[i])
    ? prebuilt.geometry
    : null;
}

export function fuseSurface(
  frames: DepthFrame[],
  settings: FuseSettings,
  linearColors: boolean
): CombinedBuiltGeometryData {
  const fill = settings.fillHoles !== false;
  const strength = settings.fillHoleStrength ?? 0.45;
  const views = frames.map((f) => prepareView(f, settings));
  const gap = agreeOnDepth(views);
  bandPerDepth = Math.max(0.018, Math.min(0.045, gap * 2.5));
  const picked = settings.itemOnly !== false && !frames[0].scanItem ? frames.findIndex((f) => f.focusMask) : -1;
  // Guessing the background behind objects is pointless work when the background is about to be dropped
  for (const v of views) finishView(v, fill && picked < 0);

  // Focus distance = what the cameras point at. Far clutter has almost no parallax, so its depth is
  // noise; past this limit it only ever rendered as shredded streaks.
  const centre: number[] = [];
  const footprint: number[] = [];
  for (const v of views) {
    for (let y = Math.floor(v.h * 0.25); y < v.h * 0.75; y += 6)
      for (let x = Math.floor(v.w * 0.25); x < v.w * 0.75; x += 6) centre.push(v.dist[y * v.w + x]);
    footprint.push((2 * v.tanX) / (v.w - 1));
  }
  const focus = percentile(centre, 0.5);
  const room = frames[0].wholeRoom === true;
  roomyBlocks = room ? 26000 : MAX_BLOCKS;
  const far = focus * (room ? 6 : 2.4);
  const spot = frames[0].scanItem;
  let voxel = Math.max(0.0045, focus * 1.7 * percentile(footprint, 0.5));

  const close = fill ? Math.round(16 + strength * 90) : 6;
  const build = (start: number, within?: { centre: THREE.Vector3; radius: number }): RawMesh | null => {
    let vol: Volume | null = null;
    let v = start;
    for (let tries = 0; tries < 14 && !vol; tries++) {
      vol = allocateBlocks(views, v, far, within);
      if (!vol) v *= 1.22;
    }
    if (!vol || vol.count === 0) return null;
    integrate(vol, views, far);
    voxel = vol.voxel;
    return cleanMesh(cullBuriedFill(extractSurface(vol), views, focus), close);
  };

  let mesh: RawMesh | null = null;
  let item: CombinedBuiltGeometryData['item'];
  let standing: THREE.Vector3 | null = null;
  // Screen-up and "towards the camera", averaged over all views, point roughly away from the floor
  const upGuess = new THREE.Vector3();
  for (const v of views) upGuess.add(new THREE.Vector3(v.r[3] + 0.6 * v.r[6], v.r[4] + 0.6 * v.r[7], v.r[5] + 0.6 * v.r[8]));
  upGuess.normalize();
  if (picked >= 0) {
    const axis = (k: number) => new THREE.Vector3(views[picked].r[k], views[picked].r[k + 1], views[picked].r[k + 2]);
    const up = axis(3).add(axis(6).multiplyScalar(0.6)).normalize();
    const cams = views.map((v) => v.cam);
    const lift = (m: RawMesh | null) =>
      m && m.tri.length > 0 ? isolateItem(m, views[picked], views, fill, frames[picked].focusMask!, up, cams, focus, voxel) : null;
    // First a quick rough pass to learn where the item is, then all the detail goes into just that spot
    const fine = voxel;
    const rough = lift(build(voxel * 1.6));
    if (rough) {
      const sharp = lift(build(Math.max(0.0035, Math.min(fine * 0.75, rough.radius / 45)), { centre: rough.centre, radius: rough.radius * 1.3 }));
      mesh = (sharp ?? rough).mesh;
      standing = (sharp ?? rough).up ?? rough.up;
    }
    item = mesh ? 'isolated' : 'not-found';
    if (!mesh) {
      voxel = fine;
      if (fill) for (const v of views) addHiddenLayer(v);
    }
  }
  if (!mesh && spot?.turned && frames[0].shadows) {
    // Turned in the hand: seen from everywhere, and the outlines say where it ends
    const sealed = buildSolid(views, frames[0].shadows, frames[0].spots ?? new Float32Array(0), spot.centre, spot.radius);
    if (sealed) {
      mesh = { pos: sealed.pos, tri: mainPiece(sealed.tri, sealed.pos.length / 3), ghost: new Uint8Array(sealed.pos.length / 3) };
      voxel = sealed.voxel;
      item = 'isolated';
      standing = new THREE.Vector3(...spot.up);
    }
  }
  if (!mesh) {
    // Round a scanned thing, show it on a patch of the floor it stands on
    mesh = spot
      ? build(Math.max(0.0035, spot.radius / (views.some((v) => v.detail) ? 85 : 60)), { centre: new THREE.Vector3(...spot.centre), radius: spot.radius * 1.25 })
      : build(voxel);
    if (!mesh) return empty();
    if (spot && settings.itemOnly !== false) {
      // Cut the item out of the smooth build along the floor it stands on, then drop leftover crumbs
      const c = new THREE.Vector3(...spot.centre);
      const up = new THREE.Vector3(...spot.up);
      const above = Math.max(2 * voxel, spot.radius * 0.025);
      const { pos, tri } = mesh;
      const keep: number[] = [];
      const p = new THREE.Vector3();
      const ok = (i: number) => {
        p.fromArray(pos, i * 3);
        const h = spot.allSides ? Infinity : p.dot(up) - spot.floor;
        return h > above && p.sub(c).addScaledVector(up, -p.dot(up)).length() < spot.radius * 1.1;
      };
      const lifted = spot.allSides ? null : liftOffGround(pos, tri, spot, above);
      if (lifted) for (const i of lifted) keep.push(i);
      else for (let t = 0; t < tri.length; t += 3) if (ok(tri[t]) && ok(tri[t + 1]) && ok(tri[t + 2])) keep.push(tri[t], tri[t + 1], tri[t + 2]);
      if (keep.length > 300) {
        // An item is a closed thing: what is open was hidden, against the ground most of all. A joined scan has seen
        // the underside, so there only small openings are left to close
        const span = (loop: number[]): number => new THREE.Box3().setFromPoints(loop.map((i) => new THREE.Vector3().fromArray(pos, i * 3))).getSize(new THREE.Vector3()).length();
        const cut = cleanMesh({ pos, ghost: mesh.ghost, tri: Uint32Array.from(keep) }, close, (loop) => !spot.allSides || span(loop) < spot.radius * 1.3);
        if (cut.tri.length > 300) {
          mesh = cut;
          item = 'isolated';
          standing = up;
        }
      }
    }
    if (settings.trimBackground !== false && !spot && !room) mesh = cleanMesh(trimBackground(mesh, views, focus, voxel), close);
  }
  // Bottles, cups and balls: take the scan's bumps out of what is really round
  if (item === 'isolated') calmGravel(mesh);
  if (item === 'isolated') {
    const round = smoothRound(mesh, voxel, views, (standing ?? upGuess).toArray());
    // Boxes and other things with large flat faces the same way
    if (round === mesh && spot?.turned && frames[0].shadows) {
      const flat = layFlat(mesh, voxel, emptyBy(frames[0].shadows));
      tell(`flat faces ${flat.sides.length}${flat.box ? ', a box' : ''}`);
      mesh = flat.skin;
      if (standing) standing = setDown(standing, null, flat.sides, flat.box);
    } else {
      if (standing && spot?.turned && 'axis' in round) standing = setDown(standing, round.axis, [], false);
      mesh = round;
    }
  }
  const nv = mesh.ghost.length;
  const nt = mesh.tri.length / 3;
  if (nt === 0) return empty();
  const everyCam = views.map((v) => v.cam);
  const upright = standing ?? findUp(mesh, upGuess, everyCam, Math.max(2 * voxel, focus * 0.012));
  const middle = new THREE.Vector3();
  if (item === 'isolated') new THREE.Box3().setFromArray(mesh.pos).getCenter(middle);
  else {
    const look = views.map((v) => v.cam.clone().addScaledVector(new THREE.Vector3(v.r[6], v.r[7], v.r[8]), -focus));
    for (const l of look) middle.addScaledVector(l, 1 / look.length);
  }
  const aroundDeg = degreesAround(everyCam, middle, upright);
  smoothMesh(mesh, item === 'isolated' && !spot ? 9 : 3);
  const { pos, tri } = mesh;
  const nor = vertexNormals(pos, tri);
  const nViews = views.length;

  // An item turned by hand: small slips in following it would show as doubled print
  if (spot?.turned) alignPrint(views, pos, nor);

  // Visibility, sampling position and weight of every vertex in every view
  const vu = new Float32Array(nv * nViews);
  const vv = new Float32Array(nv * nViews);
  const vw = new Float32Array(nv * nViews);
  const calm = calmNormals(nor, tri, 6);
  const scratch = new Float32Array(nv * 3);
  for (let k = 0; k < nViews; k++) {
    const { r, cam, w, h, dist, conf, tanX, tanY } = views[k];
    const skin = surfaceDistance(views[k], pos, tri, scratch);
    // Right at an outline a photo slightly out of place shows what is behind, so stay away from it
    const reach = 0.016 * Math.max(w, h);
    const inside = outlineDistance(w, h, [skin, dist], reach, 4 * voxel);
    for (let i = 0; i < nv; i++) {
      if (mesh.ghost[i] === CAP) continue;
      const x = pos[i * 3] - cam.x;
      const y = pos[i * 3 + 1] - cam.y;
      const z = pos[i * 3 + 2] - cam.z;
      const cz = -(r[6] * x + r[7] * y + r[8] * z);
      if (cz < 0.1) continue;
      const u = ((r[0] * x + r[1] * y + r[2] * z) / (cz * tanX) + 1) * 0.5 * (w - 1);
      const t = (1 - (r[3] * x + r[4] * y + r[5] * z) / (cz * tanY)) * 0.5 * (h - 1);
      vu[k * nv + i] = u;
      vv[k * nv + i] = t;
      if (u < 1 || t < 1 || u > w - 2 || t > h - 2) continue;
      const p = Math.round(t) * w + Math.round(u);
      const len = Math.hypot(x, y, z);
      const cos = -(calm[i * 3] * x + calm[i * 3 + 1] * y + calm[i * 3 + 2] * z) / len;
      if (cos < 0.08) continue;
      if (skin[p] > 0 && cz - skin[p] > Math.max(0.01 * cz, 2 * voxel) / Math.max(0.35, cos)) continue;
      const apart = Math.abs(dist[p] - cz) / Math.max(0.028 * cz, 2.5 * voxel);
      const sure = conf[p] > 0 && apart < 1 ? Math.min(1, conf[p] * 1.6) : apart < 2 ? 0.02 : 0;
      const safe = Math.min(1, inside[p] / reach);
      vw[k * nv + i] = (cos * cos * sure * (0.01 + safe * safe)) / (cz * cz);
    }
  }

  const sample = (img: ArrayLike<number>, w: number, u: number, t: number, c: number): number => {
    const x = u | 0;
    const y = t | 0;
    const fx = u - x;
    const fy = t - y;
    const p = (y * w + x) * 3 + c;
    const q = p + w * 3;
    return (img[p] * (1 - fx) + img[p + 3] * fx) * (1 - fy) + (img[q] * (1 - fx) + img[q + 3] * fx) * fy;
  };

  // A picture from close by shows the same print over more pixels, so it is judged in bigger steps to compare fairly
  const density = views.map((v) => {
    const z: number[] = [];
    for (let y = v.h >> 2; y < (v.h * 3) >> 2; y += 8) for (let x = v.w >> 2; x < (v.w * 3) >> 2; x += 8) if (v.dist[y * v.w + x] < 1e5) z.push(v.dist[y * v.w + x]);
    return z.length ? v.w / v.tanX / percentile(z, 0.4) : 0;
  });
  const usualDensity = percentile(density.filter((d, k) => d > 0 && !frames[k].detail), 0.5);
  const zoom = density.map((d, k) => (frames[k].detail && usualDensity > 0 ? Math.max(1, Math.min(4, Math.round(d / usualDensity))) : 1));

  // Color of every vertex in every photo, a little softened so noise and small shifts cancel
  const tone = spot?.turned ? new Float32Array(nv * nViews * 3) : new Uint8Array(nv * nViews * 3);
  for (let k = 0; k < nViews; k++) {
    const { rgb, w, h } = views[k];
    for (let i = 0; i < nv; i++) {
      const q = k * nv + i;
      if (!(vw[q] > 0)) continue;
      const s = zoom[k];
      const x = Math.max(2 * s, Math.min(w - 1 - 2 * s, Math.round(vu[q])));
      const y = Math.max(2 * s, Math.min(h - 1 - 2 * s, Math.round(vv[q])));
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) sum += rgb[((y + b * s) * w + x + a * s) * 3 + c];
        tone[q * 3 + c] = sum / 25;
      }
    }
  }

  // An item turned by hand was lit differently in every picture: take the light out first
  const even = spot?.turned ? evenLight(views, calm, vw, tone, vu, vv) : null;
  if (even) for (let q = 0; q < tone.length; q++) tone[q] *= even[q];

  // Level exposure / white balance between photos, using surface seen by several of them
  if (nViews > 1 && !even) {
    const step = Math.max(1, Math.floor(nv / 12000));
    const own = new Float64Array(3 * nViews);
    const trust = new Float64Array(nViews);
    for (let it = 0; it < 20; it++) {
      const num = new Float64Array(nViews * 3);
      const den = new Float64Array(nViews);
      for (let i = 0; i < nv; i += step) {
        let seen = 0;
        for (let k = 0; k < nViews; k++) {
          const q = k * nv + i;
          trust[k] = vw[q];
          if (!(vw[q] > 0)) continue;
          seen++;
          for (let c = 0; c < 3; c++) own[k * 3 + c] = Math.log(tone[q * 3 + c] + 6) + Math.log(views[k].gain[c]);
        }
        if (seen < 2) continue;
        // A photo showing something else here (a shine, the background) must not drag the rest along
        const m = [0, 0, 0];
        for (let again = 0; again < 3; again++) {
          let ws = 0;
          m.fill(0);
          const use = (k: number) => trust[k];
          for (let k = 0; k < nViews; k++) {
            if (!(vw[k * nv + i] > 0)) continue;
            ws += use(k);
            for (let c = 0; c < 3; c++) m[c] += use(k) * own[k * 3 + c];
          }
          for (let c = 0; c < 3; c++) m[c] /= ws;
          for (let k = 0; k < nViews; k++) {
            if (!(vw[k * nv + i] > 0)) continue;
            const off = Math.hypot(own[k * 3] - m[0], own[k * 3 + 1] - m[1], own[k * 3 + 2] - m[2]);
            trust[k] = vw[k * nv + i] / (1 + (off / 0.12) ** 2);
          }
        }
        for (let k = 0; k < nViews; k++) {
          if (!(vw[k * nv + i] > 0)) continue;
          den[k] += trust[k];
          for (let c = 0; c < 3; c++) num[k * 3 + c] += trust[k] * (m[c] - own[k * 3 + c]);
        }
      }
      for (let c = 0; c < 3; c++) {
        const lg = views.map((v, k) => Math.log(v.gain[c]) + (den[k] > 0 ? num[k * 3 + c] / den[k] : 0));
        const mean = lg.reduce((a, b) => a + b, 0) / nViews;
        views.forEach((v, k) => (v.gain[c] = Math.exp(Math.max(-0.8, Math.min(0.8, lg[k] - mean)))));
      }
    }
  }

  // Photos that disagree with what most others show at a spot lose their say there
  if (!even) {
    const d2 = new Float64Array(nViews);
    const bright = new Float64Array(nViews);
    for (let i = 0; i < nv; i++) {
      const m = [0, 0, 0];
      d2.fill(0);
      let seen = 0;
      // Start from the middle brightness: shine is brighter and a shadow darker than most photos show
      let n0 = 0;
      for (let k = 0; k < nViews; k++) {
        const q = k * nv + i;
        if (!(vw[q] > 0)) continue;
        bright[n0] = views[k].gain[1] * tone[q * 3 + 1];
        n0++;
      }
      if (n0 >= 3) {
        const mid = percentile(Array.from(bright.subarray(0, n0)), 0.5);
        for (let k = 0; k < nViews; k++) {
          const q = k * nv + i;
          if (vw[q] > 0) d2[k] = 3 * (views[k].gain[1] * tone[q * 3 + 1] - mid) ** 2;
        }
      }
      for (let again = 0; again < 4; again++) {
        let ws = 0;
        const n = [0, 0, 0];
        for (let k = 0; k < nViews; k++) {
          const q = k * nv + i;
          if (!(vw[q] > 0)) continue;
          if (!again) seen++;
          // The square root lets many fair photos outvote a single very good one
          const wt = Math.sqrt(vw[q]) / (1 + d2[k] / 400);
          ws += wt;
          for (let c = 0; c < 3; c++) n[c] += wt * views[k].gain[c] * tone[q * 3 + c];
        }
        if (seen < 3) break;
        for (let c = 0; c < 3; c++) m[c] = n[c] / ws;
        for (let k = 0; k < nViews; k++) {
          const q = k * nv + i;
          if (!(vw[q] > 0)) continue;
          d2[k] = 0;
          for (let c = 0; c < 3; c++) d2[k] += (views[k].gain[c] * tone[q * 3 + c] - m[c]) ** 2;
        }
      }
      if (seen < 3) continue;
      for (let k = 0; k < nViews; k++) vw[k * nv + i] /= 1 + (d2[k] / 900) ** 2;
      // Shine only ever adds light, so the true color is nearer the darker photos; a shadow is rarer and
      // only somewhat darker, so it is dropped more gently
      let best = 0;
      for (let k = 0; k < nViews; k++) best = Math.max(best, vw[k * nv + i]);
      n0 = 0;
      for (let k = 0; k < nViews; k++) {
        const q = k * nv + i;
        if (vw[q] > best * 0.05) bright[n0++] = views[k].gain[1] * tone[q * 3 + 1];
      }
      if (n0 < 3) continue;
      const usual = percentile(Array.from(bright.subarray(0, n0)), 0.35);
      for (let k = 0; k < nViews; k++) {
        const q = k * nv + i;
        if (!(vw[q] > 0)) continue;
        const off = (views[k].gain[1] * tone[q * 3 + 1] - usual) / (usual + 25);
        vw[q] /= 1 + (off / (off > 0 ? 0.07 : 0.18)) ** 2;
      }
    }
  }

  // Sharpness of each photo, judged on the same spots as the others: how much fine contrast it keeps
  const crisp = new Float32Array(nViews).fill(1);
  if (even) preferSharp(views, vw, vu, vv, even);
  else {
    const step = Math.max(1, Math.floor(nv / 30000));
    const ls = new Float64Array(nViews);
    const le = new Float64Array(nViews);
    const contrast = new Float64Array(nViews);
    for (let k = 0; k < nViews; k++) crisp[k] = 0;
    for (let it = 0; it < 8; it++) {
      ls.fill(0);
      le.fill(0);
      for (let i = 0; i < nv; i += step) {
        let ws = 0;
        let m = 0;
        for (let k = 0; k < nViews; k++) {
          const q = k * nv + i;
          contrast[k] = -1;
          if (!(vw[q] > 0)) continue;
          const { rgb, w, gain } = views[k];
          const p = (Math.round(vv[q]) * w + Math.round(vu[q])) * 3 + 1;
          const s = zoom[k] * 3;
          if (p < w * 2 * s || p > rgb.length - w * 2 * s) continue;
          let e = 0;
          for (let b = -1; b <= 1; b++)
            for (let a = -1; a <= 1; a++) {
              const o = p + (b * w + a) * s;
              e += (rgb[o + s] - rgb[o - s]) ** 2 + (rgb[o + w * s] - rgb[o - w * s]) ** 2;
            }
          contrast[k] = Math.log(Math.sqrt(e / 18) * gain[1] + 2) - crisp[k];
          ws += vw[q];
          m += vw[q] * contrast[k];
        }
        if (!(ws > 0)) continue;
        m /= ws;
        // Plain areas say nothing about sharpness
        const telling = Math.max(0, Math.exp(m) - 6);
        for (let k = 0; k < nViews; k++) {
          if (contrast[k] === -1) continue;
          const wt = (vw[k * nv + i] / ws) * telling;
          ls[k] += wt * (contrast[k] - m);
          le[k] += wt;
        }
      }
      for (let k = 0; k < nViews; k++) if (le[k] > 0) crisp[k] += ls[k] / le[k];
    }
    tell('crisp', [...crisp].map((v) => v.toFixed(2)).join(' '));
    const top = percentile([...crisp], 0.9);
    for (let k = 0; k < nViews; k++) crisp[k] = Math.exp(3 * Math.min(0, crisp[k] - top));
    for (let k = 0; k < nViews; k++) for (let i = k * nv; i < (k + 1) * nv; i++) vw[i] *= crisp[k];
  }

  // Blended color per vertex (exports, fallback)
  const base = new Float32Array(nv * 3);
  const has = new Uint8Array(nv);
  for (let i = 0; i < nv; i++) {
    let ws = 0;
    let best = 0;
    for (let k = 0; k < nViews; k++) best = Math.max(best, vw[k * nv + i]);
    if (best > 0) {
      for (let k = 0; k < nViews; k++) {
        const wt = vw[k * nv + i];
        if (wt <= 0) continue;
        const sharp = (wt / best) ** 4;
        ws += sharp;
        const v = views[k];
        for (let c = 0; c < 3; c++) base[i * 3 + c] += sharp * v.gain[c] * (even ? even[(k * nv + i) * 3 + c] : 1) * sample(v.rgb, v.w, vu[k * nv + i], vv[k * nv + i], c);
      }
      for (let c = 0; c < 3; c++) base[i * 3 + c] /= ws;
      has[i] = 1;
      continue;
    }
    // Filled surface: take the continued background color of the view it was hidden from
    for (let k = 0; k < nViews; k++) {
      const v = views[k];
      if (!v.hidden || !v.hiddenRgb) continue;
      const u = vu[k * nv + i];
      const t = vv[k * nv + i];
      if (!(u >= 1 && t >= 1 && u <= v.w - 2 && t <= v.h - 2)) continue;
      const p = Math.round(t) * v.w + Math.round(u);
      if (!(v.hidden[p] > 0)) continue;
      const x = pos[i * 3] - v.cam.x;
      const y = pos[i * 3 + 1] - v.cam.y;
      const z = pos[i * 3 + 2] - v.cam.z;
      const cz = -(v.r[6] * x + v.r[7] * y + v.r[8] * z);
      const wt = 1 / (0.01 + Math.abs(cz - v.hidden[p]));
      ws += wt;
      for (let c = 0; c < 3; c++) base[i * 3 + c] += wt * v.gain[c] * v.hiddenRgb[p * 3 + c];
    }
    if (ws > 0) {
      for (let c = 0; c < 3; c++) base[i * 3 + c] /= ws;
      has[i] = 2;
    }
  }
  // Sides nobody filmed get the item's main color: the one that covers most of it, not a mix of all its colors
  if (mesh.ghost.includes(CAP)) {
    // Told apart by hue, leaving out deep shadow, or the shaded sides of a green bag would vote for black
    const light = (i: number) => base[i * 3] + base[i * 3 + 1] + base[i * 3 + 2];
    const seen: number[] = [];
    for (let i = 0; i < nv; i++) if (has[i] === 1) seen.push(i);
    const least = seen.length ? percentile(seen.map(light), 0.5) * 0.6 : 0;
    const bins = new Map<number, number[]>();
    for (const i of seen) {
      const l = light(i);
      if (l < least) continue;
      const k = Math.min(11, Math.floor((base[i * 3] / (l + 1)) * 12)) * 12 + Math.min(11, Math.floor((base[i * 3 + 1] / (l + 1)) * 12));
      const b = bins.get(k);
      if (b) b.push(i);
      else bins.set(k, [i]);
    }
    let main: number[] = [];
    for (const b of bins.values()) if (b.length > main.length) main = b;
    // Each lid on its own: the side the item stood on gets the main color, any other hole matches its surroundings
    const parent = Int32Array.from({ length: nv }, (_, i) => i);
    const find = (i: number): number => {
      while (parent[i] !== i) i = parent[i] = parent[parent[i]];
      return i;
    };
    const capped = (i: number) => mesh!.ghost[i] === CAP;
    const lids = new Map<number, { down: number; size: number; rim: Set<number> }>();
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) if (capped(tri[t + e]) && capped(tri[t + ((e + 1) % 3)])) parent[find(tri[t + e])] = find(tri[t + ((e + 1) % 3)]);
    for (let t = 0; t < tri.length; t += 3) {
      const own = [tri[t], tri[t + 1], tri[t + 2]];
      const cap = own.find(capped);
      if (cap === undefined) continue;
      const r = find(cap);
      let lid = lids.get(r);
      if (!lid) lids.set(r, (lid = { down: 0, size: 0, rim: new Set() }));
      const [a, b, c] = own.map((i) => new THREE.Vector3().fromArray(pos, i * 3));
      const n = b.sub(a).cross(c.sub(a));
      lid.down -= n.dot(upright);
      lid.size += n.length();
      for (const i of own) if (!capped(i) && has[i] === 1) lid.rim.add(i);
    }
    const typical = (from: number[]) => [0, 1, 2].map((c) => percentile(from.map((i) => base[i * 3 + c]), 0.5));
    const whole = main.length ? typical(main) : null;
    const tones = new Map([...lids].map(([r, l]) => [r, (l.down > 0.5 * l.size || !l.rim.size) && whole ? whole : l.rim.size ? typical([...l.rim]) : whole]));
    for (let i = 0; i < nv; i++) {
      const tone = capped(i) ? tones.get(find(i)) : null;
      if (!tone) continue;
      for (let c = 0; c < 3; c++) base[i * 3 + c] = tone[c];
      has[i] = 3;
    }
  }
  // Anything still uncolored borrows from its neighbours
  for (let it = 0; it < 40; it++) {
    let changed = 0;
    for (let t = 0; t < tri.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tri[t + e];
        const b = tri[t + ((e + 1) % 3)];
        const from = has[a] && !has[b] ? a : has[b] && !has[a] ? b : -1;
        if (from < 0) continue;
        const to = from === a ? b : a;
        for (let c = 0; c < 3; c++) base[to * 3 + c] = base[from * 3 + c];
        has[to] = 3;
        changed++;
      }
    if (!changed) break;
  }

  // One source photo per triangle, in large patches with borders where the photos agree
  const cost = new Float32Array(nt * nViews).fill(UNSEEN);
  const plain = new Uint8Array(nt);
  for (let t = 0; t < nt; t++) {
    const a = tri[t * 3];
    const b = tri[t * 3 + 1];
    const c = tri[t * 3 + 2];
    let best = 0;
    for (let k = 0; k < nViews; k++) best = Math.max(best, Math.min(vw[k * nv + a], vw[k * nv + b], vw[k * nv + c]));
    if (!(best > 0)) {
      plain[t] = 1;
      for (let k = 0; k < nViews; k++) cost[t * nViews + k] = 0;
      continue;
    }
    for (let k = 0; k < nViews; k++) {
      const s = Math.min(vw[k * nv + a], vw[k * nv + b], vw[k * nv + c]);
      if (s > 0) cost[t * nViews + k] = Math.min(5, Math.log(best / s));
    }
  }
  const adj = new Int32Array(nt * 3).fill(-1);
  {
    const seen = new Map<number, number>();
    for (let t = 0; t < nt; t++)
      for (let e = 0; e < 3; e++) {
        const a = tri[t * 3 + e];
        const b = tri[t * 3 + ((e + 1) % 3)];
        const key = a < b ? a * nv + b : b * nv + a;
        const o = seen.get(key);
        if (o === undefined) seen.set(key, t * 3 + e);
        else {
          adj[t * 3 + e] = Math.floor(o / 3);
          adj[o] = t;
        }
      }
  }
  const seam = (t: number, e: number, k: number, l: number): number => {
    let d = 0;
    for (const i of [tri[t * 3 + e], tri[t * 3 + ((e + 1) % 3)]]) {
      const p = k * nv + i;
      const q = l * nv + i;
      if (!(vw[p] > 0 && vw[q] > 0)) d += 40;
      else for (let c = 0; c < 3; c++) d += Math.abs(tone[p * 3 + c] * views[k].gain[c] - tone[q * 3 + c] * views[l].gain[c]);
    }
    return 0.4 + Math.min(2, d / 60);
  };
  // On a hand-turned item the photos agree about brightness, so they can be large, with borders off the print
  const print = even ? printedEdges(tri, base) : null;
  const label = print
    ? layOutPhotos(cost, nViews, adj, UNSEEN, (t, e, k, l) => 3 * (seam(t, e, k, l) + 5 * print[t * 3 + e]))
    : choosePhotos(cost, nViews, adj, 1.2, seam);
  for (let t = 0; t < nt; t++) if (plain[t] || cost[t * nViews + label[t]] >= UNSEEN) label[t] = -1;

  // Emit: vertices are split per photo so each copy carries that photo's texture coordinate
  const order: number[][] = Array.from({ length: nViews + 1 }, () => []);
  for (let t = 0; t < nt; t++) order[label[t] < 0 ? nViews : label[t]].push(t);
  const outV: number[] = [];
  const outK: number[] = [];
  const indices = new Uint32Array(nt * 3);
  const viewGroups: CombinedViewGroup[] = [];
  let at = 0;
  for (let k = 0; k <= nViews; k++) {
    if (order[k].length === 0) continue;
    const local = new Map<number, number>();
    const start = at;
    for (const t of order[k])
      for (let e = 0; e < 3; e++) {
        const v = tri[t * 3 + e];
        let id = local.get(v);
        if (id === undefined) {
          id = outV.length;
          outV.push(v);
          outK.push(k);
          local.set(v, id);
        }
        indices[at++] = id;
      }
    // Untextured (filled) triangles ride along on material 0 with texture weight 0
    viewGroups.push({ frameIndex: k < nViews ? k : 0, start, count: at - start });
  }

  const n = outV.length;
  const positions = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  const uvs = new Float32Array(n * 2);
  const colors = new Float32Array(n * 3);
  const depthColors = new Float32Array(n * 3);
  const tint = new Float32Array(n * 4);
  // Brightness correction per photo patch. On a border both photos are pulled to the same color; from there the
  // correction fades into each patch, so no step is left and the detail of the photo stays untouched.
  const shift = new Float32Array(n * 3);
  {
    const goal = new Float32Array(n * 3);
    const fixed = new Uint8Array(n);
    const copies = new Int32Array(nv);
    for (let o = 0; o < n; o++) if (outK[o] < nViews) copies[outV[o]]++;
    const sum = new Float32Array(nv * 3);
    const ws = new Float32Array(nv);
    const light = (q: number, c: number) => Math.log(srgbToLinear(tone[q * 3 + c] / 255) + 0.01);
    for (let pass = 0; pass < 2; pass++)
      for (let o = 0; o < n; o++) {
        const i = outV[o];
        const k = outK[o];
        if (k >= nViews) continue;
        const q = k * nv + i;
        for (let c = 0; c < 3; c++) {
          const level = 2.2 * Math.log(views[k].gain[c]);
          if (!pass) {
            goal[o * 3 + c] = shift[o * 3 + c] = level;
            if (copies[i] > 1) sum[i * 3 + c] += vw[q] * (light(q, c) + level);
          } else if (copies[i] > 1 && ws[i] > 0) {
            fixed[o] = 1;
            const want = sum[i * 3 + c] / ws[i] - light(q, c);
            shift[o * 3 + c] = Math.max(level - 0.5, Math.min(level + 0.5, want));
          }
        }
        if (!pass && copies[i] > 1) ws[i] += vw[q];
      }
    const acc = new Float32Array(n * 3);
    const cnt = new Float32Array(n);
    const pull = 0.03;
    for (let it = 0; it < 60; it++) {
      acc.fill(0);
      cnt.fill(0);
      for (let t = 0; t < indices.length; t += 3)
        for (let e = 0; e < 3; e++) {
          const a = indices[t + e];
          const b = indices[t + ((e + 1) % 3)];
          for (let c = 0; c < 3; c++) {
            acc[a * 3 + c] += shift[b * 3 + c];
            acc[b * 3 + c] += shift[a * 3 + c];
          }
          cnt[a]++;
          cnt[b]++;
        }
      for (let o = 0; o < n; o++) {
        if (fixed[o] || !cnt[o]) continue;
        for (let c = 0; c < 3; c++) shift[o * 3 + c] = (acc[o * 3 + c] / cnt[o] + pull * goal[o * 3 + c]) / (1 + pull);
      }
    }
  }
  const ref = views[0];
  const conv = linearColors ? srgbToLinear : (x: number) => x;
  for (let o = 0; o < n; o++) {
    const i = outV[o];
    const k = outK[o];
    for (let c = 0; c < 3; c++) {
      positions[o * 3 + c] = pos[i * 3 + c];
      normals[o * 3 + c] = nor[i * 3 + c];
      colors[o * 3 + c] = conv(Math.max(0, Math.min(1, base[i * 3 + c] / 255)));
    }
    const x = pos[i * 3] - ref.cam.x;
    const y = pos[i * 3 + 1] - ref.cam.y;
    const z = pos[i * 3 + 2] - ref.cam.z;
    const cz = Math.max(0.1, -(ref.r[6] * x + ref.r[7] * y + ref.r[8] * z));
    sampleDepthColormap(Math.max(0, Math.min(1, (focus / cz - 0.4) / 1.2)), depthColors, o * 3);
    if (k < nViews) {
      const v = views[k];
      const u = vu[k * nv + i];
      const t = vv[k * nv + i];
      // Texture coordinates point at texel centres: close-ups were cut corner to corner, full pictures shrunk by area
      const f = frames[k];
      const tw = f.hdWidth ?? v.w;
      const th = f.hdHeight ?? v.h;
      if (f.scanItem) {
        uvs[o * 2] = ((u / (v.w - 1)) * (tw - 1) + 0.5) / tw;
        uvs[o * 2 + 1] = 1 - ((t / (v.h - 1)) * (th - 1) + 0.5) / th;
      } else {
        uvs[o * 2] = (u + 0.5) / v.w;
        uvs[o * 2 + 1] = 1 - (t + 0.5) / v.h;
      }
      for (let c = 0; c < 3; c++) {
        const lit = even ? even[(k * nv + i) * 3 + c] ** 2.2 : 1;
        tint[o * 4 + c] = lit * Math.max(0.3, Math.min(3, Math.exp(shift[o * 3 + c])));
      }
      tint[o * 4 + 3] = 1;
    } else {
      tint[o * 4] = tint[o * 4 + 1] = tint[o * 4 + 2] = 1;
    }
  }

  return {
    width: n,
    height: 1,
    positions,
    normals,
    uvs,
    colors,
    depthColors,
    indices,
    pointCount: n,
    triangleCount: nt,
    diffusedDepth: new Float32Array(0),
    viewGroups,
    textureTint: tint,
    item,
    up: [upright.x, upright.y, upright.z],
    aroundDeg,
  };
}

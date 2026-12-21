import * as THREE from 'three';
import type { CapturePose, DepthFrame } from '../types/studio';
import { fitDisparityLattice, solveJointBundle, type BundleObservation } from './bundleAdjust';
import {
  BASE_LOOK_DIST,
  DEFAULT_FOV_LONG_DEG,
  DEPTH_WARP_GRID_N,
  depthToCameraDist,
  disparityMapping,
  getFovTanXY,
  refinePosePnP,
  solveHuberAffine1D,
  type AnchoredCorr,
} from './sceneFusion';

/**
 * Guided re-matching.
 *
 * The first solve matches photos blind, so views from opposite sides of a walk-around share few
 * points and the two halves can settle slightly apart: one object, built twice. Once cameras and
 * depth are roughly known, every detail can be warped into every other view, searched for in a small
 * window, and fed back into the joint solver as thousands of long, precise tracks.
 */

interface RefineView {
  w: number;
  h: number;
  tanX: number;
  tanY: number;
  gray: Float32Array;
  dist: Float32Array;
  pos: THREE.Vector3;
  quat: THREE.Quaternion;
  /** camera-to-world rotation, column-major 3x3 */
  r: Float64Array;
}

const HALF = 4; // patch is 9 x 9 samples

function makeGray(f: DepthFrame): Float32Array {
  const { width: w, height: h, rgb } = f;
  const g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = 0.3 * rgb[i * 3] + 0.59 * rgb[i * 3 + 1] + 0.11 * rgb[i * 3 + 2];
  const t = g.slice();
  for (let y = 0; y < h; y++)
    for (let x = 1; x < w - 1; x++) t[y * w + x] = (g[y * w + x - 1] + 2 * g[y * w + x] + g[y * w + x + 1]) / 4;
  const o = t.slice();
  for (let y = 1; y < h - 1; y++)
    for (let x = 0; x < w; x++) o[y * w + x] = (t[(y - 1) * w + x] + 2 * t[y * w + x] + t[(y + 1) * w + x]) / 4;
  return o;
}

/** Strongest corner in each cell of an even grid, so every part of the photo holds its own. */
function pickCorners(g: Float32Array, w: number, h: number, cell: number): number[] {
  const out: number[] = [];
  const m = HALF * 2 + 4;
  for (let cy = m; cy < h - m; cy += cell)
    for (let cx = m; cx < w - m; cx += cell) {
      let best = 14;
      let at = -1;
      for (let y = cy; y < Math.min(h - m, cy + cell); y += 2)
        for (let x = cx; x < Math.min(w - m, cx + cell); x += 2) {
          let a = 0;
          let b = 0;
          let c = 0;
          for (let j = -2; j <= 2; j += 2)
            for (let i = -2; i <= 2; i += 2) {
              const p = (y + j) * w + x + i;
              const gx = g[p + 1] - g[p - 1];
              const gy = g[p + w] - g[p - w];
              a += gx * gx;
              b += gx * gy;
              c += gy * gy;
            }
          const s = (a + c - Math.sqrt((a - c) ** 2 + 4 * b * b)) / 2;
          if (s > best) {
            best = s;
            at = y * w + x;
          }
        }
      if (at >= 0) out.push(at);
    }
  return out;
}

const bil = (g: Float32Array, w: number, x: number, y: number): number => {
  const x0 = x | 0;
  const y0 = y | 0;
  const fx = x - x0;
  const fy = y - y0;
  const p = y0 * w + x0;
  return (g[p] * (1 - fx) + g[p + 1] * fx) * (1 - fy) + (g[p + w] * (1 - fx) + g[p + w + 1] * fx) * fy;
};

function buildViews(frames: DepthFrame[], grays: Float32Array[], depthScale: number): RefineView[] {
  return frames.map((f, k) => {
    const { width: w, height: h } = f;
    const pose = f.capturePose!;
    const { tanX, tanY } = getFovTanXY(w, h, pose.fovLongDeg ?? DEFAULT_FOV_LONG_DEG);
    const dist = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        dist[y * w + x] = depthToCameraDist(
          f.rawDepth[y * w + x],
          depthScale,
          false,
          pose.depthCalibration,
          pose.depthTilt,
          (x / (w - 1)) * 2 - 1,
          1 - (y / (h - 1)) * 2,
          pose.depthWarpGrid
        );
    const pos = new THREE.Vector3(...pose.position);
    const quat = new THREE.Quaternion(...pose.quaternion).normalize();
    const e = new THREE.Matrix4().makeRotationFromQuaternion(quat).elements;
    return {
      w,
      h,
      tanX,
      tanY,
      gray: grays[k],
      dist,
      pos,
      quat,
      r: Float64Array.from([e[0], e[1], e[2], e[4], e[5], e[6], e[8], e[9], e[10]]),
    };
  });
}

/** Pixel (x, y) of view a at distance z -> pixel in view b. Returns distance in b, or 0. */
function transfer(a: RefineView, b: RefineView, x: number, y: number, z: number, out: number[]): number {
  const dx = ((x / (a.w - 1)) * 2 - 1) * a.tanX * z;
  const dy = (1 - (y / (a.h - 1)) * 2) * a.tanY * z;
  const X = a.r[0] * dx + a.r[3] * dy - a.r[6] * z + a.pos.x - b.pos.x;
  const Y = a.r[1] * dx + a.r[4] * dy - a.r[7] * z + a.pos.y - b.pos.y;
  const Z = a.r[2] * dx + a.r[5] * dy - a.r[8] * z + a.pos.z - b.pos.z;
  const cz = -(b.r[6] * X + b.r[7] * Y + b.r[8] * Z);
  if (cz < 0.1) return 0;
  out[0] = ((b.r[0] * X + b.r[1] * Y + b.r[2] * Z) / (cz * b.tanX) + 1) * 0.5 * (b.w - 1);
  out[1] = (1 - (b.r[3] * X + b.r[4] * Y + b.r[5] * Z) / (cz * b.tanY)) * 0.5 * (b.h - 1);
  return cz;
}

function searchMatches(
  views: RefineView[],
  corners: number[][],
  radius: number,
  minScore: number,
  /** Search only in this view */
  only = -1
): { view: number; at: number; obs: BundleObservation[] }[] {
  const tracks: { view: number; at: number; obs: BundleObservation[] }[] = [];
  const SN = (2 * HALF + 1) ** 2;
  const tpl = new Float32Array(SN);
  const ox = new Float32Array(SN);
  const oy = new Float32Array(SN);
  const q = [0, 0];
  const q1 = [0, 0];
  const q2 = [0, 0];

  // Nearest views plus a few wide ones: the wide pairs are what tie both ends of a walk together
  const partners = views.map((v, i) => {
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(v.quat);
    const c = views
      .map((o, j) => ({ j, a: f.angleTo(new THREE.Vector3(0, 0, -1).applyQuaternion(o.quat)) + o.pos.distanceTo(v.pos) * 0.15 }))
      .filter((o) => o.j !== i && o.a < 1.15)
      .sort((a, b) => a.a - b.a)
      .map((o) => o.j);
    const near = c.slice(0, 3);
    const rest = c.slice(3);
    for (let k = 0; k < 3 && rest.length > 0; k++) {
      const pick = rest[Math.min(rest.length - 1, Math.floor(((k + 0.5) * rest.length) / 3))];
      if (!near.includes(pick)) near.push(pick);
    }
    return near;
  });

  for (let i = 0; i < views.length; i++) {
    const a = views[i];
    for (const at of corners[i]) {
      const x = at % a.w;
      const y = (at / a.w) | 0;
      const z = a.dist[at];
      const D = 5;
      const zx = a.dist[at + D];
      const zy = a.dist[at + D * a.w];
      if (Math.abs(zx - z) > z * 0.08 || Math.abs(zy - z) > z * 0.08) continue;

      let mean = 0;
      let n = 0;
      for (let j = -HALF; j <= HALF; j++)
        for (let k = -HALF; k <= HALF; k++) {
          const v = a.gray[(y + j * 2) * a.w + x + k * 2];
          tpl[n++] = v;
          mean += v;
        }
      mean /= SN;
      let dev = 0;
      for (n = 0; n < SN; n++) dev += (tpl[n] -= mean) ** 2;
      if (dev < SN * 12) continue;
      dev = Math.sqrt(dev);

      const obs: BundleObservation[] = [];
      for (const j of only >= 0 ? (i === only ? [] : [only]) : partners[i]) {
        const b = views[j];
        const cz = transfer(a, b, x, y, z, q);
        if (!cz) continue;
        const m = 12;
        if (q[0] < m || q[1] < m || q[0] > b.w - 1 - m || q[1] > b.h - 1 - m) continue;
        const zb = b.dist[Math.round(q[1]) * b.w + Math.round(q[0])];
        if (zb < cz * 0.86) continue; // something else is in front there
        if (!transfer(a, b, x + D, y, zx, q1) || !transfer(a, b, x, y + D, zy, q2)) continue;
        const ax = (q1[0] - q[0]) / D;
        const ay = (q1[1] - q[1]) / D;
        const bx = (q2[0] - q[0]) / D;
        const by = (q2[1] - q[1]) / D;
        const det = ax * by - ay * bx;
        if (det < 0.3 || det > 3.2) continue;
        n = 0;
        for (let r = -HALF; r <= HALF; r++)
          for (let k = -HALF; k <= HALF; k++, n++) {
            ox[n] = (k * ax + r * bx) * 2;
            oy[n] = (k * ay + r * by) * 2;
          }
        const reach = Math.max(...[0, 2 * HALF, SN - 1 - 2 * HALF, SN - 1].map((c) => Math.max(Math.abs(ox[c]), Math.abs(oy[c])))) + 2;

        const ncc = (u: number, v: number): number => {
          if (u < reach || v < reach || u > b.w - 1 - reach || v > b.h - 1 - reach) return -1;
          let s = 0;
          let s2 = 0;
          let c = 0;
          for (let p = 0; p < SN; p++) {
            const g = bil(b.gray, b.w, u + ox[p], v + oy[p]);
            s += g;
            s2 += g * g;
            c += g * tpl[p];
          }
          const vr = s2 - (s * s) / SN;
          return vr > SN * 8 ? c / (dev * Math.sqrt(vr)) : -1;
        };

        // Coarse pass: a quarter of the samples, no interpolation
        const quick = (u: number, v: number): number => {
          let s = 0;
          let s2 = 0;
          let c = 0;
          let t = 0;
          let t2 = 0;
          let m2 = 0;
          for (let r = 0; r <= 2 * HALF; r += 2)
            for (let k = 0; k <= 2 * HALF; k += 2) {
              const p = r * (2 * HALF + 1) + k;
              const g = b.gray[((v + oy[p] + 0.5) | 0) * b.w + ((u + ox[p] + 0.5) | 0)];
              s += g;
              s2 += g * g;
              c += g * tpl[p];
              t += tpl[p];
              t2 += tpl[p] * tpl[p];
              m2++;
            }
          const vr = (s2 - (s * s) / m2) * (t2 - (t * t) / m2);
          return vr > 1 ? (c - (s * t) / m2) / Math.sqrt(vr) : -1;
        };

        let best = -1;
        let bu = 0;
        let bv = 0;
        const step = 2;
        const scores: [number, number, number][] = [];
        for (let dv = -radius; dv <= radius; dv += step)
          for (let du = -radius; du <= radius; du += step) {
            const u = q[0] + du;
            const v = q[1] + dv;
            if (u < reach || v < reach || u > b.w - 1 - reach || v > b.h - 1 - reach) continue;
            const s = quick(u, v);
            if (s > 0.5) scores.push([s, du, dv]);
            if (s > best) {
              best = s;
              bu = du;
              bv = dv;
            }
          }
        if (best < minScore - 0.3) continue;
        // Repeating texture: a rival peak elsewhere makes the match a coin toss
        let rival = -1;
        for (const [s, du, dv] of scores) if (Math.hypot(du - bu, dv - bv) > 4.5 && s > rival) rival = s;
        const coarse = best;
        best = ncc(q[0] + bu, q[1] + bv);
        for (let st = step / 2; st >= 0.12; st /= 2)
          for (let it = 0; it < 3; it++) {
            let moved = false;
            for (const [du, dv] of [[st, 0], [-st, 0], [0, st], [0, -st]]) {
              const s = ncc(q[0] + bu + du, q[1] + bv + dv);
              if (s > best) {
                best = s;
                bu += du;
                bv += dv;
                moved = true;
              }
            }
            if (!moved) break;
          }
        if (best < minScore || rival > coarse - 0.04) continue;
        if (Math.max(Math.abs(bu), Math.abs(bv)) > radius - 0.5) continue;
        obs.push({ cam: j, x: q[0] + bu, y: q[1] + bv, d: 0, weight: best * best });
      }
      if (obs.length > 0) {
        obs.unshift({ cam: i, x, y, d: 0, weight: 1 });
        tracks.push({ view: i, at, obs });
      }
    }
  }
  return tracks;
}

export interface GuidedRefineReport {
  tracks: number;
  medianPx: number;
  fovLongDeg: number;
  /** Indices of the largest group of views firmly tied to each other by shared solved points */
  tied: number[];
}

/** Refines poses, lens and depth calibration of already-aligned frames in place. */
export function refineWithGuidedMatches(frames: DepthFrame[], depthScale: number, quick = false): GuidedRefineReport | null {
  if (frames.length < 2 || frames.some((f) => !f.capturePose || f.source === 'local')) return null;
  const grays = frames.map(makeGray);
  const { width: w, height: h } = frames[0];
  if (frames.some((f) => f.width !== w || f.height !== h)) return null;
  const cell = Math.max(12, Math.round(Math.sqrt((w * h) / 420)));
  const corners = grays.map((g) => pickCorners(g, w, h, cell));
  const map = disparityMapping(depthScale);
  let report: GuidedRefineReport | null = null;

  const schedule = quick
    ? [[12, 0.82]]
    : [
        [16, 0.8],
        [8, 0.82],
        [4, 0.84],
      ];
  for (const [radius, minScore] of schedule) {
    const views = buildViews(frames, grays, depthScale);
    const tracks = searchMatches(views, corners, radius, minScore);
    if (tracks.length < 40) return report;
    const { tanX, tanY } = views[0];

    for (const t of tracks)
      for (const o of t.obs) o.d = bil(frames[o.cam].rawDepth, w, Math.min(w - 2, o.x), Math.min(h - 2, o.y));

    const tmp = new THREE.Vector3();
    const res = solveJointBundle(
      {
        width: w,
        height: h,
        tanX,
        tanY,
        positions: views.map((v) => v.pos),
        quaternions: views.map((v) => v.quat),
        disparity: frames.map((f) => {
          const [s, b] = f.capturePose!.depthCalibration;
          return [s * map.span, map.mid + (b - 0.5) * map.span];
        }),
        points: tracks.map((t) => {
          const v = views[t.view];
          const x = t.at % w;
          const y = (t.at / w) | 0;
          const z = v.dist[t.at];
          tmp.set(((x / (w - 1)) * 2 - 1) * tanX * z, (1 - (y / (h - 1)) * 2) * tanY * z, -z);
          return { point: tmp.clone().applyQuaternion(v.quat).add(v.pos), obs: t.obs };
        }),
        depthSigma: 0.05,
      },
      quick ? 10 : 24
    );
    if (!res || res.medianReprojPx > 1.2) return report;

    // Keep the scene at the studio's working distance
    const inv = res.quaternions.map((q) => q.clone().invert());
    const depthOf = (p: THREE.Vector3, c: number) => -tmp.copy(p).sub(res.positions[c]).applyQuaternion(inv[c]).z;
    const zs: number[] = [];
    tracks.forEach((t, i) => res.inlier[i] && zs.push(depthOf(res.points[i], t.view)));
    zs.sort((a, b) => a - b);
    const k = BASE_LOOK_DIST / Math.max(1e-3, zs[zs.length >> 1]);
    const fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.max(tanX, tanY) * res.tanScale));

    const solved: number[][] = frames.map(() => []);
    const samples: { u: number; v: number; residual: number }[][] = frames.map(() => []);
    tracks.forEach((t, i) => {
      if (!res.inlier[i]) return;
      for (const o of t.obs) {
        if (o.weight <= 0) continue;
        const z = depthOf(res.points[i], o.cam);
        const ab = res.disparity[o.cam];
        const residual = (1 / z - (ab[0] * o.d + ab[1])) / k;
        if (Math.abs(residual) * z * k > 0.2) continue;
        solved[o.cam].push(o.x, o.y, 1 / (z * k));
        samples[o.cam].push({ u: (o.x / (w - 1)) * 2 - 1, v: 1 - (o.y / (h - 1)) * 2, residual });
      }
    });

    frames.forEach((f, c) => {
      const p = res.positions[c].clone().multiplyScalar(k);
      const q = res.quaternions[c];
      const [a, b] = res.disparity[c];
      f.solvedPoints = Float32Array.from(solved[c]);
      const look = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyQuaternion(q).add(p);
      f.capturePose = {
        ...f.capturePose!,
        position: [p.x, p.y, p.z],
        quaternion: [q.x, q.y, q.z, q.w],
        target: [look.x, look.y, look.z],
        depthCalibration: [a / k / map.span, (b / k - map.mid) / map.span + 0.5],
        depthTilt: [0, 0],
        depthWarpGrid: fitDisparityLattice(samples[c], DEPTH_WARP_GRID_N, 0.09),
        fovLongDeg: fov,
      };
    });
    const n = frames.length;
    const links = new Int32Array(n * n);
    tracks.forEach((t, i) => {
      if (!res.inlier[i]) return;
      for (const a of t.obs) for (const b of t.obs) if (a.weight > 0 && b.weight > 0) links[a.cam * n + b.cam]++;
    });
    let tied: number[] = [];
    const visited = new Set<number>();
    for (let s = 0; s < n; s++) {
      if (visited.has(s)) continue;
      const group = [s];
      visited.add(s);
      for (let q = 0; q < group.length; q++)
        for (let j = 0; j < n; j++)
          if (!visited.has(j) && links[group[q] * n + j] >= 20) {
            visited.add(j);
            group.push(j);
          }
      if (group.length > tied.length) tied = group;
    }
    report = { tied, tracks: res.inlier.filter(Boolean).length, medianPx: res.medianReprojPx, fovLongDeg: fov };
  }
  return report;
}

interface PlaceCache {
  gray: WeakMap<DepthFrame, Float32Array>;
  corners: WeakMap<DepthFrame, number[]>;
  soft: WeakMap<DepthFrame, Float32Array>;
}
const placeCache: PlaceCache = { gray: new WeakMap(), corners: new WeakMap(), soft: new WeakMap() };

/** Heavily blurred brightness on a 4x smaller grid: tolerant of a pose guess that is a little off. */
function softGray(gray: Float32Array, w: number, h: number): Float32Array {
  const W = w >> 2;
  const H = h >> 2;
  let a = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) s += gray[(y * 4 + j) * w + x * 4 + i];
      a[y * W + x] = s / 16;
    }
  for (let k = 0; k < 2; k++) {
    const b = a.slice();
    for (let y = 1; y < H - 1; y++)
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        b[i] = (4 * a[i] + 2 * (a[i - 1] + a[i + 1] + a[i - W] + a[i + W]) + a[i - W - 1] + a[i - W + 1] + a[i + W - 1] + a[i + W + 1]) / 16;
      }
    a = b;
  }
  return a;
}

/**
 * Places one more photo using the 3D model built so far. Small steps around the subject are tried,
 * each predicting what the photo should look like from there; the best guesses are confirmed with
 * precise detail matches. Works where blind matching cannot tell real overlap from coincidence, which
 * is what it takes to get all the way around an object.
 */
export function placeByPrediction(aligned: DepthFrame[], cand: DepthFrame, depthScale: number, fovLongDeg: number, hint?: CapturePose): boolean {
  const { width: w, height: h } = cand;
  if (aligned.length < 2 || cand.source === 'local') return false;
  const grayOf = (f: DepthFrame) => {
    let g = placeCache.gray.get(f);
    if (!g) placeCache.gray.set(f, (g = makeGray(f)));
    return g;
  };
  const softOf = (f: DepthFrame) => {
    let g = placeCache.soft.get(f);
    if (!g) placeCache.soft.set(f, (g = softGray(grayOf(f), w, h)));
    return g;
  };
  const cornersOf = (f: DepthFrame) => {
    let c = placeCache.corners.get(f);
    if (!c) placeCache.corners.set(f, (c = pickCorners(grayOf(f), w, h, Math.max(12, Math.round(Math.sqrt((w * h) / 420))))));
    return c;
  };
  const usable = aligned.filter((f) => f.width === w && f.height === h);
  // Photos taken just before or after are the natural neighbours
  const hintQuat = hint ? new THREE.Quaternion(...hint.quaternion).normalize() : null;
  const refs = usable
    .slice()
    .sort((a, b) => hintQuat ? new THREE.Quaternion(...a.capturePose!.quaternion).angleTo(hintQuat) - new THREE.Quaternion(...b.capturePose!.quaternion).angleTo(hintQuat) : Math.abs(a.timestamp - cand.timestamp) - Math.abs(b.timestamp - cand.timestamp))
    .slice(0, 3);
  if (refs.length === 0) return false;

  // "Up" is the direction the cameras circle around: the one their view directions vary least along
  const dirs = usable.map((f) => new THREE.Vector3(0, 0, -1).applyQuaternion(new THREE.Quaternion(...f.capturePose!.quaternion)));
  const ups = usable.map((f) => new THREE.Vector3(0, 1, 0).applyQuaternion(new THREE.Quaternion(...f.capturePose!.quaternion)));
  const upGuess = ups.reduce((s, u) => s.add(u), new THREE.Vector3()).normalize();
  const mean = dirs.reduce((s, d) => s.add(d), new THREE.Vector3()).multiplyScalar(1 / dirs.length);
  let up = upGuess.clone();
  if (usable.length >= 4) {
    let bestVar = Infinity;
    const side = new THREE.Vector3().crossVectors(mean, upGuess).normalize();
    for (let k = -80; k <= 80; k += 4) {
      const u = upGuess.clone().applyAxisAngle(side, THREE.MathUtils.degToRad(k));
      const v = dirs.reduce((s, d) => s + (d.dot(u) - mean.dot(u)) ** 2, 0);
      if (v < bestVar) {
        bestVar = v;
        up = u;
      }
    }
  }

  const softC = softOf(cand);
  const W = w >> 2;
  const H = h >> 2;
  type Guess = { score: number; ref: DepthFrame; pos: THREE.Vector3; quat: THREE.Quaternion };
  const guesses: Guess[] = [];

  for (const ref of refs) {
    const [view] = buildViews([ref], [grayOf(ref)], depthScale);
    const softR = softOf(ref);
    const mid: number[] = [];
    for (let y = h >> 2; y < (h * 3) >> 2; y += 12) for (let x = w >> 2; x < (w * 3) >> 2; x += 12) mid.push(view.dist[y * w + x]);
    mid.sort((a, b) => a - b);
    const focus = new THREE.Vector3(0, 0, -mid[mid.length >> 1]).applyQuaternion(view.quat).add(view.pos);
    // Start from where the phone is already known to have been a moment earlier, when that is known
    const fromPos = hint ? new THREE.Vector3(...hint.position) : view.pos;
    const fromQuat = hintQuat ?? view.quat;
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(fromQuat);

    // Reference surface points, with their brightness
    const pts: number[] = [];
    for (let y = 2; y < H - 2; y += 2)
      for (let x = 2; x < W - 2; x += 2) {
        const px = x * 4 + 2;
        const py = y * 4 + 2;
        const z = view.dist[py * w + px];
        const dx = ((px / (w - 1)) * 2 - 1) * view.tanX * z;
        const dy = (1 - (py / (h - 1)) * 2) * view.tanY * z;
        const r = view.r;
        pts.push(
          r[0] * dx + r[3] * dy - r[6] * z + view.pos.x,
          r[1] * dx + r[4] * dy - r[7] * z + view.pos.y,
          r[2] * dx + r[5] * dy - r[8] * z + view.pos.z,
          softR[y * W + x]
        );
      }
    const { tanX, tanY } = getFovTanXY(w, h, fovLongDeg);
    const rate = (pos: THREE.Vector3, quat: THREE.Quaternion): number => {
      const e = new THREE.Matrix4().makeRotationFromQuaternion(quat).elements;
      let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
      for (let i = 0; i < pts.length; i += 4) {
        const X = pts[i] - pos.x;
        const Y = pts[i + 1] - pos.y;
        const Z = pts[i + 2] - pos.z;
        const cz = -(e[8] * X + e[9] * Y + e[10] * Z);
        if (cz < 0.2) continue;
        const u = ((e[0] * X + e[1] * Y + e[2] * Z) / (cz * tanX) + 1) * 0.5 * (W - 1);
        const v = (1 - (e[4] * X + e[5] * Y + e[6] * Z) / (cz * tanY)) * 0.5 * (H - 1);
        if (u < 1 || v < 1 || u > W - 2 || v > H - 2) continue;
        const a = pts[i + 3];
        const b = softC[Math.round(v) * W + Math.round(u)];
        n++; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
      }
      const share = n / (pts.length / 4);
      if (share < 0.3) return -1;
      const va = saa - (sa * sa) / n;
      const vb = sbb - (sb * sb) / n;
      return va > 1 && vb > 1 ? ((sab - (sa * sb) / n) / Math.sqrt(va * vb)) * Math.min(1, 0.7 + share * 0.5) : -1;
    };
    const orbit = (yaw: number, pitch: number, zoom: number, roll = 0): [THREE.Vector3, THREE.Quaternion] => {
      const q = new THREE.Quaternion()
        .setFromAxisAngle(up, yaw)
        .multiply(new THREE.Quaternion().setFromAxisAngle(right, pitch));
      const pos = fromPos.clone().sub(focus).applyQuaternion(q).multiplyScalar(zoom).add(focus);
      const quat = q.multiply(fromQuat);
      if (roll) quat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), roll));
      return [pos, quat];
    };

    const local: { s: number; p: number[] }[] = [];
    // A phone moved by hand twists as it goes round, so every turn is tried at every twist
    const wide = hint ? 18 : 48;
    const twist = hint ? 20 : 60;
    for (let yaw = -wide; yaw <= wide; yaw += 6)
      for (const pitch of hint ? [-9, 0, 9] : [-18, -9, 0, 9, 18])
        for (const zoom of [0.8, 1, 1.25])
          for (let roll = -twist; roll <= twist; roll += 10) {
            const p = [THREE.MathUtils.degToRad(yaw), THREE.MathUtils.degToRad(pitch), zoom, THREE.MathUtils.degToRad(roll), 0, 0];
            local.push({ s: rate(...orbit(p[0], p[1], p[2], p[3])), p });
          }
    local.sort((a, b) => b.s - a.s);
    // Polish the best few distinct guesses: orbit, distance, roll, and where the camera is aimed
    const picked: typeof local = [];
    for (const g of local) {
      if (picked.length >= 6) break;
      if (picked.every((o) => Math.abs(o.p[0] - g.p[0]) > 0.1 || Math.abs(o.p[1] - g.p[1]) > 0.16 || Math.abs(o.p[3] - g.p[3]) > 0.2)) picked.push(g);
    }
    const full = (p: number[]): [THREE.Vector3, THREE.Quaternion] => {
      const [pos, quat] = orbit(p[0], p[1], p[2], p[3]);
      quat.multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(p[5], p[4], 0)));
      return [pos, quat];
    };
    for (const g of picked) {
      const step = [0.035, 0.05, 0.05, 0.04, 0.04, 0.04];
      let s = rate(...full(g.p));
      for (let it = 0; it < 14; it++) {
        let moved = false;
        for (let k = 0; k < 6; k++)
          for (const dir of [1, -1]) {
            const q = g.p.slice();
            q[k] += dir * step[k];
            const v = rate(...full(q));
            if (v > s) {
              s = v;
              g.p = q;
              moved = true;
              break;
            }
          }
        if (!moved) for (let k = 0; k < 6; k++) step[k] *= 0.5;
      }
      const [pos, quat] = full(g.p);
      guesses.push({ score: s, ref, pos, quat });
    }
  }
  guesses.sort((a, b) => b.score - a.score);

  for (const g of guesses.slice(0, 8)) {
    if (g.score < 0.35) break;
    const pose = {
      ...g.ref.capturePose!,
      depthWarpGrid: undefined,
      depthTilt: [0, 0] as [number, number],
      fovLongDeg,
    };
    let pos = g.pos;
    let quat = g.quat;
    let good: { corrs: AnchoredCorr[]; idx: number[]; px: number } | null = null;
    for (const radius of [20, 8]) {
      const posed: DepthFrame = {
        ...cand,
        capturePose: { ...pose, position: [pos.x, pos.y, pos.z], quaternion: [quat.x, quat.y, quat.z, quat.w] },
      };
      const near = usable
        .filter((f) => f === g.ref || new THREE.Quaternion(...f.capturePose!.quaternion).angleTo(quat) < 0.75)
        .sort((a, b) =>
          new THREE.Quaternion(...a.capturePose!.quaternion).angleTo(quat) - new THREE.Quaternion(...b.capturePose!.quaternion).angleTo(quat)
        )
        .slice(0, 3);
      const set = [...near, posed];
      const views = buildViews(set, set.map((f) => (f === posed ? grayOf(cand) : grayOf(f))), depthScale);
      const c = near.length;
      const tracks = searchMatches(views, [...near.map(cornersOf), []], radius, 0.78, c);
      const corrs: AnchoredCorr[] = [];
      for (const t of tracks) {
        const o = t.obs.find((q) => q.cam === c);
        if (!o) continue;
        const v = views[t.view];
        const x = t.at % w;
        const y = (t.at / w) | 0;
        const z = v.dist[t.at];
        corrs.push({
          dstWorld: new THREE.Vector3(((x / (w - 1)) * 2 - 1) * v.tanX * z, (1 - (y / (h - 1)) * 2) * v.tanY * z, -z)
            .applyQuaternion(v.quat)
            .add(v.pos),
          x1: o.x,
          y1: o.y,
          d1: bil(cand.rawDepth, w, Math.min(w - 2, o.x), Math.min(h - 2, o.y)),
          weight: o.weight,
        });
      }
      good = null;
      if (corrs.length < 18) break;
      const errs = () => {
        const iq = quat.clone().invert();
        const { tanX, tanY } = getFovTanXY(w, h, fovLongDeg);
        const p = new THREE.Vector3();
        return corrs.map((k) => {
          p.copy(k.dstWorld).sub(pos).applyQuaternion(iq);
          if (p.z > -0.1) return 99;
          return Math.hypot((p.x / (-p.z * tanX) + 1) * 0.5 * (w - 1) - k.x1, (1 - p.y / (-p.z * tanY)) * 0.5 * (h - 1) - k.y1);
        });
      };
      // Start from the largest group that agrees on one small shift, then tighten
      let idx = corrs.map((_, i) => i);
      for (const limit of [radius * 0.9, 9, 5, 3.2]) {
        const r = refinePosePnP(corrs, idx, w, h, quat, pos, quat, 12, fovLongDeg);
        quat = r.quaternion.clone();
        pos = r.translation.clone();
        const e = errs();
        idx = e.map((v, i) => (v < limit ? i : -1)).filter((i) => i >= 0);
        if (idx.length < 16) break;
      }
      if (idx.length < 16) break;
      const e = errs();
      good = { corrs, idx, px: idx.map((i) => e[i]).sort((a, b) => a - b)[idx.length >> 1] };
    }
    if (!good || good.idx.length < 26 || good.idx.length < good.corrs.length * 0.5) continue;
    const xs = good.idx.map((i) => good!.corrs[i].x1);
    const ys = good.idx.map((i) => good!.corrs[i].y1);
    if (Math.max(...xs) - Math.min(...xs) < w * 0.3 || Math.max(...ys) - Math.min(...ys) < h * 0.22) continue;

    // Depth scale of the new photo, from points whose distance is now known
    const iq = quat.clone().invert();
    const map = disparityMapping(depthScale);
    const p = new THREE.Vector3();
    const dx: number[] = [];
    const dy: number[] = [];
    const dw: number[] = [];
    for (const i of good.idx) {
      p.copy(good.corrs[i].dstWorld).sub(pos).applyQuaternion(iq);
      dx.push(good.corrs[i].d1);
      dy.push((1 / -p.z - map.mid) / map.span + 0.5);
      dw.push(1);
    }
    const guess = g.ref.capturePose!.depthCalibration;
    const cal = solveHuberAffine1D(dx, dy, dw, guess[0], guess[1]);
    const look = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyQuaternion(quat).add(pos);
    cand.capturePose = {
      ...pose,
      position: [pos.x, pos.y, pos.z],
      quaternion: [quat.x, quat.y, quat.z, quat.w],
      target: [look.x, look.y, look.z],
      depthCalibration: cal,
      confidence: 0.85,
    };
    return true;
  }
  return false;
}

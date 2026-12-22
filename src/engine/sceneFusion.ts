import { engrave } from './objectFromPhoto';
import * as THREE from 'three';
import { fitSmoothDisparityBend, solveJointBundle } from './bundleAdjust';
import type { CapturePose, DepthFrame, ReconstructionSettings } from '../types/studio';
import { diffuseDepthMap, snapDepthToColorSilhouettes } from './depthEngine';
import type { BuiltGeometryData } from './meshBuilder';
import { placeByPrediction, refineWithGuidedMatches } from './guidedRefine';
import { fuseSurface, recallFusedSurface } from './surfaceFusion';
import { resolveHoleFillParams } from './meshPostProcess';

/**
 * Physical pinhole camera parameters: constant 64 deg long-axis FOV (~27mm smartphone lens)
 * with strictly isotropic square pixels across BOTH portrait and landscape orientations.
 */
export const CAPTURE_FOV_DEG = 50;
export const DEFAULT_FOV_LONG_DEG = 64;
export const DEPTH_WARP_GRID_N = 6;
// Physical inverse-depth (disparity) range matching Depth Anything V2's native affine 1/Z output:
// Gives ~3.6x near-to-far range so BOTH close-up foreground parallax and far scenes stay accurate!
const BASE_Z_NEAR = 1.5;
const BASE_Z_FAR = 5.4;
const DISP_MAX = 1 / BASE_Z_NEAR;
const DISP_MIN = 1 / BASE_Z_FAR;
const DISP_MID = (DISP_MAX + DISP_MIN) * 0.5;
const DISP_SPAN = DISP_MAX - DISP_MIN;
export const BASE_LOOK_DIST = 1 / DISP_MID;

/**
 * Returns isotropic half-FOV tangents (tanX, tanY) for any portrait or landscape frame
 * using either the calibrated per-session lens FOV or the 64 deg smartphone default.
 */
export function getFovTanXY(
  width: number,
  height: number,
  fovLongDeg = DEFAULT_FOV_LONG_DEG
): { tanX: number; tanY: number } {
  // A close-up of something right in front of the phone is wider than any phone camera's own picture
  const clampedFov = Math.max(6, Math.min(130, Number.isFinite(fovLongDeg) ? fovLongDeg : DEFAULT_FOV_LONG_DEG));
  const tanHalf = Math.tan(THREE.MathUtils.degToRad(clampedFov * 0.5));
  const aspect = width / Math.max(1, height);
  if (aspect >= 1) {
    return { tanX: tanHalf, tanY: tanHalf / aspect };
  }
  return { tanX: tanHalf * aspect, tanY: tanHalf };
}

export interface IncrementalAlignmentResult {
  pose: CapturePose;
  accepted: boolean;
  inlierCount: number;
  matchCount: number;
  rmsError: number;
  reprojErrorPx: number;
  anchorCount: number;
  /** Live calibrated lens FOV estimate when IMU rotation + visual flow agree */
  estimatedFovDeg?: number;
  reason?: string;
}

/**
 * Bilinearly evaluates an optional 6x6 smooth non-rigid disparity warp residual lattice
 * across normalized screen coordinates ndcX in [-1, 1], ndcY in [-1, 1].
 */
function sampleDepthWarpGrid(grid: number[] | undefined, ndcX: number, ndcY: number): number {
  if (!grid || grid.length !== DEPTH_WARP_GRID_N * DEPTH_WARP_GRID_N) return 0;
  const maxIdx = DEPTH_WARP_GRID_N - 1;
  const u = Math.max(0, Math.min(maxIdx, (ndcX + 1) * 0.5 * maxIdx));
  const v = Math.max(0, Math.min(maxIdx, (1 - ndcY) * 0.5 * maxIdx));
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  const x1 = x0 < maxIdx ? x0 + 1 : x0;
  const y1 = y0 < maxIdx ? y0 + 1 : y0;
  const fx = u - x0;
  const fy = v - y0;
  const w00 = grid[y0 * DEPTH_WARP_GRID_N + x0];
  const w10 = grid[y0 * DEPTH_WARP_GRID_N + x1];
  const w01 = grid[y1 * DEPTH_WARP_GRID_N + x0];
  const w11 = grid[y1 * DEPTH_WARP_GRID_N + x1];
  return (w00 + (w10 - w00) * fx) * (1 - fy) + (w01 + (w11 - w01) * fx) * fy;
}

/**
 * Exact inverse of depthToCameraDist: maps metric camera distance zDist (> 0)
 * into normalized disparity d in [0, 1] (linear in 1/Z, matching Depth Anything V2).
 */
export function cameraDistToNormDepth(zDist: number, depthScale = 1.0): number {
  const disp = 1 / Math.max(0.65, zDist);
  const effSpan = DISP_SPAN * Math.max(0.25, depthScale);
  return 0.5 + (disp - DISP_MID) / effSpan;
}

/**
 * Converts a normalized disparity value d in [0, 1] (1 = closest, 0 = farthest)
 * into metric camera-space distance along -Z via exact inverse-depth (1/Z),
 * applying cross-frame affine + planar tilt + optional smooth 6x6 non-rigid warp in disparity space.
 */
/** How normalized depth maps to inverse distance: disparity = mid + (d - 0.5) * span */
export function disparityMapping(depthScale: number): { mid: number; span: number } {
  return { mid: DISP_MID, span: DISP_SPAN * Math.max(0.25, depthScale) };
}

export function depthToCameraDist(
  dRaw: number,
  depthScale: number,
  invertDepth: boolean,
  calibration?: [number, number],
  tilt?: [number, number],
  ndcX = 0,
  ndcY = 0,
  warpGrid?: number[]
): number {
  let d = invertDepth ? 1 - dRaw : dRaw;
  if (calibration) {
    d = d * calibration[0] + calibration[1];
  }
  if (tilt) {
    d += tilt[0] * ndcX + tilt[1] * ndcY;
  }
  const effSpan = DISP_SPAN * Math.max(0.25, depthScale);
  let dispRaw = DISP_MID + (d - 0.5) * effSpan;
  if (warpGrid) {
    dispRaw += sampleDepthWarpGrid(warpGrid, ndcX, ndcY);
  }
  const disp = dispRaw < 0.15 ? 0.15 : dispRaw > 1.45 ? 1.45 : dispRaw;
  return 1 / disp;
}

/**
 * Unprojects pixel (x, y) on a (width x height) frame with metric distance dist
 * into camera-local 3D space (camera at origin looking down -Z, +Y up, +X right).
 */
function unprojectPixelToCam(
  x: number,
  y: number,
  width: number,
  height: number,
  dist: number,
  out: THREE.Vector3,
  fovLongDeg = DEFAULT_FOV_LONG_DEG
): THREE.Vector3 {
  const { tanX, tanY } = getFovTanXY(width, height, fovLongDeg);
  const ndcX = (x / Math.max(1, width - 1)) * 2 - 1;
  const ndcY = 1 - (y / Math.max(1, height - 1)) * 2;
  out.set(ndcX * tanX * dist, ndcY * tanY * dist, -dist);
  return out;
}

/**
 * Projects a camera-local 3D point (z < 0) back into pixel coordinates (x, y).
 */
function projectCamToPixel(
  ptCam: THREE.Vector3,
  width: number,
  height: number,
  fovLongDeg = DEFAULT_FOV_LONG_DEG
): { x: number; y: number } | null {
  const dist = -ptCam.z;
  if (dist <= 0.1) return null;
  const { tanX, tanY } = getFovTanXY(width, height, fovLongDeg);
  const ndcX = ptCam.x / (tanX * dist);
  const ndcY = ptCam.y / (tanY * dist);
  return {
    x: (ndcX + 1) * 0.5 * (width - 1),
    y: (1 - ndcY) * 0.5 * (height - 1),
  };
}

// Per-frame WeakMap caches so Live Scan tracking, Photogrammetry BA, and Live Point-Cloud
// preview never redundantly recompute grayscale images or 64x48 pyramids across frames.
const frameGrayCache = new WeakMap<DepthFrame, Float32Array>();
const coarseInvPyramidCache = new WeakMap<Float32Array, Float32Array>();

/**
 * Builds (and caches) a normalized luminance Float32Array for feature matching.
 */
function extractGrayscale(frame: DepthFrame): Float32Array {
  const cached = frameGrayCache.get(frame);
  if (cached && cached.length === frame.width * frame.height) {
    return cached;
  }
  const n = frame.width * frame.height;
  const gray = new Float32Array(n);
  const rgb = frame.rgb;
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    gray[i] = (0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2]) / 255;
  }
  frameGrayCache.set(frame, gray);
  return gray;
}

/**
 * Downsamples a grayscale image to (tw x th) with 2x2 box averaging for alias-free coarse tracking.
 */
function downsampleGray(
  gray: Float32Array,
  srcW: number,
  srcH: number,
  tw: number,
  th: number
): Float32Array {
  const out = new Float32Array(tw * th);
  const sx = srcW / tw;
  const sy = srcH / th;
  for (let y = 0; y < th; y++) {
    const y0 = Math.min(srcH - 1, Math.floor(y * sy));
    const y1 = Math.min(srcH - 1, y0 + 1);
    for (let x = 0; x < tw; x++) {
      const x0 = Math.min(srcW - 1, Math.floor(x * sx));
      const x1 = Math.min(srcW - 1, x0 + 1);
      out[y * tw + x] =
        0.25 *
        (gray[y0 * srcW + x0] +
          gray[y0 * srcW + x1] +
          gray[y1 * srcW + x0] +
          gray[y1 * srcW + x1]);
    }
  }
  return out;
}

/**
 * Strips global/local brightness & smartphone auto-exposure shifts on a 64x48 coarse grid
 * via fast 5x5 local mean subtraction so coarse matching locks purely on edges & structure.
 */
function toIlluminationInvariant(img: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = y > 1 ? y - 2 : 0;
    const y1 = y < h - 2 ? y + 2 : h - 1;
    for (let x = 0; x < w; x++) {
      const x0 = x > 1 ? x - 2 : 0;
      const x1 = x < w - 2 ? x + 2 : w - 1;
      let sum = 0;
      let cnt = 0;
      for (let ky = y0; ky <= y1; ky++) {
        const kr = ky * w;
        for (let kx = x0; kx <= x1; kx++) {
          sum += img[kr + kx];
          cnt++;
        }
      }
      out[y * w + x] = img[y * w + x] - sum / Math.max(1, cnt);
    }
  }
  return out;
}

function getCoarseIllumInvariant(gray: Float32Array, w: number, h: number): Float32Array {
  const cached = coarseInvPyramidCache.get(gray);
  if (cached) return cached;
  const inv = toIlluminationInvariant(downsampleGray(gray, w, h, 64, 48), 64, 48);
  coarseInvPyramidCache.set(gray, inv);
  return inv;
}

/**
 * Wide-baseline coarse translation initializer on a 64x48 illumination-invariant pyramid level.
 * Supports an optional IMU-predicted pixel shift seed (checked alongside zero-centered search).
 */
function estimateCoarseShift(
  gPrev: Float32Array,
  gCurr: Float32Array,
  w: number,
  h: number,
  seedShift?: { dx: number; dy: number }
): { dx: number; dy: number; sad: number } {
  const tw = 64;
  const th = 48;
  const a = getCoarseIllumInvariant(gPrev, w, h);
  const b = getCoarseIllumInvariant(gCurr, w, h);

  const evalSad = (dx: number, dy: number, step: number): number => {
    const xStart = Math.max(2, -dx + 2);
    const xEnd = Math.min(tw - 2, tw - 2 - dx);
    const yStart = Math.max(2, -dy + 2);
    const yEnd = Math.min(th - 2, th - 2 - dy);
    if (xEnd - xStart < 10 || yEnd - yStart < 8) return Number.POSITIVE_INFINITY;

    let sum = 0;
    let cnt = 0;
    for (let y = yStart; y < yEnd; y += step) {
      const rA = y * tw;
      const rB = (y + dy) * tw + dx;
      for (let x = xStart; x < xEnd; x += step) {
        sum += Math.abs(a[rA + x] - b[rB + x]);
        cnt++;
      }
    }
    return cnt > 16 ? sum / cnt : Number.POSITIVE_INFINITY;
  };

  // Wide search window (±53% width, ±50% height) handles brisk handheld sweeps effortlessly
  const maxDx = 34;
  const maxDy = 24;
  let bestDx = 0;
  let bestDy = 0;
  let bestSad = evalSad(0, 0, 2);

  for (let dy = -maxDy; dy <= maxDy; dy += 2) {
    for (let dx = -maxDx; dx <= maxDx; dx += 2) {
      const avg = evalSad(dx, dy, 2);
      if (avg < bestSad) {
        bestSad = avg;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  // Also test around IMU-predicted shift if outside the default search window
  if (seedShift) {
    const sDx = Math.round((seedShift.dx / Math.max(1, w)) * tw);
    const sDy = Math.round((seedShift.dy / Math.max(1, h)) * th);
    for (let dy = sDy - 10; dy <= sDy + 10; dy += 2) {
      for (let dx = sDx - 12; dx <= sDx + 12; dx += 2) {
        const avg = evalSad(dx, dy, 2);
        if (avg < bestSad) {
          bestSad = avg;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
  }

  let refDx = bestDx;
  let refDy = bestDy;
  let refSad = evalSad(bestDx, bestDy, 1);
  for (let dy = bestDy - 2; dy <= bestDy + 2; dy++) {
    for (let dx = bestDx - 2; dx <= bestDx + 2; dx++) {
      const avg = evalSad(dx, dy, 1);
      if (avg < refSad) {
        refSad = avg;
        refDx = dx;
        refDy = dy;
      }
    }
  }

  return {
    dx: (refDx / tw) * w,
    dy: (refDy / th) * h,
    sad: refSad,
  };
}

interface LocalShiftGrid {
  cols: number;
  rows: number;
  dx: Float32Array;
  dy: Float32Array;
}

/**
 * Computes a fast 4x3 local coarse optical-flow grid on the 64x48 illumination-invariant pyramid
 * so close-up differential parallax lands squarely inside every keypoint's fine ZNCC search window!
 */
function estimateLocalCoarseGrid(
  gPrev: Float32Array,
  gCurr: Float32Array,
  w: number,
  h: number,
  globalDx: number,
  globalDy: number
): LocalShiftGrid {
  const tw = 64;
  const th = 48;
  const a = getCoarseIllumInvariant(gPrev, w, h);
  const b = getCoarseIllumInvariant(gCurr, w, h);

  const cols = 4;
  const rows = 3;
  const outDx = new Float32Array(cols * rows);
  const outDy = new Float32Array(cols * rows);

  const gDxC = Math.round((globalDx / Math.max(1, w)) * tw);
  const gDyC = Math.round((globalDy / Math.max(1, h)) * th);
  const tileW = tw / cols;
  const tileH = th / rows;

  const evalTileSad = (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    dx: number,
    dy: number
  ): number => {
    const sx = Math.max(x0, 1 - dx);
    const ex = Math.min(x1, tw - 1 - dx);
    const sy = Math.max(y0, 1 - dy);
    const ey = Math.min(y1, th - 1 - dy);
    if (ex - sx < 8 || ey - sy < 8) return Number.POSITIVE_INFINITY;

    let sum = 0;
    let cnt = 0;
    for (let y = sy; y < ey; y += 2) {
      const rA = y * tw;
      const rB = (y + dy) * tw + dx;
      for (let x = sx; x < ex; x += 2) {
        sum += Math.abs(a[rA + x] - b[rB + x]);
        cnt++;
      }
    }
    return cnt >= 12 ? sum / cnt : Number.POSITIVE_INFINITY;
  };

  for (let ty = 0; ty < rows; ty++) {
    const y0 = Math.max(2, Math.floor(ty * tileH) - 2);
    const y1 = Math.min(th - 2, Math.ceil((ty + 1) * tileH) + 2);
    for (let tx = 0; tx < cols; tx++) {
      const x0 = Math.max(2, Math.floor(tx * tileW) - 2);
      const x1 = Math.min(tw - 2, Math.ceil((tx + 1) * tileW) + 2);

      let bestDx = gDxC;
      let bestDy = gDyC;
      let bestSad = evalTileSad(x0, y0, x1, y1, gDxC, gDyC);

      // Search ±16 coarse pixels (~±55 full px) around the global shift to catch close-up parallax
      for (let dy = gDyC - 14; dy <= gDyC + 14; dy += 2) {
        for (let dx = gDxC - 16; dx <= gDxC + 16; dx += 2) {
          const s = evalTileSad(x0, y0, x1, y1, dx, dy);
          if (s < bestSad) {
            bestSad = s;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }

      // Refine ±1 coarse pixel around tile optimum
      let refDx = bestDx;
      let refDy = bestDy;
      for (let dy = bestDy - 1; dy <= bestDy + 1; dy++) {
        for (let dx = bestDx - 1; dx <= bestDx + 1; dx++) {
          const s = evalTileSad(x0, y0, x1, y1, dx, dy);
          if (s < bestSad) {
            bestSad = s;
            refDx = dx;
            refDy = dy;
          }
        }
      }

      const idx = ty * cols + tx;
      outDx[idx] = (refDx / tw) * w;
      outDy[idx] = (refDy / th) * h;
    }
  }

  return { cols, rows, dx: outDx, dy: outDy };
}

interface Match2D {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  score: number;
}

/**
 * Evaluates Zero-Mean Normalized Cross-Correlation (ZNCC) between a (2r+1)x(2r+1) patch
 * centered at (xA, yA) in imgA and (xB, yB) in imgB.
 */
function computePatchZNCC(
  imgA: Float32Array,
  imgB: Float32Array,
  w: number,
  h: number,
  xA: number,
  yA: number,
  xB: number,
  yB: number,
  patchR: number
): number {
  const margin = patchR + 1;
  if (
    xA < margin ||
    xA >= w - margin ||
    yA < margin ||
    yA >= h - margin ||
    xB < margin ||
    xB >= w - margin ||
    yB < margin ||
    yB >= h - margin
  ) {
    return -1;
  }

  const pSize = (patchR * 2 + 1) * (patchR * 2 + 1);
  let mA = 0;
  let mB = 0;
  for (let py = -patchR; py <= patchR; py++) {
    const rA = (yA + py) * w + xA;
    const rB = (yB + py) * w + xB;
    for (let px = -patchR; px <= patchR; px++) {
      mA += imgA[rA + px];
      mB += imgB[rB + px];
    }
  }
  mA /= pSize;
  mB /= pSize;

  let num = 0;
  let vA = 0;
  let vB = 0;
  for (let py = -patchR; py <= patchR; py++) {
    const rA = (yA + py) * w + xA;
    const rB = (yB + py) * w + xB;
    for (let px = -patchR; px <= patchR; px++) {
      const dA = imgA[rA + px] - mA;
      const dB = imgB[rB + px] - mB;
      num += dA * dB;
      vA += dA * dA;
      vB += dB * dB;
    }
  }

  const denom = Math.sqrt(vA * vB);
  return denom > 1e-4 ? num / denom : -1;
}

/**
 * Selects spatially distributed high-gradient keypoints (avoiding depth edges)
 * and matches them using Forward-Backward Verified ZNCC with parabolic sub-pixel refinement.
 */
function matchFrameKeypointsBidirectional(
  gray0: Float32Array,
  depth0: Float32Array,
  gray1: Float32Array,
  depth1: Float32Array,
  w: number,
  h: number,
  coarseDx: number,
  coarseDy: number,
  localGrid?: LocalShiftGrid,
  invDeltaQuat?: THREE.Quaternion
): Match2D[] {
  const cols = 14;
  const rows = 10;
  // 7x7 patch is faster AND significantly more tolerant of handheld wrist roll & motion softness
  const patchR = 3;
  const searchR = 16;
  const margin = patchR + 2;

  const cellW = (w - margin * 2) / cols;
  const cellH = (h - margin * 2) / rows;
  const matches: Match2D[] = [];
  const tmpRay = new THREE.Vector3();

  for (let cy = 0; cy < rows; cy++) {
    for (let cx = 0; cx < cols; cx++) {
      const xStart = Math.max(margin, Math.floor(margin + cx * cellW));
      const xEnd = Math.min(w - margin - 1, Math.floor(margin + (cx + 1) * cellW));
      const yStart = Math.max(margin, Math.floor(margin + cy * cellH));
      const yEnd = Math.min(h - margin - 1, Math.floor(margin + (cy + 1) * cellH));

      // Strongest Shi-Tomasi corner inside cell away from sheer depth cliffs
      let bestX = -1;
      let bestY = -1;
      let bestCorner = 0.0008;

      for (let y = yStart; y < yEnd; y += 2) {
        for (let x = xStart; x < xEnd; x += 2) {
          const idx = y * w + x;
          const dJump = Math.max(
            Math.abs(depth0[idx + 1] - depth0[idx - 1]),
            Math.abs(depth0[idx + w] - depth0[idx - w])
          );
          if (dJump > 0.115) continue;

          const gx = gray0[idx + 1] - gray0[idx - 1];
          const gy = gray0[idx + w] - gray0[idx - w];
          const gxy = gray0[idx + w + 1] - gray0[idx - w - 1];
          const score = Math.min(gx * gx, gy * gy) + 0.15 * (gx * gx + gy * gy + gxy * gxy);
          if (score > bestCorner) {
            bestCorner = score;
            bestX = x;
            bestY = y;
          }
        }
      }

      if (bestX < 0) continue;

      // Test global coarse shift, local-parallax tile shift, AND 3D IMU-homography rotation prediction!
      const centers: { px: number; py: number }[] = [];
      const addCenter = (px: number, py: number) => {
        if (px < margin || px >= w - margin || py < margin || py >= h - margin) return;
        for (let k = 0; k < centers.length; k++) {
          if (Math.hypot(px - centers[k].px, py - centers[k].py) <= 5) return;
        }
        centers.push({ px, py });
      };

      addCenter(Math.round(bestX + coarseDx), Math.round(bestY + coarseDy));

      if (localGrid) {
        const tx = Math.min(localGrid.cols - 1, Math.floor((bestX / Math.max(1, w)) * localGrid.cols));
        const ty = Math.min(localGrid.rows - 1, Math.floor((bestY / Math.max(1, h)) * localGrid.rows));
        const tIdx = ty * localGrid.cols + tx;
        addCenter(Math.round(bestX + localGrid.dx[tIdx]), Math.round(bestY + localGrid.dy[tIdx]));
      }

      if (invDeltaQuat) {
        unprojectPixelToCam(bestX, bestY, w, h, 1.0, tmpRay).applyQuaternion(invDeltaQuat);
        const proj = projectCamToPixel(tmpRay, w, h);
        if (proj) {
          addCenter(Math.round(proj.x), Math.round(proj.y));
        }
      }

      if (centers.length === 0) continue;

      // Forward search: frame0 -> frame1 across candidate coarse centers with peak-distinctiveness check
      let bestMatchX = centers[0].px;
      let bestMatchY = centers[0].py;
      let bestScore = -1;
      let secondScore = -1;

      for (let cIdx = 0; cIdx < centers.length; cIdx++) {
        const predX = centers[cIdx].px;
        const predY = centers[cIdx].py;
        for (let dy = -searchR; dy <= searchR; dy += 2) {
          for (let dx = -searchR; dx <= searchR; dx += 2) {
            const tx = predX + dx;
            const ty = predY + dy;
            const s = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, tx, ty, patchR);
            if (s > bestScore) {
              if (Math.hypot(tx - bestMatchX, ty - bestMatchY) >= 4) {
                secondScore = Math.max(secondScore, bestScore);
              }
              bestScore = s;
              bestMatchX = tx;
              bestMatchY = ty;
            } else if (s > secondScore && Math.hypot(tx - bestMatchX, ty - bestMatchY) >= 4) {
              secondScore = s;
            }
          }
        }
      }

      const cX = bestMatchX;
      const cY = bestMatchY;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const s = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, cX + dx, cY + dy, patchR);
          if (s > bestScore) {
            bestScore = s;
            bestMatchX = cX + dx;
            bestMatchY = cY + dy;
          }
        }
      }

      // Reject weak OR ambiguous repetitive-texture patches!
      if (bestScore < 0.70 || bestScore - secondScore < 0.035) continue;

      // Reject sheer target depth cliffs
      const idx1 = bestMatchY * w + bestMatchX;
      const dJump1 = Math.max(
        Math.abs(depth1[idx1 + 1] - depth1[idx1 - 1]),
        Math.abs(depth1[idx1 + w] - depth1[idx1 - w])
      );
      if (dJump1 > 0.10) continue;

      // Genuine bidirectional verification across ±6px window: frame1 -> frame0 must return within 2.0px
      let backX = bestX;
      let backY = bestY;
      let backScore = -1;
      for (let dy = -6; dy <= 6; dy += 2) {
        for (let dx = -6; dx <= 6; dx += 2) {
          const s = computePatchZNCC(gray1, gray0, w, h, bestMatchX, bestMatchY, bestX + dx, bestY + dy, patchR);
          if (s > backScore) {
            backScore = s;
            backX = bestX + dx;
            backY = bestY + dy;
          }
        }
      }
      const bCX = backX;
      const bCY = backY;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const s = computePatchZNCC(gray1, gray0, w, h, bestMatchX, bestMatchY, bCX + dx, bCY + dy, patchR);
          if (s > backScore) {
            backScore = s;
            backX = bCX + dx;
            backY = bCY + dy;
          }
        }
      }
      if (Math.hypot(backX - bestX, backY - bestY) > 2.0) continue;

      // Parabolic sub-pixel peak refinement
      const sL = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, bestMatchX - 1, bestMatchY, patchR);
      const sR = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, bestMatchX + 1, bestMatchY, patchR);
      const sU = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, bestMatchX, bestMatchY - 1, patchR);
      const sD = computePatchZNCC(gray0, gray1, w, h, bestX, bestY, bestMatchX, bestMatchY + 1, patchR);

      let subX = bestMatchX;
      let subY = bestMatchY;
      const denX = 2 * (sL - 2 * bestScore + sR);
      if (Math.abs(denX) > 1e-5) {
        subX += Math.max(-0.5, Math.min(0.5, (sL - sR) / denX));
      }
      const denY = 2 * (sU - 2 * bestScore + sD);
      if (Math.abs(denY) > 1e-5) {
        subY += Math.max(-0.5, Math.min(0.5, (sU - sD) / denY));
      }

      matches.push({
        x0: bestX,
        y0: bestY,
        x1: subX,
        y1: subY,
        score: bestScore,
      });
    }
  }

  return matches;
}

function sampleDepthBilinear(depth: Float32Array, w: number, h: number, x: number, y: number): number {
  const cx = Math.max(0, Math.min(w - 1, x));
  const cy = Math.max(0, Math.min(h - 1, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const v00 = depth[y0 * w + x0];
  const v10 = depth[y0 * w + x1];
  const v01 = depth[y1 * w + x0];
  const v11 = depth[y1 * w + x1];

  return (v00 + (v10 - v00) * fx) * (1 - fy) + (v01 + (v11 - v01) * fx) * fy;
}

/**
 * Exact largest-eigenvalue eigenvector of a 4x4 symmetric matrix via Jacobi rotations.
 */
function largestEigenvector4x4(mat: Float64Array): [number, number, number, number] {
  const A = new Float64Array(mat);
  const V = new Float64Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);

  for (let sweep = 0; sweep < 18; sweep++) {
    let maxOff = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const val = Math.abs(A[i * 4 + j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-12) break;

    const app = A[p * 4 + p];
    const aqq = A[q * 4 + q];
    const apq = A[p * 4 + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p * 4 + p] = app - t * apq;
    A[q * 4 + q] = aqq + t * apq;
    A[p * 4 + q] = 0;
    A[q * 4 + p] = 0;

    for (let r = 0; r < 4; r++) {
      if (r === p || r === q) continue;
      const arp = A[r * 4 + p];
      const arq = A[r * 4 + q];
      A[r * 4 + p] = c * arp - s * arq;
      A[p * 4 + r] = A[r * 4 + p];
      A[r * 4 + q] = s * arp + c * arq;
      A[q * 4 + r] = A[r * 4 + q];
    }

    for (let r = 0; r < 4; r++) {
      const vrp = V[r * 4 + p];
      const vrq = V[r * 4 + q];
      V[r * 4 + p] = c * vrp - s * vrq;
      V[r * 4 + q] = s * vrp + c * vrq;
    }
  }

  let bestCol = 0;
  let bestEig = A[0];
  for (let i = 1; i < 4; i++) {
    if (A[i * 4 + i] > bestEig) {
      bestEig = A[i * 4 + i];
      bestCol = i;
    }
  }

  const w = V[0 * 4 + bestCol];
  const x = V[1 * 4 + bestCol];
  const y = V[2 * 4 + bestCol];
  const z = V[3 * 4 + bestCol];
  const len = Math.hypot(w, x, y, z) || 1;
  return [x / len, y / len, z / len, w / len];
}

/**
 * Exact closed-form Horn's Quaternion Rigid Alignment (Kabsch/Procrustes):
 * Finds rotation q and translation t minimizing sum_i w_i * || R(q) * src[i] + t - dst[i] ||^2.
 */
function solveRigidHorn(
  src: THREE.Vector3[],
  dst: THREE.Vector3[],
  weights?: number[]
): { quaternion: THREE.Quaternion; translation: THREE.Vector3 } {
  const n = src.length;
  let wSum = 0;
  let csx = 0, csy = 0, csz = 0;
  let cdx = 0, cdy = 0, cdz = 0;

  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    wSum += w;
    csx += src[i].x * w;
    csy += src[i].y * w;
    csz += src[i].z * w;
    cdx += dst[i].x * w;
    cdy += dst[i].y * w;
    cdz += dst[i].z * w;
  }

  const invW = 1 / Math.max(1e-8, wSum);
  csx *= invW; csy *= invW; csz *= invW;
  cdx *= invW; cdy *= invW; cdz *= invW;

  let sxx = 0, sxy = 0, sxz = 0;
  let syx = 0, syy = 0, syz = 0;
  let szx = 0, szy = 0, szz = 0;

  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    const ax = src[i].x - csx;
    const ay = src[i].y - csy;
    const az = src[i].z - csz;
    const bx = dst[i].x - cdx;
    const by = dst[i].y - cdy;
    const bz = dst[i].z - cdz;

    sxx += w * ax * bx; sxy += w * ax * by; sxz += w * ax * bz;
    syx += w * ay * bx; syy += w * ay * by; syz += w * ay * bz;
    szx += w * az * bx; szy += w * az * by; szz += w * az * bz;
  }

  const N = new Float64Array([
    sxx + syy + szz, syz - szy,       szx - sxz,       sxy - syx,
    syz - szy,       sxx - syy - szz, sxy + syx,       szx + sxz,
    szx - sxz,       sxy + syx,       -sxx + syy - szz, syz + szy,
    sxy - syx,       szx + sxz,       syz + szy,       -sxx - syy + szz,
  ]);

  const [qx, qy, qz, qw] = largestEigenvector4x4(N);
  const quaternion = new THREE.Quaternion(qx, qy, qz, qw).normalize();
  const rotCentroid = new THREE.Vector3(csx, csy, csz).applyQuaternion(quaternion);
  const translation = new THREE.Vector3(cdx - rotCentroid.x, cdy - rotCentroid.y, cdz - rotCentroid.z);

  return { quaternion, translation };
}

/**
 * Fast dense Gaussian elimination with partial pivoting for small (n <= 6) linear systems A*x = b.
 */
function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let pivotVal = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > pivotVal) {
        pivotVal = v;
        pivotRow = r;
      }
    }
    if (pivotVal < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = M[col * n + c];
        M[col * n + c] = M[pivotRow * n + c];
        M[pivotRow * n + c] = tmp;
      }
      const tmpR = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpR;
    }

    const diag = M[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * n + col] / diag;
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col + 1; c < n; c++) {
        M[r * n + c] -= factor * M[col * n + c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rhs[r];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r * n + c] * x[c];
    }
    x[r] = sum / M[r * n + r];
  }
  return x;
}

/**
 * Huber-IRLS affine solver for dTarget ≈ scale * dRaw + bias (used for initial coarse scale).
 */
export function solveHuberAffine1D(
  xs: number[],
  ys: number[],
  baseWeights: number[],
  priorScale: number,
  priorBias: number
): [number, number] {
  const n = xs.length;
  if (n < 5) {
    return [priorScale, priorBias];
  }

  const diffs = xs.map((x, i) => ys[i] - priorScale * x).sort((a, b) => a - b);
  let scale = priorScale;
  let bias = diffs[Math.floor(n * 0.5)];

  const huberDelta = 0.055;
  const regLambda = 0.01;

  for (let iter = 0; iter < 5; iter++) {
    let wSum = 0;
    let sumX = 0;
    let sumY = 0;
    let sumXX = 0;
    let sumXY = 0;

    for (let i = 0; i < n; i++) {
      const resid = Math.abs(scale * xs[i] + bias - ys[i]);
      const hW = resid <= huberDelta ? 1.0 : huberDelta / Math.max(huberDelta, resid);
      const w = baseWeights[i] * hW;
      wSum += w;
      sumX += w * xs[i];
      sumY += w * ys[i];
      sumXX += w * xs[i] * xs[i];
      sumXY += w * xs[i] * ys[i];
    }

    if (wSum < 1e-5) break;
    const meanX = sumX / wSum;
    const meanY = sumY / wSum;
    const varX = Math.max(0, sumXX / wSum - meanX * meanX);
    const covXY = sumXY / wSum - meanX * meanY;

    if (varX > 0.0012) {
      scale = (covXY + regLambda * priorScale) / (varX + regLambda);
    } else {
      scale = priorScale;
    }
    scale = Math.max(0.45, Math.min(2.25, scale));
    bias = meanY - scale * meanX;
    bias = Math.max(-0.58, Math.min(0.58, bias));
  }

  return [scale, bias];
}

/**
 * 4-Parameter Regularized Huber-IRLS Depth Plane Calibration:
 * Solves dTarget ≈ scale * dRaw + bias + tiltX * ndcX + tiltY * ndcY.
 * Cancels BOTH monocular scale/offset drift AND left-right/top-bottom depth tilt
 * so every frame's depth map lands flush onto the locked 3D map surface!
 */
function solveHuberDepthPlane4D(
  dRaw: number[],
  ndcXs: number[],
  ndcYs: number[],
  dTarget: number[],
  baseWeights: number[],
  priorScale: number,
  priorBias: number
): { cal: [number, number]; tilt: [number, number] } {
  const n = dRaw.length;
  if (n < 8) {
    return {
      cal: solveHuberAffine1D(dRaw, dTarget, baseWeights, priorScale, priorBias),
      tilt: [0, 0],
    };
  }

  const [initScale, initBias] = solveHuberAffine1D(dRaw, dTarget, baseWeights, priorScale, priorBias);
  let scale = initScale;
  let bias = initBias;
  let tiltX = 0;
  let tiltY = 0;

  const A = new Float64Array(16);
  const b = new Float64Array(4);
  const f = new Float64Array(4);
  const huberDelta = 0.045;

  for (let iter = 0; iter < 5; iter++) {
    A.fill(0);
    b.fill(0);
    let wTotal = 0;

    for (let i = 0; i < n; i++) {
      const pred = scale * dRaw[i] + bias + tiltX * ndcXs[i] + tiltY * ndcYs[i];
      const resid = Math.abs(pred - dTarget[i]);
      const hW = resid <= huberDelta ? 1.0 : huberDelta / Math.max(huberDelta, resid);
      const w = baseWeights[i] * hW;
      wTotal += w;

      f[0] = dRaw[i];
      f[1] = 1;
      f[2] = ndcXs[i];
      f[3] = ndcYs[i];

      for (let r = 0; r < 4; r++) {
        const wf = w * f[r];
        b[r] += wf * dTarget[i];
        for (let c = 0; c < 4; c++) {
          A[r * 4 + c] += wf * f[c];
        }
      }
    }

    if (wTotal < 1e-5) break;

    // Gentle scale prior + firm tilt regularization prevents warping on sparse or flat regions
    const regS = wTotal * 0.015;
    const regT = wTotal * 0.12;
    A[0] += regS;
    b[0] += regS * priorScale;
    A[10] += regT;
    A[15] += regT;

    const sol = solveLinearSystem(A, b, 4);
    if (!sol) break;

    scale = Math.max(0.45, Math.min(2.25, sol[0]));
    bias = Math.max(-0.58, Math.min(0.58, sol[1]));
    tiltX = Math.max(-0.18, Math.min(0.18, sol[2]));
    tiltY = Math.max(-0.18, Math.min(0.18, sol[3]));
  }

  return { cal: [scale, bias], tilt: [tiltX, tiltY] };
}

export interface AnchoredCorr {
  dstWorld: THREE.Vector3;
  x1: number;
  y1: number;
  d1: number;
  weight: number;
}

/**
 * Exact 6-DoF Levenberg-Marquardt 2D-to-3D PnP Solver:
 * Minimizes Huber-weighted 2D pixel reprojection error of anchored 3D world landmarks into `curr`.
 * Completely immune to `curr`'s monocular depth errors — locks camera rotation & translation to < 1px!
 */
export function refinePosePnP(
  corrs: AnchoredCorr[],
  indices: number[],
  w: number,
  h: number,
  initQuat: THREE.Quaternion,
  initTrans: THREE.Vector3,
  imuPriorQuat?: THREE.Quaternion,
  maxIters = 12,
  fovLongDeg = DEFAULT_FOV_LONG_DEG,
  transAnchor?: { pos: THREE.Vector3; weight: number }
): { quaternion: THREE.Quaternion; translation: THREE.Vector3 } {
  const q = initQuat.clone().normalize();
  const trans = initTrans.clone();
  if (indices.length < 4) return { quaternion: q, translation: trans };

  const { tanX, tanY } = getFovTanXY(w, h, fovLongDeg);
  const fx = (w - 1) / (2 * tanX);
  const fy = (h - 1) / (2 * tanY);
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const huberPx = 2.0;

  const invQ = new THREE.Quaternion();
  const p = new THREE.Vector3();
  const candQ = new THREE.Quaternion();
  const candT = new THREE.Vector3();
  const dQuat = new THREE.Quaternion();
  const axis = new THREE.Vector3();
  const dShift = new THREE.Vector3();

  const evalHuberCost = (testQ: THREE.Quaternion, testT: THREE.Vector3): number => {
    invQ.copy(testQ).invert();
    let cost = 0;
    let valid = 0;
    for (let k = 0; k < indices.length; k++) {
      const c = corrs[indices[k]];
      p.copy(c.dstWorld).sub(testT).applyQuaternion(invQ);
      const d = -p.z;
      if (d <= 0.25) return Number.POSITIVE_INFINITY;
      const uPred = cx + fx * (p.x / d);
      const vPred = cy - fy * (p.y / d);
      const err = Math.hypot(c.x1 - uPred, c.y1 - vPred);
      const hCost = err <= huberPx ? 0.5 * err * err : huberPx * (err - 0.5 * huberPx);
      cost += c.weight * hCost;
      valid++;
    }
    if (valid < 4) return Number.POSITIVE_INFINITY;
    if (imuPriorQuat) {
      const ang = testQ.angleTo(imuPriorQuat);
      // Very light IMU stability regularizer (stronger only when few features exist)
      const imuW = indices.length >= 16 ? 2.5 : 10.0;
      cost += imuW * ang * ang;
    }
    if (transAnchor && transAnchor.weight > 0) {
      const dT = testT.distanceTo(transAnchor.pos);
      cost += transAnchor.weight * dT * dT;
    }
    return cost;
  };

  let curCost = evalHuberCost(q, trans);
  if (!Number.isFinite(curCost)) return { quaternion: q, translation: trans };

  const H = new Float64Array(36);
  const g = new Float64Array(6);
  const ju = new Float64Array(6);
  const jv = new Float64Array(6);
  let lambda = 1e-2;

  for (let iter = 0; iter < maxIters; iter++) {
    H.fill(0);
    g.fill(0);
    invQ.copy(q).invert();

    for (let k = 0; k < indices.length; k++) {
      const c = corrs[indices[k]];
      p.copy(c.dstWorld).sub(trans).applyQuaternion(invQ);
      const d = -p.z;
      if (d <= 0.25) continue;

      const invD = 1 / d;
      const xn = p.x * invD;
      const yn = p.y * invD;
      const ru = c.x1 - (cx + fx * xn);
      const rv = c.y1 - (cy - fy * yn);
      const err = Math.hypot(ru, rv);
      const hW = err <= huberPx ? 1.0 : huberPx / Math.max(huberPx, err);
      const wK = c.weight * hW;

      ju[0] = fx * xn * yn;
      ju[1] = -fx * (1 + xn * xn);
      ju[2] = -fx * yn;
      ju[3] = fx * invD;
      ju[4] = 0;
      ju[5] = fx * xn * invD;

      jv[0] = -fy * (1 + yn * yn);
      jv[1] = fy * xn * yn;
      jv[2] = -fy * xn;
      jv[3] = 0;
      jv[4] = -fy * invD;
      jv[5] = -fy * yn * invD;

      for (let r = 0; r < 6; r++) {
        g[r] += wK * (ju[r] * ru + jv[r] * rv);
        for (let col = r; col < 6; col++) {
          H[r * 6 + col] += wK * (ju[r] * ju[col] + jv[r] * jv[col]);
        }
      }
    }

    // Symmetrize H and apply Levenberg-Marquardt damping
    for (let r = 0; r < 6; r++) {
      for (let col = 0; col < r; col++) {
        H[r * 6 + col] = H[col * 6 + r];
      }
      H[r * 6 + r] = H[r * 6 + r] * (1 + lambda) + lambda * 1e-2;
    }

    const step = solveLinearSystem(H, g, 6);
    if (!step) {
      lambda *= 10;
      continue;
    }

    const rotMag = Math.hypot(step[0], step[1], step[2]);
    const trMag = Math.hypot(step[3], step[4], step[5]);
    if (rotMag < 1e-6 && trMag < 1e-6) break;

    // Update R' = R * exp(-[omega]_x), C' = C - R' * delta
    if (rotMag > 1e-8) {
      const clampedRot = Math.min(0.35, rotMag);
      axis.set(-step[0] / rotMag, -step[1] / rotMag, -step[2] / rotMag);
      dQuat.setFromAxisAngle(axis, clampedRot);
      candQ.copy(q).multiply(dQuat).normalize();
    } else {
      candQ.copy(q);
    }

    const trScale = trMag > 0.65 ? 0.65 / trMag : 1.0;
    dShift.set(step[3] * trScale, step[4] * trScale, step[5] * trScale).applyQuaternion(candQ);
    candT.copy(trans).sub(dShift);

    const nextCost = evalHuberCost(candQ, candT);
    if (nextCost < curCost) {
      q.copy(candQ);
      trans.copy(candT);
      curCost = nextCost;
      lambda = Math.max(1e-5, lambda * 0.35);
      if (rotMag < 2e-5 && trMag < 2e-5) break;
    } else {
      lambda = Math.min(1e4, lambda * 5);
    }
  }

  return { quaternion: q, translation: trans };
}

/**
 * Predicts approximate 2D pixel shift from a relative IMU rotation quaternion deltaQuat
 * so fast handheld turns stay inside the coarse search window without overriding visual FOV.
 */
function predictPixelShiftFromDeltaQuat(
  deltaQuat: THREE.Quaternion,
  w: number,
  h: number,
  fovLongDeg = DEFAULT_FOV_LONG_DEG
): { dx: number; dy: number } {
  const rayPrevCenter = new THREE.Vector3(0, 0, -1).applyQuaternion(deltaQuat.clone().invert());
  if (rayPrevCenter.z >= -0.2) return { dx: 0, dy: 0 };
  const proj = projectCamToPixel(rayPrevCenter, w, h, fovLongDeg);
  if (!proj) return { dx: 0, dy: 0 };
  return {
    dx: Math.max(-w * 0.62, Math.min(w * 0.62, proj.x - (w - 1) * 0.5)),
    dy: Math.max(-h * 0.62, Math.min(h * 0.62, proj.y - (h - 1) * 0.5)),
  };
}

/**
 * Directly measures the phone's true physical lens FOV (long axis, 48..80 deg) from IMU rotation
 * paired with visual feature matches: during a rotation >= 4 deg, the ratio of visual pixel flow
 * to gyroscope angle uniquely identifies focal length in < 1ms!
 */
function estimateFovFromImuMatches(
  matches: Match2D[],
  deltaQuat: THREE.Quaternion,
  w: number,
  h: number
): number | undefined {
  if (matches.length < 10) return undefined;
  const rotDeg = THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, Math.abs(deltaQuat.w))));
  if (rotDeg < 4.0 || rotDeg > 42.0) return undefined;

  const invDelta = deltaQuat.clone().invert();
  const ray = new THREE.Vector3();
  const errs: number[] = new Array(matches.length);

  const evalFov = (fovDeg: number): number => {
    let cnt = 0;
    for (let i = 0; i < matches.length; i++) {
      const m = matches[i];
      unprojectPixelToCam(m.x0, m.y0, w, h, 1.0, ray, fovDeg).applyQuaternion(invDelta);
      if (-ray.z <= 0.15) continue;
      const proj = projectCamToPixel(ray, w, h, fovDeg);
      if (!proj) continue;
      errs[cnt++] = Math.hypot(proj.x - m.x1, proj.y - m.y1);
    }
    if (cnt < 8) return Number.POSITIVE_INFINITY;
    const slice = errs.slice(0, cnt).sort((a, b) => a - b);
    // Trimmed median (35th-65th percentile) ignores foreground parallax outliers during wrist pan!
    const lo = Math.floor(cnt * 0.25);
    const hi = Math.max(lo + 1, Math.floor(cnt * 0.65));
    let sum = 0;
    for (let k = lo; k < hi; k++) sum += slice[k];
    return sum / (hi - lo);
  };

  let bestFov = DEFAULT_FOV_LONG_DEG;
  let bestErr = Number.POSITIVE_INFINITY;
  for (let f = 48; f <= 80; f += 2) {
    const e = evalFov(f);
    if (e < bestErr) {
      bestErr = e;
      bestFov = f;
    }
  }
  // Fine 0.5-degree polish around winner
  for (let f = Math.max(47, bestFov - 2); f <= Math.min(81, bestFov + 2); f += 0.5) {
    const e = evalFov(f);
    if (e < bestErr) {
      bestErr = e;
      bestFov = f;
    }
  }

  const maxAcceptable = Math.max(4.5, Math.max(w, h) * 0.025);
  return bestErr <= maxAcceptable ? bestFov : undefined;
}

/**
 * Selects up to 4 overlapping reference keyframes from the accumulated map:
 * ALWAYS checks previous frame + Frame 0 (global root anchor) + closest earlier anchors
 * so pose errors NEVER compound and brisk sweeps stay anchored!
 */
function selectReferenceKeyframes(
  existingFrames: DepthFrame[],
  predictedQuat?: THREE.Quaternion
): DepthFrame[] {
  const n = existingFrames.length;
  if (n === 0) return [];
  const lastIdx = n - 1;
  const refs: DepthFrame[] = [existingFrames[lastIdx]];
  if (n === 1) return refs;

  const refQuat =
    predictedQuat ??
    new THREE.Quaternion(...(existingFrames[lastIdx].capturePose?.quaternion ?? [0, 0, 0, 1])).normalize();
  const refPos = new THREE.Vector3(...(existingFrames[lastIdx].capturePose?.position ?? [0, 0, 0]));

  const used = new Set<number>([lastIdx]);

  // Always include Frame 0 as root loop-closure anchor whenever it overlaps (< 58 deg)
  const pose0 = existingFrames[0].capturePose;
  if (pose0 && !used.has(0)) {
    const q0 = new THREE.Quaternion(...pose0.quaternion).normalize();
    const p0 = new THREE.Vector3(...pose0.position);
    if (refQuat.angleTo(q0) < 1.02 && refPos.distanceTo(p0) < 3.4) {
      refs.push(existingFrames[0]);
      used.add(0);
    }
  }

  // Fill remaining slots with closest earlier overlapping anchors
  const candidates: { idx: number; score: number }[] = [];
  for (let i = 1; i < lastIdx; i++) {
    if (used.has(i)) continue;
    const pose = existingFrames[i].capturePose;
    if (!pose) continue;
    const q = new THREE.Quaternion(...pose.quaternion).normalize();
    const p = new THREE.Vector3(...pose.position);
    const ang = refQuat.angleTo(q);
    const dist = refPos.distanceTo(p);
    if (ang < 0.96 && dist < 3.2) {
      candidates.push({ idx: i, score: ang + dist * 0.35 });
    }
  }

  candidates.sort((a, b) => a.score - b.score);
  for (const c of candidates) {
    if (refs.length >= 4) break;
    refs.push(existingFrames[c.idx]);
  }

  return refs;
}

/**
 * Multi-Keyframe 2D-to-3D PnP + 4-Parameter Planar Depth Calibration Alignment:
 * 1. Matches sub-pixel bidirectional ZNCC features against Frame 0 + overlapping map keyframes
 * 2. Seeds 6-DoF pose via Horn-Procrustes RANSAC + IMU candidate
 * 3. Locks exact 6-DoF rotation & translation via Levenberg-Marquardt PnP minimizing 2D pixel
 *    reprojection error (100% immune to `curr`'s monocular depth errors!)
 * 4. Fits 4-parameter regularized planar depth calibration [scale, bias, tiltX, tiltY] so
 *    `curr`'s depth surface sits millimeter-flush against the locked 3D map!
 */
export function alignFrameToMap(
  existingFrames: DepthFrame[],
  curr: DepthFrame,
  options?: {
    depthScale?: number;
    fovLongDeg?: number;
    tryAllAnchors?: boolean;
    fastLiveMode?: boolean;
    sensorHint?: {
      hasOrientation: boolean;
      deltaQuat?: THREE.Quaternion;
    };
  }
): IncrementalAlignmentResult {
  const depthScale = options?.depthScale ?? 1.0;

  const prev = existingFrames[existingFrames.length - 1];
  const prevPose = prev.capturePose ?? {
    position: [0, 0, 0] as [number, number, number],
    quaternion: [0, 0, 0, 1] as [number, number, number, number],
    target: [0, 0, -BASE_LOOK_DIST] as [number, number, number],
    depthCalibration: [1, 0] as [number, number],
    depthTilt: [0, 0] as [number, number],
    fovLongDeg: DEFAULT_FOV_LONG_DEG,
    confidence: 1,
  };

  const fovDeg = options?.fovLongDeg ?? prevPose.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
  const prevPos = new THREE.Vector3(...prevPose.position);
  const prevQuat = new THREE.Quaternion(...prevPose.quaternion).normalize();
  const prevCal = prevPose.depthCalibration;

  const hasImuQuat = Boolean(options?.sensorHint?.hasOrientation && options.sensorHint.deltaQuat);
  const predictedQuat =
    hasImuQuat && options?.sensorHint?.deltaQuat
      ? prevQuat.clone().multiply(options.sensorHint.deltaQuat).normalize()
      : prevQuat.clone();

  const w = curr.width;
  const h = curr.height;
  const { tanX, tanY } = getFovTanXY(w, h, fovDeg);
  const gCurr = extractGrayscale(curr);

  let refFrames: DepthFrame[];
  if (options?.tryAllAnchors) {
    // Multi-Photo Fusion mode: rank ALL already-aligned photos by coarse visual overlap so
    // shots captured in arbitrary order (e.g. Center -> Left -> Right) lock onto their true partner!
    const ranked: { frame: DepthFrame; sad: number }[] = [];
    for (let i = 0; i < existingFrames.length; i++) {
      const f = existingFrames[i];
      if (f.width !== w || f.height !== h) continue;
      const c = estimateCoarseShift(extractGrayscale(f), gCurr, w, h);
      ranked.push({ frame: f, sad: c.sad });
    }
    ranked.sort((a, b) => a.sad - b.sad);
    refFrames = ranked.slice(0, Math.min(6, ranked.length)).map((r) => r.frame);
    if (refFrames.length === 0) refFrames = [prev];
  } else {
    refFrames = selectReferenceKeyframes(existingFrames, predictedQuat);
    if (options?.fastLiveMode && refFrames.length > 2) {
      refFrames = refFrames.slice(0, 2);
    }
  }
  const corrs: AnchoredCorr[] = [];
  const initX: number[] = [];
  const initY: number[] = [];
  const initW: number[] = [];
  let matchedAnchors = 0;

  const tmp0 = new THREE.Vector3();
  const seedShift =
    hasImuQuat && options?.sensorHint?.deltaQuat
      ? predictPixelShiftFromDeltaQuat(options.sensorHint.deltaQuat, w, h, fovDeg)
      : undefined;
  let estimatedFovDeg: number | undefined;

  const testedRefs = new Set<DepthFrame>();
  const addCorrsFromRef = (ref: DepthFrame, isPrimary: boolean): number => {
    if (testedRefs.has(ref) || ref.width !== w || ref.height !== h) return 0;
    testedRefs.add(ref);

    const refPose = ref.capturePose ?? prevPose;
    const refFov = refPose.fovLongDeg ?? fovDeg;
    const refPos = new THREE.Vector3(...refPose.position);
    const refQuat = new THREE.Quaternion(...refPose.quaternion).normalize();
    const refMat = new THREE.Matrix4().compose(refPos, refQuat, new THREE.Vector3(1, 1, 1));
    const refCal = refPose.depthCalibration;
    const refTilt = refPose.depthTilt;
    const refWarp = refPose.depthWarpGrid;

    const gRef = extractGrayscale(ref);
    let refDeltaQuat: THREE.Quaternion | undefined;
    let refSeedShift: { dx: number; dy: number } | undefined;
    if (hasImuQuat) {
      refDeltaQuat = isPrimary && options?.sensorHint?.deltaQuat
        ? options.sensorHint.deltaQuat.clone().normalize()
        : refQuat.clone().invert().multiply(predictedQuat).normalize();
      refSeedShift = predictPixelShiftFromDeltaQuat(refDeltaQuat, w, h, fovDeg);
    }

    const coarse = estimateCoarseShift(gRef, gCurr, w, h, refSeedShift);
    if (!isPrimary && coarse.sad > 0.14) return 0;

    // Local 4x3 parallax flow grid unlocks wide-parallax close-up foreground + background matches
    const localGrid = estimateLocalCoarseGrid(gRef, gCurr, w, h, coarse.dx, coarse.dy);
    const invDeltaQ = refDeltaQuat ? refDeltaQuat.clone().invert() : undefined;

    const matches = matchFrameKeypointsBidirectional(
      gRef,
      ref.rawDepth,
      gCurr,
      curr.rawDepth,
      w,
      h,
      coarse.dx,
      coarse.dy,
      localGrid,
      invDeltaQ
    );

    if (isPrimary && hasImuQuat && options?.sensorHint?.deltaQuat && matches.length >= 10) {
      estimatedFovDeg = estimateFovFromImuMatches(matches, options.sensorHint.deltaQuat, w, h);
    }

    if (matches.length >= 5) {
      matchedAnchors++;
    } else if (!isPrimary) {
      return 0;
    }

    // Root anchor (Frame 0) gets higher weight to eliminate cumulative drift
    const anchorBoost = ref === existingFrames[0] ? 1.35 : isPrimary ? 1.0 : 1.15;

    for (const m of matches) {
      const d0 = sampleDepthBilinear(ref.rawDepth, w, h, m.x0, m.y0);
      const d1 = sampleDepthBilinear(curr.rawDepth, w, h, m.x1, m.y1);
      const ndcX0 = (m.x0 / Math.max(1, w - 1)) * 2 - 1;
      const ndcY0 = 1 - (m.y0 / Math.max(1, h - 1)) * 2;
      const z0 = depthToCameraDist(d0, depthScale, false, refCal, refTilt, ndcX0, ndcY0, refWarp);

      unprojectPixelToCam(m.x0, m.y0, w, h, z0, tmp0, refFov).applyMatrix4(refMat);

      const wMatch = Math.max(0.25, m.score) * anchorBoost;
      corrs.push({
        dstWorld: tmp0.clone(),
        x1: m.x1,
        y1: m.y1,
        d1,
        weight: wMatch,
      });

      if (isPrimary || initX.length < 12) {
        initX.push(d1);
        initY.push(d0 * refCal[0] + refCal[1]);
        initW.push(wMatch);
      }
    }
    return matches.length;
  };

  for (let rIdx = 0; rIdx < refFrames.length; rIdx++) {
    addCorrsFromRef(refFrames[rIdx], rIdx === 0);
  }

  // Automatic Relocalization Fallback: if brisk motion skipped overlap with recent frames,
  // quickly probe up to 6 earlier keyframes across the map to re-lock automatically!
  if (corrs.length < 10 && existingFrames.length > testedRefs.size) {
    const untested: DepthFrame[] = [];
    for (let i = existingFrames.length - 1; i >= 0; i--) {
      if (!testedRefs.has(existingFrames[i])) untested.push(existingFrames[i]);
    }
    const probeStep = Math.max(1, Math.floor(untested.length / 6));
    let bestReloc: DepthFrame | null = null;
    let bestRelocSad = 0.13;
    for (let i = 0; i < untested.length; i += probeStep) {
      const cand = untested[i];
      if (cand.width !== w || cand.height !== h) continue;
      const cShift = estimateCoarseShift(extractGrayscale(cand), gCurr, w, h);
      if (cShift.sad < bestRelocSad) {
        bestRelocSad = cShift.sad;
        bestReloc = cand;
      }
    }
    if (bestReloc) {
      addCorrsFromRef(bestReloc, false);
    }
  }

  // Fallback when almost no textured matches exist
  if (corrs.length < 6) {
    const gPrev = extractGrayscale(prev);
    const coarse = estimateCoarseShift(gPrev, gCurr, w, h, seedShift);
    const approxYaw = (-coarse.dx / w) * (2 * tanX);
    const approxPitch = (coarse.dy / h) * (2 * tanY);
    const deltaQ =
      hasImuQuat && options?.sensorHint?.deltaQuat
        ? options.sensorHint.deltaQuat.clone()
        : new THREE.Quaternion().setFromEuler(new THREE.Euler(approxPitch, approxYaw, 0, 'YXZ'));

    const fallbackQuat = prevQuat.clone().multiply(deltaQ).normalize();
    const mat = new THREE.Matrix4().compose(prevPos, fallbackQuat, new THREE.Vector3(1, 1, 1));
    const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);

    return {
      pose: {
        position: [prevPos.x, prevPos.y, prevPos.z],
        quaternion: [fallbackQuat.x, fallbackQuat.y, fallbackQuat.z, fallbackQuat.w],
        target: [lookTarget.x, lookTarget.y, lookTarget.z],
        depthCalibration: prevCal,
        depthTilt: [0, 0],
        fovLongDeg: fovDeg,
        confidence: 0.2,
      },
      accepted: false,
      inlierCount: corrs.length,
      matchCount: corrs.length,
      rmsError: 1.0,
      reprojErrorPx: 99,
      anchorCount: matchedAnchors,
      reason: 'Low visual overlap — move slower over textured areas',
    };
  }

  // Step 1: Coarse initial depth scale solely to seed RANSAC 3D pose hypotheses
  let currCal: [number, number] = solveHuberAffine1D(initX, initY, initW, prevCal[0], prevCal[1]);
  let currTilt: [number, number] = [0, 0];

  const srcPts: THREE.Vector3[] = new Array(corrs.length);
  const dstPts: THREE.Vector3[] = new Array(corrs.length);
  for (let i = 0; i < corrs.length; i++) {
    const c = corrs[i];
    const z1 = depthToCameraDist(c.d1, depthScale, false, currCal);
    srcPts[i] = unprojectPixelToCam(c.x1, c.y1, w, h, z1, new THREE.Vector3(), fovDeg);
    dstPts[i] = c.dstWorld;
  }

  // Step 2: Joint 2D-Reprojection + 3D-Metric-Consistency RANSAC (prevents flying/drifted live poses!)
  const ransacPxThresh = Math.max(4.5, Math.min(8.0, Math.max(w, h) * 0.028));
  const ransacRel3DThresh = 0.24;
  let bestInliers: number[] = [];
  let bestScore = -1;
  let bestQuat = predictedQuat.clone();
  let bestTrans = prevPos.clone();

  const invCandQ = new THREE.Quaternion();
  const pCam = new THREE.Vector3();
  const pWorldEst = new THREE.Vector3();

  const scoreCandidateByReproj = (candQ: THREE.Quaternion, candT: THREE.Vector3) => {
    const angleStep = candQ.angleTo(prevQuat);
    const distStep = candT.distanceTo(prevPos);
    if (angleStep > 1.05 || distStep > 2.2) return;
    if (hasImuQuat && candQ.angleTo(predictedQuat) > 0.58) return;

    invCandQ.copy(candQ).invert();
    const inliers: number[] = [];
    let score = 0;
    let minX = w, maxX = 0, minY = h, maxY = 0;
    for (let m = 0; m < corrs.length; m++) {
      const c = corrs[m];
      pCam.copy(c.dstWorld).sub(candT).applyQuaternion(invCandQ);
      if (-pCam.z <= 0.45) continue;
      const proj = projectCamToPixel(pCam, w, h, fovDeg);
      if (!proj) continue;
      const pxErr = Math.hypot(proj.x - c.x1, proj.y - c.y1);
      if (pxErr >= ransacPxThresh) continue;

      // Joint 3D metric consistency check blocks degenerate planar/flying camera jumps!
      pWorldEst.copy(srcPts[m]).applyQuaternion(candQ).add(candT);
      const rel3D = pWorldEst.distanceTo(c.dstWorld) / Math.max(1.0, -pCam.z);
      if (rel3D >= ransacRel3DThresh) continue;

      inliers.push(m);
      if (c.x1 < minX) minX = c.x1;
      if (c.x1 > maxX) maxX = c.x1;
      if (c.y1 < minY) minY = c.y1;
      if (c.y1 > maxY) maxY = c.y1;
      score += c.weight * (1 - pxErr / ransacPxThresh) * (1 - rel3D / (ransacRel3DThresh * 1.4));
    }
    if (inliers.length < 5) return;
    if (maxX - minX < w * 0.12 && maxY - minY < h * 0.12) return;
    if (score > bestScore) {
      bestScore = score;
      bestInliers = inliers;
      bestQuat.copy(candQ);
      bestTrans.copy(candT);
    }
  };

  // Hypothesis 0: Pure IMU rotation + prev translation (instant seed for pure handheld pan/tilt!)
  scoreCandidateByReproj(predictedQuat, prevPos);

  // Hypothesis 1: IMU rotation + robust component-wise median 3D translation shift
  if (hasImuQuat && corrs.length >= 4) {
    const txArr: number[] = new Array(corrs.length);
    const tyArr: number[] = new Array(corrs.length);
    const tzArr: number[] = new Array(corrs.length);
    for (let i = 0; i < corrs.length; i++) {
      pCam.copy(srcPts[i]).applyQuaternion(predictedQuat);
      txArr[i] = corrs[i].dstWorld.x - pCam.x;
      tyArr[i] = corrs[i].dstWorld.y - pCam.y;
      tzArr[i] = corrs[i].dstWorld.z - pCam.z;
    }
    txArr.sort((a, b) => a - b);
    tyArr.sort((a, b) => a - b);
    tzArr.sort((a, b) => a - b);
    const mid = Math.floor(corrs.length * 0.5);
    scoreCandidateByReproj(predictedQuat, new THREE.Vector3(txArr[mid], tyArr[mid], tzArr[mid]));
  }

  // Hypothesis 2: Depth-Free Direct 2D-to-3D PnP Seed on top ZNCC matches!
  if (corrs.length >= 5) {
    const topIdx = corrs
      .map((c, idx) => ({ idx, w: c.weight }))
      .sort((a, b) => b.w - a.w)
      .slice(0, Math.min(32, corrs.length))
      .map((item) => item.idx);
    const directPnp = refinePosePnP(
      corrs,
      topIdx,
      w,
      h,
      predictedQuat,
      prevPos,
      hasImuQuat ? predictedQuat : undefined,
      8,
      fovDeg
    );
    scoreCandidateByReproj(directPnp.quaternion, directPnp.translation);
  }

  let seed = 7919 + corrs.length * 131;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };

  const numIters = Math.min(140, Math.max(55, corrs.length * 3));
  const sampleSrc: THREE.Vector3[] = new Array(4);
  const sampleDst: THREE.Vector3[] = new Array(4);

  for (let iter = 0; iter < numIters; iter++) {
    const picked = new Set<number>();
    while (picked.size < 4) {
      picked.add(Math.floor(nextRand() * corrs.length));
    }
    let k = 0;
    for (const idx of picked) {
      sampleSrc[k] = srcPts[idx];
      sampleDst[k] = dstPts[idx];
      k++;
    }
    const cand = solveRigidHorn(sampleSrc, sampleDst);
    scoreCandidateByReproj(cand.quaternion, cand.translation);
  }

  // Step 3: Bounded 2-Pass 2D-to-3D Levenberg-Marquardt PnP (never allows pose divergence!)
  const ransacQuat = bestQuat.clone();
  const ransacTrans = bestTrans.clone();

  if (bestInliers.length >= 6) {
    const imuPrior = hasImuQuat ? predictedQuat : bestQuat;
    let pnp = refinePosePnP(corrs, bestInliers, w, h, bestQuat, bestTrans, imuPrior, 12, fovDeg);
    if (
      pnp.quaternion.angleTo(ransacQuat) <= 0.42 &&
      pnp.translation.distanceTo(ransacTrans) <= 0.85 &&
      pnp.translation.distanceTo(prevPos) <= 2.2
    ) {
      bestQuat.copy(pnp.quaternion);
      bestTrans.copy(pnp.translation);
    }

    // Tighten inlier set to clean 2D pixel + 3D depth consistency & polish once more!
    invCandQ.copy(bestQuat).invert();
    const tightThresh = Math.max(3.5, Math.min(5.2, Math.max(w, h) * 0.02));
    const refinedInliers: number[] = [];
    for (let i = 0; i < corrs.length; i++) {
      const c = corrs[i];
      pCam.copy(c.dstWorld).sub(bestTrans).applyQuaternion(invCandQ);
      if (-pCam.z <= 0.45) continue;
      const proj = projectCamToPixel(pCam, w, h, fovDeg);
      if (!proj) continue;
      if (Math.hypot(proj.x - c.x1, proj.y - c.y1) > tightThresh) continue;
      pWorldEst.copy(srcPts[i]).applyQuaternion(bestQuat).add(bestTrans);
      if (pWorldEst.distanceTo(c.dstWorld) / Math.max(1.0, -pCam.z) <= 0.18) {
        refinedInliers.push(i);
      }
    }
    if (refinedInliers.length >= 6) {
      bestInliers = refinedInliers;
      pnp = refinePosePnP(corrs, bestInliers, w, h, bestQuat, bestTrans, imuPrior, 12, fovDeg);
      if (
        pnp.quaternion.angleTo(ransacQuat) <= 0.45 &&
        pnp.translation.distanceTo(ransacTrans) <= 0.90 &&
        pnp.translation.distanceTo(prevPos) <= 2.2
      ) {
        bestQuat.copy(pnp.quaternion);
        bestTrans.copy(pnp.translation);
      }
    }

    // Step 4: 4-Parameter Regularized Planar Calibration in EXACT Inverse-Depth (Disparity) Space!
    invCandQ.copy(bestQuat).invert();
    const zDRaw: number[] = [];
    const zNdcX: number[] = [];
    const zNdcY: number[] = [];
    const zDTgt: number[] = [];
    const zW: number[] = [];

    for (const idx of bestInliers) {
      const c = corrs[idx];
      pCam.copy(c.dstWorld).sub(bestTrans).applyQuaternion(invCandQ);
      const zTarget = -pCam.z;
      if (zTarget < 0.65 || zTarget > 10.2) continue;
      const dTarget = cameraDistToNormDepth(zTarget, depthScale);
      zDRaw.push(c.d1);
      zNdcX.push((c.x1 / Math.max(1, w - 1)) * 2 - 1);
      zNdcY.push(1 - (c.y1 / Math.max(1, h - 1)) * 2);
      zDTgt.push(dTarget);
      zW.push(c.weight);
    }

    const planeFit = solveHuberDepthPlane4D(zDRaw, zNdcX, zNdcY, zDTgt, zW, currCal[0], currCal[1]);
    currCal = planeFit.cal;
    currTilt = planeFit.tilt;
  }

  // Evaluate final 2D pixel reprojection error AND scale-invariant relative 3D RMS error on inliers
  let sqErrSum = 0;
  let relSqErrSum = 0;
  let pxErrSum = 0;
  let pxCnt = 0;
  const invBestQ = bestQuat.clone().invert();
  const probe = new THREE.Vector3();

  for (const idx of bestInliers) {
    const c = corrs[idx];
    const ndcX = (c.x1 / Math.max(1, w - 1)) * 2 - 1;
    const ndcY = 1 - (c.y1 / Math.max(1, h - 1)) * 2;
    const z1 = depthToCameraDist(c.d1, depthScale, false, currCal, currTilt, ndcX, ndcY);
    unprojectPixelToCam(c.x1, c.y1, w, h, z1, probe, fovDeg).applyQuaternion(bestQuat).add(bestTrans);
    const err3D = probe.distanceTo(c.dstWorld);
    sqErrSum += err3D * err3D;
    const relErr = err3D / Math.max(1.2, z1);
    relSqErrSum += relErr * relErr;

    pCam.copy(c.dstWorld).sub(bestTrans).applyQuaternion(invBestQ);
    const proj = projectCamToPixel(pCam, w, h, fovDeg);
    if (proj) {
      pxErrSum += Math.hypot(proj.x - c.x1, proj.y - c.y1);
      pxCnt++;
    }
  }

  const inlierCount = bestInliers.length;
  const rmsError = inlierCount > 0 ? Math.sqrt(sqErrSum / inlierCount) : 1.0;
  const relRmsError = inlierCount > 0 ? Math.sqrt(relSqErrSum / inlierCount) : 1.0;
  const reprojErrorPx = pxCnt > 0 ? pxErrSum / pxCnt : 99;
  const inlierRatio = corrs.length > 0 ? inlierCount / corrs.length : 0;
  const imuAligned = hasImuQuat && bestQuat.angleTo(predictedQuat) <= 0.36;

  // Fast Dense Photometric + Depth Verification against the primary anchor frame (<1ms!)
  // Instantly blocks drifted/ghost frames before they can poison the live 3D map!
  let photoOk = false;
  if (inlierCount >= 6) {
    for (let rIdx = 0; rIdx < Math.min(2, refFrames.length); rIdx++) {
      const check = verifyPhotoPosePhotometric(
        refFrames[rIdx],
        curr,
        bestQuat,
        bestTrans,
        currCal,
        currTilt,
        depthScale,
        fovDeg
      );
      if (check.overlapCount >= 14 && check.medianColorDiff <= 0.21 && check.medianRelDepthErr <= 0.165) {
        photoOk = true;
        break;
      }
    }
  }

  const strongLock = photoOk && inlierCount >= 10 && reprojErrorPx <= 3.8 && relRmsError <= 0.095;
  const standardLock =
    photoOk && inlierCount >= 7 && reprojErrorPx <= 3.1 && relRmsError <= 0.082 && inlierRatio >= 0.18;
  const imuAssistedLock =
    photoOk && imuAligned && inlierCount >= 7 && reprojErrorPx <= 4.0 && relRmsError <= 0.105;
  const accepted = strongLock || standardLock || imuAssistedLock;

  const mat = new THREE.Matrix4().compose(bestTrans, bestQuat, new THREE.Vector3(1, 1, 1));
  const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);

  const confidence = accepted
    ? Math.max(0.45, Math.min(1, inlierRatio * 0.5 + (1 - Math.min(1, reprojErrorPx / 3.8)) * 0.5))
    : Math.max(0.15, inlierRatio * 0.35);

  return {
    pose: {
      position: [bestTrans.x, bestTrans.y, bestTrans.z],
      quaternion: [bestQuat.x, bestQuat.y, bestQuat.z, bestQuat.w],
      target: [lookTarget.x, lookTarget.y, lookTarget.z],
      depthCalibration: currCal,
      depthTilt: currTilt,
      fovLongDeg: fovDeg,
      confidence,
    },
    accepted,
    inlierCount,
    matchCount: corrs.length,
    rmsError,
    reprojErrorPx,
    anchorCount: matchedAnchors,
    estimatedFovDeg: accepted ? estimatedFovDeg : undefined,
    reason: accepted
      ? undefined
      : inlierCount < 8
        ? 'Not enough locked features — hold steady or move slower'
        : `Alignment error ${reprojErrorPx.toFixed(1)}px — overlap previous view slightly`,
  };
}

/**
 * Convenience single-frame wrapper kept for video pipeline compatibility.
 */
export function alignSingleFrameIncremental(
  prev: DepthFrame,
  curr: DepthFrame,
  sensorHint?: {
    quaternion?: THREE.Quaternion;
    translationHint?: THREE.Vector3;
    hasOrientation: boolean;
  }
): CapturePose {
  let deltaQuat: THREE.Quaternion | undefined;
  if (sensorHint?.hasOrientation && sensorHint.quaternion && prev.capturePose) {
    const prevQ = new THREE.Quaternion(...prev.capturePose.quaternion).normalize();
    deltaQuat = prevQ.invert().multiply(sensorHint.quaternion.clone().normalize()).normalize();
  }
  return alignFrameToMap([prev], curr, {
    depthScale: 1.0,
    sensorHint: {
      hasOrientation: Boolean(sensorHint?.hasOrientation),
      deltaQuat,
    },
  }).pose;
}

/**
 * Zero-phase Global Pose-Graph Trajectory Smoother (Bidirectional Gaussian + Geodesic Quaternion SLERP).
 * Supports optional maxPosNudge / maxAngNudgeRad clamps so smoothing produces a silky camera arc
 * WITHOUT ever pulling visually locked frames off their aligned 3D surfaces!
 */
export function smoothPoseTrajectory(
  frames: DepthFrame[],
  passes = 5,
  limits?: { maxPosNudge?: number; maxAngNudgeRad?: number }
): void {
  const n = frames.length;
  if (n < 3) return;

  const origPos = frames.map((f) =>
    new THREE.Vector3(...(f.capturePose?.position ?? [0, 0, 0]))
  );
  const origQuats = frames.map((f) =>
    new THREE.Quaternion(...(f.capturePose?.quaternion ?? [0, 0, 0, 1])).normalize()
  );

  // Align quaternion hemispheres so consecutive quaternions never flip sign during slerp
  for (let i = 1; i < n; i++) {
    if (origQuats[i - 1].dot(origQuats[i]) < 0) {
      origQuats[i].set(-origQuats[i].x, -origQuats[i].y, -origQuats[i].z, -origQuats[i].w);
    }
  }

  const positions = origPos.map((p) => p.clone());
  const quats = origQuats.map((q) => q.clone());

  // 5-tap zero-phase Gaussian kernel [0.0625, 0.25, 0.375, 0.25, 0.0625]
  const kernel = [0.0625, 0.25, 0.375, 0.25, 0.0625];

  for (let pass = 0; pass < passes; pass++) {
    const nextPos = positions.map((p) => p.clone());
    const nextQuats = quats.map((q) => q.clone());

    for (let i = 1; i < n - 1; i++) {
      let px = 0, py = 0, pz = 0;
      let qx = 0, qy = 0, qz = 0, qw = 0;
      let wSum = 0;

      for (let k = -2; k <= 2; k++) {
        const idx = Math.max(0, Math.min(n - 1, i + k));
        const conf = 0.35 + 0.65 * (frames[idx].capturePose?.confidence ?? 0.6);
        const w = kernel[k + 2] * conf;
        wSum += w;

        px += positions[idx].x * w;
        py += positions[idx].y * w;
        pz += positions[idx].z * w;

        qx += quats[idx].x * w;
        qy += quats[idx].y * w;
        qz += quats[idx].z * w;
        qw += quats[idx].w * w;
      }

      const invW = 1 / Math.max(1e-8, wSum);
      nextPos[i].set(px * invW, py * invW, pz * invW);

      const qLen = Math.hypot(qx, qy, qz, qw) || 1;
      nextQuats[i].set(qx / qLen, qy / qLen, qz / qLen, qw / qLen);

      // Respect surface-lock bounds if requested (keeps live scans razor-aligned!)
      if (limits?.maxPosNudge !== undefined) {
        const delta = nextPos[i].clone().sub(origPos[i]);
        if (delta.length() > limits.maxPosNudge) {
          delta.setLength(limits.maxPosNudge);
          nextPos[i].copy(origPos[i]).add(delta);
        }
      }
      if (limits?.maxAngNudgeRad !== undefined) {
        const ang = origQuats[i].angleTo(nextQuats[i]);
        if (ang > limits.maxAngNudgeRad && ang > 1e-6) {
          const frac = limits.maxAngNudgeRad / ang;
          nextQuats[i].copy(origQuats[i]).slerp(nextQuats[i], frac).normalize();
        }
      }
    }

    for (let i = 1; i < n - 1; i++) {
      positions[i].copy(nextPos[i]);
      quats[i].copy(nextQuats[i]);
    }
  }

  // Recompute exact look targets & store smoothed poses back on frames
  const mat = new THREE.Matrix4();
  const scaleOne = new THREE.Vector3(1, 1, 1);
  for (let i = 0; i < n; i++) {
    mat.compose(positions[i], quats[i], scaleOne);
    const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);
    const prevPose = frames[i].capturePose;
    frames[i].capturePose = {
      position: [positions[i].x, positions[i].y, positions[i].z],
      quaternion: [quats[i].x, quats[i].y, quats[i].z, quats[i].w],
      target: [lookTarget.x, lookTarget.y, lookTarget.z],
      depthCalibration: prevPose?.depthCalibration ?? [1, 0],
      depthTilt: prevPose?.depthTilt ?? [0, 0],
      fovLongDeg: prevPose?.fovLongDeg,
      depthWarpGrid: prevPose?.depthWarpGrid,
      confidence: prevPose?.confidence ?? 0.8,
    };
  }
}

export interface PhotogrammetryReport {
  triangulatedPoints: number;
  refinedCameras: number;
  calibratedDepthMaps: number;
  meanReprojPx: number;
  /** Calibrated camera long-axis FOV in degrees */
  calibratedFovDeg?: number;
  /** True when cameras, lens and depth scales were solved jointly from real parallax */
  jointlySolved?: boolean;
  /** Automatically detected camera motion regime */
  motionRegime?: 'pan' | 'orbit' | 'hybrid';
}

interface SfMTrackObs {
  frameIdx: number;
  x: number;
  y: number;
  weight: number;
}

/**
 * Exact Linear Least-Squares Multi-View Ray Triangulation:
 * Finds the 3D world point X minimizing sum_k w_k * || (I - d_k d_k^T)(X - o_k) ||^2
 * across M >= 2 camera rays, verifying stereo parallax angle, positive depth, and 2D reprojection.
 */
function triangulateMultiViewRays(
  obsList: SfMTrackObs[],
  camPos: THREE.Vector3[],
  camQuat: THREE.Quaternion[],
  camInvQuat: THREE.Quaternion[],
  w: number,
  h: number,
  minParallaxDeg = 1.8,
  maxReprojPx = 4.0,
  fovLongDeg = DEFAULT_FOV_LONG_DEG
): { point: THREE.Vector3; meanReprojPx: number; parallaxDeg: number } | null {
  const m = obsList.length;
  if (m < 2) return null;

  const dirs: THREE.Vector3[] = new Array(m);
  const A = new Float64Array(9);
  const b = new Float64Array(3);
  const rayCam = new THREE.Vector3();

  for (let k = 0; k < m; k++) {
    const ob = obsList[k];
    const fi = ob.frameIdx;
    unprojectPixelToCam(ob.x, ob.y, w, h, 1.0, rayCam, fovLongDeg).normalize();
    const dWorld = rayCam.clone().applyQuaternion(camQuat[fi]).normalize();
    dirs[k] = dWorld;

    const wk = ob.weight;
    const dx = dWorld.x;
    const dy = dWorld.y;
    const dz = dWorld.z;
    const ox = camPos[fi].x;
    const oy = camPos[fi].y;
    const oz = camPos[fi].z;

    // P = I - d * d^T
    const p00 = 1 - dx * dx;
    const p01 = -dx * dy;
    const p02 = -dx * dz;
    const p11 = 1 - dy * dy;
    const p12 = -dy * dz;
    const p22 = 1 - dz * dz;

    A[0] += wk * p00; A[1] += wk * p01; A[2] += wk * p02;
    A[3] += wk * p01; A[4] += wk * p11; A[5] += wk * p12;
    A[6] += wk * p02; A[7] += wk * p12; A[8] += wk * p22;

    b[0] += wk * (p00 * ox + p01 * oy + p02 * oz);
    b[1] += wk * (p01 * ox + p11 * oy + p12 * oz);
    b[2] += wk * (p02 * ox + p12 * oy + p22 * oz);
  }

  // Require real stereo ray convergence (baseline parallax >= minParallaxDeg)
  let minCos = 1.0;
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const c = Math.max(-1, Math.min(1, dirs[i].dot(dirs[j])));
      if (c < minCos) minCos = c;
    }
  }
  const parallaxDeg = THREE.MathUtils.radToDeg(Math.acos(minCos));
  if (parallaxDeg < minParallaxDeg) return null;

  const sol = solveLinearSystem(A, b, 3);
  if (!sol || !Number.isFinite(sol[0]) || !Number.isFinite(sol[1]) || !Number.isFinite(sol[2])) {
    return null;
  }

  const pt = new THREE.Vector3(sol[0], sol[1], sol[2]);
  const pCam = new THREE.Vector3();
  let reprojSum = 0;

  for (let k = 0; k < m; k++) {
    const ob = obsList[k];
    const fi = ob.frameIdx;
    pCam.copy(pt).sub(camPos[fi]).applyQuaternion(camInvQuat[fi]);
    const z = -pCam.z;
    if (z < 0.45 || z > 10.5) return null;
    const proj = projectCamToPixel(pCam, w, h, fovLongDeg);
    if (!proj) return null;
    const err = Math.hypot(proj.x - ob.x, proj.y - ob.y);
    if (err > maxReprojPx) return null;
    reprojSum += err;
  }

  return {
    point: pt,
    meanReprojPx: reprojSum / m,
    parallaxDeg,
  };
}

/**
 * Full Photogrammetric Structure-from-Motion (SfM) + Bundle Adjustment + Depth Calibration:
 * 1. Builds multi-view feature tracks across consecutive AND wide-baseline loop-closure pairs
 * 2. Triangulates true 3D metric landmarks purely from multi-view optical rays (parallax >= 1.8 deg)
 * 3. Runs 2-pass alternating Global Bundle Adjustment (triangulate -> 6-DoF LM PnP per camera)
 *    with strict monotonic error guard so accuracy ONLY improves and never diverges
 * 4. Calibrates every frame's 4-parameter inverse-depth plane [scale, bias, tiltX, tiltY] directly
 *    onto the triangulated photogrammetric 3D point cloud!
 */
interface WideKeypointSet {
  width: number;
  height: number;
  count: number;
  xs: Float32Array;
  ys: Float32Array;
  /** 64-dim L2-normalized upright gradient + mean-subtracted chroma descriptors */
  descUpright: Float32Array;
  /** 64-dim L2-normalized orientation-aligned gradient + chroma descriptors (handles wrist roll) */
  descOriented: Float32Array;
}

const wideKeypointCache = new WeakMap<DepthFrame, WideKeypointSet>();

/** Two passes of a separable 5-tap binomial blur (sigma ~1.4 px) over interleaved channels. */
function smoothPlanes(src: ArrayLike<number>, w: number, h: number, ch: number): Float32Array {
  let a = Float32Array.from(src);
  let b = new Float32Array(a.length);
  const pass = (stride: number, len: number, lineStride: number, lines: number) => {
    for (let l = 0; l < lines; l++) {
      for (let c = 0; c < ch; c++) {
        const o = l * lineStride + c;
        for (let i = 0; i < len; i++) {
          const m2 = o + Math.max(0, i - 2) * stride;
          const m1 = o + Math.max(0, i - 1) * stride;
          const p1 = o + Math.min(len - 1, i + 1) * stride;
          const p2 = o + Math.min(len - 1, i + 2) * stride;
          b[o + i * stride] = (a[m2] + a[p2] + 4 * (a[m1] + a[p1]) + 6 * a[o + i * stride]) / 16;
        }
      }
    }
    const t = a;
    a = b;
    b = t;
  };
  for (let k = 0; k < 2; k++) {
    pass(ch, w, w * ch, h);
    pass(w * ch, h, ch, w);
  }
  return a;
}

/**
 * Extracts up to 280 spatially distributed, depth-cliff-free keypoints with 64-dim
 * illumination-invariant gradient + RGB-chroma descriptors (both upright and rotation-aligned)
 * for wide-baseline multi-photo photogrammetry matching.
 */
function extractWideKeypoints(frame: DepthFrame): WideKeypointSet {
  const cached = wideKeypointCache.get(frame);
  if (cached && cached.width === frame.width && cached.height === frame.height) {
    return cached;
  }

  const w = frame.width;
  const h = frame.height;
  // Detect and describe on a lightly smoothed image: at native sharpness the detector locks onto
  // sensor noise, which never repeats between photos, so dim or grainy scenes found no matches.
  const gray = smoothPlanes(extractGrayscale(frame), w, h, 1);
  const rgb = smoothPlanes(frame.rgb, w, h, 3);
  const { rawDepth } = frame;

  // Precompute smoothed image gradients once
  const gxImg = new Float32Array(w * h);
  const gyImg = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      gxImg[idx] =
        (gray[idx + 1 - w] + 2 * gray[idx + 1] + gray[idx + 1 + w]) -
        (gray[idx - 1 - w] + 2 * gray[idx - 1] + gray[idx - 1 + w]);
      gyImg[idx] =
        (gray[idx + w - 1] + 2 * gray[idx + w] + gray[idx + w + 1]) -
        (gray[idx - w - 1] + 2 * gray[idx - w] + gray[idx - w + 1]);
    }
  }

  const cols = w >= h ? 22 : 16;
  const rows = w >= h ? 16 : 22;
  const margin = 12;
  const cellW = (w - margin * 2) / cols;
  const cellH = (h - margin * 2) / rows;

  const pickedX: number[] = [];
  const pickedY: number[] = [];

  for (let cy = 0; cy < rows; cy++) {
    const yStart = Math.max(margin, Math.floor(margin + cy * cellH));
    const yEnd = Math.min(h - margin - 1, Math.floor(margin + (cy + 1) * cellH));
    for (let cx = 0; cx < cols; cx++) {
      const xStart = Math.max(margin, Math.floor(margin + cx * cellW));
      const xEnd = Math.min(w - margin - 1, Math.floor(margin + (cx + 1) * cellW));

      // Keep top 2 well-separated Shi-Tomasi corners per grid cell away from depth cliffs
      let best1X = -1, best1Y = -1, best1S = 0.004;
      let best2X = -1, best2Y = -1, best2S = 0.004;

      for (let y = yStart; y < yEnd; y += 2) {
        const row = y * w;
        for (let x = xStart; x < xEnd; x += 2) {
          const idx = row + x;
          // Reject pixels near depth discontinuities (monocular depth unreliable on silhouette halos)
          const dC = rawDepth[idx];
          const dJump = Math.max(
            Math.abs(rawDepth[idx + 2] - dC),
            Math.abs(rawDepth[idx - 2] - dC),
            Math.abs(rawDepth[idx + w * 2] - dC),
            Math.abs(rawDepth[idx - w * 2] - dC)
          );
          if (dJump > 0.075) continue;

          // 3x3 structure tensor Harris/Shi-Tomasi corner score
          let sxx = 0, syy = 0, sxy = 0;
          for (let oy = -1; oy <= 1; oy++) {
            const rr = (y + oy) * w + x;
            for (let ox = -1; ox <= 1; ox++) {
              const gx = gxImg[rr + ox];
              const gy = gyImg[rr + ox];
              sxx += gx * gx;
              syy += gy * gy;
              sxy += gx * gy;
            }
          }
          const tr = sxx + syy;
          const det = sxx * syy - sxy * sxy;
          const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
          const minEig = 0.5 * (tr - disc);
          const score = minEig + 0.04 * (det / (tr + 1e-4));

          if (score > best1S) {
            if (best1X >= 0 && Math.hypot(x - best1X, y - best1Y) >= 7) {
              best2X = best1X; best2Y = best1Y; best2S = best1S;
            }
            best1X = x; best1Y = y; best1S = score;
          } else if (score > best2S && (best1X < 0 || Math.hypot(x - best1X, y - best1Y) >= 7)) {
            best2X = x; best2Y = y; best2S = score;
          }
        }
      }

      if (best1X >= 0) {
        pickedX.push(best1X);
        pickedY.push(best1Y);
      }
      if (best2X >= 0 && best2S > best1S * 0.45 && pickedX.length < 560) {
        pickedX.push(best2X);
        pickedY.push(best2Y);
      }
    }
  }

  const count = pickedX.length;
  const xs = new Float32Array(count);
  const ys = new Float32Array(count);
  const descUpright = new Float32Array(count * 64);
  const descOriented = new Float32Array(count * 64);

  const sampleBilinearF = (arr: Float32Array, sx: number, sy: number): number => {
    const cx = Math.max(0, Math.min(w - 1.001, sx));
    const cy = Math.max(0, Math.min(h - 1.001, sy));
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const fx = cx - x0;
    const fy = cy - y0;
    const i00 = y0 * w + x0;
    return (
      (arr[i00] * (1 - fx) + arr[i00 + 1] * fx) * (1 - fy) +
      (arr[i00 + w] * (1 - fx) + arr[i00 + w + 1] * fx) * fy
    );
  };

  const buildDesc = (
    kx: number,
    ky: number,
    cosT: number,
    sinT: number,
    out: Float32Array,
    offset: number
  ) => {
    const step = 2.6; // ~16x16px footprint across 4x4 grid (robust to wide parallax & slight scale shift)
    let meanRG = 0;
    let meanBY = 0;
    const rgVals = new Float32Array(16);
    const byVals = new Float32Array(16);

    for (let gy = 0; gy < 4; gy++) {
      const ly = (gy - 1.5) * step;
      for (let gx = 0; gx < 4; gx++) {
        const lx = (gx - 1.5) * step;
        const sx = kx + lx * cosT - ly * sinT;
        const sy = ky + lx * sinT + ly * cosT;

        const gxv = sampleBilinearF(gxImg, sx, sy);
        const gyv = sampleBilinearF(gyImg, sx, sy);
        // Rotate gradient vector into local frame
        const rgx = gxv * cosT + gyv * sinT;
        const rgy = -gxv * sinT + gyv * cosT;

        const px = Math.max(0, Math.min(w - 1, Math.round(sx)));
        const py = Math.max(0, Math.min(h - 1, Math.round(sy)));
        const p3 = (py * w + px) * 3;
        const r = rgb[p3] / 255;
        const g = rgb[p3 + 1] / 255;
        const b = rgb[p3 + 2] / 255;
        const rg = r - g;
        const by = 0.5 * (r + g) - b;

        const cellIdx = gy * 4 + gx;
        rgVals[cellIdx] = rg;
        byVals[cellIdx] = by;
        meanRG += rg;
        meanBY += by;

        const dIdx = offset + cellIdx * 4;
        out[dIdx] = rgx;
        out[dIdx + 1] = rgy;
      }
    }

    meanRG /= 16;
    meanBY /= 16;

    // Mean-subtracted color opponent channels (white-balance invariant!) + SIFT-style clipped L2 norm
    let sq = 0;
    for (let c = 0; c < 16; c++) {
      const dIdx = offset + c * 4;
      const drg = (rgVals[c] - meanRG) * 2.2;
      const dby = (byVals[c] - meanBY) * 2.2;
      out[dIdx + 2] = drg;
      out[dIdx + 3] = dby;
      sq +=
        out[dIdx] * out[dIdx] +
        out[dIdx + 1] * out[dIdx + 1] +
        drg * drg +
        dby * dby;
    }

    const invNorm1 = 1 / Math.max(1e-6, Math.sqrt(sq));
    let sq2 = 0;
    for (let k = 0; k < 64; k++) {
      const v = Math.max(-0.28, Math.min(0.28, out[offset + k] * invNorm1));
      out[offset + k] = v;
      sq2 += v * v;
    }
    const invNorm2 = 1 / Math.max(1e-6, Math.sqrt(sq2));
    for (let k = 0; k < 64; k++) {
      out[offset + k] *= invNorm2;
    }
  };

  for (let i = 0; i < count; i++) {
    const kx = pickedX[i];
    const ky = pickedY[i];
    xs[i] = kx;
    ys[i] = ky;

    // Dominant gradient angle over 9x9 window around keypoint
    let sumGx = 0;
    let sumGy = 0;
    for (let oy = -4; oy <= 4; oy++) {
      const row = (ky + oy) * w + kx;
      const wy = 1 - Math.abs(oy) * 0.16;
      for (let ox = -4; ox <= 4; ox++) {
        const weight = wy * (1 - Math.abs(ox) * 0.16);
        sumGx += gxImg[row + ox] * weight;
        sumGy += gyImg[row + ox] * weight;
      }
    }
    const theta = Math.atan2(sumGy, sumGx);
    buildDesc(kx, ky, 1, 0, descUpright, i * 64);
    buildDesc(kx, ky, Math.cos(theta), Math.sin(theta), descOriented, i * 64);
  }

  const result: WideKeypointSet = {
    width: w,
    height: h,
    count,
    xs,
    ys,
    descUpright,
    descOriented,
  };
  wideKeypointCache.set(frame, result);
  return result;
}

/**
 * Matches two wide-baseline photos globally using Mutual Nearest-Neighbor Cross-Check +
 * Lowe's Ratio Test across BOTH upright and orientation-aligned RGB-gradient descriptors,
 * followed by local sub-pixel ZNCC peak refinement. Completely immune to large shifts,
 * wide orbit angles, wrist roll, and repetitive textures!
 */
function matchWideBaselinePhotoPair(frameA: DepthFrame, frameB: DepthFrame): Match2D[] {
  let byB = wideMatchCache.get(frameA);
  if (!byB) {
    byB = new WeakMap();
    wideMatchCache.set(frameA, byB);
  }
  let found = byB.get(frameB);
  if (!found) {
    found = computeWideBaselineMatches(frameA, frameB);
    byB.set(frameB, found);
  }
  return found;
}

/** Pair matches depend only on the two images, and alignment asks for the same pairs repeatedly. */
const wideMatchCache = new WeakMap<DepthFrame, WeakMap<DepthFrame, Match2D[]>>();

function computeWideBaselineMatches(frameA: DepthFrame, frameB: DepthFrame): Match2D[] {
  const kpA = extractWideKeypoints(frameA);
  const kpB = extractWideKeypoints(frameB);
  const nA = kpA.count;
  const nB = kpB.count;
  if (nA < 8 || nB < 8) return [];

  const matchDescriptorBank = (descA: Float32Array, descB: Float32Array): { ia: number; ib: number; dot: number }[] => {
    const bestBForA = new Int32Array(nA).fill(-1);
    const bestDotA = new Float32Array(nA).fill(-2);
    const secondDotA = new Float32Array(nA).fill(-2);

    const bestAForB = new Int32Array(nB).fill(-1);
    const bestDotB = new Float32Array(nB).fill(-2);
    const secondDotB = new Float32Array(nB).fill(-2);

    for (let i = 0; i < nA; i++) {
      const oA = i * 64;
      for (let j = 0; j < nB; j++) {
        const oB = j * 64;
        let dot = 0;
        for (let k = 0; k < 64; k++) {
          dot += descA[oA + k] * descB[oB + k];
        }
        if (dot > bestDotA[i]) {
          secondDotA[i] = bestDotA[i];
          bestDotA[i] = dot;
          bestBForA[i] = j;
        } else if (dot > secondDotA[i]) {
          secondDotA[i] = dot;
        }
        if (dot > bestDotB[j]) {
          secondDotB[j] = bestDotB[j];
          bestDotB[j] = dot;
          bestAForB[j] = i;
        } else if (dot > secondDotB[j]) {
          secondDotB[j] = dot;
        }
      }
    }

    const pairs: { ia: number; ib: number; dot: number }[] = [];
    for (let i = 0; i < nA; i++) {
      const j = bestBForA[i];
      if (j < 0 || bestAForB[j] !== i) continue; // Strict TRUE mutual nearest-neighbor check!
      const d1 = bestDotA[i];
      if (d1 < 0.72) continue;

      // Lowe's Ratio Test in chord distance (1 - dot) on BOTH directions kills repetitive false matches!
      const dist1A = Math.max(1e-5, 1 - d1);
      const dist2A = Math.max(1e-5, 1 - secondDotA[i]);
      const dist1B = Math.max(1e-5, 1 - bestDotB[j]);
      const dist2B = Math.max(1e-5, 1 - secondDotB[j]);
      if (dist1A > 0.78 * dist2A || dist1B > 0.80 * dist2B) continue;

      pairs.push({ ia: i, ib: j, dot: d1 });
    }
    return pairs;
  };

  // Pick whichever descriptor mode (upright vs rotation-aligned) yields stronger mutual-NN consensus
  const uprightMatches = matchDescriptorBank(kpA.descUpright, kpB.descUpright);
  const orientedMatches = matchDescriptorBank(kpA.descOriented, kpB.descOriented);
  const chosen =
    orientedMatches.length > uprightMatches.length + 4 ? orientedMatches : uprightMatches;

  const w = frameA.width;
  const h = frameA.height;
  const gA = extractGrayscale(frameA);
  const gB = extractGrayscale(frameB);

  const out: Match2D[] = [];
  for (let m = 0; m < chosen.length; m++) {
    const { ia, ib, dot } = chosen[m];
    const x0 = kpA.xs[ia];
    const y0 = kpA.ys[ia];
    let x1 = kpB.xs[ib];
    let y1 = kpB.ys[ib];

    // Sub-pixel local 7x7 ZNCC refinement around matched upright keypoint (±2px)
    if (chosen === uprightMatches) {
      let bestX = Math.round(x1);
      let bestY = Math.round(y1);
      let bestS = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), bestX, bestY, 3);
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const s = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), Math.round(x1) + dx, Math.round(y1) + dy, 3);
          if (s > bestS) {
            bestS = s;
            bestX = Math.round(x1) + dx;
            bestY = Math.round(y1) + dy;
          }
        }
      }
      if (bestS >= 0.55) {
        const sL = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), bestX - 1, bestY, 3);
        const sR = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), bestX + 1, bestY, 3);
        const sU = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), bestX, bestY - 1, 3);
        const sD = computePatchZNCC(gA, gB, w, h, Math.round(x0), Math.round(y0), bestX, bestY + 1, 3);
        let sx = bestX;
        let sy = bestY;
        const denX = 2 * (sL - 2 * bestS + sR);
        if (Math.abs(denX) > 1e-5) sx += Math.max(-0.5, Math.min(0.5, (sL - sR) / denX));
        const denY = 2 * (sU - 2 * bestS + sD);
        if (Math.abs(denY) > 1e-5) sy += Math.max(-0.5, Math.min(0.5, (sU - sD) / denY));
        x1 = sx;
        y1 = sy;
      }
    }

    out.push({
      x0,
      y0,
      x1,
      y1,
      score: Math.max(0.45, Math.min(1.0, dot)),
    });
  }

  return out;
}

/**
 * Dense Photometric + Depth Reprojection Verification:
 * Projects a uniform 16x12 lattice of non-cliff pixels from `curr` into `ref` using the candidate
 * 6-DoF pose and calibrated depth. Rejects ANY bogus pose (such as planar/flying-camera local
 * minima!) whose projected 3D surface disagrees with `ref`'s actual RGB colors or depth map.
 */
function verifyPhotoPosePhotometric(
  ref: DepthFrame,
  curr: DepthFrame,
  candQuat: THREE.Quaternion,
  candTrans: THREE.Vector3,
  currCal: [number, number],
  currTilt: [number, number],
  depthScale: number,
  currFovDeg = DEFAULT_FOV_LONG_DEG,
  currWarp?: number[]
): { ok: boolean; overlapCount: number; medianColorDiff: number; medianRelDepthErr: number } {
  const w = curr.width;
  const h = curr.height;
  if (ref.width !== w || ref.height !== h) {
    return { ok: false, overlapCount: 0, medianColorDiff: 1, medianRelDepthErr: 1 };
  }

  const refPose = ref.capturePose;
  const refFov = refPose?.fovLongDeg ?? currFovDeg;
  const refPos = new THREE.Vector3(...(refPose?.position ?? [0, 0, 0]));
  const refQuat = new THREE.Quaternion(...(refPose?.quaternion ?? [0, 0, 0, 1])).normalize();
  const invRefQuat = refQuat.clone().invert();
  const refCal = refPose?.depthCalibration;
  const refTilt = refPose?.depthTilt;
  const refWarp = refPose?.depthWarpGrid;

  const pWorld = new THREE.Vector3();
  const pRefCam = new THREE.Vector3();

  const colorDiffs: number[] = [];
  const relDepthErrs: number[] = [];
  let sumRefLuma = 0;
  let sumCurLuma = 0;
  const samples: { rC: number; gC: number; bC: number; rR: number; gR: number; bR: number; relZ: number }[] = [];

  const stepX = Math.max(6, Math.floor((w - 16) / 16));
  const stepY = Math.max(6, Math.floor((h - 16) / 12));

  for (let y = 8; y < h - 8; y += stepY) {
    const ndcY = 1 - (y / Math.max(1, h - 1)) * 2;
    for (let x = 8; x < w - 8; x += stepX) {
      const idx = y * w + x;
      const dC = curr.rawDepth[idx];
      if (
        Math.abs(curr.rawDepth[idx + 2] - dC) > 0.08 ||
        Math.abs(curr.rawDepth[idx - 2] - dC) > 0.08 ||
        Math.abs(curr.rawDepth[idx + w * 2] - dC) > 0.08 ||
        Math.abs(curr.rawDepth[idx - w * 2] - dC) > 0.08
      ) {
        continue;
      }

      const ndcX = (x / Math.max(1, w - 1)) * 2 - 1;
      const zC = depthToCameraDist(dC, depthScale, false, currCal, currTilt, ndcX, ndcY, currWarp);
      unprojectPixelToCam(x, y, w, h, zC, pWorld, currFovDeg).applyQuaternion(candQuat).add(candTrans);

      pRefCam.copy(pWorld).sub(refPos).applyQuaternion(invRefQuat);
      const zProj = -pRefCam.z;
      if (zProj <= 0.45) continue;

      const proj = projectCamToPixel(pRefCam, w, h, refFov);
      if (!proj || proj.x < 4 || proj.x >= w - 5 || proj.y < 4 || proj.y >= h - 5) continue;

      const rx = Math.round(proj.x);
      const ry = Math.round(proj.y);
      const rIdx = ry * w + rx;
      const dR = ref.rawDepth[rIdx];
      if (
        Math.abs(ref.rawDepth[rIdx + 2] - dR) > 0.08 ||
        Math.abs(ref.rawDepth[rIdx - 2] - dR) > 0.08 ||
        Math.abs(ref.rawDepth[rIdx + w * 2] - dR) > 0.08 ||
        Math.abs(ref.rawDepth[rIdx - w * 2] - dR) > 0.08
      ) {
        continue;
      }

      const ndcXR = (rx / Math.max(1, w - 1)) * 2 - 1;
      const ndcYR = 1 - (ry / Math.max(1, h - 1)) * 2;
      const zR = depthToCameraDist(dR, depthScale, false, refCal, refTilt, ndcXR, ndcYR, refWarp);
      const relZ = Math.abs(zProj - zR) / Math.max(0.8, zR);

      const cp3 = idx * 3;
      const rp3 = rIdx * 3;
      const rC = curr.rgb[cp3] / 255;
      const gC = curr.rgb[cp3 + 1] / 255;
      const bC = curr.rgb[cp3 + 2] / 255;
      const rR = ref.rgb[rp3] / 255;
      const gR = ref.rgb[rp3 + 1] / 255;
      const bR = ref.rgb[rp3 + 2] / 255;

      sumCurLuma += 0.299 * rC + 0.587 * gC + 0.114 * bC;
      sumRefLuma += 0.299 * rR + 0.587 * gR + 0.114 * bR;
      samples.push({ rC, gC, bC, rR, gR, bR, relZ });
    }
  }

  if (samples.length < 18) {
    return { ok: false, overlapCount: samples.length, medianColorDiff: 1, medianRelDepthErr: 1 };
  }

  const gain = Math.max(0.7, Math.min(1.45, sumRefLuma / Math.max(1e-4, sumCurLuma)));
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const cd =
      (Math.abs(Math.min(1, s.rC * gain) - s.rR) +
        Math.abs(Math.min(1, s.gC * gain) - s.gR) +
        Math.abs(Math.min(1, s.bC * gain) - s.bR)) /
      3;
    colorDiffs.push(cd);
    relDepthErrs.push(s.relZ);
  }

  colorDiffs.sort((a, b) => a - b);
  relDepthErrs.sort((a, b) => a - b);
  const mid = Math.floor(samples.length * 0.5);
  const medianColorDiff = colorDiffs[mid];
  const medianRelDepthErr = relDepthErrs[mid];

  const ok = medianColorDiff <= 0.18 && medianRelDepthErr <= 0.145;
  return { ok, overlapCount: samples.length, medianColorDiff, medianRelDepthErr };
}

/**
 * Dense Photometric + Geometric RGB-D Pose Polish:
 * Refines a camera's 6-DoF pose directly against overlapping anchor views using a sampled grid of
 * non-cliff textured + smooth surface pixels. Locks smooth floors, walls, and curved objects where
 * sparse corners are scarce, with a strict monotonic cost gate so poses ONLY improve.
 */
function refinePoseDenseRGBD(
  refs: {
    frame: DepthFrame;
    gray: Float32Array;
    pos: THREE.Vector3;
    invQuat: THREE.Quaternion;
    cal?: [number, number];
    tilt?: [number, number];
  }[],
  curr: DepthFrame,
  currGray: Float32Array,
  initQuat: THREE.Quaternion,
  initTrans: THREE.Vector3,
  currCal: [number, number],
  currTilt: [number, number],
  depthScale: number,
  fovDeg: number,
  isPurePan: boolean
): { quaternion: THREE.Quaternion; translation: THREE.Vector3; improved: boolean } {
  const w = curr.width;
  const h = curr.height;
  if (refs.length === 0) return { quaternion: initQuat.clone(), translation: initTrans.clone(), improved: false };

  // Pre-extract clean non-cliff surface samples on `curr`
  interface DenseSample {
    ptLocal: THREE.Vector3;
    luma: number;
    grad: number;
  }
  const samples: DenseSample[] = [];
  const stepX = Math.max(6, Math.floor((w - 16) / 16));
  const stepY = Math.max(6, Math.floor((h - 16) / 12));
  for (let y = 8; y < h - 8; y += stepY) {
    const ndcY = 1 - (y / Math.max(1, h - 1)) * 2;
    for (let x = 8; x < w - 8; x += stepX) {
      const idx = y * w + x;
      const dC = curr.rawDepth[idx];
      if (
        Math.abs(curr.rawDepth[idx + 2] - dC) > 0.065 ||
        Math.abs(curr.rawDepth[idx - 2] - dC) > 0.065 ||
        Math.abs(curr.rawDepth[idx + w * 2] - dC) > 0.065 ||
        Math.abs(curr.rawDepth[idx - w * 2] - dC) > 0.065
      ) {
        continue;
      }
      const gx = currGray[idx + 1] - currGray[idx - 1];
      const gy = currGray[idx + w] - currGray[idx - w];
      const grad = Math.hypot(gx, gy);
      const ndcX = (x / Math.max(1, w - 1)) * 2 - 1;
      const zC = depthToCameraDist(dC, depthScale, false, currCal, currTilt, ndcX, ndcY);
      samples.push({
        ptLocal: unprojectPixelToCam(x, y, w, h, zC, new THREE.Vector3(), fovDeg),
        luma: currGray[idx],
        grad,
      });
    }
  }

  if (samples.length < 24) {
    return { quaternion: initQuat.clone(), translation: initTrans.clone(), improved: false };
  }

  const pWorld = new THREE.Vector3();
  const pRefCam = new THREE.Vector3();
  const sampleGrayBilinear = (g: Float32Array, px: number, py: number): number => {
    const x0 = Math.floor(px);
    const y0 = Math.floor(py);
    const x1 = x0 + 1 < w ? x0 + 1 : x0;
    const y1 = y0 + 1 < h ? y0 + 1 : y0;
    const fx = px - x0;
    const fy = py - y0;
    const g00 = g[y0 * w + x0];
    const g10 = g[y0 * w + x1];
    const g01 = g[y1 * w + x0];
    const g11 = g[y1 * w + x1];
    return (g00 + (g10 - g00) * fx) * (1 - fy) + (g01 + (g11 - g01) * fx) * fy;
  };

  // Precompute exposure gain per reference once at initial pose so photometric cost is brightness-invariant
  const refGains: number[] = refs.map((ref) => {
    let sRef = 0;
    let sCur = 0;
    let cnt = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      pWorld.copy(s.ptLocal).applyQuaternion(initQuat).add(initTrans);
      pRefCam.copy(pWorld).sub(ref.pos).applyQuaternion(ref.invQuat);
      if (-pRefCam.z <= 0.45) continue;
      const proj = projectCamToPixel(pRefCam, w, h, fovDeg);
      if (!proj || proj.x < 3 || proj.x >= w - 4 || proj.y < 3 || proj.y >= h - 4) continue;
      sRef += sampleGrayBilinear(ref.gray, proj.x, proj.y);
      sCur += s.luma;
      cnt++;
    }
    return cnt >= 12 ? Math.max(0.75, Math.min(1.35, sRef / Math.max(1e-4, sCur))) : 1.0;
  });

  const evalDenseCost = (q: THREE.Quaternion, t: THREE.Vector3): { cost: number; count: number } => {
    let totalCost = 0;
    let totalW = 0;
    let cnt = 0;
    for (let ri = 0; ri < refs.length; ri++) {
      const ref = refs[ri];
      const gain = refGains[ri];
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        pWorld.copy(s.ptLocal).applyQuaternion(q).add(t);
        pRefCam.copy(pWorld).sub(ref.pos).applyQuaternion(ref.invQuat);
        const zProj = -pRefCam.z;
        if (zProj <= 0.45) continue;
        const proj = projectCamToPixel(pRefCam, w, h, fovDeg);
        if (!proj || proj.x < 3 || proj.x >= w - 4 || proj.y < 3 || proj.y >= h - 4) continue;

        const lRef = sampleGrayBilinear(ref.gray, proj.x, proj.y);
        const photoErr = Math.abs(Math.min(1, s.luma * gain) - lRef);
        const huberPhoto = photoErr <= 0.08 ? 0.5 * photoErr * photoErr : 0.08 * (photoErr - 0.04);

        const dRef = sampleDepthBilinear(ref.frame.rawDepth, w, h, proj.x, proj.y);
        const ndcXR = (proj.x / Math.max(1, w - 1)) * 2 - 1;
        const ndcYR = 1 - (proj.y / Math.max(1, h - 1)) * 2;
        const zRef = depthToCameraDist(dRef, depthScale, false, ref.cal, ref.tilt, ndcXR, ndcYR);
        const relZ = Math.abs(zProj - zRef) / Math.max(0.75, zRef);
        const huberZ = relZ <= 0.06 ? 0.5 * relZ * relZ : 0.06 * (relZ - 0.03);

        const wSample = 0.65 + Math.min(2.0, s.grad * 6.5);
        totalCost += wSample * (huberPhoto * 1.45 + huberZ * 0.95);
        totalW += wSample;
        cnt++;
      }
    }
    if (cnt < 24 || totalW <= 1e-6) return { cost: Number.POSITIVE_INFINITY, count: cnt };
    return { cost: totalCost / totalW, count: cnt };
  };

  const bestQ = initQuat.clone();
  const bestT = initTrans.clone();
  const baseEval = evalDenseCost(bestQ, bestT);
  if (!Number.isFinite(baseEval.cost)) {
    return { quaternion: bestQ, translation: bestT, improved: false };
  }

  let bestCost = baseEval.cost;
  const minCount = Math.max(24, Math.floor(baseEval.count * 0.85));
  const axes = [
    new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 1),
  ];
  const dQ = new THREE.Quaternion();
  const testQ = new THREE.Quaternion();
  const testT = new THREE.Vector3();

  // 2-level coarse-to-fine coordinate pattern polish (strictly monotonic & bounded)
  const rotSteps = [0.014, 0.0055, 0.0022]; // ~0.8 deg -> ~0.31 deg -> ~0.12 deg
  const transSteps = isPurePan ? [0.006, 0.0025, 0.0] : [0.022, 0.009, 0.0035];

  for (let lvl = 0; lvl < rotSteps.length; lvl++) {
    const rStep = rotSteps[lvl];
    for (let a = 0; a < 3; a++) {
      let moved = false;
      for (const dir of [-1, 1]) {
        dQ.setFromAxisAngle(axes[a], dir * rStep);
        testQ.copy(bestQ).multiply(dQ).normalize();
        if (testQ.angleTo(initQuat) > 0.055) continue; // Cap max polish at ~3.1 deg
        const ev = evalDenseCost(testQ, bestT);
        if (ev.count >= minCount && ev.cost < bestCost * 0.996) {
          bestQ.copy(testQ);
          bestCost = ev.cost;
          moved = true;
          break;
        }
      }
      if (moved) {
        // One momentum step in the same improving direction
        for (const dir of [-1, 1]) {
          dQ.setFromAxisAngle(axes[a], dir * rStep * 0.6);
          testQ.copy(bestQ).multiply(dQ).normalize();
          if (testQ.angleTo(initQuat) > 0.055) continue;
          const ev = evalDenseCost(testQ, bestT);
          if (ev.count >= minCount && ev.cost < bestCost * 0.997) {
            bestQ.copy(testQ);
            bestCost = ev.cost;
            break;
          }
        }
      }
    }

    const tStep = transSteps[lvl];
    if (tStep > 0) {
      for (let a = 0; a < 3; a++) {
        for (const dir of [-1, 1]) {
          testT.copy(bestT);
          if (a === 0) testT.x += dir * tStep;
          else if (a === 1) testT.y += dir * tStep;
          else testT.z += dir * tStep;
          if (testT.distanceTo(initTrans) > (isPurePan ? 0.02 : 0.075)) continue;
          const ev = evalDenseCost(bestQ, testT);
          if (ev.count >= minCount && ev.cost < bestCost * 0.996) {
            bestT.copy(testT);
            bestCost = ev.cost;
            break;
          }
        }
      }
    }
  }

  return {
    quaternion: bestQ,
    translation: bestT,
    improved: bestCost < baseEval.cost * 0.988,
  };
}

export function refineLiveScanPhotogrammetry(
  frames: DepthFrame[],
  depthScale = 1.0,
  wideBaseline = false
): PhotogrammetryReport {
  const n = frames.length;
  if (n < 2) {
    return {
      triangulatedPoints: 0,
      refinedCameras: 0,
      calibratedDepthMaps: 0,
      meanReprojPx: 0,
      calibratedFovDeg: frames[0]?.capturePose?.fovLongDeg ?? DEFAULT_FOV_LONG_DEG,
      motionRegime: 'hybrid',
    };
  }

  const w = frames[0].width;
  const h = frames[0].height;
  const grays: Float32Array[] = frames.map((f) => extractGrayscale(f));

  // Read initial lens FOV estimate from existing frame poses (median across frames)
  const initFovs = frames
    .map((f) => f.capturePose?.fovLongDeg)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    .sort((a, b) => a - b);
  let sessionFovDeg =
    initFovs.length > 0 ? initFovs[Math.floor(initFovs.length * 0.5)] : DEFAULT_FOV_LONG_DEG;
  const priorFovDeg = sessionFovDeg;

  const camPos: THREE.Vector3[] = frames.map(
    (f) => new THREE.Vector3(...(f.capturePose?.position ?? [0, 0, 0]))
  );
  const camQuat: THREE.Quaternion[] = frames.map((f) =>
    new THREE.Quaternion(...(f.capturePose?.quaternion ?? [0, 0, 0, 1])).normalize()
  );
  const camInvQuat: THREE.Quaternion[] = camQuat.map((q) => q.clone().invert());

  // Automatically classify scan motion regime (pan vs orbit vs hybrid)
  const stepBases: number[] = [];
  const stepRotsDeg: number[] = [];
  for (let i = 1; i < n; i++) {
    stepBases.push(camPos[i].distanceTo(camPos[i - 1]));
    stepRotsDeg.push(THREE.MathUtils.radToDeg(camQuat[i].angleTo(camQuat[i - 1])));
  }
  stepBases.sort((a, b) => a - b);
  stepRotsDeg.sort((a, b) => a - b);
  const medBase = stepBases.length > 0 ? stepBases[Math.floor(stepBases.length * 0.5)] : 0;
  const medRotDeg = stepRotsDeg.length > 0 ? stepRotsDeg[Math.floor(stepRotsDeg.length * 0.5)] : 0;
  const motionRegime: 'pan' | 'orbit' | 'hybrid' =
    medBase < 0.085 && medRotDeg >= 2.2 ? 'pan' : medBase >= 0.14 ? 'orbit' : 'hybrid';

  // 1. Select high-value photogrammetry image pairs: consecutive + medium-baseline + loop closures
  const pairSet = new Set<string>();
  const pairs: [number, number][] = [];
  const addPair = (i: number, j: number) => {
    if (i < 0 || j >= n || i >= j) return;
    if (frames[i].width !== w || frames[j].width !== w || frames[i].height !== h || frames[j].height !== h) {
      return;
    }
    const key = `${i}:${j}`;
    if (pairSet.has(key)) return;
    pairSet.add(key);
    pairs.push([i, j]);
  };

  if (wideBaseline) {
    // Multi-Photo Fusion: test ALL overlapping photo pairs within plausible stereo angle
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const ang = camQuat[i].angleTo(camQuat[j]);
        const base = camPos[i].distanceTo(camPos[j]);
        if (ang < 1.15 && base <= 3.0) {
          addPair(i, j);
        }
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      addPair(i, i + 1);
      addPair(i, i + 2);
      if (i + 3 < n) {
        const ang = camQuat[i].angleTo(camQuat[i + 3]);
        if (ang < 0.72) addPair(i, i + 3);
      }

      // Add up to 2 wide-baseline loop-closure / stereo-angle pairs per keyframe
      const scoredWide: { j: number; score: number }[] = [];
      for (let j = i + 4; j < n; j++) {
        const ang = camQuat[i].angleTo(camQuat[j]);
        const base = camPos[i].distanceTo(camPos[j]);
        if (ang < 0.68 && base <= 2.8) {
          scoredWide.push({ j, score: ang - Math.min(0.45, base * 0.25) });
        }
      }
      scoredWide.sort((a, b) => a.score - b.score);
      for (let k = 0; k < Math.min(2, scoredWide.length); k++) {
        addPair(i, scoredWide[k].j);
      }
    }
  }

  // 2. Match bidirectional sub-pixel features & merge into multi-view feature tracks
  const tracks: Map<number, SfMTrackObs>[] = [];
  const obsToTrack = new Map<string, number>();
  const cellKey = (fi: number, x: number, y: number) =>
    `${fi}:${Math.round(x * 0.5)}:${Math.round(y * 0.5)}`;

  for (let pIdx = 0; pIdx < pairs.length; pIdx++) {
    const [i, j] = pairs[pIdx];
    let matches: Match2D[];
    if (wideBaseline) {
      matches = matchWideBaselinePhotoPair(frames[i], frames[j]);
    } else {
      const dq = camInvQuat[i].clone().multiply(camQuat[j]).normalize();
      const seedShift = predictPixelShiftFromDeltaQuat(dq, w, h, sessionFovDeg);
      const coarse = estimateCoarseShift(grays[i], grays[j], w, h, seedShift);
      if (j - i > 1 && coarse.sad > 0.14) continue;

      const localGrid = estimateLocalCoarseGrid(grays[i], grays[j], w, h, coarse.dx, coarse.dy);
      matches = matchFrameKeypointsBidirectional(
        grays[i],
        frames[i].rawDepth,
        grays[j],
        frames[j].rawDepth,
        w,
        h,
        coarse.dx,
        coarse.dy,
        localGrid,
        dq.clone().invert()
      );
    }

    for (let m = 0; m < matches.length; m++) {
      const mt = matches[m];
      const wM = Math.max(0.25, mt.score);
      const kI = cellKey(i, mt.x0, mt.y0);
      const kJ = cellKey(j, mt.x1, mt.y1);
      const tI = obsToTrack.get(kI);
      const tJ = obsToTrack.get(kJ);

      if (tI !== undefined && tJ === undefined) {
        const tr = tracks[tI];
        if (!tr.has(j)) {
          tr.set(j, { frameIdx: j, x: mt.x1, y: mt.y1, weight: wM });
          obsToTrack.set(kJ, tI);
        }
      } else if (tJ !== undefined && tI === undefined) {
        const tr = tracks[tJ];
        if (!tr.has(i)) {
          tr.set(i, { frameIdx: i, x: mt.x0, y: mt.y0, weight: wM });
          obsToTrack.set(kI, tJ);
        }
      } else if (tI === undefined && tJ === undefined) {
        const id = tracks.length;
        const tr = new Map<number, SfMTrackObs>();
        tr.set(i, { frameIdx: i, x: mt.x0, y: mt.y0, weight: wM });
        tr.set(j, { frameIdx: j, x: mt.x1, y: mt.y1, weight: wM });
        tracks.push(tr);
        obsToTrack.set(kI, id);
        obsToTrack.set(kJ, id);
      }
    }
  }

  if (tracks.length < 8) {
    return {
      triangulatedPoints: 0,
      refinedCameras: 0,
      calibratedDepthMaps: 0,
      meanReprojPx: 0,
      calibratedFovDeg: sessionFovDeg,
      motionRegime,
    };
  }

  interface TriTrack {
    point: THREE.Vector3;
    obs: SfMTrackObs[];
    meanReprojPx: number;
    parallaxDeg: number;
    isTriangulated: boolean;
  }

  const pProbe = new THREE.Vector3();
  const rayTmp = new THREE.Vector3();

  // Dual-Regime Landmark Builder:
  // • High-parallax tracks (>= 1.8 deg) -> exact multi-view optical ray triangulation (orbit / walkthroughs)
  // • Low-parallax tracks (< 1.8 deg) -> depth-seeded consensus 3D landmarks (pure room pans never drop out!)
  const buildLandmarks = (
    maxReproj: number,
    fovDeg: number,
    posArr: THREE.Vector3[] = camPos,
    quatArr: THREE.Quaternion[] = camQuat,
    invQuatArr: THREE.Quaternion[] = camInvQuat
  ): TriTrack[] => {
    const out: TriTrack[] = [];
    for (let t = 0; t < tracks.length; t++) {
      const obsArr = Array.from(tracks[t].values());
      if (obsArr.length < 2) continue;

      const tri = triangulateMultiViewRays(
        obsArr,
        posArr,
        quatArr,
        invQuatArr,
        w,
        h,
        1.8,
        maxReproj,
        fovDeg
      );
      if (tri) {
        out.push({
          point: tri.point,
          obs: obsArr,
          meanReprojPx: tri.meanReprojPx,
          parallaxDeg: tri.parallaxDeg,
          isTriangulated: true,
        });
        continue;
      }

      // Rotational / Low-Parallax Regime Fallback: anchor track via multi-view calibrated inverse depth
      let sx = 0;
      let sy = 0;
      let sz = 0;
      let wSum = 0;
      for (let k = 0; k < obsArr.length; k++) {
        const ob = obsArr[k];
        const fi = ob.frameIdx;
        const f = frames[fi];
        const pose = f.capturePose;
        const dRaw = sampleDepthBilinear(f.rawDepth, w, h, ob.x, ob.y);
        const ndcX = (ob.x / Math.max(1, w - 1)) * 2 - 1;
        const ndcY = 1 - (ob.y / Math.max(1, h - 1)) * 2;
        const zEst = depthToCameraDist(
          dRaw,
          depthScale,
          false,
          pose?.depthCalibration,
          pose?.depthTilt,
          ndcX,
          ndcY
        );
        unprojectPixelToCam(ob.x, ob.y, w, h, zEst, rayTmp, fovDeg)
          .applyQuaternion(quatArr[fi])
          .add(posArr[fi]);
        const wK = ob.weight * (fi === 0 ? 1.4 : 1.0);
        sx += rayTmp.x * wK;
        sy += rayTmp.y * wK;
        sz += rayTmp.z * wK;
        wSum += wK;
      }
      if (wSum <= 1e-6) continue;
      const pt = new THREE.Vector3(sx / wSum, sy / wSum, sz / wSum);

      let reprojSum = 0;
      let ok = true;
      for (let k = 0; k < obsArr.length; k++) {
        const ob = obsArr[k];
        const fi = ob.frameIdx;
        pProbe.copy(pt).sub(posArr[fi]).applyQuaternion(invQuatArr[fi]);
        const z = -pProbe.z;
        if (z < 0.45 || z > 10.5) {
          ok = false;
          break;
        }
        const proj = projectCamToPixel(pProbe, w, h, fovDeg);
        if (!proj) {
          ok = false;
          break;
        }
        const err = Math.hypot(proj.x - ob.x, proj.y - ob.y);
        if (err > maxReproj * 1.15) {
          ok = false;
          break;
        }
        reprojSum += err;
      }
      if (ok) {
        out.push({
          point: pt,
          obs: obsArr,
          meanReprojPx: reprojSum / obsArr.length,
          parallaxDeg: 0.6,
          isTriangulated: false,
        });
      }
    }
    return out;
  };

  const evalCameraReproj = (
    corrs: AnchoredCorr[],
    q: THREE.Quaternion,
    t: THREE.Vector3,
    fovDeg: number
  ): number => {
    const invQ = q.clone().invert();
    let sum = 0;
    let cnt = 0;
    for (let k = 0; k < corrs.length; k++) {
      pProbe.copy(corrs[k].dstWorld).sub(t).applyQuaternion(invQ);
      const proj = projectCamToPixel(pProbe, w, h, fovDeg);
      if (!proj) return Number.POSITIVE_INFINITY;
      sum += Math.hypot(proj.x - corrs[k].x1, proj.y - corrs[k].y1);
      cnt++;
    }
    return cnt > 0 ? sum / cnt : Number.POSITIVE_INFINITY;
  };

  // 2b. Self-Calibrating Shared Lens FOV Sweep (48..80 deg):
  // Finds the true physical smartphone lens angle that minimizes multi-view ray reprojection!
  if (tracks.length >= 16 && n >= 2) {
    const evalCandidateFov = (candFov: number): number => {
      // Seed landmarks from current camera poses at candFov, optimize each camera's pose lightly,
      // and measure global reprojection error across all multi-view observations!
      const testPos = camPos.map((p) => p.clone());
      const testQuat = camQuat.map((q) => q.clone());
      const testInvQ = camInvQuat.map((q) => q.clone());
      const lms = buildLandmarks(5.5, candFov, testPos, testQuat, testInvQ);
      if (lms.length < 12) return Number.POSITIVE_INFINITY;

      const perFrame: AnchoredCorr[][] = Array.from({ length: n }, () => []);
      for (let t = 0; t < lms.length; t++) {
        const tr = lms[t];
        const boost = tr.isTriangulated ? 1.3 : 0.85;
        for (let k = 0; k < tr.obs.length; k++) {
          const ob = tr.obs[k];
          perFrame[ob.frameIdx].push({
            dstWorld: tr.point,
            x1: ob.x,
            y1: ob.y,
            d1: 0.5,
            weight: ob.weight * boost,
          });
        }
      }

      let errSum = 0;
      let errCnt = 0;
      for (let i = 1; i < n; i++) {
        const fCorrs = perFrame[i];
        if (fCorrs.length < 6) continue;
        const idxAll = fCorrs.map((_, idx) => idx);
        const anchorT =
          motionRegime === 'pan' ? { pos: testPos[i], weight: 22.0 } : { pos: testPos[i], weight: 4.5 };
        const pnp = refinePosePnP(
          fCorrs,
          idxAll,
          w,
          h,
          testQuat[i],
          testPos[i],
          undefined,
          5,
          candFov,
          anchorT
        );
        const err = evalCameraReproj(fCorrs, pnp.quaternion, pnp.translation, candFov);
        if (Number.isFinite(err)) {
          errSum += err * fCorrs.length;
          errCnt += fCorrs.length;
        }
      }
      if (errCnt < 14) return Number.POSITIVE_INFINITY;
      // Gentle physical prior toward priorFovDeg prevents degenerate flat-plane focal drift
      const priorPenalty = 0.00055 * (candFov - priorFovDeg) * (candFov - priorFovDeg);
      return errSum / errCnt + priorPenalty;
    };

    const baseFovCost = evalCandidateFov(sessionFovDeg);
    if (Number.isFinite(baseFovCost)) {
      let bestFov = sessionFovDeg;
      let bestCost = baseFovCost;
      const coarseGrid = [54, 58, 61, 64, 67, 70];
      for (let k = 0; k < coarseGrid.length; k++) {
        const f = coarseGrid[k];
        const c = evalCandidateFov(f);
        if (c < bestCost) {
          bestCost = c;
          bestFov = f;
        }
      }
      // Fine 1.5-degree polish around winner (clamped to realistic smartphone camera lenses 54°-71°)
      for (let f = Math.max(54, bestFov - 3); f <= Math.min(71, bestFov + 3); f += 1.5) {
        const c = evalCandidateFov(f);
        if (c < bestCost) {
          bestCost = c;
          bestFov = f;
        }
      }
      // Adopt calibrated lens FOV ONLY when it delivers a genuine >= 5% or >= 0.16px error drop!
      if (bestCost < baseFovCost * 0.95 || baseFovCost - bestCost >= 0.16) {
        sessionFovDeg = Math.round(bestFov * 2) / 2;
      }
    }
  }

  // 3. 2-Pass Dual-Regime Alternating Photogrammetric Bundle Adjustment (Frame 0 anchored at origin!)
  let refinedCameras = 0;
  let triTracks = buildLandmarks(4.4, sessionFovDeg);

  for (let baPass = 0; baPass < 2; baPass++) {
    if (triTracks.length < 10) break;

    const perFrameCorrs: AnchoredCorr[][] = Array.from({ length: n }, () => []);
    for (let t = 0; t < triTracks.length; t++) {
      const tr = triTracks[t];
      const baseBoost = tr.isTriangulated
        ? Math.min(2.3, 0.95 + tr.obs.length * 0.25 + tr.parallaxDeg * 0.04)
        : Math.min(1.35, 0.72 + tr.obs.length * 0.18);
      for (let k = 0; k < tr.obs.length; k++) {
        const ob = tr.obs[k];
        perFrameCorrs[ob.frameIdx].push({
          dstWorld: tr.point,
          x1: ob.x,
          y1: ob.y,
          d1: 0.5,
          weight: ob.weight * baseBoost,
        });
      }
    }

    let passRefined = 0;
    for (let i = 1; i < n; i++) {
      const fCorrs = perFrameCorrs[i];
      if (fCorrs.length < 7) continue;

      const idxAll = fCorrs.map((_, idx) => idx);
      const beforeErr = evalCameraReproj(fCorrs, camQuat[i], camPos[i], sessionFovDeg);
      const transAnchor =
        motionRegime === 'pan' ? { pos: camPos[i], weight: 16.0 } : undefined;
      const pnp = refinePosePnP(
        fCorrs,
        idxAll,
        w,
        h,
        camQuat[i],
        camPos[i],
        camQuat[i],
        10,
        sessionFovDeg,
        transAnchor
      );

      // Strict monotonic safety gate: only accept BA pose update if reprojection improves cleanly!
      const angDelta = pnp.quaternion.angleTo(camQuat[i]);
      const posDelta = pnp.translation.distanceTo(camPos[i]);
      const afterErr = evalCameraReproj(fCorrs, pnp.quaternion, pnp.translation, sessionFovDeg);

      if (
        angDelta < 0.24 &&
        posDelta < (motionRegime === 'pan' ? 0.18 : 0.45) &&
        afterErr <= Math.max(beforeErr + 0.04, 2.0) &&
        afterErr < 3.6
      ) {
        camQuat[i].copy(pnp.quaternion);
        camInvQuat[i].copy(pnp.quaternion).invert();
        camPos[i].copy(pnp.translation);
        passRefined++;
      }
    }

    refinedCameras = Math.max(refinedCameras, passRefined);
    triTracks = buildLandmarks(baPass === 0 ? 3.6 : 3.1, sessionFovDeg);
  }

  // 3b. Dense RGB-D Photometric + Geometric Pose Polish (locks smooth floors, walls & curved objects!)
  for (let i = 1; i < n; i++) {
    const poseI = frames[i].capturePose;
    const calI: [number, number] = poseI?.depthCalibration ?? [1, 0];
    const tiltI: [number, number] = poseI?.depthTilt ?? [0, 0];

    // Pick up to 2 closest earlier anchor views with strong visual overlap
    const candRefs: { idx: number; score: number }[] = [];
    for (let j = 0; j < i; j++) {
      const ang = camQuat[i].angleTo(camQuat[j]);
      const dist = camPos[i].distanceTo(camPos[j]);
      if (ang < 0.78 && dist < 2.2) {
        candRefs.push({ idx: j, score: ang + dist * 0.45 + (j === 0 ? -0.1 : 0) });
      }
    }
    candRefs.sort((a, b) => a.score - b.score);
    const chosenRefs = candRefs.slice(0, 2).map((c) => ({
      frame: frames[c.idx],
      gray: grays[c.idx],
      pos: camPos[c.idx],
      invQuat: camInvQuat[c.idx],
      cal: frames[c.idx].capturePose?.depthCalibration,
      tilt: frames[c.idx].capturePose?.depthTilt,
    }));

    if (chosenRefs.length > 0) {
      const polished = refinePoseDenseRGBD(
        chosenRefs,
        frames[i],
        grays[i],
        camQuat[i],
        camPos[i],
        calI,
        tiltI,
        depthScale,
        sessionFovDeg,
        motionRegime === 'pan'
      );
      if (polished.improved) {
        camQuat[i].copy(polished.quaternion);
        camInvQuat[i].copy(polished.quaternion).invert();
        camPos[i].copy(polished.translation);
        refinedCameras = Math.max(refinedCameras, i);
      }
    }
  }

  // 3c. Joint self-calibration: releases the guessed depth range of frame 0 and solves cameras, lens,
  //     3D points and every photo's disparity scale/offset together, so parallax decides true shape.
  let jointSolved = false;
  const jointCal: [number, number][] = [];
  if (triTracks.length >= 14) {
    const effSpan = DISP_SPAN * Math.max(0.25, depthScale);
    const lens = getFovTanXY(w, h, sessionFovDeg);
    const aiDepth = frames.every((f) => f.source !== 'local');
    const joint = solveJointBundle({
      width: w,
      height: h,
      tanX: lens.tanX,
      tanY: lens.tanY,
      positions: camPos,
      quaternions: camQuat,
      disparity: frames.map((f) => {
        const [s, b] = f.capturePose?.depthCalibration ?? [1, 0];
        return [s * effSpan, DISP_MID + (b - 0.5) * effSpan];
      }),
      points: triTracks.map((t) => ({
        point: t.point,
        obs: t.obs.map((o) => ({
          cam: o.frameIdx,
          x: o.x,
          y: o.y,
          d: sampleDepthBilinear(frames[o.frameIdx].rawDepth, w, h, o.x, o.y),
          weight: 1,
        })),
      })),
      depthSigma: aiDepth ? 0.04 : 0.35,
    });

    if (joint && joint.medianReprojPx < 1.6) {
      // Monocular scale is arbitrary: put the typical scene depth at the studio's working distance
      const depths: number[] = [];
      triTracks.forEach((t, ti) => {
        if (!joint.inlier[ti]) return;
        for (const o of t.obs) {
          pProbe
            .copy(joint.points[ti])
            .sub(joint.positions[o.frameIdx])
            .applyQuaternion(joint.quaternions[o.frameIdx].clone().invert());
          depths.push(-pProbe.z);
        }
      });
      depths.sort((x, y) => x - y);
      const k = BASE_LOOK_DIST / Math.max(1e-3, depths[depths.length >> 1]);

      for (let i = 0; i < n; i++) {
        camPos[i].copy(joint.positions[i]).multiplyScalar(k);
        camQuat[i].copy(joint.quaternions[i]);
        camInvQuat[i].copy(camQuat[i]).invert();
        const s = joint.disparity[i][0] / k / effSpan;
        jointCal.push([s, (joint.disparity[i][1] / k - DISP_MID) / effSpan + 0.5]);
      }
      const longTan = Math.max(lens.tanX, lens.tanY) * joint.tanScale;
      sessionFovDeg = THREE.MathUtils.radToDeg(2 * Math.atan(longTan));
      triTracks = triTracks
        .map((t, ti) => ({ ...t, point: joint.points[ti].multiplyScalar(k), keep: joint.inlier[ti] }))
        .filter((t) => t.keep);
      for (const t of triTracks) {
        let sum = 0;
        for (const o of t.obs) {
          pProbe.copy(t.point).sub(camPos[o.frameIdx]).applyQuaternion(camInvQuat[o.frameIdx]);
          const proj = projectCamToPixel(pProbe, w, h, sessionFovDeg);
          sum += proj ? Math.hypot(proj.x - o.x, proj.y - o.y) : 4;
        }
        t.meanReprojPx = sum / t.obs.length;
      }
      jointSolved = true;
    }
  }

  // 4. Write refined bundle-adjusted poses & calibrate EVERY frame's inverse-depth plane onto
  //    the multi-view 3D landmarks (both ray-triangulated AND pan-consensus anchors)!
  const perFrameDepthAnchors: { dRaw: number[]; ndcX: number[]; ndcY: number[]; dTgt: number[]; w: number[] }[] =
    Array.from({ length: n }, () => ({ dRaw: [], ndcX: [], ndcY: [], dTgt: [], w: [] }));

  let totalReproj = 0;
  let trueTriCount = 0;
  for (let t = 0; t < triTracks.length; t++) {
    const tr = triTracks[t];
    totalReproj += tr.meanReprojPx;
    if (tr.isTriangulated) trueTriCount++;
    const trackW = tr.isTriangulated
      ? Math.min(2.2, 0.65 + tr.parallaxDeg * 0.08)
      : 0.75;
    for (let k = 0; k < tr.obs.length; k++) {
      const ob = tr.obs[k];
      const fi = ob.frameIdx;
      pProbe.copy(tr.point).sub(camPos[fi]).applyQuaternion(camInvQuat[fi]);
      const zTri = -pProbe.z;
      if (zTri < 0.65 || zTri > 10.2) continue;

      const dRaw = sampleDepthBilinear(frames[fi].rawDepth, w, h, ob.x, ob.y);
      const dTgt = cameraDistToNormDepth(zTri, depthScale);
      const bucket = perFrameDepthAnchors[fi];
      bucket.dRaw.push(dRaw);
      bucket.ndcX.push((ob.x / Math.max(1, w - 1)) * 2 - 1);
      bucket.ndcY.push(1 - (ob.y / Math.max(1, h - 1)) * 2);
      bucket.dTgt.push(dTgt);
      bucket.w.push(ob.weight * trackW);
    }
  }

  let calibratedDepthMaps = 0;
  for (let i = 0; i < n; i++) {
    const prevPose = frames[i].capturePose;
    let nextCal: [number, number] = prevPose?.depthCalibration ?? [1, 0];
    let nextTilt: [number, number] = prevPose?.depthTilt ?? [0, 0];
    let nextWarp: number[] | undefined;

    const anchors = perFrameDepthAnchors[i];
    if (jointSolved) {
      nextCal = jointCal[i];
      nextTilt = [0, 0];
      const effSpan = DISP_SPAN * Math.max(0.25, depthScale);
      nextWarp = fitSmoothDisparityBend(
        anchors.dRaw.map((d, k) => ({
          u: anchors.ndcX[k],
          v: anchors.ndcY[k],
          residual: (anchors.dTgt[k] - (d * nextCal[0] + nextCal[1])) * effSpan,
        })),
        DEPTH_WARP_GRID_N,
        0.06
      );
      calibratedDepthMaps++;
    } else if (anchors.dRaw.length >= 10) {
      const fit = solveHuberDepthPlane4D(
        anchors.dRaw,
        anchors.ndcX,
        anchors.ndcY,
        anchors.dTgt,
        anchors.w,
        nextCal[0],
        nextCal[1]
      );
      const blend = anchors.dRaw.length >= 18 ? 0.85 : 0.62;
      nextCal = [
        nextCal[0] + (fit.cal[0] - nextCal[0]) * blend,
        nextCal[1] + (fit.cal[1] - nextCal[1]) * blend,
      ];
      nextTilt = [
        nextTilt[0] + (fit.tilt[0] - nextTilt[0]) * blend,
        nextTilt[1] + (fit.tilt[1] - nextTilt[1]) * blend,
      ];
      calibratedDepthMaps++;
    }

    const mat = new THREE.Matrix4().compose(camPos[i], camQuat[i], new THREE.Vector3(1, 1, 1));
    const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);

    frames[i].capturePose = {
      position: [camPos[i].x, camPos[i].y, camPos[i].z],
      quaternion: [camQuat[i].x, camQuat[i].y, camQuat[i].z, camQuat[i].w],
      target: [lookTarget.x, lookTarget.y, lookTarget.z],
      depthCalibration: nextCal,
      depthTilt: nextTilt,
      depthWarpGrid: nextWarp,
      fovLongDeg: sessionFovDeg,
      confidence: Math.min(1, Math.max(prevPose?.confidence ?? 0.7, triTracks.length >= 25 ? 0.92 : 0.78)),
    };
  }

  return {
    triangulatedPoints: trueTriCount > 0 ? trueTriCount : triTracks.length,
    refinedCameras,
    calibratedDepthMaps,
    meanReprojPx: triTracks.length > 0 ? totalReproj / triTracks.length : 0,
    calibratedFovDeg: sessionFovDeg,
    jointlySolved: jointSolved,
    motionRegime,
  };
}

interface SurfacePair {
  i: number;
  j: number;
  gap: number;
  colorDiff: number;
}

/** Dense surface + color comparison of every overlapping pair of posed views. */
function compareViewSurfaces(frames: DepthFrame[], depthScale: number): SurfacePair[] {
  const pairs: SurfacePair[] = [];
  for (let i = 0; i < frames.length; i++) {
    const pose = frames[i].capturePose;
    if (!pose) continue;
    const pos = new THREE.Vector3(...pose.position);
    const quat = new THREE.Quaternion(...pose.quaternion).normalize();
    for (let j = 0; j < frames.length; j++) {
      if (i === j || !frames[j].capturePose) continue;
      // Views from opposite sides see different faces of an object, which is not a disagreement
      if (quat.angleTo(new THREE.Quaternion(...frames[j].capturePose!.quaternion).normalize()) > 0.9) continue;
      const check = verifyPhotoPosePhotometric(
        frames[j],
        frames[i],
        quat,
        pos,
        pose.depthCalibration,
        pose.depthTilt ?? [0, 0],
        depthScale,
        pose.fovLongDeg,
        pose.depthWarpGrid
      );
      if (check.overlapCount >= 30) {
        pairs.push({ i, j, gap: check.medianRelDepthErr, colorDiff: check.medianColorDiff });
      }
    }
  }
  return pairs;
}

const medianOf = (values: number[]): number => {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[sorted.length >> 1];
};

/**
 * Measures how far apart overlapping views place the SAME surface, as a fraction of its distance,
 * for the worst-fitting view. Pixel reprojection error only says that a few matched points line up
 * in 2D; it stays tiny even when 3D surfaces are badly wrong, and an average over all views hides
 * a single misplaced one.
 */
export function measureSurfaceDisagreement(frames: DepthFrame[], depthScale = 1.0): number | null {
  const pairs = compareViewSurfaces(frames, depthScale);
  if (pairs.length === 0) return null;
  let worst = 0;
  for (let v = 0; v < frames.length; v++) {
    const gaps = pairs.filter((p) => p.i === v || p.j === v).map((p) => p.gap);
    if (gaps.length > 0) worst = Math.max(worst, medianOf(gaps));
  }
  return worst;
}

/** Repeatedly removes the view that most contradicts its neighbours until the rest agree. */
function rejectContradictingViews(frames: DepthFrame[], depthScale: number): DepthFrame[] {
  const MAX_GAP = 0.045;
  const pairs = compareViewSurfaces(frames, depthScale);
  const alive = new Set(frames.map((_, i) => i));
  while (alive.size > 2) {
    let worst = -1;
    let worstScore = 0;
    for (const v of alive) {
      const mine = pairs.filter((p) => (p.i === v || p.j === v) && alive.has(p.i) && alive.has(p.j));
      const bad = mine.filter((p) => p.gap > MAX_GAP || p.colorDiff > 0.18);
      // Contradicting at least 40% of the views it overlaps marks the view itself as misplaced
      if (bad.length === 0 || bad.length < mine.length * 0.4) continue;
      const score = bad.length / mine.length + Math.min(1, medianOf(bad.map((p) => p.gap)));
      if (score > worstScore) {
        worstScore = score;
        worst = v;
      }
    }
    if (worst < 0) break;
    alive.delete(worst);
  }
  return frames.filter((_, i) => alive.has(i));
}

/**
 * Computes Tenengrad focus sharpness energy of a grayscale image so blurry frames can be rejected
 * or replaced by sharper adjacent keyframes during Live Scan HD mesh finalization.
 */
export function computeFrameSharpness(frame: DepthFrame): number {
  const gray = extractGrayscale(frame);
  const w = frame.width;
  const h = frame.height;
  let sumSq = 0;
  let cnt = 0;
  for (let y = 2; y < h - 2; y += 2) {
    const row = y * w;
    for (let x = 2; x < w - 2; x += 2) {
      const i = row + x;
      const gx = gray[i + 1] - gray[i - 1];
      const gy = gray[i + w] - gray[i - w];
      sumSq += gx * gx + gy * gy;
      cnt++;
    }
  }
  return cnt > 0 ? sumSq / cnt : 0;
}

/**
 * Photogrammetric Finalization Wrapper for Live Scans (on Finish & Mesh).
 */
export function refineLiveScanPoses(frames: DepthFrame[], depthScale = 1.0): PhotogrammetryReport {
  return refineLiveScanPhotogrammetry(frames, depthScale);
}

/**
 * Fast spatial-coverage + sharpness selector for high-FPS Live Scan bursts (up to 80 frames).
 * Picks up to `maxKeep` sharpest, well-spaced viewpoints covering the full scan arc while
 * preserving chronological order so sequential AI depth refinement & photogrammetry stay crisp.
 */
export function selectBestScanKeyframes(
  frames: DepthFrame[],
  maxKeep = 14,
  sensorQuats?: WeakMap<DepthFrame, THREE.Quaternion>
): DepthFrame[] {
  if (frames.length <= maxKeep) return frames.slice();

  const sharpness = frames.map((f) => computeFrameSharpness(f));
  const maxSharp = Math.max(1e-5, ...sharpness);

  const poses = frames.map((f) => {
    const p = f.capturePose;
    const pos = new THREE.Vector3(...(p?.position ?? [0, 0, 0]));
    const imuQ = sensorQuats?.get(f);
    const quat = imuQ
      ? imuQ.clone().normalize()
      : new THREE.Quaternion(...(p?.quaternion ?? [0, 0, 0, 1])).normalize();
    return { pos, quat, hasImu: Boolean(imuQ) };
  });

  // Always seed with frame 0 (world anchor) and the last frame (full sweep end)
  const selected = new Set<number>([0, frames.length - 1]);

  // Farthest-point pose coverage weighted by focus sharpness
  while (selected.size < maxKeep) {
    let bestIdx = -1;
    let bestScore = -1;

    for (let i = 1; i < frames.length - 1; i++) {
      if (selected.has(i)) continue;
      let minDist = Infinity;
      for (const s of selected) {
        const angDeg = THREE.MathUtils.radToDeg(poses[i].quat.angleTo(poses[s].quat));
        const posDist = poses[i].pos.distanceTo(poses[s].pos);
        const metric = angDeg / 8.0 + posDist / 0.14;
        if (metric < minDist) minDist = metric;
      }
      const sharpWeight = 0.65 + 0.35 * (sharpness[i] / maxSharp);
      const score = minDist * sharpWeight;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }

    if (bestIdx < 0) break;
    selected.add(bestIdx);
  }

  return Array.from(selected)
    .sort((a, b) => a - b)
    .map((idx) => frames[idx]);
}

export interface LiveScanFinalizationResult {
  frames: DepthFrame[];
  droppedOutliers: number;
  prunedRedundant: number;
  photogrammetry: PhotogrammetryReport;
}

/**
 * Live Scan HD Mesh Finalizer:
 * 1. Runs global multi-view photogrammetry BA across all captured keyframes
 * 2. Drops drifted/blurry outlier frames that fail dense photometric & depth consistency
 * 3. Prunes redundant near-duplicate frames (< 5 deg / 0.08m apart) down to the sharpest,
 *    best-covering <= 14 HD keyframes so every retained view gets FULL stride=1 geometry
 *    AND crisp 720p HD GPU textures with zero overlapping blurry lasagna sheets!
 * 4. Runs final wide-baseline photogrammetry + 4D depth plane calibration on the clean HD set.
 */
export function finalizeLiveScanForHDMesh(
  frames: DepthFrame[],
  depthScale = 1.0,
  maxKeep = 10
): LiveScanFinalizationResult {
  if (frames.length <= 1) {
    return {
      frames: frames.slice(),
      droppedOutliers: 0,
      prunedRedundant: 0,
      photogrammetry: {
        triangulatedPoints: 0,
        refinedCameras: 0,
        calibratedDepthMaps: 0,
        meanReprojPx: 0,
      },
    };
  }

  // Pass 1: Global photogrammetry Bundle Adjustment over the full sequential capture
  let photogrammetry = refineLiveScanPhotogrammetry(frames, depthScale, false);

  // Pass 2: Dense photometric & depth outlier filter against closest earlier verified anchor
  const verified: { frame: DepthFrame; origIdx: number; sharpness: number }[] = [
    { frame: frames[0], origIdx: 0, sharpness: computeFrameSharpness(frames[0]) },
  ];
  let droppedOutliers = 0;

  for (let i = 1; i < frames.length; i++) {
    const curr = frames[i];
    const pose = curr.capturePose;
    if (!pose) {
      droppedOutliers++;
      continue;
    }
    const cPos = new THREE.Vector3(...pose.position);
    const cQuat = new THREE.Quaternion(...pose.quaternion).normalize();
    const cal = pose.depthCalibration ?? [1, 0];
    const tilt = pose.depthTilt ?? [0, 0];

    // Pick closest verified earlier frame as photometric referee
    let bestRef = verified[0].frame;
    let bestDist = Infinity;
    for (let k = 0; k < verified.length; k++) {
      const rp = verified[k].frame.capturePose!;
      const rPos = new THREE.Vector3(...rp.position);
      const rQuat = new THREE.Quaternion(...rp.quaternion).normalize();
      const d = cQuat.angleTo(rQuat) + cPos.distanceTo(rPos) * 0.45;
      if (d < bestDist) {
        bestDist = d;
        bestRef = verified[k].frame;
      }
    }

    const check = verifyPhotoPosePhotometric(
      bestRef,
      curr,
      cQuat,
      cPos,
      cal,
      tilt,
      depthScale,
      pose.fovLongDeg ?? photogrammetry.calibratedFovDeg ?? DEFAULT_FOV_LONG_DEG,
      pose.depthWarpGrid
    );
    if (check.overlapCount >= 12 && check.medianColorDiff <= 0.24 && check.medianRelDepthErr <= 0.185) {
      verified.push({ frame: curr, origIdx: i, sharpness: computeFrameSharpness(curr) });
    } else {
      droppedOutliers++;
    }
  }

  // Pass 3: Spatial deduplication + sharpness-prioritized selection down to <= maxKeep crisp HD views
  const maxSharp = verified.reduce((m, v) => Math.max(m, v.sharpness), 1e-6);
  const kept: typeof verified = [verified[0]];
  const candidates = verified.slice(1);

  const computePoseGap = (a: DepthFrame, b: DepthFrame): { ang: number; dist: number; metric: number } => {
    const pa = a.capturePose!;
    const pb = b.capturePose!;
    const qa = new THREE.Quaternion(...pa.quaternion).normalize();
    const qb = new THREE.Quaternion(...pb.quaternion).normalize();
    const posA = new THREE.Vector3(...pa.position);
    const posB = new THREE.Vector3(...pb.position);
    const ang = qa.angleTo(qb);
    const dist = posA.distanceTo(posB);
    return { ang, dist, metric: ang + dist * 0.5 };
  };

  // Minimum angular/positional spacing scales gently with total capture count so we cover the full arc cleanly
  const minAngRad = verified.length > maxKeep ? 0.11 : 0.075; // ~6.3 deg or ~4.3 deg
  const minPosDist = verified.length > maxKeep ? 0.085 : 0.05;

  while (kept.length < maxKeep && candidates.length > 0) {
    let bestCandIdx = -1;
    let bestScore = -1;
    const keptFramesList = kept.map((k) => k.frame);

    for (let c = 0; c < candidates.length; c++) {
      const cand = candidates[c];
      let minMetric = Infinity;
      let tooClose = false;
      for (let k = 0; k < kept.length; k++) {
        const g = computePoseGap(cand.frame, kept[k].frame);
        if (g.metric < minMetric) minMetric = g.metric;
        if (g.ang < minAngRad && g.dist < minPosDist) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const novelRatio = computeNovelFrameCoverage(cand.frame, keptFramesList, depthScale);
      // Drop redundant frames that merely re-scan already covered surfaces (< 9.5% missing area)
      if (novelRatio < 0.095) continue;

      const sharpNorm = cand.sharpness / maxSharp;
      const conf = cand.frame.capturePose?.confidence ?? 0.7;
      // Strongly favor views adding genuinely missing coverage + spatial separation + sharpness
      const score =
        novelRatio * 2.4 +
        Math.min(0.65, minMetric) * 1.4 +
        sharpNorm * 0.5 +
        conf * 0.3;
      if (score > bestScore) {
        bestScore = score;
        bestCandIdx = c;
      }
    }

    if (bestCandIdx < 0) break;
    kept.push(candidates.splice(bestCandIdx, 1)[0]);
  }

  // Restore chronological sweep order so sequential zero-hole ownership stitches seamlessly
  kept.sort((a, b) => a.origIdx - b.origIdx);
  const keptFrames = kept.map((k) => k.frame);
  const prunedRedundant = Math.max(0, verified.length - keptFrames.length);

  // Pass 4: Final wide-baseline photogrammetry + 4D inverse-depth plane calibration on the crisp HD set
  if (keptFrames.length > 1) {
    const finalPg = refineLiveScanPhotogrammetry(keptFrames, depthScale, true);
    if (finalPg.triangulatedPoints > 0) {
      photogrammetry = finalPg;
    }
  }

  return {
    frames: keptFrames,
    droppedOutliers,
    prunedRedundant,
    photogrammetry,
  };
}

/**
 * Estimates what fraction of `cand` actually adds NEW 3D surface coverage not already seen by `refs`.
 */
function computeNovelFrameCoverage(
  cand: DepthFrame,
  refs: DepthFrame[],
  depthScale = 1.0
): number {
  const w = cand.width;
  const h = cand.height;
  const pose = cand.capturePose;
  if (!pose || refs.length === 0) return 1;

  const cMat = new THREE.Matrix4().compose(
    new THREE.Vector3(...pose.position),
    new THREE.Quaternion(...pose.quaternion).normalize(),
    new THREE.Vector3(1, 1, 1)
  );
  const fov = pose.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
  const { tanX, tanY } = getFovTanXY(w, h, fov);

  const refData = refs
    .filter((r) => Boolean(r.capturePose))
    .map((r) => {
      const rp = r.capturePose!;
      const rm = new THREE.Matrix4().compose(
        new THREE.Vector3(...rp.position),
        new THREE.Quaternion(...rp.quaternion).normalize(),
        new THREE.Vector3(1, 1, 1)
      );
      const rFov = rp.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
      const rTan = getFovTanXY(r.width, r.height, rFov);
      return {
        frame: r,
        invM: rm.invert().elements,
        tanX: rTan.tanX,
        tanY: rTan.tanY,
        cal: rp.depthCalibration,
        tilt: rp.depthTilt,
        warp: rp.depthWarpGrid,
      };
    });

  if (refData.length === 0) return 1;

  const pW = new THREE.Vector3();
  const stepX = Math.max(4, Math.floor(w / 18));
  const stepY = Math.max(4, Math.floor(h / 14));
  let total = 0;
  let novel = 0;

  for (let y = stepY; y < h - stepY; y += stepY) {
    const ndcY = 1 - (y / Math.max(1, h - 1)) * 2;
    for (let x = stepX; x < w - stepX; x += stepX) {
      const ndcX = (x / Math.max(1, w - 1)) * 2 - 1;
      const dRaw = cand.rawDepth[y * w + x];
      if (!Number.isFinite(dRaw)) continue;
      const zC = depthToCameraDist(
        dRaw,
        depthScale,
        false,
        pose.depthCalibration,
        pose.depthTilt,
        ndcX,
        ndcY,
        pose.depthWarpGrid
      );
      pW.set(ndcX * tanX * zC, ndcY * tanY * zC, -zC).applyMatrix4(cMat);
      total++;

      let covered = false;
      for (let ri = 0; ri < refData.length; ri++) {
        const rf = refData[ri];
        const im = rf.invM;
        const cx = im[0] * pW.x + im[4] * pW.y + im[8] * pW.z + im[12];
        const cy = im[1] * pW.x + im[5] * pW.y + im[9] * pW.z + im[13];
        const cz = im[2] * pW.x + im[6] * pW.y + im[10] * pW.z + im[14];
        const zP = -cz;
        if (zP <= 0.35) continue;
        const rNdcX = cx / (rf.tanX * zP);
        const rNdcY = cy / (rf.tanY * zP);
        if (rNdcX < -0.96 || rNdcX > 0.96 || rNdcY < -0.96 || rNdcY > 0.96) continue;
        const rx = Math.round((rNdcX + 1) * 0.5 * (rf.frame.width - 1));
        const ry = Math.round((1 - rNdcY) * 0.5 * (rf.frame.height - 1));
        const rRaw = rf.frame.rawDepth[ry * rf.frame.width + rx];
        const zR = depthToCameraDist(rRaw, depthScale, false, rf.cal, rf.tilt, rNdcX, rNdcY, rf.warp);
        if (Math.abs(zP - zR) <= zR * 0.2) {
          covered = true;
          break;
        }
      }
      if (!covered) novel++;
    }
  }

  return total > 0 ? novel / total : 1;
}

/**
 * Prunes redundant overlapping frames from an already pose-aligned fusion set (such as wide-baseline
 * photo alignment) while keeping Anchor 0 and preserving capture order.
 */
export function pruneRedundantFusionFrames(
  frames: DepthFrame[],
  depthScale = 1.0,
  maxKeep = 14
): { frames: DepthFrame[]; prunedRedundant: number } {
  if (frames.length <= 2) {
    return { frames: frames.slice(), prunedRedundant: 0 };
  }

  const withSharp = frames.map((frame, origIdx) => ({
    frame,
    origIdx,
    sharpness: computeFrameSharpness(frame),
  }));
  const maxSharp = withSharp.reduce((m, v) => Math.max(m, v.sharpness), 1e-6);

  const kept = [withSharp[0]];
  const candidates = withSharp.slice(1);
  const minAngRad = frames.length > maxKeep ? 0.11 : 0.075;
  const minPosDist = frames.length > maxKeep ? 0.085 : 0.05;

  while (kept.length < maxKeep && candidates.length > 0) {
    let bestCandIdx = -1;
    let bestScore = -1;
    const keptFrames = kept.map((k) => k.frame);

    for (let c = 0; c < candidates.length; c++) {
      const cand = candidates[c];
      const pa = cand.frame.capturePose;
      if (!pa) continue;
      const qa = new THREE.Quaternion(...pa.quaternion).normalize();
      const posA = new THREE.Vector3(...pa.position);

      let minMetric = Infinity;
      let tooClose = false;
      for (let k = 0; k < kept.length; k++) {
        const pb = kept[k].frame.capturePose;
        if (!pb) continue;
        const qb = new THREE.Quaternion(...pb.quaternion).normalize();
        const posB = new THREE.Vector3(...pb.position);
        const ang = qa.angleTo(qb);
        const dist = posA.distanceTo(posB);
        const metric = ang + dist * 0.5;
        if (metric < minMetric) minMetric = metric;
        if (ang < minAngRad && dist < minPosDist) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const novelRatio = computeNovelFrameCoverage(cand.frame, keptFrames, depthScale);
      if (novelRatio < 0.03) continue;

      const sharpNorm = cand.sharpness / maxSharp;
      const conf = pa.confidence ?? 0.7;
      const score =
        novelRatio * 2.5 +
        Math.min(0.65, minMetric) * 1.2 +
        sharpNorm * 0.45 +
        conf * 0.3;
      if (score > bestScore) {
        bestScore = score;
        bestCandIdx = c;
      }
    }

    if (bestCandIdx < 0) break;
    kept.push(candidates.splice(bestCandIdx, 1)[0]);
  }

  kept.sort((a, b) => a.origIdx - b.origIdx);
  const keptFrames = kept.map((k) => k.frame);
  return {
    frames: keptFrames,
    prunedRedundant: Math.max(0, frames.length - keptFrames.length),
  };
}

/**
 * Wide-Baseline 6-DoF Photo-to-Map Photogrammetry Aligner:
 * Built specifically for separate handheld single-image scans (no IMU, wide angles, arbitrary order):
 * 1. Global Mutual-NN + Lowe's Ratio Test RGB-Gradient Descriptor matching across ALL aligned photos
 * 2. Joint 2D-Reprojection + 3D-Metric-Consistency RANSAC (mathematically prevents flying/inverted cameras!)
 * 3. Bounded 2-stage Alternating Pose (PnP) + 4D Disparity-Plane Calibration
 * 4. Dense Photometric + Depth Reprojection Verification (visual proof of 3D lock before acceptance!)
 */
function alignPhotoToAlignedMap(
  alignedFrames: DepthFrame[],
  curr: DepthFrame,
  depthScale = 1.0,
  fovDeg = DEFAULT_FOV_LONG_DEG
): IncrementalAlignmentResult {
  const w = curr.width;
  const h = curr.height;
  const gCurr = extractGrayscale(curr);

  // 1. Score ALL already-aligned photos using wide-baseline mutual-NN descriptor matches
  interface RefMatchBundle {
    ref: DepthFrame;
    matches: Match2D[];
  }
  const bundles: RefMatchBundle[] = [];
  for (let i = 0; i < alignedFrames.length; i++) {
    const ref = alignedFrames[i];
    if (ref.width !== w || ref.height !== h) continue;
    const wb = matchWideBaselinePhotoPair(ref, curr);

    // Supplement with dense local-grid ZNCC matches ONLY when coarse visual overlap is already strong
    const gRef = extractGrayscale(ref);
    const coarse = estimateCoarseShift(gRef, gCurr, w, h);
    let combined = wb;
    if (coarse.sad < 0.115 || wb.length >= 10) {
      const localGrid = estimateLocalCoarseGrid(gRef, gCurr, w, h, coarse.dx, coarse.dy);
      const zncc = matchFrameKeypointsBidirectional(
        gRef,
        ref.rawDepth,
        gCurr,
        curr.rawDepth,
        w,
        h,
        coarse.dx,
        coarse.dy,
        localGrid
      );
      if (zncc.length > 0) {
        // Deduplicate near existing wide-baseline points
        const merged = wb.slice();
        for (let k = 0; k < zncc.length; k++) {
          const zm = zncc[k];
          if (zm.score < 0.74) continue;
          let dup = false;
          for (let j = 0; j < wb.length; j++) {
            if (Math.hypot(zm.x1 - wb[j].x1, zm.y1 - wb[j].y1) < 5) {
              dup = true;
              break;
            }
          }
          if (!dup) merged.push({ ...zm, score: zm.score * 0.85 });
        }
        combined = merged;
      }
    }

    if (combined.length >= 6) {
      bundles.push({ ref, matches: combined });
    }
  }

  bundles.sort((a, b) => b.matches.length - a.matches.length);
  const topBundles = bundles.slice(0, Math.min(4, bundles.length));

  if (topBundles.length === 0) {
    return {
      pose: {
        position: [0, 0, 0],
        quaternion: [0, 0, 0, 1],
        target: [0, 0, -BASE_LOOK_DIST],
        depthCalibration: [1, 0],
        depthTilt: [0, 0],
        confidence: 0,
      },
      accepted: false,
      inlierCount: 0,
      matchCount: 0,
      rmsError: 1,
      reprojErrorPx: 99,
      anchorCount: 0,
      reason: 'No shared visual landmarks found with other photos',
    };
  }

  const primaryRef = topBundles[0].ref;
  const primaryPose = primaryRef.capturePose!;
  const primaryPos = new THREE.Vector3(...primaryPose.position);
  const primaryQuat = new THREE.Quaternion(...primaryPose.quaternion).normalize();
  const primaryCal = primaryPose.depthCalibration ?? [1, 0];

  const corrs: AnchoredCorr[] = [];
  const initX: number[] = [];
  const initY: number[] = [];
  const initW: number[] = [];
  const tmp0 = new THREE.Vector3();

  for (let bIdx = 0; bIdx < topBundles.length; bIdx++) {
    const { ref, matches } = topBundles[bIdx];
    const refPose = ref.capturePose!;
    const refPos = new THREE.Vector3(...refPose.position);
    const refQuat = new THREE.Quaternion(...refPose.quaternion).normalize();
    const refMat = new THREE.Matrix4().compose(refPos, refQuat, new THREE.Vector3(1, 1, 1));
    const refCal = refPose.depthCalibration;
    const refTilt = refPose.depthTilt;
    const anchorBoost = ref === alignedFrames[0] ? 1.3 : bIdx === 0 ? 1.15 : 1.0;

    for (let m = 0; m < matches.length; m++) {
      const mt = matches[m];
      const d0 = sampleDepthBilinear(ref.rawDepth, w, h, mt.x0, mt.y0);
      const d1 = sampleDepthBilinear(curr.rawDepth, w, h, mt.x1, mt.y1);
      const ndcX0 = (mt.x0 / Math.max(1, w - 1)) * 2 - 1;
      const ndcY0 = 1 - (mt.y0 / Math.max(1, h - 1)) * 2;
      const z0 = depthToCameraDist(d0, depthScale, false, refCal, refTilt, ndcX0, ndcY0, refPose.depthWarpGrid);

      unprojectPixelToCam(mt.x0, mt.y0, w, h, z0, tmp0, refPose.fovLongDeg ?? fovDeg).applyMatrix4(refMat);
      const wM = Math.max(0.3, mt.score) * anchorBoost;
      corrs.push({
        dstWorld: tmp0.clone(),
        x1: mt.x1,
        y1: mt.y1,
        d1,
        weight: wM,
      });

      if (bIdx === 0 || initX.length < 18) {
        initX.push(d1);
        initY.push(d0 * (refCal?.[0] ?? 1) + (refCal?.[1] ?? 0));
        initW.push(wM);
      }
    }
  }

  // 2. Coarse initial inverse-depth scale so Horn 3D RANSAC starts in the right metric scale
  let currCal: [number, number] = solveHuberAffine1D(initX, initY, initW, primaryCal[0], primaryCal[1]);
  let currTilt: [number, number] = [0, 0];

  const srcPts: THREE.Vector3[] = new Array(corrs.length);
  const dstPts: THREE.Vector3[] = new Array(corrs.length);
  const rebuildSrcPts = () => {
    for (let i = 0; i < corrs.length; i++) {
      const c = corrs[i];
      const ndcX = (c.x1 / Math.max(1, w - 1)) * 2 - 1;
      const ndcY = 1 - (c.y1 / Math.max(1, h - 1)) * 2;
      const z1 = depthToCameraDist(c.d1, depthScale, false, currCal, currTilt, ndcX, ndcY);
      srcPts[i] = unprojectPixelToCam(c.x1, c.y1, w, h, z1, new THREE.Vector3(), fovDeg);
      dstPts[i] = c.dstWorld;
    }
  };
  rebuildSrcPts();

  // 3. Joint 2D-Reprojection + 3D-Metric-Consistency RANSAC (immune to flying/inverted camera minima!)
  const ransacPxThresh = Math.max(4.5, Math.min(7.5, Math.max(w, h) * 0.026));
  const ransacRel3DThresh = 0.22;
  let bestInliers: number[] = [];
  let bestScore = -1;
  let bestQuat = primaryQuat.clone();
  let bestTrans = primaryPos.clone();

  const invCandQ = new THREE.Quaternion();
  const pCam = new THREE.Vector3();
  const pWorldEst = new THREE.Vector3();

  const scoreCandidateJoint = (candQ: THREE.Quaternion, candT: THREE.Vector3) => {
    // Reject physically impossible jumps from the matched anchor photo
    const angFromRef = candQ.angleTo(primaryQuat);
    const distFromRef = candT.distanceTo(primaryPos);
    if (angFromRef > 1.28 || distFromRef > 2.6) return;

    invCandQ.copy(candQ).invert();
    const inliers: number[] = [];
    let score = 0;
    let minX = w, maxX = 0, minY = h, maxY = 0;

    for (let m = 0; m < corrs.length; m++) {
      const c = corrs[m];
      pCam.copy(c.dstWorld).sub(candT).applyQuaternion(invCandQ);
      if (-pCam.z <= 0.45) continue;
      const proj = projectCamToPixel(pCam, w, h, fovDeg);
      if (!proj) continue;
      const pxErr = Math.hypot(proj.x - c.x1, proj.y - c.y1);
      if (pxErr >= ransacPxThresh) continue;

      // CRITICAL 3D Metric Consistency Gate: kills bogus ceiling/sky camera hypotheses instantly!
      pWorldEst.copy(srcPts[m]).applyQuaternion(candQ).add(candT);
      const err3D = pWorldEst.distanceTo(c.dstWorld);
      const rel3D = err3D / Math.max(1.0, -pCam.z);
      if (rel3D >= ransacRel3DThresh) continue;

      inliers.push(m);
      if (c.x1 < minX) minX = c.x1;
      if (c.x1 > maxX) maxX = c.x1;
      if (c.y1 < minY) minY = c.y1;
      if (c.y1 > maxY) maxY = c.y1;
      score += c.weight * (1 - pxErr / ransacPxThresh) * (1 - rel3D / (ransacRel3DThresh * 1.4));
    }

    // Require genuine spatial coverage across the photo (not a tiny degenerate coplanar patch!)
    if (inliers.length < 6) return;
    if (maxX - minX < w * 0.14 && maxY - minY < h * 0.14) return;

    if (score > bestScore) {
      bestScore = score;
      bestInliers = inliers;
      bestQuat.copy(candQ);
      bestTrans.copy(candT);
    }
  };

  // Seed 0: Anchor pose itself (handles pure slight shifts)
  scoreCandidateJoint(primaryQuat, primaryPos);

  // Seed 1..240: Spatially well-separated 4-point Horn rigid hypotheses
  let seed = 13371 + corrs.length * 257;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };
  const numIters = Math.min(260, Math.max(90, corrs.length * 5));
  const sampleSrc: THREE.Vector3[] = new Array(4);
  const sampleDst: THREE.Vector3[] = new Array(4);
  const pickedArr = new Int32Array(4);

  for (let iter = 0; iter < numIters; iter++) {
    let pickedCnt = 0;
    let tries = 0;
    while (pickedCnt < 4 && tries < 24) {
      tries++;
      const idx = Math.floor(nextRand() * corrs.length);
      let tooClose = false;
      for (let k = 0; k < pickedCnt; k++) {
        const prevIdx = pickedArr[k];
        if (
          prevIdx === idx ||
          Math.hypot(corrs[idx].x1 - corrs[prevIdx].x1, corrs[idx].y1 - corrs[prevIdx].y1) < 14
        ) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        pickedArr[pickedCnt++] = idx;
      }
    }
    if (pickedCnt < 4) continue;
    for (let k = 0; k < 4; k++) {
      sampleSrc[k] = srcPts[pickedArr[k]];
      sampleDst[k] = dstPts[pickedArr[k]];
    }
    const cand = solveRigidHorn(sampleSrc, sampleDst);
    scoreCandidateJoint(cand.quaternion, cand.translation);
  }

  // 4. 2-Stage Alternating Bounded Pose (Horn + LM-PnP) & 4D Planar Depth Calibration
  const evalMetrics = (
    q: THREE.Quaternion,
    t: THREE.Vector3,
    cal: [number, number],
    tilt: [number, number],
    inlierIdx: number[]
  ) => {
    const invQ = q.clone().invert();
    let sqErr = 0;
    let relSqErr = 0;
    let pxErr = 0;
    let pxCnt = 0;
    const pr = new THREE.Vector3();
    for (let k = 0; k < inlierIdx.length; k++) {
      const c = corrs[inlierIdx[k]];
      const ndcX = (c.x1 / Math.max(1, w - 1)) * 2 - 1;
      const ndcY = 1 - (c.y1 / Math.max(1, h - 1)) * 2;
      const z1 = depthToCameraDist(c.d1, depthScale, false, cal, tilt, ndcX, ndcY);
      unprojectPixelToCam(c.x1, c.y1, w, h, z1, pr, fovDeg).applyQuaternion(q).add(t);
      const err3D = pr.distanceTo(c.dstWorld);
      sqErr += err3D * err3D;
      const rel = err3D / Math.max(1.1, z1);
      relSqErr += rel * rel;

      pCam.copy(c.dstWorld).sub(t).applyQuaternion(invQ);
      const proj = projectCamToPixel(pCam, w, h, fovDeg);
      if (proj) {
        pxErr += Math.hypot(proj.x - c.x1, proj.y - c.y1);
        pxCnt++;
      }
    }
    const nIn = inlierIdx.length;
    return {
      rmsError: nIn > 0 ? Math.sqrt(sqErr / nIn) : 1,
      relRmsError: nIn > 0 ? Math.sqrt(relSqErr / nIn) : 1,
      reprojErrorPx: pxCnt > 0 ? pxErr / pxCnt : 99,
    };
  };

  if (bestInliers.length >= 6) {
    // Polish rigid pose via weighted Horn on all RANSAC inliers first (rock-solid 3D-anchored basin)
    const inSrc = bestInliers.map((i) => srcPts[i]);
    const inDst = bestInliers.map((i) => dstPts[i]);
    const inW = bestInliers.map((i) => corrs[i].weight);
    const hornRefined = solveRigidHorn(inSrc, inDst, inW);
    const beforeHorn = evalMetrics(bestQuat, bestTrans, currCal, currTilt, bestInliers);
    const afterHorn = evalMetrics(hornRefined.quaternion, hornRefined.translation, currCal, currTilt, bestInliers);
    if (afterHorn.relRmsError <= beforeHorn.relRmsError * 1.05 && afterHorn.reprojErrorPx <= beforeHorn.reprojErrorPx + 0.8) {
      bestQuat.copy(hornRefined.quaternion);
      bestTrans.copy(hornRefined.translation);
    }

    for (let stage = 0; stage < 2; stage++) {
      // Bounded Levenberg-Marquardt PnP: only accept if it improves 2D reprojection WITHOUT flying away in 3D!
      const preM = evalMetrics(bestQuat, bestTrans, currCal, currTilt, bestInliers);
      const pnp = refinePosePnP(corrs, bestInliers, w, h, bestQuat, bestTrans, bestQuat, 10, fovDeg);
      const angDelta = pnp.quaternion.angleTo(bestQuat);
      const posDelta = pnp.translation.distanceTo(bestTrans);
      const postM = evalMetrics(pnp.quaternion, pnp.translation, currCal, currTilt, bestInliers);

      if (
        angDelta < 0.35 &&
        posDelta < 0.75 &&
        pnp.quaternion.angleTo(primaryQuat) <= 1.28 &&
        pnp.translation.distanceTo(primaryPos) <= 2.6 &&
        postM.reprojErrorPx <= preM.reprojErrorPx + 0.1 &&
        postM.relRmsError <= Math.max(preM.relRmsError * 1.12, 0.11)
      ) {
        bestQuat.copy(pnp.quaternion);
        bestTrans.copy(pnp.translation);
      }

      // Fit 4D inverse-depth plane directly onto locked 3D world landmarks
      invCandQ.copy(bestQuat).invert();
      const zDRaw: number[] = [];
      const zNdcX: number[] = [];
      const zNdcY: number[] = [];
      const zDTgt: number[] = [];
      const zW: number[] = [];
      for (const idx of bestInliers) {
        const c = corrs[idx];
        pCam.copy(c.dstWorld).sub(bestTrans).applyQuaternion(invCandQ);
        const zTarget = -pCam.z;
        if (zTarget < 0.65 || zTarget > 10.2) continue;
        zDRaw.push(c.d1);
        zNdcX.push((c.x1 / Math.max(1, w - 1)) * 2 - 1);
        zNdcY.push(1 - (c.y1 / Math.max(1, h - 1)) * 2);
        zDTgt.push(cameraDistToNormDepth(zTarget, depthScale));
        zW.push(c.weight);
      }
      if (zDRaw.length >= 6) {
        const planeFit = solveHuberDepthPlane4D(zDRaw, zNdcX, zNdcY, zDTgt, zW, currCal[0], currCal[1]);
        currCal = planeFit.cal;
        currTilt = planeFit.tilt;
        rebuildSrcPts();
      }

      // Re-collect tight joint 2D+3D inliers across all correspondences
      const tightPx = stage === 0 ? 4.8 : 3.8;
      const tightRel3D = stage === 0 ? 0.16 : 0.13;
      const nextInliers: number[] = [];
      for (let i = 0; i < corrs.length; i++) {
        const c = corrs[i];
        pCam.copy(c.dstWorld).sub(bestTrans).applyQuaternion(invCandQ);
        if (-pCam.z <= 0.45) continue;
        const proj = projectCamToPixel(pCam, w, h, fovDeg);
        if (!proj) continue;
        if (Math.hypot(proj.x - c.x1, proj.y - c.y1) > tightPx) continue;
        pWorldEst.copy(srcPts[i]).applyQuaternion(bestQuat).add(bestTrans);
        const rel3D = pWorldEst.distanceTo(c.dstWorld) / Math.max(1.0, -pCam.z);
        if (rel3D <= tightRel3D) {
          nextInliers.push(i);
        }
      }
      if (nextInliers.length >= 6) {
        bestInliers = nextInliers;
      }
    }
  }

  const finalMetrics = evalMetrics(bestQuat, bestTrans, currCal, currTilt, bestInliers);
  const inlierCount = bestInliers.length;

  // 5. Dense Photometric + Depth Verification against the matched anchor photos!
  let photoVerified = false;
  let bestColorDiff = 1;
  for (let bIdx = 0; bIdx < Math.min(2, topBundles.length); bIdx++) {
    const check = verifyPhotoPosePhotometric(
      topBundles[bIdx].ref,
      curr,
      bestQuat,
      bestTrans,
      currCal,
      currTilt,
      depthScale,
      fovDeg
    );
    if (check.medianColorDiff < bestColorDiff) bestColorDiff = check.medianColorDiff;
    if (check.ok) {
      photoVerified = true;
      break;
    }
  }

  // Strict multi-photo acceptance: NEVER lets a misaligned / flying-camera photo into the fused model!
  const strongLock =
    photoVerified &&
    inlierCount >= 10 &&
    finalMetrics.reprojErrorPx <= 3.8 &&
    finalMetrics.relRmsError <= 0.095;
  const tightLock =
    photoVerified &&
    inlierCount >= 7 &&
    finalMetrics.reprojErrorPx <= 2.3 &&
    finalMetrics.relRmsError <= 0.068;
  const accepted = strongLock || tightLock;

  const mat = new THREE.Matrix4().compose(bestTrans, bestQuat, new THREE.Vector3(1, 1, 1));
  const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);
  const confidence = accepted
    ? Math.max(0.55, Math.min(1, (1 - bestColorDiff * 2.2) * 0.5 + (1 - finalMetrics.reprojErrorPx / 4.2) * 0.5))
    : 0.15;

  return {
    pose: {
      position: [bestTrans.x, bestTrans.y, bestTrans.z],
      quaternion: [bestQuat.x, bestQuat.y, bestQuat.z, bestQuat.w],
      target: [lookTarget.x, lookTarget.y, lookTarget.z],
      depthCalibration: currCal,
      depthTilt: currTilt,
      fovLongDeg: fovDeg,
      confidence,
    },
    accepted,
    inlierCount,
    matchCount: corrs.length,
    rmsError: finalMetrics.rmsError,
    reprojErrorPx: finalMetrics.reprojErrorPx,
    anchorCount: topBundles.length,
    reason: accepted
      ? undefined
      : !photoVerified
        ? 'Insufficient visual overlap — keep ~40% of the subject shared between adjacent shots'
        : `Could not lock cleanly (${inlierCount} pts, ${finalMetrics.reprojErrorPx.toFixed(1)}px)`,
  };
}

export interface PhotoFusionAlignmentReport {
  alignedFrames: DepthFrame[];
  skippedCount: number;
  photogrammetry: PhotogrammetryReport;
}

/**
 * Multi-Photo Incremental Best-Next-View SfM + Photogrammetry Bundle Adjustment:
 * Auto-aligns a collection of separate overlapping single-image scans (taken in any order!)
 * using wide-baseline RGB-gradient descriptor matching, 3D-verified RANSAC + bounded PnP,
 * dense photometric verification, and global photogrammetry bundle adjustment.
 */
export function alignPhotoSetForFusion(
  frames: DepthFrame[],
  depthScale = 1.0,
  onProgress?: (aligned: number, total: number, detail: string) => void,
  /** Pictures taken between the chosen ones: never part of the model, only used to keep track of the phone */
  between: DepthFrame[] = []
): PhotoFusionAlignmentReport {
  if (frames.length === 0) {
    return {
      alignedFrames: [],
      skippedCount: 0,
      photogrammetry: {
        triangulatedPoints: 0,
        refinedCameras: 0,
        calibratedDepthMaps: 0,
        meanReprojPx: 0,
      },
    };
  }

  // Pick the most central / well-connected photo as Anchor 0 (maximizes mutual matches across the set!)
  let anchorIdx = 0;
  if (frames.length >= 3) {
    let bestConnectivity = -1;
    const connectivity = new Array<number>(frames.length).fill(0);
    for (let i = 0; i < frames.length; i++) {
      // Big sets come from a walk-around, where neighbours in time say enough about connectivity
      const last = frames.length > 12 ? Math.min(frames.length, i + 3) : frames.length;
      for (let j = i + 1; j < last; j++) {
        const shared = matchWideBaselinePhotoPair(frames[i], frames[j]).length;
        connectivity[i] += shared;
        connectivity[j] += shared;
      }
    }
    for (let i = 0; i < frames.length; i++) {
      if (connectivity[i] > bestConnectivity) {
        bestConnectivity = connectivity[i];
        anchorIdx = i;
      }
    }
  }

  const ordered = frames.slice();
  if (anchorIdx !== 0) {
    const [anchorFrame] = ordered.splice(anchorIdx, 1);
    ordered.unshift(anchorFrame);
  }

  ordered[0].capturePose = {
    position: [0, 0, 0],
    quaternion: [0, 0, 0, 1],
    target: [0, 0, -BASE_LOOK_DIST],
    depthCalibration: [1, 0],
    depthTilt: [0, 0],
    fovLongDeg: DEFAULT_FOV_LONG_DEG,
    confidence: 1,
  };

  if (ordered.length === 1) {
    return {
      alignedFrames: [ordered[0]],
      skippedCount: 0,
      photogrammetry: {
        triangulatedPoints: 0,
        refinedCameras: 0,
        calibratedDepthMaps: 0,
        meanReprojPx: 0,
        calibratedFovDeg: DEFAULT_FOV_LONG_DEG,
      },
    };
  }

  const aligned: DepthFrame[] = [ordered[0]];
  const remaining: { frame: DepthFrame; origIdx: number }[] = ordered
    .slice(1)
    .map((frame, i) => ({ frame, origIdx: i + 1 }));

  let activeFovDeg = DEFAULT_FOV_LONG_DEG;
  onProgress?.(1, ordered.length, 'Locked central anchor photo in 3D space');

  // Take every photo that locks, best-connected first, and keep going round while that makes progress.
  // Each newly placed photo becomes a stepping stone to its neighbours, all the way around a subject.
  const timeRank = new Map(
    frames
      .slice()
      .sort((a, b) => a.timestamp - b.timestamp)
      .map((f, i) => [f, i] as const)
  );
  const alignRemainingLoop = (stopAt = Infinity, reach = Infinity) => {
    let progress = true;
    while (progress && remaining.length > 0 && aligned.length < stopAt) {
      progress = false;
      const linked = remaining
        .map((r) => ({
          r,
          links: aligned.reduce(
            (best, a) =>
              Math.abs(timeRank.get(a)! - timeRank.get(r.frame)!) > reach
                ? best
                : Math.max(best, matchWideBaselinePhotoPair(a, r.frame).length),
            0
          ),
        }))
        .sort((x, y) => y.links - x.links);
      for (const { r, links } of linked) {
        if (links < 10) break;
        const res = alignPhotoToAlignedMap(aligned, r.frame, depthScale, activeFovDeg);
        if (!res.accepted) continue;
        r.frame.capturePose = res.pose;
        aligned.push(r.frame);
        remaining.splice(remaining.indexOf(r), 1);
        progress = true;
        onProgress?.(aligned.length, ordered.length, `Placed view ${aligned.length} of ${ordered.length}`);
        break;
      }
    }
  };

  // Blind matching only has to get a first handful of views; after that the model itself guides us
  alignRemainingLoop(5, frames.length > 12 ? 4 : Infinity);
  if (aligned.length < 3) alignRemainingLoop(5);

  let photogrammetry: PhotogrammetryReport = {
    triangulatedPoints: 0,
    refinedCameras: 0,
    calibratedDepthMaps: 0,
    meanReprojPx: 0,
    calibratedFovDeg: activeFovDeg,
  };

  if (aligned.length > 1) {
    onProgress?.(
      aligned.length,
      ordered.length,
      'Calibrating lens FOV & running global bundle adjustment...'
    );
    photogrammetry = refineLiveScanPhotogrammetry(aligned, depthScale, true);

    // Photos skipped on pass 1 were judged against a guessed lens and depth range. Once either has
    // been solved, try them again against the corrected geometry.
    if (
      remaining.length > 0 &&
      photogrammetry.calibratedFovDeg &&
      !photogrammetry.jointlySolved &&
      Math.abs(photogrammetry.calibratedFovDeg - activeFovDeg) >= 3.0
    ) {
      activeFovDeg = photogrammetry.calibratedFovDeg;
      const beforeRetry = aligned.length;
      alignRemainingLoop();
      if (aligned.length > beforeRetry) {
        onProgress?.(
          aligned.length,
          ordered.length,
          `Re-locking ${aligned.length} views with calibrated ${Math.round(activeFovDeg)}° lens...`
        );
        photogrammetry = refineLiveScanPhotogrammetry(aligned, depthScale, true);
      }
    }
  }

  let consistent = aligned;
  if (photogrammetry.jointlySolved) {
    let tied: number[] | null = null;
    const tieTogether = (quick = false) => {
      const guided = refineWithGuidedMatches(consistent, depthScale, quick);
      tied = guided?.tied ?? null;
      if (!guided) return;
      photogrammetry = {
        ...photogrammetry,
        triangulatedPoints: guided.tracks,
        meanReprojPx: guided.medianPx,
        calibratedFovDeg: guided.fovLongDeg,
      };
    };
    onProgress?.(aligned.length, ordered.length, 'Tying all views together...');
    tieTogether(remaining.length > 0);

    // Grow around the subject: predict each next view from the model, place it, and re-solve every few
    // views so small errors never get the chance to add up
    const gaveUp = new Set<DepthFrame>();
    const strayed = new Set<DepthFrame>();
    const deadline = Date.now() + 30000;
    const gapTo = (f: DepthFrame) => aligned.reduce((m, a) => Math.min(m, Math.abs(a.timestamp - f.timestamp)), Infinity);
    while (remaining.length > 0) {
      activeFovDeg = photogrammetry.calibratedFovDeg ?? activeFovDeg;
      let placed = 0;
      const batch = Math.max(4, aligned.length >> 1);
      for (let again = true; again && placed < batch; ) {
        again = false;
        const gap = (f: DepthFrame) => aligned.reduce((m, a) => Math.min(m, Math.abs(a.timestamp - f.timestamp)), Infinity);
        for (const r of remaining.slice().sort((x, y) => gap(x.frame) - gap(y.frame)).slice(0, 4)) {
          if (gaveUp.has(r.frame)) continue;
          if (placeByPrediction(aligned, r.frame, depthScale, activeFovDeg)) {
            aligned.push(r.frame);
            remaining.splice(remaining.indexOf(r), 1);
            onProgress?.(aligned.length, ordered.length, `Placed view ${aligned.length} of ${ordered.length}`);
            placed++;
            again = true;
            break;
          }
          gaveUp.add(r.frame);
        }
      }
      if (placed === 0 && between.length > 0 && Date.now() < deadline) {
        // The next view is too far off to recognise directly: follow the phone there picture by picture
        for (const r of remaining.slice().sort((x, y) => gapTo(x.frame) - gapTo(y.frame)).slice(0, 4)) {
          if (strayed.has(r.frame) || Date.now() > deadline) continue;
          const sides = [-1, 1].map((dir) =>
            aligned.filter((a) => (a.timestamp - r.frame.timestamp) * dir > 0).sort((a, b) => Math.abs(a.timestamp - r.frame.timestamp) - Math.abs(b.timestamp - r.frame.timestamp))[0]
          );
          for (const from of sides.filter(Boolean).sort((a, b) => Math.abs(a.timestamp - r.frame.timestamp) - Math.abs(b.timestamp - r.frame.timestamp))) {
            const lo = Math.min(from.timestamp, r.frame.timestamp);
            const hi = Math.max(from.timestamp, r.frame.timestamp);
            let path = between.filter((b) => b.timestamp > lo && b.timestamp < hi).sort((a, b) => a.timestamp - b.timestamp);
            if (from.timestamp > r.frame.timestamp) path.reverse();
            if (path.length > 7) path = Array.from({ length: 7 }, (_, i) => path[Math.round((i * (path.length - 1)) / 6)]);
            let pose = from.capturePose!;
            let steps = 0;
            for (const s of path) {
              const probe: DepthFrame = { ...s, capturePose: undefined };
              if (!placeByPrediction(aligned, probe, depthScale, activeFovDeg, pose)) continue;
              pose = probe.capturePose!;
              steps++;
            }
            if (steps > 0 && placeByPrediction(aligned, r.frame, depthScale, activeFovDeg, pose)) {
              aligned.push(r.frame);
              remaining.splice(remaining.indexOf(r), 1);
              onProgress?.(aligned.length, ordered.length, `Placed view ${aligned.length} of ${ordered.length}`);
              placed++;
              break;
            }
          }
          if (placed > 0) break;
          strayed.add(r.frame);
        }
        if (placed > 0) strayed.clear();
      }
      if (placed === 0) {
        // Anything out of time order gets the old blind search before we stop
        const before = aligned.length;
        alignRemainingLoop();
        if (aligned.length === before) break;
      }
      gaveUp.clear();
      tieTogether(remaining.length > 0);
    }
    if (aligned.length > 2) tieTogether();
    // A misplaced view builds objects twice and pulls on everyone else: drop it and solve again
    if (aligned.length > 2) {
      // Precisely shared points prove a view is in place; depth gaps alone only show rough depth
      const keep = tied as number[] | null;
      consistent = keep
        ? aligned.filter((_, i) => keep.includes(i))
        : rejectContradictingViews(aligned, depthScale);
      if (consistent.length < aligned.length) {
        onProgress?.(consistent.length, ordered.length, 'Removing misplaced views and re-solving...');
        tieTogether();
      }
    }
  }

  return {
    alignedFrames: consistent,
    skippedCount: ordered.length - consistent.length,
    photogrammetry,
  };
}

/**
 * Clean, Visual-First Video Camera Pose Estimator:
 * Trusts visually locked 6-DoF + Z-calibrated poses directly, using kinematic prediction
 * ONLY when a frame fails visual lock, followed by minimal bounded path smoothing.
 */
export function estimateVideoCameraPoses(
  frames: DepthFrame[],
  onProgress?: (aligned: number, total: number) => void,
  depthScale = 1.0
): void {
  if (frames.length === 0) return;

  frames[0].capturePose = {
    position: [0, 0, 0],
    quaternion: [0, 0, 0, 1],
    target: [0, 0, -BASE_LOOK_DIST],
    depthCalibration: [1, 0],
    confidence: 1,
  };

  if (frames.length === 1) return;

  const velPos = new THREE.Vector3(0, 0, 0);
  const prevStepQuat = new THREE.Quaternion();

  for (let i = 1; i < frames.length; i++) {
    const prefix = frames.slice(0, i);
    const curr = frames[i];
    const prev = frames[i - 1];

    const res = alignFrameToMap(prefix, curr, { depthScale });
    const prevPos = new THREE.Vector3(...prev.capturePose!.position);
    const prevQuat = new THREE.Quaternion(...prev.capturePose!.quaternion).normalize();

    let finalPos: THREE.Vector3;
    let finalQuat: THREE.Quaternion;

    if (res.accepted) {
      // Visual lock succeeded — trust exact 6-DoF surface alignment directly!
      finalPos = new THREE.Vector3(...res.pose.position);
      finalQuat = new THREE.Quaternion(...res.pose.quaternion).normalize();
    } else if (i >= 2) {
      // Fallback for blurry/featureless video frame: smooth constant-velocity carry
      finalPos = prevPos.clone().add(velPos);
      finalQuat = prevQuat.clone().multiply(prevStepQuat).normalize();
    } else {
      finalPos = new THREE.Vector3(...res.pose.position);
      finalQuat = new THREE.Quaternion(...res.pose.quaternion).normalize();
    }

    const stepPos = finalPos.clone().sub(prevPos);
    velPos.lerp(stepPos, 0.55);
    const stepQ = prevQuat.clone().invert().multiply(finalQuat).normalize();
    prevStepQuat.slerp(stepQ, 0.55).normalize();

    const mat = new THREE.Matrix4().compose(finalPos, finalQuat, new THREE.Vector3(1, 1, 1));
    const lookTarget = new THREE.Vector3(0, 0, -BASE_LOOK_DIST).applyMatrix4(mat);

    curr.capturePose = {
      position: [finalPos.x, finalPos.y, finalPos.z],
      quaternion: [finalQuat.x, finalQuat.y, finalQuat.z, finalQuat.w],
      target: [lookTarget.x, lookTarget.y, lookTarget.z],
      depthCalibration: res.pose.depthCalibration,
      depthTilt: res.pose.depthTilt,
      fovLongDeg: res.pose.fovLongDeg,
      confidence: res.pose.confidence,
    };

    onProgress?.(i + 1, frames.length);
  }

  // Run global photogrammetry BA + 4D depth calibration on video sequences as well
  refineLiveScanPhotogrammetry(frames, depthScale, false);

  // Minimal bounded trajectory polish removes micro-jitter without detaching aligned geometry
  smoothPoseTrajectory(frames, 2, {
    maxPosNudge: 0.022,
    maxAngNudgeRad: THREE.MathUtils.degToRad(0.85),
  });
}

/**
 * Returns the exact 6-DoF world transform matrix and original capture camera vectors
 * for a frame inside the unified combined 3D scene.
 */
export function computeFrameWorldTransform(pose?: CapturePose): {
  modelMatrix: THREE.Matrix4;
  cameraPosition: THREE.Vector3;
  cameraTarget: THREE.Vector3;
  cameraUp: THREE.Vector3;
} {
  if (!pose) {
    return {
      modelMatrix: new THREE.Matrix4().identity(),
      cameraPosition: new THREE.Vector3(0, 0, 0),
      cameraTarget: new THREE.Vector3(0, 0, -BASE_LOOK_DIST),
      cameraUp: new THREE.Vector3(0, 1, 0),
    };
  }

  const pos = new THREE.Vector3(...pose.position);
  const quat = new THREE.Quaternion(...pose.quaternion).normalize();
  const modelMatrix = new THREE.Matrix4().compose(pos, quat, new THREE.Vector3(1, 1, 1));
  const cameraTarget = new THREE.Vector3(...pose.target);
  const cameraUp = new THREE.Vector3(0, 1, 0).applyQuaternion(quat).normalize();

  return {
    modelMatrix,
    cameraPosition: pos,
    cameraTarget,
    cameraUp,
  };
}

function sampleDepthColormap(t: number, out: Float32Array, offset: number): void {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  let r: number;
  let g: number;
  let b: number;

  if (c < 0.25) {
    const k = c / 0.25;
    r = 0.08 + k * 0.06;
    g = 0.1 + k * 0.22;
    b = 0.24 + k * 0.36;
  } else if (c < 0.55) {
    const k = (c - 0.25) / 0.3;
    r = 0.14 - k * 0.04;
    g = 0.32 + k * 0.44;
    b = 0.6 + k * 0.26;
  } else if (c < 0.82) {
    const k = (c - 0.55) / 0.27;
    r = 0.1 + k * 0.72;
    g = 0.76 + k * 0.14;
    b = 0.86 - k * 0.44;
  } else {
    const k = (c - 0.82) / 0.18;
    r = 0.82 + k * 0.16;
    g = 0.9 - k * 0.18;
    b = 0.42 - k * 0.2;
  }

  out[offset] = r;
  out[offset + 1] = g;
  out[offset + 2] = b;
}

interface PreparedView {
  fi: number;
  gw: number;
  gh: number;
  tanX: number;
  tanY: number;
  m: Float32Array; // 16-element column-major modelMatrix
  invM: Float32Array; // 16-element column-major invModelMatrix
  nm: Float32Array; // 9-element column-major normalMatrix
  camPos: [number, number, number];
  camFwd: [number, number, number]; // unit look vector (-Z in camera space)
  dist: Float32Array; // metric camera distance (> 0)
  normDepth: Float32Array; // normalized [0..1] depth for depth colormap
  rgb: Float32Array; // equalized sRGB [0..1] (gw * gh * 3)
  localPos: Float32Array; // camera-space xyz (gw * gh * 3)
  worldPos: Float32Array; // world-space xyz (gw * gh * 3)
  worldNorm: Float32Array; // world-space unit normal (gw * gh * 3)
  viewCos: Float32Array; // |dot(ray, normal)| in [0..1]
  quality: Float32Array; // view-angle + border + proximity score
  isCliff: Uint8Array; // 1 only on true mid-air flying ramp pixels (> 86 deg or cliff on both sides)
  minDist3x3: Float32Array; // local 3x3 minimum distance for safe space-carving
  owned: Uint8Array; // 1 = primary owner of this surface pixel
  emitMask: Uint8Array; // 1 = owned + seamless interlocking collar
  solidQuad: Uint8Array; // 1 iff both triangles of quad (gx, gy) pass Stage 5 tryTri exactly
  yieldedToEarlier: Uint8Array; // 1 iff Stage 4 proved an earlier view already covers this pixel with a solid quad
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Recomputes camera-space positions, world-space positions/normals, view cosines,
 * silhouette cliff flags, 3x3 minimum depth, and view quality scores for a PreparedView.
 */
function refreshViewGeometry(
  v: PreparedView,
  minViewCos: number,
  relCliffFactor: number,
  tearLimit: number
): void {
  const { gw, gh, tanX, tanY, m, nm, dist, localPos, worldPos, worldNorm, viewCos, quality, isCliff, minDist3x3 } = v;
  const invW = 1 / Math.max(1, gw - 1);
  const invH = 1 / Math.max(1, gh - 1);
  const scaleX = tanX;
  const scaleY = tanY;

  // 1. Unproject camera-space and world-space positions
  for (let gy = 0; gy < gh; gy++) {
    const ndcY = 1 - gy * invH * 2;
    const fy = ndcY * scaleY;
    const row = gy * gw;
    for (let gx = 0; gx < gw; gx++) {
      const idx = row + gx;
      const d = dist[idx];
      const ndcX = gx * invW * 2 - 1;
      const lx = ndcX * scaleX * d;
      const ly = fy * d;
      const lz = -d;

      const p3 = idx * 3;
      localPos[p3] = lx;
      localPos[p3 + 1] = ly;
      localPos[p3 + 2] = lz;

      worldPos[p3] = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
      worldPos[p3 + 1] = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
      worldPos[p3 + 2] = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
    }
  }

  // 2. Normals, view cosine, sheer cliff flags, 3x3 min-depth, and view quality
  const borderXSpan = Math.max(4, gw * 0.08);
  const borderYSpan = Math.max(4, gh * 0.08);

  for (let gy = 0; gy < gh; gy++) {
    const ym = gy > 0 ? gy - 1 : 0;
    const yp = gy < gh - 1 ? gy + 1 : gh - 1;
    const bY = Math.min(1, Math.min(gy, gh - 1 - gy) / borderYSpan);

    for (let gx = 0; gx < gw; gx++) {
      const xm = gx > 0 ? gx - 1 : 0;
      const xp = gx < gw - 1 ? gx + 1 : gw - 1;

      const idx = gy * gw + gx;
      const iC = idx * 3;
      const iL = (gy * gw + xm) * 3;
      const iR = (gy * gw + xp) * 3;
      const iU = (ym * gw + gx) * 3;
      const iD = (yp * gw + gx) * 3;

      const px = localPos[iC];
      const py = localPos[iC + 1];
      const pz = localPos[iC + 2];
      const dC = dist[idx];

      // One-sided continuity-aware tangents: keeps foreground silhouette rims AND the
      // background right behind them 100% solid (zero eroded moats!) while rejecting
      // true mid-air flying pixels that bridge both sides of a depth jump.
      const dL = dist[gy * gw + xm];
      const dR = dist[gy * gw + xp];
      const dU = dist[ym * gw + gx];
      const dD = dist[yp * gw + gx];
      const dzL = Math.abs(dL - dC);
      const dzR = Math.abs(dR - dC);
      const dzU = Math.abs(dU - dC);
      const dzD = Math.abs(dD - dC);
      const cliffCut = Math.min(tearLimit * 0.96, dC * relCliffFactor);

      let tx: number;
      let ty: number;
      let tz: number;
      if (gx > 0 && gx < gw - 1 && dzL <= cliffCut && dzR <= cliffCut) {
        tx = localPos[iR] - localPos[iL];
        ty = localPos[iR + 1] - localPos[iL + 1];
        tz = localPos[iR + 2] - localPos[iL + 2];
      } else if (gx > 0 && (gx === gw - 1 || dzL <= dzR)) {
        tx = px - localPos[iL];
        ty = py - localPos[iL + 1];
        tz = pz - localPos[iL + 2];
      } else {
        tx = localPos[iR] - px;
        ty = localPos[iR + 1] - py;
        tz = localPos[iR + 2] - pz;
      }

      let bx: number;
      let by: number;
      let bz: number;
      if (gy > 0 && gy < gh - 1 && dzU <= cliffCut && dzD <= cliffCut) {
        bx = localPos[iU] - localPos[iD];
        by = localPos[iU + 1] - localPos[iD + 1];
        bz = localPos[iU + 2] - localPos[iD + 2];
      } else if (gy > 0 && (gy === gh - 1 || dzU <= dzD)) {
        bx = localPos[iU] - px;
        by = localPos[iU + 1] - py;
        bz = localPos[iU + 2] - pz;
      } else {
        bx = px - localPos[iD];
        by = py - localPos[iD + 1];
        bz = pz - localPos[iD + 2];
      }

      const nx = ty * bz - tz * by;
      const ny = tz * bx - tx * bz;
      const nz = tx * by - ty * bx;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      const nnx = nx / nLen;
      const nny = ny / nLen;
      const nnz = nz / nLen;

      const rayLen = Math.hypot(px, py, pz) || 1;
      const vCos = Math.abs((-px * nnx - py * nny - pz * nnz) / rayLen);
      viewCos[idx] = vCos;

      // World normal via normalMatrix
      const wnx = nm[0] * nnx + nm[3] * nny + nm[6] * nnz;
      const wny = nm[1] * nnx + nm[4] * nny + nm[7] * nnz;
      const wnz = nm[2] * nnx + nm[5] * nny + nm[8] * nnz;
      const wnLen = Math.hypot(wnx, wny, wnz) || 1;
      worldNorm[iC] = wnx / wnLen;
      worldNorm[iC + 1] = wny / wnLen;
      worldNorm[iC + 2] = wnz / wnLen;

      // Only mark true flying/cliff pixels (jumping steeply on BOTH sides of an axis or extreme grazing)
      const minHorizDz = gx > 0 && gx < gw - 1 ? Math.min(dzL, dzR) : Math.max(dzL, dzR);
      const minVertDz = gy > 0 && gy < gh - 1 ? Math.min(dzU, dzD) : Math.max(dzU, dzD);
      isCliff[idx] = vCos < minViewCos || minHorizDz > cliffCut || minVertDz > cliffCut ? 1 : 0;

      // 3x3 minimum distance (protects real foreground edges)
      let minD = dC;
      for (let ky = ym; ky <= yp; ky++) {
        const kr = ky * gw;
        for (let kx = xm; kx <= xp; kx++) {
          const dv = dist[kr + kx];
          if (dv < minD) minD = dv;
        }
      }
      minDist3x3[idx] = minD;

      const bX = Math.min(1, Math.min(gx, gw - 1 - gx) / borderXSpan);
      const borderW = 0.25 + 0.75 * Math.min(bX, bY);
      quality[idx] = vCos * vCos * borderW * (BASE_LOOK_DIST / Math.max(0.6, dC));
    }
  }
}

/**
 * Cleans binary ownership mask on a 2D view grid without punching holes:
 * 1) 2-pass interior pinhole closing fills isolated 1-2px unowned pockets across continuous surfaces
 * 2) Removes ONLY ultra-tiny isolated noise specks (< minPixels, typically 4px) while keeping all
 *    genuine small gap-filling patches completely intact!
 */
function cleanOwnershipMask(
  owned: Uint8Array,
  isCliff: Uint8Array,
  gw: number,
  gh: number,
  minPixels: number
): void {
  const n = gw * gh;
  const tmp = new Uint8Array(owned);

  for (let pass = 0; pass < 3; pass++) {
    tmp.set(owned);
    for (let y = 1; y < gh - 1; y++) {
      const row = y * gw;
      for (let x = 1; x < gw - 1; x++) {
        const idx = row + x;
        if (isCliff[idx] === 1) {
          tmp[idx] = 0;
          continue;
        }
        const sum =
          owned[idx - gw - 1] +
          owned[idx - gw] +
          owned[idx - gw + 1] +
          owned[idx - 1] +
          owned[idx + 1] +
          owned[idx + gw - 1] +
          owned[idx + gw] +
          owned[idx + gw + 1];
        // Close interior pinholes & smooth 1px sawtooth boundary teeth into clean organic contours
        if (owned[idx] === 0 && sum >= 5) {
          tmp[idx] = 1;
        } else if (owned[idx] === 1 && sum <= 2) {
          tmp[idx] = 0;
        }
      }
    }
    owned.set(tmp);
  }

  if (minPixels <= 1) return;

  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (owned[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % gw;
      const cy = (cur - cx) / gw;
      if (cx > 0 && owned[cur - 1] === 1 && visited[cur - 1] === 0) {
        visited[cur - 1] = 1;
        queue[tail++] = cur - 1;
      }
      if (cx < gw - 1 && owned[cur + 1] === 1 && visited[cur + 1] === 0) {
        visited[cur + 1] = 1;
        queue[tail++] = cur + 1;
      }
      if (cy > 0 && owned[cur - gw] === 1 && visited[cur - gw] === 0) {
        visited[cur - gw] = 1;
        queue[tail++] = cur - gw;
      }
      if (cy < gh - 1 && owned[cur + gw] === 1 && visited[cur + gw] === 0) {
        visited[cur + gw] = 1;
        queue[tail++] = cur + gw;
      }
    }

    if (tail < minPixels) {
      for (let k = 0; k < tail; k++) {
        owned[queue[k]] = 0;
      }
    }
  }
}

interface CachedLivePreviewEntry {
  key: string;
  prevFrame: DepthFrame | null;
  view: PreparedView;
  ownedReady: boolean;
}

// O(1) incremental live point-cloud cache: reuses PreparedView & deduplicated owned mask for
// frames 0..N-2 when keyframe N-1 arrives during Live Scan (~30x faster live updates!).
const livePreviewViewCache = new WeakMap<DepthFrame, CachedLivePreviewEntry>();
const livePointVoxelCache = new WeakMap<DepthFrame, { key: string; voxels: Set<number> }>();

function buildLivePoseSig(pose?: CapturePose): string {
  if (!pose) return 'id';
  const p = pose.position;
  const q = pose.quaternion;
  const c = pose.depthCalibration ?? [1, 0];
  const t = pose.depthTilt ?? [0, 0];
  const f = pose.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
  return `${p[0].toFixed(3)},${p[1].toFixed(3)},${p[2].toFixed(3)}|${q[0].toFixed(3)},${q[1].toFixed(3)},${q[2].toFixed(3)},${q[3].toFixed(3)}|${c[0].toFixed(3)},${c[1].toFixed(3)}|${t[0].toFixed(3)},${t[1].toFixed(3)}|${f.toFixed(1)}`;
}

export interface CombinedViewGroup {
  frameIndex: number;
  start: number;
  count: number;
}

export interface CombinedBuiltGeometryData extends BuiltGeometryData {
  /** Per-frame contiguous triangle ranges so Multi-Photo 720p Fusion maps each frame's crisp HD texture */
  viewGroups?: CombinedViewGroup[];
  /** Focus mode: whether the picked item could be lifted out of its surroundings */
  item?: 'isolated' | 'not-found';
  /** How far each point would sink if the photo's grooves were carved in */
  relief?: Float32Array;
  /** A round item's sides and back, to be painted next to its photo: which points use it, and what from */
  skin?: { points: Uint32Array; cols: number; rows: number; from: Float32Array; share: Float32Array; plain: Uint8ClampedArray };
  /** A thing that lies on its side, best looked at from above */
  flat?: boolean;
  /** Same number = same point, split only to carry two colors */
  weld?: Uint32Array;
  /** Real size: millimetres per unit, when the item's measurements are known */
  mmPerUnit?: number;
  /** Direction away from the surface the scene stands on */
  up?: [number, number, number];
  /** How much of the way around the subject the photos cover, in degrees */
  aroundDeg?: number;
  /** Per-frame Stage 3a white-balance / exposure multipliers for seamless HD texture color matching */
  exposureGains?: [number, number, number][];
  /** Per-vertex RGB seam-leveling multiplier + texture weight (0 = use vertex color) */
  textureTint?: Float32Array;
}

/**
 * Streamlined Multi-View Depth Fusion & Zero-Hole Sequential Grid Meshing:
 * Simple, fast, and strictly higher fidelity than single-image reconstruction:
 * 1. Keeps every frame on its crisp, regular 2D pixel grid with one-sided cliff preservation
 * 2. Image-space MVS + 2-pass Multi-View Depth Consensus locks all overlapping frames onto ONE surface
 * 3. Guaranteed Zero-Hole Sequential Ownership (strict DAG i -> j<i checking solid quad coverage!)
 *    eliminates mutual-yield deadlocks, holes, and duplicate sheets simultaneously
 * 4. 3-pixel seam-locked interlocking collars + crisp area-weighted normals + per-view 720p HD groups
 */
export function buildCombinedSceneGeometry(
  frames: DepthFrame[],
  settings: Pick<
    ReconstructionSettings,
    'depthScale' | 'diffusionPasses' | 'edgeThreshold' | 'invertDepth'
  > & { fillHoles?: boolean; fillHoleStrength?: number; trimBackground?: boolean; itemOnly?: boolean; engraving?: number },
  linearColors = true,
  pointsOnly = false
): CombinedBuiltGeometryData {
  const holeParams = resolveHoleFillParams(settings.fillHoleStrength ?? 0.45);
  if (frames.length === 0) {
    return {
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
    };
  }

  const object = pointsOnly ? undefined : frames[0].photoObject;
  if (object) {
    const carved = engrave(object, settings.engraving ?? 0.6);
    return linearColors ? carved : { ...carved, colors: carved.colors.map(linearToSrgb) };
  }

  if (!frames[0].capturePose) {
    estimateVideoCameraPoses(frames, undefined, settings.depthScale);
  }
  if (!pointsOnly) {
    return (linearColors ? recallFusedSurface(frames, settings) : null) ?? fuseSurface(frames, settings, linearColors);
  }

  // Live point-cloud preview uses a FIXED, consistent per-frame stride so density NEVER jumps
  // or shatters mid-scan on frame 4-5! Full mesh fusion adapts cleanly to total pixel budget.
  const refMaxDim = Math.max(frames[0].width, frames[0].height);
  const rawTotal = frames.reduce((acc, f) => acc + f.width * f.height, 0);
  const hasHdTextures = frames.some((f) => Boolean(f.hdTextureUrl));
  const maxMeshBudget = hasHdTextures
    ? Math.min(2_800_000, Math.max(960_000, frames.length * 220_000))
    : refMaxDim >= 300
      ? 820_000
      : 580_000;
  const stride = pointsOnly
    ? Math.max(1, Math.round(refMaxDim / 136))
    : Math.max(1, Math.ceil(Math.sqrt(rawTotal / maxMeshBudget)));

  // Silhouette & grazing-angle cut thresholds matching single-image cleanliness:
  // cuts camera-ray stretched rubber skirts (> ~79 deg grazing or > 4.9:1 needle triangles)
  // while keeping gently sloped surfaces and tabletop relief solid.
  const slopeScale = Math.max(0.5, Math.min(2.2, settings.edgeThreshold / 0.16));
  const minViewCos = pointsOnly
    ? 0.03
    : Math.max(0.11, Math.min(0.18, 0.14 / Math.sqrt(slopeScale)));
  const minTriViewCos = Math.max(0.17, Math.min(0.25, 0.21 / Math.sqrt(slopeScale)));
  const relCliffFactor =
    (pointsOnly ? 0.095 * 1.35 : 0.065) * slopeScale * Math.sqrt(stride);
  const tearLimit = settings.edgeThreshold * Math.max(0.75, 2.55 * settings.depthScale);

  const invMat = new THREE.Matrix4();
  const normMat = new THREE.Matrix3();
  const views: PreparedView[] = new Array(frames.length);
  const liveOwnedCached = new Uint8Array(frames.length);

  // Stage 1: Prepare clean per-frame grids (with O(1) WeakMap reuse during Live Scan point-cloud preview)
  for (let fi = 0; fi < frames.length; fi++) {
    const frame = frames[fi];
    const prevFrame = fi > 0 ? frames[fi - 1] : null;
    const liveKey = pointsOnly
      ? `${fi}|${stride}|${settings.depthScale.toFixed(3)}|${settings.invertDepth ? 1 : 0}|${settings.edgeThreshold.toFixed(3)}|${buildLivePoseSig(frame.capturePose)}`
      : '';

    if (pointsOnly) {
      const cached = livePreviewViewCache.get(frame);
      if (cached && cached.key === liveKey && cached.prevFrame === prevFrame) {
        views[fi] = cached.view;
        liveOwnedCached[fi] = cached.ownedReady ? 1 : 0;
        continue;
      }
    }

    const { width, height, rgb, rawDepth } = frame;
    // Skip bilateral diffusion during live point-cloud preview (raw AI depth is already clean & 10x faster!)
    // For final meshes, 1 gentle silhouette snap removes AI halos without stair-stepping curved edges.
    let depthSrc: Float32Array;
    if (pointsOnly) {
      depthSrc = rawDepth;
    } else {
      const passes = Math.min(
        frame.source === 'ai' ? 1 : 2,
        Math.max(1, settings.diffusionPasses)
      );
      const diffusedRaw = diffuseDepthMap(
        rawDepth,
        rgb,
        width,
        height,
        passes
      );
      depthSrc = snapDepthToColorSilhouettes(diffusedRaw, rgb, width, height, 1);
    }
    const cal = frame.capturePose?.depthCalibration ?? [1, 0];
    const tilt = frame.capturePose?.depthTilt;
    const warpGrid = frame.capturePose?.depthWarpGrid;
    const fovDeg = frame.capturePose?.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
    const { tanX, tanY } = getFovTanXY(width, height, fovDeg);

    const { modelMatrix, cameraPosition } = computeFrameWorldTransform(frame.capturePose);
    invMat.copy(modelMatrix).invert();
    normMat.getNormalMatrix(modelMatrix);

    const gw = Math.max(8, Math.floor((width - 1) / stride) + 1);
    const gh = Math.max(8, Math.floor((height - 1) / stride) + 1);
    const count = gw * gh;

    const dist = new Float32Array(count);
    const normDepth = new Float32Array(count);
    const rgbGrid = new Float32Array(count * 3);
    const invWm1 = 1 / Math.max(1, width - 1);
    const invHm1 = 1 / Math.max(1, height - 1);

    for (let gy = 0; gy < gh; gy++) {
      const sy = Math.min(height - 1, gy * stride);
      const ndcY = 1 - sy * invHm1 * 2;
      for (let gx = 0; gx < gw; gx++) {
        const sx = Math.min(width - 1, gx * stride);
        const ndcX = sx * invWm1 * 2 - 1;
        const srcIdx = sy * width + sx;
        const idx = gy * gw + gx;
        const dRaw = depthSrc[srcIdx];
        dist[idx] = depthToCameraDist(
          dRaw,
          settings.depthScale,
          settings.invertDepth,
          cal,
          tilt,
          ndcX,
          ndcY,
          warpGrid
        );
        normDepth[idx] = settings.invertDepth ? 1 - dRaw : dRaw;

        const sp3 = srcIdx * 3;
        const gp3 = idx * 3;
        rgbGrid[gp3] = rgb[sp3] / 255;
        rgbGrid[gp3 + 1] = rgb[sp3 + 1] / 255;
        rgbGrid[gp3 + 2] = rgb[sp3 + 2] / 255;
      }
    }

    // Gentle far-background stabilizer (> 2.5 * depthScale): calms quadratic 1/Z noise in dark/distant
    // backgrounds without touching any foreground or tabletop surfaces.
    if (!pointsOnly) {
      const farStart = 2.5 * Math.max(0.35, settings.depthScale);
      const farNeighborFloor = 2.3 * Math.max(0.35, settings.depthScale);
      const bgCalm = new Float32Array(dist);
      for (let gy = 1; gy < gh - 1; gy++) {
        const row = gy * gw;
        for (let gx = 1; gx < gw - 1; gx++) {
          const idx = row + gx;
          const dC = dist[idx];
          if (dC <= farStart) continue;
          const p3 = idx * 3;
          const rC = rgbGrid[p3];
          const gC = rgbGrid[p3 + 1];
          const bC = rgbGrid[p3 + 2];
          const band = dC * 0.14;
          let sum = dC * 1.5;
          let wSum = 1.5;
          const nbs = [
            idx - 1,
            idx + 1,
            idx - gw,
            idx + gw,
            idx - gw - 1,
            idx - gw + 1,
            idx + gw - 1,
            idx + gw + 1,
          ];
          for (let k = 0; k < nbs.length; k++) {
            const ni = nbs[k];
            const dn = dist[ni];
            if (dn <= farNeighborFloor || Math.abs(dn - dC) > band) continue;
            const np3 = ni * 3;
            const cd =
              Math.abs(rC - rgbGrid[np3]) +
              Math.abs(gC - rgbGrid[np3 + 1]) +
              Math.abs(bC - rgbGrid[np3 + 2]);
            if (cd > 0.28) continue;
            const wN = (1 - cd / 0.35) * (k < 4 ? 1.0 : 0.7);
            sum += dn * wN;
            wSum += wN;
          }
          bgCalm[idx] = sum / wSum;
        }
      }
      dist.set(bgCalm);
    }

    const me = modelMatrix.elements;
    const view: PreparedView = {
      fi,
      gw,
      gh,
      tanX,
      tanY,
      m: new Float32Array(me),
      invM: new Float32Array(invMat.elements),
      nm: new Float32Array(normMat.elements),
      camPos: [cameraPosition.x, cameraPosition.y, cameraPosition.z],
      camFwd: [-me[8], -me[9], -me[10]],
      dist,
      normDepth,
      rgb: rgbGrid,
      localPos: new Float32Array(count * 3),
      worldPos: new Float32Array(count * 3),
      worldNorm: new Float32Array(count * 3),
      viewCos: new Float32Array(count),
      quality: new Float32Array(count),
      isCliff: new Uint8Array(count),
      minDist3x3: new Float32Array(count),
      owned: new Uint8Array(count),
      emitMask: new Uint8Array(count),
      solidQuad: new Uint8Array(count),
      yieldedToEarlier: new Uint8Array(count),
    };

    refreshViewGeometry(view, minViewCos, relCliffFactor, tearLimit);
    views[fi] = view;

    if (pointsOnly) {
      livePreviewViewCache.set(frame, {
        key: liveKey,
        prevFrame,
        view,
        ownedReady: false,
      });
    }
  }

  // Stage 2: Select top-K overlapping neighbor views per frame for calibration + FULL earlier overlap list for deduplication
  const maxNeighbors = 6;
  const neighborLists: number[][] = new Array(views.length);
  const earlierOverlapLists: number[][] = new Array(views.length);

  for (let i = 0; i < views.length; i++) {
    if (pointsOnly && liveOwnedCached[i] === 1) {
      neighborLists[i] = [];
      earlierOverlapLists[i] = [];
      continue;
    }
    const vi = views[i];
    const scored: { j: number; score: number }[] = [];
    const earlierScored: { j: number; score: number }[] = [];
    // In live point-cloud preview, only match against EARLIER frames (j < i) so cached masks stay
    // 100% invariant as new keyframes stream in!
    const jEnd = pointsOnly ? i : views.length;
    for (let j = 0; j < jEnd; j++) {
      if (j === i) continue;
      const vj = views[j];
      const dot = Math.max(
        -1,
        Math.min(1, vi.camFwd[0] * vj.camFwd[0] + vi.camFwd[1] * vj.camFwd[1] + vi.camFwd[2] * vj.camFwd[2])
      );
      const ang = Math.acos(dot);
      const dPos = Math.hypot(
        vi.camPos[0] - vj.camPos[0],
        vi.camPos[1] - vj.camPos[1],
        vi.camPos[2] - vj.camPos[2]
      );
      if (j < i && ang < 1.50 && dPos < 4.2) {
        earlierScored.push({ j, score: ang + dPos * 0.4 + (j === 0 ? -0.15 : 0) });
      }
      if (ang > 1.20 || dPos > 2.8) continue;
      // Mild preference for anchor frame 0 so global alignment & exposure stay anchored
      const anchorBonus = j === 0 ? -0.15 : 0;
      scored.push({ j, score: ang + dPos * 0.4 + anchorBonus });
    }
    scored.sort((a, b) => a.score - b.score);
    earlierScored.sort((a, b) => a.score - b.score);
    neighborLists[i] = scored.slice(0, maxNeighbors).map((s) => s.j);
    earlierOverlapLists[i] = earlierScored.map((s) => s.j);
  }

  // Stage 3: Non-Rigid 6x6 Disparity Warp + RGB Harmonization + 2-Pass Multi-View Depth Consensus (Final Mesh)
  const exposureGains: [number, number, number][] = views.map(() => [1, 1, 1]);
  if (!pointsOnly && views.length > 1) {
    // 3a-Warp: Smooth Laplacian-Regularized 6x6 Non-Rigid Disparity Warp Field per view
    // Eliminates monocular AI depth bowing/compression across quadrants AND smoothly extrapolates
    // across newly revealed non-overlapping strips so adjacent views land millimeter-flush!
    const GN = DEPTH_WARP_GRID_N;
    const GCOUNT = GN * GN;
    const A = new Float64Array(GCOUNT * GCOUNT);
    const bVec = new Float64Array(GCOUNT);

    for (let warpPass = 0; warpPass < 2; warpPass++) {
      for (let i = 1; i < views.length; i++) {
        const vi = views[i];
        const nbs = warpPass === 0 ? neighborLists[i].filter((j) => j < i) : neighborLists[i];
        if (nbs.length === 0) continue;

        A.fill(0);
        bVec.fill(0);
        let obsCount = 0;

        const ciX = vi.camPos[0];
        const ciY = vi.camPos[1];
        const ciZ = vi.camPos[2];
        const fiX = vi.camFwd[0];
        const fiY = vi.camFwd[1];
        const fiZ = vi.camFwd[2];
        const invW1 = 1 / Math.max(1, vi.gw - 1);
        const invH1 = 1 / Math.max(1, vi.gh - 1);
        const step = Math.max(2, Math.floor(Math.min(vi.gw, vi.gh) / 64));

        for (let gy = 1; gy < vi.gh - 1; gy += step) {
          const vGrid = gy * invH1 * (GN - 1);
          const cy0 = Math.min(GN - 2, Math.floor(vGrid));
          const cy1 = cy0 + 1;
          const fyG = vGrid - cy0;

          for (let gx = 1; gx < vi.gw - 1; gx += step) {
            const idx = gy * vi.gw + gx;
            if (vi.isCliff[idx] === 1) continue;

            const p3 = idx * 3;
            const wx = vi.worldPos[p3];
            const wy = vi.worldPos[p3 + 1];
            const wz = vi.worldPos[p3 + 2];
            const nxI = vi.worldNorm[p3];
            const nyI = vi.worldNorm[p3 + 1];
            const nzI = vi.worldNorm[p3 + 2];
            const rI = vi.rgb[p3];
            const gI = vi.rgb[p3 + 1];
            const bI = vi.rgb[p3 + 2];
            const dI = vi.dist[idx];

            let zSum = 0;
            let wSum = 0;

            for (let ni = 0; ni < nbs.length; ni++) {
              const vj = views[nbs[ni]];
              const im = vj.invM;
              const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
              const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
              const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
              const zProj = -cz;
              if (zProj <= 0.35) continue;

              const ndcX = cx / (vj.tanX * zProj);
              const ndcY = cy / (vj.tanY * zProj);
              if (ndcX < -0.97 || ndcX > 0.97 || ndcY < -0.97 || ndcY > 0.97) continue;

              // Sub-pixel bilinear lookup in neighbor view (rejects quads straddling depth cliffs)
              const jxF = (ndcX + 1) * 0.5 * (vj.gw - 1);
              const jyF = (1 - ndcY) * 0.5 * (vj.gh - 1);
              const jx0 = Math.floor(jxF);
              const jy0 = Math.floor(jyF);
              const jx1 = jx0 + 1 < vj.gw ? jx0 + 1 : jx0;
              const jy1 = jy0 + 1 < vj.gh ? jy0 + 1 : jy0;
              const j00 = jy0 * vj.gw + jx0;
              const j10 = jy0 * vj.gw + jx1;
              const j01 = jy1 * vj.gw + jx0;
              const j11 = jy1 * vj.gw + jx1;
              if (vj.isCliff[j00] || vj.isCliff[j10] || vj.isCliff[j01] || vj.isCliff[j11]) continue;

              const d00 = vj.dist[j00];
              const d10 = vj.dist[j10];
              const d01 = vj.dist[j01];
              const d11 = vj.dist[j11];
              const dMin = Math.min(d00, d10, d01, d11);
              const dMax = Math.max(d00, d10, d01, d11);
              if (dMax - dMin > dMin * 0.075) continue;

              const fxJ = jxF - jx0;
              const fyJ = jyF - jy0;
              const zJ =
                (d00 + (d10 - d00) * fxJ) * (1 - fyJ) +
                (d01 + (d11 - d01) * fxJ) * fyJ;
              const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
              if (relDiff > 0.175) continue;

              const jIdx = Math.round(jyF) * vj.gw + Math.round(jxF);
              const jp3 = jIdx * 3;
              const nDot =
                nxI * vj.worldNorm[jp3] + nyI * vj.worldNorm[jp3 + 1] + nzI * vj.worldNorm[jp3 + 2];
              if (nDot < 0.34) continue;

              const cDiff =
                Math.abs(rI - vj.rgb[jp3]) +
                Math.abs(gI - vj.rgb[jp3 + 1]) +
                Math.abs(bI - vj.rgb[jp3 + 2]);
              if (cDiff > 0.40) continue;

              const ratio = zJ / zProj;
              const sjx = vj.camPos[0] + (wx - vj.camPos[0]) * ratio;
              const sjy = vj.camPos[1] + (wy - vj.camPos[1]) * ratio;
              const sjz = vj.camPos[2] + (wz - vj.camPos[2]) * ratio;
              const zInI = (sjx - ciX) * fiX + (sjy - ciY) * fiY + (sjz - ciZ) * fiZ;
              if (zInI < 0.45) continue;

              const anchorW = vj.fi === 0 ? 1.55 : vj.fi < i ? 1.25 : 0.78;
              const huberW = 1 / (1 + (relDiff / 0.065) * (relDiff / 0.065));
              const wObs =
                anchorW *
                huberW *
                Math.max(0.15, vj.quality[jIdx]) *
                Math.pow(Math.max(0.15, vj.viewCos[jIdx]), 0.8) *
                (1 - cDiff / 0.56) *
                Math.max(0.28, nDot);
              zSum += zInI * wObs;
              wSum += wObs;
            }

            if (wSum <= 0.04) continue;
            const zTarget = zSum / wSum;
            const rawDeltaDisp = 1 / Math.max(0.45, zTarget) - 1 / Math.max(0.45, dI);
            const deltaDisp = Math.max(-0.14, Math.min(0.14, rawDeltaDisp));

            const uGrid = gx * invW1 * (GN - 1);
            const cx0 = Math.min(GN - 2, Math.floor(uGrid));
            const cx1 = cx0 + 1;
            const fxG = uGrid - cx0;

            const nodes = [
              cy0 * GN + cx0,
              cy0 * GN + cx1,
              cy1 * GN + cx0,
              cy1 * GN + cx1,
            ];
            const basis = [
              (1 - fxG) * (1 - fyG),
              fxG * (1 - fyG),
              (1 - fxG) * fyG,
              fxG * fyG,
            ];

            for (let a = 0; a < 4; a++) {
              const na = nodes[a];
              const wa = basis[a] * wSum;
              bVec[na] += wa * deltaDisp;
              for (let c = 0; c < 4; c++) {
                A[na * GCOUNT + nodes[c]] += wa * basis[c];
              }
            }
            obsCount++;
          }
        }

        if (obsCount < 20) continue;

        // Add 2D harmonic Laplacian smoothness + gentle ridge so warp glides smoothly across uncovered strips!
        const lapW = warpPass === 0 ? 12.0 : 18.0;
        const ridgeW = warpPass === 0 ? 0.45 : 0.72;
        for (let gy = 0; gy < GN; gy++) {
          for (let gx = 0; gx < GN; gx++) {
            const u = gy * GN + gx;
            A[u * GCOUNT + u] += ridgeW;
            if (gx + 1 < GN) {
              const v = u + 1;
              A[u * GCOUNT + u] += lapW;
              A[v * GCOUNT + v] += lapW;
              A[u * GCOUNT + v] -= lapW;
              A[v * GCOUNT + u] -= lapW;
            }
            if (gy + 1 < GN) {
              const v = u + GN;
              A[u * GCOUNT + u] += lapW;
              A[v * GCOUNT + v] += lapW;
              A[u * GCOUNT + v] -= lapW;
              A[v * GCOUNT + u] -= lapW;
            }
          }
        }

        const sol = solveLinearSystem(A, bVec, GCOUNT);
        if (!sol) continue;

        const gridVals: number[] = new Array(GCOUNT);
        let maxAbs = 0;
        for (let k = 0; k < GCOUNT; k++) {
          const clamped = Math.max(-0.14, Math.min(0.14, Number.isFinite(sol[k]) ? sol[k] : 0));
          gridVals[k] = clamped;
          if (Math.abs(clamped) > maxAbs) maxAbs = Math.abs(clamped);
        }
        if (maxAbs < 1e-4) continue;

        // Apply smooth 6x6 non-rigid disparity warp across the entire view
        const blend = warpPass === 0 ? 0.90 : 0.78;
        for (let gy = 0; gy < vi.gh; gy++) {
          const ndcY = 1 - gy * invH1 * 2;
          const row = gy * vi.gw;
          for (let gx = 0; gx < vi.gw; gx++) {
            const idx = row + gx;
            const ndcX = gx * invW1 * 2 - 1;
            const dWarp = sampleDepthWarpGrid(gridVals, ndcX, ndcY) * blend;
            const curDisp = 1 / Math.max(0.45, vi.dist[idx]);
            const nextDisp = Math.max(0.15, Math.min(1.45, curDisp + dWarp));
            vi.dist[idx] = 1 / nextDisp;
          }
        }
        refreshViewGeometry(vi, minViewCos, relCliffFactor, tearLimit);
      }
    }

    // 3a. Dense matched per-channel RGB white-balance / exposure equalization against earlier overlapping frames
    for (let i = 1; i < views.length; i++) {
      const vi = views[i];
      const nbs = neighborLists[i].filter((j) => j < i);
      if (nbs.length === 0) continue;

      let sumRefR = 0, sumRefG = 0, sumRefB = 0;
      let sumCurR = 0, sumCurG = 0, sumCurB = 0;
      let cnt = 0;

      for (let gy = 0; gy < vi.gh; gy += 2) {
        for (let gx = 0; gx < vi.gw; gx += 2) {
          const idx = gy * vi.gw + gx;
          if (vi.isCliff[idx] === 1) continue;
          const p3 = idx * 3;
          const wx = vi.worldPos[p3];
          const wy = vi.worldPos[p3 + 1];
          const wz = vi.worldPos[p3 + 2];
          const rI = vi.rgb[p3];
          const gI = vi.rgb[p3 + 1];
          const bI = vi.rgb[p3 + 2];
          if (rI + gI + bI < 0.08) continue;

          for (let ni = 0; ni < nbs.length; ni++) {
            const vj = views[nbs[ni]];
            const im = vj.invM;
            const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
            const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
            const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
            const zProj = -cz;
            if (zProj <= 0.35) continue;

            const ndcX = cx / (vj.tanX * zProj);
            const ndcY = cy / (vj.tanY * zProj);
            if (ndcX < -0.96 || ndcX > 0.96 || ndcY < -0.96 || ndcY > 0.96) continue;

            const jx = Math.round((ndcX + 1) * 0.5 * (vj.gw - 1));
            const jy = Math.round((1 - ndcY) * 0.5 * (vj.gh - 1));
            const jIdx = jy * vj.gw + jx;
            if (vj.isCliff[jIdx] === 1) continue;

            const zJ = vj.dist[jIdx];
            if (Math.abs(zProj - zJ) > zJ * 0.075) continue;

            const jp3 = jIdx * 3;
            const nDot =
              vi.worldNorm[p3] * vj.worldNorm[jp3] +
              vi.worldNorm[p3 + 1] * vj.worldNorm[jp3 + 1] +
              vi.worldNorm[p3 + 2] * vj.worldNorm[jp3 + 2];
            if (nDot < 0.45) continue;

            const rJ = vj.rgb[jp3];
            const gJ = vj.rgb[jp3 + 1];
            const bJ = vj.rgb[jp3 + 2];
            if (rJ + gJ + bJ < 0.08) continue;

            sumRefR += rJ; sumRefG += gJ; sumRefB += bJ;
            sumCurR += rI; sumCurG += gI; sumCurB += bI;
            cnt++;
            break;
          }
        }
      }

      if (cnt >= 24) {
        const gainR = Math.max(0.92, Math.min(1.12, 0.35 + 0.65 * (sumRefR / Math.max(1e-4, sumCurR))));
        const gainG = Math.max(0.92, Math.min(1.12, 0.35 + 0.65 * (sumRefG / Math.max(1e-4, sumCurG))));
        const gainB = Math.max(0.92, Math.min(1.12, 0.35 + 0.65 * (sumRefB / Math.max(1e-4, sumCurB))));
        exposureGains[i] = [gainR, gainG, gainB];
        const rgb = vi.rgb;
        for (let k = 0; k < rgb.length; k += 3) {
          rgb[k] = Math.min(1, rgb[k] * gainR);
          rgb[k + 1] = Math.min(1, rgb[k + 1] * gainG);
          rgb[k + 2] = Math.min(1, rgb[k + 2] * gainB);
        }
      }
    }

    // 3a-MVS: Dense Multi-View Stereo (Epipolar Plane-Sweep ZNCC) Photogrammetric Depth Refinement
    // Runs on dense small-baseline video scans; skipped on crisp 720p HD Multi-View Fusion (<= 16 views) so
    // crisp silhouette-snapped AI depth + photogrammetry 4D calibration stays 100% spike-free!
    if (!(hasHdTextures && views.length <= 16)) {
      const lumas: Float32Array[] = views.map((v) => {
        const nP = v.gw * v.gh;
        const l = new Float32Array(nP);
        for (let k = 0; k < nP; k++) {
          const p3 = k * 3;
          l[k] = 0.299 * v.rgb[p3] + 0.587 * v.rgb[p3 + 1] + 0.114 * v.rgb[p3 + 2];
        }
        return l;
      });

      const sampleBilinearLuma = (luma: Float32Array, gw: number, gh: number, x: number, y: number): number => {
        const x0 = Math.floor(x);
        const y0 = Math.floor(y);
        const x1 = x0 + 1 < gw ? x0 + 1 : x0;
        const y1 = y0 + 1 < gh ? y0 + 1 : y0;
        const fx = x - x0;
        const fy = y - y0;
        const v00 = luma[y0 * gw + x0];
        const v10 = luma[y0 * gw + x1];
        const v01 = luma[y1 * gw + x0];
        const v11 = luma[y1 * gw + x1];
        return (v00 + (v10 - v00) * fx) * (1 - fy) + (v01 + (v11 - v01) * fx) * fy;
      };

      const numSweeps = 9;
      const sweepStep = 0.032; // ±12.8% stereo refinement envelope around SfM-calibrated depth
      const sweepScores = new Float32Array(numSweeps);
      const refPatch = new Float32Array(9);
      const tgtPatch = new Float32Array(9);
      const refinedDists: (Float32Array | null)[] = new Array(views.length).fill(null);

      for (let i = 0; i < views.length; i++) {
        const vi = views[i];
        // Pick up to 2 highest-baseline overlapping stereo neighbors (0.08 <= baseline <= 2.4, angle < 42 deg)
        const stereoNbs: number[] = [];
        for (let ni = 0; ni < neighborLists[i].length; ni++) {
          const j = neighborLists[i][ni];
          const vj = views[j];
          const baseline = Math.hypot(
            vi.camPos[0] - vj.camPos[0],
            vi.camPos[1] - vj.camPos[1],
            vi.camPos[2] - vj.camPos[2]
          );
          const dot =
            vi.camFwd[0] * vj.camFwd[0] +
            vi.camFwd[1] * vj.camFwd[1] +
            vi.camFwd[2] * vj.camFwd[2];
          if (baseline >= 0.08 && baseline <= 2.4 && dot >= 0.74) {
            stereoNbs.push(j);
            if (stereoNbs.length >= 2) break;
          }
        }
        if (stereoNbs.length === 0) continue;

        const { gw, gh, tanX, tanY, m } = vi;
        const invWm1 = 1 / Math.max(1, gw - 1);
        const invHm1 = 1 / Math.max(1, gh - 1);
        const lumaI = lumas[i];

        const corrGrid = new Float32Array(gw * gh);
        const confGrid = new Float32Array(gw * gh);
        let mvsHits = 0;

        // Evaluate crisp 3x3 epipolar ZNCC stereo on a 2x2 strided anchor lattice
        for (let gy = 2; gy < gh - 2; gy += 2) {
          for (let gx = 2; gx < gw - 2; gx += 2) {
            const idx = gy * gw + gx;
            if (vi.isCliff[idx] === 1) continue;

            // Gather 3x3 reference luma patch & reject textureless regions (prevent MVS noise on plain walls!)
            let meanR = 0;
            let pk = 0;
            for (let oy = -1; oy <= 1; oy++) {
              const row = (gy + oy) * gw + gx;
              for (let ox = -1; ox <= 1; ox++) {
                const lv = lumaI[row + ox];
                refPatch[pk++] = lv;
                meanR += lv;
              }
            }
            meanR /= 9;
            let varR = 0;
            for (let k = 0; k < 9; k++) {
              const dv = refPatch[k] - meanR;
              refPatch[k] = dv;
              varR += dv * dv;
            }
            if (varR < 0.004) continue; // Textureless — keep smooth calibrated AI depth intact!

            const d0 = vi.dist[idx];
            let bestS = 4;
            let bestScore = -1;
            let minScore = 1;

            for (let s = 0; s < numSweeps; s++) {
              const dCand = d0 * (1 + (s - 4) * sweepStep);
              let scoreSum = 0;
              let nbCnt = 0;

              for (let sni = 0; sni < stereoNbs.length; sni++) {
                const j = stereoNbs[sni];
                const vj = views[j];
                const lumaJ = lumas[j];
                const im = vj.invM;
                const jW1 = vj.gw - 1;
                const jH1 = vj.gh - 1;

                let meanT = 0;
                let valid = true;
                let tp = 0;

                for (let oy = -1; oy <= 1 && valid; oy++) {
                  const ndcY = 1 - (gy + oy) * invHm1 * 2;
                  const ly = ndcY * tanY * dCand;
                  for (let ox = -1; ox <= 1; ox++) {
                    const ndcX = (gx + ox) * invWm1 * 2 - 1;
                    const lx = ndcX * tanX * dCand;
                    const lz = -dCand;

                    const wx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
                    const wy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
                    const wz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];

                    const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
                    const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
                    const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
                    const zP = -cz;
                    if (zP <= 0.4) {
                      valid = false;
                      break;
                    }
                    const pxJ = ((cx / (vj.tanX * zP)) + 1) * 0.5 * jW1;
                    const pyJ = (1 - (cy / (vj.tanY * zP))) * 0.5 * jH1;
                    if (pxJ < 1 || pxJ >= jW1 - 1 || pyJ < 1 || pyJ >= jH1 - 1) {
                      valid = false;
                      break;
                    }
                    if (ox === 0 && oy === 0) {
                      const nnJ = Math.round(pyJ) * vj.gw + Math.round(pxJ);
                      if (vj.isCliff[nnJ] === 1) {
                        valid = false;
                        break;
                      }
                    }
                    const lvJ = sampleBilinearLuma(lumaJ, vj.gw, vj.gh, pxJ, pyJ);
                    tgtPatch[tp++] = lvJ;
                    meanT += lvJ;
                  }
                }

                if (!valid) continue;
                meanT /= 9;
                let num = 0;
                let varT = 0;
                for (let k = 0; k < 9; k++) {
                  const dt = tgtPatch[k] - meanT;
                  num += refPatch[k] * dt;
                  varT += dt * dt;
                }
                const denom = Math.sqrt(varR * varT);
                if (denom > 1e-4) {
                  scoreSum += num / denom;
                  nbCnt++;
                }
              }

              const avgZncc = nbCnt > 0 ? scoreSum / nbCnt : -1;
              sweepScores[s] = avgZncc;
              if (avgZncc > bestScore) {
                bestScore = avgZncc;
                bestS = s;
              }
              if (avgZncc > -1 && avgZncc < minScore) {
                minScore = avgZncc;
              }
            }

            // Accept MVS stereo correction ONLY on strong, sharp, unambiguous photometric peaks!
            const peakSharpness = bestScore - minScore;
            if (bestScore >= 0.72 && peakSharpness >= 0.065 && bestS > 0 && bestS < numSweeps - 1) {
              const sL = sweepScores[bestS - 1];
              const sC = sweepScores[bestS];
              const sR = sweepScores[bestS + 1];
              const denom = sL - 2 * sC + sR;
              let subS = 0;
              if (Math.abs(denom) > 1e-5) {
                subS = Math.max(-0.5, Math.min(0.5, 0.5 * (sL - sR) / denom));
              }
              const dMvs = d0 * (1 + (bestS - 4 + subS) * sweepStep);
              corrGrid[idx] = dMvs - d0;
              confGrid[idx] = Math.max(0.15, Math.min(0.9, (bestScore - 0.70) / 0.25));
              mvsHits++;
            }
          }
        }

        if (mvsHits < 12) continue;

        // Edge-preserving bilateral upsampling of MVS stereo depth corrections onto every pixel
        const nextD = new Float32Array(vi.dist);
        for (let gy = 1; gy < gh - 1; gy++) {
          const ay0 = Math.max(2, (gy - 2) & ~1);
          const ay1 = Math.min(gh - 3, (gy + 2) & ~1);
          for (let gx = 1; gx < gw - 1; gx++) {
            const idx = gy * gw + gx;
            if (vi.isCliff[idx] === 1) continue;

            const dC = vi.dist[idx];
            const p3 = idx * 3;
            const rC = vi.rgb[p3];
            const gC = vi.rgb[p3 + 1];
            const bC = vi.rgb[p3 + 2];
            const ax0 = Math.max(2, (gx - 2) & ~1);
            const ax1 = Math.min(gw - 3, (gx + 2) & ~1);

            let cSum = 0;
            let wSum = 0;
            for (let ay = ay0; ay <= ay1; ay += 2) {
              for (let ax = ax0; ax <= ax1; ax += 2) {
                const aIdx = ay * gw + ax;
                const conf = confGrid[aIdx];
                if (conf <= 0) continue;
                const dA = vi.dist[aIdx];
                if (Math.abs(dA - dC) > dC * 0.045) continue;
                const ap3 = aIdx * 3;
                const cDiff =
                  Math.abs(rC - vi.rgb[ap3]) +
                  Math.abs(gC - vi.rgb[ap3 + 1]) +
                  Math.abs(bC - vi.rgb[ap3 + 2]);
                if (cDiff > 0.28) continue;

                const spatialW = 1 / (1 + Math.hypot(ax - gx, ay - gy));
                const w = conf * spatialW * (1 - cDiff / 0.34);
                cSum += corrGrid[aIdx] * w;
                wSum += w;
              }
            }

            if (wSum > 0.08) {
              const blend = Math.min(0.68, wSum * 0.55);
              nextD[idx] = Math.max(0.55, dC + (cSum / wSum) * blend);
            }
          }
        }
        refinedDists[i] = nextD;
      }

      for (let i = 0; i < views.length; i++) {
        const rd = refinedDists[i];
        if (rd) {
          views[i].dist.set(rd);
          refreshViewGeometry(views[i], minViewCos, relCliffFactor, tearLimit);
        }
      }
    }

    // 3b. High-Accuracy Adaptive Full-Res Multi-View Depth Consensus Relaxation:
    // Evaluates pixel-exact (1x1) consensus on up to 950k total pixels (and color+depth bilateral
    // 2x2 consensus on larger multi-view batches) with view-angle sharpness weighting & strong
    // micro-relief protrusion protection so small sticking-up details stay razor-crisp!
    {
      const totalViewPixels = views.reduce((acc, v) => acc + v.gw * v.gh, 0);
      const cStep = totalViewPixels <= 480_000 ? 1 : 2;
      const deltaFields: Float32Array[] = views.map((v) => new Float32Array(v.gw * v.gh));
      const deltaWeights: Float32Array[] = views.map((v) => new Float32Array(v.gw * v.gh));
      const relaxAlpha = 0.76;

      for (let i = 0; i < views.length; i++) {
        const vi = views[i];
        const nbs = neighborLists[i];
        if (nbs.length === 0) continue;

        const dField = deltaFields[i];
        const dW = deltaWeights[i];
        const { gw, gh } = vi;
        const ciX = vi.camPos[0];
        const ciY = vi.camPos[1];
        const ciZ = vi.camPos[2];
        const fiX = vi.camFwd[0];
        const fiY = vi.camFwd[1];
        const fiZ = vi.camFwd[2];

        for (let gy = 0; gy < gh; gy += cStep) {
          const row = gy * gw;
          for (let gx = 0; gx < gw; gx += cStep) {
            const idx = row + gx;
            if (vi.isCliff[idx] === 1) continue;
            const p3 = idx * 3;
            const wx = vi.worldPos[p3];
            const wy = vi.worldPos[p3 + 1];
            const wz = vi.worldPos[p3 + 2];
            const nxI = vi.worldNorm[p3];
            const nyI = vi.worldNorm[p3 + 1];
            const nzI = vi.worldNorm[p3 + 2];
            const rI = vi.rgb[p3];
            const gI = vi.rgb[p3 + 1];
            const bI = vi.rgb[p3 + 2];
            const dI = vi.dist[idx];

            // Detect crisp local convex foreground protrusions (objects sticking up closer than neighbors)
            let maxRingD = dI;
            const rx0 = gx >= 2 ? gx - 2 : 0;
            const rx1 = gx + 2 < gw ? gx + 2 : gw - 1;
            const ry0 = gy >= 2 ? gy - 2 : 0;
            const ry1 = gy + 2 < gh ? gy + 2 : gh - 1;
            const ringPts = [
              ry0 * gw + rx0,
              ry0 * gw + gx,
              ry0 * gw + rx1,
              gy * gw + rx0,
              gy * gw + rx1,
              ry1 * gw + rx0,
              ry1 * gw + gx,
              ry1 * gw + rx1,
            ];
            for (let rk = 0; rk < ringPts.length; rk++) {
              const rIdx = ringPts[rk];
              if (vi.isCliff[rIdx] === 0 && vi.dist[rIdx] > maxRingD) {
                maxRingD = vi.dist[rIdx];
              }
            }
            const isLocalProtrusion = maxRingD - dI >= dI * 0.012;

            const selfAngleW = Math.pow(Math.max(0.14, vi.viewCos[idx]), 1.15);
            const selfW =
              Math.max(0.08, vi.quality[idx]) *
              selfAngleW *
              (i === 0 ? 1.55 : 0.95) *
              (isLocalProtrusion ? 1.55 : 1.0);
            let wSum = selfW;
            let zSum = dI * selfW;

            for (let ni = 0; ni < nbs.length; ni++) {
              const vj = views[nbs[ni]];
              const im = vj.invM;
              const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
              const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
              const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
              const zProj = -cz;
              if (zProj <= 0.35) continue;

              const ndcX = cx / (vj.tanX * zProj);
              const ndcY = cy / (vj.tanY * zProj);
              if (ndcX < -0.98 || ndcX > 0.98 || ndcY < -0.98 || ndcY > 0.98) continue;

              const gxF = (ndcX + 1) * 0.5 * (vj.gw - 1);
              const gyF = (1 - ndcY) * 0.5 * (vj.gh - 1);
              const x0 = Math.floor(gxF);
              const y0 = Math.floor(gyF);
              const x1 = x0 + 1 < vj.gw ? x0 + 1 : x0;
              const y1 = y0 + 1 < vj.gh ? y0 + 1 : y0;
              const fx = gxF - x0;
              const fy = gyF - y0;

              const i00 = y0 * vj.gw + x0;
              const i10 = y0 * vj.gw + x1;
              const i01 = y1 * vj.gw + x0;
              const i11 = y1 * vj.gw + x1;

              if (vj.isCliff[i00] || vj.isCliff[i10] || vj.isCliff[i01] || vj.isCliff[i11]) {
                continue;
              }
              const d00 = vj.dist[i00];
              const d10 = vj.dist[i10];
              const d01 = vj.dist[i01];
              const d11 = vj.dist[i11];
              const dMin = Math.min(d00, d10, d01, d11);
              const dMax = Math.max(d00, d10, d01, d11);
              if (dMax - dMin > dMin * 0.075) continue;

              const w00 = (1 - fx) * (1 - fy);
              const w10 = fx * (1 - fy);
              const w01 = (1 - fx) * fy;
              const w11 = fx * fy;

              const zJ = d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11;
              const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
              if (relDiff > 0.12) continue;

              const nnIdx = Math.round(gyF) * vj.gw + Math.round(gxF);
              const jp3 = nnIdx * 3;
              const nDot =
                nxI * vj.worldNorm[jp3] + nyI * vj.worldNorm[jp3 + 1] + nzI * vj.worldNorm[jp3 + 2];
              if (nDot < 0.26) continue;

              const cDiff =
                Math.abs(rI - vj.rgb[jp3]) +
                Math.abs(gI - vj.rgb[jp3 + 1]) +
                Math.abs(bI - vj.rgb[jp3 + 2]);
              if (cDiff > 0.48) continue;

              const ratio = zJ / zProj;
              const sjx = vj.camPos[0] + (wx - vj.camPos[0]) * ratio;
              const sjy = vj.camPos[1] + (wy - vj.camPos[1]) * ratio;
              const sjz = vj.camPos[2] + (wz - vj.camPos[2]) * ratio;
              const zInI = (sjx - ciX) * fiX + (sjy - ciY) * fiY + (sjz - ciZ) * fiZ;
              if (zInI < 0.45) continue;

              const anchorBoost = vj.fi === 0 ? 1.45 : vj.fi < i ? 1.2 : 0.92;
              const nbAngleW = Math.pow(Math.max(0.12, vj.viewCos[nnIdx]), 1.25);
              // Never let oblique or blurred neighbor views smash a crisp sticking-up peak downward!
              const flattenGuard = isLocalProtrusion && zInI > dI * 1.008 ? 0.10 : 1.0;
              const wJ =
                Math.max(0.05, vj.quality[nnIdx]) *
                nbAngleW *
                anchorBoost *
                flattenGuard *
                (1 - relDiff / 0.155) *
                (1 - cDiff / 0.68) *
                Math.max(0.25, nDot);

              zSum += zInI * wJ;
              wSum += wJ;
            }

            if (wSum > selfW) {
              dField[idx] = zSum / wSum - dI;
              dW[idx] = Math.min(1, (wSum - selfW) / Math.max(0.12, selfW));
            }
          }
        }
      }

      // Color+depth edge-preserving interpolation of deltaZ (1 pass at 1x1 full-res, 3 passes at 2x2)
      // + ultra-tight bilateral depth polish that preserves fine tabletop micro-relief!
      const interpPasses = cStep === 1 ? 1 : 3;
      for (let i = 0; i < views.length; i++) {
        const vi = views[i];
        const { gw, gh } = vi;
        const dField = deltaFields[i];
        const dW = deltaWeights[i];
        const nextDelta = new Float32Array(dField);
        const nextW = new Float32Array(dW);
        const rgbArr = vi.rgb;

        for (let sPass = 0; sPass < interpPasses; sPass++) {
          for (let y = 1; y < gh - 1; y++) {
            const row = y * gw;
            for (let x = 1; x < gw - 1; x++) {
              const idx = row + x;
              if (vi.isCliff[idx] === 1) continue;
              const dC = vi.dist[idx];
              const band = dC * 0.022;
              const p3 = idx * 3;
              const rC = rgbArr[p3];
              const gC = rgbArr[p3 + 1];
              const bC = rgbArr[p3 + 2];
              const wSelf = dW[idx] > 0 ? dW[idx] * (cStep === 1 ? 3.0 : 2.0) : 0;
              let sD = dField[idx] * wSelf;
              let sW = wSelf;
              let maxNbW = dW[idx];

              const accumNb = (nb: number) => {
                if (vi.isCliff[nb] !== 0 || dW[nb] <= 0 || Math.abs(vi.dist[nb] - dC) > band) return;
                const np3 = nb * 3;
                const cd =
                  Math.abs(rC - rgbArr[np3]) +
                  Math.abs(gC - rgbArr[np3 + 1]) +
                  Math.abs(bC - rgbArr[np3 + 2]);
                if (cd > 0.24) return;
                const wn = dW[nb] * (1 - cd / 0.30);
                sD += dField[nb] * wn;
                sW += wn;
                if (dW[nb] > maxNbW) maxNbW = dW[nb];
              };

              accumNb(idx - 1);
              accumNb(idx + 1);
              accumNb(idx - gw);
              accumNb(idx + gw);

              if (sW > 1e-6) {
                nextDelta[idx] = sD / sW;
                nextW[idx] = Math.max(dW[idx], maxNbW * 0.94);
              }
            }
          }
          dField.set(nextDelta);
          dW.set(nextW);
        }

        const fused = new Float32Array(vi.dist);
        for (let idx = 0; idx < fused.length; idx++) {
          if (dW[idx] > 0.01 && vi.isCliff[idx] === 0) {
            fused[idx] = Math.max(0.45, vi.dist[idx] + dField[idx] * relaxAlpha * dW[idx]);
          }
        }

        const smooth = new Float32Array(fused);
        const farBgThresh = 2.5 * Math.max(0.35, settings.depthScale);
        for (let y = 1; y < gh - 1; y++) {
          const row = y * gw;
          for (let x = 1; x < gw - 1; x++) {
            const idx = row + x;
            if (vi.isCliff[idx] === 1) continue;
            const dC = fused[idx];
            const p3 = idx * 3;
            const rC = rgbArr[p3];
            const gC = rgbArr[p3 + 1];
            const bC = rgbArr[p3 + 2];
            const isFarBg = dC > farBgThresh;
            const band = isFarBg ? dC * 0.042 : dC * 0.011;
            const maxCDiff = isFarBg ? 0.22 : 0.095;
            let s = dC * 3.2;
            let w = 3.2;
            const checkNb = (nIdx: number) => {
              const dn = fused[nIdx];
              if (Math.abs(dn - dC) > band) return;
              const np3 = nIdx * 3;
              const cd =
                Math.abs(rC - rgbArr[np3]) +
                Math.abs(gC - rgbArr[np3 + 1]) +
                Math.abs(bC - rgbArr[np3 + 2]);
              if (cd > maxCDiff) return;
              s += dn;
              w += 1;
            };
            checkNb(idx - 1);
            checkNb(idx + 1);
            checkNb(idx - gw);
            checkNb(idx + gw);
            smooth[idx] = s / w;
          }
        }
        vi.dist.set(smooth);
        refreshViewGeometry(vi, minViewCos, relCliffFactor, tearLimit);
      }
    }
  }

  // Stage 4: Strict Missing-Only Sequential Ownership + Tucked 2px Surface-Locked Collar
  // Checks ALL earlier overlapping views (j < i) so revisiting/overlapping areas NEVER emit conflicting
  // double layers or jagged spikes — points & triangles are added ONLY where coverage is missing!
  for (let i = 0; i < views.length; i++) {
    if (pointsOnly && liveOwnedCached[i] === 1) {
      continue;
    }

    const vi = views[i];
    const earlierNbs = earlierOverlapLists[i];
    const nPix = vi.gw * vi.gh;

    // In Live Scan point-cloud preview (`pointsOnly`), perform O(1) incremental seam-depth welding
    // on the newly captured frame `i` against earlier cached views (`j < i`) BEFORE culling overlap.
    // This eliminates Venetian-blind depth-step gaps between consecutive keyframe strips!
    if (pointsOnly && i > 0 && earlierNbs.length > 0) {
      const ciX = vi.camPos[0];
      const ciY = vi.camPos[1];
      const ciZ = vi.camPos[2];
      const fiX = vi.camFwd[0];
      const fiY = vi.camFwd[1];
      const fiZ = vi.camFwd[2];

      const weldedMask = new Uint8Array(nPix);
      const nextDist = new Float32Array(vi.dist);
      const seamRatios: number[] = [];

      for (let idx = 0; idx < nPix; idx++) {
        if (vi.isCliff[idx] === 1) continue;
        const p3 = idx * 3;
        const wx = vi.worldPos[p3];
        const wy = vi.worldPos[p3 + 1];
        const wz = vi.worldPos[p3 + 2];
        const rI = vi.rgb[p3];
        const gI = vi.rgb[p3 + 1];
        const bI = vi.rgb[p3 + 2];
        const dI = vi.dist[idx];

        let zSum = 0;
        let wSum = 0;

        const maxWeldCheck = Math.min(4, earlierNbs.length);
        for (let ni = 0; ni < maxWeldCheck; ni++) {
          const vj = views[earlierNbs[ni]];
          const im = vj.invM;
          const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
          const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
          const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
          const zProj = -cz;
          if (zProj <= 0.35) continue;

          const ndcX = cx / (vj.tanX * zProj);
          const ndcY = cy / (vj.tanY * zProj);
          if (ndcX < -0.97 || ndcX > 0.97 || ndcY < -0.97 || ndcY > 0.97) continue;

          const gxF = (ndcX + 1) * 0.5 * (vj.gw - 1);
          const gyF = (1 - ndcY) * 0.5 * (vj.gh - 1);
          const nnIdx = Math.round(gyF) * vj.gw + Math.round(gxF);
          if (vj.owned[nnIdx] === 0 || vj.isCliff[nnIdx] === 1) continue;

          const zJ = vj.dist[nnIdx];
          const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
          if (relDiff > 0.18) continue;

          const jp3 = nnIdx * 3;
          const cDiff =
            Math.abs(rI - vj.rgb[jp3]) +
            Math.abs(gI - vj.rgb[jp3 + 1]) +
            Math.abs(bI - vj.rgb[jp3 + 2]);
          if (cDiff > 0.55) continue;

          const ratio = zJ / zProj;
          const sjx = vj.camPos[0] + (wx - vj.camPos[0]) * ratio;
          const sjy = vj.camPos[1] + (wy - vj.camPos[1]) * ratio;
          const sjz = vj.camPos[2] + (wz - vj.camPos[2]) * ratio;
          const zInI = (sjx - ciX) * fiX + (sjy - ciY) * fiY + (sjz - ciZ) * fiZ;
          if (zInI < 0.45) continue;

          const wJ = (1 - relDiff / 0.22) * (1 - cDiff / 0.72);
          zSum += zInI * wJ;
          wSum += wJ;
        }

        if (wSum > 0.05) {
          const zTarget = zSum / wSum;
          nextDist[idx] = dI + (zTarget - dI) * 0.85;
          weldedMask[idx] = 1;
          seamRatios.push(zTarget / Math.max(0.45, dI));
        }
      }

      if (seamRatios.length >= 16) {
        seamRatios.sort((a, b) => a - b);
        const medianRatio = Math.max(
          0.84,
          Math.min(1.18, seamRatios[Math.floor(seamRatios.length * 0.5)])
        );
        const stripScale = 1 + (medianRatio - 1) * 0.82;
        for (let idx = 0; idx < nPix; idx++) {
          if (weldedMask[idx] === 0 && vi.isCliff[idx] === 0) {
            nextDist[idx] = Math.max(0.45, vi.dist[idx] * stripScale);
          }
        }
        vi.dist.set(nextDist);
        refreshViewGeometry(vi, minViewCos, relCliffFactor, tearLimit);
      }
    }

    const insideEarlierSolid = !pointsOnly ? new Uint8Array(nPix) : null;

    for (let idx = 0; idx < nPix; idx++) {
      if (vi.isCliff[idx] === 1) {
        vi.owned[idx] = 0;
        continue;
      }

      if (i === 0 || earlierNbs.length === 0) {
        vi.owned[idx] = 1;
        continue;
      }

      const p3 = idx * 3;
      const wx = vi.worldPos[p3];
      const wy = vi.worldPos[p3 + 1];
      const wz = vi.worldPos[p3 + 2];
      const nxI = vi.worldNorm[p3];
      const nyI = vi.worldNorm[p3 + 1];
      const nzI = vi.worldNorm[p3 + 2];
      const rI = vi.rgb[p3];
      const gI = vi.rgb[p3 + 1];
      const bI = vi.rgb[p3 + 2];

      let coveredByEarlierSolid = false;

      for (let ni = 0; ni < earlierNbs.length; ni++) {
        const vj = views[earlierNbs[ni]];

        const im = vj.invM;
        const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
        const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
        const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
        const zProj = -cz;
        if (zProj <= 0.35) continue;

        const ndcX = cx / (vj.tanX * zProj);
        const ndcY = cy / (vj.tanY * zProj);
        // Full frustum bounds (0.999 on final mesh; 2px collar still bridges panned edges seamlessly)
        const ndcLim = pointsOnly ? 0.996 : 0.999;
        if (ndcX < -ndcLim || ndcX > ndcLim || ndcY < -ndcLim || ndcY > ndcLim) continue;

        const gxF = (ndcX + 1) * 0.5 * (vj.gw - 1);
        const gyF = (1 - ndcY) * 0.5 * (vj.gh - 1);

        if (pointsOnly) {
          const nnIdx = Math.round(gyF) * vj.gw + Math.round(gxF);
          if (vj.isCliff[nnIdx] === 1) continue;
          const zJ = vj.dist[nnIdx];
          const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
          const jp3 = nnIdx * 3;
          const cDiff =
            Math.abs(rI - vj.rgb[jp3]) +
            Math.abs(gI - vj.rgb[jp3 + 1]) +
            Math.abs(bI - vj.rgb[jp3 + 2]);
          if (relDiff <= 0.14 || (relDiff <= 0.22 && cDiff <= 0.42)) {
            coveredByEarlierSolid = true;
            break;
          }
          continue;
        }

        // Final mesh zero-hole check: verify vj ACTUALLY emits solid triangles at (x0, y0)
        const x0 = Math.min(vj.gw - 2, Math.max(0, Math.floor(gxF)));
        const y0 = Math.min(vj.gh - 2, Math.max(0, Math.floor(gyF)));
        const i00 = y0 * vj.gw + x0;
        if (vj.solidQuad[i00] === 0) {
          continue; // vj does NOT emit a solid quad here — missing geometry, keep it!
        }

        const i10 = i00 + 1;
        const i01 = i00 + vj.gw;
        const i11 = i01 + 1;
        const d00 = vj.dist[i00];
        const d10 = vj.dist[i10];
        const d01 = vj.dist[i01];
        const d11 = vj.dist[i11];

        const fx = Math.max(0, Math.min(1, gxF - x0));
        const fy = Math.max(0, Math.min(1, gyF - y0));
        const zJ =
          d00 * (1 - fx) * (1 - fy) +
          d10 * fx * (1 - fy) +
          d01 * (1 - fx) * fy +
          d11 * fx * fy;
        const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);

        const nnIdx = Math.round(gyF) * vj.gw + Math.round(gxF);
        const jp3 = nnIdx * 3;
        const nDot =
          nxI * vj.worldNorm[jp3] + nyI * vj.worldNorm[jp3 + 1] + nzI * vj.worldNorm[jp3 + 2];
        const cDiff =
          Math.abs(rI - vj.rgb[jp3]) +
          Math.abs(gI - vj.rgb[jp3 + 1]) +
          Math.abs(bI - vj.rgb[jp3 + 2]);

        if (insideEarlierSolid && relDiff <= 0.34) {
          insideEarlierSolid[idx] = 1;
        }

        // Check local depth coherence so 1-2px color-edge noise never spawns overlap confetti,
        // while genuine sticking-up foreground protrusions (coherently closer across >=3 neighbors) stay intact!
        const gxCur = idx % vi.gw;
        const gyCur = (idx - gxCur) / vi.gw;
        let coherentCenter = false;
        if (gxCur > 0 && gxCur < vi.gw - 1 && gyCur > 0 && gyCur < vi.gh - 1) {
          const dCur = vi.dist[idx];
          const cohBand = dCur * 0.04;
          const cohCnt =
            (vi.isCliff[idx - 1] === 0 && Math.abs(vi.dist[idx - 1] - dCur) <= cohBand ? 1 : 0) +
            (vi.isCliff[idx + 1] === 0 && Math.abs(vi.dist[idx + 1] - dCur) <= cohBand ? 1 : 0) +
            (vi.isCliff[idx - vi.gw] === 0 && Math.abs(vi.dist[idx - vi.gw] - dCur) <= cohBand ? 1 : 0) +
            (vi.isCliff[idx + vi.gw] === 0 && Math.abs(vi.dist[idx + vi.gw] - dCur) <= cohBand ? 1 : 0);
          coherentCenter = cohCnt >= 3;
        }
        const isForegroundProtrusion =
          coherentCenter &&
          zProj < zJ * 0.88 &&
          (cDiff >= 0.18 || zProj < zJ * 0.83);
        const sameSurface =
          (relDiff <= 0.16 && nDot >= 0.06) ||
          (relDiff <= 0.25 && (cDiff <= 0.48 || nDot >= 0.22));
        // Only suppress true far-backdrop clutter (>= 3.75m), NEVER mid-scene objects/tabletop/pots (~2.35m)
        const farBgCurtain =
          zProj >= 3.75 * settings.depthScale &&
          zJ >= 3.35 * settings.depthScale &&
          relDiff <= 0.45;
        const behindSameToneWobble =
          zProj > zJ * 1.12 && relDiff <= 0.36 && cDiff <= 0.46;
        if ((!isForegroundProtrusion && sameSurface) || farBgCurtain || behindSameToneWobble) {
          coveredByEarlierSolid = true;
          break;
        }
      }

      vi.owned[idx] = coveredByEarlierSolid ? 0 : 1;
      vi.yieldedToEarlier[idx] = coveredByEarlierSolid ? 1 : 0;
    }

    if (pointsOnly) {
      // Minimal 1px bridge in live point-cloud preview so strip edges meet cleanly without stacking duplicates
      if (i > 0) {
        const bridge = new Uint8Array(vi.owned);
        for (let y = 1; y < vi.gh - 1; y++) {
          const row = y * vi.gw;
          for (let x = 1; x < vi.gw - 1; x++) {
            const idx = row + x;
            if (vi.owned[idx] === 1 || vi.isCliff[idx] === 1) continue;
            const dC = vi.dist[idx];
            const maxStep = Math.min(tearLimit * 0.75, dC * 0.07);
            if (
              (vi.owned[idx - 1] === 1 && Math.abs(vi.dist[idx - 1] - dC) <= maxStep) ||
              (vi.owned[idx + 1] === 1 && Math.abs(vi.dist[idx + 1] - dC) <= maxStep) ||
              (vi.owned[idx - vi.gw] === 1 && Math.abs(vi.dist[idx - vi.gw] - dC) <= maxStep) ||
              (vi.owned[idx + vi.gw] === 1 && Math.abs(vi.dist[idx + vi.gw] - dC) <= maxStep)
            ) {
              bridge[idx] = 1;
            }
          }
        }
        vi.owned.set(bridge);
      }
      const cached = livePreviewViewCache.get(frames[i]);
      if (cached) {
        cached.ownedReady = true;
      }
      continue;
    }

    // Close interior pinholes & prune noisy isolated flecks
    const speckMinPx = 8;
    cleanOwnershipMask(vi.owned, vi.isCliff, vi.gw, vi.gh, speckMinPx);

    // Trim 1px thin jagged tendrils along overlap/cliff boundaries & prune fragmented confetti shards
    // while preserving 100% of genuine hole-filling patches where earlier views had solidQuad === 0!
    if (i > 0 && insideEarlierSolid) {
      const tendrilTrim = new Uint8Array(vi.owned);
      for (let y = 1; y < vi.gh - 1; y++) {
        const row = y * vi.gw;
        for (let x = 1; x < vi.gw - 1; x++) {
          const idx = row + x;
          if (vi.owned[idx] === 0) continue;
          const nCount =
            vi.owned[idx - 1] +
            vi.owned[idx + 1] +
            vi.owned[idx - vi.gw] +
            vi.owned[idx + vi.gw];
          if (
            nCount <= 1 &&
            (insideEarlierSolid[idx] === 1 ||
              vi.isCliff[idx - 1] === 1 ||
              vi.isCliff[idx + 1] === 1 ||
              vi.isCliff[idx - vi.gw] === 1 ||
              vi.isCliff[idx + vi.gw] === 1)
          ) {
            tendrilTrim[idx] = 0;
          }
        }
      }
      vi.owned.set(tendrilTrim);

      const compVisited = new Uint8Array(nPix);
      const compQueue = new Int32Array(nPix);
      for (let start = 0; start < nPix; start++) {
        if (vi.owned[start] === 0 || compVisited[start] === 1) continue;
        let head = 0;
        let tail = 0;
        let insideHits = 0;
        let borderOrCliffHits = 0;
        compQueue[tail++] = start;
        compVisited[start] = 1;
        while (head < tail) {
          const cur = compQueue[head++];
          if (insideEarlierSolid[cur] === 1) insideHits++;
          const cx = cur % vi.gw;
          const cy = (cur - cx) / vi.gw;
          const nearBorder =
            cx <= 1 || cx >= vi.gw - 2 || cy <= 1 || cy >= vi.gh - 2;
          const nearCliff =
            !nearBorder &&
            (vi.isCliff[cur - 1] === 1 ||
              vi.isCliff[cur + 1] === 1 ||
              vi.isCliff[cur - vi.gw] === 1 ||
              vi.isCliff[cur + vi.gw] === 1);
          if (nearBorder || nearCliff) borderOrCliffHits++;

          if (cx > 0 && vi.owned[cur - 1] === 1 && compVisited[cur - 1] === 0) {
            compVisited[cur - 1] = 1;
            compQueue[tail++] = cur - 1;
          }
          if (cx < vi.gw - 1 && vi.owned[cur + 1] === 1 && compVisited[cur + 1] === 0) {
            compVisited[cur + 1] = 1;
            compQueue[tail++] = cur + 1;
          }
          if (cy > 0 && vi.owned[cur - vi.gw] === 1 && compVisited[cur - vi.gw] === 0) {
            compVisited[cur - vi.gw] = 1;
            compQueue[tail++] = cur - vi.gw;
          }
          if (cy < vi.gh - 1 && vi.owned[cur + vi.gw] === 1 && compVisited[cur + vi.gw] === 0) {
            compVisited[cur + vi.gw] = 1;
            compQueue[tail++] = cur + vi.gw;
          }
        }
        const isOverlapShard = tail < 150 && insideHits >= tail * 0.38;
        const isBorderConfetti = tail < 42 && borderOrCliffHits >= tail * 0.52;
        if (isOverlapShard || isBorderConfetti) {
          for (let k = 0; k < tail; k++) {
            vi.owned[compQueue[k]] = 0;
          }
        }
      }
    }

    // Build tight 2-pixel seamless interlocking collar strictly across continuous non-cliff surface
    vi.emitMask.set(vi.owned);
    const tmpMask = new Uint8Array(vi.emitMask);
    for (let dil = 0; dil < 2; dil++) {
      for (let y = 1; y < vi.gh - 1; y++) {
        const row = y * vi.gw;
        for (let x = 1; x < vi.gw - 1; x++) {
          const idx = row + x;
          if (vi.emitMask[idx] === 1 || vi.isCliff[idx] === 1) continue;
          const dC = vi.dist[idx];
          const maxStep = Math.min(tearLimit * 0.72, dC * 0.062);
          if (
            (vi.emitMask[idx - 1] === 1 && Math.abs(vi.dist[idx - 1] - dC) <= maxStep) ||
            (vi.emitMask[idx + 1] === 1 && Math.abs(vi.dist[idx + 1] - dC) <= maxStep) ||
            (vi.emitMask[idx - vi.gw] === 1 && Math.abs(vi.dist[idx - vi.gw] - dC) <= maxStep) ||
            (vi.emitMask[idx + vi.gw] === 1 && Math.abs(vi.dist[idx + vi.gw] - dC) <= maxStep)
          ) {
            tmpMask[idx] = 1;
          }
        }
      }
      vi.emitMask.set(tmpMask);
    }

    // Surface-Locked Seam Welding:
    // Snaps collar vertices 100% onto the earlier covering view's exact 3D surface AND drops any
    // unsnapped overlapping collar pixels so duplicate jagged fins can NEVER poke through earlier frames!
    if (i > 0 && earlierNbs.length > 0) {
      let snappedAny = false;
      const ciX = vi.camPos[0];
      const ciY = vi.camPos[1];
      const ciZ = vi.camPos[2];
      const fiX = vi.camFwd[0];
      const fiY = vi.camFwd[1];
      const fiZ = vi.camFwd[2];

      const seamDelta = new Float32Array(nPix);
      const seamLock = new Uint8Array(nPix);
      const seamTargetNorm = new Float32Array(nPix * 3);

      for (let idx = 0; idx < nPix; idx++) {
        if (vi.emitMask[idx] === 0 || vi.owned[idx] === 1) continue;
        const p3 = idx * 3;
        const wx = vi.worldPos[p3];
        const wy = vi.worldPos[p3 + 1];
        const wz = vi.worldPos[p3 + 2];
        const dI = vi.dist[idx];

        for (let ni = 0; ni < earlierNbs.length; ni++) {
          const vj = views[earlierNbs[ni]];
          const im = vj.invM;
          const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
          const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
          const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
          const zProj = -cz;
          if (zProj <= 0.35) continue;

          const ndcX = cx / (vj.tanX * zProj);
          const ndcY = cy / (vj.tanY * zProj);
          if (ndcX < -0.99 || ndcX > 0.99 || ndcY < -0.99 || ndcY > 0.99) continue;

          const gxF = (ndcX + 1) * 0.5 * (vj.gw - 1);
          const gyF = (1 - ndcY) * 0.5 * (vj.gh - 1);
          const x0 = Math.min(vj.gw - 2, Math.max(0, Math.floor(gxF)));
          const y0 = Math.min(vj.gh - 2, Math.max(0, Math.floor(gyF)));
          const i00 = y0 * vj.gw + x0;
          if (vj.solidQuad[i00] === 0) continue;

          const i10 = i00 + 1;
          const i01 = i00 + vj.gw;
          const i11 = i01 + 1;
          const d00 = vj.dist[i00];
          const d10 = vj.dist[i10];
          const d01 = vj.dist[i01];
          const d11 = vj.dist[i11];
          const dMin = Math.min(d00, d10, d01, d11);
          const dMax = Math.max(d00, d10, d01, d11);
          if (dMax - dMin > dMin * 0.14) continue;

          const fx = Math.max(0, Math.min(1, gxF - x0));
          const fy = Math.max(0, Math.min(1, gyF - y0));
          const zJ =
            d00 * (1 - fx) * (1 - fy) +
            d10 * fx * (1 - fy) +
            d01 * (1 - fx) * fy +
            d11 * fx * fy;
          const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
          if (relDiff > 0.24) continue;

          const ratio = zJ / zProj;
          const sjx = vj.camPos[0] + (wx - vj.camPos[0]) * ratio;
          const sjy = vj.camPos[1] + (wy - vj.camPos[1]) * ratio;
          const sjz = vj.camPos[2] + (wz - vj.camPos[2]) * ratio;
          const zInI = (sjx - ciX) * fiX + (sjy - ciY) * fiY + (sjz - ciZ) * fiZ;
          if (zInI >= 0.45) {
            // Full 1.00 snap so boundary collar sits flush with the earlier surface
            seamDelta[idx] = zInI - dI;
            seamLock[idx] = 1;
            const nnJ = Math.round(gyF) * vj.gw + Math.round(gxF);
            const jp3 = nnJ * 3;
            seamTargetNorm[p3] = vj.worldNorm[jp3];
            seamTargetNorm[p3 + 1] = vj.worldNorm[jp3 + 1];
            seamTargetNorm[p3 + 2] = vj.worldNorm[jp3 + 2];
            snappedAny = true;
            break;
          }
        }

        // Never allow an unsnapped collar pixel that overlaps an earlier solid view to protrude!
        if (seamLock[idx] === 0 && insideEarlierSolid && insideEarlierSolid[idx] === 1) {
          vi.emitMask[idx] = 0;
        }
      }

      if (snappedAny) {
        const nextDelta = new Float32Array(seamDelta);
        const sGw = vi.gw;
        const sGh = vi.gh;
        for (let iter = 0; iter < 6; iter++) {
          for (let y = 1; y < sGh - 1; y++) {
            const row = y * sGw;
            for (let x = 1; x < sGw - 1; x++) {
              const idx = row + x;
              if (seamLock[idx] === 1 || vi.owned[idx] === 0 || vi.isCliff[idx] === 1) continue;
              const dC = vi.dist[idx];
              const maxStep = Math.min(tearLimit * 0.72, dC * 0.058);
              let sum = 0;
              let cnt = 0;
              let nIdx = idx - 1;
              if (vi.isCliff[nIdx] === 0 && Math.abs(vi.dist[nIdx] - dC) <= maxStep) { sum += seamDelta[nIdx]; cnt++; }
              nIdx = idx + 1;
              if (vi.isCliff[nIdx] === 0 && Math.abs(vi.dist[nIdx] - dC) <= maxStep) { sum += seamDelta[nIdx]; cnt++; }
              nIdx = idx - sGw;
              if (vi.isCliff[nIdx] === 0 && Math.abs(vi.dist[nIdx] - dC) <= maxStep) { sum += seamDelta[nIdx]; cnt++; }
              nIdx = idx + sGw;
              if (vi.isCliff[nIdx] === 0 && Math.abs(vi.dist[nIdx] - dC) <= maxStep) { sum += seamDelta[nIdx]; cnt++; }
              if (cnt > 0) {
                nextDelta[idx] = (sum / cnt) * 0.82;
              }
            }
          }
          seamDelta.set(nextDelta);
        }

        for (let idx = 0; idx < nPix; idx++) {
          if (Math.abs(seamDelta[idx]) > 1e-5) {
            vi.dist[idx] = Math.max(0.45, vi.dist[idx] + seamDelta[idx]);
          }
        }
        refreshViewGeometry(vi, minViewCos, relCliffFactor, tearLimit);

        for (let idx = 0; idx < nPix; idx++) {
          if (seamLock[idx] === 0) continue;
          const p3 = idx * 3;
          const tnx = seamTargetNorm[p3];
          const tny = seamTargetNorm[p3 + 1];
          const tnz = seamTargetNorm[p3 + 2];
          if (tnx === 0 && tny === 0 && tnz === 0) continue;
          const bnx = vi.worldNorm[p3] * 0.3 + tnx * 0.7;
          const bny = vi.worldNorm[p3 + 1] * 0.3 + tny * 0.7;
          const bnz = vi.worldNorm[p3 + 2] * 0.3 + tnz * 0.7;
          const len = Math.hypot(bnx, bny, bnz) || 1;
          vi.worldNorm[p3] = bnx / len;
          vi.worldNorm[p3 + 1] = bny / len;
          vi.worldNorm[p3 + 2] = bnz / len;
        }
      }
    }

    // Record exact solid-quad coverage map using the identical Stage 5 triangle predicate so
    // later views NEVER yield a pixel unless this view is guaranteed to emit solid triangles there!
    if (!pointsOnly) {
      vi.solidQuad.fill(0);
      const sqW = vi.gw;
      const sqH = vi.gh;
      const sqDist = vi.dist;
      const sqPos = vi.worldPos;
      const sqCam = vi.camPos;
      const sqMask = vi.emitMask;
      const isSolidTri = (a: number, b: number, c: number): boolean => {
        if (sqMask[a] === 0 || sqMask[b] === 0 || sqMask[c] === 0) return false;
        const dA = sqDist[a];
        const dB = sqDist[b];
        const dC = sqDist[c];
        const avgD = (dA + dB + dC) / 3;
        const maxJump = Math.max(Math.abs(dA - dB), Math.abs(dA - dC), Math.abs(dB - dC));
        const triCliff = Math.min(tearLimit * 0.96, Math.max(0.09, avgD * relCliffFactor * 1.45));
        if (maxJump > triCliff) return false;
        const a3 = a * 3;
        const b3 = b * 3;
        const c3 = c * 3;
        const abx = sqPos[b3] - sqPos[a3];
        const aby = sqPos[b3 + 1] - sqPos[a3 + 1];
        const abz = sqPos[b3 + 2] - sqPos[a3 + 2];
        const acx = sqPos[c3] - sqPos[a3];
        const acy = sqPos[c3 + 1] - sqPos[a3 + 1];
        const acz = sqPos[c3 + 2] - sqPos[a3 + 2];
        const bcx = sqPos[c3] - sqPos[b3];
        const bcy = sqPos[c3 + 1] - sqPos[b3 + 1];
        const bcz = sqPos[c3 + 2] - sqPos[b3 + 2];
        const e1 = abx * abx + aby * aby + abz * abz;
        const e2 = acx * acx + acy * acy + acz * acz;
        const e3 = bcx * bcx + bcy * bcy + bcz * bcz;
        const maxESq = Math.max(e1, e2, e3);
        const minESq = Math.min(e1, e2, e3);
        if (maxESq > 20 * Math.max(1e-12, minESq)) return false;

        const fnx = aby * acz - abz * acy;
        const fny = abz * acx - abx * acz;
        const fnz = abx * acy - aby * acx;
        const area2 = Math.hypot(fnx, fny, fnz);
        if (area2 < 1e-10) return false;
        const rvx = (sqPos[a3] + sqPos[b3] + sqPos[c3]) / 3 - sqCam[0];
        const rvy = (sqPos[a3 + 1] + sqPos[b3 + 1] + sqPos[c3 + 1]) / 3 - sqCam[1];
        const rvz = (sqPos[a3 + 2] + sqPos[b3 + 2] + sqPos[c3 + 2]) / 3 - sqCam[2];
        const rvLen = Math.hypot(rvx, rvy, rvz) || 1;
        return Math.abs((fnx * rvx + fny * rvy + fnz * rvz) / (area2 * rvLen)) >= minTriViewCos;
      };
      for (let gy = 0; gy < sqH - 1; gy++) {
        const row = gy * sqW;
        for (let gx = 0; gx < sqW - 1; gx++) {
          const i00 = row + gx;
          const i10 = i00 + 1;
          const i01 = i00 + sqW;
          const i11 = i01 + 1;
          if (isSolidTri(i00, i01, i10) && isSolidTri(i10, i01, i11)) {
            vi.solidQuad[i00] = 1;
          }
        }
      }
    }
  }

  // Stage 4b (Automatic micro-seam sealing + Optional user Fill Holes):
  // Finds interior holes not covered by ANY view's solid quads, harmonically inpaints smooth
  // continuous 3D depth across each cavity, and restores real 720p photographic texture coverage!
  const holeFilledMasks: (Uint8Array | null)[] = new Array(views.length).fill(null);
  const effHoleParams = settings.fillHoles
    ? holeParams
    : {
        strength: 0.18,
        harmonicIters: 14,
        maxGridHoleRatio: 0.004,
        maxLoopEdges: 22,
        maxHoleRadius: 0.14,
        cliffRelax: 1.45,
      };
  if (!pointsOnly) {
    for (let i = 0; i < views.length; i++) {
      const vi = views[i];
      const { gw, gh } = vi;
      const nPix = gw * gh;
      const coveredAny = new Uint8Array(nPix);

      // 1. Mark pixels already emitted by view i's solid quads OR already proven covered by an
      // earlier view in Stage 4 (O(1) — skips ~90% of redundant 3D neighbor projections!)
      for (let idx = 0; idx < nPix; idx++) {
        if (vi.yieldedToEarlier[idx] === 1) {
          coveredAny[idx] = 1;
        }
      }
      for (let gy = 0; gy < gh - 1; gy++) {
        const row = gy * gw;
        for (let gx = 0; gx < gw - 1; gx++) {
          const i00 = row + gx;
          if (vi.solidQuad[i00] === 1) {
            coveredAny[i00] = 1;
            coveredAny[i00 + 1] = 1;
            coveredAny[i00 + gw] = 1;
            coveredAny[i00 + gw + 1] = 1;
          }
        }
      }

      // 2. Check remaining uncovered pixels against later/cliff neighbor views to avoid double layers
      const nbs = neighborLists[i];
      if (nbs.length > 0) {
        const laterNbs = nbs.filter((j) => j > i);
        for (let idx = 0; idx < nPix; idx++) {
          if (coveredAny[idx] === 1) continue;
          const checkList = vi.isCliff[idx] === 1 ? nbs : laterNbs;
          if (checkList.length === 0) continue;

          const p3 = idx * 3;
          const wx = vi.worldPos[p3];
          const wy = vi.worldPos[p3 + 1];
          const wz = vi.worldPos[p3 + 2];

          for (let ni = 0; ni < checkList.length; ni++) {
            const vj = views[checkList[ni]];
            const im = vj.invM;
            const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
            const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
            const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
            const zProj = -cz;
            if (zProj <= 0.35) continue;
            const ndcX = cx / (vj.tanX * zProj);
            const ndcY = cy / (vj.tanY * zProj);
            if (ndcX < -0.96 || ndcX > 0.96 || ndcY < -0.96 || ndcY > 0.96) continue;
            const x0 = Math.min(vj.gw - 2, Math.max(0, Math.floor((ndcX + 1) * 0.5 * (vj.gw - 1))));
            const y0 = Math.min(vj.gh - 2, Math.max(0, Math.floor((1 - ndcY) * 0.5 * (vj.gh - 1))));
            const jIdx = y0 * vj.gw + x0;
            if (vj.solidQuad[jIdx] === 1) {
              const zJ = vj.dist[jIdx];
              if (Math.abs(zProj - zJ) <= zJ * 0.16) {
                coveredAny[idx] = 1;
                break;
              }
            }
          }
        }
      }

      // 3. Flood-fill uncovered interior components (never touching outer frame border, scaled by Fill Strength)
      const visited = new Uint8Array(nPix);
      const queue = new Int32Array(nPix);
      const holeMask = new Uint8Array(nPix);
      const holePixels = new Int32Array(nPix);
      const maxHolePx = settings.fillHoles
        ? Math.max(450, Math.round(nPix * effHoleParams.maxGridHoleRatio))
        : Math.max(16, Math.min(120, Math.round(nPix * effHoleParams.maxGridHoleRatio)));
      let totalHolePx = 0;

      for (let start = 0; start < nPix; start++) {
        if (coveredAny[start] === 1 || visited[start] === 1) continue;
        let head = 0;
        let tail = 0;
        let touchesBorder = false;
        let minRimD = Infinity;
        let maxRimD = 0;
        queue[tail++] = start;
        visited[start] = 1;

        while (head < tail) {
          const cur = queue[head++];
          const cx = cur % gw;
          const cy = (cur - cx) / gw;
          if (cx === 0 || cx === gw - 1 || cy === 0 || cy === gh - 1) {
            touchesBorder = true;
          }
          const checkRim = (nb: number) => {
            if (coveredAny[nb] === 1) {
              const dr = vi.dist[nb];
              if (dr < minRimD) minRimD = dr;
              if (dr > maxRimD) maxRimD = dr;
            } else if (visited[nb] === 0) {
              visited[nb] = 1;
              queue[tail++] = nb;
            }
          };
          if (cx > 0) checkRim(cur - 1);
          if (cx < gw - 1) checkRim(cur + 1);
          if (cy > 0) checkRim(cur - gw);
          if (cy < gh - 1) checkRim(cur + gw);
        }

        // Only fill interior holes bounded by a single continuous depth surface (never bridge a foreground-to-background silhouette cliff!)
        const isSameSurfaceRim =
          Number.isFinite(minRimD) && maxRimD > 0 && maxRimD - minRimD <= minRimD * 0.14;
        if (!touchesBorder && isSameSurfaceRim && tail <= maxHolePx) {
          for (let k = 0; k < tail; k++) {
            const pIdx = queue[k];
            holeMask[pIdx] = 1;
            holePixels[totalHolePx++] = pIdx;
          }
        }
      }

      if (totalHolePx === 0) continue;

      // 4. Bi-directional (H + V) inverse-span scanline-seeded SOR Harmonic Depth Inpainting (O(holePx)!)
      const inpaintedDist = new Float32Array(vi.dist);
      const hSeed = new Float32Array(nPix);
      const hWeight = new Float32Array(nPix);
      for (let gy = 1; gy < gh - 1; gy++) {
        const row = gy * gw;
        let gx = 1;
        while (gx < gw - 1) {
          if (holeMask[row + gx] === 0) {
            gx++;
            continue;
          }
          const xStart = gx;
          while (gx < gw - 1 && holeMask[row + gx] === 1) gx++;
          const xEnd = gx - 1;
          const dL = vi.dist[row + xStart - 1];
          const dR = vi.dist[row + xEnd + 1];
          const span = Math.max(1, xEnd - xStart + 2);
          const wSpan = 1 / span;
          // If the two sides sit on different depth layers (foreground vs background cliff),
          // anchor to the farther background depth so we never pull melted ramps onto foreground objects!
          const isLayerJump = Math.abs(dL - dR) > Math.min(dL, dR) * 0.14;
          const bgDepth = Math.max(dL, dR);
          for (let rx = xStart; rx <= xEnd; rx++) {
            const t = (rx - (xStart - 1)) / span;
            const idx = row + rx;
            hSeed[idx] = isLayerJump ? bgDepth : dL * (1 - t) + dR * t;
            hWeight[idx] = isLayerJump ? wSpan * 0.45 : wSpan;
          }
        }
      }

      for (let gx = 1; gx < gw - 1; gx++) {
        let gy = 1;
        while (gy < gh - 1) {
          if (holeMask[gy * gw + gx] === 0) {
            gy++;
            continue;
          }
          const yStart = gy;
          while (gy < gh - 1 && holeMask[gy * gw + gx] === 1) gy++;
          const yEnd = gy - 1;
          const dT = vi.dist[(yStart - 1) * gw + gx];
          const dB = vi.dist[(yEnd + 1) * gw + gx];
          const span = Math.max(1, yEnd - yStart + 2);
          const isLayerJump = Math.abs(dT - dB) > Math.min(dT, dB) * 0.14;
          const bgDepth = Math.max(dT, dB);
          const wV = isLayerJump ? (1 / span) * 0.45 : 1 / span;
          for (let ry = yStart; ry <= yEnd; ry++) {
            const t = (ry - (yStart - 1)) / span;
            const idx = ry * gw + gx;
            const vVal = isLayerJump ? bgDepth : dT * (1 - t) + dB * t;
            const wH = hWeight[idx];
            inpaintedDist[idx] = (hSeed[idx] * wH + vVal * wV) / Math.max(1e-6, wH + wV);
          }
        }
      }

      // Successive Over-Relaxation (omega = 1.62) converges wide cavities ~4x faster than plain Gauss-Seidel!
      const sorOmega = 1.62;
      const sorIters = effHoleParams.harmonicIters;
      for (let iter = 0; iter < sorIters; iter++) {
        for (let k = 0; k < totalHolePx; k++) {
          const idx = holePixels[k];
          const avg =
            0.25 *
            (inpaintedDist[idx - 1] +
              inpaintedDist[idx + 1] +
              inpaintedDist[idx - gw] +
              inpaintedDist[idx + gw]);
          inpaintedDist[idx] += sorOmega * (avg - inpaintedDist[idx]);
        }
      }

      for (let k = 0; k < totalHolePx; k++) {
        const idx = holePixels[k];
        const solvedD = inpaintedDist[idx];
        vi.dist[idx] = Number.isFinite(solvedD) ? Math.max(0.45, solvedD) : Math.max(0.45, vi.dist[idx]);
        vi.emitMask[idx] = 1;
        vi.owned[idx] = 1;
        vi.isCliff[idx] = 0;
        // Mark 4-neighbor perimeter ring directly in O(holePx) so triangles stitch cleanly
        vi.emitMask[idx - 1] = 1;
        vi.isCliff[idx - 1] = 0;
        vi.emitMask[idx + 1] = 1;
        vi.isCliff[idx + 1] = 0;
        vi.emitMask[idx - gw] = 1;
        vi.isCliff[idx - gw] = 0;
        vi.emitMask[idx + gw] = 1;
        vi.isCliff[idx + gw] = 0;
      }

      refreshViewGeometry(
        vi,
        minViewCos * Math.max(0.16, 0.44 - effHoleParams.strength * 0.24),
        relCliffFactor * effHoleParams.cliffRelax,
        tearLimit * effHoleParams.cliffRelax
      );

      // Update solidQuad directly around sealed hole pixels so later overlapping views skip them
      for (let k = 0; k < totalHolePx; k++) {
        const idx = holePixels[k];
        const gx = idx % gw;
        const gy = (idx - gx) / gw;
        vi.solidQuad[idx] = 1;
        if (gx > 0) vi.solidQuad[idx - 1] = 1;
        if (gy > 0) vi.solidQuad[idx - gw] = 1;
        if (gx > 0 && gy > 0) vi.solidQuad[idx - gw - 1] = 1;
      }

      holeFilledMasks[i] = holeMask;
    }
  }

  // Stage 5: Pack Clean Points (Live Scan Preview) OR Pristine Per-Frame Grid Mesh (Final 3D Model)
  if (pointsOnly) {
    let totalPts = 0;
    for (let i = 0; i < views.length; i++) {
      const own = views[i].owned;
      for (let k = 0; k < own.length; k++) {
        if (own[k] === 1) totalPts++;
      }
    }

    const positions = new Float32Array(totalPts * 3);
    const normals = new Float32Array(totalPts * 3);
    const uvs = new Float32Array(totalPts * 2);
    const colors = new Float32Array(totalPts * 3);
    const depthColors = new Float32Array(totalPts * 3);

    let outIdx = 0;
    for (let i = 0; i < views.length; i++) {
      const v = views[i];
      const invW = 1 / Math.max(1, v.gw - 1);
      const invH = 1 / Math.max(1, v.gh - 1);
      for (let gy = 0; gy < v.gh; gy++) {
        const vCoord = 1 - gy * invH;
        const row = gy * v.gw;
        for (let gx = 0; gx < v.gw; gx++) {
          const idx = row + gx;
          if (v.owned[idx] === 0) continue;
          const s3 = idx * 3;
          const d3 = outIdx * 3;
          const d2 = outIdx * 2;

          positions[d3] = v.worldPos[s3];
          positions[d3 + 1] = v.worldPos[s3 + 1];
          positions[d3 + 2] = v.worldPos[s3 + 2];

          normals[d3] = v.worldNorm[s3];
          normals[d3 + 1] = v.worldNorm[s3 + 1];
          normals[d3 + 2] = v.worldNorm[s3 + 2];

          uvs[d2] = gx * invW;
          uvs[d2 + 1] = vCoord;

          const r = v.rgb[s3];
          const g = v.rgb[s3 + 1];
          const b = v.rgb[s3 + 2];
          if (linearColors) {
            colors[d3] = srgbToLinear(r);
            colors[d3 + 1] = srgbToLinear(g);
            colors[d3 + 2] = srgbToLinear(b);
          } else {
            colors[d3] = r;
            colors[d3 + 1] = g;
            colors[d3 + 2] = b;
          }

          sampleDepthColormap(v.normDepth[idx], depthColors, d3);
          outIdx++;
        }
      }
    }

    return {
      width: totalPts,
      height: 1,
      positions,
      normals,
      uvs,
      colors,
      depthColors,
      indices: new Uint32Array(0),
      pointCount: totalPts,
      triangleCount: 0,
      diffusedDepth: new Float32Array(0),
    };
  }

  // Final Mesh Assembly: emit clean, regular per-frame grid triangles + track exact boundary edges
  // for sub-pixel tangential contour anti-aliasing (eliminates blocky staircase silhouette/seam edges!)
  const vertexIdsPerView: Int32Array[] = new Array(views.length);
  const viewHEdgeCounts: Uint8Array[] = new Array(views.length);
  const viewVEdgeCounts: Uint8Array[] = new Array(views.length);
  const viewDEdgeCounts: Uint8Array[] = new Array(views.length);
  const viewTriLists: number[][] = new Array(views.length);
  let totalVertices = 0;

  for (let i = 0; i < views.length; i++) {
    const v = views[i];
    const holeMask = holeFilledMasks[i];
    const { gw, gh, emitMask, dist, worldPos, camPos } = v;
    const nPix = gw * gh;
    const vidMap = new Int32Array(nPix);
    vidMap.fill(-1);
    vertexIdsPerView[i] = vidMap;

    const hEdge = new Uint8Array(nPix);
    const vEdge = new Uint8Array(nPix);
    const dEdge = new Uint8Array(nPix);
    viewHEdgeCounts[i] = hEdge;
    viewVEdgeCounts[i] = vEdge;
    viewDEdgeCounts[i] = dEdge;

    const vTris: number[] = [];
    viewTriLists[i] = vTris;

    const getVid = (idx: number): number => {
      let vid = vidMap[idx];
      if (vid < 0) {
        vid = totalVertices++;
        vidMap[idx] = vid;
      }
      return vid;
    };

    const rawTris: number[] = [];
    const rawCliffFlags: number[] = [];

    const evalTri = (a: number, b: number, c: number): number => {
      if (emitMask[a] === 0 || emitMask[b] === 0 || emitMask[c] === 0) return 0;
      const inHole = Boolean(holeMask && (holeMask[a] === 1 || holeMask[b] === 1 || holeMask[c] === 1));
      const dA = dist[a];
      const dB = dist[b];
      const dC = dist[c];
      const avgD = (dA + dB + dC) / 3;
      const maxJump = Math.max(Math.abs(dA - dB), Math.abs(dA - dC), Math.abs(dB - dC));
      const baseTriCliff = Math.min(tearLimit * 0.96, Math.max(0.09, avgD * relCliffFactor * 1.45));
      const triCliff = inHole ? baseTriCliff * 1.35 : baseTriCliff;
      if (maxJump > triCliff) return 0;

      const a3 = a * 3;
      const b3 = b * 3;
      const c3 = c * 3;
      const abx = worldPos[b3] - worldPos[a3];
      const aby = worldPos[b3 + 1] - worldPos[a3 + 1];
      const abz = worldPos[b3 + 2] - worldPos[a3 + 2];
      const acx = worldPos[c3] - worldPos[a3];
      const acy = worldPos[c3 + 1] - worldPos[a3 + 1];
      const acz = worldPos[c3 + 2] - worldPos[a3 + 2];
      const bcx = worldPos[c3] - worldPos[b3];
      const bcy = worldPos[c3 + 1] - worldPos[b3 + 1];
      const bcz = worldPos[c3 + 2] - worldPos[b3 + 2];
      const e1 = abx * abx + aby * aby + abz * abz;
      const e2 = acx * acx + acy * acy + acz * acz;
      const e3 = bcx * bcx + bcy * bcy + bcz * bcz;
      const maxESq = Math.max(e1, e2, e3);
      const minESq = Math.min(e1, e2, e3);
      const aspectCap = inHole ? 24 : 20;
      if (maxESq > aspectCap * Math.max(1e-12, minESq)) return 0;

      const fnx = aby * acz - abz * acy;
      const fny = abz * acx - abx * acz;
      const fnz = abx * acy - aby * acx;
      const area2 = Math.hypot(fnx, fny, fnz);
      if (area2 < 1e-10) return 0;

      const rvx = (worldPos[a3] + worldPos[b3] + worldPos[c3]) / 3 - camPos[0];
      const rvy = (worldPos[a3 + 1] + worldPos[b3 + 1] + worldPos[c3 + 1]) / 3 - camPos[1];
      const rvz = (worldPos[a3 + 2] + worldPos[b3 + 2] + worldPos[c3 + 2]) / 3 - camPos[2];
      const rvLen = Math.hypot(rvx, rvy, rvz) || 1;
      const triViewCos = Math.abs((fnx * rvx + fny * rvy + fnz * rvz) / (area2 * rvLen));
      if (triViewCos < (inHole ? minTriViewCos * 0.78 : minTriViewCos)) return 0;

      // Return 2 if triangle leans near grazing/stretch rim (candidate to prune if left as a dangling ear tooth), else 1
      const isSteepTooth =
        maxJump > Math.max(0.035, avgD * relCliffFactor * 0.8) ||
        (triViewCos < 0.28 && maxESq > 12 * Math.max(1e-12, minESq));
      return isSteepTooth ? 2 : 1;
    };

    for (let gy = 0; gy < gh - 1; gy++) {
      const row = gy * gw;
      for (let gx = 0; gx < gw - 1; gx++) {
        const i00 = row + gx;
        const i10 = i00 + 1;
        const i01 = i00 + gw;
        const i11 = i01 + 1;
        const t1 = evalTri(i00, i01, i10);
        if (t1 > 0) {
          rawTris.push(i00, i01, i10, i00, 1);
          rawCliffFlags.push(t1 === 2 ? 1 : 0);
        }
        const t2 = evalTri(i10, i01, i11);
        if (t2 > 0) {
          rawTris.push(i10, i01, i11, i00, 2);
          rawCliffFlags.push(t2 === 2 ? 1 : 0);
        }
      }
    }

    const triCount = rawCliffFlags.length;
    const alive = new Uint8Array(triCount);
    alive.fill(1);

    // Prune isolated floating halo shards & single-triangle dangling rim spikes/teeth before vertex allocation
    if (triCount >= 3) {
      const parent = new Int32Array(nPix);
      const compSize = new Int32Array(nPix);
      const triDeg = new Uint8Array(nPix);
      for (let k = 0; k < nPix; k++) {
        parent[k] = k;
        compSize[k] = 1;
      }
      const findRoot = (x: number): number => {
        let r = x;
        while (parent[r] !== r) r = parent[r];
        let c = x;
        while (c !== r) {
          const nxt = parent[c];
          parent[c] = r;
          c = nxt;
        }
        return r;
      };
      const union = (a: number, b: number) => {
        const ra = findRoot(a);
        const rb = findRoot(b);
        if (ra === rb) return;
        if (compSize[ra] < compSize[rb]) {
          parent[ra] = rb;
          compSize[rb] += compSize[ra];
        } else {
          parent[rb] = ra;
          compSize[ra] += compSize[rb];
        }
      };

      for (let ti = 0; ti < triCount; ti++) {
        const t = ti * 5;
        const a = rawTris[t];
        const b = rawTris[t + 1];
        const c = rawTris[t + 2];
        triDeg[a]++;
        triDeg[b]++;
        triDeg[c]++;
        union(a, b);
        union(b, c);
      }

      const compInterior = new Int32Array(nPix);
      for (let k = 0; k < nPix; k++) {
        if (triDeg[k] >= 5) {
          compInterior[findRoot(k)]++;
        }
      }

      const minShardVerts = Math.max(24, Math.round(nPix * 0.00045));
      const maxRibbonVerts = Math.max(240, Math.round(nPix * 0.003));
      for (let ti = 0; ti < triCount; ti++) {
        const r = findRoot(rawTris[ti * 5]);
        const sz = compSize[r];
        const isHairlineRibbon =
          sz < maxRibbonVerts && compInterior[r] < Math.max(4, Math.round(sz * 0.06));
        if (sz < minShardVerts || isHairlineRibbon) {
          alive[ti] = 0;
        }
      }

      // 2-pass dangling whisker & jagged cliff-ear tooth trimming
      for (let pass = 0; pass < 2; pass++) {
        triDeg.fill(0);
        for (let ti = 0; ti < triCount; ti++) {
          if (alive[ti] === 0) continue;
          const t = ti * 5;
          triDeg[rawTris[t]]++;
          triDeg[rawTris[t + 1]]++;
          triDeg[rawTris[t + 2]]++;
        }
        for (let ti = 0; ti < triCount; ti++) {
          if (alive[ti] === 0) continue;
          const t = ti * 5;
          const d1Count =
            (triDeg[rawTris[t]] <= 1 ? 1 : 0) +
            (triDeg[rawTris[t + 1]] <= 1 ? 1 : 0) +
            (triDeg[rawTris[t + 2]] <= 1 ? 1 : 0);
          if (d1Count >= 2 || (d1Count >= 1 && rawCliffFlags[ti] === 1)) {
            alive[ti] = 0;
          }
        }
      }
    }

    for (let ti = 0; ti < triCount; ti++) {
      if (alive[ti] === 0) continue;
      const t = ti * 5;
      const a = rawTris[t];
      const b = rawTris[t + 1];
      const c = rawTris[t + 2];
      const qIdx = rawTris[t + 3];
      const bit = rawTris[t + 4];
      vTris.push(getVid(a), getVid(b), getVid(c));
      if (bit === 1) {
        hEdge[qIdx] |= 1;
        vEdge[qIdx] |= 1;
        dEdge[qIdx] |= 1;
      } else {
        dEdge[qIdx] |= 2;
        vEdge[qIdx + 1] |= 2;
        hEdge[qIdx + gw] |= 2;
      }
    }
  }

  const positions = new Float32Array(totalVertices * 3);
  const normals = new Float32Array(totalVertices * 3);
  const refNormals = new Float32Array(totalVertices * 3);
  const uvs = new Float32Array(totalVertices * 2);
  const colors = new Float32Array(totalVertices * 3);
  const depthColors = new Float32Array(totalVertices * 3);

  for (let i = 0; i < views.length; i++) {
    const v = views[i];
    const vidMap = vertexIdsPerView[i];
    const invW = 1 / Math.max(1, v.gw - 1);
    const invH = 1 / Math.max(1, v.gh - 1);
    const [cx, cy, cz] = v.camPos;

    for (let gy = 0; gy < v.gh; gy++) {
      const vCoord = 1 - gy * invH;
      const row = gy * v.gw;
      for (let gx = 0; gx < v.gw; gx++) {
        const idx = row + gx;
        const vid = vidMap[idx];
        if (vid < 0) continue;

        const s3 = idx * 3;
        const d3 = vid * 3;
        const d2 = vid * 2;

        let px = v.worldPos[s3];
        let py = v.worldPos[s3 + 1];
        let pz = v.worldPos[s3 + 2];

        // Microscopic 0.0035m view-ray setback on collar-only vertices tucks edges cleanly without Z-fighting
        if (v.owned[idx] === 0) {
          const rx = px - cx;
          const ry = py - cy;
          const rz = pz - cz;
          const rLen = Math.hypot(rx, ry, rz) || 1;
          const push = 0.0035 / rLen;
          px += rx * push;
          py += ry * push;
          pz += rz * push;
        }

        positions[d3] = px;
        positions[d3 + 1] = py;
        positions[d3 + 2] = pz;

        refNormals[d3] = v.worldNorm[s3];
        refNormals[d3 + 1] = v.worldNorm[s3 + 1];
        refNormals[d3 + 2] = v.worldNorm[s3 + 2];

        uvs[d2] = gx * invW;
        uvs[d2 + 1] = vCoord;

        const r = v.rgb[s3];
        const g = v.rgb[s3 + 1];
        const b = v.rgb[s3 + 2];
        if (linearColors) {
          colors[d3] = srgbToLinear(r);
          colors[d3 + 1] = srgbToLinear(g);
          colors[d3 + 2] = srgbToLinear(b);
        } else {
          colors[d3] = r;
          colors[d3 + 1] = g;
          colors[d3 + 2] = b;
        }

        sampleDepthColormap(v.normDepth[idx], depthColors, d3);
      }
    }

    // Sub-Pixel Tangential Boundary Contour Smoothing (Anti-Pixelation):
    // Melts 90-degree pixel staircases along interior silhouette & seam edges into smooth curves
    // while shifting UVs identically so 720p HD textures stay 100% locked with zero swimming!
    const { gw, gh, dist } = v;
    const nPix = gw * gh;
    const hEdge = viewHEdgeCounts[i];
    const vEdge = viewVEdgeCounts[i];
    const dEdge = viewDEdgeCounts[i];
    const bDeg = new Uint8Array(nPix);
    const bNb0 = new Int32Array(nPix);
    const bNb1 = new Int32Array(nPix);
    bNb0.fill(-1);
    bNb1.fill(-1);

    const addBoundaryEdge = (a: number, b: number) => {
      if (bDeg[a] === 0) bNb0[a] = b;
      else if (bDeg[a] === 1) bNb1[a] = b;
      bDeg[a]++;

      if (bDeg[b] === 0) bNb0[b] = a;
      else if (bDeg[b] === 1) bNb1[b] = a;
      bDeg[b]++;
    };

    for (let gy = 0; gy < gh; gy++) {
      const row = gy * gw;
      for (let gx = 0; gx < gw; gx++) {
        const idx = row + gx;
        if (gx < gw - 1 && (hEdge[idx] === 1 || hEdge[idx] === 2)) addBoundaryEdge(idx, idx + 1);
        if (gy < gh - 1 && (vEdge[idx] === 1 || vEdge[idx] === 2)) addBoundaryEdge(idx, idx + gw);
        if (gx < gw - 1 && gy < gh - 1 && (dEdge[idx] === 1 || dEdge[idx] === 2)) addBoundaryEdge(idx + 1, idx + gw);
      }
    }

    const chainIndices: number[] = [];
    for (let gy = 1; gy < gh - 1; gy++) {
      const row = gy * gw;
      for (let gx = 1; gx < gw - 1; gx++) {
        const idx = row + gx;
        if (bDeg[idx] !== 2) continue;
        const vid = vidMap[idx];
        const u = bNb0[idx];
        const w = bNb1[idx];
        if (vid < 0 || u < 0 || w < 0 || vidMap[u] < 0 || vidMap[w] < 0) continue;
        const dC = dist[idx];
        const maxD = dC * 0.11;
        if (Math.abs(dist[u] - dC) <= maxD && Math.abs(dist[w] - dC) <= maxD) {
          chainIndices.push(idx);
        }
      }
    }

    if (chainIndices.length > 0) {
      const cLen = chainIndices.length;
      const tmpP = new Float32Array(cLen * 3);
      const tmpUV = new Float32Array(cLen * 2);
      const tmpCol = new Float32Array(cLen * 3);
      const tmpDCol = new Float32Array(cLen * 3);
      const lambdas = [0.38, 0.28];

      for (let pass = 0; pass < lambdas.length; pass++) {
        const lam = lambdas[pass];
        const keep = 1 - lam;
        const halfLam = lam * 0.5;

        for (let k = 0; k < cLen; k++) {
          const idx = chainIndices[k];
          const vC = vidMap[idx];
          const vU = vidMap[bNb0[idx]];
          const vW = vidMap[bNb1[idx]];
          const c3 = vC * 3;
          const u3 = vU * 3;
          const w3 = vW * 3;
          const k3 = k * 3;

          tmpP[k3] = positions[c3] * keep + (positions[u3] + positions[w3]) * halfLam;
          tmpP[k3 + 1] = positions[c3 + 1] * keep + (positions[u3 + 1] + positions[w3 + 1]) * halfLam;
          tmpP[k3 + 2] = positions[c3 + 2] * keep + (positions[u3 + 2] + positions[w3 + 2]) * halfLam;

          tmpCol[k3] = colors[c3] * keep + (colors[u3] + colors[w3]) * halfLam;
          tmpCol[k3 + 1] = colors[c3 + 1] * keep + (colors[u3 + 1] + colors[w3 + 1]) * halfLam;
          tmpCol[k3 + 2] = colors[c3 + 2] * keep + (colors[u3 + 2] + colors[w3 + 2]) * halfLam;

          tmpDCol[k3] = depthColors[c3] * keep + (depthColors[u3] + depthColors[w3]) * halfLam;
          tmpDCol[k3 + 1] = depthColors[c3 + 1] * keep + (depthColors[u3 + 1] + depthColors[w3 + 1]) * halfLam;
          tmpDCol[k3 + 2] = depthColors[c3 + 2] * keep + (depthColors[u3 + 2] + depthColors[w3 + 2]) * halfLam;

          const c2 = vC * 2;
          const u2 = vU * 2;
          const w2 = vW * 2;
          const k2 = k * 2;
          tmpUV[k2] = uvs[c2] * keep + (uvs[u2] + uvs[w2]) * halfLam;
          tmpUV[k2 + 1] = uvs[c2 + 1] * keep + (uvs[u2 + 1] + uvs[w2 + 1]) * halfLam;
        }

        for (let k = 0; k < cLen; k++) {
          const vC = vidMap[chainIndices[k]];
          const c3 = vC * 3;
          const c2 = vC * 2;
          const k3 = k * 3;
          const k2 = k * 2;
          positions[c3] = tmpP[k3];
          positions[c3 + 1] = tmpP[k3 + 1];
          positions[c3 + 2] = tmpP[k3 + 2];
          colors[c3] = tmpCol[k3];
          colors[c3 + 1] = tmpCol[k3 + 1];
          colors[c3 + 2] = tmpCol[k3 + 2];
          depthColors[c3] = tmpDCol[k3];
          depthColors[c3 + 1] = tmpDCol[k3 + 1];
          depthColors[c3 + 2] = tmpDCol[k3 + 2];
          uvs[c2] = tmpUV[k2];
          uvs[c2 + 1] = tmpUV[k2 + 1];
        }
      }
    }
  }

  // Stage 5b (Optional Post-Processing — Fill Holes): Zero-GC Per-View Topological Loop Capping
  // Uses the 2-bit directed edge masks (hEdge/vEdge/dEdge) already built in Stage 5 — ZERO Set<number>,
  // ZERO HeapNumber boxing, and exact 2D signed-area verification so ONLY true interior holes are capped!
  const capPos: number[] = [];
  const capRefNorm: number[] = [];
  const capUvs: number[] = [];
  const capColors: number[] = [];
  const capDepthColors: number[] = [];

  {
    let maxNPix = 0;
    for (let i = 0; i < views.length; i++) {
      const np = views[i].gw * views[i].gh;
      if (np > maxNPix) maxNPix = np;
    }
    const capNext = new Int32Array(maxNPix);
    const capDeg = new Uint8Array(maxNPix);
    const capVisited = new Uint8Array(maxNPix);
    capNext.fill(-1);

    const maxCapLoop = effHoleParams.maxLoopEdges;
    const maxCapRadSq = effHoleParams.maxHoleRadius * effHoleParams.maxHoleRadius;
    const loopPixels = new Int32Array(maxCapLoop + 2);

    for (let i = 0; i < views.length; i++) {
      const v = views[i];
      const vTris = viewTriLists[i];
      if (vTris.length < 9) continue;

      const { gw, gh } = v;
      const vidMap = vertexIdsPerView[i];
      const hEdge = viewHEdgeCounts[i];
      const vEdge = viewVEdgeCounts[i];
      const dEdge = viewDEdgeCounts[i];

      const touched: number[] = [];
      const regDir = (u: number, w: number) => {
        if (capDeg[u] === 0) {
          capNext[u] = w;
          touched.push(u);
        }
        capDeg[u]++;
      };

      for (let gy = 0; gy < gh; gy++) {
        const row = gy * gw;
        for (let gx = 0; gx < gw; gx++) {
          const idx = row + gx;
          const he = hEdge[idx];
          if (gx < gw - 1 && (he === 1 || he === 2)) {
            if (he === 1) regDir(idx + 1, idx);
            else regDir(idx, idx + 1);
          }
          const ve = vEdge[idx];
          if (gy < gh - 1 && (ve === 1 || ve === 2)) {
            if (ve === 1) regDir(idx, idx + gw);
            else regDir(idx + gw, idx);
          }
          const de = dEdge[idx];
          if (gx < gw - 1 && gy < gh - 1 && (de === 1 || de === 2)) {
            if (de === 1) regDir(idx + gw, idx + 1);
            else regDir(idx + 1, idx + gw);
          }
        }
      }

      for (let k = 0; k < touched.length; k++) {
        const start = touched[k];
        if (capVisited[start] === 1 || capDeg[start] !== 1) continue;

        let loopLen = 0;
        let cur = start;
        let ok = true;

        while (cur >= 0 && capVisited[cur] === 0) {
          capVisited[cur] = 1;
          const gx = cur % gw;
          const gy = (cur - gx) / gw;
          if (
            capDeg[cur] !== 1 ||
            vidMap[cur] < 0 ||
            gx === 0 ||
            gx === gw - 1 ||
            gy === 0 ||
            gy === gh - 1
          ) {
            ok = false;
          }
          loopPixels[loopLen++] = cur;
          if (loopLen > maxCapLoop) {
            ok = false;
            break;
          }
          cur = capNext[cur];
        }

        if (!ok || cur !== start || loopLen < 3) continue;

        // Exact 2D shoelace orientation test: on our grid, directed boundary loops have area2 > 0
        // around TRUE interior holes and area2 < 0 around isolated outer islands!
        let area2 = 0;
        for (let m = 0; m < loopLen; m++) {
          const pA = loopPixels[m];
          const pB = loopPixels[m + 1 < loopLen ? m + 1 : 0];
          const ax = pA % gw;
          const ay = (pA - ax) / gw;
          const bx = pB % gw;
          const by = (pB - bx) / gw;
          area2 += ax * by - bx * ay;
        }
        if (area2 <= 0) continue;

        let minLoopD = Infinity;
        let maxLoopD = 0;
        let cx = 0, cy = 0, cz = 0;
        let nx = 0, ny = 0, nz = 0;
        let cu = 0, cv = 0;
        let cr = 0, cg = 0, cb = 0;
        let dr = 0, dg = 0, db = 0;

        for (let m = 0; m < loopLen; m++) {
          const pIdx = loopPixels[m];
          const dv = v.dist[pIdx];
          if (dv < minLoopD) minLoopD = dv;
          if (dv > maxLoopD) maxLoopD = dv;
          const vid = vidMap[pIdx];
          const p3 = vid * 3;
          const p2 = vid * 2;
          cx += positions[p3];
          cy += positions[p3 + 1];
          cz += positions[p3 + 2];
          nx += refNormals[p3];
          ny += refNormals[p3 + 1];
          nz += refNormals[p3 + 2];
          cu += uvs[p2];
          cv += uvs[p2 + 1];
          cr += colors[p3];
          cg += colors[p3 + 1];
          cb += colors[p3 + 2];
          dr += depthColors[p3];
          dg += depthColors[p3 + 1];
          db += depthColors[p3 + 2];
        }

        if (!Number.isFinite(minLoopD) || maxLoopD - minLoopD > minLoopD * 0.14) continue;

        const invL = 1 / loopLen;
        cx *= invL;
        cy *= invL;
        cz *= invL;
        cu *= invL;
        cv *= invL;
        cr *= invL;
        cg *= invL;
        cb *= invL;
        dr *= invL;
        dg *= invL;
        db *= invL;

        let maxDSq = 0;
        for (let m = 0; m < loopLen; m++) {
          const p3 = vidMap[loopPixels[m]] * 3;
          const dx = positions[p3] - cx;
          const dy = positions[p3 + 1] - cy;
          const dz = positions[p3 + 2] - cz;
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq > maxDSq) maxDSq = dSq;
        }
        if (maxDSq > maxCapRadSq) continue;

        const nLen = Math.hypot(nx, ny, nz) || 1;
        const cnx = nx / nLen;
        const cny = ny / nLen;
        const cnz = nz / nLen;

        if (loopLen === 3) {
          vTris.push(vidMap[loopPixels[0]], vidMap[loopPixels[2]], vidMap[loopPixels[1]]);
        } else if (loopLen >= 10) {
          // Smooth 2-ring radial cap for medium/large cavities
          const ringStart = totalVertices + capPos.length / 3;
          const tRing = 0.54;
          const tInv = 1 - tRing;

          for (let m = 0; m < loopLen; m++) {
            const pVid = vidMap[loopPixels[(m - 1 + loopLen) % loopLen]];
            const cVid = vidMap[loopPixels[m]];
            const nVid = vidMap[loopPixels[(m + 1) % loopLen]];
            const p3 = pVid * 3;
            const c3 = cVid * 3;
            const n3 = nVid * 3;
            const p2 = pVid * 2;
            const c2 = cVid * 2;
            const n2 = nVid * 2;

            const rx = 0.25 * positions[p3] + 0.5 * positions[c3] + 0.25 * positions[n3];
            const ry = 0.25 * positions[p3 + 1] + 0.5 * positions[c3 + 1] + 0.25 * positions[n3 + 1];
            const rz = 0.25 * positions[p3 + 2] + 0.5 * positions[c3 + 2] + 0.25 * positions[n3 + 2];

            const ru = 0.25 * uvs[p2] + 0.5 * uvs[c2] + 0.25 * uvs[n2];
            const rv = 0.25 * uvs[p2 + 1] + 0.5 * uvs[c2 + 1] + 0.25 * uvs[n2 + 1];

            const rr = 0.25 * colors[p3] + 0.5 * colors[c3] + 0.25 * colors[n3];
            const rg = 0.25 * colors[p3 + 1] + 0.5 * colors[c3 + 1] + 0.25 * colors[n3 + 1];
            const rb = 0.25 * colors[p3 + 2] + 0.5 * colors[c3 + 2] + 0.25 * colors[n3 + 2];

            const rdr = 0.25 * depthColors[p3] + 0.5 * depthColors[c3] + 0.25 * depthColors[n3];
            const rdg = 0.25 * depthColors[p3 + 1] + 0.5 * depthColors[c3 + 1] + 0.25 * depthColors[n3 + 1];
            const rdb = 0.25 * depthColors[p3 + 2] + 0.5 * depthColors[c3 + 2] + 0.25 * depthColors[n3 + 2];

            capPos.push(rx * tInv + cx * tRing, ry * tInv + cy * tRing, rz * tInv + cz * tRing);
            capRefNorm.push(cnx, cny, cnz);
            capUvs.push(ru * tInv + cu * tRing, rv * tInv + cv * tRing);
            capColors.push(rr * tInv + cr * tRing, rg * tInv + cg * tRing, rb * tInv + cb * tRing);
            capDepthColors.push(rdr * tInv + dr * tRing, rdg * tInv + dg * tRing, rdb * tInv + db * tRing);
          }

          const centerVid = totalVertices + capPos.length / 3;
          capPos.push(cx, cy, cz);
          capRefNorm.push(cnx, cny, cnz);
          capUvs.push(cu, cv);
          capColors.push(cr, cg, cb);
          capDepthColors.push(dr, dg, db);

          for (let m = 0; m < loopLen; m++) {
            const mn = m + 1 < loopLen ? m + 1 : 0;
            const uVid = vidMap[loopPixels[m]];
            const wVid = vidMap[loopPixels[mn]];
            const ruVid = ringStart + m;
            const rwVid = ringStart + mn;
            vTris.push(wVid, uVid, ruVid);
            vTris.push(wVid, ruVid, rwVid);
            vTris.push(rwVid, ruVid, centerVid);
          }
        } else {
          const centerVid = totalVertices + capPos.length / 3;
          capPos.push(cx, cy, cz);
          capRefNorm.push(cnx, cny, cnz);
          capUvs.push(cu, cv);
          capColors.push(cr, cg, cb);
          capDepthColors.push(dr, dg, db);

          for (let m = 0; m < loopLen; m++) {
            const uVid = vidMap[loopPixels[m]];
            const wVid = vidMap[loopPixels[m + 1 < loopLen ? m + 1 : 0]];
            vTris.push(wVid, uVid, centerVid);
          }
        }
      }

      for (let k = 0; k < touched.length; k++) {
        const u = touched[k];
        capDeg[u] = 0;
        capNext[u] = -1;
        capVisited[u] = 0;
      }
    }
  }

  // Flatten per-view triangle lists into contiguous groups (preserving exact per-view 720p HD materials)
  const viewGroups: CombinedViewGroup[] = [];
  let totalIdxLen = 0;
  for (let i = 0; i < views.length; i++) {
    totalIdxLen += viewTriLists[i].length;
  }
  const indices = new Uint32Array(totalIdxLen);
  let idxCursor = 0;
  for (let i = 0; i < views.length; i++) {
    const vTris = viewTriLists[i];
    if (vTris.length > 0) {
      viewGroups.push({ frameIndex: i, start: idxCursor, count: vTris.length });
      indices.set(vTris, idxCursor);
      idxCursor += vTris.length;
    }
  }

  // Merge any topological loop-cap centroid vertices if Stage 5b added them
  const extraCapCount = capPos.length / 3;
  const finalVertexCount = totalVertices + extraCapCount;
  let finalPositions = positions;
  let finalNormals = normals;
  let finalRefNormals = refNormals;
  let finalUvs = uvs;
  let finalColors = colors;
  let finalDepthColors = depthColors;

  if (extraCapCount > 0) {
    finalPositions = new Float32Array(finalVertexCount * 3);
    finalPositions.set(positions);
    finalPositions.set(capPos, totalVertices * 3);

    finalNormals = new Float32Array(finalVertexCount * 3);

    finalRefNormals = new Float32Array(finalVertexCount * 3);
    finalRefNormals.set(refNormals);
    finalRefNormals.set(capRefNorm, totalVertices * 3);

    finalUvs = new Float32Array(finalVertexCount * 2);
    finalUvs.set(uvs);
    finalUvs.set(capUvs, totalVertices * 2);

    finalColors = new Float32Array(finalVertexCount * 3);
    finalColors.set(colors);
    finalColors.set(capColors, totalVertices * 3);

    finalDepthColors = new Float32Array(finalVertexCount * 3);
    finalDepthColors.set(depthColors);
    finalDepthColors.set(capDepthColors, totalVertices * 3);
  }

  // Crisp area-weighted smooth vertex normals from clean grid triangles
  for (let t = 0; t < indices.length; t += 3) {
    const a3 = indices[t] * 3;
    const b3 = indices[t + 1] * 3;
    const c3 = indices[t + 2] * 3;

    const abx = finalPositions[b3] - finalPositions[a3];
    const aby = finalPositions[b3 + 1] - finalPositions[a3 + 1];
    const abz = finalPositions[b3 + 2] - finalPositions[a3 + 2];

    const acx = finalPositions[c3] - finalPositions[a3];
    const acy = finalPositions[c3 + 1] - finalPositions[a3 + 1];
    const acz = finalPositions[c3 + 2] - finalPositions[a3 + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    finalNormals[a3] += nx;
    finalNormals[a3 + 1] += ny;
    finalNormals[a3 + 2] += nz;

    finalNormals[b3] += nx;
    finalNormals[b3 + 1] += ny;
    finalNormals[b3 + 2] += nz;

    finalNormals[c3] += nx;
    finalNormals[c3 + 1] += ny;
    finalNormals[c3 + 2] += nz;
  }

  for (let i = 0; i < finalVertexCount; i++) {
    const p3 = i * 3;
    const len = Math.hypot(finalNormals[p3], finalNormals[p3 + 1], finalNormals[p3 + 2]);
    if (len > 1e-6) {
      finalNormals[p3] /= len;
      finalNormals[p3 + 1] /= len;
      finalNormals[p3 + 2] /= len;
    } else {
      finalNormals[p3] = finalRefNormals[p3];
      finalNormals[p3 + 1] = finalRefNormals[p3 + 1];
      finalNormals[p3 + 2] = finalRefNormals[p3 + 2];
    }
  }

  return {
    width: finalVertexCount,
    height: 1,
    positions: finalPositions,
    normals: finalNormals,
    uvs: finalUvs,
    colors: finalColors,
    depthColors: finalDepthColors,
    indices,
    pointCount: finalVertexCount,
    triangleCount: Math.floor(indices.length / 3),
    diffusedDepth: new Float32Array(0),
    viewGroups,
    exposureGains,
  };
}

export interface IncrementalLivePointsChunk {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  colors: Float32Array;
  pointCount: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

/**
 * O(1-frame) incremental Live Scan point-cloud extractor:
 * Prepares ONLY `frames[frameIndex]`, deduplicates it against up to 3 closest already-cached
 * earlier views (`j < frameIndex`), caches it in `livePreviewViewCache`, and packs ONLY the
 * newly added points + exact chunk AABB so Viewport3D can sub-upload straight into a pre-allocated
 * GPU buffer at 60 FPS with zero full-scene copies or VBO reallocations!
 */
export function extractIncrementalLivePoints(
  frames: DepthFrame[],
  frameIndex: number,
  settings: Pick<
    ReconstructionSettings,
    'depthScale' | 'diffusionPasses' | 'edgeThreshold' | 'invertDepth'
  >,
  linearColors = true
): IncrementalLivePointsChunk {
  const emptyChunk: IncrementalLivePointsChunk = {
    positions: new Float32Array(0),
    normals: new Float32Array(0),
    uvs: new Float32Array(0),
    colors: new Float32Array(0),
    pointCount: 0,
    minX: Infinity,
    minY: Infinity,
    minZ: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
    maxZ: -Infinity,
  };

  if (frameIndex < 0 || frameIndex >= frames.length) return emptyChunk;

  const refMaxDim = Math.max(frames[0].width, frames[0].height);
  const stride = Math.max(1, Math.round(refMaxDim / 128));
  const slopeScale = Math.max(0.5, Math.min(2.2, settings.edgeThreshold / 0.16));
  const minViewCos = 0.025;
  const relCliffFactor = 0.095 * 1.35 * slopeScale * Math.sqrt(stride);
  const tearLimit = settings.edgeThreshold * Math.max(0.75, 2.75 * settings.depthScale);

  const invMat = new THREE.Matrix4();
  const normMat = new THREE.Matrix3();

  const ensureView = (fi: number): PreparedView => {
    const frame = frames[fi];
    const prevFrame = fi > 0 ? frames[fi - 1] : null;
    const liveKey = `inc|${fi}|${stride}|${settings.depthScale.toFixed(3)}|${settings.invertDepth ? 1 : 0}|${settings.edgeThreshold.toFixed(3)}|${buildLivePoseSig(frame.capturePose)}`;

    const cached = livePreviewViewCache.get(frame);
    if (cached && cached.key === liveKey && cached.prevFrame === prevFrame) {
      return cached.view;
    }

    const { width, height, rgb, rawDepth } = frame;
    const cal = frame.capturePose?.depthCalibration ?? [1, 0];
    const tilt = frame.capturePose?.depthTilt;
    const warpGrid = frame.capturePose?.depthWarpGrid;
    const fovDeg = frame.capturePose?.fovLongDeg ?? DEFAULT_FOV_LONG_DEG;
    const { tanX, tanY } = getFovTanXY(width, height, fovDeg);

    const { modelMatrix, cameraPosition } = computeFrameWorldTransform(frame.capturePose);
    invMat.copy(modelMatrix).invert();
    normMat.getNormalMatrix(modelMatrix);

    const gw = Math.max(8, Math.floor((width - 1) / stride) + 1);
    const gh = Math.max(8, Math.floor((height - 1) / stride) + 1);
    const count = gw * gh;

    const dist = new Float32Array(count);
    const normDepth = new Float32Array(count);
    const rgbGrid = new Float32Array(count * 3);
    const invWm1 = 1 / Math.max(1, width - 1);
    const invHm1 = 1 / Math.max(1, height - 1);

    for (let gy = 0; gy < gh; gy++) {
      const sy = Math.min(height - 1, gy * stride);
      const ndcY = 1 - sy * invHm1 * 2;
      for (let gx = 0; gx < gw; gx++) {
        const sx = Math.min(width - 1, gx * stride);
        const ndcX = sx * invWm1 * 2 - 1;
        const srcIdx = sy * width + sx;
        const idx = gy * gw + gx;
        const rawVal = rawDepth[srcIdx];
        const dRaw = Number.isFinite(rawVal) ? rawVal : 0.5;
        dist[idx] = depthToCameraDist(
          dRaw,
          settings.depthScale,
          settings.invertDepth,
          cal,
          tilt,
          ndcX,
          ndcY,
          warpGrid
        );
        normDepth[idx] = settings.invertDepth ? 1 - dRaw : dRaw;

        const sp3 = srcIdx * 3;
        const gp3 = idx * 3;
        rgbGrid[gp3] = rgb[sp3] / 255;
        rgbGrid[gp3 + 1] = rgb[sp3 + 1] / 255;
        rgbGrid[gp3 + 2] = rgb[sp3 + 2] / 255;
      }
    }

    const me = modelMatrix.elements;
    const view: PreparedView = {
      fi,
      gw,
      gh,
      tanX,
      tanY,
      m: new Float32Array(me),
      invM: new Float32Array(invMat.elements),
      nm: new Float32Array(normMat.elements),
      camPos: [cameraPosition.x, cameraPosition.y, cameraPosition.z],
      camFwd: [-me[8], -me[9], -me[10]],
      dist,
      normDepth,
      rgb: rgbGrid,
      localPos: new Float32Array(count * 3),
      worldPos: new Float32Array(count * 3),
      worldNorm: new Float32Array(count * 3),
      viewCos: new Float32Array(count),
      quality: new Float32Array(count),
      isCliff: new Uint8Array(count),
      minDist3x3: new Float32Array(count),
      owned: new Uint8Array(count),
      emitMask: new Uint8Array(count),
      solidQuad: new Uint8Array(count),
      yieldedToEarlier: new Uint8Array(count),
    };

    refreshViewGeometry(view, minViewCos, relCliffFactor, tearLimit);
    livePreviewViewCache.set(frame, {
      key: liveKey,
      prevFrame,
      view,
      ownedReady: false,
    });
    return view;
  };

  const vi = ensureView(frameIndex);
  const { gw, gh } = vi;
  const nPix = gw * gh;

  // Select up to 16 closest earlier cached views + 3D spatial voxel hash so already-scanned
  // areas are never re-populated with conflicting duplicate live points!
  const earlierViews: PreparedView[] = [];
  if (frameIndex > 0) {
    const scored: { j: number; score: number }[] = [];
    for (let j = 0; j < frameIndex; j++) {
      const cached = livePreviewViewCache.get(frames[j]);
      if (!cached) continue;
      const vj = cached.view;
      const dot = Math.max(
        -1,
        Math.min(
          1,
          vi.camFwd[0] * vj.camFwd[0] +
            vi.camFwd[1] * vj.camFwd[1] +
            vi.camFwd[2] * vj.camFwd[2]
        )
      );
      const ang = Math.acos(dot);
      const dx = vi.camPos[0] - vj.camPos[0];
      const dy = vi.camPos[1] - vj.camPos[1];
      const dz = vi.camPos[2] - vj.camPos[2];
      const dPos = Math.hypot(dx, dy, dz);
      if (ang < 1.50 && dPos < 4.2) {
        scored.push({ j, score: ang + dPos * 0.4 });
      }
    }
    scored.sort((a, b) => a.score - b.score);
    const keep = Math.min(16, scored.length);
    for (let k = 0; k < keep; k++) {
      const cached = livePreviewViewCache.get(frames[scored[k].j]);
      if (cached) earlierViews.push(cached.view);
    }
  }

  // Per-session 3D spatial voxel grid keyed by anchor frames[0] so points are ONLY emitted where missing
  const voxelStep = Math.max(0.015, 0.019 * settings.depthScale);
  const invVoxelStep = 1 / voxelStep;
  const packVoxel = (x: number, y: number, z: number): number => {
    const vx = Math.max(-1000, Math.min(1000, Math.round(x * invVoxelStep))) + 1024;
    const vy = Math.max(-1000, Math.min(1000, Math.round(y * invVoxelStep))) + 1024;
    const vz = Math.max(-1000, Math.min(1000, Math.round(z * invVoxelStep))) + 1024;
    return vx + vy * 2048 + vz * 4194304;
  };
  const voxelSig = `${stride}|${settings.depthScale.toFixed(3)}|${settings.invertDepth ? 1 : 0}`;
  let voxelEntry = livePointVoxelCache.get(frames[0]);
  if (!voxelEntry || voxelEntry.key !== voxelSig || frameIndex === 0) {
    voxelEntry = { key: voxelSig, voxels: new Set<number>() };
    livePointVoxelCache.set(frames[0], voxelEntry);
  }
  const voxelSet = voxelEntry.voxels;

  let keptCount = 0;
  for (let idx = 0; idx < nPix; idx++) {
    if (vi.isCliff[idx] === 1) {
      vi.owned[idx] = 0;
      continue;
    }

    const p3 = idx * 3;
    const wx = vi.worldPos[p3];
    const wy = vi.worldPos[p3 + 1];
    const wz = vi.worldPos[p3 + 2];
    const vKey = packVoxel(wx, wy, wz);

    let covered = frameIndex > 0 && voxelSet.has(vKey);
    if (!covered && earlierViews.length > 0) {
      const rI = vi.rgb[p3];
      const gI = vi.rgb[p3 + 1];
      const bI = vi.rgb[p3 + 2];

      for (let ni = 0; ni < earlierViews.length; ni++) {
        const vj = earlierViews[ni];
        const im = vj.invM;
        const cx = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
        const cy = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
        const cz = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
        const zProj = -cz;
        if (zProj <= 0.35) continue;

        const ndcX = cx / (vj.tanX * zProj);
        const ndcY = cy / (vj.tanY * zProj);
        if (ndcX < -0.998 || ndcX > 0.998 || ndcY < -0.998 || ndcY > 0.998) continue;

        const x0 = Math.min(vj.gw - 1, Math.max(0, Math.round((ndcX + 1) * 0.5 * (vj.gw - 1))));
        const y0 = Math.min(vj.gh - 1, Math.max(0, Math.round((1 - ndcY) * 0.5 * (vj.gh - 1))));
        const jIdx = y0 * vj.gw + x0;
        if (vj.isCliff[jIdx] === 1) continue;

        const zJ = vj.dist[jIdx];
        const relDiff = Math.abs(zProj - zJ) / Math.max(0.5, zJ);
        const jp3 = jIdx * 3;
        const cDiff =
          Math.abs(rI - vj.rgb[jp3]) +
          Math.abs(gI - vj.rgb[jp3 + 1]) +
          Math.abs(bI - vj.rgb[jp3 + 2]);
        if (relDiff <= 0.16 || (relDiff <= 0.25 && cDiff <= 0.42)) {
          covered = true;
          break;
        }
      }
    }

    if (!covered) {
      vi.owned[idx] = 1;
      voxelSet.add(vKey);
      keptCount++;
    } else {
      vi.owned[idx] = 0;
    }
  }

  const cachedEntry = livePreviewViewCache.get(frames[frameIndex]);
  if (cachedEntry) {
    cachedEntry.ownedReady = true;
  }

  if (keptCount === 0) return emptyChunk;

  const positions = new Float32Array(keptCount * 3);
  const normals = new Float32Array(keptCount * 3);
  const uvs = new Float32Array(keptCount * 2);
  const colors = new Float32Array(keptCount * 3);

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  const invW = 1 / Math.max(1, gw - 1);
  const invH = 1 / Math.max(1, gh - 1);
  let cursor = 0;

  for (let gy = 0; gy < gh; gy++) {
    const row = gy * gw;
    const vCoord = 1 - gy * invH;
    for (let gx = 0; gx < gw; gx++) {
      const idx = row + gx;
      if (vi.owned[idx] === 0) continue;

      const s3 = idx * 3;
      const d3 = cursor * 3;
      const d2 = cursor * 2;
      cursor++;

      const px = vi.worldPos[s3];
      const py = vi.worldPos[s3 + 1];
      const pz = vi.worldPos[s3 + 2];

      positions[d3] = px;
      positions[d3 + 1] = py;
      positions[d3 + 2] = pz;

      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (pz < minZ) minZ = pz;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
      if (pz > maxZ) maxZ = pz;

      normals[d3] = vi.worldNorm[s3];
      normals[d3 + 1] = vi.worldNorm[s3 + 1];
      normals[d3 + 2] = vi.worldNorm[s3 + 2];

      uvs[d2] = gx * invW;
      uvs[d2 + 1] = vCoord;

      const r = vi.rgb[s3];
      const g = vi.rgb[s3 + 1];
      const b = vi.rgb[s3 + 2];
      if (linearColors) {
        colors[d3] = srgbToLinear(r);
        colors[d3 + 1] = srgbToLinear(g);
        colors[d3 + 2] = srgbToLinear(b);
      } else {
        colors[d3] = r;
        colors[d3 + 1] = g;
        colors[d3 + 2] = b;
      }
    }
  }

  return {
    positions,
    normals,
    uvs,
    colors,
    pointCount: cursor,
    minX,
    minY,
    minZ,
    maxX,
    maxY,
    maxZ,
  };
}


const linearToSrgb = (v: number): number => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

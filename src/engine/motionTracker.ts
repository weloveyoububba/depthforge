import type {
  DepthEngineSource,
  MotionTrackData,
  MotionTrackedFrame,
  ReconstructionSettings,
} from '../types/studio';

export type MotionSensitivity = 'low' | 'medium' | 'high';

export interface MotionDetectionResult {
  /** Binary foreground mask (1 = moving object, 0 = static background) */
  fgMask: Uint8Array;
  /** Number of foreground pixels belonging to the tracked moving object */
  fgPixelCount: number;
  /** Fraction of frame pixels in motion [0, 1] */
  motionRatio: number;
  /** True when a coherent moving object exceeds the trigger threshold */
  triggered: boolean;
  /** 2D bounding box of the primary moving object [minX, minY, maxX, maxY] */
  bbox2D: [number, number, number, number];
  /** 2D centroid [cx, cy] in grid pixels */
  centroid2D: [number, number];
  /** Normalized motion energy score [0, 1] for HUD meter */
  energyScore: number;
}

export interface BackgroundModel {
  width: number;
  height: number;
  /** Mean RGB per pixel (length = width * height * 3) */
  meanRgb: Float32Array;
  /** Per-pixel noise standard deviation (length = width * height) */
  noiseStd: Float32Array;
  /** uint8 copy of mean RGB for depth estimation & display */
  rgbUint8: Uint8ClampedArray;
}

export interface BuiltMotionObjectGeometry {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  depthColors: Float32Array;
  indices: Uint32Array;
  pointCount: number;
  triangleCount: number;
  centroid3D: [number, number, number];
  bboxMin3D: [number, number, number];
  bboxMax3D: [number, number, number];
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function sampleMotionDepthColor(t: number, out: Float32Array, offset: number): void {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  // High-contrast thermal/cyan-amber highlight so tracked object stands out in Depth Map mode
  out[offset] = 0.25 + c * 0.75;
  out[offset + 1] = 0.55 + (1 - Math.abs(c - 0.5) * 1.4) * 0.4;
  out[offset + 2] = 0.95 - c * 0.65;
}

/**
 * Exact 3D scene unprojection matching `meshBuilder.ts` (`buildDepthGeometryData`),
 * guaranteeing millimeter-flush alignment between the static 3D scene point cloud/mesh
 * and the reconstructed moving 3D object at every 10 FPS timestamp!
 */
export function projectPixelToScene3D(
  x: number,
  y: number,
  depth01: number,
  width: number,
  height: number,
  depthScale: number,
  invertDepth: boolean
): [number, number, number] {
  const aspect = width / Math.max(1, height);
  const worldH = 2.6;
  const worldW = worldH * aspect;
  const zAmplitude = depthScale * 1.45;
  const focalFactor = 0.18;

  const uNorm = x / Math.max(1, width - 1);
  const vNorm = y / Math.max(1, height - 1);
  const pxBase = (uNorm - 0.5) * worldW;
  const pyBase = (0.5 - vNorm) * worldH;

  let d = depth01;
  if (invertDepth) d = 1 - d;
  const z = (d - 0.45) * zAmplitude;
  const perspScale = 1 - (d - 0.5) * focalFactor * Math.min(1.4, depthScale);

  return [pxBase * perspScale, pyBase * perspScale, z];
}

/**
 * Builds a noise-resistant static background model by averaging multiple steady camera frames
 * and measuring per-pixel sensor noise variance (eliminates low-light grain false triggers).
 */
export function buildStaticBackgroundModel(
  samples: Uint8ClampedArray[],
  width: number,
  height: number
): BackgroundModel {
  const n = width * height;
  const meanRgb = new Float32Array(n * 3);
  const noiseStd = new Float32Array(n);
  const rgbUint8 = new Uint8ClampedArray(n * 3);

  const count = Math.max(1, samples.length);
  for (let s = 0; s < samples.length; s++) {
    const arr = samples[s];
    for (let i = 0; i < n * 3; i++) {
      meanRgb[i] += arr[i];
    }
  }
  for (let i = 0; i < n * 3; i++) {
    meanRgb[i] /= count;
    rgbUint8[i] = Math.round(meanRgb[i]);
  }

  if (samples.length > 1) {
    for (let s = 0; s < samples.length; s++) {
      const arr = samples[s];
      for (let i = 0; i < n; i++) {
        const p = i * 3;
        const dr = arr[p] - meanRgb[p];
        const dg = arr[p + 1] - meanRgb[p + 1];
        const db = arr[p + 2] - meanRgb[p + 2];
        noiseStd[i] += (dr * dr + dg * dg + db * db) / 3;
      }
    }
    for (let i = 0; i < n; i++) {
      noiseStd[i] = Math.max(3.5, Math.min(24, Math.sqrt(noiseStd[i] / count)));
    }
  } else {
    noiseStd.fill(6.0);
  }

  return { width, height, meanRgb, noiseStd, rgbUint8 };
}

/**
 * Estimates whether the camera stayed stationary relative to the static reference.
 * Samples a strided global lattice and returns a stability score in [0, 1] (1 = rock steady).
 * Uses trimmed MAD across the frame so a moving object covering < 35% of the view never
 * falsely flags the camera as shaky!
 */
export function computeCameraStabilityScore(
  currRgb: Uint8ClampedArray,
  bgModel: BackgroundModel
): { stability: number; globalShift: number; isSteady: boolean } {
  const { width, height, meanRgb } = bgModel;
  const stepX = Math.max(2, Math.floor(width / 24));
  const stepY = Math.max(2, Math.floor(height / 18));
  const diffs: number[] = [];

  // Normalize global exposure offset first so auto-exposure breathing isn't mistaken for camera shake
  let sumCurr = 0;
  let sumBg = 0;
  let cnt = 0;
  for (let y = 2; y < height - 2; y += stepY) {
    const row = y * width;
    for (let x = 2; x < width - 2; x += stepX) {
      const p = (row + x) * 3;
      sumCurr += currRgb[p] + currRgb[p + 1] + currRgb[p + 2];
      sumBg += meanRgb[p] + meanRgb[p + 1] + meanRgb[p + 2];
      cnt++;
    }
  }
  const gain = sumCurr > 100 && sumBg > 100 ? Math.max(0.75, Math.min(1.35, sumBg / sumCurr)) : 1;

  for (let y = 2; y < height - 2; y += stepY) {
    const row = y * width;
    for (let x = 2; x < width - 2; x += stepX) {
      const p = (row + x) * 3;
      const dr = Math.abs(currRgb[p] * gain - meanRgb[p]);
      const dg = Math.abs(currRgb[p + 1] * gain - meanRgb[p + 1]);
      const db = Math.abs(currRgb[p + 2] * gain - meanRgb[p + 2]);
      diffs.push((dr + dg + db) / 3);
    }
  }

  if (diffs.length < 12) {
    return { stability: 1, globalShift: 0, isSteady: true };
  }

  diffs.sort((a, b) => a - b);
  // 35th percentile stays strictly inside static background even when a large foreground object enters!
  const p35 = diffs[Math.floor(diffs.length * 0.35)];
  const p50 = diffs[Math.floor(diffs.length * 0.50)];
  const globalShift = p35 * 0.65 + p50 * 0.35;
  const stability = Math.max(0, Math.min(1, 1 - Math.max(0, globalShift - 4.5) / 20));
  return {
    stability,
    globalShift,
    isSteady: globalShift < 13.5,
  };
}

/**
 * Shadow-invariant, exposure-compensated foreground motion segmentation & coherent blob tracker.
 * Isolates the moving object cleanly from the static background while rejecting sensor noise,
 * auto-exposure flicker, and soft cast shadows.
 */
export function detectMovingObject(
  currRgb: Uint8ClampedArray,
  bgModel: BackgroundModel,
  sensitivity: MotionSensitivity,
  prevCentroid?: [number, number] | null
): MotionDetectionResult {
  const { width, height, meanRgb, noiseStd } = bgModel;
  const n = width * height;
  const rawMask = new Uint8Array(n);

  // Compute robust exposure gain on a coarse sample so camera AE drift doesn't trigger false motion
  let sumC = 0;
  let sumB = 0;
  const sampleStep = Math.max(4, Math.floor(n / 600));
  for (let i = 0; i < n; i += sampleStep) {
    const p = i * 3;
    sumC += currRgb[p] + currRgb[p + 1] + currRgb[p + 2];
    sumB += meanRgb[p] + meanRgb[p + 1] + meanRgb[p + 2];
  }
  const aeGain = sumC > 200 && sumB > 200 ? Math.max(0.82, Math.min(1.22, sumB / sumC)) : 1;

  const sensMult = sensitivity === 'high' ? 0.78 : sensitivity === 'low' ? 1.32 : 1.0;
  const baseRgbThresh = 24 * sensMult;
  const chromaThresh = 0.055 * sensMult;
  const lumaHardThresh = 32 * sensMult;

  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const rC = currRgb[p] * aeGain;
    const gC = currRgb[p + 1] * aeGain;
    const bC = currRgb[p + 2] * aeGain;

    const rB = meanRgb[p];
    const gB = meanRgb[p + 1];
    const bB = meanRgb[p + 2];

    const dr = rC - rB;
    const dg = gC - gB;
    const db = bC - bB;
    const rgbDist = Math.sqrt((dr * dr + dg * dg + db * db) / 3);

    const pixThresh = Math.max(baseRgbThresh, noiseStd[i] * 3.1 * sensMult);
    if (rgbDist < pixThresh) continue;

    // Shadow suppression: cast shadows darken brightness while keeping normalized RGB chromaticity nearly identical
    const sumCurr = rC + gC + bC + 18;
    const sumBg = rB + gB + bB + 18;
    const brightnessRatio = sumCurr / sumBg;
    const cDiff =
      Math.abs(rC / sumCurr - rB / sumBg) +
      Math.abs(gC / sumCurr - gB / sumBg) +
      Math.abs(bC / sumCurr - bB / sumBg);

    const isSoftShadow =
      brightnessRatio >= 0.56 && brightnessRatio <= 0.96 && cDiff < chromaThresh && rgbDist < lumaHardThresh * 1.45;
    if (isSoftShadow) continue;

    if (rgbDist >= lumaHardThresh || cDiff >= chromaThresh * 0.85) {
      rawMask[i] = 1;
    }
  }

  // Morphological Open (erode -> dilate) to kill isolated grain speckles, then Close (dilate -> erode) to seal object interior
  const tmp = new Uint8Array(n);
  const clean = new Uint8Array(n);

  // 1. Erode (require >= 3 of 4 orthogonal neighbors)
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      if (rawMask[i] === 0) continue;
      const nb = rawMask[i - 1] + rawMask[i + 1] + rawMask[i - width] + rawMask[i + width];
      if (nb >= 3) tmp[i] = 1;
    }
  }

  // 2. Dilate radius 2 to bridge thin limbs/parts of the same moving object
  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const i = row + x;
      if (
        tmp[i] ||
        tmp[i - 1] ||
        tmp[i + 1] ||
        tmp[i - width] ||
        tmp[i + width] ||
        tmp[i - width - 1] ||
        tmp[i - width + 1] ||
        tmp[i + width - 1] ||
        tmp[i + width + 1]
      ) {
        clean[i] = 1;
      }
    }
  }

  // 3. Erode radius 1 back to tight object silhouette
  tmp.fill(0);
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      if (
        clean[i] &&
        clean[i - 1] &&
        clean[i + 1] &&
        clean[i - width] &&
        clean[i + width]
      ) {
        tmp[i] = 1;
      }
    }
  }
  clean.set(tmp);

  // Connected-component blob selection: pick the strongest coherent moving object
  // (preferring spatial continuity with prevCentroid during active tracking!)
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  interface BlobInfo {
    id: number;
    area: number;
    sumX: number;
    sumY: number;
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
  }
  const blobs: BlobInfo[] = [];
  let nextLabel = 1;

  for (let i = 0; i < n; i++) {
    if (clean[i] === 0 || labels[i] !== 0) continue;
    const id = nextLabel++;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    labels[i] = id;

    let sumX = 0;
    let sumY = 0;
    let minX = width;
    let minY = height;
    let maxX = 0;
    let maxY = 0;

    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % width;
      const cy = (cur - cx) / width;
      sumX += cx;
      sumY += cy;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      if (cx > 0 && clean[cur - 1] && labels[cur - 1] === 0) {
        labels[cur - 1] = id;
        queue[tail++] = cur - 1;
      }
      if (cx < width - 1 && clean[cur + 1] && labels[cur + 1] === 0) {
        labels[cur + 1] = id;
        queue[tail++] = cur + 1;
      }
      if (cy > 0 && clean[cur - width] && labels[cur - width] === 0) {
        labels[cur - width] = id;
        queue[tail++] = cur - width;
      }
      if (cy < height - 1 && clean[cur + width] && labels[cur + width] === 0) {
        labels[cur + width] = id;
        queue[tail++] = cur + width;
      }
    }

    blobs.push({
      id,
      area: tail,
      sumX,
      sumY,
      minX,
      minY,
      maxX,
      maxY,
    });
  }

  const minBlobPixels = Math.max(24, Math.round(n * (sensitivity === 'high' ? 0.0035 : sensitivity === 'low' ? 0.011 : 0.006)));
  const validBlobs = blobs.filter((b) => b.area >= minBlobPixels);

  if (validBlobs.length === 0) {
    return {
      fgMask: new Uint8Array(n),
      fgPixelCount: 0,
      motionRatio: 0,
      triggered: false,
      bbox2D: [0, 0, 0, 0],
      centroid2D: [width * 0.5, height * 0.5],
      energyScore: Math.min(1, blobs.reduce((s, b) => s + b.area, 0) / Math.max(1, minBlobPixels)),
    };
  }

  // Pick primary tracked blob (favoring proximity to previous centroid so tracking stays locked on the same object)
  let primary = validBlobs[0];
  let bestScore = -1;
  const diag = Math.hypot(width, height);
  for (let b = 0; b < validBlobs.length; b++) {
    const blob = validBlobs[b];
    const cx = blob.sumX / blob.area;
    const cy = blob.sumY / blob.area;
    let proxBoost = 1.0;
    if (prevCentroid) {
      const distNorm = Math.hypot(cx - prevCentroid[0], cy - prevCentroid[1]) / Math.max(1, diag);
      proxBoost = 0.35 + 1.35 * Math.exp(-distNorm * 3.8);
    }
    const score = blob.area * proxBoost;
    if (score > bestScore) {
      bestScore = score;
      primary = blob;
    }
  }

  // Merge secondary blobs that are immediately adjacent to the primary blob (e.g., separated arm/shadow-split part)
  const keepIds = new Set<number>([primary.id]);
  const pad = Math.max(8, Math.round(Math.min(width, height) * 0.08));
  let minX = primary.minX;
  let minY = primary.minY;
  let maxX = primary.maxX;
  let maxY = primary.maxY;
  let totalArea = primary.area;
  let sumX = primary.sumX;
  let sumY = primary.sumY;

  for (let b = 0; b < validBlobs.length; b++) {
    const other = validBlobs[b];
    if (other.id === primary.id) continue;
    const overlapsExpanded =
      other.maxX >= primary.minX - pad &&
      other.minX <= primary.maxX + pad &&
      other.maxY >= primary.minY - pad &&
      other.minY <= primary.maxY + pad;
    if (overlapsExpanded && other.area >= primary.area * 0.08) {
      keepIds.add(other.id);
      totalArea += other.area;
      sumX += other.sumX;
      sumY += other.sumY;
      if (other.minX < minX) minX = other.minX;
      if (other.minY < minY) minY = other.minY;
      if (other.maxX > maxX) maxX = other.maxX;
      if (other.maxY > maxY) maxY = other.maxY;
    }
  }

  const fgMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (keepIds.has(labels[i])) {
      fgMask[i] = 1;
    }
  }

  const motionRatio = totalArea / Math.max(1, n);
  const triggerRatio = sensitivity === 'high' ? 0.005 : sensitivity === 'low' ? 0.016 : 0.009;
  const triggered = totalArea >= minBlobPixels && motionRatio >= triggerRatio && motionRatio <= 0.78;

  return {
    fgMask,
    fgPixelCount: totalArea,
    motionRatio,
    triggered,
    bbox2D: [minX, minY, maxX, maxY],
    centroid2D: [sumX / Math.max(1, totalArea), sumY / Math.max(1, totalArea)],
    energyScore: Math.min(1, motionRatio / Math.max(0.004, triggerRatio * 2.4)),
  };
}

/**
 * Anchors a per-frame monocular depth map into the EXACT 3D depth space of the static background scene
 * using a robust Huber-weighted affine fit over static background pixels (`fgMask === 0`).
 * This eliminates frame-to-frame depth pumping/floating as the moving object travels through the scene!
 */
export function calibrateFrameDepthToBackground(
  frameDepth: Float32Array,
  bgDepth: Float32Array,
  fgMask: Uint8Array,
  width: number,
  height: number
): Float32Array {
  const n = Math.min(frameDepth.length, bgDepth.length, fgMask.length);
  const out = new Float32Array(frameDepth.length);
  if (n < 64) {
    out.set(frameDepth);
    return out;
  }

  // Dilate fgMask slightly when choosing static background calibration pixels so object halos never bias the fit
  const staticSamplesX: number[] = [];
  const staticSamplesY: number[] = [];
  const step = Math.max(2, Math.floor(Math.sqrt(n / 1800)));

  for (let y = 2; y < height - 2; y += step) {
    const row = y * width;
    for (let x = 2; x < width - 2; x += step) {
      const i = row + x;
      if (
        fgMask[i] ||
        fgMask[i - 2] ||
        fgMask[i + 2] ||
        fgMask[i - width * 2] ||
        fgMask[i + width * 2]
      ) {
        continue;
      }
      staticSamplesX.push(frameDepth[i]);
      staticSamplesY.push(bgDepth[i]);
    }
  }

  let scale = 1.0;
  let bias = 0.0;

  if (staticSamplesX.length >= 24) {
    // 2-pass robust Huber-weighted linear regression: bgDepth ~= scale * frameDepth + bias
    const m = staticSamplesX.length;
    for (let pass = 0; pass < 2; pass++) {
      let sw = 0;
      let sx = 0;
      let sy = 0;
      let sxx = 0;
      let sxy = 0;
      for (let k = 0; k < m; k++) {
        const x = staticSamplesX[k];
        const y = staticSamplesY[k];
        let w = 1.0;
        if (pass === 1) {
          const err = y - (scale * x + bias);
          w = 1 / (1 + (err / 0.055) * (err / 0.055));
        }
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
      }
      const denom = sw * sxx - sx * sx;
      if (sw > 4 && Math.abs(denom) > 1e-6) {
        const nextScale = (sw * sxy - sx * sy) / denom;
        const nextBias = (sy - nextScale * sx) / sw;
        scale = Math.max(0.55, Math.min(1.65, nextScale));
        bias = Math.max(-0.35, Math.min(0.35, nextBias));
      } else if (sw > 4) {
        scale = 1.0;
        bias = Math.max(-0.35, Math.min(0.35, (sy - sx) / sw));
      }
    }
  }

  for (let i = 0; i < frameDepth.length; i++) {
    const cal = frameDepth[i] * scale + bias;
    // Clamp softly to allow foreground objects slightly closer than the static background
    out[i] = cal < 0.01 ? 0.01 : cal > 1.18 ? 1.18 : cal;
  }

  // Ensure segmented moving object stays strictly in front of occluded background pixels (physical visibility constraint!)
  for (let i = 0; i < n; i++) {
    if (fgMask[i] === 1 && out[i] < bgDepth[i] + 0.025) {
      out[i] = Math.min(1.15, bgDepth[i] + 0.03 + (out[i] - bgDepth[i]) * 0.25);
    }
  }

  return out;
}

/**
 * Reconstructs a clean volumetric 3D mesh (front surface + rounded volumetric backside)
 * exclusively for the segmented moving object in a single 10 FPS frame.
 */
export function buildMotionObjectGeometry(
  frame: MotionTrackedFrame,
  width: number,
  height: number,
  settings: Pick<ReconstructionSettings, 'depthScale' | 'edgeThreshold' | 'invertDepth' | 'autoBackside' | 'backsideDepth'>,
  linearColors = true
): BuiltMotionObjectGeometry {
  const { rgb, calibratedDepth, fgMask } = frame;
  const n = width * height;

  // Map active foreground pixels to compact vertex indices
  const fgIndexMap = new Int32Array(n);
  fgIndexMap.fill(-1);
  const activePixels: number[] = [];
  for (let i = 0; i < n; i++) {
    if (fgMask[i] === 1) {
      fgIndexMap[i] = activePixels.length;
      activePixels.push(i);
    }
  }

  const frontCount = activePixels.length;
  if (frontCount < 6) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      colors: new Float32Array(0),
      depthColors: new Float32Array(0),
      indices: new Uint32Array(0),
      pointCount: 0,
      triangleCount: 0,
      centroid3D: frame.centroid3D,
      bboxMin3D: frame.bboxMin3D,
      bboxMax3D: frame.bboxMax3D,
    };
  }

  // Compute 2D chamfer distance from foreground mask silhouette for rounded volumetric backside
  const useBackside = Boolean(settings.autoBackside);
  const backScale = Math.max(0.25, Math.min(1.5, settings.backsideDepth ?? 0.85));
  const distPx = new Float32Array(n);
  if (useBackside) {
    distPx.fill(1e5);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (fgMask[i] === 0) {
          distPx[i] = 0;
        } else if (
          x === 0 ||
          x === width - 1 ||
          y === 0 ||
          y === height - 1 ||
          fgMask[i - 1] === 0 ||
          fgMask[i + 1] === 0 ||
          fgMask[i - width] === 0 ||
          fgMask[i + width] === 0
        ) {
          distPx[i] = 0;
        }
      }
    }
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (distPx[i] === 0) continue;
        distPx[i] = Math.min(
          distPx[i],
          distPx[i - 1] + 1,
          distPx[i - width] + 1,
          distPx[i - width - 1] + 1.414,
          distPx[i - width + 1] + 1.414
        );
      }
    }
    for (let y = height - 2; y >= 1; y--) {
      const row = y * width;
      for (let x = width - 2; x >= 1; x--) {
        const i = row + x;
        if (distPx[i] === 0) continue;
        distPx[i] = Math.min(
          distPx[i],
          distPx[i + 1] + 1,
          distPx[i + width] + 1,
          distPx[i + width + 1] + 1.414,
          distPx[i + width - 1] + 1.414
        );
      }
    }
  }

  let maxDistPx = 1;
  for (let k = 0; k < frontCount; k++) {
    const d = distPx[activePixels[k]];
    if (d < 1e4 && d > maxDistPx) maxDistPx = d;
  }

  const totalVerts = useBackside ? frontCount * 2 : frontCount;
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);
  const depthColors = new Float32Array(totalVerts * 3);

  const aspect = width / Math.max(1, height);
  const worldH = 2.6;
  const worldW = worldH * aspect;
  const pixelWorld = 0.5 * (worldW / Math.max(1, width - 1) + worldH / Math.max(1, height - 1));
  const maxThick = Math.min(0.42, maxDistPx * pixelWorld * 1.15 * backScale);

  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let v = 0; v < frontCount; v++) {
    const idx = activePixels[v];
    const x = idx % width;
    const y = (idx - x) / width;
    const d01 = calibratedDepth[idx];
    const [wx, wy, wz] = projectPixelToScene3D(
      x,
      y,
      d01,
      width,
      height,
      settings.depthScale,
      settings.invertDepth
    );

    const p3 = v * 3;
    positions[p3] = wx;
    positions[p3 + 1] = wy;
    positions[p3 + 2] = wz;

    const rS = rgb[idx * 3] / 255;
    const gS = rgb[idx * 3 + 1] / 255;
    const bS = rgb[idx * 3 + 2] / 255;
    colors[p3] = linearColors ? srgbToLinear(rS) : rS;
    colors[p3 + 1] = linearColors ? srgbToLinear(gS) : gS;
    colors[p3 + 2] = linearColors ? srgbToLinear(bS) : bS;

    sampleMotionDepthColor(d01, depthColors, p3);

    sumX += wx;
    sumY += wy;
    sumZ += wz;
    if (wx < minX) minX = wx;
    if (wy < minY) minY = wy;
    if (wz < minZ) minZ = wz;
    if (wx > maxX) maxX = wx;
    if (wy > maxY) maxY = wy;
    if (wz > maxZ) maxZ = wz;

    if (useBackside) {
      const dp = distPx[idx] < 1e4 ? distPx[idx] : 0;
      const frac = Math.min(1, dp / Math.max(1, maxDistPx));
      const dome = Math.sqrt(Math.max(0, frac * (2 - frac))) * maxThick;
      const bz = wz - dome;
      const bp3 = (frontCount + v) * 3;
      positions[bp3] = wx;
      positions[bp3 + 1] = wy;
      positions[bp3 + 2] = bz;
      colors[bp3] = colors[p3] * 0.82;
      colors[bp3 + 1] = colors[p3 + 1] * 0.82;
      colors[bp3 + 2] = colors[p3 + 2] * 0.82;
      sampleMotionDepthColor(Math.max(0, d01 - 0.08), depthColors, bp3);
      if (bz < minZ) minZ = bz;
    }
  }

  const tearLimit = settings.edgeThreshold * Math.max(0.45, settings.depthScale * 1.45) * 1.35;
  const triList: number[] = [];

  for (let y = 0; y < height - 1; y++) {
    const row = y * width;
    for (let x = 0; x < width - 1; x++) {
      const i00 = row + x;
      const i10 = i00 + 1;
      const i01 = i00 + width;
      const i11 = i01 + 1;

      const v00 = fgIndexMap[i00];
      const v10 = fgIndexMap[i10];
      const v01 = fgIndexMap[i01];
      const v11 = fgIndexMap[i11];

      if (v00 >= 0 && v01 >= 0 && v10 >= 0) {
        const z0 = positions[v00 * 3 + 2];
        const z1 = positions[v01 * 3 + 2];
        const z2 = positions[v10 * 3 + 2];
        if (
          Math.abs(z0 - z1) <= tearLimit &&
          Math.abs(z0 - z2) <= tearLimit &&
          Math.abs(z1 - z2) <= tearLimit
        ) {
          triList.push(v00, v01, v10);
          if (useBackside) {
            triList.push(frontCount + v00, frontCount + v10, frontCount + v01);
          }
        }
      }
      if (v10 >= 0 && v01 >= 0 && v11 >= 0) {
        const z0 = positions[v10 * 3 + 2];
        const z1 = positions[v01 * 3 + 2];
        const z2 = positions[v11 * 3 + 2];
        if (
          Math.abs(z0 - z1) <= tearLimit &&
          Math.abs(z0 - z2) <= tearLimit &&
          Math.abs(z1 - z2) <= tearLimit
        ) {
          triList.push(v10, v01, v11);
          if (useBackside) {
            triList.push(frontCount + v10, frontCount + v11, frontCount + v01);
          }
        }
      }
    }
  }

  const indices = new Uint32Array(triList);

  // Accumulate smooth per-vertex normals
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3;
    const b = indices[t + 1] * 3;
    const c = indices[t + 2] * 3;

    const abx = positions[b] - positions[a];
    const aby = positions[b + 1] - positions[a + 1];
    const abz = positions[b + 2] - positions[a + 2];
    const acx = positions[c] - positions[a];
    const acy = positions[c + 1] - positions[a + 1];
    const acz = positions[c + 2] - positions[a + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }

  for (let i = 0; i < totalVerts; i++) {
    const p = i * 3;
    const len = Math.hypot(normals[p], normals[p + 1], normals[p + 2]);
    if (len > 1e-6) {
      normals[p] /= len;
      normals[p + 1] /= len;
      normals[p + 2] /= len;
    } else {
      normals[p] = 0;
      normals[p + 1] = 0;
      normals[p + 2] = i < frontCount ? 1 : -1;
    }
  }

  return {
    positions,
    normals,
    colors,
    depthColors,
    indices,
    pointCount: totalVerts,
    triangleCount: Math.floor(indices.length / 3),
    centroid3D: [sumX / frontCount, sumY / frontCount, sumZ / frontCount],
    bboxMin3D: [minX, minY, minZ],
    bboxMax3D: [maxX, maxY, maxZ],
  };
}

/**
 * Computes raw 3D centroid & bounding box for a segmented moving object frame,
 * then smooths the full 10 FPS 3D trajectory and computes 3D velocities, speeds, and travel distance.
 */
export function finalizeMotionTrackData(
  rawFrames: {
    timestamp: number;
    rgb: Uint8ClampedArray;
    calibratedDepth: Float32Array;
    fgMask: Uint8Array;
    bbox2D: [number, number, number, number];
    fgPixelCount: number;
  }[],
  gridWidth: number,
  gridHeight: number,
  depthScale: number,
  captureFps: number,
  source: DepthEngineSource
): MotionTrackData {
  const frames: MotionTrackedFrame[] = rawFrames.map((rf) => {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    let cnt = 0;
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < rf.fgMask.length; i++) {
      if (rf.fgMask[i] === 0) continue;
      const x = i % gridWidth;
      const y = (i - x) / gridWidth;
      const [wx, wy, wz] = projectPixelToScene3D(
        x,
        y,
        rf.calibratedDepth[i],
        gridWidth,
        gridHeight,
        depthScale,
        false
      );
      sx += wx;
      sy += wy;
      sz += wz;
      cnt++;
      if (wx < minX) minX = wx;
      if (wy < minY) minY = wy;
      if (wz < minZ) minZ = wz;
      if (wx > maxX) maxX = wx;
      if (wy > maxY) maxY = wy;
      if (wz > maxZ) maxZ = wz;
    }

    const c3: [number, number, number] =
      cnt > 0 ? [sx / cnt, sy / cnt, sz / cnt] : [0, 0, 0];
    const bMin: [number, number, number] =
      cnt > 0 ? [minX, minY, minZ] : [-0.1, -0.1, -0.1];
    const bMax: [number, number, number] =
      cnt > 0 ? [maxX, maxY, maxZ] : [0.1, 0.1, 0.1];

    return {
      timestamp: rf.timestamp,
      rgb: rf.rgb,
      calibratedDepth: rf.calibratedDepth,
      fgMask: rf.fgMask,
      bbox2D: rf.bbox2D,
      centroid3D: c3,
      bboxMin3D: bMin,
      bboxMax3D: bMax,
      velocity3D: [0, 0, 0],
      speed3D: 0,
      fgPixelCount: rf.fgPixelCount,
    };
  });

  // 3-tap Gaussian trajectory smoothing (eliminates 1-frame centroid jitter while preserving sharp turns)
  if (frames.length >= 3) {
    const orig = frames.map((f) => [...f.centroid3D] as [number, number, number]);
    for (let i = 1; i < frames.length - 1; i++) {
      frames[i].centroid3D = [
        orig[i - 1][0] * 0.22 + orig[i][0] * 0.56 + orig[i + 1][0] * 0.22,
        orig[i - 1][1] * 0.22 + orig[i][1] * 0.56 + orig[i + 1][1] * 0.22,
        orig[i - 1][2] * 0.22 + orig[i][2] * 0.56 + orig[i + 1][2] * 0.22,
      ];
    }
  }

  let totalDistance3D = 0;
  let peakSpeed3D = 0;

  for (let i = 0; i < frames.length; i++) {
    const prevIdx = Math.max(0, i - 1);
    const nextIdx = Math.min(frames.length - 1, i + 1);
    const dt = Math.max(0.04, frames[nextIdx].timestamp - frames[prevIdx].timestamp);
    const vx = (frames[nextIdx].centroid3D[0] - frames[prevIdx].centroid3D[0]) / dt;
    const vy = (frames[nextIdx].centroid3D[1] - frames[prevIdx].centroid3D[1]) / dt;
    const vz = (frames[nextIdx].centroid3D[2] - frames[prevIdx].centroid3D[2]) / dt;
    const speed = Math.hypot(vx, vy, vz);
    frames[i].velocity3D = [vx, vy, vz];
    frames[i].speed3D = speed;
    if (speed > peakSpeed3D) peakSpeed3D = speed;

    if (i > 0) {
      totalDistance3D += Math.hypot(
        frames[i].centroid3D[0] - frames[i - 1].centroid3D[0],
        frames[i].centroid3D[1] - frames[i - 1].centroid3D[1],
        frames[i].centroid3D[2] - frames[i - 1].centroid3D[2]
      );
    }
  }

  const durationSec =
    frames.length > 1 ? Math.max(0.1, frames[frames.length - 1].timestamp - frames[0].timestamp) : 0;

  return {
    gridWidth,
    gridHeight,
    captureFps,
    frames,
    totalDistance3D,
    peakSpeed3D,
    durationSec,
    source,
  };
}

/**
 * Generates a realistic synthetic 3D Motion Track demo scene (steady studio room point cloud +
 * 30-frame 10 FPS bouncing/arcing metallic sphere traveling across 3D depth space) so users
 * without a camera or testing indoors can experience 3D motion tracking immediately.
 */
export function generateSyntheticMotionTrackDemo(depthScale = 1.05): {
  bgWidth: number;
  bgHeight: number;
  bgRgb: Uint8ClampedArray;
  bgDepth: Float32Array;
  motionTrack: MotionTrackData;
} {
  const bgW = 320;
  const bgH = 240;
  const bgRgb = new Uint8ClampedArray(bgW * bgH * 3);
  const bgDepth = new Float32Array(bgW * bgH);

  // Architectural studio room backdrop (floor plane + back wall + side plinth)
  for (let y = 0; y < bgH; y++) {
    const ny = y / (bgH - 1);
    for (let x = 0; x < bgW; x++) {
      const nx = x / (bgW - 1);
      const i = y * bgW + x;
      const p = i * 3;
      const isFloor = ny > 0.56;
      const checker = ((Math.floor(nx * 14) + Math.floor(ny * 10)) & 1) === 0;

      if (isFloor) {
        const floorT = (ny - 0.56) / 0.44;
        bgDepth[i] = 0.24 + floorT * 0.48;
        const shade = checker ? 64 : 52;
        bgRgb[p] = shade + Math.round(floorT * 18);
        bgRgb[p + 1] = shade + 6 + Math.round(floorT * 20);
        bgRgb[p + 2] = shade + 14 + Math.round(floorT * 24);
      } else {
        // Slanted studio back wall + subtle corner depth
        const wallDepth = 0.22 + (1 - Math.abs(nx - 0.5) * 2) * 0.06;
        bgDepth[i] = wallDepth;
        const grad = Math.round(34 + (1 - ny) * 24);
        bgRgb[p] = grad;
        bgRgb[p + 1] = grad + 7;
        bgRgb[p + 2] = grad + 18;
      }
    }
  }

  // 30 frames at 10 FPS (3.0 seconds) of a sculpted bright-orange/cyan sphere arcing through 3D space
  const trackW = 200;
  const trackH = 150;
  const frameCount = 30;
  const rawFrames: {
    timestamp: number;
    rgb: Uint8ClampedArray;
    calibratedDepth: Float32Array;
    fgMask: Uint8Array;
    bbox2D: [number, number, number, number];
    fgPixelCount: number;
  }[] = [];

  for (let fi = 0; fi < frameCount; fi++) {
    const u = fi / (frameCount - 1);
    const t = fi * 0.1; // exact 10 FPS

    // Arc across X (0.14 -> 0.86), double bounce on Y, sweeping closer then deeper in Z!
    const cxNorm = 0.14 + u * 0.72;
    const bounce = Math.abs(Math.sin(u * Math.PI * 2.0));
    const cyNorm = 0.68 - bounce * 0.40;
    const baseDepth = 0.52 + Math.sin(u * Math.PI) * 0.34;
    const radiusPx = Math.round(13 + baseDepth * 13);

    const cx = cxNorm * (trackW - 1);
    const cy = cyNorm * (trackH - 1);

    const rgb = new Uint8ClampedArray(trackW * trackH * 3);
    const calDepth = new Float32Array(trackW * trackH);
    const fgMask = new Uint8Array(trackW * trackH);

    let minX = trackW;
    let minY = trackH;
    let maxX = 0;
    let maxY = 0;
    let fgCount = 0;

    for (let y = 0; y < trackH; y++) {
      const srcY = Math.min(bgH - 1, Math.round((y / (trackH - 1)) * (bgH - 1)));
      for (let x = 0; x < trackW; x++) {
        const srcX = Math.min(bgW - 1, Math.round((x / (trackW - 1)) * (bgW - 1)));
        const idx = y * trackW + x;
        const bgIdx = srcY * bgW + srcX;
        const p = idx * 3;
        const bp = bgIdx * 3;

        rgb[p] = bgRgb[bp];
        rgb[p + 1] = bgRgb[bp + 1];
        rgb[p + 2] = bgRgb[bp + 2];
        calDepth[idx] = bgDepth[bgIdx];

        const dx = (x - cx) / radiusPx;
        const dy = (y - cy) / radiusPx;
        const r2 = dx * dx + dy * dy;
        if (r2 <= 1.0) {
          const nz = Math.sqrt(Math.max(0, 1 - r2));
          fgMask[idx] = 1;
          fgCount++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          calDepth[idx] = Math.min(1.05, baseDepth + nz * 0.14);

          // Studio-lit vibrant coral/amber sports ball shading
          const ndl = Math.max(0.18, -dx * 0.42 - dy * 0.55 + nz * 0.72);
          const spec = Math.pow(Math.max(0, -dx * 0.25 - dy * 0.45 + nz * 0.85), 14);
          rgb[p] = Math.min(255, Math.round((235 * ndl + 180 * spec)));
          rgb[p + 1] = Math.min(255, Math.round((95 * ndl + 170 * spec)));
          rgb[p + 2] = Math.min(255, Math.round((46 * ndl + 150 * spec)));
        }
      }
    }

    rawFrames.push({
      timestamp: t,
      rgb,
      calibratedDepth: calDepth,
      fgMask,
      bbox2D: [minX, minY, maxX, maxY],
      fgPixelCount: fgCount,
    });
  }

  const motionTrack = finalizeMotionTrackData(
    rawFrames,
    trackW,
    trackH,
    depthScale,
    10,
    'synthetic'
  );

  return {
    bgWidth: bgW,
    bgHeight: bgH,
    bgRgb,
    bgDepth,
    motionTrack,
  };
}

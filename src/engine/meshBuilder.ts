import type { DepthFrame, ReconstructionSettings } from '../types/studio';
import { diffuseDepthMap, snapDepthToColorSilhouettes } from './depthEngine';

export interface BuiltGeometryData {
  width: number;
  height: number;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  colors: Float32Array;
  depthColors: Float32Array;
  indices: Uint32Array;
  pointCount: number;
  triangleCount: number;
  diffusedDepth: Float32Array;
}

/**
 * Maps a normalized depth value t in [0, 1] to a clean perceptual studio colormap
 * (deep indigo -> cobalt -> cyan -> warm amber highlight for closest surfaces).
 */
export function sampleDepthColormap(t: number, out: Float32Array, offset: number): void {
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

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Computes a horizontal row-wise lower depth envelope using a fast sliding-window minimum.
 * Desks/tables slope vertically (y) but remain level horizontally (x), isolating standing
 * objects (like a can on a desk) down to their contact base without swallowing the desk.
 */
function computeRowBackgroundEnvelope(
  zArr: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  const out = new Float32Array(width * height);
  const deq = new Int32Array(width);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let head = 0;
    let tail = 0;

    const initEnd = Math.min(width - 1, radius);
    for (let x = 0; x <= initEnd; x++) {
      const val = zArr[row + x];
      while (tail > head && zArr[row + deq[tail - 1]] >= val) tail--;
      deq[tail++] = x;
    }

    for (let x = 0; x < width; x++) {
      const addX = x + radius;
      if (addX > initEnd && addX < width) {
        const val = zArr[row + addX];
        while (tail > head && zArr[row + deq[tail - 1]] >= val) tail--;
        deq[tail++] = addX;
      }
      const minValidX = x - radius;
      while (head < tail && deq[head] < minValidX) head++;
      out[row + x] = zArr[row + deq[head]];
    }
  }

  const smoothed = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const ym2 = Math.max(0, y - 2);
    const ym1 = Math.max(0, y - 1);
    const yp1 = Math.min(height - 1, y + 1);
    const yp2 = Math.min(height - 1, y + 2);
    for (let x = 0; x < width; x++) {
      smoothed[y * width + x] =
        (out[ym2 * width + x] +
          out[ym1 * width + x] * 2 +
          out[y * width + x] * 3 +
          out[yp1 * width + x] * 2 +
          out[yp2 * width + x]) /
        9;
    }
  }

  return smoothed;
}

/**
 * Cleans the binary foreground mask with morphological closing (fills interior pinholes)
 * and removes tiny noisy isolated speckles so objects stay 100% solid with smooth silhouettes.
 */
function cleanForegroundMask(mask: Uint8Array, width: number, height: number): void {
  const n = width * height;
  const tmp = new Uint8Array(n);

  // 1. Morphological close: Dilate (radius 1) -> Erode (radius 1) to seal any tiny pinholes
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      if (
        mask[i] ||
        mask[i - 1] ||
        mask[i + 1] ||
        mask[i - width] ||
        mask[i + width]
      ) {
        tmp[i] = 1;
      }
    }
  }
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      mask[i] =
        tmp[i] && tmp[i - 1] && tmp[i + 1] && tmp[i - width] && tmp[i + width] ? 1 : 0;
    }
  }

  // 2. Remove tiny noisy foreground speckles (< 36 pixels) so textured desks never spawn stray patches
  const visited = new Uint8Array(n);
  const compQueue = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (mask[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    compQueue[tail++] = i;
    visited[i] = 1;

    while (head < tail) {
      const cur = compQueue[head++];
      const cx = cur % width;
      const cy = (cur - cx) / width;
      if (cx > 0 && mask[cur - 1] && !visited[cur - 1]) {
        visited[cur - 1] = 1;
        compQueue[tail++] = cur - 1;
      }
      if (cx < width - 1 && mask[cur + 1] && !visited[cur + 1]) {
        visited[cur + 1] = 1;
        compQueue[tail++] = cur + 1;
      }
      if (cy > 0 && mask[cur - width] && !visited[cur - width]) {
        visited[cur - width] = 1;
        compQueue[tail++] = cur - width;
      }
      if (cy < height - 1 && mask[cur + width] && !visited[cur + width]) {
        visited[cur + width] = 1;
        compQueue[tail++] = cur + width;
      }
    }

    if (tail < 36) {
      for (let k = 0; k < tail; k++) {
        mask[compQueue[k]] = 0;
      }
    }
  }
}

/**
 * Builds 3D vertex positions, perspective-unprojected depth coordinates,
 * discontinuity-culled triangle indices, optional silhouette sharpening + auto-generated
 * volumetric object backsides + clean occluded background continuation, smooth normals,
 * and vertex colors for both Three.js rendering and OBJ/PLY export.
 */
export function buildDepthGeometryData(
  frame: DepthFrame,
  settings: Pick<
    ReconstructionSettings,
    | 'depthScale'
    | 'diffusionPasses'
    | 'edgeThreshold'
    | 'invertDepth'
    | 'autoBackside'
    | 'backsideDepth'
  >,
  linearColors = true
): BuiltGeometryData {
  const { width, height, rgb, rawDepth } = frame;
  const baseCount = width * height;
  const useAutoBackside = Boolean(settings.autoBackside);
  const backsideScale = Math.max(0.2, Math.min(1.6, settings.backsideDepth ?? 0.85));

  const diffusedRaw = diffuseDepthMap(
    rawDepth,
    rgb,
    width,
    height,
    settings.diffusionPasses
  );

  // Snap bloated AI depth halos & blurry multi-pixel silhouette ramps cleanly to exact RGB edges
  const diffusedDepth = snapDepthToColorSilhouettes(
    diffusedRaw,
    rgb,
    width,
    height,
    useAutoBackside ? 2 : 1
  );

  const aspect = width / Math.max(1, height);
  const worldH = 2.6;
  const worldW = worldH * aspect;
  const dxWorld = worldW / Math.max(1, width - 1);
  const dyWorld = worldH / Math.max(1, height - 1);
  const zAmplitude = settings.depthScale * 1.45;
  const focalFactor = 0.18;

  const frontX = new Float32Array(baseCount);
  const frontY = new Float32Array(baseCount);
  const frontZ = new Float32Array(baseCount);
  const frontD = new Float32Array(baseCount);
  const frontU = new Float32Array(baseCount);
  const frontV = new Float32Array(baseCount);

  for (let y = 0; y < height; y++) {
    const vNorm = y / Math.max(1, height - 1);
    const pyBase = (0.5 - vNorm) * worldH;

    for (let x = 0; x < width; x++) {
      const uNorm = x / Math.max(1, width - 1);
      const pxBase = (uNorm - 0.5) * worldW;

      const idx = y * width + x;
      let d = diffusedDepth[idx];
      if (settings.invertDepth) d = 1 - d;

      const z = (d - 0.45) * zAmplitude;
      const perspScale = 1 - (d - 0.5) * focalFactor * Math.min(1.4, settings.depthScale);

      frontX[idx] = pxBase * perspScale;
      frontY[idx] = pyBase * perspScale;
      frontZ[idx] = z;
      frontD[idx] = d;
      frontU[idx] = uNorm;
      frontV[idx] = 1 - vNorm;
    }
  }

  // Scale-invariant silhouette cut thresholds (safe against interior craters thanks to RGB silhouette snapping)
  const tearLimit = settings.edgeThreshold * Math.max(0.35, zAmplitude);
  const cliffThreshold = Math.max(0.07, tearLimit * 0.58);
  const xyStep = 0.5 * (dxWorld + dyWorld);
  const slopeScale = Math.max(0.5, Math.min(2.2, settings.edgeThreshold / 0.16));
  const minTriNz = Math.max(0.16, Math.min(0.35, 0.24 / Math.sqrt(slopeScale))); // ~76 deg grazing wall cut

  const triList: number[] = [];
  const edgeConnected = (a: number, b: number) => Math.abs(frontZ[a] - frontZ[b]) <= tearLimit;

  // Dynamic extra vertices for auto-generated volumetric object backsides + clean occluded background
  const extraPos: number[] = [];
  const extraUvs: number[] = [];
  const extraSrgb: number[] = [];
  const extraDepthVal: number[] = [];

  // Step 1: Identify every silhouette cut triangle on the front surface FIRST
  // so foreground detection & occluded background fill align 1-to-1 with every mesh cut!
  const isBaseFrontTriValid = (a: number, b: number, c: number): boolean => {
    if (
      Math.abs(frontZ[a] - frontZ[b]) > tearLimit ||
      Math.abs(frontZ[a] - frontZ[c]) > tearLimit ||
      Math.abs(frontZ[b] - frontZ[c]) > tearLimit
    ) {
      return false;
    }
    const abx = frontX[b] - frontX[a];
    const aby = frontY[b] - frontY[a];
    const abz = frontZ[b] - frontZ[a];
    const acx = frontX[c] - frontX[a];
    const acy = frontY[c] - frontY[a];
    const acz = frontZ[c] - frontZ[a];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const len = Math.hypot(nx, ny, nz);
    return len > 1e-9 && Math.abs(nz) / len >= minTriNz;
  };

  const isCutPixel = new Uint8Array(baseCount);
  for (let y = 0; y < height - 1; y++) {
    for (let x = 0; x < width - 1; x++) {
      const i00 = y * width + x;
      const i10 = i00 + 1;
      const i01 = i00 + width;
      const i11 = i01 + 1;

      if (!isBaseFrontTriValid(i00, i01, i10)) {
        isCutPixel[i00] = 1;
        isCutPixel[i01] = 1;
        isCutPixel[i10] = 1;
      }
      if (!isBaseFrontTriValid(i10, i01, i11)) {
        isCutPixel[i10] = 1;
        isCutPixel[i01] = 1;
        isCutPixel[i11] = 1;
      }
    }
  }

  // Step 2: Cut-driven foreground object detection + halo-tail trimming
  // Every standing foreground object separated by a silhouette cut gets BOTH a solid backside
  // AND a silky-smooth plane-continued background behind it (zero bust-shaped wall projection!).
  const isFgObj = new Uint8Array(baseCount);
  const bgInpaintMask = new Uint8Array(baseCount);
  let fgPixelCount = 0;
  let rowBg: Float32Array | null = null;

  if (useAutoBackside && width >= 16 && height >= 16) {
    rowBg = computeRowBackgroundEnvelope(
      frontZ,
      width,
      height,
      Math.max(14, Math.round(width * 0.33))
    );

    const queue = new Int32Array(baseCount);
    let qHead = 0;
    let qTail = 0;

    const seedElevMin = Math.max(0.05, cliffThreshold * 0.45);
    const growElevMin = Math.max(0.03, cliffThreshold * 0.28);
    const cutDropMin = Math.max(0.038, xyStep * 2.4);
    const ramp3Thresh = Math.max(cliffThreshold * 1.05, xyStep * 3 * 3.4 * slopeScale);

    for (let y = 2; y < height - 2; y++) {
      for (let x = 2; x < width - 2; x++) {
        const idx = y * width + x;
        const zC = frontZ[idx];
        const elev = zC - rowBg[idx];
        if (elev < seedElevMin) continue;

        const minNbZ = Math.min(
          frontZ[idx - 1],
          frontZ[idx + 1],
          frontZ[idx - width],
          frontZ[idx + width]
        );
        const onFgSideOfCut = isCutPixel[idx] === 1 && zC - minNbZ > cutDropMin;
        const hasCliff =
          onFgSideOfCut ||
          zC - minNbZ > cliffThreshold * 0.85 ||
          (x >= 3 && x < width - 3 && y >= 3 && y < height - 3 &&
            (zC - frontZ[idx - 3] > ramp3Thresh ||
              zC - frontZ[idx + 3] > ramp3Thresh ||
              zC - frontZ[idx - width * 3] > ramp3Thresh ||
              zC - frontZ[idx + width * 3] > ramp3Thresh));

        if (hasCliff && isFgObj[idx] === 0) {
          isFgObj[idx] = 1;
          queue[qTail++] = idx;
        }
      }
    }

    const maxGrowStep = Math.min(cliffThreshold * 0.95, xyStep * 4.2 * slopeScale);
    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % width;
      const cy = (cur - cx) / width;
      const zC = frontZ[cur];

      if (cx > 0) {
        const nb = cur - 1;
        if (isFgObj[nb] === 0 && Math.abs(frontZ[nb] - zC) <= maxGrowStep && frontZ[nb] - rowBg[nb] >= growElevMin) {
          isFgObj[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cx < width - 1) {
        const nb = cur + 1;
        if (isFgObj[nb] === 0 && Math.abs(frontZ[nb] - zC) <= maxGrowStep && frontZ[nb] - rowBg[nb] >= growElevMin) {
          isFgObj[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cy > 0) {
        const nb = cur - width;
        if (isFgObj[nb] === 0 && Math.abs(frontZ[nb] - zC) <= maxGrowStep && frontZ[nb] - rowBg[nb] >= growElevMin) {
          isFgObj[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cy < height - 1) {
        const nb = cur + width;
        if (isFgObj[nb] === 0 && Math.abs(frontZ[nb] - zC) <= maxGrowStep && frontZ[nb] - rowBg[nb] >= growElevMin) {
          isFgObj[nb] = 1;
          queue[qTail++] = nb;
        }
      }
    }

    if (qTail >= 24) {
      cleanForegroundMask(isFgObj, width, height);

      // Trim backward-sloping AI depth-blur halo tails off foreground rims so the object's
      // side profile is razor-clean with ZERO horizontal spikes sticking off the back edge!
      const trimDrop = Math.max(0.026, cliffThreshold * 0.32);
      const fgTmp = new Uint8Array(isFgObj);
      for (let pass = 0; pass < 2; pass++) {
        fgTmp.set(isFgObj);
        for (let y = 1; y < height - 1; y++) {
          const row = y * width;
          for (let x = 1; x < width - 1; x++) {
            const idx = row + x;
            if (isFgObj[idx] === 0) continue;
            const nL = isFgObj[idx - 1];
            const nR = isFgObj[idx + 1];
            const nU = isFgObj[idx - width];
            const nD = isFgObj[idx + width];
            if (nL && nR && nU && nD) continue; // strict interior pixel

            const fgNbs = nL + nR + nU + nD;
            if (fgNbs <= 1) {
              fgTmp[idx] = 0;
              continue;
            }

            let maxFgZ = frontZ[idx];
            if (nL && frontZ[idx - 1] > maxFgZ) maxFgZ = frontZ[idx - 1];
            if (nR && frontZ[idx + 1] > maxFgZ) maxFgZ = frontZ[idx + 1];
            if (nU && frontZ[idx - width] > maxFgZ) maxFgZ = frontZ[idx - width];
            if (nD && frontZ[idx + width] > maxFgZ) maxFgZ = frontZ[idx + width];

            if (maxFgZ - frontZ[idx] > trimDrop || (isCutPixel[idx] === 1 && maxFgZ - frontZ[idx] > trimDrop * 0.55)) {
              fgTmp[idx] = 0;
            }
          }
        }
        isFgObj.set(fgTmp);
      }

      for (let i = 0; i < baseCount; i++) {
        if (isFgObj[i] === 1) fgPixelCount++;
      }
    } else {
      isFgObj.fill(0);
    }

    // Step 2b: Build halo-cleared background inpaint mask BEFORE emitting front triangles!
    // Expands past the entire 5-7px AI depth-transition halo on cliff-separated rims so the wall
    // seam lands on 100% pure flat background (erasing wall spikes & object-shaped halo ridges).
    if (fgPixelCount >= 24) {
      const dilateDist = new Int16Array(baseCount);
      dilateDist.fill(-1);
      let dHead = 0;
      let dTail = 0;
      const cliffEdgeDrop = Math.max(0.032, cliffThreshold * 0.42);

      for (let i = 0; i < baseCount; i++) {
        const isCutElevated = isCutPixel[i] === 1 && frontZ[i] - rowBg[i] > 0.022;
        if (isFgObj[i] === 1 || isCutElevated) {
          bgInpaintMask[i] = 1;
        }
      }

      // Seed halo dilation ONLY from cut pixels and cliff-bordered foreground pixels
      // (preserves smooth contact lines where a base/pedestal rests flush on a table!)
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (bgInpaintMask[i] === 0) continue;
          const touchesOutside =
            bgInpaintMask[i - 1] === 0 ||
            bgInpaintMask[i + 1] === 0 ||
            bgInpaintMask[i - width] === 0 ||
            bgInpaintMask[i + width] === 0;
          if (!touchesOutside) continue;

          const minNbZ = Math.min(
            frontZ[i - 1],
            frontZ[i + 1],
            frontZ[i - width],
            frontZ[i + width]
          );
          if (isCutPixel[i] === 1 || frontZ[i] - minNbZ > cliffEdgeDrop || frontZ[i] - rowBg[i] > cliffThreshold * 0.75) {
            dilateDist[i] = 0;
            queue[dTail++] = i;
          }
        }
      }

      const bgEnv = rowBg;
      const bgHaloPad = Math.max(4, Math.min(8, Math.round(Math.min(width, height) * 0.016)));
      while (dHead < dTail) {
        const cur = queue[dHead++];
        const dist = dilateDist[cur];
        if (dist >= bgHaloPad) continue;
        const cx = cur % width;
        const cy = (cur - cx) / width;

        const tryDilate = (nb: number) => {
          if (dilateDist[nb] >= 0 || bgInpaintMask[nb] === 1) return;
          // Stop if we hit a separate non-cut foreground object
          if (isFgObj[nb] === 0 && isCutPixel[nb] === 0 && frontZ[nb] - bgEnv[nb] > cliffThreshold * 1.15) {
            return;
          }
          bgInpaintMask[nb] = 1;
          dilateDist[nb] = dist + 1;
          queue[dTail++] = nb;
        };

        if (cx > 0) tryDilate(cur - 1);
        if (cx < width - 1) tryDilate(cur + 1);
        if (cy > 0) tryDilate(cur - width);
        if (cy < height - 1) tryDilate(cur + width);
      }

      // 1-pass morphological close on bgInpaintMask so tiny 1-2px wall islands aren't trapped in the halo
      const maskTmp = new Uint8Array(bgInpaintMask);
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (bgInpaintMask[i] === 0) {
            const cnt =
              bgInpaintMask[i - 1] +
              bgInpaintMask[i + 1] +
              bgInpaintMask[i - width] +
              bgInpaintMask[i + width];
            if (cnt >= 3) maskTmp[i] = 1;
          }
        }
      }
      bgInpaintMask.set(maskTmp);
    }
  }

  // Step 3: Emit clean front-surface triangles (zero stretching across silhouettes, zero wall halo teeth!)
  const isFrontTriValid = (a: number, b: number, c: number): boolean => {
    if (!isBaseFrontTriValid(a, b, c)) return false;
    if (fgPixelCount > 0) {
      // Suppress background-side halo collar pixels — Step 4.7 replaces them with a seamless smooth wall!
      if (
        (bgInpaintMask[a] === 1 && isFgObj[a] === 0) ||
        (bgInpaintMask[b] === 1 && isFgObj[b] === 0) ||
        (bgInpaintMask[c] === 1 && isFgObj[c] === 0)
      ) {
        return false;
      }
      const boundaryCut = Math.max(0.026, cliffThreshold * 0.28);
      if (
        (isFgObj[a] !== isFgObj[b] && Math.abs(frontZ[a] - frontZ[b]) > boundaryCut) ||
        (isFgObj[a] !== isFgObj[c] && Math.abs(frontZ[a] - frontZ[c]) > boundaryCut) ||
        (isFgObj[b] !== isFgObj[c] && Math.abs(frontZ[b] - frontZ[c]) > boundaryCut)
      ) {
        return false;
      }
    }
    return true;
  };

  for (let y = 0; y < height - 1; y++) {
    for (let x = 0; x < width - 1; x++) {
      const i00 = y * width + x;
      const i10 = i00 + 1;
      const i01 = i00 + width;
      const i11 = i01 + 1;

      if (isFrontTriValid(i00, i01, i10)) {
        triList.push(i00, i01, i10);
      }

      if (isFrontTriValid(i10, i01, i11)) {
        triList.push(i10, i01, i11);
      }
    }
  }

  // Remove tiny disconnected mid-air transition shards hovering between foreground objects and background
  if (fgPixelCount > 0 && triList.length >= 9) {
    const parent = new Int32Array(baseCount);
    const compSize = new Int32Array(baseCount);
    for (let i = 0; i < baseCount; i++) {
      parent[i] = i;
      compSize[i] = 1;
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
    for (let t = 0; t < triList.length; t += 3) {
      const a = triList[t];
      const b = triList[t + 1];
      const c = triList[t + 2];
      union(a, b);
      union(b, c);
    }
    const minShardVerts = Math.max(24, Math.round(baseCount * 0.00035));
    let writePtr = 0;
    for (let t = 0; t < triList.length; t += 3) {
      const a = triList[t];
      if (compSize[findRoot(a)] >= minShardVerts) {
        triList[writePtr++] = a;
        triList[writePtr++] = triList[t + 1];
        triList[writePtr++] = triList[t + 2];
      }
    }
    triList.length = writePtr;
  }

  // Step 4: Build solid volumetric backsides + smooth plane-continued background behind occluded objects
  if (useAutoBackside && fgPixelCount >= 24 && rowBg) {
    // 1. Chamfer Euclidean Distance Transform to nearest object boundary / internal depth cliff
    const INF = 1e6;
    const distPx = new Float32Array(baseCount);
    distPx.fill(INF);

    const sameObjEdge = (a: number, b: number) =>
      isFgObj[a] === 1 && isFgObj[b] === 1 && edgeConnected(a, b);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (isFgObj[idx] === 0) {
          distPx[idx] = 0;
          continue;
        }
        const atEdge =
          x === 0 ||
          x === width - 1 ||
          y === 0 ||
          y === height - 1 ||
          !sameObjEdge(idx, idx - 1) ||
          !sameObjEdge(idx, idx + 1) ||
          !sameObjEdge(idx, idx - width) ||
          !sameObjEdge(idx, idx + width);
        if (atEdge) {
          distPx[idx] = 0;
        }
      }
    }

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = y * width + x;
        if (distPx[idx] === 0) continue;
        let best = distPx[idx];
        if (sameObjEdge(idx, idx - 1)) best = Math.min(best, distPx[idx - 1] + 1);
        if (sameObjEdge(idx, idx - width)) best = Math.min(best, distPx[idx - width] + 1);
        if (sameObjEdge(idx, idx - width - 1)) best = Math.min(best, distPx[idx - width - 1] + 1.414);
        if (sameObjEdge(idx, idx - width + 1)) best = Math.min(best, distPx[idx - width + 1] + 1.414);
        distPx[idx] = best;
      }
    }

    for (let y = height - 2; y >= 1; y--) {
      for (let x = width - 2; x >= 1; x--) {
        const idx = y * width + x;
        if (distPx[idx] === 0) continue;
        let best = distPx[idx];
        if (sameObjEdge(idx, idx + 1)) best = Math.min(best, distPx[idx + 1] + 1);
        if (sameObjEdge(idx, idx + width)) best = Math.min(best, distPx[idx + width] + 1);
        if (sameObjEdge(idx, idx + width + 1)) best = Math.min(best, distPx[idx + width + 1] + 1.414);
        if (sameObjEdge(idx, idx + width - 1)) best = Math.min(best, distPx[idx + width - 1] + 1.414);
        distPx[idx] = best;
      }
    }

    // 2. Local horizontal cross-section half-width for authentic cylindrical/ellipsoidal roundness
    const halfWidthPx = new Float32Array(baseCount);
    for (let y = 0; y < height; y++) {
      let x = 0;
      while (x < width) {
        if (isFgObj[y * width + x] === 0) {
          x++;
          continue;
        }
        let endX = x;
        while (endX + 1 < width && sameObjEdge(y * width + endX, y * width + endX + 1)) {
          endX++;
        }
        const halfW = Math.max(1, (endX - x + 1) * 0.5);
        for (let rx = x; rx <= endX; rx++) {
          halfWidthPx[y * width + rx] = halfW;
        }
        x = endX + 1;
      }
    }

    // 3. Compute silky-smooth rounded backside thickness
    const pixelStepWorld = 0.5 * (dxWorld + dyWorld);
    const maxObjectRadius = Math.min(worldW, worldH) * 0.24;
    const thickness = new Float32Array(baseCount);

    for (let i = 0; i < baseCount; i++) {
      if (isFgObj[i] === 0 || distPx[i] <= 0.01) continue;
      const dWorld = distPx[i] * pixelStepWorld;
      const localR = Math.min(maxObjectRadius, Math.max(dWorld, halfWidthPx[i] * dxWorld));
      const clampedD = Math.min(dWorld, localR);
      const dome = Math.sqrt(Math.max(0, clampedD * (2 * localR - clampedD)));
      thickness[i] = dome * backsideScale;
    }

    const smoothThick = new Float32Array(thickness);
    for (let pass = 0; pass < 3; pass++) {
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const idx = row + x;
          if (isFgObj[idx] === 0 || distPx[idx] <= 0.5) continue;
          let sum = thickness[idx] * 2;
          let cnt = 2;
          if (sameObjEdge(idx, idx - 1)) { sum += thickness[idx - 1]; cnt++; }
          if (sameObjEdge(idx, idx + 1)) { sum += thickness[idx + 1]; cnt++; }
          if (sameObjEdge(idx, idx - width)) { sum += thickness[idx - width]; cnt++; }
          if (sameObjEdge(idx, idx + width)) { sum += thickness[idx + width]; cnt++; }
          smoothThick[idx] = sum / cnt;
        }
      }
      thickness.set(smoothThick);
    }

    // 4. Masked smooth ambient wrap color for the backside (clean object material, no mirrored front labels)
    const backR = new Float32Array(baseCount);
    const backG = new Float32Array(baseCount);
    const backB = new Float32Array(baseCount);
    for (let i = 0; i < baseCount; i++) {
      if (isFgObj[i] === 0) continue;
      const p3 = i * 3;
      backR[i] = rgb[p3] / 255;
      backG[i] = rgb[p3 + 1] / 255;
      backB[i] = rgb[p3 + 2] / 255;
    }

    const tmpR = new Float32Array(backR);
    const tmpG = new Float32Array(backG);
    const tmpB = new Float32Array(backB);
    for (let pass = 0; pass < 5; pass++) {
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const idx = row + x;
          if (isFgObj[idx] === 0) continue;
          let sR = backR[idx], sG = backG[idx], sB = backB[idx], cnt = 1;
          if (sameObjEdge(idx, idx - 1)) { sR += backR[idx - 1]; sG += backG[idx - 1]; sB += backB[idx - 1]; cnt++; }
          if (sameObjEdge(idx, idx + 1)) { sR += backR[idx + 1]; sG += backG[idx + 1]; sB += backB[idx + 1]; cnt++; }
          if (sameObjEdge(idx, idx - width)) { sR += backR[idx - width]; sG += backG[idx - width]; sB += backB[idx - width]; cnt++; }
          if (sameObjEdge(idx, idx + width)) { sR += backR[idx + width]; sG += backG[idx + width]; sB += backB[idx + width]; cnt++; }
          tmpR[idx] = sR / cnt;
          tmpG[idx] = sG / cnt;
          tmpB[idx] = sB / cnt;
        }
      }
      backR.set(tmpR);
      backG.set(tmpG);
      backB.set(tmpB);
    }

    // 5. Smooth Planar + Multigrid Harmonic Background Continuation:
    // Assumes any occluded background behind a foreground object continues smoothly from the
    // surrounding visible wall/surface — zero object-shaped silhouette dent or projection!
    const bgZ = new Float32Array(frontZ);
    const bgR = new Float32Array(baseCount);
    const bgG = new Float32Array(baseCount);
    const bgB = new Float32Array(baseCount);
    for (let i = 0; i < baseCount; i++) {
      const p3 = i * 3;
      bgR[i] = rgb[p3] / 255;
      bgG[i] = rgb[p3 + 1] / 255;
      bgB[i] = rgb[p3 + 2] / 255;
    }

    // 5a. Per-component robust 2D plane fit + coarse-to-fine 4x multigrid harmonic residual for bgZ
    const invWm1 = 1 / Math.max(1, width - 1);
    const invHm1 = 1 / Math.max(1, height - 1);
    const compVisited = new Uint8Array(baseCount);
    const bfsQ = new Int32Array(baseCount);
    const ringDist = new Int16Array(baseCount);
    const ringQ = new Int32Array(baseCount);
    const allMaskPixels = new Int32Array(baseCount);
    let totalMaskPx = 0;

    const cw = Math.max(4, Math.ceil(width / 4));
    const ch = Math.max(4, Math.ceil(height / 4));
    const cRes = new Float32Array(cw * ch);
    const cFixed = new Uint8Array(cw * ch);
    const resField = new Float32Array(baseCount);

    for (let start = 0; start < baseCount; start++) {
      if (bgInpaintMask[start] === 0 || compVisited[start] === 1) continue;

      let qH = 0;
      let qT = 0;
      bfsQ[qT++] = start;
      compVisited[start] = 1;
      while (qH < qT) {
        const cur = bfsQ[qH++];
        allMaskPixels[totalMaskPx++] = cur;
        const cx = cur % width;
        const cy = (cur - cx) / width;
        if (cx > 0 && bgInpaintMask[cur - 1] === 1 && compVisited[cur - 1] === 0) {
          compVisited[cur - 1] = 1;
          bfsQ[qT++] = cur - 1;
        }
        if (cx < width - 1 && bgInpaintMask[cur + 1] === 1 && compVisited[cur + 1] === 0) {
          compVisited[cur + 1] = 1;
          bfsQ[qT++] = cur + 1;
        }
        if (cy > 0 && bgInpaintMask[cur - width] === 1 && compVisited[cur - width] === 0) {
          compVisited[cur - width] = 1;
          bfsQ[qT++] = cur - width;
        }
        if (cy < height - 1 && bgInpaintMask[cur + width] === 1 && compVisited[cur + width] === 0) {
          compVisited[cur + width] = 1;
          bfsQ[qT++] = cur + width;
        }
      }
      const compCount = qT;

      // Collect clean surrounding background ring (1..10px outside this occluded footprint)
      ringDist.fill(-1);
      let rH = 0;
      let rT = 0;
      for (let k = 0; k < compCount; k++) {
        const p = bfsQ[k];
        const px = p % width;
        const py = (p - px) / width;
        if (px > 0 && bgInpaintMask[p - 1] === 0 && ringDist[p - 1] < 0) {
          ringDist[p - 1] = 1;
          ringQ[rT++] = p - 1;
        }
        if (px < width - 1 && bgInpaintMask[p + 1] === 0 && ringDist[p + 1] < 0) {
          ringDist[p + 1] = 1;
          ringQ[rT++] = p + 1;
        }
        if (py > 0 && bgInpaintMask[p - width] === 0 && ringDist[p - width] < 0) {
          ringDist[p - width] = 1;
          ringQ[rT++] = p - width;
        }
        if (py < height - 1 && bgInpaintMask[p + width] === 0 && ringDist[p + width] < 0) {
          ringDist[p + width] = 1;
          ringQ[rT++] = p + width;
        }
      }
      while (rH < rT) {
        const cur = ringQ[rH++];
        const d = ringDist[cur];
        if (d >= 10) continue;
        const cx = cur % width;
        const cy = (cur - cx) / width;
        if (cx > 0 && bgInpaintMask[cur - 1] === 0 && ringDist[cur - 1] < 0) {
          ringDist[cur - 1] = d + 1;
          ringQ[rT++] = cur - 1;
        }
        if (cx < width - 1 && bgInpaintMask[cur + 1] === 0 && ringDist[cur + 1] < 0) {
          ringDist[cur + 1] = d + 1;
          ringQ[rT++] = cur + 1;
        }
        if (cy > 0 && bgInpaintMask[cur - width] === 0 && ringDist[cur - width] < 0) {
          ringDist[cur - width] = d + 1;
          ringQ[rT++] = cur - width;
        }
        if (cy < height - 1 && bgInpaintMask[cur + width] === 0 && ringDist[cur + width] < 0) {
          ringDist[cur + width] = d + 1;
          ringQ[rT++] = cur + width;
        }
      }

      // 2-pass robust Huber-weighted 2D plane fit z_plane(nx, ny) = pa*nx + pb*ny + pc
      let pa = 0;
      let pb = 0;
      let pc = 0;
      const fitPlanePass = (useHuber: boolean): boolean => {
        let sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sw = 0;
        let sxz = 0, syz = 0, sz = 0;
        for (let k = 0; k < rT; k++) {
          const p = ringQ[k];
          if (isCutPixel[p] === 1) continue;
          const px = p % width;
          const py = (p - px) / width;
          const nx = px * invWm1 - 0.5;
          const ny = py * invHm1 - 0.5;
          const z = frontZ[p];
          let w = ringDist[p] >= 2 ? 1.0 : 0.45;
          if (useHuber) {
            const err = z - (pa * nx + pb * ny + pc);
            w /= 1 + (err / 0.025) * (err / 0.025);
          }
          sxx += w * nx * nx;
          sxy += w * nx * ny;
          syy += w * ny * ny;
          sx += w * nx;
          sy += w * ny;
          sw += w;
          sxz += w * nx * z;
          syz += w * ny * z;
          sz += w * z;
        }
        if (sw < 6) return false;
        sxx += 1e-4 * sw;
        syy += 1e-4 * sw;
        const c00 = syy * sw - sy * sy;
        const c01 = -(sxy * sw - sy * sx);
        const c02 = sxy * sy - syy * sx;
        const c11 = sxx * sw - sx * sx;
        const c12 = -(sxx * sy - sxy * sx);
        const c22 = sxx * syy - sxy * sxy;
        const det = sxx * c00 + sxy * c01 + sx * c02;
        if (Math.abs(det) > 1e-10) {
          pa = (c00 * sxz + c01 * syz + c02 * sz) / det;
          pb = (c01 * sxz + c11 * syz + c12 * sz) / det;
          pc = (c02 * sxz + c12 * syz + c22 * sz) / det;
        } else {
          pa = 0;
          pb = 0;
          pc = sz / sw;
        }
        return true;
      };

      const hasPlane = fitPlanePass(false);
      if (hasPlane) {
        fitPlanePass(true);
      }

      if (!hasPlane) {
        for (let k = 0; k < compCount; k++) {
          const p = bfsQ[k];
          bgZ[p] = rowBg[p];
        }
        continue;
      }

      // Compute clean residual outside mask, solve smooth harmonic residual via 4x coarse-to-fine multigrid
      resField.fill(0);
      for (let k = 0; k < rT; k++) {
        const p = ringQ[k];
        const px = p % width;
        const py = (p - px) / width;
        const zP = pa * (px * invWm1 - 0.5) + pb * (py * invHm1 - 0.5) + pc;
        const rawRes = frontZ[p] - zP;
        // Clamp isolated outliers on boundary ring so no spike leaks into the smooth wall
        resField[p] = Math.max(-0.18, Math.min(0.18, rawRes));
      }

      // Build 4x coarse grid for instant global reach across wide objects (equivalent to ~800 full-res iters!)
      cRes.fill(0);
      cFixed.fill(0);
      for (let cy = 0; cy < ch; cy++) {
        const y0 = cy * 4;
        const y1 = Math.min(height, y0 + 4);
        for (let cx = 0; cx < cw; cx++) {
          const x0 = cx * 4;
          const x1 = Math.min(width, x0 + 4);
          let sum = 0;
          let cnt = 0;
          for (let py = y0; py < y1; py++) {
            const row = py * width;
            for (let px = x0; px < x1; px++) {
              const idx = row + px;
              if (bgInpaintMask[idx] === 0 && isCutPixel[idx] === 0) {
                const zP = pa * (px * invWm1 - 0.5) + pb * (py * invHm1 - 0.5) + pc;
                const rVal = Math.max(-0.18, Math.min(0.18, frontZ[idx] - zP));
                sum += rVal;
                cnt++;
              }
            }
          }
          const cIdx = cy * cw + cx;
          if (cnt > 0) {
            cFixed[cIdx] = 1;
            cRes[cIdx] = sum / cnt;
          }
        }
      }

      for (let iter = 0; iter < 56; iter++) {
        for (let cy = 0; cy < ch; cy++) {
          const ym = cy > 0 ? cy - 1 : 0;
          const yp = cy < ch - 1 ? cy + 1 : ch - 1;
          const row = cy * cw;
          for (let cx = 0; cx < cw; cx++) {
            const cIdx = row + cx;
            if (cFixed[cIdx] === 1) continue;
            const xm = cx > 0 ? cx - 1 : 0;
            const xp = cx < cw - 1 ? cx + 1 : cw - 1;
            cRes[cIdx] =
              0.25 * (cRes[row + xm] + cRes[row + xp] + cRes[ym * cw + cx] + cRes[yp * cw + cx]);
          }
        }
      }

      // Bilinearly upsample smooth coarse residual into every pixel of this component
      for (let k = 0; k < compCount; k++) {
        const p = bfsQ[k];
        const px = p % width;
        const py = (p - px) / width;
        const fxF = Math.max(0, Math.min(cw - 1, (px - 1.5) * 0.25));
        const fyF = Math.max(0, Math.min(ch - 1, (py - 1.5) * 0.25));
        const x0 = Math.floor(fxF);
        const y0 = Math.floor(fyF);
        const x1 = x0 + 1 < cw ? x0 + 1 : x0;
        const y1 = y0 + 1 < ch ? y0 + 1 : y0;
        const tx = fxF - x0;
        const ty = fyF - y0;
        const v00 = cRes[y0 * cw + x0];
        const v10 = cRes[y0 * cw + x1];
        const v01 = cRes[y1 * cw + x0];
        const v11 = cRes[y1 * cw + x1];
        resField[p] =
          (v00 + (v10 - v00) * tx) * (1 - ty) + (v01 + (v11 - v01) * tx) * ty;
      }

      // 12 full-res Gauss-Seidel passes strictly on component pixels for exact C1 seam continuity
      for (let iter = 0; iter < 12; iter++) {
        for (let k = 0; k < compCount; k++) {
          const p = bfsQ[k];
          const px = p % width;
          const py = (p - px) / width;
          const lIdx = px > 0 ? p - 1 : p;
          const rIdx = px < width - 1 ? p + 1 : p;
          const uIdx = py > 0 ? p - width : p;
          const dIdx = py < height - 1 ? p + width : p;
          resField[p] = 0.25 * (resField[lIdx] + resField[rIdx] + resField[uIdx] + resField[dIdx]);
        }
      }

      for (let k = 0; k < compCount; k++) {
        const p = bfsQ[k];
        const px = p % width;
        const py = (p - px) / width;
        const zP = pa * (px * invWm1 - 0.5) + pb * (py * invHm1 - 0.5) + pc;
        bgZ[p] = zP + resField[p];
      }
    }

    // 5b. Streak-free, structure-preserving background color continuation (bgR, bgG, bgB):
    // Samples clean 6px outward wall endpoints, applies edge-preserving vertical bilateral filtering
    // (silky smooth painted walls + razor-crisp horizontal wood trim/baseboards!), then runs
    // 12 passes of anisotropic edge-preserving 2D diffusion strictly over masked pixels.
    interface RowSpan {
      y: number;
      xStart: number;
      xEnd: number;
      hasL: boolean;
      hasR: boolean;
      lR: number; lG: number; lB: number;
      rR: number; rG: number; rB: number;
    }
    const rowSpans: RowSpan[] = [];
    const sampleCleanEndpoint = (
      row: number,
      startX: number,
      dir: -1 | 1
    ): [boolean, number, number, number] => {
      let sR = 0, sG = 0, sB = 0, cnt = 0;
      for (let step = 0; step < 8 && cnt < 5; step++) {
        const sx = startX + dir * step;
        if (sx < 0 || sx >= width) break;
        const idx = row + sx;
        if (bgInpaintMask[idx] === 1 || isCutPixel[idx] === 1) continue;
        sR += bgR[idx];
        sG += bgG[idx];
        sB += bgB[idx];
        cnt++;
      }
      if (cnt === 0) {
        if (startX >= 0 && startX < width && bgInpaintMask[row + startX] === 0) {
          const idx = row + startX;
          return [true, bgR[idx], bgG[idx], bgB[idx]];
        }
        return [false, 0, 0, 0];
      }
      return [true, sR / cnt, sG / cnt, sB / cnt];
    };

    for (let y = 0; y < height; y++) {
      const row = y * width;
      let x = 0;
      while (x < width) {
        if (bgInpaintMask[row + x] === 0) {
          x++;
          continue;
        }
        const xStart = x;
        while (x < width && bgInpaintMask[row + x] === 1) x++;
        const xEnd = x - 1;
        const [hasL, lR, lG, lB] =
          xStart > 0 ? sampleCleanEndpoint(row, xStart - 1, -1) : [false, 0, 0, 0];
        const [hasR, rR, rG, rB] =
          xEnd < width - 1 ? sampleCleanEndpoint(row, xEnd + 1, 1) : [false, 0, 0, 0];
        rowSpans.push({ y, xStart, xEnd, hasL, hasR, lR, lG, lB, rR, rG, rB });
      }
    }

    // Bilateral vertical smoothing of clean left/right wall endpoint colors (kills horizontal stripes
    // on uniform walls while preserving crisp horizontal architectural edges like baseboards!)
    const rowFirstSpan = new Int32Array(height);
    const rowSpanCount = new Int32Array(height);
    rowFirstSpan.fill(-1);
    for (let s = 0; s < rowSpans.length; s++) {
      const ry = rowSpans[s].y;
      if (rowFirstSpan[ry] < 0) rowFirstSpan[ry] = s;
      rowSpanCount[ry]++;
    }

    const inv2SigEp = 1 / (2 * 0.085 * 0.085);
    for (let s = 0; s < rowSpans.length; s++) {
      const sp = rowSpans[s];
      let fLR = sp.lR, fLG = sp.lG, fLB = sp.lB, wL = sp.hasL ? 1 : 0;
      let fRR = sp.rR, fRG = sp.rG, fRB = sp.rB, wR = sp.hasR ? 1 : 0;

      for (let dy = -3; dy <= 3; dy++) {
        if (dy === 0) continue;
        const ny = sp.y + dy;
        if (ny < 0 || ny >= height) continue;
        const first = rowFirstSpan[ny];
        const count = rowSpanCount[ny];
        if (first < 0) continue;
        for (let j = first; j < first + count; j++) {
          const nb = rowSpans[j];
          if (nb.xEnd < sp.xStart - 8 || nb.xStart > sp.xEnd + 8) continue;
          if (sp.hasL && nb.hasL) {
            const d2 =
              (nb.lR - sp.lR) * (nb.lR - sp.lR) +
              (nb.lG - sp.lG) * (nb.lG - sp.lG) +
              (nb.lB - sp.lB) * (nb.lB - sp.lB);
            const w = Math.exp(-d2 * inv2SigEp);
            fLR += nb.lR * w;
            fLG += nb.lG * w;
            fLB += nb.lB * w;
            wL += w;
          }
          if (sp.hasR && nb.hasR) {
            const d2 =
              (nb.rR - sp.rR) * (nb.rR - sp.rR) +
              (nb.rG - sp.rG) * (nb.rG - sp.rG) +
              (nb.rB - sp.rB) * (nb.rB - sp.rB);
            const w = Math.exp(-d2 * inv2SigEp);
            fRR += nb.rR * w;
            fRG += nb.rG * w;
            fRB += nb.rB * w;
            wR += w;
          }
        }
      }

      const lR = wL > 0 ? fLR / wL : 0;
      const lG = wL > 0 ? fLG / wL : 0;
      const lB = wL > 0 ? fLB / wL : 0;
      const rR = wR > 0 ? fRR / wR : 0;
      const rG = wR > 0 ? fRG / wR : 0;
      const rB = wR > 0 ? fRB / wR : 0;

      const row = sp.y * width;
      const spanLen = Math.max(1, sp.xEnd - sp.xStart + 2);
      for (let rx = sp.xStart; rx <= sp.xEnd; rx++) {
        const idx = row + rx;
        if (sp.hasL && sp.hasR) {
          const t = (rx - (sp.xStart - 1)) / spanLen;
          bgR[idx] = lR * (1 - t) + rR * t;
          bgG[idx] = lG * (1 - t) + rG * t;
          bgB[idx] = lB * (1 - t) + rB * t;
        } else if (sp.hasL) {
          bgR[idx] = lR;
          bgG[idx] = lG;
          bgB[idx] = lB;
        } else if (sp.hasR) {
          bgR[idx] = rR;
          bgG[idx] = rG;
          bgB[idx] = rB;
        }
      }
    }

    // 12-iteration anisotropic edge-preserving 2D color smoothing strictly over masked pixels
    const inv2SigV = 1 / (2 * 0.075 * 0.075);
    for (let iter = 0; iter < 12; iter++) {
      for (let k = 0; k < totalMaskPx; k++) {
        const idx = allMaskPixels[k];
        const px = idx % width;
        const py = (idx - px) / width;
        const rC = bgR[idx];
        const gC = bgG[idx];
        const bC = bgB[idx];

        let sR = rC * 0.5;
        let sG = gC * 0.5;
        let sB = bC * 0.5;
        let sW = 0.5;

        if (px > 0) {
          sR += bgR[idx - 1];
          sG += bgG[idx - 1];
          sB += bgB[idx - 1];
          sW += 1;
        }
        if (px < width - 1) {
          sR += bgR[idx + 1];
          sG += bgG[idx + 1];
          sB += bgB[idx + 1];
          sW += 1;
        }
        if (py > 0) {
          const u = idx - width;
          const d2 =
            (bgR[u] - rC) * (bgR[u] - rC) +
            (bgG[u] - gC) * (bgG[u] - gC) +
            (bgB[u] - bC) * (bgB[u] - bC);
          const wV = 0.65 * Math.exp(-d2 * inv2SigV);
          sR += bgR[u] * wV;
          sG += bgG[u] * wV;
          sB += bgB[u] * wV;
          sW += wV;
        }
        if (py < height - 1) {
          const d = idx + width;
          const d2 =
            (bgR[d] - rC) * (bgR[d] - rC) +
            (bgG[d] - gC) * (bgG[d] - gC) +
            (bgB[d] - bC) * (bgB[d] - bC);
          const wV = 0.65 * Math.exp(-d2 * inv2SigV);
          sR += bgR[d] * wV;
          sG += bgG[d] * wV;
          sB += bgB[d] * wV;
          sW += wV;
        }

        bgR[idx] = sR / sW;
        bgG[idx] = sG / sW;
        bgB[idx] = sB / sW;
      }
    }

    // 6. Allocate dedicated backside vertices strictly IN FRONT of the smooth wall (never denting the wall!)
    const backVid = new Int32Array(baseCount);
    backVid.fill(-1);

    for (let i = 0; i < baseCount; i++) {
      if (isFgObj[i] === 0) continue;

      let finalBackZ: number;
      if (distPx[i] <= 0.01) {
        finalBackZ = frontZ[i];
      } else {
        const desiredBackZ = frontZ[i] - thickness[i];
        const wallClearance = bgZ[i] + 0.012;
        if (frontZ[i] > wallClearance + 0.008) {
          finalBackZ = Math.min(
            frontZ[i] - Math.min(thickness[i], 0.012),
            Math.max(desiredBackZ, wallClearance)
          );
        } else {
          finalBackZ = Math.min(frontZ[i], Math.max(desiredBackZ, bgZ[i] + 0.004));
        }
      }

      const vid = baseCount + extraPos.length / 3;
      backVid[i] = vid;

      extraPos.push(frontX[i], frontY[i], finalBackZ);
      extraUvs.push(frontU[i], frontV[i]);
      extraSrgb.push(backR[i] * 0.88, backG[i] * 0.88, backB[i] * 0.88);
      extraDepthVal.push(Math.max(0.02, frontD[i] - thickness[i] / Math.max(0.4, zAmplitude)));
    }

    // Emit backside triangles with REVERSED winding so all normals point outward (-Z)
    for (let y = 0; y < height - 1; y++) {
      for (let x = 0; x < width - 1; x++) {
        const i00 = y * width + x;
        const i10 = i00 + 1;
        const i01 = i00 + width;
        const i11 = i01 + 1;

        const b00 = backVid[i00];
        const b10 = backVid[i10];
        const b01 = backVid[i01];
        const b11 = backVid[i11];

        if (
          b00 >= 0 &&
          b01 >= 0 &&
          b10 >= 0 &&
          edgeConnected(i00, i01) &&
          edgeConnected(i00, i10) &&
          edgeConnected(i01, i10)
        ) {
          triList.push(b00, b10, b01);
        }

        if (
          b10 >= 0 &&
          b01 >= 0 &&
          b11 >= 0 &&
          edgeConnected(i10, i01) &&
          edgeConnected(i10, i11) &&
          edgeConnected(i01, i11)
        ) {
          triList.push(b10, b11, b01);
        }
      }
    }

    // 7. Emit 100% smooth, flat, hole-free background continuation directly at pure `bgZ[i]`,
    // stitching cleanly onto the uncontaminated surrounding wall with zero object indentation!
    const bgVid = new Int32Array(baseCount);
    bgVid.fill(-1);

    for (let y = 0; y < height; y++) {
      const vNorm = y * invHm1;
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        if (bgInpaintMask[i] === 0) {
          bgVid[i] = i;
        } else {
          const zFloor = bgZ[i];
          const vid = baseCount + extraPos.length / 3;
          bgVid[i] = vid;
          const dBgNorm = Math.max(0, Math.min(1, zFloor / Math.max(0.35, zAmplitude) + 0.45));
          const perspScale = 1 - (dBgNorm - 0.5) * focalFactor * Math.min(1.4, settings.depthScale);
          const uNorm = x * invWm1;
          extraPos.push(
            (uNorm - 0.5) * worldW * perspScale,
            (0.5 - vNorm) * worldH * perspScale,
            zFloor
          );
          extraUvs.push(uNorm, 1 - vNorm);
          extraSrgb.push(bgR[i], bgG[i], bgB[i]);
          extraDepthVal.push(dBgNorm);
        }
      }
    }

    const bgTear = Math.max(tearLimit * 2.0, 0.30);
    const minBgNz = 0.08;
    const getPos = (vid: number, out: [number, number, number]) => {
      if (vid < baseCount) {
        out[0] = frontX[vid];
        out[1] = frontY[vid];
        out[2] = frontZ[vid];
      } else {
        const e3 = (vid - baseCount) * 3;
        out[0] = extraPos[e3];
        out[1] = extraPos[e3 + 1];
        out[2] = extraPos[e3 + 2];
      }
    };
    const pA: [number, number, number] = [0, 0, 0];
    const pB: [number, number, number] = [0, 0, 0];
    const pC: [number, number, number] = [0, 0, 0];

    const isBgTriValid = (a: number, b: number, c: number): boolean => {
      if (a < 0 || b < 0 || c < 0) return false;
      getPos(a, pA);
      getPos(b, pB);
      getPos(c, pC);
      if (
        Math.max(
          Math.abs(pA[2] - pB[2]),
          Math.abs(pA[2] - pC[2]),
          Math.abs(pB[2] - pC[2])
        ) > bgTear
      ) {
        return false;
      }
      const abx = pB[0] - pA[0];
      const aby = pB[1] - pA[1];
      const abz = pB[2] - pA[2];
      const acx = pC[0] - pA[0];
      const acy = pC[1] - pA[1];
      const acz = pC[2] - pA[2];
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const len = Math.hypot(nx, ny, nz);
      return len > 1e-9 && Math.abs(nz) / len >= minBgNz;
    };

    for (let y = 0; y < height - 1; y++) {
      for (let x = 0; x < width - 1; x++) {
        const i00 = y * width + x;
        const i10 = i00 + 1;
        const i01 = i00 + width;
        const i11 = i01 + 1;

        if (
          bgInpaintMask[i00] === 0 &&
          bgInpaintMask[i10] === 0 &&
          bgInpaintMask[i01] === 0 &&
          bgInpaintMask[i11] === 0
        ) {
          continue;
        }

        const g00 = bgVid[i00];
        const g10 = bgVid[i10];
        const g01 = bgVid[i01];
        const g11 = bgVid[i11];

        if (isBgTriValid(g00, g01, g10)) {
          triList.push(g00, g01, g10);
        }

        if (isBgTriValid(g10, g01, g11)) {
          triList.push(g10, g01, g11);
        }
      }
    }
  }

  // Assemble unified packed Float32Arrays & Uint32Array for WebGL and OBJ/PLY export
  const extraCount = extraPos.length / 3;
  const totalVertices = baseCount + extraCount;

  const positions = new Float32Array(totalVertices * 3);
  const normals = new Float32Array(totalVertices * 3);
  const uvs = new Float32Array(totalVertices * 2);
  const colors = new Float32Array(totalVertices * 3);
  const depthColors = new Float32Array(totalVertices * 3);

  for (let i = 0; i < baseCount; i++) {
    const p3 = i * 3;
    const p2 = i * 2;
    positions[p3] = frontX[i];
    positions[p3 + 1] = frontY[i];
    positions[p3 + 2] = frontZ[i];

    uvs[p2] = frontU[i];
    uvs[p2 + 1] = frontV[i];

    const r = rgb[p3] / 255;
    const g = rgb[p3 + 1] / 255;
    const b = rgb[p3 + 2] / 255;

    if (linearColors) {
      colors[p3] = srgbToLinear(r);
      colors[p3 + 1] = srgbToLinear(g);
      colors[p3 + 2] = srgbToLinear(b);
    } else {
      colors[p3] = r;
      colors[p3 + 1] = g;
      colors[p3 + 2] = b;
    }

    sampleDepthColormap(frontD[i], depthColors, p3);
  }

  for (let j = 0; j < extraCount; j++) {
    const vIdx = baseCount + j;
    const p3 = vIdx * 3;
    const p2 = vIdx * 2;
    const e3 = j * 3;
    const e2 = j * 2;

    positions[p3] = extraPos[e3];
    positions[p3 + 1] = extraPos[e3 + 1];
    positions[p3 + 2] = extraPos[e3 + 2];

    uvs[p2] = extraUvs[e2];
    uvs[p2 + 1] = extraUvs[e2 + 1];

    const r = extraSrgb[e3];
    const g = extraSrgb[e3 + 1];
    const b = extraSrgb[e3 + 2];

    if (linearColors) {
      colors[p3] = srgbToLinear(r);
      colors[p3 + 1] = srgbToLinear(g);
      colors[p3 + 2] = srgbToLinear(b);
    } else {
      colors[p3] = r;
      colors[p3 + 1] = g;
      colors[p3 + 2] = b;
    }

    sampleDepthColormap(extraDepthVal[j], depthColors, p3);
  }

  const indices = new Uint32Array(triList);

  // Fast area-weighted smooth vertex normal computation across front, backside, & background
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;

    const abx = positions[b] - positions[a];
    const aby = positions[b + 1] - positions[a + 1];
    const abz = positions[b + 2] - positions[a + 2];

    const acx = positions[c] - positions[a];
    const acy = positions[c + 1] - positions[a + 1];
    const acz = positions[c + 2] - positions[a + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    normals[a] += nx;
    normals[a + 1] += ny;
    normals[a + 2] += nz;

    normals[b] += nx;
    normals[b + 1] += ny;
    normals[b + 2] += nz;

    normals[c] += nx;
    normals[c + 1] += ny;
    normals[c + 2] += nz;
  }

  for (let i = 0; i < totalVertices; i++) {
    const p3 = i * 3;
    const nx = normals[p3];
    const ny = normals[p3 + 1];
    const nz = normals[p3 + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-6) {
      normals[p3] = nx / len;
      normals[p3 + 1] = ny / len;
      normals[p3 + 2] = nz / len;
    } else {
      normals[p3] = 0;
      normals[p3 + 1] = 0;
      normals[p3 + 2] = 1;
    }
  }

  return {
    width,
    height,
    positions,
    normals,
    uvs,
    colors,
    depthColors,
    indices,
    pointCount: totalVertices,
    triangleCount: Math.floor(indices.length / 3),
    diffusedDepth,
  };
}

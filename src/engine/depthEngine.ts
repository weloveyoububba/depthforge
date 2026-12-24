import type { DepthEngineMode, DepthEngineSource } from '../types/studio';

type DepthPipeline = (
  input: unknown
) => Promise<{
  predicted_depth?: { data: Float32Array | number[]; dims: number[] };
  depth?: { data: Uint8Array; width: number; height: number };
}>;

let cachedPipeline: DepthPipeline | null = null;
let pipelineLoadPromise: Promise<DepthPipeline | null> | null = null;
let aiUnavailableReason: string | null = null;
let lastAiFailureAt = -Infinity;
/** Photos in the same batch share one failed round of attempts; anything later tries afresh. */
const AI_RETRY_PAUSE_MS = 12000;

/** Lets a "Try again" tap start loading immediately. */
export function allowAiRetry(): void {
  lastAiFailureAt = -Infinity;
}

export interface DepthEstimateResult {
  /** The AI's numbers exactly as they came out */
  rawModel?: { data: Float32Array; width: number; height: number };
  depth: Float32Array;
  source: DepthEngineSource;
  notice?: string;
  /** AI depth was requested but could not run */
  aiFailed?: boolean;
  /** Native resolution normalized AI depth before target-grid resampling */
  rawPredicted?: {
    data: Float32Array;
    width: number;
    height: number;
  };
}

export interface DepthProgressCallback {
  (stage: string, progress: number, detail?: string): void;
}

function describeAiError(err: unknown): string {
  const raw = (err instanceof Error ? err.message : String(err ?? '')).replace(/\s+/g, ' ').trim();
  if (!navigator.onLine) return 'no internet connection';
  const detail = raw ? `: ${raw.slice(0, 80)}` : '';
  if (/memory|allocat|RangeError/i.test(raw)) return `phone ran out of memory${detail}`;
  if (/fetch|network|load failed|timed? ?out|connection/i.test(raw)) return `download interrupted${detail}`;
  return raw.slice(0, 100) || 'unknown error';
}

const LOAD_STALL_MS = 60000;

/**
 * The graphics chip runs the AI many times faster, but on some phones it can take the whole page
 * down. A note is kept while it is being tried: if the page comes back and the note is still there,
 * the last try crashed, and the dependable slower method is used from then on.
 */
// v2: until v36 this AI was also blamed when one of the in-hand scan took the page down next to it
const GPU_NOTE = 'depthforge-gpu-v2';
const gpuNote = {
  get: () => {
    try {
      return localStorage.getItem(GPU_NOTE);
    } catch {
      return 'no';
    }
  },
  set: (v: string | null) => {
    try {
      if (v === null) localStorage.removeItem(GPU_NOTE);
      else localStorage.setItem(GPU_NOTE, v);
    } catch {
      // Storage unavailable: get() reports "no", so the chip is never tried without its safety note
    }
  },
};
let usingGpu = false;
if (typeof window !== 'undefined') {
  if (gpuNote.get() === 'trying') gpuNote.set('no');
  window.addEventListener('pagehide', () => {
    if (gpuNote.get() === 'trying') gpuNote.set(null);
  });
}
const RUN_LIMIT_MS = 90000;
let activeWorker: Worker | null = null;

/** Starts one fresh AI process. Rejects if it fails, crashes, or goes silent. */
function startWorker(
  device: 'webgpu' | 'wasm',
  attempt: number,
  freshDownload: boolean,
  onProgress?: DepthProgressCallback
): Promise<DepthPipeline> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./depthWorker.ts', import.meta.url), { type: 'module' });
    const waiting = new Map<number, { done: (v: any) => void; fail: (e: Error) => void }>();
    let nextId = 1;
    let ready = false;
    let stall = 0;

    const kill = (reason: string) => {
      window.clearTimeout(stall);
      worker.terminate();
      if (activeWorker === worker) {
        activeWorker = null;
        cachedPipeline = null;
      }
      const err = new Error(reason);
      for (const w of waiting.values()) w.fail(err);
      waiting.clear();
      if (!ready) reject(err);
    };
    const armStall = () => {
      window.clearTimeout(stall);
      stall = window.setTimeout(() => kill('connection timed out'), LOAD_STALL_MS);
    };
    armStall();

    worker.onerror = (e) => {
      e.preventDefault?.();
      kill(e.message || 'the AI process stopped, probably out of memory');
    };
    worker.onmessage = (event: MessageEvent<any>) => {
      const m = event.data;
      if (m.type === 'progress') {
        armStall();
        onProgress?.(
          'Downloading on-device AI model',
          Math.min(0.65, 0.1 + (m.progress / 100) * 0.55),
          `${Math.round(m.progress)}%`
        );
      } else if (m.type === 'failed') {
        kill(m.message);
      } else if (m.type === 'ready') {
        window.clearTimeout(stall);
        ready = true;
        activeWorker = worker;
        resolve(
          (input: unknown) =>
            new Promise((done, fail) => {
              if (activeWorker !== worker) {
                fail(new Error('the AI process was closed'));
                return;
              }
              const id = nextId++;
              const timer = window.setTimeout(() => kill('the AI took too long'), RUN_LIMIT_MS);
              waiting.set(id, {
                done: (v) => {
                  window.clearTimeout(timer);
                  done(v);
                },
                fail: (e) => {
                  window.clearTimeout(timer);
                  fail(e);
                },
              });
              worker.postMessage({ type: 'run', id, url: input });
            })
        );
      } else if (m.type === 'result') {
        waiting.get(m.id)?.done({ predicted_depth: { data: m.data, dims: m.dims } });
        waiting.delete(m.id);
      } else if (m.type === 'error') {
        waiting.get(m.id)?.fail(new Error(m.message));
        waiting.delete(m.id);
      }
    };
    worker.postMessage({ type: 'load', device, attempt, freshDownload });
  });
}

/** True when the AI runs on the graphics chip, so many more views can be afforded */
export const aiIsFast = (): boolean => usingGpu;

/** Why the slower processor is in use, or null on the graphics chip. Shown on the scan screen. */
export const slowAiReason = (): string | null => (usingGpu ? null : gpuProblem);
let gpuProblem = 'graphics chip not offered by this browser';
/** It has run since the page was opened */
let worked = false;

/** Closes the AI process and returns its memory. The next photo starts it again from cached files. */
export function releaseAi(): void {
  worked ||= cachedPipeline !== null;
  activeWorker?.terminate();
  activeWorker = null;
  cachedPipeline = null;
}

/**
 * Closes the AI so that another one can have the memory, waiting first if it is still being started: a start that is cut
 * off would look like a crash. True when it is known to work, so it need not be tried again before a long job.
 */
export async function makeRoomForOtherAi(): Promise<boolean> {
  const works = Boolean(await (pipelineLoadPromise ?? cachedPipeline)) || worked;
  releaseAi();
  return works;
}

/** Loads the AI ahead of time. Resolves to null when ready, or to a short reason when it can't run. */
export async function prepareAi(onProgress?: DepthProgressCallback): Promise<string | null> {
  const pipe = await getOrLoadAIPipeline(onProgress);
  return pipe ? null : (aiUnavailableReason ?? 'unknown error');
}

/** Lazy-loads Depth Anything V2 Small on the device. Returns null, with a recorded reason, on failure. */
async function getOrLoadAIPipeline(
  onProgress?: DepthProgressCallback
): Promise<DepthPipeline | null> {
  if (cachedPipeline) return cachedPipeline;
  if (!pipelineLoadPromise && performance.now() - lastAiFailureAt < AI_RETRY_PAUSE_MS) return null;

  if (!pipelineLoadPromise) {
    pipelineLoadPromise = (async () => {
      const hasWebGPU = 'gpu' in navigator && Boolean((navigator as { gpu?: unknown }).gpu);
      let lastError: unknown = null;
      try {
        // Each attempt is a clean process: normal, then with a fresh download, then a lighter runtime
        if (hasWebGPU && gpuNote.get() === 'no') gpuProblem = 'graphics chip failed earlier';
        if (hasWebGPU && gpuNote.get() !== 'no') {
          onProgress?.('Starting AI depth model', 0.08, 'Trying the fast graphics chip');
          gpuNote.set('trying');
          try {
            cachedPipeline = await startWorker('webgpu', 0, false, onProgress);
            gpuNote.set('ok');
            usingGpu = true;
            aiUnavailableReason = null;
            return cachedPipeline;
          } catch (err) {
            gpuProblem = `graphics chip failed: ${String(err instanceof Error ? err.message : err).slice(0, 70)}`;
            console.warn('Graphics chip not usable, using the processor:', err);
            gpuNote.set(navigator.onLine && !/fetch|network|load failed|timed? ?out/i.test(String(err)) ? 'no' : null);
          }
        }
        usingGpu = false;
        for (let attempt = 0; attempt < 3; attempt++) {
          onProgress?.(
            attempt === 0 ? 'Starting AI depth model' : 'AI model did not start, trying again',
            0.08,
            attempt === 0 ? 'Preparing' : `Attempt ${attempt + 1} of 3`
          );
          if (attempt > 0) await new Promise((r) => setTimeout(r, attempt * 1200));
          try {
            // Only re-download when the files are the likely problem, never for a memory shortage
            const freshDownload = attempt > 0 && !/memory|RangeError|backend/i.test(String(lastError));
            const device = 'wasm' as const;
            cachedPipeline = await startWorker(device, attempt, freshDownload, onProgress);
            aiUnavailableReason = null;
            return cachedPipeline;
          } catch (err) {
            lastError = err;
            console.warn(`AI depth attempt ${attempt + 1} failed:`, err);
          }
        }
        aiUnavailableReason = describeAiError(lastError);
        lastAiFailureAt = performance.now();
        return null;
      } finally {
        pipelineLoadPromise = null;
      }
    })();
  }

  return pipelineLoadPromise;
}

/**
 * Normalizes a raw depth array into [0, 1] using robust 2nd-98th percentile stretching
 * so isolated outlier values do not flatten the 3D surface relief.
 */
export function normalizeDepthRobust(src: Float32Array, clip = true): Float32Array {
  const n = src.length;
  if (n === 0) return src;

  // Sample up to 4096 pixels for fast percentile estimation
  const stride = Math.max(1, Math.floor(n / 4096));
  const sample: number[] = [];
  for (let i = 0; i < n; i += stride) {
    const v = src[i];
    if (Number.isFinite(v)) sample.push(v);
  }
  if (sample.length === 0) return new Float32Array(n);

  sample.sort((a, b) => a - b);
  const low = sample[Math.floor(sample.length * 0.02)];
  const high = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.98))];
  const range = high - low > 1e-6 ? high - low : 1;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const normalized = (src[i] - low) / range;
    out[i] = !clip ? normalized : normalized < 0 ? 0 : normalized > 1 ? 1 : normalized;
  }
  return out;
}

/**
 * Same contrast stretch as normalizeDepthRobust, but purely linear: the nearest and farthest 2% run
 * slightly past [0, 1] where the single-photo version flattens them to a constant. That flattening
 * differs per photo, so overlapping views could never agree there. The solver recovers each view's
 * scale and offset afterwards, which only works if the mapping stays linear.
 */
export function normalizeDepthFullRange(src: Float32Array): Float32Array {
  return normalizeDepthRobust(src, false);
}

/**
 * Bilinearly resamples a 2D depth map to target (targetW x targetH).
 */
export function resampleDepthBilinear(
  src: Float32Array | Uint8Array | number[],
  srcW: number,
  srcH: number,
  targetW: number,
  targetH: number
): Float32Array {
  const out = new Float32Array(targetW * targetH);
  const scaleX = srcW > 1 ? (srcW - 1) / Math.max(1, targetW - 1) : 0;
  const scaleY = srcH > 1 ? (srcH - 1) / Math.max(1, targetH - 1) : 0;

  for (let y = 0; y < targetH; y++) {
    const sy = y * scaleY;
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;

    for (let x = 0; x < targetW; x++) {
      const sx = x * scaleX;
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;

      const v00 = src[y0 * srcW + x0];
      const v10 = src[y0 * srcW + x1];
      const v01 = src[y1 * srcW + x0];
      const v11 = src[y1 * srcW + x1];

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      out[y * targetW + x] = top + (bot - top) * fy;
    }
  }
  return out;
}

/**
 * 9-Tap (3x3) Joint Color-Guided Bilateral Depth Upsampler:
 * Upsamples a normalized depth map from (srcW x srcH) to (targetW x targetH) using the target
 * RGB + luminance image as an edge-stopping guide so thin protruding objects (lighters, stems,
 * rims, architectural moldings) stay razor-sharp at 1080p without bleeding into backgrounds.
 */
export function upsampleDepthColorGuided(
  src: Float32Array,
  srcW: number,
  srcH: number,
  rgb: Uint8ClampedArray,
  targetW: number,
  targetH: number
): Float32Array {
  if (srcW < 2 || srcH < 2 || rgb.length < targetW * targetH * 3) {
    return resampleDepthBilinear(src, srcW, srcH, targetW, targetH);
  }

  const out = new Float32Array(targetW * targetH);
  const scaleX = (srcW - 1) / Math.max(1, targetW - 1);
  const scaleY = (srcH - 1) / Math.max(1, targetH - 1);
  const invSrcMapX = Math.max(1, targetW - 1) / (srcW - 1);
  const invSrcMapY = Math.max(1, targetH - 1) / (srcH - 1);

  // Precompute source-pixel centers in target coordinates (eliminates inner-loop Math.round)
  const srcToTgtX = new Int32Array(srcW);
  for (let sx = 0; sx < srcW; sx++) {
    srcToTgtX[sx] = Math.min(targetW - 1, Math.round(sx * invSrcMapX));
  }
  const srcToTgtY = new Int32Array(srcH);
  for (let sy = 0; sy < srcH; sy++) {
    srcToTgtY[sy] = Math.min(targetH - 1, Math.round(sy * invSrcMapY));
  }

  const invSigmaColor2 = 1 / (2 * 0.052 * 0.052);
  const invSigmaSpatial2 = 1 / (2 * 1.05 * 1.05);
  const inv255 = 1 / 255;

  for (let y = 0; y < targetH; y++) {
    const sy = y * scaleY;
    const cy = Math.round(sy);
    const y0 = Math.floor(sy);
    const y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    const fy = sy - y0;
    const rowOut = y * targetW;

    for (let x = 0; x < targetW; x++) {
      const sx = x * scaleX;
      const cx = Math.round(sx);
      const x0 = Math.floor(sx);
      const x1 = x0 + 1 < srcW ? x0 + 1 : x0;
      const fx = sx - x0;

      const idx = rowOut + x;
      const p = idx * 3;
      const rC = rgb[p] * inv255;
      const gC = rgb[p + 1] * inv255;
      const bC = rgb[p + 2] * inv255;
      const lC = 0.299 * rC + 0.587 * gC + 0.114 * bC;

      let sum = 0;
      let wSum = 0;

      for (let oy = -1; oy <= 1; oy++) {
        const ny = cy + oy;
        if (ny < 0 || ny >= srcH) continue;
        const dy = ny - sy;
        const dy2 = dy * dy;
        const sRow = ny * srcW;
        const tRow = srcToTgtY[ny] * targetW;

        for (let ox = -1; ox <= 1; ox++) {
          const nx = cx + ox;
          if (nx < 0 || nx >= srcW) continue;
          const dx = nx - sx;
          const spatialW = Math.exp(-(dx * dx + dy2) * invSigmaSpatial2);

          const tp = (tRow + srcToTgtX[nx]) * 3;
          const tr = rgb[tp] * inv255;
          const tg = rgb[tp + 1] * inv255;
          const tb = rgb[tp + 2] * inv255;
          const dr = tr - rC;
          const dg = tg - gC;
          const db = tb - bC;
          const dl = 0.299 * dr + 0.587 * dg + 0.114 * db;
          const cDist2 = (dr * dr + dg * dg + db * db) * 0.55 + dl * dl * 0.85;

          const w = spatialW * Math.exp(-cDist2 * invSigmaColor2);
          sum += src[sRow + nx] * w;
          wSum += w;
        }
      }

      if (wSum > 1e-5) {
        out[idx] = sum / wSum;
      } else {
        const v00 = src[y0 * srcW + x0];
        const v10 = src[y0 * srcW + x1];
        const v01 = src[y1 * srcW + x0];
        const v11 = src[y1 * srcW + x1];
        out[idx] = (v00 + (v10 - v00) * fx) * (1 - fy) + (v01 + (v11 - v01) * fx) * fy;
      }
    }
  }

  return out;
}

/**
 * Edge-Preserving Micro-Relief Depth Refiner:
 * Recovers subtle local 3D elevation (small tabletop objects, surface ridges, seams, bevels)
 * that neural depth maps tend to soften, strictly gated by depth & RGB continuity so it
 * NEVER amplifies noise or creates floating silhouette spikes.
 */
export function refineDepthMicroDetail(
  depth: Float32Array,
  rgb: Uint8ClampedArray,
  width: number,
  height: number,
  strength = 0.34
): Float32Array {
  if (width < 5 || height < 5 || strength <= 0 || rgb.length < width * height * 3) {
    return new Float32Array(depth);
  }

  const out = new Float32Array(depth);
  const inv255 = 1 / 255;
  const invCol2 = 1 / (2 * 0.08 * 0.08);
  const invDep2 = 1 / (2 * 0.026 * 0.026);
  const maxBoost = 0.018;

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const dC = depth[idx];
      const pC = idx * 3;
      const rC = rgb[pC] * inv255;
      const gC = rgb[pC + 1] * inv255;
      const bC = rgb[pC + 2] * inv255;

      let dSum = 0;
      let wSum = 0;
      let maxAbsJump = 0;

      for (let oy = -1; oy <= 1; oy++) {
        const nRow = (y + oy) * width;
        for (let ox = -1; ox <= 1; ox++) {
          if (ox === 0 && oy === 0) continue;
          const nIdx = nRow + x + ox;
          const dN = depth[nIdx];
          const dd = Math.abs(dN - dC);
          if (dd > maxAbsJump) maxAbsJump = dd;
          if (dd > 0.055) continue;

          const np = nIdx * 3;
          const dr = rgb[np] * inv255 - rC;
          const dg = rgb[np + 1] * inv255 - gC;
          const db = rgb[np + 2] * inv255 - bC;
          const cDist2 = dr * dr + dg * dg + db * db;
          const sp = ox === 0 || oy === 0 ? 1.0 : 0.7;
          const w = sp * Math.exp(-cDist2 * invCol2) * Math.exp(-(dd * dd) * invDep2);
          dSum += dN * w;
          wSum += w;
        }
      }

      // Skip major silhouette cliffs (prevent ringing/overshoot at object rims!)
      if (maxAbsJump > 0.085 || wSum < 0.85) continue;

      const localBase = dSum / wSum;
      const highFreq = dC - localBase;
      const delta = Math.max(-maxBoost, Math.min(maxBoost, highFreq * strength));
      const next = dC + delta;
      // Unclipped multi-view depth may legitimately sit just outside [0, 1]
      out[idx] = next < Math.min(0, dC) ? Math.min(0, dC) : next > Math.max(1, dC) ? Math.max(1, dC) : next;
    }
  }

  return out;
}

/**
 * Separable box blur helper for fast multi-scale depth priors.
 */
function boxBlur2D(src: Float32Array, width: number, height: number, radius: number): Float32Array {
  const temp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);
  const win = radius * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let k = -radius; k <= radius; k++) {
      const x = k < 0 ? 0 : k >= width ? width - 1 : k;
      sum += src[row + x];
    }
    for (let x = 0; x < width; x++) {
      temp[row + x] = sum / win;
      const left = Math.max(0, x - radius);
      const right = Math.min(width - 1, x + radius + 1);
      sum += src[row + right] - src[row + left];
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let k = -radius; k <= radius; k++) {
      const y = k < 0 ? 0 : k >= height ? height - 1 : k;
      sum += temp[y * width + x];
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum / win;
      const top = Math.max(0, y - radius);
      const bot = Math.min(height - 1, y + radius + 1);
      sum += temp[bot * width + x] - temp[top * width + x];
    }
  }
  return dst;
}

/**
 * Fast color-guided anisotropic bilateral depth diffusion.
 * Smooths depth noise across uniform surfaces while preserving crisp silhouettes
 * along high-contrast RGB boundaries (Perona-Malik / joint bilateral diffusion).
 */
export function diffuseDepthMap(
  rawDepth: Float32Array,
  rgb: Uint8ClampedArray,
  width: number,
  height: number,
  passes: number
): Float32Array {
  if (passes <= 0) {
    return new Float32Array(rawDepth);
  }

  let current = new Float32Array(rawDepth);
  let next = new Float32Array(rawDepth.length);

  // Precompute normalized luminance for edge stopping
  const lum = new Float32Array(width * height);
  for (let i = 0; i < lum.length; i++) {
    const p = i * 3;
    lum[i] = (0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2]) / 255;
  }

  const invSigmaColor2 = 1 / (2 * 0.048 * 0.048);
  const invSigmaDepth2 = 1 / (2 * 0.048 * 0.048);

  const offsets = [
    [-1, -1, 0.5],
    [0, -1, 1.0],
    [1, -1, 0.5],
    [-1, 0, 1.0],
    [1, 0, 1.0],
    [-1, 1, 0.5],
    [0, 1, 1.0],
    [1, 1, 0.5],
  ] as const;

  const clampedPasses = Math.min(8, Math.max(0, Math.round(passes)));

  for (let pass = 0; pass < clampedPasses; pass++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const centerD = current[idx];
        const centerL = lum[idx];
        const cp = idx * 3;
        const cr = rgb[cp];
        const cg = rgb[cp + 1];
        const cb = rgb[cp + 2];

        let weightSum = 1.8;
        let accum = centerD * 1.8;

        for (let k = 0; k < 8; k++) {
          const nx = x + offsets[k][0];
          const ny = y + offsets[k][1];
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

          const nIdx = ny * width + nx;
          const nD = current[nIdx];
          const dDiff = nD - centerD;

          const np = nIdx * 3;
          const dr = (rgb[np] - cr) / 255;
          const dg = (rgb[np + 1] - cg) / 255;
          const db = (rgb[np + 2] - cb) / 255;
          const colorDist2 = (dr * dr + dg * dg + db * db) * 0.45 + (lum[nIdx] - centerL) ** 2;

          const w =
            offsets[k][2] *
            Math.exp(-colorDist2 * invSigmaColor2) *
            Math.exp(-(dDiff * dDiff) * invSigmaDepth2);

          accum += nD * w;
          weightSum += w;
        }

        next[idx] = accum / weightSum;
      }
    }

    const swap = current;
    current = next;
    next = swap;
  }

  return current;
}

/**
 * Joint Color-Guided Silhouette Depth Snapper:
 * Eliminates Depth Anything V2 "silhouetting" halos (bloated 3-6px depth bleeding outside
 * an object's RGB boundary) and sharpens both major silhouettes AND small colored tabletop objects
 * (like lighters, pens, and edges) aligned cleanly to their true RGB boundary — WITHOUT touching
 * smooth single-color curved interiors.
 */
export function snapDepthToColorSilhouettes(
  depth: Float32Array,
  rgb: Uint8ClampedArray,
  width: number,
  height: number,
  passes = 2
): Float32Array {
  if (width < 9 || height < 9) return new Float32Array(depth);

  let src = new Float32Array(depth);
  let dst = new Float32Array(depth);

  // Sparse 7x7 radius-3 pattern (28 taps) covers 3-6px AI depth halos at mobile speed
  const taps: [number, number, number][] = [];
  const invSpatial2 = 1 / (2 * 2.25 * 2.25);
  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      if (dx === 0 && dy === 0) continue;
      const dist2 = dx * dx + dy * dy;
      if (dist2 > 10) continue; // Circular radius ~3.16 (28 taps)
      taps.push([dx, dy, Math.exp(-dist2 * invSpatial2)]);
    }
  }

  const invColor2 = 1 / (2 * 0.068 * 0.068);

  for (let pass = 0; pass < passes; pass++) {
    dst.set(src);

    for (let y = 3; y < height - 3; y++) {
      for (let x = 3; x < width - 3; x++) {
        const idx = y * width + x;
        const dC = src[idx];

        let dMin = dC;
        let dMax = dC;
        for (let t = 0; t < taps.length; t++) {
          const nIdx = (y + taps[t][1]) * width + (x + taps[t][0]);
          const dN = src[nIdx];
          if (dN < dMin) dMin = dN;
          if (dN > dMax) dMax = dN;
        }

        const span = dMax - dMin;
        if (span < 0.04) continue;

        let dMin3 = dC;
        let dMax3 = dC;
        for (let dy = -1; dy <= 1; dy++) {
          const row = (y + dy) * width;
          for (let dx = -1; dx <= 1; dx++) {
            const dN = src[row + x + dx];
            if (dN < dMin3) dMin3 = dN;
            if (dN > dMax3) dMax3 = dN;
          }
        }
        const isMajorCliff = span >= 0.16 && dMax3 - dMin3 >= 0.08;
        const isSmallColorStep = span >= 0.04 && dMax3 - dMin3 >= 0.014;
        if (!isMajorCliff && !isSmallColorStep) continue;

        const dMid = 0.5 * (dMin + dMax);
        const pC = idx * 3;
        const rC = rgb[pC] / 255;
        const gC = rgb[pC + 1] / 255;
        const bC = rgb[pC + 2] / 255;

        let wNear = 0;
        let sumNear = 0;
        let maxSimNear = 0;
        let wFar = 0;
        let sumFar = 0;
        let maxSimFar = 0;

        for (let t = 0; t < taps.length; t++) {
          const nIdx = (y + taps[t][1]) * width + (x + taps[t][0]);
          const dN = src[nIdx];
          const pN = nIdx * 3;
          const dr = rgb[pN] / 255 - rC;
          const dg = rgb[pN + 1] / 255 - gC;
          const db = rgb[pN + 2] / 255 - bC;
          const cDist2 = dr * dr + dg * dg + db * db;
          const colorSim = Math.exp(-cDist2 * invColor2);
          const w = taps[t][2] * colorSim;

          if (dN >= dMid) {
            wNear += w;
            sumNear += w * dN;
            if (colorSim > maxSimNear) maxSimNear = colorSim;
          } else {
            wFar += w;
            sumFar += w * dN;
            if (colorSim > maxSimFar) maxSimFar = colorSim;
          }
        }

        const rel = (dC - dMin) / span;
        const ratioReq = isMajorCliff ? 1.45 : 2.2;
        if (wNear > 1e-4 && wNear > wFar * ratioReq && maxSimNear >= maxSimFar * 0.92) {
          const target = sumNear / wNear;
          dst[idx] = dC * 0.12 + target * 0.88;
        } else if (wFar > 1e-4 && wFar > wNear * ratioReq && maxSimFar >= maxSimNear * 1.08) {
          const target = sumFar / wFar;
          dst[idx] = dC * 0.12 + target * 0.88;
        } else if (isMajorCliff && rel > 0.16 && rel < 0.84) {
          // Ambiguous color on both sides of a major cliff: sharpen only the blurry ramp middle
          if (rel >= 0.5 && wNear > 1e-4) {
            dst[idx] = dC * 0.25 + (sumNear / wNear) * 0.75;
          } else if (rel < 0.5 && wFar > 1e-4) {
            dst[idx] = dC * 0.25 + (sumFar / wFar) * 0.75;
          }
        }
      }
    }

    const tmp = src;
    src = dst;
    dst = tmp;
  }

  return src;
}

/**
 * Instant on-device local depth-diffusion estimator (zero download, offline-safe).
 * Fuses border-saliency foreground separation, focus/gradient sharpness, shading relief,
 * and perspective geometry, then refines with joint bilateral depth diffusion.
 */
export function estimateLocalDepth(
  rgb: Uint8ClampedArray,
  width: number,
  height: number
): Float32Array {
  const n = width * height;
  const lum = new Float32Array(n);

  // 1. Sample outer border color statistics to estimate background tone
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;
  const borderBand = Math.max(2, Math.floor(Math.min(width, height) * 0.05));

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const p = i * 3;
      const r = rgb[p] / 255;
      const g = rgb[p + 1] / 255;
      const b = rgb[p + 2] / 255;
      lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;

      if (y < borderBand || x < borderBand || x >= width - borderBand) {
        bgR += r;
        bgG += g;
        bgB += b;
        bgCount++;
      }
    }
  }

  bgR /= Math.max(1, bgCount);
  bgG /= Math.max(1, bgCount);
  bgB /= Math.max(1, bgCount);

  // 2. Compute foreground saliency & local high-frequency sharpness (focus cue)
  const fgCue = new Float32Array(n);
  const focusCue = new Float32Array(n);

  for (let y = 0; y < height; y++) {
    const ny = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const nx = x / Math.max(1, width - 1);
      const i = y * width + x;
      const p = i * 3;

      const dr = rgb[p] / 255 - bgR;
      const dg = rgb[p + 1] / 255 - bgG;
      const db = rgb[p + 2] / 255 - bgB;
      const bgDist = Math.sqrt(dr * dr + dg * dg + db * db);

      // Gentle radial subject prior (strongest in middle-lower center)
      const rx = (nx - 0.5) * 1.75;
      const ry = (ny - 0.52) * 1.55;
      const centerWeight = Math.exp(-(rx * rx + ry * ry) * 0.7);

      fgCue[i] = Math.min(1, bgDist * 1.35) * (0.45 + 0.55 * centerWeight);

      // Local gradient magnitude (in-focus areas have crisper micro-detail)
      const xm = x > 0 ? x - 1 : x;
      const xp = x < width - 1 ? x + 1 : x;
      const ym = y > 0 ? y - 1 : y;
      const yp = y < height - 1 ? y + 1 : y;
      const gx = lum[y * width + xp] - lum[y * width + xm];
      const gy = lum[yp * width + x] - lum[ym * width + x];
      focusCue[i] = Math.min(1, Math.hypot(gx, gy) * 3.5);
    }
  }

  // 3. Multi-scale diffusion of saliency and focus envelopes
  const macroFg = boxBlur2D(fgCue, width, height, Math.max(2, Math.round(width * 0.035)));
  const macroFocus = boxBlur2D(focusCue, width, height, Math.max(2, Math.round(width * 0.045)));
  const smoothLum = boxBlur2D(lum, width, height, Math.max(1, Math.round(width * 0.012)));

  // 4. Fuse cues into a coherent volumetric depth field
  const raw = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const ny = y / Math.max(1, height - 1);
    const groundPrior = Math.pow(ny, 1.35) * 0.16;

    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      // Convex volumetric dome on salient foreground + fine shading relief
      const fg = Math.min(1, macroFg[i] * 1.45);
      const shadingRelief = smoothLum[i] * (0.28 + 0.42 * fg);
      const detail = lum[i] * 0.12;
      raw[i] = fg * 0.54 + macroFocus[i] * 0.18 + shadingRelief + detail + groundPrior;
    }
  }

  const normalized = normalizeDepthRobust(raw);
  // Run 2 edge-preserving bilateral diffusion passes to snap depth cleanly to object boundaries
  return diffuseDepthMap(normalized, rgb, width, height, 2);
}

/**
 * Estimates depth for an image frame using on-device AI Depth Anything V2 Small
 * when engineMode === 'auto', with automatic fallback to local depth diffusion.
 */
export async function estimateFrameDepth(
  sourceDataUrl: string,
  rgb: Uint8ClampedArray,
  width: number,
  height: number,
  engineMode: DepthEngineMode,
  onProgress?: DepthProgressCallback,
  /** Set for views that will be fused together; single photos keep the contrast-stretched look */
  multiView = false
): Promise<DepthEstimateResult> {
  const normalize = multiView ? normalizeDepthFullRange : normalizeDepthRobust;
  if (engineMode === 'auto') {
    // Second pass: if the loaded model itself breaks, reload it once before giving up
    for (let pass = 0; pass < 2; pass++) {
      const pipe = await getOrLoadAIPipeline(onProgress);
      if (!pipe) break;
      try {
        onProgress?.('Running AI depth inference', 0.72, 'Depth Anything V2 Small');
        if (usingGpu) gpuNote.set('trying');
        const result = await pipe(sourceDataUrl);
        if (usingGpu) gpuNote.set('ok');

        if (result?.predicted_depth?.data && result.predicted_depth.dims?.length >= 2) {
          const dims = result.predicted_depth.dims;
          const outH = dims[dims.length - 2];
          const outW = dims[dims.length - 1];
          const rawFloat = Float32Array.from(result.predicted_depth.data as ArrayLike<number>);
          const normPred = normalize(rawFloat);
          const resampled = upsampleDepthColorGuided(normPred, outW, outH, rgb, width, height);
          const refined = refineDepthMicroDetail(multiView ? resampled : normalizeDepthRobust(resampled), rgb, width, height, 0.34);
          onProgress?.('Applying depth diffusion', 0.9, 'Edge-preserving surface refinement');
          return {
            depth: refined,
            source: 'ai',
            rawPredicted: {
              data: normPred,
              width: outW,
              height: outH,
            },
            rawModel: { data: rawFloat, width: outW, height: outH },
          };
        }

        if (result?.depth?.data && result.depth.width && result.depth.height) {
          const rawFloat = Float32Array.from(result.depth.data as ArrayLike<number>);
          const normPred = normalize(rawFloat);
          const resampled = upsampleDepthColorGuided(
            normPred,
            result.depth.width,
            result.depth.height,
            rgb,
            width,
            height
          );
          const refined = refineDepthMicroDetail(multiView ? resampled : normalizeDepthRobust(resampled), rgb, width, height, 0.34);
          onProgress?.('Applying depth diffusion', 0.9, 'Edge-preserving surface refinement');
          return {
            depth: refined,
            source: 'ai',
            rawPredicted: {
              data: normPred,
              width: result.depth.width,
              height: result.depth.height,
            },
            rawModel: { data: rawFloat, width: result.depth.width, height: result.depth.height },
          };
        }
        aiUnavailableReason = 'the model returned no depth';
        break;
      } catch (err) {
        aiUnavailableReason = describeAiError(err);
        console.error('AI depth failed on this photo:', err);
        // Whatever broke mid-photo, do not go back to the graphics chip
        if (usingGpu) gpuNote.set('no');
        releaseAi();
      }
    }
  }

  onProgress?.('Running local depth diffusion', 0.85, 'Edge-preserving multi-cue estimator');
  const localDepth = estimateLocalDepth(rgb, width, height);
  const aiFailed = engineMode === 'auto';
  // The basic method guesses that bright means near, which turns glare into spikes. When it is only
  // standing in for the AI, keep its relief shallow so the photo stays recognisable.
  if (aiFailed && !multiView) {
    for (let i = 0; i < localDepth.length; i++) localDepth[i] = 0.5 + (localDepth[i] - 0.5) * 0.25;
  }
  return {
    depth: localDepth,
    source: 'local',
    aiFailed,
    notice: aiFailed
      ? `AI depth didn't load (${aiUnavailableReason ?? 'unknown error'})${multiView ? '.' : ', so this is nearly flat.'}`
      : undefined,
  };
}

/**
 * Color-gated temporal depth stabilizer across consecutive video frames:
 * Reduces flicker on stationary pixels while avoiding depth-ghost smearing on moving objects.
 */
export function stabilizeVideoDepthSequence(
  frames: { rawDepth: Float32Array; rgb?: Uint8ClampedArray }[]
): void {
  if (frames.length < 3) return;
  const originals = frames.map((f) => new Float32Array(f.rawDepth));

  for (let i = 1; i < frames.length - 1; i++) {
    const prev = originals[i - 1];
    const curr = originals[i];
    const next = originals[i + 1];
    const rgbPrev = frames[i - 1].rgb;
    const rgbCurr = frames[i].rgb;
    const rgbNext = frames[i + 1].rgb;
    const target = frames[i].rawDepth;

    for (let k = 0; k < target.length; k++) {
      let wPrev = 0.16;
      let wNext = 0.16;
      if (rgbPrev && rgbCurr && rgbNext) {
        const p = k * 3;
        const diffPrev =
          Math.abs(rgbCurr[p] - rgbPrev[p]) +
          Math.abs(rgbCurr[p + 1] - rgbPrev[p + 1]) +
          Math.abs(rgbCurr[p + 2] - rgbPrev[p + 2]);
        const diffNext =
          Math.abs(rgbCurr[p] - rgbNext[p]) +
          Math.abs(rgbCurr[p + 1] - rgbNext[p + 1]) +
          Math.abs(rgbCurr[p + 2] - rgbNext[p + 2]);
        if (diffPrev > 36) wPrev = 0;
        if (diffNext > 36) wNext = 0;
      }
      const wCurr = 1 - wPrev - wNext;
      target[k] = prev[k] * wPrev + curr[k] * wCurr + next[k] * wNext;
    }
  }
}

import { alignPhotosInBackground } from './fusionClient';
import type { FusionGrade } from './scanSolver';
import type { DepthEngineMode, DepthFrame, StudioScene } from '../types/studio';
import {
  allowAiRetry,
  estimateFrameDepth,
  normalizeDepthRobust,
  stabilizeVideoDepthSequence,
  type DepthProgressCallback,
} from './depthEngine';
import {
  estimateVideoCameraPoses,
  type PhotogrammetryReport,
} from './sceneFusion';

export interface SampledCanvasFrame {
  width: number;
  height: number;
  aspectRatio: number;
  rgb: Uint8ClampedArray;
  dataUrl: string;
  hdTextureUrl?: string;
  hdWidth?: number;
  hdHeight?: number;
}

/**
 * Fits texture or AI inference dimensions cleanly to maxLongSide without mesh vertex area caps,
 * guaranteeing true 1280x720 (720p) and 1920x1080 (1080p) GPU textures and full 518-640px AI inputs.
 */
function fitTextureDimensions(
  srcW: number,
  srcH: number,
  maxLongSide: number
): { width: number; height: number } {
  const safeW = Math.max(1, srcW);
  const safeH = Math.max(1, srcH);
  const aspect = safeW / safeH;

  let width: number;
  let height: number;
  if (aspect >= 1) {
    width = Math.max(32, Math.round(maxLongSide));
    height = Math.max(32, Math.round(maxLongSide / aspect));
  } else {
    height = Math.max(32, Math.round(maxLongSide));
    width = Math.max(32, Math.round(maxLongSide * aspect));
  }

  width = Math.max(32, width - (width % 2));
  height = Math.max(32, height - (height % 2));
  return { width, height };
}

function fitGridDimensions(srcW: number, srcH: number, maxDim: number): { width: number; height: number } {
  const { width: rawW, height: rawH } = fitTextureDimensions(srcW, srcH, maxDim);
  let width = rawW;
  let height = rawH;

  // Bound total single-photo vertex count so 1:1 / 3:4 phone photos stay crash-safe on mobile RAM
  // while delivering full high-density relief in 720p (~205k verts) and 1080p (~340k verts) modes.
  if (maxDim >= 384) {
    const maxPixels = maxDim >= 768 ? 480_000 : maxDim >= 576 ? 340_000 : 205_000;
    const area = width * height;
    if (area > maxPixels) {
      const scale = Math.sqrt(maxPixels / area);
      width = Math.max(32, Math.round(width * scale));
      height = Math.max(32, Math.round(height * scale));
    }
  }

  // Keep even dimensions for clean symmetry
  width = Math.max(32, width - (width % 2));
  height = Math.max(32, height - (height % 2));
  return { width, height };
}

function extractRgbFromDrawable(
  drawable: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | ImageBitmap,
  srcW: number,
  srcH: number,
  maxDim: number
): SampledCanvasFrame {
  const { width, height } = fitGridDimensions(srcW, srcH, maxDim);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Canvas 2D context unavailable');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(drawable, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Uint8ClampedArray(width * height * 3);

  for (let i = 0, j = 0; i < imgData.length; i += 4, j += 3) {
    rgb[j] = imgData[i];
    rgb[j + 1] = imgData[i + 1];
    rgb[j + 2] = imgData[i + 2];
  }
  canvas.width = 0;
  canvas.height = 0;

  // Produce an un-clamped high-res data URL for AI depth inference (518px for 720p, 640px for 1080p)
  const is1080p = maxDim >= 576;
  const isUltraHd = maxDim >= 384;
  const aiMax = is1080p ? 640 : isUltraHd ? 518 : Math.min(512, Math.max(width * 2, 320));
  const aiDims = fitTextureDimensions(srcW, srcH, aiMax);
  const aiCanvas = document.createElement('canvas');
  aiCanvas.width = aiDims.width;
  aiCanvas.height = aiDims.height;
  const aiCtx = aiCanvas.getContext('2d');
  if (aiCtx) {
    aiCtx.imageSmoothingEnabled = true;
    aiCtx.imageSmoothingQuality = 'high';
    aiCtx.drawImage(drawable, 0, 0, aiDims.width, aiDims.height);
  }
  const dataUrl = aiCanvas.toDataURL('image/jpeg', is1080p ? 0.94 : isUltraHd ? 0.92 : 0.88);
  aiCanvas.width = 0;
  aiCanvas.height = 0;

  // Preserve TRUE 1080p (up to 1920px long-side) or 720p (up to 1280px long-side) GPU color texture
  // mapped directly onto the high-density 3D geometry without mesh-vertex clamping!
  let hdTextureUrl: string | undefined;
  let hdWidth: number | undefined;
  let hdHeight: number | undefined;
  if (isUltraHd) {
    const hdCap = maxDim >= 768 ? 4096 : is1080p ? 1920 : 1280;
    const hdTargetMax = Math.min(hdCap, Math.max(srcW, srcH));
    const hdDims = fitTextureDimensions(srcW, srcH, Math.max(width, height, hdTargetMax));
    const hdCanvas = document.createElement('canvas');
    hdCanvas.width = hdDims.width;
    hdCanvas.height = hdDims.height;
    const hdCtx = hdCanvas.getContext('2d');
    if (hdCtx) {
      hdCtx.imageSmoothingEnabled = true;
      hdCtx.imageSmoothingQuality = 'high';
      hdCtx.drawImage(drawable, 0, 0, hdDims.width, hdDims.height);
      hdTextureUrl = hdCanvas.toDataURL('image/jpeg', is1080p ? 0.94 : 0.92);
      hdWidth = hdDims.width;
      hdHeight = hdDims.height;
    }
    hdCanvas.width = 0;
    hdCanvas.height = 0;
  }

  return {
    width,
    height,
    aspectRatio: srcW / Math.max(1, srcH),
    rgb,
    dataUrl,
    hdTextureUrl,
    hdWidth,
    hdHeight,
  };
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image file.'));
    img.src = src;
  });
}

/**
 * Reads image dimensions from PNG/WebP/JPEG header bytes without decoding the full bitmap,
 * preventing 12MP-50MP phone photos from allocating 50-200MB of uncompressed RGBA RAM.
 */
async function probeImageHeaderSize(blob: Blob): Promise<{ w: number; h: number } | null> {
  try {
    const slice = blob.slice(0, Math.min(blob.size, 131072));
    const buf = await slice.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (bytes.length < 24) return null;

    // PNG: 89 50 4E 47 ... IHDR width @ 16, height @ 20
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
      const view = new DataView(buf);
      return { w: view.getUint32(16, false), h: view.getUint32(20, false) };
    }

    // JPEG: FF D8 -> scan SOF0..SOF3 markers
    if (bytes[0] === 0xff && bytes[1] === 0xd8) {
      let i = 2;
      while (i + 9 < bytes.length) {
        if (bytes[i] !== 0xff) break;
        while (i < bytes.length && bytes[i] === 0xff) i++;
        if (i >= bytes.length) break;
        const marker = bytes[i++];
        if (marker === 0xd9 || marker === 0xda) break; // EOI / SOS
        if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (i + 2 > bytes.length) break;
        const segLen = (bytes[i] << 8) | bytes[i + 1];
        if (segLen < 2) break;
        if (
          marker >= 0xc0 &&
          marker <= 0xcf &&
          marker !== 0xc4 &&
          marker !== 0xc8 &&
          marker !== 0xcc &&
          i + 7 < bytes.length
        ) {
          const h = (bytes[i + 3] << 8) | bytes[i + 4];
          const w = (bytes[i + 5] << 8) | bytes[i + 6];
          if (w > 0 && h > 0) return { w, h };
        }
        i += segLen;
      }
    }
  } catch {
    // Fall back gracefully
  }
  return null;
}

async function decodeImageSafely(
  input: File | string,
  maxLongSide = 1280
): Promise<{
  drawable: HTMLImageElement | ImageBitmap;
  width: number;
  height: number;
  cleanup: () => void;
}> {
  if (typeof input !== 'string' && typeof createImageBitmap === 'function') {
    try {
      const header = await probeImageHeaderSize(input);
      const needsResize = header ? Math.max(header.w, header.h) > maxLongSide : input.size > 300_000;
      const isPortrait = Boolean(header && header.h > header.w);
      const opts: ImageBitmapOptions | undefined = needsResize
        ? isPortrait
          ? { resizeHeight: maxLongSide, resizeQuality: 'high' }
          : { resizeWidth: maxLongSide, resizeQuality: 'high' }
        : undefined;
      const bmp = opts ? await createImageBitmap(input, opts) : await createImageBitmap(input);
      if (bmp.width > 0 && bmp.height > 0) {
        return {
          drawable: bmp,
          width: bmp.width,
          height: bmp.height,
          cleanup: () => {
            try {
              bmp.close();
            } catch {
              // ignore
            }
          },
        };
      }
      bmp.close();
    } catch {
      // Fall through cleanly to HTMLImageElement loader
    }
  }

  let objectUrl: string | null = null;
  const src = typeof input === 'string' ? input : (objectUrl = URL.createObjectURL(input));
  try {
    const img = await loadImageElement(src);
    return {
      drawable: img,
      width: img.naturalWidth,
      height: img.naturalHeight,
      cleanup: () => {
        if (objectUrl) {
          URL.revokeObjectURL(objectUrl);
          objectUrl = null;
        }
      },
    };
  } catch (err) {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
    }
    throw err;
  }
}

/**
 * Loads a photo (File or URL), runs depth estimation + diffusion, and returns a single-frame StudioScene.
 */
export async function reconstructPhotoScene(
  input: File | string,
  title: string,
  maxDim: number,
  engineMode: DepthEngineMode,
  onProgress?: DepthProgressCallback
): Promise<{ scene: StudioScene; notice?: string; aiFailed?: boolean }> {
  let sampled: SampledCanvasFrame;
  onProgress?.('Decoding photo', 0.05, title);
  const decodeCap = maxDim >= 768 ? 4096 : maxDim >= 576 ? 1920 : 1280;
  const decoded = await decodeImageSafely(input, decodeCap);
  try {
    sampled = extractRgbFromDrawable(decoded.drawable, decoded.width, decoded.height, maxDim);
  } finally {
    decoded.cleanup();
  }

  allowAiRetry();
  const depthResult = await estimateFrameDepth(
    sampled.dataUrl,
    sampled.rgb,
    sampled.width,
    sampled.height,
    engineMode,
    onProgress
  );

  const frame: DepthFrame = {
    width: sampled.width,
    height: sampled.height,
    rawDepth: depthResult.depth,
    rgb: sampled.rgb,
    timestamp: 0,
    source: depthResult.source,
    hdTextureUrl: sampled.hdTextureUrl,
    hdWidth: sampled.hdWidth,
    hdHeight: sampled.hdHeight,
  };

  return {
    scene: {
      id: `photo-${Date.now()}`,
      title,
      kind: 'photo',
      aspectRatio: sampled.aspectRatio,
      frames: [frame],
      fps: 1,
      duration: 0,
      sourcePreviewUrl: sampled.dataUrl,
    },
    notice: depthResult.notice,
    aiFailed: depthResult.aiFailed,
  };
}

function loadVideoElement(url: string): Promise<HTMLVideoElement> {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.crossOrigin = 'anonymous';

    const onLoaded = () => {
      cleanup();
      resolve(video);
    };
    const onError = () => {
      cleanup();
      reject(new Error('Unable to read video format. Try MP4 or WebM.'));
    };
    const cleanup = () => {
      video.removeEventListener('loadeddata', onLoaded);
      video.removeEventListener('error', onError);
    };

    video.addEventListener('loadeddata', onLoaded);
    video.addEventListener('error', onError);
    video.src = url;
    video.load();
  });
}

function seekVideoTo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const clamped = Math.max(0, Math.min(Math.max(0, video.duration - 0.02), timeSec));
    if (Math.abs(video.currentTime - clamped) < 0.005 && video.readyState >= 2) {
      resolve();
      return;
    }

    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', finish);
      video.removeEventListener('error', fail);
      resolve();
    };
    const fail = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', finish);
      video.removeEventListener('error', fail);
      reject(new Error('Failed seeking video frame.'));
    };

    video.addEventListener('seeked', finish, { once: true });
    video.addEventListener('error', fail, { once: true });
    video.currentTime = clamped;

    // Guard against browsers that stall seeked on the final keyframe
    window.setTimeout(finish, 1800);
  });
}

/**
 * Extracts a single chosen timestamp from a video file and converts it into a 3D scene.
 */
export async function reconstructSingleVideoFrame(
  videoFile: File,
  timestampSec: number,
  maxDim: number,
  engineMode: DepthEngineMode,
  onProgress?: DepthProgressCallback
): Promise<{ scene: StudioScene; notice?: string; aiFailed?: boolean }> {
  const objectUrl = URL.createObjectURL(videoFile);
  try {
    onProgress?.('Opening video frame', 0.08, `Seeking to ${timestampSec.toFixed(2)}s`);
    const video = await loadVideoElement(objectUrl);
    await seekVideoTo(video, timestampSec);

    const sampled = extractRgbFromDrawable(video, video.videoWidth, video.videoHeight, maxDim);
    const depthResult = await estimateFrameDepth(
      sampled.dataUrl,
      sampled.rgb,
      sampled.width,
      sampled.height,
      engineMode,
      onProgress
    );

    const cleanName = videoFile.name.replace(/\.[^/.]+$/, '') || 'Video Frame';
    return {
      scene: {
        id: `vframe-${Date.now()}`,
        title: `${cleanName} (${timestampSec.toFixed(1)}s)`,
        kind: 'photo',
        aspectRatio: sampled.aspectRatio,
        frames: [
          {
            width: sampled.width,
            height: sampled.height,
            rawDepth: depthResult.depth,
            rgb: sampled.rgb,
            timestamp: timestampSec,
            source: depthResult.source,
            hdTextureUrl: sampled.hdTextureUrl,
            hdWidth: sampled.hdWidth,
            hdHeight: sampled.hdHeight,
          },
        ],
        fps: 1,
        duration: 0,
        sourcePreviewUrl: sampled.dataUrl,
      },
      notice: depthResult.notice,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export interface VideoBakeOptions {
  frameCount: number;
  maxDim: number;
  engineMode: DepthEngineMode;
  depthScale?: number;
}

/**
 * Pre-bakes an uploaded video into an interactive multi-frame 3D point cloud / mesh sequence.
 */
export async function bakeVideoTo3DSequence(
  videoFile: File,
  options: VideoBakeOptions,
  onProgress?: (info: {
    stage: string;
    progress: number;
    detail?: string;
    currentFrame?: number;
    totalFrames?: number;
  }) => void,
  signal?: AbortSignal
): Promise<{ scene: StudioScene; notice?: string; aiFailed?: boolean }> {
  const objectUrl = URL.createObjectURL(videoFile);
  try {
    onProgress?.({
      stage: 'Reading video metadata',
      progress: 0.04,
      detail: videoFile.name,
    });

    const video = await loadVideoElement(objectUrl);
    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 2;
    const totalFrames = Math.max(8, Math.min(120, options.frameCount));
    const aspectRatio = video.videoWidth / Math.max(1, video.videoHeight);

    const frames: DepthFrame[] = [];
    let firstPreviewUrl: string | undefined;
    let firstNotice: string | undefined;

    for (let i = 0; i < totalFrames; i++) {
      if (signal?.aborted) {
        throw new Error('Video conversion cancelled.');
      }

      const t = totalFrames > 1 ? (i / (totalFrames - 1)) * Math.max(0.05, duration - 0.04) : 0;
      await seekVideoTo(video, t);

      const sampled = extractRgbFromDrawable(
        video,
        video.videoWidth,
        video.videoHeight,
        options.maxDim
      );
      if (i === 0) firstPreviewUrl = sampled.dataUrl;

      const depthResult = await estimateFrameDepth(
        sampled.dataUrl,
        sampled.rgb,
        sampled.width,
        sampled.height,
        options.engineMode,
        (stage, subProgress, detail) => {
          // Only show model download progress on frame 0
          if (i === 0 && subProgress < 0.7) {
            onProgress?.({
              stage,
              progress: subProgress * 0.25,
              detail,
              currentFrame: 1,
              totalFrames,
            });
          }
        },
        true
      );

      if (!firstNotice && depthResult.notice) {
        firstNotice = depthResult.notice;
      }

      frames.push({
        width: sampled.width,
        height: sampled.height,
        rawDepth: depthResult.depth,
        rgb: sampled.rgb,
        timestamp: t,
        source: depthResult.source,
      });

      onProgress?.({
        stage: `Baking 3D frame ${i + 1} of ${totalFrames}`,
        progress: 0.08 + ((i + 1) / totalFrames) * 0.78,
        detail: `${t.toFixed(2)}s / ${duration.toFixed(2)}s`,
        currentFrame: i + 1,
        totalFrames,
      });

      // Yield to browser paint loop so UI stays smooth and Cancel button responds immediately
      await new Promise((r) => window.setTimeout(r, 0));
    }

    onProgress?.({
      stage: 'Aligning 3D poses & calibrating depth',
      progress: 0.88,
      detail: 'Feature matching + RANSAC 6-DoF rigid registration',
      currentFrame: totalFrames,
      totalFrames,
    });
    stabilizeVideoDepthSequence(frames);
    estimateVideoCameraPoses(
      frames,
      (aligned, total) => {
        onProgress?.({
          stage: `Aligning 3D frame ${aligned} of ${total}`,
          progress: 0.88 + (aligned / Math.max(1, total)) * 0.11,
          detail: 'Solving 6-DoF camera trajectory & photogrammetry fusion',
          currentFrame: aligned,
          totalFrames: total,
        });
      },
      options.depthScale ?? 1.0
    );

    const fps = Math.max(4, Math.min(30, totalFrames / Math.max(0.5, duration)));
    const cleanName = videoFile.name.replace(/\.[^/.]+$/, '') || '3D Video Scene';

    return {
      scene: {
        id: `video-${Date.now()}`,
        title: cleanName,
        kind: 'video',
        aspectRatio,
        frames,
        fps,
        duration,
        sourcePreviewUrl: firstPreviewUrl,
      },
      notice: firstNotice,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export interface PhotoFusionResult extends FusionGrade {
  scene: StudioScene;
  alignedCount: number;
  skippedCount: number;
  photogrammetry: PhotogrammetryReport;
  notice?: string;
}

/**
 * Draws a photo into a target canvas using crisp center-crop cover fitting so every photo
 * in a Multi-Photo 720p Fusion batch shares identical pixel grid dimensions & UV framing.
 */
function drawCoverCropped(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement | ImageBitmap,
  srcWIn: number,
  srcHIn: number,
  dstW: number,
  dstH: number
): void {
  const srcW = Math.max(1, srcWIn);
  const srcH = Math.max(1, srcHIn);
  const srcAspect = srcW / srcH;
  const dstAspect = dstW / Math.max(1, dstH);

  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;
  if (srcAspect > dstAspect + 0.005) {
    sw = srcH * dstAspect;
    sx = (srcW - sw) * 0.5;
  } else if (srcAspect < dstAspect - 0.005) {
    sh = srcW / dstAspect;
    sy = (srcH - sh) * 0.5;
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, dstW, dstH);
}

/**
 * Multi-Photo 720p HD Fusion Pipeline:
 * 1. Decodes 2-12 separate photos, locks shared alignment grid (224-320px crash-safe mesh density)
 *    AND preserves a crisp 1280x720 (720p) GPU photo texture for every single angle.
 * 2. Runs full 518px AI depth estimation on every photo.
 * 3. Runs incremental best-next-view SfM auto-alignment + multi-view Photogrammetry Bundle Adjustment
 *    to combine all overlapping single-image scans into one razor-sharp 720p 3D model!
 */
export async function fusePhotoSetTo3DScene(
  files: File[],
  options: {
    engineMode: DepthEngineMode;
    depthScale?: number;
  },
  onProgress?: (info: {
    stage: string;
    progress: number;
    detail?: string;
    currentFrame?: number;
    totalFrames?: number;
  }) => void,
  signal?: AbortSignal
): Promise<PhotoFusionResult> {
  allowAiRetry();
  const capped = files.slice(0, 12);
  if (capped.length === 0) {
    throw new Error('Add at least 2 overlapping photos to fuse.');
  }

  const total = capped.length;
  // High-density multi-photo mesh grid (~400-544px per view) with true 1080p/720p GPU textures!
  const gridMaxDim = total <= 3 ? 544 : total <= 6 ? 480 : total <= 9 ? 448 : 400;
  const hdLongCap = total <= 4 ? 1920 : 1280;
  const hdLabel = hdLongCap >= 1600 ? '1080p HD' : '720p HD';

  const frames: DepthFrame[] = [];
  let lockedW = 0;
  let lockedH = 0;
  let lockedAspect = 4 / 3;
  let firstPreviewUrl: string | undefined;
  let firstNotice: string | undefined;

  const gridCanvas = document.createElement('canvas');
  const aiCanvas = document.createElement('canvas');
  const hdCanvas = document.createElement('canvas');

  for (let i = 0; i < total; i++) {
    if (signal?.aborted) {
      throw new Error('Multi-photo fusion cancelled.');
    }

    const file = capped[i];
    onProgress?.({
      stage: `Processing photo ${i + 1} of ${total}`,
      progress: 0.04 + (i / total) * 0.68,
      detail: `${file.name} · ${hdLabel} texture + high-density AI depth`,
      currentFrame: i + 1,
      totalFrames: total,
    });

    const decoded = await decodeImageSafely(file, hdLongCap);
    let rgb: Uint8ClampedArray;
    let aiDataUrl: string;
    let hdTextureUrl: string | undefined;
    let hdDims: { width: number; height: number };

    try {
      if (i === 0) {
        lockedAspect = decoded.width / Math.max(1, decoded.height);
        const rawDims = fitTextureDimensions(decoded.width, decoded.height, gridMaxDim);
        const perPhotoMaxPx = total <= 3 ? 210_000 : total <= 6 ? 168_000 : 138_000;
        let lw = rawDims.width;
        let lh = rawDims.height;
        if (lw * lh > perPhotoMaxPx) {
          const s = Math.sqrt(perPhotoMaxPx / (lw * lh));
          lw = Math.max(32, Math.round(lw * s));
          lh = Math.max(32, Math.round(lh * s));
          lw -= lw % 2;
          lh -= lh % 2;
        }
        lockedW = lw;
        lockedH = lh;
      }

      // 1. Sample exact shared-dimension RGB grid for 6-DoF alignment & 3D geometry
      gridCanvas.width = lockedW;
      gridCanvas.height = lockedH;
      const gCtx = gridCanvas.getContext('2d', { willReadFrequently: true });
      if (!gCtx) throw new Error('Canvas 2D context unavailable');
      drawCoverCropped(gCtx, decoded.drawable, decoded.width, decoded.height, lockedW, lockedH);
      const rgba = gCtx.getImageData(0, 0, lockedW, lockedH).data;
      rgb = new Uint8ClampedArray(lockedW * lockedH * 3);
      for (let p = 0, j = 0; p < rgba.length; p += 4, j += 3) {
        rgb[j] = rgba[p];
        rgb[j + 1] = rgba[p + 1];
        rgb[j + 2] = rgba[p + 2];
      }

      // 2. Render un-clamped crisp 576px/518px native-res input for Depth Anything V2
      const aiDims = fitTextureDimensions(lockedW, lockedH, total <= 4 ? 576 : 518);
      aiCanvas.width = aiDims.width;
      aiCanvas.height = aiDims.height;
      const aCtx = aiCanvas.getContext('2d');
      if (aCtx) drawCoverCropped(aCtx, decoded.drawable, decoded.width, decoded.height, aiDims.width, aiDims.height);
      aiDataUrl = aiCanvas.toDataURL('image/jpeg', 0.92);
      if (i === 0) firstPreviewUrl = aiDataUrl;

      // 3. Preserve true un-clamped 1080p/720p HD photo texture matching exact UV framing!
      const hdMax = Math.min(hdLongCap, Math.max(decoded.width, decoded.height));
      hdDims = fitTextureDimensions(lockedW, lockedH, Math.max(lockedW, lockedH, hdMax));
      hdCanvas.width = hdDims.width;
      hdCanvas.height = hdDims.height;
      const hCtx = hdCanvas.getContext('2d');
      if (hCtx) {
        drawCoverCropped(hCtx, decoded.drawable, decoded.width, decoded.height, hdDims.width, hdDims.height);
        hdTextureUrl = hdCanvas.toDataURL('image/jpeg', hdLongCap >= 1600 ? 0.93 : 0.91);
      }
    } finally {
      decoded.cleanup();
    }

    const depthResult = await estimateFrameDepth(
      aiDataUrl,
      rgb,
      lockedW,
      lockedH,
      options.engineMode,
      i === 0
        ? (stage, subP, detail) => {
            if (subP < 0.7) {
              onProgress?.({
                stage,
                progress: 0.04 + subP * 0.14,
                detail,
                currentFrame: 1,
                totalFrames: total,
              });
            }
          }
        : undefined,
      true
    );

    if (!firstNotice && depthResult.notice) {
      firstNotice = depthResult.notice;
    }

    frames.push({
      width: lockedW,
      height: lockedH,
      rawDepth: depthResult.depth,
      rgb,
      timestamp: i,
      source: depthResult.source,
      hdTextureUrl,
      hdWidth: hdDims.width,
      hdHeight: hdDims.height,
    });

    await new Promise((r) => window.setTimeout(r, 0));
  }

  gridCanvas.width = 0;
  gridCanvas.height = 0;
  aiCanvas.width = 0;
  aiCanvas.height = 0;
  hdCanvas.width = 0;
  hdCanvas.height = 0;

  if (signal?.aborted) {
    throw new Error('Multi-photo fusion cancelled.');
  }

  onProgress?.({
    stage: 'Auto-aligning photos in 3D space',
    progress: 0.76,
    detail: 'Matching overlapping angles & solving 6-DoF photogrammetry',
    currentFrame: total,
    totalFrames: total,
  });
  await new Promise<void>((r) => window.requestAnimationFrame(() => r()));

  // Basic depth mixed in with AI depth would only bend the good photos
  const withAi = frames.filter((f) => f.source === 'ai');
  if (withAi.length >= 2 && withAi.length < frames.length) frames.splice(0, frames.length, ...withAi);

  const report = await alignPhotosInBackground(frames, options.depthScale ?? 1.0, (text, aligned = 1, tot = total) => {
    onProgress?.({
      stage: `Aligning photo ${aligned} of ${tot}`,
      progress: 0.76 + (aligned / Math.max(1, tot)) * 0.2,
      detail: text,
      currentFrame: aligned,
      totalFrames: tot,
    });
  });
  const grade = report.grade;
  // Views that can't be joined reliably produce torn geometry, so show one clean photo instead
  const alignedFrames =
    grade.quality === 'single'
      ? [{ ...report.alignedFrames[0], rawDepth: normalizeDepthRobust(report.alignedFrames[0].rawDepth) }]
      : report.alignedFrames;
  const firstCleanName = capped[0].name.replace(/\.[^/.]+$/, '') || 'Photo Fusion';

  return {
    scene: {
      id: `photofusion-${Date.now()}`,
      title: `${firstCleanName} · ${alignedFrames.length}-Photo ${hdLabel} Fusion`,
      kind: alignedFrames.length > 1 ? 'video' : 'photo',
      aspectRatio: lockedAspect,
      frames: alignedFrames,
      fps: 2,
      duration: Math.max(0.5, alignedFrames.length * 0.5),
      sourcePreviewUrl: firstPreviewUrl,
    },
    alignedCount: alignedFrames.length,
    skippedCount: total - alignedFrames.length,
    photogrammetry: report.photogrammetry,
    ...grade,
    notice: firstNotice,
  };
}

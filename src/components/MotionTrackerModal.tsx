import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  Crosshair,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Square,
  X,
} from './icons';
import type { DepthEngineMode, DepthEngineSource, DepthFrame, StudioScene } from '../types/studio';
import { estimateFrameDepth } from '../engine/depthEngine';
import {
  buildStaticBackgroundModel,
  calibrateFrameDepthToBackground,
  computeCameraStabilityScore,
  detectMovingObject,
  finalizeMotionTrackData,
  generateSyntheticMotionTrackDemo,
  type BackgroundModel,
  type MotionDetectionResult,
  type MotionSensitivity,
} from '../engine/motionTracker';

interface MotionTrackerModalProps {
  open: boolean;
  engineMode: DepthEngineMode;
  depthScale: number;
  onEngineModeChange: (mode: DepthEngineMode) => void;
  onStaticScenePreview: (frame: DepthFrame | null) => void;
  onFinishMotionTrack: (scene: StudioScene) => void;
  onCancel: () => void;
}

type TrackerPhase = 'setup' | 'calibrating' | 'armed' | 'capturing' | 'rebuilding';

interface CapturedMotionSample {
  timestamp: number;
  rgb: Uint8ClampedArray;
  dataUrl: string;
  fgMask: Uint8Array;
  bbox2D: [number, number, number, number];
  centroid2D: [number, number];
  fgPixelCount: number;
}

function fitDimensions(srcW: number, srcH: number, maxLongSide: number): { width: number; height: number } {
  const aspect = srcW / Math.max(1, srcH);
  if (srcW >= srcH) {
    const width = Math.max(64, Math.round(Math.min(maxLongSide, srcW) / 2) * 2);
    const height = Math.max(48, Math.round(width / aspect / 2) * 2);
    return { width, height };
  }
  const height = Math.max(64, Math.round(Math.min(maxLongSide, srcH) / 2) * 2);
  const width = Math.max(48, Math.round((height * aspect) / 2) * 2);
  return { width, height };
}

function resampleDepthBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  const out = new Float32Array(dstW * dstH);
  const sxScale = srcW > 1 ? (srcW - 1) / Math.max(1, dstW - 1) : 0;
  const syScale = srcH > 1 ? (srcH - 1) / Math.max(1, dstH - 1) : 0;

  for (let y = 0; y < dstH; y++) {
    const sy = y * syScale;
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dstRow = y * dstW;

    for (let x = 0; x < dstW; x++) {
      const sx = x * sxScale;
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const top = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * fx;
      const bot = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * fx;
      out[dstRow + x] = top + (bot - top) * fy;
    }
  }
  return out;
}

function sampleRgbFromVideo(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  width: number,
  height: number
): Uint8ClampedArray | null {
  if (video.videoWidth < 16 || video.videoHeight < 16) return null;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) {
    rgb[p] = rgba[i];
    rgb[p + 1] = rgba[i + 1];
    rgb[p + 2] = rgba[i + 2];
  }
  return rgb;
}

function captureDataUrlFromVideo(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  maxLongSide: number,
  quality: number
): { url: string; width: number; height: number } | null {
  if (video.videoWidth < 16 || video.videoHeight < 16) return null;
  const { width, height } = fitDimensions(video.videoWidth, video.videoHeight, maxLongSide);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(video, 0, 0, width, height);
  return { url: canvas.toDataURL('image/jpeg', quality), width, height };
}

export const MotionTrackerModal: React.FC<MotionTrackerModalProps> = ({
  open,
  engineMode,
  depthScale,
  onEngineModeChange,
  onStaticScenePreview,
  onFinishMotionTrack,
  onCancel,
}) => {
  const [phase, setPhase] = useState<TrackerPhase>('setup');
  const [facing, setFacing] = useState<'environment' | 'user'>('environment');
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [sensitivity, setSensitivity] = useState<MotionSensitivity>('medium');
  const [maxDurationSec, setMaxDurationSec] = useState<4 | 6 | 8>(6);

  // Live monitoring & capture HUD readouts
  const [stabilityPct, setStabilityPct] = useState(100);
  const [isSteady, setIsSteady] = useState(true);
  const [motionEnergy, setMotionEnergy] = useState(0);
  const [capturedCount, setCapturedCount] = useState(0);
  const [captureElapsed, setCaptureElapsed] = useState(0);
  const [rebuildStage, setRebuildStage] = useState('');
  const [rebuildProgress, setRebuildProgress] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const jpegCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const phaseRef = useRef<TrackerPhase>('setup');
  phaseRef.current = phase;
  const sensitivityRef = useRef<MotionSensitivity>(sensitivity);
  sensitivityRef.current = sensitivity;
  const maxDurationRef = useRef<number>(maxDurationSec);
  maxDurationRef.current = maxDurationSec;
  const engineModeRef = useRef<DepthEngineMode>(engineMode);
  engineModeRef.current = engineMode;
  const depthScaleRef = useRef<number>(depthScale);
  depthScaleRef.current = depthScale;
  const onStaticScenePreviewRef = useRef(onStaticScenePreview);
  onStaticScenePreviewRef.current = onStaticScenePreview;

  const bgModelRef = useRef<BackgroundModel | null>(null);
  const staticBgFrameRef = useRef<DepthFrame | null>(null);
  const trackDimsRef = useRef<{ width: number; height: number }>({ width: 200, height: 150 });
  const preRollRef = useRef<CapturedMotionSample[]>([]);
  const capturedSamplesRef = useRef<CapturedMotionSample[]>([]);
  const trailPointsRef = useRef<[number, number][]>([]);
  const prevCentroidRef = useRef<[number, number] | null>(null);
  const gyroRateRef = useRef<number>(0);

  const watchIntervalRef = useRef<number | null>(null);
  const captureTimeoutRef = useRef<number | null>(null);
  const cancelRebuildRef = useRef<boolean>(false);

  const stopLoops = useCallback(() => {
    if (watchIntervalRef.current !== null) {
      window.clearInterval(watchIntervalRef.current);
      watchIntervalRef.current = null;
    }
    if (captureTimeoutRef.current !== null) {
      window.clearTimeout(captureTimeoutRef.current);
      captureTimeoutRef.current = null;
    }
  }, []);

  const stopCamera = useCallback(() => {
    stopLoops();
    const stream = streamRef.current;
    if (stream) {
      for (const t of stream.getTracks()) {
        try {
          t.stop();
        } catch {
          // ignore
        }
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
  }, [stopLoops]);

  // Listen to subtle device gyro motion when available to reinforce visual camera stability lock
  useEffect(() => {
    if (!open) return;
    const onDeviceMotion = (e: DeviceMotionEvent) => {
      const rr = e.rotationRate;
      if (!rr) return;
      const mag = Math.hypot(rr.alpha ?? 0, rr.beta ?? 0, rr.gamma ?? 0);
      gyroRateRef.current = gyroRateRef.current * 0.7 + mag * 0.3;
    };
    window.addEventListener('devicemotion', onDeviceMotion);
    return () => {
      window.removeEventListener('devicemotion', onDeviceMotion);
      gyroRateRef.current = 0;
    };
  }, [open]);

  // Camera stream lifecycle
  useEffect(() => {
    if (!open) {
      cancelRebuildRef.current = true;
      stopCamera();
      bgModelRef.current = null;
      staticBgFrameRef.current = null;
      preRollRef.current = [];
      capturedSamplesRef.current = [];
      trailPointsRef.current = [];
      prevCentroidRef.current = null;
      setPhase('setup');
      setCameraError(null);
      setCapturedCount(0);
      setCaptureElapsed(0);
      onStaticScenePreviewRef.current(null);
      return;
    }

    cancelRebuildRef.current = false;
    let cancelled = false;

    const startStream = async () => {
      setCameraError(null);
      setCameraReady(false);
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Camera access is unavailable in this browser. Try the 3D Demo Track below.');
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facing },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        if (!cancelled) {
          setCameraReady(true);
        }
      } catch {
        if (!cancelled) {
          setCameraError('Could not access camera. Grant permission or launch the 3D Demo Track below.');
        }
      }
    };

    void startStream();

    return () => {
      cancelled = true;
      stopCamera();
    };
  }, [open, facing, stopCamera]);

  const drawDetectionOverlay = useCallback(
    (
      detection: MotionDetectionResult | null,
      gridW: number,
      gridH: number,
      trail: [number, number][],
      recording: boolean
    ) => {
      const overlay = overlayCanvasRef.current;
      if (!overlay) return;
      const w = overlay.clientWidth;
      const h = overlay.clientHeight;
      if (w < 8 || h < 8) return;
      if (overlay.width !== w || overlay.height !== h) {
        overlay.width = w;
        overlay.height = h;
      }
      const ctx = overlay.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);

      const sx = w / Math.max(1, gridW);
      const sy = h / Math.max(1, gridH);

      // Draw live 2D centroid trajectory trail during 10 FPS capture
      if (trail.length >= 2) {
        ctx.lineWidth = 2.5;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        for (let i = 1; i < trail.length; i++) {
          const t = i / Math.max(1, trail.length - 1);
          ctx.strokeStyle = t > 0.65 ? 'rgba(251, 191, 36, 0.95)' : 'rgba(34, 211, 238, 0.9)';
          ctx.beginPath();
          ctx.moveTo(trail[i - 1][0] * sx, trail[i - 1][1] * sy);
          ctx.lineTo(trail[i][0] * sx, trail[i][1] * sy);
          ctx.stroke();
        }
      }

      // Draw active moving-object bounding box & center reticle
      if (detection && detection.fgPixelCount >= 20) {
        const [minX, minY, maxX, maxY] = detection.bbox2D;
        const bx = minX * sx;
        const by = minY * sy;
        const bw = Math.max(8, (maxX - minX) * sx);
        const bh = Math.max(8, (maxY - minY) * sy);

        ctx.strokeStyle = recording ? '#fbbf24' : '#22d3ee';
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, bw, bh);

        const cx = detection.centroid2D[0] * sx;
        const cy = detection.centroid2D[1] * sy;
        ctx.beginPath();
        ctx.arc(cx, cy, 4, 0, Math.PI * 2);
        ctx.fillStyle = recording ? '#fbbf24' : '#22d3ee';
        ctx.fill();
      }
    },
    []
  );

  // Rebuild captured 10 FPS sequence into calibrated 3D object frames + trajectory inside static scene
  const start3DRebuild = useCallback(async () => {
    stopLoops();
    const bgFrame = staticBgFrameRef.current;
    const rawList = capturedSamplesRef.current;
    const { width: trackW, height: trackH } = trackDimsRef.current;

    if (!bgFrame || rawList.length === 0) {
      setPhase('armed');
      return;
    }

    // Trim leading/trailing frames that have no coherent moving object
    let firstValid = 0;
    let lastValid = rawList.length - 1;
    while (firstValid < rawList.length && rawList[firstValid].fgPixelCount < 20) firstValid++;
    while (lastValid > firstValid && rawList[lastValid].fgPixelCount < 20) lastValid--;

    const activeSlice = rawList.slice(firstValid, lastValid + 1);
    if (activeSlice.length === 0) {
      setPhase('armed');
      return;
    }

    setPhase('rebuilding');
    cancelRebuildRef.current = false;
    setRebuildStage('Aligning static 3D scene baseline');
    setRebuildProgress(0.06);

    const bgDepthTrack = resampleDepthBilinear(
      bgFrame.rawDepth,
      bgFrame.width,
      bgFrame.height,
      trackW,
      trackH
    );

    const baseT = activeSlice[0].timestamp;
    const processed: {
      timestamp: number;
      rgb: Uint8ClampedArray;
      calibratedDepth: Float32Array;
      fgMask: Uint8Array;
      bbox2D: [number, number, number, number];
      fgPixelCount: number;
    }[] = [];

    let usedSource: DepthEngineSource = 'local';

    for (let i = 0; i < activeSlice.length; i++) {
      if (cancelRebuildRef.current) return;
      const item = activeSlice[i];
      setRebuildStage(`Rebuilding 3D object · Frame ${i + 1} / ${activeSlice.length}`);
      setRebuildProgress(0.1 + ((i + 0.5) / activeSlice.length) * 0.84);

      // Yield to browser paint so progress HUD stays responsive
      await new Promise((r) => window.setTimeout(r, 0));
      if (cancelRebuildRef.current) return;

      const depthRes = await estimateFrameDepth(
        item.dataUrl,
        item.rgb,
        trackW,
        trackH,
        engineModeRef.current
      );
      if (depthRes.source === 'ai') usedSource = 'ai';

      const calibratedDepth = calibrateFrameDepthToBackground(
        depthRes.depth,
        bgDepthTrack,
        item.fgMask,
        trackW,
        trackH
      );

      processed.push({
        timestamp: Math.max(0, (item.timestamp - baseT) / 1000),
        rgb: item.rgb,
        calibratedDepth,
        fgMask: item.fgMask,
        bbox2D: item.bbox2D,
        fgPixelCount: item.fgPixelCount,
      });
    }

    if (cancelRebuildRef.current) return;

    setRebuildStage('Computing 3D trajectory & velocity vectors');
    setRebuildProgress(0.97);
    await new Promise((r) => window.setTimeout(r, 0));

    const motionTrack = finalizeMotionTrackData(
      processed,
      trackW,
      trackH,
      depthScaleRef.current,
      10,
      usedSource
    );

    const finalScene: StudioScene = {
      id: `motion-track-${Date.now()}`,
      title: `3D Motion Track (${motionTrack.frames.length}f @ 10fps)`,
      kind: 'video',
      frames: [bgFrame],
      fps: 10,
      duration: motionTrack.durationSec,
      aspectRatio: bgFrame.width / Math.max(1, bgFrame.height),
      motionTrack,
    };

    onStaticScenePreview(null);
    onFinishMotionTrack(finalScene);
  }, [onFinishMotionTrack, onStaticScenePreview, stopLoops]);

  // Begin exact 10 FPS (100ms monotonic) motion capture loop
  const beginTenFpsCapture = useCallback(
    (seedSamples: CapturedMotionSample[]) => {
      stopLoops();
      const bgModel = bgModelRef.current;
      if (!bgModel) return;

      const { width: trackW, height: trackH } = trackDimsRef.current;
      const maxFrames = maxDurationRef.current * 10;
      const samples: CapturedMotionSample[] = [...seedSamples];
      capturedSamplesRef.current = samples;

      const initialTrail: [number, number][] = seedSamples
        .filter((s) => s.fgPixelCount >= 20)
        .map((s) => s.centroid2D);
      trailPointsRef.current = initialTrail;
      prevCentroidRef.current =
        initialTrail.length > 0 ? initialTrail[initialTrail.length - 1] : null;

      setPhase('capturing');
      setCapturedCount(samples.length);
      setCaptureElapsed(samples.length * 0.1);

      const startMs = performance.now();
      let tickIndex = 0;
      let noMotionStreak = 0;
      let validMotionFrames = samples.filter((s) => s.fgPixelCount >= 20).length;

      const workCanvas = workCanvasRef.current ?? document.createElement('canvas');
      workCanvasRef.current = workCanvas;
      const jpegCanvas = jpegCanvasRef.current ?? document.createElement('canvas');
      jpegCanvasRef.current = jpegCanvas;

      const runTick = () => {
        if (phaseRef.current !== 'capturing') return;
        const video = videoRef.current;
        const model = bgModelRef.current;
        if (!video || !model) return;

        const nowMs = performance.now();
        const rgb = sampleRgbFromVideo(video, workCanvas, trackW, trackH);
        const shot = captureDataUrlFromVideo(video, jpegCanvas, 384, 0.84);

        if (rgb && shot) {
          const det = detectMovingObject(rgb, model, sensitivityRef.current, prevCentroidRef.current);
          setMotionEnergy(det.energyScore);

          if (det.fgPixelCount >= 20) {
            noMotionStreak = 0;
            validMotionFrames++;
            prevCentroidRef.current = det.centroid2D;
            trailPointsRef.current.push(det.centroid2D);
            if (trailPointsRef.current.length > 90) {
              trailPointsRef.current.shift();
            }
          } else {
            noMotionStreak++;
          }

          samples.push({
            timestamp: nowMs,
            rgb,
            dataUrl: shot.url,
            fgMask: det.fgMask,
            bbox2D: det.bbox2D,
            centroid2D: det.centroid2D,
            fgPixelCount: det.fgPixelCount,
          });

          setCapturedCount(samples.length);
          setCaptureElapsed(samples.length * 0.1);
          drawDetectionOverlay(det, trackW, trackH, trailPointsRef.current, true);
        }

        // Stop when max clip duration reached OR moving object exits / settles for 1.4s after valid motion
        const reachedMax = samples.length >= maxFrames;
        const motionSettled = validMotionFrames >= 6 && noMotionStreak >= 14;
        if (reachedMax || motionSettled) {
          void start3DRebuild();
          return;
        }

        tickIndex++;
        const nextTargetMs = startMs + tickIndex * 100; // Locked 10 FPS monotonic schedule
        const delay = Math.max(12, nextTargetMs - performance.now());
        captureTimeoutRef.current = window.setTimeout(runTick, delay);
      };

      captureTimeoutRef.current = window.setTimeout(runTick, 100);
    },
    [drawDetectionOverlay, start3DRebuild, stopLoops]
  );

  // Start ~15 Hz steady-cam monitoring loop while armed
  const startArmedWatcher = useCallback(() => {
    stopLoops();
    const { width: trackW, height: trackH } = trackDimsRef.current;
    const workCanvas = workCanvasRef.current ?? document.createElement('canvas');
    workCanvasRef.current = workCanvas;
    const jpegCanvas = jpegCanvasRef.current ?? document.createElement('canvas');
    jpegCanvasRef.current = jpegCanvas;

    preRollRef.current = [];
    trailPointsRef.current = [];
    prevCentroidRef.current = null;

    let consecutiveMotionTicks = 0;

    watchIntervalRef.current = window.setInterval(() => {
      if (phaseRef.current !== 'armed') return;
      const video = videoRef.current;
      const model = bgModelRef.current;
      if (!video || !model) return;

      const rgb = sampleRgbFromVideo(video, workCanvas, trackW, trackH);
      if (!rgb) return;

      const stab = computeCameraStabilityScore(rgb, model);
      const gyroCalm = gyroRateRef.current < 24;
      const steadyNow = stab.isSteady && gyroCalm;

      setStabilityPct(Math.round(stab.stability * 100));
      setIsSteady(steadyNow);

      if (!steadyNow) {
        consecutiveMotionTicks = 0;
        preRollRef.current = [];
        setMotionEnergy(0);
        drawDetectionOverlay(null, trackW, trackH, [], false);
        return;
      }

      const det = detectMovingObject(rgb, model, sensitivityRef.current, null);
      setMotionEnergy(det.energyScore);
      drawDetectionOverlay(det, trackW, trackH, [], false);

      // Keep 2-frame pre-trigger buffer so onset of motion is never missed
      if (det.fgPixelCount >= 20) {
        const shot = captureDataUrlFromVideo(video, jpegCanvas, 384, 0.84);
        if (shot) {
          preRollRef.current.push({
            timestamp: performance.now(),
            rgb,
            dataUrl: shot.url,
            fgMask: det.fgMask,
            bbox2D: det.bbox2D,
            centroid2D: det.centroid2D,
            fgPixelCount: det.fgPixelCount,
          });
          if (preRollRef.current.length > 2) {
            preRollRef.current.shift();
          }
        }
      }

      if (det.triggered) {
        consecutiveMotionTicks++;
        if (consecutiveMotionTicks >= 2) {
          const seeds = preRollRef.current.slice(-2);
          beginTenFpsCapture(seeds);
        }
      } else {
        consecutiveMotionTicks = 0;
      }
    }, 66);
  }, [beginTenFpsCapture, drawDetectionOverlay, stopLoops]);

  // Step 1: Lock steady static background & build live 3D static scene point cloud
  const handleLockSceneAndArm = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth < 16 || video.videoHeight < 16) return;

    stopLoops();
    setPhase('calibrating');
    setRebuildStage('Sampling steady static background (5 frames)');
    setRebuildProgress(0.15);

    const trackDims = fitDimensions(video.videoWidth, video.videoHeight, 200);
    trackDimsRef.current = trackDims;

    const workCanvas = workCanvasRef.current ?? document.createElement('canvas');
    workCanvasRef.current = workCanvas;
    const jpegCanvas = jpegCanvasRef.current ?? document.createElement('canvas');
    jpegCanvasRef.current = jpegCanvas;

    // Sample 5 steady frames over ~350ms to average sensor noise
    const bgSamples: Uint8ClampedArray[] = [];
    for (let s = 0; s < 5; s++) {
      const rgb = sampleRgbFromVideo(video, workCanvas, trackDims.width, trackDims.height);
      if (rgb) bgSamples.push(rgb);
      setRebuildProgress(0.15 + (s / 5) * 0.2);
      await new Promise((r) => window.setTimeout(r, 70));
    }

    if (!open || bgSamples.length === 0) return;

    const bgModel = buildStaticBackgroundModel(bgSamples, trackDims.width, trackDims.height);
    bgModelRef.current = bgModel;

    // Build crisp 720p HD static scene point cloud/mesh baseline
    setRebuildStage('Scanning static 3D scene point cloud');
    setRebuildProgress(0.42);

    const hdShot = captureDataUrlFromVideo(video, jpegCanvas, 1280, 0.92);
    const bgMeshDims = fitDimensions(video.videoWidth, video.videoHeight, 448);
    const bgMeshRgb = sampleRgbFromVideo(video, workCanvas, bgMeshDims.width, bgMeshDims.height);
    const aiInput = captureDataUrlFromVideo(video, jpegCanvas, 640, 0.88);

    if (!hdShot || !bgMeshRgb || !aiInput) {
      setPhase('setup');
      return;
    }

    const depthRes = await estimateFrameDepth(
      aiInput.url,
      bgMeshRgb,
      bgMeshDims.width,
      bgMeshDims.height,
      engineModeRef.current,
      (stage, prog) => {
        setRebuildStage(stage);
        setRebuildProgress(0.45 + prog * 0.5);
      }
    );

    const bgFrame: DepthFrame = {
      timestamp: 0,
      width: bgMeshDims.width,
      height: bgMeshDims.height,
      rgb: bgMeshRgb,
      rawDepth: depthRes.depth,
      source: depthRes.source,
      hdTextureUrl: hdShot.url,
      hdWidth: hdShot.width,
      hdHeight: hdShot.height,
    };

    staticBgFrameRef.current = bgFrame;
    onStaticScenePreview(bgFrame);

    setStabilityPct(100);
    setIsSteady(true);
    setMotionEnergy(0);
    setPhase('armed');
    startArmedWatcher();
  }, [onStaticScenePreview, open, startArmedWatcher, stopLoops]);

  // Launch instant synthetic 3D Motion Track demo (no camera needed)
  const handleRunSyntheticDemo = useCallback(() => {
    stopCamera();
    const demo = generateSyntheticMotionTrackDemo(depthScaleRef.current);
    const bgFrame: DepthFrame = {
      timestamp: 0,
      width: demo.bgWidth,
      height: demo.bgHeight,
      rgb: demo.bgRgb,
      rawDepth: demo.bgDepth,
      source: 'synthetic',
    };
    const finalScene: StudioScene = {
      id: `demo-motion-${Date.now()}`,
      title: '3D Motion Track Demo (10 FPS)',
      kind: 'video',
      frames: [bgFrame],
      fps: 10,
      duration: demo.motionTrack.durationSec,
      aspectRatio: demo.bgWidth / Math.max(1, demo.bgHeight),
      motionTrack: demo.motionTrack,
    };
    onStaticScenePreview(null);
    onFinishMotionTrack(finalScene);
  }, [onFinishMotionTrack, onStaticScenePreview, stopCamera]);

  if (!open) return null;

  const isOverlayHudMode = phase === 'armed' || phase === 'capturing';

  return (
    <div
      className={`fixed inset-0 z-40 flex flex-col ${
        isOverlayHudMode ? 'pointer-events-none bg-transparent' : 'bg-[#090B0F]'
      }`}
    >
      {/* Top Status Bar */}
      <header className="pointer-events-auto flex items-center justify-between gap-2 border-b border-white/10 bg-[#090B0F]/95 px-3 py-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-cyan-400/15 text-cyan-300">
            <Crosshair className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold text-slate-50">
              3D Motion Tracker
            </div>
            <div className="truncate text-[11px] text-slate-400">
              {phase === 'setup' && 'Steady camera · Scans static 3D scene then triggers 10 FPS tracking'}
              {phase === 'calibrating' && 'Locking static scene point cloud baseline...'}
              {phase === 'armed' && (isSteady ? 'Armed & steady · Waiting for moving object' : 'Camera moved · Hold steady or Re-Scan')}
              {phase === 'capturing' && `Capturing 10 FPS · ${capturedCount} frames (${captureElapsed.toFixed(1)}s)`}
              {phase === 'rebuilding' && 'Rebuilding moving object in 3D scene coordinates'}
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            cancelRebuildRef.current = true;
            stopCamera();
            onStaticScenePreview(null);
            onCancel();
          }}
          aria-label="Close 3D motion tracker"
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-white/10 bg-[#141923] text-slate-300 hover:bg-white/10 hover:text-white"
        >
          <X className="h-5 w-5" />
        </button>
      </header>

      {/* Main Content Area: Keeps <video> mounted across setup -> calibrating -> armed -> capturing */}
      <div className="relative flex-1 overflow-hidden">
        {/* Camera Feed Container: Centered full frame during setup/calibrating, compact floating PiP card during armed/capturing so live 3D static point cloud stays visible! */}
        <div
          className={
            phase === 'rebuilding'
              ? 'hidden'
              : isOverlayHudMode
                ? 'pointer-events-auto absolute top-3 right-3 w-[188px] sm:w-[260px] overflow-hidden rounded-2xl border border-cyan-400/45 bg-black shadow-2xl'
                : 'mx-auto flex h-full w-full max-w-2xl flex-col items-center justify-center p-4'
          }
        >
          <div
            className={`relative overflow-hidden bg-black ${
              isOverlayHudMode
                ? 'aspect-[4/3] w-full'
                : 'aspect-[4/3] w-full max-h-[60vh] rounded-2xl border border-white/12 shadow-2xl'
            }`}
          >
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="h-full w-full object-cover"
            />
            <canvas
              ref={overlayCanvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full"
            />

            {/* Static framing guides in setup */}
            {phase === 'setup' && (
              <div className="pointer-events-none absolute inset-4 rounded-xl border border-dashed border-cyan-400/35">
                <div className="absolute top-2 left-2.5 rounded bg-[#090B0F]/85 px-2 py-0.5 text-[11px] text-cyan-200">
                  Place phone on steady surface or tripod
                </div>
              </div>
            )}

            {/* Flip camera button in setup */}
            {phase === 'setup' && (
              <button
                type="button"
                onClick={() => setFacing((f) => (f === 'environment' ? 'user' : 'environment'))}
                aria-label="Switch camera"
                className="absolute top-3 right-3 flex h-10 w-10 items-center justify-center rounded-xl border border-white/15 bg-[#090B0F]/85 text-slate-100 hover:bg-black"
              >
                <RefreshCw className="h-4 w-4" />
              </button>
            )}

            {/* Compact state badge on PiP during armed/capturing (static, no pulse animation) */}
            {isOverlayHudMode && (
              <div className="absolute top-2 left-2 flex items-center gap-1.5 rounded-md bg-[#090B0F]/90 px-2 py-0.5 text-[10px] font-semibold tracking-wide text-slate-100">
                <span
                  className={`h-2 w-2 rounded-full ${
                    phase === 'capturing'
                      ? 'bg-amber-400'
                      : isSteady
                        ? 'bg-emerald-400'
                        : 'bg-rose-400'
                  }`}
                />
                <span>
                  {phase === 'capturing'
                    ? `10 FPS · ${capturedCount}f`
                    : isSteady
                      ? 'ARMED'
                      : 'MOVED'}
                </span>
              </div>
            )}

            {/* Loading / Camera error overlay */}
            {!cameraReady && !cameraError && phase === 'setup' && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/80 text-xs text-slate-300">
                Starting steady camera...
              </div>
            )}
            {cameraError && phase === 'setup' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0D1017]/95 p-6 text-center">
                <Camera className="h-7 w-7 text-slate-400" />
                <p className="mt-2.5 max-w-xs text-xs leading-relaxed text-slate-300">
                  {cameraError}
                </p>
              </div>
            )}
          </div>

          {/* Stability & Motion Meter Strip inside PiP during Armed / Capturing */}
          {isOverlayHudMode && (
            <div className="border-t border-white/10 bg-[#12161E]/95 px-2.5 py-2 text-[11px]">
              <div className="flex items-center justify-between text-slate-300">
                <span className="flex items-center gap-1">
                  <ShieldCheck
                    className={`h-3.5 w-3.5 ${isSteady ? 'text-emerald-400' : 'text-rose-400'}`}
                  />
                  <span>Steady</span>
                </span>
                <span className="font-mono tabular-nums text-slate-100">{stabilityPct}%</span>
              </div>
              <div className="mt-1.5 flex items-center justify-between text-slate-300">
                <span className="flex items-center gap-1">
                  <Activity className="h-3.5 w-3.5 text-cyan-400" />
                  <span>Motion</span>
                </span>
                <div className="h-1.5 w-20 overflow-hidden rounded-full bg-white/10">
                  <div
                    className={`h-full rounded-full ${
                      phase === 'capturing' ? 'bg-amber-400' : 'bg-cyan-400'
                    }`}
                    style={{ width: `${Math.round(Math.min(1, motionEnergy) * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Calibrating / Rebuilding Progress Overlay Card */}
        {(phase === 'calibrating' || phase === 'rebuilding') && (
          <div className="pointer-events-auto absolute inset-0 flex items-center justify-center bg-black/75 p-4">
            <div className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5 shadow-2xl">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-100">
                  {phase === 'calibrating'
                    ? 'Building Static 3D Scene'
                    : 'Rebuilding 3D Motion Track'}
                </h3>
                <span className="font-mono text-xs tabular-nums text-cyan-300">
                  {Math.round(rebuildProgress * 100)}%
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-400">{rebuildStage}</p>
              <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-cyan-400 transition-all duration-150"
                  style={{ width: `${Math.max(5, Math.min(100, rebuildProgress * 100))}%` }}
                />
              </div>
              {phase === 'rebuilding' && (
                <button
                  type="button"
                  onClick={() => {
                    cancelRebuildRef.current = true;
                    setPhase('armed');
                    startArmedWatcher();
                  }}
                  className="mt-4 min-h-[42px] w-full rounded-xl border border-white/12 bg-[#191F2B] text-xs font-medium text-slate-200 hover:bg-white/10"
                >
                  Cancel Rebuild
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Bottom Action Dock */}
      {phase !== 'calibrating' && phase !== 'rebuilding' && (
        <div className="pointer-events-auto border-t border-white/10 bg-[#12161E]/95 px-4 py-3 pb-[max(0.85rem,env(safe-area-inset-bottom))]">
          <div className="mx-auto flex w-full max-w-2xl flex-col gap-2.5">
            {phase === 'setup' && (
              <>
                {/* Settings Row: Sensitivity, Max Clip Duration, Depth Engine */}
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-1 rounded-lg bg-[#0D1017] p-1">
                    <span className="px-2 text-[11px] text-slate-400">Trigger</span>
                    {(['low', 'medium', 'high'] as const).map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        onClick={() => setSensitivity(lvl)}
                        className={`min-h-[30px] rounded-md px-2.5 text-xs font-medium capitalize transition-colors ${
                          sensitivity === lvl
                            ? 'bg-cyan-400 text-slate-950 font-semibold'
                            : 'text-slate-300 hover:text-white'
                        }`}
                      >
                        {lvl}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-1 rounded-lg bg-[#0D1017] p-1">
                    <span className="px-2 text-[11px] text-slate-400">10 FPS Cap</span>
                    {([4, 6, 8] as const).map((sec) => (
                      <button
                        key={sec}
                        type="button"
                        onClick={() => setMaxDurationSec(sec)}
                        className={`min-h-[30px] rounded-md px-2.5 font-mono text-xs tabular-nums transition-colors ${
                          maxDurationSec === sec
                            ? 'bg-cyan-400 text-slate-950 font-semibold'
                            : 'text-slate-300 hover:text-white'
                        }`}
                      >
                        {sec}s
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-1 rounded-lg bg-[#0D1017] p-1">
                    <button
                      type="button"
                      onClick={() => onEngineModeChange('auto')}
                      className={`min-h-[30px] rounded-md px-2.5 text-xs font-medium transition-colors ${
                        engineMode === 'auto'
                          ? 'bg-[#222B3B] text-cyan-300'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      AI Auto
                    </button>
                    <button
                      type="button"
                      onClick={() => onEngineModeChange('local')}
                      className={`min-h-[30px] rounded-md px-2.5 text-xs font-medium transition-colors ${
                        engineMode === 'local'
                          ? 'bg-[#222B3B] text-cyan-300'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      Fast Local
                    </button>
                  </div>
                </div>

                {/* Primary CTAs */}
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    disabled={!cameraReady}
                    onClick={() => void handleLockSceneAndArm()}
                    className="flex min-h-[48px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-300 disabled:opacity-40"
                  >
                    <Crosshair className="h-4 w-4" aria-hidden="true" />
                    <span>Scan Scene Point Cloud &amp; Arm</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleRunSyntheticDemo}
                    className="flex min-h-[48px] items-center justify-center gap-1.5 rounded-xl border border-cyan-400/35 bg-[#15202C] px-4 text-xs font-semibold text-cyan-200 transition-colors hover:border-cyan-300 hover:bg-[#1B2A3A]"
                  >
                    <Sparkles className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                    <span>Try 3D Demo Track</span>
                  </button>
                </div>
              </>
            )}

            {phase === 'armed' && (
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="min-w-0 flex-1 text-xs text-slate-300">
                  <span className="font-semibold text-cyan-300">Static 3D point cloud locked.</span>{' '}
                  Keep camera steady — auto-captures at <span className="font-mono">10 FPS</span> when an object moves across view.
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleLockSceneAndArm()}
                    className="flex min-h-[44px] items-center gap-1.5 rounded-xl border border-white/12 bg-[#191F2B] px-3.5 text-xs font-medium text-slate-200 hover:bg-[#232B3B]"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Re-Scan Scene</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => beginTenFpsCapture([])}
                    className="flex min-h-[44px] items-center gap-1.5 rounded-xl bg-cyan-400 px-4 text-xs font-semibold text-slate-950 hover:bg-cyan-300"
                  >
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Trigger 10 FPS Now</span>
                  </button>
                </div>
              </div>
            )}

            {phase === 'capturing' && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="rounded-lg border border-amber-400/40 bg-amber-500/15 px-2.5 py-1 font-mono text-xs font-semibold tabular-nums text-amber-300">
                    10 FPS · {capturedCount}/{maxDurationSec * 10}f
                  </div>
                  <span className="text-xs text-slate-300">
                    Tracking moving object ({captureElapsed.toFixed(1)}s) — auto-stops when motion clears
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => void start3DRebuild()}
                  className="flex min-h-[44px] items-center gap-2 rounded-xl bg-amber-400 px-4 text-xs font-semibold text-slate-950 hover:bg-amber-300"
                >
                  <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                  <span>Stop &amp; Rebuild 3D</span>
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

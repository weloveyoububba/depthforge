import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import {
  Camera,
  Check,
  Compass,
  Download,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  Scan,
  X,
  Zap,
} from './icons';
import type { DepthEngineMode, DepthFrame, StudioScene } from '../types/studio';
import {
  estimateFrameDepth,
  aiIsFast,
  allowAiRetry,
  prepareAi,
  releaseAi,
  slowAiReason,
  estimateLocalDepth,
  normalizeDepthRobust,
  refineDepthMicroDetail,
  upsampleDepthColorGuided,
} from '../engine/depthEngine';
import {
  alignFrameToMap,
  BASE_LOOK_DIST,
  computeFrameSharpness,
  DEFAULT_FOV_LONG_DEG,
  type PhotogrammetryReport,
} from '../engine/sceneFusion';
import { joinScansInBackground, measureScanInBackground, solveScanInBackground, trackScanInBackground } from '../engine/fusionClient';
import { buildScan, type Pixels, type ScanShot } from '../engine/scanFlow';
import { stayAwake } from '../engine/stayAwake';
import type { ScanOutcome } from '../engine/scanSolver';
import { drawFocusOverlay, findTappedItem, middleOf } from '../engine/focusObject';
import { packScan } from '../engine/scanFile';
import { PhoneSensorTracker, type SensorTelemetry } from '../engine/sensorTracker';
import { HandScanner } from './HandScanner';
import { useFlash } from './useFlash';
import { hasKeptHand } from '../engine/handKeep';
import { handAiIsSlow } from '../engine/outlineClient';

interface LiveScannerProps {
  open: boolean;
  appVersion: string;
  engineMode: DepthEngineMode;
  depthScale: number;
  liveSensorQuatRef?: React.MutableRefObject<THREE.Quaternion | null>;
  onEngineModeChange: (mode: DepthEngineMode) => void;
  onLiveFramesUpdate: (frames: DepthFrame[], activeIndex: number) => void;
  onFinishScan: (scene: StudioScene, photogrammetry?: PhotogrammetryReport, outcome?: ScanOutcome) => void | Promise<void>;
  onCancel: () => void;
  /** The in-hand scan is on screen, which needs all the memory there is */
  onInHand?: (on: boolean) => void;
  /** A finished scan of an item to add to: the item has been turned over, and this scan supplies the side it stood on */
  addTo?: StudioScene | null;
  /** The two scans could not be put together; the first one still stands */
  onAddFailed?: (why: string) => void;
  /** The scan itself, packed before the pictures are let go, to be offered with the result */
  /** Gets the recording, or a way to make it once it is wanted */
  onKeepScan?: (scan: Blob | (() => Promise<Blob>) | null) => void;
}

const MAX_SCAN_FRAMES = 160;
/** Long side of the brightness picture every shot keeps for following the phone */
const TRACK_LONG = 448;
/** The circle around the subject is tracked in slices of 15 degrees */
const SLICES = 24;

/** Shows which sides of the subject have been filmed, and where the phone is now. */
const CoverageRing: React.FC<{ covered: boolean[]; now: number | null }> = ({ covered, now }) => {
  const arc = (from: number, to: number, r: number) => {
    const p = (a: number) => `${(50 + r * Math.sin(a)).toFixed(2)} ${(50 - r * Math.cos(a)).toFixed(2)}`;
    return `M ${p(from)} A ${r} ${r} 0 0 1 ${p(to)}`;
  };
  const step = (2 * Math.PI) / SLICES;
  const deg = covered.filter(Boolean).length * (360 / SLICES);
  return (
    <div
      role="img"
      aria-label={`${deg} of 360 degrees covered`}
      className="pointer-events-none fixed top-[calc(max(0.625rem,env(safe-area-inset-top))+64px)] left-3 z-20 h-[92px] w-[92px] rounded-full bg-[#090B0F]/80"
    >
      <svg viewBox="0 0 100 100" className="h-full w-full">
        {covered.map((on, i) => (
          <path
            key={i}
            d={arc((i - 0.42) * step, (i + 0.42) * step, 41)}
            stroke={on ? '#22D3EE' : 'rgba(255,255,255,0.2)'}
            strokeWidth={9}
            fill="none"
          />
        ))}
        {now !== null && (
          <circle cx={50 + 41 * Math.sin(now * step)} cy={50 - 41 * Math.cos(now * step)} r={6.5} fill="#fff" stroke="#090B0F" strokeWidth={2} />
        )}
        <text x="50" y="57" textAnchor="middle" fontSize="19" fontWeight="600" fill="#E2E8F0">
          {deg}°
        </text>
      </svg>
    </div>
  );
};

interface FocusPick {
  url: string;
  frame: DepthFrame;
  /** Finer grid the item is searched in; null while the AI is still measuring it */
  depth: { data: Float32Array; width: number; height: number } | null;
  overlay: string | null;
  note: string;
}

function canvasToBlobUrl(canvas: HTMLCanvasElement, quality = 0.84): Promise<string> {
  return new Promise((resolve) => {
    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(
        (blob) => {
          if (blob) resolve(URL.createObjectURL(blob));
          else resolve(canvas.toDataURL('image/jpeg', quality));
        },
        'image/jpeg',
        quality
      );
    } else {
      resolve(canvas.toDataURL('image/jpeg', quality));
    }
  });
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load captured keyframe texture'));
    img.src = src;
  });
}

/**
 * How different two views look, independent of brightness, so it works as well in a dark room.
 * 0 = same picture; steps of a few degrees around a subject land around 0.3 to 0.5.
 */
export function viewChange(a: Uint8ClampedArray, b: Uint8ClampedArray, w: number, h: number): number {
  if (a.length !== b.length) return 9;
  const C = 24;
  const R = 24;
  const grid = (src: Uint8ClampedArray): Float32Array => {
    const sum = new Float32Array(C * R);
    const cnt = new Float32Array(C * R);
    for (let y = 0; y < h; y += 2) {
      const row = Math.min(R - 1, ((y * R) / h) | 0) * C;
      for (let x = 0; x < w; x += 2) {
        const p = (y * w + x) * 3;
        const c = row + Math.min(C - 1, ((x * C) / w) | 0);
        sum[c] += src[p] + 2 * src[p + 1] + src[p + 2];
        cnt[c]++;
      }
    }
    let mean = 0;
    for (let i = 0; i < sum.length; i++) mean += (sum[i] /= Math.max(1, cnt[i])) / sum.length;
    let dev = 0;
    for (let i = 0; i < sum.length; i++) dev += (sum[i] - mean) ** 2;
    dev = Math.sqrt(dev / sum.length) + 4;
    return sum.map((v) => (v - mean) / dev);
  };
  const ga = grid(a);
  const gb = grid(b);
  let d = 0;
  for (let i = 0; i < ga.length; i++) d += Math.abs(ga[i] - gb[i]);
  return d / ga.length;
}

/** Picks sharp views spread evenly over the sweep, by look, phone rotation and time. */
export function selectScanViews(
  frames: DepthFrame[],
  maxKeep: number,
  quats: WeakMap<DepthFrame, THREE.Quaternion>
): DepthFrame[] {
  if (frames.length <= maxKeep) return frames.slice();
  const sharp = frames.map((f) => computeFrameSharpness(f));
  const ref = sharp.slice().sort((x, y) => x - y)[Math.floor(sharp.length * 0.7)] || 1;
  const between = (i: number, j: number) => {
    const qa = quats.get(frames[i]);
    const qb = quats.get(frames[j]);
    const turn = qa && qb ? THREE.MathUtils.radToDeg(qa.angleTo(qb)) / 8 : 0;
    const look = viewChange(frames[i].rgb, frames[j].rgb, frames[i].width, frames[i].height);
    return turn + look * 1.5 + (Math.abs(i - j) / frames.length) * 4;
  };
  let first = 0;
  for (let i = 1; i < Math.min(4, frames.length); i++) if (sharp[i] > sharp[first] * 1.15) first = i;
  const picked = [first];
  const near = frames.map((_, i) => between(i, first));
  while (picked.length < maxKeep) {
    let best = -1;
    let score = 0;
    for (let i = 0; i < frames.length; i++) {
      const s = near[i] * (0.4 + 0.6 * Math.min(1, sharp[i] / ref));
      if (s > score) {
        score = s;
        best = i;
      }
    }
    if (best < 0) break;
    picked.push(best);
    for (let i = 0; i < frames.length; i++) near[i] = Math.min(near[i], between(i, best));
    near[best] = 0;
  }
  return picked.sort((x, y) => x - y).map((i) => frames[i]);
}

export const LiveScanner: React.FC<LiveScannerProps> = ({
  open,
  appVersion,
  engineMode,
  depthScale,
  liveSensorQuatRef,
  onEngineModeChange,
  onLiveFramesUpdate,
  onFinishScan,
  onCancel,
  onInHand,
  addTo = null,
  onAddFailed,
  onKeepScan,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const trackerRef = useRef<PhoneSensorTracker | null>(null);
  const framesRef = useRef<DepthFrame[]>([]);
  const lockedGridRef = useRef<{ w: number; h: number } | null>(null);
  /** Every sharp, distinct view. framesRef holds only those that locked onto the live preview. */
  const allFramesRef = useRef<DepthFrame[]>([]);
  const capturingFrameRef = useRef(false);
  const lastCaptureMsRef = useRef(0);
  const scanStartMsRef = useRef(0);
  const aiCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rgbCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baselineSharpnessRef = useRef<number>(0);
  const calibratedFovRef = useRef<number>(DEFAULT_FOV_LONG_DEG);
  const fovSamplesRef = useRef<number[]>([]);
  const sessionIdRef = useRef(0);
  const createdBlobUrlsRef = useRef<Set<string>>(new Set());
  const frameSensorQuatRef = useRef<WeakMap<DepthFrame, THREE.Quaternion>>(new WeakMap());
  /** Brightness of every kept shot, for following the phone through all of them */
  const grayRef = useRef<WeakMap<DepthFrame, { gray: Uint8Array; w: number; h: number }>>(new WeakMap());
  const grayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const blurrySinceRef = useRef(0);
  const liveQuatScratchRef = useRef(new THREE.Quaternion());

  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  /** Whether the AI depth model is usable, checked before scanning so a scan is never wasted */
  const [ai, setAi] = useState<{ state: 'loading' | 'ready' | 'failed'; note: string }>({
    state: 'loading',
    note: '',
  });
  const scanDensity = 224;
  const captureFps = 9;
  const [autoCapture, setAutoCapture] = useState(true);
  const [expandedCamera, setExpandedCamera] = useState(true);
  const expandedRef = useRef(expandedCamera);
  expandedRef.current = expandedCamera;
  const [covered, setCovered] = useState<boolean[]>(() => new Array(SLICES).fill(false));
  const coveredRef = useRef(covered);
  coveredRef.current = covered;
  const firstHeadingRef = useRef<number | null>(null);
  /** Focus mode: scan around one tapped item and keep only that */
  const [focusMode, setFocusMode] = useState(false);
  const [pick, setPick] = useState<FocusPick | null>(null);
  const pickRef = useRef(pick);
  pickRef.current = pick;
  const pickSeqRef = useRef(0);
  const dropPick = useCallback(() => {
    pickSeqRef.current++;
    setPick(null);
  }, []);
  /** The item is turned in the hand in front of the phone, instead of the phone walking round it */
  const [inHand, setInHand] = useState(false);
  /** Goes up to start the camera afresh */
  const [cameraRun, setCameraRun] = useState(0);
  const [frameCount, setFrameCount] = useState(0);
  const [captureFlash, setCaptureFlash] = useState(false);
  const [trackingQuality, setTrackingQuality] = useState<string>('Ready');
  const [statusNote, setStatusNote] = useState('Point rear camera at subject and tap Start Live Scan');
  const [telemetry, setTelemetry] = useState<SensorTelemetry | null>(null);
  const [calibratedFovDeg, setCalibratedFovDeg] = useState<number | null>(null);

  const engineModeRef = useRef(engineMode);
  engineModeRef.current = engineMode;
  const depthScaleRef = useRef(depthScale);
  depthScaleRef.current = depthScale;
  const scanDensityRef = useRef(scanDensity);
  scanDensityRef.current = scanDensity;
  const captureFpsRef = useRef(captureFps);
  captureFpsRef.current = captureFps;
  const autoCaptureRef = useRef(autoCapture);
  autoCaptureRef.current = autoCapture;
  const isScanningRef = useRef(isScanning);
  isScanningRef.current = isScanning;
  const onLiveFramesUpdateRef = useRef(onLiveFramesUpdate);
  onLiveFramesUpdateRef.current = onLiveFramesUpdate;

  const revokeUnusedBlobs = useCallback((keepUrls?: Set<string>) => {
    for (const url of createdBlobUrlsRef.current) {
      if (!keepUrls || !keepUrls.has(url)) {
        URL.revokeObjectURL(url);
      }
    }
    createdBlobUrlsRef.current.clear();
  }, []);

  const { flash, toggleFlash } = useFlash(streamRef, cameraReady);

  // Cleanup camera stream and sensors on close/unmount
  const teardownHardware = useCallback(
    (preserveBlobUrls?: Set<string>) => {
      sessionIdRef.current += 1;
      setIsScanning(false);
      trackerRef.current?.stop();
      trackerRef.current = null;
      if (liveSensorQuatRef) {
        liveSensorQuatRef.current = null;
      }
      if (streamRef.current) {
        for (const track of streamRef.current.getTracks()) {
          track.stop();
        }
        streamRef.current = null;
      }
      revokeUnusedBlobs(preserveBlobUrls);
      setCameraReady(false);
    },
    [liveSensorQuatRef, revokeUnusedBlobs]
  );

  /** What the app is doing after Finish, shown on the progress card */
  const [job, setJob] = useState<{ share: number; label: string; secondsLeft: number | null } | null>(null);

  const checkAi = useCallback(async () => {
    allowAiRetry();
    setAi({ state: 'loading', note: '' });
    const problem = await prepareAi((_stage, _p, detail) => setAi({ state: 'loading', note: detail ?? '' }));
    setAi(problem ? { state: 'failed', note: problem } : { state: 'ready', note: '' });
    return problem;
  }, []);

  useEffect(() => {
    if (open && engineMode === 'auto') void checkAi();
  }, [open, engineMode, checkAi]);

  // Initialize high-resolution rear camera stream when scanner opens
  useEffect(() => {
    if (!open) {
      teardownHardware();
      setInHand(false);
      return;
    }

    let cancelled = false;
    setCameraError(null);
    setFrameCount(0);
    setTrackingQuality('Ready');
    framesRef.current = [];
    allFramesRef.current = [];
    lockedGridRef.current = null;
    baselineSharpnessRef.current = 0;
    calibratedFovRef.current = DEFAULT_FOV_LONG_DEG;
    fovSamplesRef.current = [];
    setCalibratedFovDeg(null);
    setCovered(new Array(SLICES).fill(false));
    firstHeadingRef.current = null;
    dropPick();
    setStatusNote('Starting HD rear camera and motion sensors...');

    const initCamera = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Live camera streaming is not supported in this browser.');
        return;
      }

      try {
        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: 'environment' },
              width: { ideal: 1920 },
              height: { ideal: 1080 },
              frameRate: { ideal: 60, min: 24 },
            },
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280 }, height: { ideal: 720 } },
            audio: false,
          });
        }

        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
        }
        setCameraReady(true);
        setStatusNote('Walk around an item, or walk through a room. It works out which by itself');
      } catch (err) {
        if (!cancelled) {
          const msg =
            err instanceof Error
              ? err.message
              : 'Camera permission was denied. Allow camera access to use Live 3D Scan.';
          setCameraError(msg);
        }
      }
    };

    void initCamera();

    return () => {
      cancelled = true;
      teardownHardware();
    };
  }, [open, cameraRun, teardownHardware, dropPick]);

  // Capture a single high-resolution keyframe, anchor jointly to 3D map, and stream live Point Cloud preview
  const captureKeyframe = useCallback(async (isManual = false) => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || capturingFrameRef.current) return;
    const mySession = sessionIdRef.current;
    capturingFrameRef.current = true;
    lastCaptureMsRef.current = performance.now();

    try {
      const srcW = video.videoWidth || 1280;
      const srcH = video.videoHeight || 720;
      const rawAspect = srcW / Math.max(1, srcH);

      // Lock grid dimensions on keyframe 0 so all frames align cleanly without dimension mismatch
      let width: number;
      let height: number;
      if (lockedGridRef.current) {
        width = lockedGridRef.current.w;
        height = lockedGridRef.current.h;
      } else {
        const maxDim = scanDensityRef.current;
        if (rawAspect >= 1) {
          width = maxDim;
          height = Math.max(48, Math.round(maxDim / rawAspect));
        } else {
          height = maxDim;
          width = Math.max(48, Math.round(maxDim * rawAspect));
        }
        width -= width % 2;
        height -= height % 2;
      }
      const lockedAspect = width / Math.max(1, height);

      // Freeze exact camera frame ONCE at up to 1080p/HD (1600px long edge) & lock IMU at the
      // exact same instant so HD texture, RGB grid, and AI depth are 100% shutter-locked!
      const hdMax = Math.min(1920, Math.max(srcW, srcH));
      let hdW = lockedAspect >= 1 ? hdMax : Math.round(hdMax * lockedAspect);
      let hdH = lockedAspect >= 1 ? Math.round(hdMax / lockedAspect) : hdMax;
      hdW = Math.max(width, hdW - (hdW % 2));
      hdH = Math.max(height, hdH - (hdH % 2));

      if (!hdCanvasRef.current) {
        hdCanvasRef.current = document.createElement('canvas');
      }
      const hdCanvas = hdCanvasRef.current;
      if (hdCanvas.width !== hdW || hdCanvas.height !== hdH) {
        hdCanvas.width = hdW;
        hdCanvas.height = hdH;
      }
      const hdCtx = hdCanvas.getContext('2d');
      if (!hdCtx) return;

      hdCtx.drawImage(video, 0, 0, hdW, hdH);
      const lockedSize = { w: hdW, h: hdH };
      const existing = framesRef.current;
      if (existing.length === 0) {
        trackerRef.current?.lockOriginNow();
      }
      const sensorSnap = trackerRef.current?.getTelemetry();

      if (!rgbCanvasRef.current) {
        rgbCanvasRef.current = document.createElement('canvas');
      }
      const canvas = rgbCanvasRef.current;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      // Downsample RGB grid directly from the frozen 720p HD snapshot (100% shutter-locked!)
      ctx.drawImage(hdCanvas, 0, 0, width, height);
      const rgba = ctx.getImageData(0, 0, width, height).data;
      const rgb = new Uint8ClampedArray(width * height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        rgb[j] = rgba[i];
        rgb[j + 1] = rgba[i + 1];
        rgb[j + 2] = rgba[i + 2];
      }

      // Keep a view when the picture really changed OR the phone really turned. Rotation alone misses
      // sideways steps, which are exactly the movement that reveals true depth.
      const kept = allFramesRef.current;
      if (!isManual && kept.length > 0) {
        const last = kept[kept.length - 1];
        const lastQuat = frameSensorQuatRef.current.get(last);
        const turnedDeg =
          lastQuat && sensorSnap && (sensorSnap.hasOrientation || sensorSnap.hasGyro)
            ? THREE.MathUtils.radToDeg(lastQuat.angleTo(sensorSnap.quaternion))
            : 0;
        if (turnedDeg < 4 && viewChange(last.rgb, rgb, width, height) < 0.38) {
          setTrackingQuality('Keep moving sideways');
          return;
        }
      }

      // Fast pre-depth motion-blur rejection using Tenengrad focus energy paired with IMU speed
      const frameSharpness = computeFrameSharpness({
        width,
        height,
        rawDepth: new Float32Array(0),
        rgb,
        timestamp: 0,
        source: 'local',
      });
      if (!isManual && kept.length > 0 && baselineSharpnessRef.current > 0) {
        const hasImuSnap = Boolean(sensorSnap?.hasOrientation || sensorSnap?.hasGyro);
        const isMovingFast = !hasImuSnap || (sensorSnap?.angularSpeedDegPerSec ?? 0) > 12;
        const severeBlur = frameSharpness < baselineSharpnessRef.current * 0.22;
        const motionBlur = isMovingFast && frameSharpness < baselineSharpnessRef.current * 0.42;
        if (severeBlur || motionBlur) {
          setTrackingQuality('Too blurry');
          setStatusNote('Blurry. Move a little slower');
          return;
        }
        // Slightly soft: hold out a moment for a crisper one, as the hand steadies between steps
        if (frameSharpness < baselineSharpnessRef.current * 0.8) {
          const now = performance.now();
          if (blurrySinceRef.current === 0) blurrySinceRef.current = now;
          if (now - blurrySinceRef.current < 320) return;
        }
        blurrySinceRef.current = 0;
      }

      // Kick off non-blocking async HD JPEG Blob encoding in parallel with fast depth + alignment
      const hdBlobPromise = canvasToBlobUrl(hdCanvas, 0.85);

      // Real-time live scan uses ultra-fast local depth (<8ms) so capture sustains 3–10 FPS smoothly;
      // when Finish & Mesh is tapped in AI Auto mode, the best selected keyframes upgrade to full 518px AI Depth!
      const liveDepth = estimateLocalDepth(rgb, width, height);

      const timestamp =
        scanStartMsRef.current > 0 ? (performance.now() - scanStartMsRef.current) / 1000 : 0;

      const newFrame: DepthFrame = {
        width,
        height,
        rawDepth: liveDepth,
        rgb,
        timestamp,
        source: 'local',
      };

      {
        const tall = height >= width;
        const gh = tall ? TRACK_LONG : Math.round((TRACK_LONG * lockedSize.h) / lockedSize.w / 2) * 2;
        const gw = tall ? Math.round((TRACK_LONG * lockedSize.w) / lockedSize.h / 2) * 2 : TRACK_LONG;
        const c = (grayCanvasRef.current ??= document.createElement('canvas'));
        if (c.width !== gw || c.height !== gh) {
          c.width = gw;
          c.height = gh;
        }
        const g2 = c.getContext('2d', { willReadFrequently: true });
        if (g2) {
          g2.imageSmoothingQuality = 'high';
          g2.drawImage(hdCanvas, 0, 0, gw, gh);
          const px = g2.getImageData(0, 0, gw, gh).data;
          const gray = new Uint8Array(gw * gh);
          for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = 0.3 * px[j] + 0.59 * px[j + 1] + 0.11 * px[j + 2];
          grayRef.current.set(newFrame, { gray, w: gw, h: gh });
        }
      }

      if (sensorSnap && (sensorSnap.hasOrientation || sensorSnap.hasGyro)) {
        frameSensorQuatRef.current.set(newFrame, sensorSnap.quaternion.clone());
      }

      let previewLocked = true;
      if (existing.length === 0) {
        lockedGridRef.current = { w: width, h: height };
        baselineSharpnessRef.current = frameSharpness;
        newFrame.capturePose = {
          position: [0, 0, 0],
          quaternion: [0, 0, 0, 1],
          target: [0, 0, -BASE_LOOK_DIST],
          depthCalibration: [1, 0],
          depthTilt: [0, 0],
          fovLongDeg: DEFAULT_FOV_LONG_DEG,
          confidence: 1,
        };
        trackerRef.current?.markKeyframeCaptured(new THREE.Vector3(0, 0, 0), sensorSnap?.quaternion);
        setTrackingQuality('Anchor Locked');
      } else {
        // The rough live cloud is only worth its cost when it is on screen
        const alignRes = expandedRef.current ? null : alignFrameToMap(existing, newFrame, {
          depthScale: depthScaleRef.current,
          fovLongDeg: DEFAULT_FOV_LONG_DEG,
          fastLiveMode: true,
          sensorHint: {
            hasOrientation: Boolean(sensorSnap?.hasOrientation || sensorSnap?.hasGyro),
            deltaQuat: sensorSnap?.deltaFromKeyframeQuat,
          },
        });

        // The live preview map is built on rough depth, so failing to lock onto it says nothing about
        // the photo. Keep the view for the final solver; just leave it out of the preview cloud.
        previewLocked = alignRes !== null && alignRes.accepted;

        // Update rolling sharpness baseline on accepted crisp keyframes
        baselineSharpnessRef.current =
          baselineSharpnessRef.current > 0
            ? baselineSharpnessRef.current * 0.78 + frameSharpness * 0.22
            : frameSharpness;

        if (alignRes?.accepted) {
          alignRes.pose.fovLongDeg = DEFAULT_FOV_LONG_DEG;
          newFrame.capturePose = alignRes.pose;
        }
        trackerRef.current?.markKeyframeCaptured(
          alignRes?.accepted ? new THREE.Vector3(...alignRes.pose.position) : new THREE.Vector3(),
          sensorSnap?.quaternion
        );
        setTrackingQuality(kept.length + 1 >= 8 ? 'Good coverage' : 'Capturing');
      }

      const hdBlobUrl = await hdBlobPromise;
      if (mySession !== sessionIdRef.current) {
        if (hdBlobUrl) URL.revokeObjectURL(hdBlobUrl);
        return;
      }

      if (hdBlobUrl) {
        createdBlobUrlsRef.current.add(hdBlobUrl);
        newFrame.hdTextureUrl = hdBlobUrl;
        newFrame.hdWidth = hdW;
        newFrame.hdHeight = hdH;
      }

      let all = [...kept, newFrame];
      if (all.length > MAX_SCAN_FRAMES) {
        // Long scan: drop the view that adds least, so a full circle always fits however slowly it is walked
        let spare = 1;
        let least = Infinity;
        for (let i = 1; i < all.length - 2; i++) {
          // How far the phone moved on between the neighbours, by its sensor where it has one
          const qa = frameSensorQuatRef.current.get(all[i - 1]);
          const qb = frameSensorQuatRef.current.get(all[i + 1]);
          const gap = (qa && qb ? qa.angleTo(qb) * 10 : 0) + (all[i + 1].timestamp - all[i - 1].timestamp) * 0.3;
          if (gap < least) {
            least = gap;
            spare = i;
          }
        }
        const old = all[spare].hdTextureUrl;
        if (old && !framesRef.current.includes(all[spare])) {
          URL.revokeObjectURL(old);
          createdBlobUrlsRef.current.delete(old);
        }
        all = all.filter((_, i) => i !== spare);
      }
      let sides = coveredRef.current;
      const heading = sensorSnap?.headingDeg ?? null;
      if (heading !== null) {
        firstHeadingRef.current ??= heading;
        const at = ((((heading - firstHeadingRef.current) / 360) * SLICES) % SLICES + SLICES) % SLICES;
        const slot = Math.round(at) % SLICES;
        if (!sides[slot]) {
          sides = sides.map((on, i) => on || i === slot);
          coveredRef.current = sides;
          setCovered(sides);
        }
      }
      allFramesRef.current = all;
      setFrameCount(all.length);

      // Stream the incremental live point cloud; only views that locked onto the preview belong in it
      if (previewLocked) {
        const updated = [...existing, newFrame];
        framesRef.current = updated;
        onLiveFramesUpdateRef.current(updated, updated.length - 1);
      }

      setCaptureFlash(true);
      window.setTimeout(() => setCaptureFlash(false), 90);

      setStatusNote(
        sides.filter(Boolean).length >= SLICES - 1
          ? 'All the way round. For print, logos or small shapes, move in close and pass slowly over them. Then tap Finish'
          : all.length < 8
            ? `${all.length} pictures. Walk slowly`
            : heading !== null
              ? `${all.length} pictures. Keep going, slowly and steadily`
              : `${all.length} pictures. Keep going, or finish now`
      );
    } finally {
      capturingFrameRef.current = false;
    }
  }, []);

  /** Outlines whatever sits under a tap. (x, y) run from 0 to 1 across the picture. */
  const outlineAt = (target: FocusPick, x: number, y: number): FocusPick => {
    const d = target.depth!;
    const mask = findTappedItem(d.data, d.width, d.height, x * (d.width - 1), y * (d.height - 1));
    const before = target.frame.focusMask;
    if (!mask && before) return { ...target, note: "Couldn't add that part. Tap another spot, tap Clear, or tap Start." };
    // Each tap adds to the outline, so an item the AI sees as separate parts can be put together
    if (mask && before) for (let i = 0; i < mask.data.length; i++) if (before.data[i]) mask.data[i] = 1;
    if (!mask) {
      return {
        ...target,
        frame: { ...target.frame, focusMask: undefined },
        overlay: null,
        note: "Couldn't separate that from its surroundings. Tap the middle of the item, or retake from closer.",
      };
    }
    const canvas = document.createElement('canvas');
    drawFocusOverlay(mask, canvas);
    const overlay = canvas.toDataURL('image/png');
    canvas.width = 0;
    return {
      ...target,
      frame: { ...target.frame, focusMask: mask },
      overlay,
      note: 'All of it outlined? Tap Start. If a part is missing, tap that part to add it.',
    };
  };

  /** A tap on the camera picture in Focus mode: freeze it, measure depth, outline the item. */
  const handleFocusTap = async (e: React.MouseEvent<HTMLElement>) => {
    const video = videoRef.current;
    if (!focusMode || isScanning || isFinalizing || frameCount > 0 || !video || video.readyState < 2) return;
    const srcW = video.videoWidth || 1280;
    const srcH = video.videoHeight || 720;
    const box = e.currentTarget.getBoundingClientRect();
    // The picture fills the box and is cropped evenly, like object-fit: cover
    const fit = Math.max(box.width / srcW, box.height / srcH);
    const x = Math.max(0, Math.min(1, ((e.clientX - box.left - box.width / 2) / fit + srcW / 2) / srcW));
    const y = Math.max(0, Math.min(1, ((e.clientY - box.top - box.height / 2) / fit + srcH / 2) / srcH));

    if (pick) {
      if (pick.depth) setPick(outlineAt(pick, x, y));
      return;
    }
    if (engineModeRef.current !== 'auto') {
      setStatusNote('Focus needs AI depth. Switch Finish to AI Depth first.');
      return;
    }
    const seq = ++pickSeqRef.current;
    const aspect = srcW / srcH;
    const sized = (long: number): [number, number] => {
      const w = aspect >= 1 ? long : Math.max(48, Math.round(long * aspect));
      const h = aspect >= 1 ? Math.max(48, Math.round(long / aspect)) : long;
      return [w - (w % 2), h - (h % 2)];
    };
    const pixels = (src: CanvasImageSource, w: number, h: number): Uint8ClampedArray => {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(src, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const rgb = new Uint8ClampedArray(w * h * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        rgb[j] = rgba[i];
        rgb[j + 1] = rgba[i + 1];
        rgb[j + 2] = rgba[i + 2];
      }
      c.width = 0;
      return rgb;
    };
    const [hdW, hdH] = sized(Math.min(1600, Math.max(srcW, srcH)));
    const hd = document.createElement('canvas');
    hd.width = hdW;
    hd.height = hdH;
    hd.getContext('2d')!.drawImage(video, 0, 0, hdW, hdH);
    const [w, h] = sized(scanDensityRef.current);
    const [dw, dh] = sized(448);
    const rgb = pixels(hd, w, h);
    const fine = pixels(hd, dw, dh);
    const [aw, ah] = sized(518);
    const ai = document.createElement('canvas');
    ai.width = aw;
    ai.height = ah;
    ai.getContext('2d')!.drawImage(hd, 0, 0, aw, ah);
    const aiUrl = ai.toDataURL('image/jpeg', 0.9);
    ai.width = 0;
    const url = await canvasToBlobUrl(hd, 0.88);
    hd.width = 0;
    if (seq !== pickSeqRef.current) return;
    createdBlobUrlsRef.current.add(url);
    const fresh: FocusPick = {
      url,
      frame: { width: w, height: h, rgb, rawDepth: new Float32Array(w * h), timestamp: 0, source: 'local', hdTextureUrl: url, hdWidth: hdW, hdHeight: hdH },
      depth: null,
      overlay: null,
      note: 'Finding the item. This can take several seconds.',
    };
    setPick(fresh);
    const res = await estimateFrameDepth(aiUrl, fine, dw, dh, 'auto', undefined, true);
    if (seq !== pickSeqRef.current) return;
    if (res.source !== 'ai') {
      setPick(null);
      setStatusNote("Focus needs the AI, and it isn't available yet. Tap Try again, or scan without Focus.");
      void checkAi();
      return;
    }
    setPick(outlineAt({ ...fresh, depth: { data: res.depth, width: dw, height: dh } }, x, y));
  };

  /** iPhone asks for the motion sensor only straight from a tap */
  const startSensor = async () => {
    if (!trackerRef.current) {
      // PhoneSensorTracker already throttles telemetry callbacks to ~8 Hz internally
      const tracker = new PhoneSensorTracker((tel) => {
        setTelemetry(tel);
      });
      trackerRef.current = tracker;
      const initialTel = await tracker.start();
      setTelemetry(initialTel);
    }
    return trackerRef.current;
  };

  // Start / Resume Live 3D Scan (activates phone motion sensors inside user gesture)
  const handleStartOrToggleScan = async () => {
    if (isScanning) {
      setIsScanning(false);
      setStatusNote('Paused. Tap Resume, or Finish');
      return;
    }

    const tracker = await startSensor();

    if (framesRef.current.length === 0) {
      scanStartMsRef.current = performance.now();
      lockedGridRef.current = null;
      tracker.resetOrigin();
    }

    setIsScanning(true);
    setStatusNote('Item: keep it in the middle and walk all the way round. Room: walk and turn slowly');
    if (framesRef.current.length === 0) {
      void captureKeyframe(false);
    }
  };

  useEffect(() => {
    if (!open || !inHand) return;
    onInHand?.(true);
    return () => onInHand?.(false);
  }, [open, inHand, onInHand]);

  // An in-hand scan that was cut short is offered again first
  useEffect(() => {
    if (!open || addTo) return;
    let over = false;
    void hasKeptHand().then((kept) => !over && kept && setInHand(true));
    return () => {
      over = true;
    };
  }, [open, addTo]);

  // Continuous 60 FPS rAF loop:
  // 1) Streams zero-allocation live IMU orientation directly to Viewport3D's 60 FPS WebGL camera/frustum.
  // 2) Schedules crisp scene image capture at the user's target 3–10 FPS rate with motion-blur gating.
  useEffect(() => {
    if (!open) return;

    let rafId = 0;
    let alive = true;

    const tick = (now: number) => {
      if (!alive) return;

      // 60 FPS live IMU orientation feed (zero React state updates, zero GC allocations)
      const tracker = trackerRef.current;
      if (tracker && liveSensorQuatRef) {
        if (tracker.copyLiveOrientation(liveQuatScratchRef.current)) {
          if (!liveSensorQuatRef.current) {
            liveSensorQuatRef.current = new THREE.Quaternion();
          }
          liveSensorQuatRef.current.copy(liveQuatScratchRef.current);
        }
      }

      // 3–10 FPS adaptive keyframe capture scheduler
      if (isScanningRef.current && autoCaptureRef.current && !capturingFrameRef.current) {
        const intervalMs = 1000 / Math.max(3, Math.min(10, captureFpsRef.current));
        const elapsed = now - lastCaptureMsRef.current;

        if (framesRef.current.length === 0) {
          void captureKeyframe(false);
        } else if (elapsed >= intervalMs) {
          if ((tracker?.getTelemetry().angularSpeedDegPerSec ?? 0) > 68) {
            setStatusNote('Too fast. Slow down a little');
          } else {
            void captureKeyframe(false);
          }
        }
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      alive = false;
      window.cancelAnimationFrame(rafId);
    };
  }, [open, captureKeyframe, liveSensorQuatRef]);

  const handleResetScan = () => {
    sessionIdRef.current += 1;
    setIsScanning(false);
    framesRef.current = [];
    allFramesRef.current = [];
    lockedGridRef.current = null;
    baselineSharpnessRef.current = 0;
    calibratedFovRef.current = DEFAULT_FOV_LONG_DEG;
    fovSamplesRef.current = [];
    revokeUnusedBlobs();
    setCalibratedFovDeg(null);
    setFrameCount(0);
    setTrackingQuality('Ready');
    trackerRef.current?.resetOrigin();
    setCovered(new Array(SLICES).fill(false));
    firstHeadingRef.current = null;
    dropPick();
    if (liveSensorQuatRef) {
      liveSensorQuatRef.current = null;
    }
    onLiveFramesUpdate([], 0);
    setStatusNote('Cleared. Tap Start for a new scan');
  };

  /** The "Save scan for testing" card is open */

  /** Everything fullScan would work from, for the "Save scan for testing" file */
  const collectScan = async () => {
    // Scanning is paused by now, but the last picture may still be on its way
    for (let i = 0; i < 60 && capturingFrameRef.current; i++) await new Promise((r) => window.setTimeout(r, 50));
    const picked = focusMode ? pickRef.current?.frame.focusMask : undefined;
    return {
      pictures: allFramesRef.current.map((f) => ({
        url: f.hdTextureUrl,
        time: f.timestamp,
        quat: frameSensorQuatRef.current.get(f) ?? null,
        gray: grayRef.current.get(f),
      })),
      info: {
        app: appVersion,
        depthScale: depthScaleRef.current,
        fovLongDeg: calibratedFovRef.current,
        tapped: (picked && middleOf(picked)) ?? null,
        fast: aiIsFast(),
      },
    };
  };

  /** Follows the phone through every picture, then builds from close-ups of the item or from the whole room */
  const fullScan = async (captured: DepthFrame[], stopped: () => boolean): Promise<{ scene: StudioScene; outcome: ScanOutcome } | null> => {
    const grid = grayRef.current.get(captured[0]);
    if (!grid) {
      console.warn('New scan method gave up: no brightness pictures kept');
      return null;
    }
    const { w, h } = grid;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const out = document.createElement('canvas');
    const pen = out.getContext('2d');
    if (!ctx || !pen) return null;
    const shots: ScanShot[] = [];
    for (const f of captured) {
      const g = grayRef.current.get(f);
      if (!g || g.w !== w || g.h !== h || !f.hdTextureUrl) continue;
      const url = f.hdTextureUrl;
      shots.push({
        gray: g.gray,
        quat: frameSensorQuatRef.current.get(f) ?? null,
        time: f.timestamp,
        load: async () => {
          const img = await loadImageElement(url);
          if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
          }
          ctx.drawImage(img, 0, 0);
          const d = ctx.getImageData(0, 0, canvas.width, canvas.height);
          return { data: d.data, width: d.width, height: d.height };
        },
      });
    }
    const paint = (p: Pixels, long: number): void => {
      const k = Math.min(1, long / Math.max(p.width, p.height));
      const tmp = document.createElement('canvas');
      tmp.width = p.width;
      tmp.height = p.height;
      tmp.getContext('2d')!.putImageData(new ImageData(p.data as Uint8ClampedArray<ArrayBuffer>, p.width, p.height), 0, 0);
      out.width = Math.round(p.width * k);
      out.height = Math.round(p.height * k);
      pen.imageSmoothingQuality = 'high';
      pen.drawImage(tmp, 0, 0, out.width, out.height);
      tmp.width = 0;
    };
    const marks = [0, 0.12, 0.36, 0.62];
    const spans = [0.12, 0.24, 0.26, 0.3];
    const picked = focusMode ? pickRef.current?.frame.focusMask : undefined;
    const tapped = picked ? middleOf(picked) : undefined;
    const made = await buildScan(
      shots,
      w,
      h,
      {
        fast: aiIsFast(),
        stopped,
        ai: async (p, rgb, gw, gh) => {
          paint(p, 518);
          const r = await estimateFrameDepth(out.toDataURL('image/jpeg', 0.92), rgb, gw, gh, 'auto', undefined, true);
          return r.source === 'ai' ? r.depth : null;
        },
        track: trackScanInBackground,
        measure: measureScanInBackground,
        keep: async (p) => {
          paint(p, 2048);
          const url = await canvasToBlobUrl(out, 0.9);
          createdBlobUrlsRef.current.add(url);
          return url;
        },
        rest: releaseAi,
        onStep: (step, label, share) => setJob({ share: marks[step - 1] + spans[step - 1] * share, label, secondsLeft: null }),
      },
      depthScaleRef.current,
      tapped
    );
    canvas.width = out.width = 0;
    if (!made) return null;
    const last = Math.max(0.5, ...made.frames.map((f) => f.timestamp));
    return {
      scene: {
        id: `livescan-${Date.now()}`,
        title: made.kind === 'item' ? 'Scanned item' : 'Scanned room',
        kind: 'video',
        aspectRatio: made.frames[0].width / made.frames[0].height,
        frames: made.frames,
        fps: 4,
        duration: last,
      },
      outcome: { quality: 'solid', surfaceGapPct: null, scannedViews: made.filmed, kind: made.kind, followed: made.placed },
    };
  };

  /** Puts the second scan together with the first: all pictures in one place, none of the floor */
  const addBottom = async (first: StudioScene, second: StudioScene): Promise<DepthFrame[] | null> => {
    setJob({ share: 0.9, label: 'Matching the two scans', secondsLeft: null });
    releaseAi();
    try {
      const all = await joinScansInBackground(first.frames, second.frames);
      if (!all) return null;
      // Twice the pictures must not take twice the memory: each at 0.7 of the size keeps the total the same
      const canvas = document.createElement('canvas');
      const pen = canvas.getContext('2d');
      if (!pen) return all;
      pen.imageSmoothingQuality = 'high';
      for (const f of all) {
        if (!f.hdTextureUrl) continue;
        const img = await loadImageElement(f.hdTextureUrl);
        const k = Math.min(1, 1448 / Math.max(img.naturalWidth, img.naturalHeight));
        canvas.width = Math.round(img.naturalWidth * k);
        canvas.height = Math.round(img.naturalHeight * k);
        pen.drawImage(img, 0, 0, canvas.width, canvas.height);
        f.hdTextureUrl = await canvasToBlobUrl(canvas, 0.9);
        f.hdWidth = canvas.width;
        f.hdHeight = canvas.height;
        createdBlobUrlsRef.current.add(f.hdTextureUrl);
      }
      canvas.width = 0;
      return all;
    } catch (err) {
      console.error('Joining the two scans stopped:', err);
      return null;
    }
  };

  const handleFinish = async () => {
    if (isFinalizing) return;
    const myFinishSession = ++sessionIdRef.current;
    const captured = [...allFramesRef.current];
    setIsScanning(false);
    if (captured.length === 0) {
      teardownHardware();
      onCancel();
      return;
    }

    setIsFinalizing(true);
    if (engineModeRef.current === 'auto') {
      setStatusNote('Checking the AI depth model...');
      const problem = await checkAi();
      if (myFinishSession !== sessionIdRef.current) return;
      if (problem) {
        // Never turn a good scan into a bad model: hold on to it until the AI is available
        setStatusNote(`Your scan is saved. AI depth isn't available (${problem}). Tap Finish to try again.`);
        setIsFinalizing(false);
        return;
      }
    }
    // Scanning is over: switch the camera off so it isn't running (and warming the phone) meanwhile
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraReady(false);
    setJob({ share: 0, label: 'Getting ready', secondsLeft: null });
    const letSleep = stayAwake();
    if (onKeepScan) {
      setJob({ share: 0, label: 'Keeping a copy of your scan', secondsLeft: null });
      try {
        const { pictures, info } = await collectScan();
        const packed = await packScan(pictures, info, () => {}, () => myFinishSession !== sessionIdRef.current);
        if (myFinishSession === sessionIdRef.current) onKeepScan(packed);
      } catch (err) {
        // Only for testing: never let it stand in the way of the model
        console.warn('Could not keep a copy of the scan:', err);
        onKeepScan(null);
      }
      if (myFinishSession !== sessionIdRef.current) {
        letSleep();
        return;
      }
    }
    const aiStarted = performance.now();
    let finalFrames = captured;
    let photogrammetry: PhotogrammetryReport | undefined;
    let outcome: ScanOutcome | undefined;

    try {
      if (engineModeRef.current === 'auto') {
        let done: StudioScene | null = null;
        let found: ScanOutcome | undefined;
        try {
          const made = await fullScan(captured, () => myFinishSession !== sessionIdRef.current);
          if (myFinishSession !== sessionIdRef.current) return;
          if (made) {
            done = made.scene;
            found = made.outcome;
          }
        } catch (err) {
          console.error('New scan method stopped, using the older one:', err);
        }
        if (myFinishSession !== sessionIdRef.current) return;
        if (addTo) {
          // Only the full method knows where the item stands, which joining needs; the older one can't help here
          const all = done && found?.kind === 'item' ? await addBottom(addTo, done) : null;
          if (myFinishSession !== sessionIdRef.current) return;
          if (!done || !found || !all) {
            teardownHardware();
            onAddFailed?.(
              done && found?.kind === 'item'
                ? "Couldn't match the two scans, so your first one is unchanged. Turn the item on its side rather than right over, so both scans share some sides, and try again."
                : "The second scan didn't work out, so your first one is unchanged. Walk slowly all the way around the item and try again."
            );
            return;
          }
          done = { ...done, title: addTo.title, frames: all };
          found = { ...found, allSides: true };
        }
        if (done && found) {
          revokeUnusedBlobs(new Set(done.frames.map((f) => f.hdTextureUrl!)));
          setJob({ share: 0.93, label: found.kind === 'item' ? 'Building your item' : 'Building the room', secondsLeft: null });
          releaseAi();
          await onFinishScan(done, undefined, found);
          return;
        }
        setJob({ share: 0, label: 'Trying another way', secondsLeft: null });
      }
      // A view every 15 degrees or so ties a full circle together; a short sweep needs fewer. Where the
      // AI runs on the slower processor, settle for wider steps so the wait stays reasonable.
      const fast = aiIsFast();
      const arc = coveredRef.current.filter(Boolean).length * (360 / SLICES);
      const want = arc > 0 ? Math.round(arc / (fast ? 15 : 18)) + 2 : fast ? 24 : 20;
      const views = Math.max(fast ? 14 : 12, Math.min(fast ? 24 : 20, want));
      const picked = focusMode ? pickRef.current?.frame : undefined;
      const focusFrame =
        picked?.focusMask && picked.width === captured[0].width && picked.height === captured[0].height ? picked : null;
      let selected = selectScanViews(captured, focusFrame ? views - 1 : views, frameSensorQuatRef.current);
      if (focusFrame) selected = [focusFrame, ...selected];
      let selectedQuats = selected.map((f) => frameSensorQuatRef.current.get(f) ?? null);

      // Step 1: Upgrade selected keyframes directly to ~400px HD grid + full 518px AI Depth
      // BEFORE running photogrammetry pose alignment so sub-pixel texture & seam locks are ~2x tighter!
      const rawPredByUrl = new Map<string, { data: Float32Array; width: number; height: number }>();
      let depthUpgraded: DepthFrame[] = selected;
      if (engineModeRef.current === 'auto') {
        const aiCanvas = aiCanvasRef.current ?? document.createElement('canvas');
        aiCanvasRef.current = aiCanvas;
        const aiCtx = aiCanvas.getContext('2d');
        const hdGridCanvas = document.createElement('canvas');
        const hdGridCtx = hdGridCanvas.getContext('2d', { willReadFrequently: true });

        if (aiCtx) {
          depthUpgraded = [];
          const hdGridLongMax = selected.length === 1 ? 640 : selected.length <= 5 ? 512 : 448;
          const hdGridMaxArea = selected.length === 1 ? 320_000 : selected.length <= 5 ? 175_000 : 140_000;

          for (let i = 0; i < selected.length; i++) {
            if (myFinishSession !== sessionIdRef.current) return;
            const f = selected[i];
            const perView = i > 0 ? (performance.now() - aiStarted) / i / 1000 : null;
            setJob({
              label: `Measuring depth with AI, view ${i + 1} of ${selected.length}`,
              share: (0.6 * i) / selected.length,
              secondsLeft: perView === null ? null : Math.ceil(perView * (selected.length - i)),
            });
            await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
            if (myFinishSession !== sessionIdRef.current) return;

            let nextFrame: DepthFrame = { ...f };
            if (f.hdTextureUrl) {
              try {
                const img = await loadImageElement(f.hdTextureUrl);
                if (myFinishSession !== sessionIdRef.current) return;
                const aspect = f.width / Math.max(1, f.height);

                // Prepare crisp ~400px HD RGB grid from 720p source when available
                let targetW = f.width;
                let targetH = f.height;
                let targetRgb = f.rgb;
                if (hdGridCtx) {
                  let upW =
                    aspect >= 1
                      ? Math.max(f.width, hdGridLongMax)
                      : Math.round(Math.max(f.height, hdGridLongMax) * aspect);
                  let upH =
                    aspect >= 1
                      ? Math.round(upW / aspect)
                      : Math.max(f.height, hdGridLongMax);
                  if (upW * upH > hdGridMaxArea) {
                    const s = Math.sqrt(hdGridMaxArea / (upW * upH));
                    upW = Math.round(upW * s);
                    upH = Math.round(upH * s);
                  }
                  upW = Math.max(f.width, upW - (upW % 2));
                  upH = Math.max(f.height, upH - (upH % 2));
                  if (upW > f.width || upH > f.height) {
                    hdGridCanvas.width = upW;
                    hdGridCanvas.height = upH;
                    hdGridCtx.imageSmoothingEnabled = true;
                    hdGridCtx.imageSmoothingQuality = 'high';
                    hdGridCtx.drawImage(img, 0, 0, upW, upH);
                    const rgba = hdGridCtx.getImageData(0, 0, upW, upH).data;
                    const upRgb = new Uint8ClampedArray(upW * upH * 3);
                    for (let p = 0, q = 0; p < rgba.length; p += 4, q += 3) {
                      upRgb[q] = rgba[p];
                      upRgb[q + 1] = rgba[p + 1];
                      upRgb[q + 2] = rgba[p + 2];
                    }
                    targetW = upW;
                    targetH = upH;
                    targetRgb = upRgb;
                  }
                }

                const aiMax = selected.length <= 4 ? 576 : 518;
                const aiW = aspect >= 1 ? aiMax : Math.round(aiMax * aspect);
                const aiH = aspect >= 1 ? Math.round(aiMax / aspect) : aiMax;
                if (aiCanvas.width !== aiW || aiCanvas.height !== aiH) {
                  aiCanvas.width = aiW;
                  aiCanvas.height = aiH;
                }
                aiCtx.drawImage(img, 0, 0, aiW, aiH);
                const dataUrl = aiCanvas.toDataURL('image/jpeg', 0.9);
                const depthRes = await estimateFrameDepth(
                  dataUrl,
                  targetRgb,
                  targetW,
                  targetH,
                  'auto',
                  i === 0 ? (stage) => setStatusNote(`${stage}...`) : undefined,
                  selected.length > 1
                );
                if (myFinishSession !== sessionIdRef.current) return;
                if (depthRes.rawPredicted) {
                  rawPredByUrl.set(f.hdTextureUrl, depthRes.rawPredicted);
                }
                nextFrame = {
                  ...f,
                  width: targetW,
                  height: targetH,
                  rgb: targetRgb,
                  rawDepth: depthRes.depth,
                  source: depthRes.source,
                };
              } catch {
                // Fall back to existing frame if decoding fails
              }
            }
            depthUpgraded.push(nextFrame);
          }
        }
        // Basic depth is far less accurate; mixed in with AI depth it would only bend the good views
        const aiOk = depthUpgraded.map((f) => f.source === 'ai');
        const okCount = aiOk.filter(Boolean).length;
        if (okCount >= 2 && okCount < depthUpgraded.length) {
          depthUpgraded = depthUpgraded.filter((_, i) => aiOk[i]);
          selectedQuats = selectedQuats.filter((_, i) => aiOk[i]);
          selected = selected.filter((_, i) => aiOk[i]);
        }
        hdGridCanvas.width = 0;
        hdGridCanvas.height = 0;
      }

      if (myFinishSession !== sessionIdRef.current) return;

      // The AI is done with this scan: hand its memory to the 3D solver
      releaseAi();

      // Step 2: Solve cameras, lens and per-view depth scale together from scratch on the HD depth maps
      setJob({ share: 0.6, label: 'Lining up the views', secondsLeft: null });
      // Everything else that was filmed still helps to follow the phone from one chosen view to the next
      const between: DepthFrame[] = [];
      const first = depthUpgraded[0];
      if (first && depthUpgraded.length > 2) {
        const chosen = new Set(selected);
        const canvas = document.createElement('canvas');
        canvas.width = first.width;
        canvas.height = first.height;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        const blank = new Float32Array(first.width * first.height).fill(-9);
        for (const f of captured) {
          if (!ctx || chosen.has(f) || !f.hdTextureUrl || f.width !== captured[0].width) continue;
          try {
            ctx.drawImage(await loadImageElement(f.hdTextureUrl), 0, 0, canvas.width, canvas.height);
          } catch {
            continue;
          }
          const px = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
          const rgb = new Uint8ClampedArray(canvas.width * canvas.height * 3);
          for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
            rgb[j] = px[i];
            rgb[j + 1] = px[i + 1];
            rgb[j + 2] = px[i + 2];
          }
          between.push({ width: canvas.width, height: canvas.height, rgb, rawDepth: blank, timestamp: f.timestamp, source: 'ai' });
        }
        canvas.width = 0;
      }
      const solved = await solveScanInBackground(depthUpgraded, selectedQuats, depthScaleRef.current, (stage) => {
        const at = /(\d+) of (\d+)/.exec(stage);
        setJob({
          label: stage.replace(/\.+$/, ''),
          share: 0.6 + (at ? (0.3 * Number(at[1])) / Number(at[2]) : 0.02),
          secondsLeft: null,
        });
      }, between);
      if (myFinishSession !== sessionIdRef.current) return;
      if (!solved) return;
      finalFrames = solved.frames;
      photogrammetry = solved.photogrammetry;
      outcome = { quality: solved.quality, surfaceGapPct: solved.surfaceGapPct, limit: solved.limit, scannedViews: selected.length, focusWanted: focusFrame !== null, focusPicture: focusFrame ?? undefined };

      if (myFinishSession !== sessionIdRef.current || finalFrames.length === 0) return;

      // Scan depth is kept linear for the solver; a lone view gets the usual single-photo contrast back
      if (finalFrames.length === 1 && selected.length > 1) {
        finalFrames = [{ ...finalFrames[0], rawDepth: normalizeDepthRobust(finalFrames[0].rawDepth) }];
      }

      // If finalization collapsed down to 1 single best frame, upgrade it to full 1080p-grade 640px HD!
      if (finalFrames.length === 1 && rawPredByUrl.size > 0 && finalFrames[0].width < 600) {
        const upCanvas = document.createElement('canvas');
        const upCtx = upCanvas.getContext('2d', { willReadFrequently: true });
        const ff = finalFrames[0];
        const url = ff.hdTextureUrl;
        const pred = url ? rawPredByUrl.get(url) : undefined;
        if (upCtx && url && pred) {
          try {
            const img = await loadImageElement(url);
            if (myFinishSession !== sessionIdRef.current) return;
            const aspect = ff.width / Math.max(1, ff.height);
            let upW = aspect >= 1 ? 640 : Math.round(640 * aspect);
            let upH = aspect >= 1 ? Math.round(640 / aspect) : 640;
            if (upW * upH > 320_000) {
              const s = Math.sqrt(320_000 / (upW * upH));
              upW = Math.round(upW * s);
              upH = Math.round(upH * s);
            }
            upW = Math.max(ff.width, upW - (upW % 2));
            upH = Math.max(ff.height, upH - (upH % 2));
            if (upW > ff.width || upH > ff.height) {
              upCanvas.width = upW;
              upCanvas.height = upH;
              upCtx.imageSmoothingEnabled = true;
              upCtx.imageSmoothingQuality = 'high';
              upCtx.drawImage(img, 0, 0, upW, upH);
              const rgba = upCtx.getImageData(0, 0, upW, upH).data;
              const upRgb = new Uint8ClampedArray(upW * upH * 3);
              for (let p = 0, q = 0; p < rgba.length; p += 4, q += 3) {
                upRgb[q] = rgba[p];
                upRgb[q + 1] = rgba[p + 1];
                upRgb[q + 2] = rgba[p + 2];
              }
              const upDepthRaw = upsampleDepthColorGuided(
                pred.data,
                pred.width,
                pred.height,
                upRgb,
                upW,
                upH
              );
              const upDepth = refineDepthMicroDetail(normalizeDepthRobust(upDepthRaw), upRgb, upW, upH, 0.34);
              finalFrames[0] = {
                ...ff,
                width: upW,
                height: upH,
                rgb: upRgb,
                rawDepth: upDepth,
              };
            }
          } catch {
            // Keep existing HD grid
          }
        }
        upCanvas.width = 0;
        upCanvas.height = 0;
      }

      // Preserve only the HD Blob URLs referenced by the final keyframes; revoke all discarded frames
      const keptBlobUrls = new Set<string>();
      for (const f of finalFrames) {
        if (f.hdTextureUrl && f.hdTextureUrl.startsWith('blob:')) {
          keptBlobUrls.add(f.hdTextureUrl);
        }
      }
      if (focusFrame?.hdTextureUrl) keptBlobUrls.add(focusFrame.hdTextureUrl);
      revokeUnusedBlobs(keptBlobUrls);

      const duration =
        finalFrames.length > 1
          ? Math.max(0.5, ...finalFrames.map((f) => f.timestamp))
          : 0;
      const fps = finalFrames.length > 1 ? Math.max(4, Math.min(24, finalFrames.length / duration)) : 1;

      const maxFinalHd = Math.max(...finalFrames.map((f) => Math.max(f.hdWidth ?? 0, f.hdHeight ?? 0)));
      const finalScene: StudioScene = {
        id: `livescan-${Date.now()}`,
        title: `Live ${maxFinalHd >= 1500 ? '1080p' : '720p'} 3D Scan (${finalFrames.length} views)`,
        kind: finalFrames.length > 1 ? 'video' : 'photo',
        aspectRatio: finalFrames[0].width / Math.max(1, finalFrames[0].height),
        frames: finalFrames,
        fps,
        duration,
      };

      setJob({ share: 0.94, label: focusFrame ? 'Building your item in 3D' : 'Building the 3D surface', secondsLeft: null });
      await onFinishScan(finalScene, photogrammetry, outcome);
    } catch (err) {
      if (myFinishSession === sessionIdRef.current) {
        setStatusNote(
          err instanceof Error
            ? `Finalization issue: ${err.message}`
            : 'Could not finalize mesh — try capturing a few more overlapping views.'
        );
      }
    } finally {
      letSleep();
      setJob(null);
      setIsFinalizing(false);
    }
  };

  if (!open) return null;

  return (
    <div className="pointer-events-none fixed inset-0 z-40 flex flex-col justify-between">
      {/* Live Camera Viewfinder: PiP Corner Preview OR Full-Screen Aim Mode */}
      <div
        className={
          expandedCamera
            ? 'pointer-events-auto fixed inset-0 z-0 bg-black'
            : 'pointer-events-auto fixed top-16 right-3 z-20 w-36 overflow-hidden rounded-2xl border bg-black shadow-2xl transition-all sm:w-52'
        }
        style={{
          borderColor: captureFlash ? '#22D3EE' : 'rgba(255,255,255,0.16)',
        }}
      >
        <div
          className={expandedCamera ? 'relative h-full w-full' : 'relative aspect-[4/3] w-full'}
          onClick={(e) => void handleFocusTap(e)}
        >
          {/* Restarted, it gets a new element: iOS 27 draws a second camera stream in the same one too small */}
          <video
            key={cameraRun}
            ref={videoRef}
            playsInline
            muted
            autoPlay
            className="h-full w-full object-cover"
          />

          {pick && !isScanning && frameCount === 0 ? (
            <>
              <img src={pick.url} alt="The picture you tapped" className="absolute inset-0 h-full w-full object-cover" />
              {pick.overlay && (
                <img src={pick.overlay} alt="Outline around the item" className="absolute inset-0 h-full w-full object-cover" />
              )}
              {!pick.depth && <div className="absolute inset-0 animate-pulse bg-cyan-400/10" />}
            </>
          ) : inHand ? null : (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="h-8 w-8 rounded-full border border-cyan-300/60" />
            </div>
          )}

          <button
            type="button"
            hidden={inHand}
            onClick={(e) => {
              e.stopPropagation();
              setExpandedCamera((v) => !v);
            }}
            aria-label={expandedCamera ? 'Minimize camera to corner preview' : 'Expand camera viewfinder'}
            className={`absolute right-2 ${expandedCamera ? 'top-[calc(max(0.625rem,env(safe-area-inset-top))+64px)]' : 'bottom-2'} flex h-9 w-9 items-center justify-center rounded-lg bg-[#090B0F]/85 text-slate-100 hover:text-cyan-300`}
          >
            {expandedCamera ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
          </button>

          {!expandedCamera && (
            <div className="absolute top-2 left-2 rounded-md bg-[#090B0F]/85 px-2 py-0.5 font-mono text-[10px] tabular-nums text-cyan-200">
              LIVE CAM
            </div>
          )}
        </div>
      </div>

      {/* Top Live Scan Bar */}
      <div className="pointer-events-auto relative z-30 flex items-center justify-between gap-3 border-b border-white/10 bg-[#090B0F]/94 px-4 py-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <div className="flex min-w-0 items-center gap-2.5">
          <Scan className="h-4 w-4 shrink-0 text-cyan-400" aria-hidden="true" />
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold text-slate-100">{addTo ? 'Add the bottom' : 'Live Scan'}</div>
            <div className="truncate text-[11px] text-slate-400">
              {frameCount > 0 && (
                <>
                  <span className="tabular-nums text-cyan-300">{frameCount} pictures</span>
                  <span className="mx-1.5" aria-hidden="true">·</span>
                </>
              )}
              <span className="text-slate-300">{inHand ? 'In my hand' : trackingQuality}</span>
            </div>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {flash !== 'none' && !job && (
            <button
              type="button"
              onClick={() => void toggleFlash()}
              aria-pressed={flash === 'on'}
              className={`flex min-h-[44px] items-center gap-1.5 rounded-lg border px-3 text-xs font-medium ${
                flash === 'on' ? 'border-amber-300 bg-amber-300 text-slate-950' : 'border-white/12 bg-[#161B26] text-slate-200'
              }`}
            >
              <Zap className="h-4 w-4" aria-hidden="true" />
              <span>Flash</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              teardownHardware();
              onCancel();
            }}
            aria-label="Cancel live scan"
            className="flex min-h-[44px] items-center gap-1.5 rounded-lg border border-white/12 bg-[#161B26] px-3 text-xs font-medium text-slate-200 hover:bg-white/10"
          >
            <X className="h-4 w-4" />
            <span>Exit</span>
          </button>
        </div>
      </div>

      {/* Camera Error State */}
      {cameraError && (
        <div className="pointer-events-auto relative z-30 mx-auto my-auto max-w-sm rounded-2xl border border-rose-400/30 bg-[#12161E] p-6 text-center shadow-2xl">
          <h3 className="text-base font-semibold text-slate-100">Camera Access Required</h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">{cameraError}</p>
          <button
            type="button"
            onClick={() => {
              teardownHardware();
              onCancel();
            }}
            className="mt-4 min-h-[44px] w-full rounded-xl bg-cyan-400 text-xs font-semibold text-slate-950"
          >
            Back to Studio
          </button>
        </div>
      )}

      {!job && !cameraError && frameCount > 0 && telemetry?.hasOrientation && (
        <CoverageRing
          covered={covered}
          now={
            telemetry.headingDeg !== null && firstHeadingRef.current !== null
              ? ((telemetry.headingDeg - firstHeadingRef.current) / 360) * SLICES
              : null
          }
        />
      )}

      {job && (
        <div className="pointer-events-auto fixed inset-0 z-20 flex items-center justify-center bg-[#090B0F] px-5">
          <div className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5">
            <div className="text-xs tabular-nums text-slate-400">{Math.round(job.share * 100)}%</div>
            <div className="mt-1 text-sm font-semibold text-slate-100">{job.label}</div>
            <div className="mt-4 h-2 overflow-hidden rounded-full bg-white/10">
              <div
                // Some steps take a minute without news, and the gentle beat shows that it is still at work
                className="h-full animate-pulse rounded-full bg-cyan-400 transition-all duration-500 motion-reduce:animate-none"
                style={{ width: `${Math.round(job.share * 100)}%` }}
              />
            </div>
            <div className="mt-3 text-xs leading-relaxed text-slate-400">
              {job.secondsLeft !== null
                ? `About ${job.secondsLeft} seconds left in this step. `
                : inHand
                  ? `This takes about ${handAiIsSlow() ? 15 : 5} minutes, more for a long recording. `
                  : 'The whole build takes about 2 to 3 minutes. '}
              You can put the phone down. Keep this screen open.
            </div>
          </div>
        </div>
      )}

      {inHand && !cameraError && (
        <HandScanner
          videoRef={videoRef}
          sensorRef={trackerRef}
          cameraReady={cameraReady}
          flash={flash}
          depthScale={depthScale}
          checkAi={checkAi}
          onCamera={(on) => {
            if (on) {
              setCameraRun((n) => n + 1);
              return;
            }
            streamRef.current?.getTracks().forEach((t) => t.stop());
            streamRef.current = null;
            setCameraReady(false);
          }}
          onJob={setJob}
          onFinishScan={onFinishScan}
          onKeepScan={onKeepScan}
          onBack={() => setInHand(false)}
        />
      )}

      {/* Bottom Live Scan Controls Dock */}
      {!cameraError && !job && !inHand && (
        <div className="pointer-events-auto relative z-30 mx-auto w-full max-w-[780px] px-3 pb-[max(0.85rem,env(safe-area-inset-bottom))]">
          <div className="overflow-hidden rounded-2xl border border-white/12 bg-[#12161E]/95 shadow-2xl">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 bg-[#0D1017] px-4 py-2 text-xs">
              <span className="text-slate-200">
                {focusMode && frameCount === 0 && !isScanning && !isFinalizing
                  ? (pick?.note ?? 'Tap the item you want to scan')
                  : addTo && frameCount === 0 && !isScanning && !isFinalizing && cameraReady
                    ? 'Lay the item on its side so the bottom shows, then walk around it again like the first time'
                    : statusNote}
              </span>
              {engineMode === 'auto' && (
                <span className="flex items-center gap-2">
                  <span
                    className={
                      ai.state === 'ready'
                        ? 'text-emerald-300'
                        : ai.state === 'failed'
                          ? 'text-rose-300'
                          : 'text-amber-300'
                    }
                  >
                    {ai.state === 'ready'
                      ? aiIsFast()
                        ? 'Ready'
                        : 'Ready. Finishing takes longer on this phone'
                      : ai.state === 'failed'
                        ? `AI not loaded (${ai.note})`
                        : `AI loading. ${ai.note}`}
                  </span>
                  {ai.state === 'failed' && !isFinalizing && (
                    <button
                      type="button"
                      onClick={() => void checkAi()}
                      className="min-h-[34px] rounded-md bg-cyan-400 px-3 font-semibold text-slate-950"
                    >
                      Try again
                    </button>
                  )}
                </span>
              )}
              {isScanning && telemetry && !telemetry.hasOrientation && (
                <span className="text-amber-300">Motion sensor is off here, so tracking uses the pictures alone. Move slowly</span>
              )}
            </div>

            {/* Two ways to scan, chosen before starting. The bottom is always added by walking round again */}
            {!addTo && !isScanning && !isFinalizing && frameCount === 0 && (
              <div role="radiogroup" aria-label="How to scan" className="flex gap-2 border-b border-white/8 px-3 py-2.5">
                {([false, true] as const).map((hand) => (
                  <button
                    key={String(hand)}
                    type="button"
                    role="radio"
                    aria-checked={inHand === hand}
                    onClick={() => {
                      if (!hand) return;
                      dropPick();
                      setFocusMode(false);
                      setExpandedCamera(true);
                      setInHand(true);
                      void startSensor();
                    }}
                    className={`min-h-[52px] flex-1 rounded-xl border px-2 py-1.5 text-center ${
                      inHand === hand ? 'border-cyan-400/60 bg-cyan-400/15' : 'border-white/12 bg-[#191F2B]'
                    }`}
                  >
                    <span className="block text-sm font-semibold text-slate-100">{hand ? 'In my hand' : 'It stands still'}</span>
                    <span className="block text-xs text-slate-300">{hand ? 'You turn the item' : 'You walk around'}</span>
                  </button>
                ))}
              </div>
            )}

            {/* Settings step aside while scanning so the camera view stays clear */}
            {!isScanning && !isFinalizing && frameCount === 0 && (
              <div className="flex items-center justify-between gap-3 border-b border-white/8 px-4 py-2.5">
                <button
                  type="button"
                  role="switch"
                  aria-checked={focusMode}
                  onClick={() => {
                    setFocusMode((on) => !on);
                    dropPick();
                    setExpandedCamera(true);
                  }}
                  className="flex min-h-[44px] flex-1 items-center gap-3 text-left"
                >
                  <span className={`flex h-6 w-11 shrink-0 items-center rounded-full p-0.5 transition-colors ${focusMode ? 'justify-end bg-cyan-400' : 'justify-start bg-white/20'}`}>
                    <span className="h-5 w-5 rounded-full bg-white" />
                  </span>
                  <span className="text-sm font-medium text-slate-100">Focus on one item</span>
                </button>
                {focusMode && pick?.overlay && (
                  <button
                    type="button"
                    onClick={() =>
                      setPick({ ...pick, frame: { ...pick.frame, focusMask: undefined }, overlay: null, note: 'Tap the item you want to scan' })
                    }
                    className="min-h-[44px] rounded-lg border border-white/12 bg-[#191F2B] px-3 text-xs font-medium text-slate-100"
                  >
                    Clear
                  </button>
                )}
                {focusMode && pick && (
                  <button
                    type="button"
                    onClick={dropPick}
                    className="min-h-[44px] rounded-lg border border-white/12 bg-[#191F2B] px-3 text-xs font-medium text-slate-100"
                  >
                    Retake
                  </button>
                )}
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!cameraReady || isFinalizing || (focusMode && frameCount === 0 && !pick?.frame.focusMask)}
                  onClick={handleStartOrToggleScan}
                  className={`flex min-h-[46px] items-center gap-2 rounded-xl px-4 text-sm font-semibold transition-colors disabled:opacity-40 ${
                    isScanning
                      ? 'bg-amber-400 text-slate-950 hover:bg-amber-300'
                      : 'bg-cyan-400 text-slate-950 hover:bg-cyan-300'
                  }`}
                >
                  {isScanning ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                  <span>{isScanning ? 'Pause Scan' : frameCount > 0 ? 'Resume Scan' : 'Start Live Scan'}</span>
                </button>

                <button
                  type="button"
                  disabled={!cameraReady || isFinalizing}
                  onClick={() => void captureKeyframe(true)}
                  aria-label="Capture keyframe now"
                  className="flex min-h-[46px] items-center gap-1.5 rounded-xl border border-white/12 bg-[#191F2B] px-3.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40"
                >
                  <Camera className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                  <span className="hidden sm:inline">Snap Frame</span>
                </button>

                {frameCount > 0 && (
                  <button
                    type="button"
                    disabled={isFinalizing}
                    onClick={handleResetScan}
                    aria-label="Reset scan"
                    className="flex h-[46px] w-[46px] items-center justify-center rounded-xl border border-white/10 bg-[#191F2B] text-slate-300 hover:text-white disabled:opacity-40"
                  >
                    <RotateCcw className="h-4 w-4" />
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={frameCount === 0 || isFinalizing}
                onClick={() => void handleFinish()}
                className="flex min-h-[46px] items-center gap-2 rounded-xl border border-cyan-400/50 bg-cyan-400/15 px-4 text-sm font-semibold text-cyan-200 transition-colors hover:bg-cyan-400 hover:text-slate-950 disabled:opacity-35"
              >
                <Check className="h-4 w-4" aria-hidden="true" />
                <span>{isFinalizing ? 'Refining Mesh...' : `Finish (${frameCount})`}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Camera, Crosshair, Info, Scan, WifiOff, X } from './components/icons';
import { AboutBox } from './components/AboutBox';
import { SaveScan } from './components/SaveScan';
import { recallFusedSurface } from './engine/surfaceFusion';
import { withResult } from './engine/scanFile';
import type {
  CameraAction,
  CameraPreset,
  CameraStepType,
  DepthFrame,
  DockTab,
  ProcessingStatus,
  ReconstructionSettings,
  SceneStats,
  StudioScene,
  TouchControlMode,
  VideoRenderMode,
} from './types/studio';
import { Viewport3D } from './components/Viewport3D';
import { keepJournal } from './engine/journal';
import { StudioDock } from './components/StudioDock';
import { ImportSheet } from './components/ImportSheet';
import { LiveScanner } from './components/LiveScanner';
import { hasKeptHand } from './engine/handKeep';
import { MotionTrackerModal } from './components/MotionTrackerModal';
import { PWAInstallButton } from './components/PWAInstallButton';
import { useOnlineStatus } from './hooks/useOnlineStatus';
import {
  bakeVideoTo3DSequence,
  fusePhotoSetTo3DScene,
  reconstructPhotoScene,
  reconstructSingleVideoFrame,
} from './engine/mediaIngestion';
import { generateDemoVideoSequence, SAMPLE_PHOTOS } from './engine/sampleScenes';
import {
  exportCombinedSceneToOBJ,
  exportCombinedSceneToPLY,
  exportFrameToOBJ,
  exportFrameToPLY,
  exportItemToSolidSTL,
} from './engine/exporters';
import { buildSurfaceInBackground } from './engine/fusionClient';
import { preferredUnit, toUnit } from './engine/realSize';
import { makeObject, pictureFrom } from './engine/photoObjectFlow';
import { FourSidePicker } from './components/FourSidePicker';
import { ObjectPicker } from './components/ObjectPicker';
import { allowAiRetry } from './engine/depthEngine';
import { describeFusion, type ScanOutcome } from './engine/scanSolver';
import type { PhotogrammetryReport } from './engine/sceneFusion';

/** Shown next to the name, so it is always clear which version is running */
const APP_VERSION = 'v40';
keepJournal(APP_VERSION);

const INITIAL_SETTINGS: ReconstructionSettings = {
  viewMode: 'mesh',
  shadingFinish: 'realistic',
  depthScale: 1.05,
  diffusionPasses: 2,
  edgeThreshold: 0.16,
  pointSize: 2.6,
  gridDensity: 448,
  engineMode: 'auto',
  showGrid: true,
  invertDepth: false,
  autoBackside: true,
  backsideDepth: 0.85,
  fillHoles: true,
  trimBackground: true,
  itemOnly: true,
  engraving: 1,
  fillHoleStrength: 0.45,
};

export default function App() {
  const isOnline = useOnlineStatus();

  const [scene, setScene] = useState<StudioScene | null>(null);
  const [settings, setSettings] = useState<ReconstructionSettings>(INITIAL_SETTINGS);
  const [activeTab, setActiveTab] = useState<DockTab>('view');
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [touchMode, setTouchMode] = useState<TouchControlMode>('orbit');
  const [importOpen, setImportOpen] = useState(false);
  const [liveScanOpen, setLiveScanOpen] = useState(false);
  /** The finished item scan that the open scanner adds the bottom to */
  const [flipBase, setFlipBase] = useState<StudioScene | null>(null);
  const [aboutOpen, setAboutOpen] = useState(false);
  /** The last live scan, packed, and the file made from it and its result */
  const [keptScan, setKeptScan] = useState<{ get: Blob | (() => Promise<Blob>) } | null>(null);
  const [packing, setPacking] = useState(false);
  const tookRef = useRef<Pick<ScanOutcome, 'took' | 'slow'>>({});
  const [scanToSave, setScanToSave] = useState<File | null>(null);
  const [liveScanFrames, setLiveScanFrames] = useState<DepthFrame[]>([]);
  const [liveScanIndex, setLiveScanIndex] = useState(0);
  const liveSensorQuatRef = useRef<THREE.Quaternion | null>(null);
  const [fourSidesOpen, setFourSidesOpen] = useState(false);
  const [motionTrackOpen, setMotionTrackOpen] = useState(false);
  const [motionPreviewFrame, setMotionPreviewFrame] = useState<DepthFrame | null>(null);
  const [showMotionOverlay, setShowMotionOverlay] = useState(true);

  const [stats, setStats] = useState<SceneStats>({
    pointCount: 0,
    triangleCount: 0,
    engineLabel: 'Initializing',
    gridSize: '—',
  });

  // Video sequence playback & combined 3D scene state
  const [frameIndex, setFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [loop, setLoop] = useState(true);
  const [videoRenderMode, setVideoRenderMode] = useState<VideoRenderMode>('sequence');
  const [followCaptureCamera, setFollowCaptureCamera] = useState(true);

  // Camera action trigger counter
  const [cameraAction, setCameraAction] = useState<CameraAction | null>(null);
  const actionCounterRef = useRef(1);

  // Processing & notification state
  const [processing, setProcessing] = useState<ProcessingStatus>({
    active: false,
    stage: '',
    progress: 0,
  });
  const [notice, setNotice] = useState<string | null>(null);
  /** An in-hand scan was still being built when the app was closed */
  const [unfinishedHand, setUnfinishedHand] = useState(false);
  const [inHand, setInHand] = useState(false);
  useEffect(() => void hasKeptHand().then(setUnfinishedHand), []);
  const [exportFeedback, setExportFeedback] = useState<string | null>(null);
  /** A finished solid, waiting for the tap that saves it */
  const [solidFile, setSolidFile] = useState<File | null>(null);
  // A solid belongs to the model it was made from
  useEffect(() => setSolidFile(null), [scene]);

  const abortControllerRef = useRef<AbortController | null>(null);
  const reconSeqRef = useRef(0);
  const [canRetryAi, setCanRetryAi] = useState(false);
  /** The photo whose item is being picked */
  const [picking, setPicking] = useState<{ source: File | string; title: string } | null>(null);
  const lastLoadedSourceRef = useRef<{ kind: 'url'; url: string; title: string } | { kind: 'file'; file: File } | null>(
    null
  );

  const triggerCameraPreset = useCallback((preset: CameraPreset) => {
    setFollowCaptureCamera(false);
    actionCounterRef.current += 1;
    setCameraAction({ id: actionCounterRef.current, type: 'preset', preset });
  }, []);

  const triggerCameraStep = useCallback(
    (type: CameraStepType) => {
      setFollowCaptureCamera(false);
      actionCounterRef.current += 1;
      setCameraAction({ id: actionCounterRef.current, type });
    },
    []
  );

  // Load the showcase sample at full Ultra 720p AI Depth on initial launch so the viewport
  // immediately demonstrates true production 720p scan quality.
  useEffect(() => {
    let cancelled = false;
    const initialSample = SAMPLE_PHOTOS[0];
    const bootSource = {
      kind: 'url' as const,
      url: initialSample.imageUrl,
      title: initialSample.title,
    };
    lastLoadedSourceRef.current = bootSource;

    const bootSample = async () => {
      const effectiveMode = typeof navigator !== 'undefined' && !navigator.onLine ? 'local' : 'auto';
      setProcessing({
        active: true,
        stage: 'Loading 720p 3D preview',
        progress: 0.08,
        detail: initialSample.title,
      });
      try {
        const result = await reconstructPhotoScene(
          initialSample.imageUrl,
          initialSample.title,
          448,
          effectiveMode,
          (stage, progress, detail) => {
            if (!cancelled && lastLoadedSourceRef.current === bootSource) {
              setProcessing({ active: true, stage, progress, detail });
            }
          }
        );
        if (!cancelled && lastLoadedSourceRef.current === bootSource) {
          setScene(result.scene);
          setFrameIndex(0);
          setIsPlaying(false);
          triggerCameraPreset('studio');
        }
      } catch {
        // Fallback to procedural demo sequence if image decoding fails
        if (!cancelled && lastLoadedSourceRef.current === bootSource) {
          const demo = generateDemoVideoSequence();
          setScene(demo);
          setFrameIndex(0);
          setIsPlaying(true);
        }
      } finally {
        if (!cancelled && lastLoadedSourceRef.current === bootSource) {
          setProcessing({ active: false, stage: '', progress: 0 });
        }
      }
    };

    bootSample();
    return () => {
      cancelled = true;
    };
  }, [triggerCameraPreset]);

  // Interactive 3D video & 10 FPS motion track playback timer
  const totalTimelineFrames = scene?.motionTrack
    ? scene.motionTrack.frames.length
    : (scene?.frames[0]?.photoObject ? 1 : (scene?.frames.length ?? 0));

  useEffect(() => {
    if (!isPlaying || !scene || totalTimelineFrames <= 1) return;

    const baseFps = scene.motionTrack ? scene.motionTrack.captureFps : scene.fps;
    const fps = Math.max(2, baseFps * playbackRate);
    const intervalMs = Math.max(24, Math.round(1000 / fps));

    const timer = window.setInterval(() => {
      setFrameIndex((prev) => {
        const next = prev + 1;
        if (next >= totalTimelineFrames) {
          if (loop) return 0;
          setIsPlaying(false);
          return totalTimelineFrames - 1;
        }
        return next;
      });
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [isPlaying, scene, totalTimelineFrames, playbackRate, loop]);

  // Keyboard shortcuts: H toggles studio dock, Space toggles 3D video / motion track Play/Pause
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((prev) => !prev);
      } else if (e.code === 'Space' && totalTimelineFrames > 1) {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [totalTimelineFrames]);

  const applySettings = useCallback((patch: Partial<ReconstructionSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const runPhotoReconstruction = useCallback(
    async (input: File | string, title: string, density: number, mode = settings.engineMode) => {
      const seq = ++reconSeqRef.current;
      setNotice(null);
      setExportFeedback(null);
      setIsPlaying(false);
      setProcessing({
        active: true,
        stage: 'Preparing photo',
        progress: 0.05,
        detail: title,
      });

      try {
        const effectiveMode = !isOnline ? 'local' : mode;
        const result = await reconstructPhotoScene(
          input,
          title,
          density,
          effectiveMode,
          (stage, progress, detail) => {
            if (seq === reconSeqRef.current) {
              setProcessing({ active: true, stage, progress, detail });
            }
          }
        );

        if (seq !== reconSeqRef.current) return;
        await new Promise((r) => window.setTimeout(r, 0));
        if (seq !== reconSeqRef.current) return;
        setScene(result.scene);
        setFrameIndex(0);
        setIsPlaying(false);
        triggerCameraPreset('studio');
        if (result.notice) setNotice(result.notice);
        setCanRetryAi(Boolean(result.aiFailed));
      } catch (err) {
        if (seq === reconSeqRef.current) {
          setNotice(err instanceof Error ? err.message : 'Failed to reconstruct photo.');
        }
      } finally {
        if (seq === reconSeqRef.current) {
          setProcessing({ active: false, stage: '', progress: 0 });
        }
      }
    },
    [isOnline, settings.engineMode, triggerCameraPreset]
  );

  useEffect(() => {
    if (!notice) setCanRetryAi(false);
  }, [notice]);

  const handleRetryAi = useCallback(() => {
    const src = lastLoadedSourceRef.current;
    if (!src) return;
    allowAiRetry();
    if (src.kind === 'file') {
      void runPhotoReconstruction(src.file, src.file.name.replace(/\.[^/.]+$/, '') || 'Photo', settings.gridDensity);
    } else {
      void runPhotoReconstruction(src.url, src.title, settings.gridDensity);
    }
  }, [runPhotoReconstruction, settings.gridDensity]);

  const handleSelectPhotoFile = useCallback(
    (file: File) => {
      const cleanName = file.name.replace(/\.[^/.]+$/, '') || 'Captured Photo';
      if (isOnline && settings.engineMode === 'auto') {
        setPicking({ source: file, title: cleanName });
        return;
      }
      lastLoadedSourceRef.current = { kind: 'file', file };
      void runPhotoReconstruction(file, cleanName, settings.gridDensity);
    },
    [runPhotoReconstruction, settings.gridDensity, isOnline, settings.engineMode]
  );

  const showObject = useCallback(
    (made: StudioScene, message: string) => {
      reconSeqRef.current += 1;
      lastLoadedSourceRef.current = null;
      setProcessing({ active: false, stage: '', progress: 0 });
      setSettings((prev) => ({ ...prev, invertDepth: false, itemOnly: true }));
      setScene(made);
      setFrameIndex(0);
      setIsPlaying(false);
      setFollowCaptureCamera(false);
      setDockCollapsed(true);
      triggerCameraPreset('studio');
      setNotice(message);
    },
    [triggerCameraPreset]
  );

  const handleSelectSamplePhoto = useCallback(
    (imageUrl: string, title: string) => {
      lastLoadedSourceRef.current = { kind: 'url', url: imageUrl, title };
      void runPhotoReconstruction(imageUrl, title, settings.gridDensity);
    },
    [runPhotoReconstruction, settings.gridDensity]
  );

  const handleFusePhotoSet = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      if (files.length === 1) {
        handleSelectPhotoFile(files[0]);
        return;
      }

      reconSeqRef.current += 1;
      setNotice(null);
      setExportFeedback(null);
      setIsPlaying(false);
      setSettings((prev) => (prev.invertDepth ? { ...prev, invertDepth: false } : prev));
      lastLoadedSourceRef.current = null;

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setProcessing({
        active: true,
        stage: 'Preparing 720p multi-photo fusion',
        progress: 0.04,
        detail: `${files.length} overlapping photos`,
        cancellable: true,
      });

      try {
        const effectiveMode = !isOnline ? 'local' : settings.engineMode;
        const result = await fusePhotoSetTo3DScene(
          files,
          { engineMode: effectiveMode, depthScale: settings.depthScale },
          (info) => {
            setProcessing({
              active: true,
              stage: info.stage,
              progress: info.progress,
              detail: info.detail,
              currentFrame: info.currentFrame,
              totalFrames: info.totalFrames,
              cancellable: true,
            });
          },
          controller.signal
        );

        if (result.scene.frames.length > 1) {
          setProcessing({ active: true, stage: 'Building the 3D surface', progress: 0.97, detail: 'Almost done' });
          await buildSurfaceInBackground(result.scene.frames, { ...settings, invertDepth: false });
        }
        setScene(result.scene);
        setFrameIndex(0);
        setVideoRenderMode('combined');
        setFollowCaptureCamera(false);
        setIsPlaying(false);
        triggerCameraPreset('studio');

        const maxHdLong = Math.max(
          ...result.scene.frames.map((f) => Math.max(f.hdWidth ?? 0, f.hdHeight ?? 0))
        );
        const summary = describeFusion({
          quality: result.quality,
          surfaceGapPct: result.surfaceGapPct,
          limit: result.limit,
          usedViews: result.alignedCount,
          totalViews: result.alignedCount + result.skippedCount,
          noun: 'photos',
          resolution: maxHdLong >= 1500 ? '1080p' : '720p',
          fovDeg: result.photogrammetry.calibratedFovDeg,
        });
        const skipped =
          result.quality !== 'single' && result.skippedCount > 0
            ? ` ${result.skippedCount} skipped (not enough overlap).`
            : '';
        setNotice([summary + skipped, result.notice].filter(Boolean).join(' '));
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Multi-photo fusion failed.';
        if (!msg.toLowerCase().includes('cancel')) {
          setNotice(msg);
        }
      } finally {
        abortControllerRef.current = null;
        setProcessing({ active: false, stage: '', progress: 0 });
      }
    },
    [handleSelectPhotoFile, isOnline, settings, triggerCameraPreset]
  );

  const handleRebuildDensity = useCallback(
    (newDensity: number) => {
      setSettings((prev) => ({ ...prev, gridDensity: newDensity }));
      const last = lastLoadedSourceRef.current;
      if (!last || scene?.kind === 'video') return;
      if (last.kind === 'url') {
        void runPhotoReconstruction(last.url, last.title, newDensity);
      } else {
        const cleanName = last.file.name.replace(/\.[^/.]+$/, '') || 'Captured Photo';
        void runPhotoReconstruction(last.file, cleanName, newDensity);
      }
    },
    [runPhotoReconstruction, scene?.kind]
  );

  const handleLoadDemoVideo = useCallback(() => {
    setNotice(null);
    setExportFeedback(null);
    lastLoadedSourceRef.current = null;
    const demo = generateDemoVideoSequence(136, 102, 40);
    setScene(demo);
    setFrameIndex(0);
    setVideoRenderMode('combined');
    setFollowCaptureCamera(true);
    setIsPlaying(true);
  }, []);

  const handleCaptureVideoFrame = useCallback(
    async (file: File, timestampSec: number) => {
      const seq = ++reconSeqRef.current;
      setNotice(null);
      setExportFeedback(null);
      setIsPlaying(false);
      lastLoadedSourceRef.current = null;
      setProcessing({
        active: true,
        stage: 'Extracting video frame',
        progress: 0.08,
        detail: `${timestampSec.toFixed(2)}s`,
      });

      try {
        const effectiveMode = !isOnline ? 'local' : settings.engineMode;
        const result = await reconstructSingleVideoFrame(
          file,
          timestampSec,
          settings.gridDensity,
          effectiveMode,
          (stage, progress, detail) => {
            if (seq === reconSeqRef.current) {
              setProcessing({ active: true, stage, progress, detail });
            }
          }
        );
        if (seq !== reconSeqRef.current) return;
        setScene(result.scene);
        setFrameIndex(0);
        triggerCameraPreset('studio');
        if (result.notice) setNotice(result.notice);
      } catch (err) {
        if (seq === reconSeqRef.current) {
          setNotice(err instanceof Error ? err.message : 'Failed to extract video frame.');
        }
      } finally {
        if (seq === reconSeqRef.current) {
          setProcessing({ active: false, stage: '', progress: 0 });
        }
      }
    },
    [isOnline, settings.engineMode, settings.gridDensity, triggerCameraPreset]
  );

  const handleBakeVideoSequence = useCallback(
    async (file: File, frameCount: number, maxDim: number) => {
      reconSeqRef.current += 1;
      setNotice(null);
      setExportFeedback(null);
      setIsPlaying(false);
      setSettings((prev) => (prev.invertDepth ? { ...prev, invertDepth: false } : prev));
      lastLoadedSourceRef.current = null;

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setProcessing({
        active: true,
        stage: 'Preparing video sequence',
        progress: 0.04,
        detail: file.name,
        cancellable: true,
      });

      try {
        const effectiveMode = !isOnline ? 'local' : settings.engineMode;
        const result = await bakeVideoTo3DSequence(
          file,
          { frameCount, maxDim, engineMode: effectiveMode, depthScale: settings.depthScale },
          (info) => {
            setProcessing({
              active: true,
              stage: info.stage,
              progress: info.progress,
              detail: info.detail,
              currentFrame: info.currentFrame,
              totalFrames: info.totalFrames,
              cancellable: true,
            });
          },
          controller.signal
        );

        setScene(result.scene);
        setFrameIndex(0);
        setVideoRenderMode('combined');
        setFollowCaptureCamera(true);
        setIsPlaying(true);
        if (result.notice) setNotice(result.notice);
      } catch (err) {
        if (!controller.signal.aborted) {
          setNotice(err instanceof Error ? err.message : 'Could not convert video to 3D sequence.');
        }
      } finally {
        abortControllerRef.current = null;
        setProcessing({ active: false, stage: '', progress: 0 });
      }
    },
    [isOnline, settings.depthScale, settings.engineMode]
  );

  const activeFrame =
    scene && scene.frames.length > 0
      ? scene.frames[Math.min(frameIndex, scene.frames.length - 1)]
      : null;

  const isCombinedVideoActive = Boolean(
    scene && ((scene.frames.length > 1 && videoRenderMode === 'combined') || scene.frames[0]?.photoObject)
  );

  const handleVideoRenderModeChange = useCallback(
    (mode: VideoRenderMode) => {
      setVideoRenderMode(mode);
      setExportFeedback(null);
      if (mode === 'combined') {
        if (isPlaying) {
          setFollowCaptureCamera(true);
        } else {
          setFollowCaptureCamera(false);
          triggerCameraPreset('studio');
        }
      } else {
        setFollowCaptureCamera(false);
        triggerCameraPreset('studio');
      }
    },
    [isPlaying, triggerCameraPreset]
  );

  const handleExportOBJ = useCallback(
    (withMaterial: boolean) => {
      if (!activeFrame || !scene) return;
      if (isCombinedVideoActive) {
        const res = exportCombinedSceneToOBJ(scene.frames, settings, scene.title);
        setExportFeedback(
          `Downloaded combined ${scene.frames.length}-view model ${res.filename} (${res.vertices.toLocaleString()} verts · ${res.triangles.toLocaleString()} tris).`
        );
        return;
      }
      const frameTag = scene.frames.length > 1 ? `${scene.title}_f${frameIndex + 1}` : scene.title;
      const res = exportFrameToOBJ(activeFrame, settings, frameTag, withMaterial);
      setExportFeedback(
        withMaterial
          ? `Downloaded ${res.filename} + MTL + Albedo PNG (${res.triangles.toLocaleString()} tris).`
          : `Downloaded ${res.filename} (${res.vertices.toLocaleString()} verts · ${res.triangles.toLocaleString()} tris).`
      );
    },
    [activeFrame, frameIndex, isCombinedVideoActive, scene, settings]
  );

  const handleExportSolid = useCallback(
    async (heightMm: number) => {
      if (!scene) return;
      const seq = reconSeqRef.current;
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      setExportFeedback(null);
      setSolidFile(null);
      setProcessing({ active: true, stage: 'Making a solid...', progress: 0.5, detail: 'Usually under half a minute', cancellable: true });
      let message: string | null;
      let made: File | null = null;
      try {
        const res = await exportItemToSolidSTL(scene.frames, settings, scene.title, heightMm, controller.signal);
        made = res?.file ?? null;
        const unit = preferredUnit();
        const [w, d, h] = (res?.sizeMm ?? [0, 0, 0]).map((mm) => Math.round(toUnit(mm, unit) * 10) / 10);
        message = res
          ? `Your solid is ready to save: ${h} ${unit} tall, ${w} × ${d} ${unit} across, sealed all around.${stats.loneItem?.mmPerUnit ? '' : ' That size comes from the height you typed.'}`
          : "There isn't enough of this item to make a solid. Scan it again, going all the way around it.";
      } catch (err) {
        console.warn('Solid export failed:', err);
        message = controller.signal.aborted ? null : "Couldn't make the solid this time. Close other apps and try again.";
      }
      if (abortControllerRef.current === controller) abortControllerRef.current = null;
      if (seq !== reconSeqRef.current) return;
      setProcessing({ active: false, stage: '', progress: 0 });
      setSolidFile(made);
      setExportFeedback(message);
    },
    [scene, settings, stats.loneItem]
  );

  const handleExportPLY = useCallback(
    (mode: 'mesh' | 'points') => {
      if (!activeFrame || !scene) return;
      if (isCombinedVideoActive) {
        const res = exportCombinedSceneToPLY(scene.frames, settings, scene.title, mode);
        setExportFeedback(
          mode === 'points'
            ? `Downloaded combined point cloud ${res.filename} (${res.vertices.toLocaleString()} colored 3D points).`
            : `Downloaded combined 3D mesh ${res.filename} (${res.vertices.toLocaleString()} verts · ${res.triangles.toLocaleString()} tris).`
        );
        return;
      }
      const frameTag = scene.frames.length > 1 ? `${scene.title}_f${frameIndex + 1}` : scene.title;
      const res = exportFrameToPLY(activeFrame, settings, frameTag, mode);
      setExportFeedback(
        mode === 'points'
          ? `Downloaded ${res.filename} (${res.vertices.toLocaleString()} colored 3D points).`
          : `Downloaded ${res.filename} (${res.vertices.toLocaleString()} verts · ${res.triangles.toLocaleString()} tris).`
      );
    },
    [activeFrame, frameIndex, isCombinedVideoActive, scene, settings]
  );

  const openScanner = useCallback((base: StudioScene | null) => {
    setFlipBase(base);
    setKeptScan(null);
    reconSeqRef.current += 1;
    abortControllerRef.current?.abort();
    lastLoadedSourceRef.current = null;
    setProcessing({ active: false, stage: '', progress: 0 });
    setSettings((prev) => (prev.invertDepth ? { ...prev, invertDepth: false } : prev));
    setIsPlaying(false);
    setNotice(null);
    setUnfinishedHand(false);
    setExportFeedback(null);
    setLiveScanFrames([]);
    setLiveScanIndex(0);
    setLiveScanOpen(true);
  }, []);
  const handleStartLiveScan = useCallback(() => openScanner(null), [openScanner]);
  const closeAbout = useCallback(() => setAboutOpen(false), []);

  const handleLiveFramesUpdate = useCallback((frames: DepthFrame[], idx: number) => {
    setLiveScanFrames(frames);
    setLiveScanIndex(idx);
  }, []);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const handleFinishLiveScan = useCallback(
    async (finalScene: StudioScene, photogrammetry?: PhotogrammetryReport, outcome?: ScanOutcome) => {
      // The scanner's own progress card stays up until the model is really ready to look at
      const began = performance.now();
      const built = await buildSurfaceInBackground(finalScene.frames, { ...settingsRef.current, invertDepth: false, itemOnly: true });
      tookRef.current = { took: outcome?.took && [...outcome.took, Math.round((performance.now() - began) / 1000)], slow: outcome?.slow };
      const item = built?.item;
      const focused = finalScene.frames.some((f) => f.focusMask);
      if (outcome?.focusPicture?.hdTextureUrl && outcome.focusPicture.focusMask && item !== 'isolated') {
        // The scan lost the item, but the picture it was picked on is enough to build the whole thing
        try {
          const made = await makeObject(await pictureFrom(outcome.focusPicture.hdTextureUrl), outcome.focusPicture.focusMask, [], 'Scanned item');
          if (made) {
            setLiveScanOpen(false);
            setLiveScanFrames([]);
            showObject(
              made,
              `The scan couldn't follow your item (${finalScene.frames.length} of ${outcome.scannedViews} views lined up), so this was built from the picture you tapped. Hidden sides are a best guess.`
            );
            return;
          }
        } catch (err) {
          console.warn('Could not build the item from its picture:', err);
        }
      }
      setLiveScanOpen(false);
      setLiveScanFrames([]);
      setSettings((prev) => ({ ...prev, invertDepth: false, itemOnly: true }));
      setScene(finalScene);
      setFrameIndex(0);
      setFollowCaptureCamera(false);
      setIsPlaying(false);
      if (finalScene.frames.length > 1) {
        setDockCollapsed(true);
        setVideoRenderMode('combined');
      } else {
        setVideoRenderMode('sequence');
      }
      triggerCameraPreset('studio');
      const maxLiveHd = Math.max(
        ...finalScene.frames.map((f) => Math.max(f.hdWidth ?? 0, f.hdHeight ?? 0))
      );
      const resolution = maxLiveHd >= 1500 ? '1080p' : '720p';
      if (outcome?.kind) {
        const around = built?.aroundDeg ?? 0;
        const lost = outcome.scannedViews - (outcome.followed ?? outcome.scannedViews);
        setNotice(
          (outcome.inHand
            ? `Your item, built from ${outcome.followed} pictures of it in your hand.`
            : outcome.allSides
            ? `Your item from all sides, built from both scans (${finalScene.frames.length} views).`
            : outcome.kind === 'item'
            ? `Your item, built from ${outcome.followed} pictures.` +
              (around && around < 330 ? ` You went about ${around}° around it, so the rest is filled in.` : '')
            : `The room, built from ${outcome.followed} pictures.`) +
            (!outcome.allSides && lost > outcome.scannedViews * 0.1 ? ` ${lost} pictures couldn't be placed, often from moving fast or plain walls.` : '')
        );
        return;
      }
      setNotice(
        outcome && outcome.scannedViews > 1
          ? describeFusion({
              quality: outcome.quality,
              surfaceGapPct: outcome.surfaceGapPct,
              limit: outcome.limit,
              usedViews: finalScene.frames.length,
              totalViews: outcome.scannedViews,
              noun: 'views',
              resolution,
              fovDeg: photogrammetry?.calibratedFovDeg,
            }) +
              (built?.aroundDeg && outcome.quality !== 'single' ? ` You covered about ${built.aroundDeg}° of the 360° around it.` : '') +
              (item === 'isolated'
                ? ' Showing just your item.'
                : item === 'not-found' || (outcome.focusWanted && !focused)
                  ? " Couldn't lift your item out cleanly, so this is the whole scene."
                  : '')
          : `${resolution} model built from one view. Scan from more angles for full 3D.`
      );
    },
    [triggerCameraPreset, showObject]
  );

  const handleUpdateSettings = useCallback(
    async (patch: Partial<ReconstructionSettings>) => {
      // These rebuild a merged scan from scratch. Do that off the page, so the screen never locks up.
      const rebuilds = 'trimBackground' in patch || 'itemOnly' in patch || 'fillHoles' in patch;
      if (rebuilds && scene && scene.frames.length > 1 && !scene.frames[0].photoObject && videoRenderMode === 'combined') {
        const seq = reconSeqRef.current;
        setProcessing({ active: true, stage: 'Rebuilding the 3D surface', progress: 0.5, detail: 'Takes up to a minute' });
        await buildSurfaceInBackground(scene.frames, { ...settingsRef.current, ...patch });
        if (seq !== reconSeqRef.current) return;
        setProcessing({ active: false, stage: '', progress: 0 });
        applySettings(patch);
        if ('itemOnly' in patch) triggerCameraPreset('studio');
        return;
      }
      applySettings(patch);
    },
    [scene, videoRenderMode, applySettings, triggerCameraPreset]
  );

  const handleStartMotionTrack = useCallback(() => {
    reconSeqRef.current += 1;
    abortControllerRef.current?.abort();
    lastLoadedSourceRef.current = null;
    setProcessing({ active: false, stage: '', progress: 0 });
    setSettings((prev) => (prev.invertDepth ? { ...prev, invertDepth: false } : prev));
    setIsPlaying(false);
    setNotice(null);
    setExportFeedback(null);
    setLiveScanOpen(false);
    setLiveScanFrames([]);
    setMotionPreviewFrame(null);
    setMotionTrackOpen(true);
  }, []);

  const handleStaticScenePreview = useCallback(
    (bgFrame: DepthFrame | null) => {
      setMotionPreviewFrame(bgFrame);
      if (bgFrame) {
        triggerCameraPreset('studio');
      }
    },
    [triggerCameraPreset]
  );

  const handleFinishMotionTrack = useCallback(
    (finalScene: StudioScene) => {
      setMotionTrackOpen(false);
      setMotionPreviewFrame(null);
      setSettings((prev) => (prev.invertDepth ? { ...prev, invertDepth: false } : prev));
      setScene(finalScene);
      setFrameIndex(0);
      setVideoRenderMode('sequence');
      setFollowCaptureCamera(false);
      setShowMotionOverlay(true);
      setPlaybackRate(1);
      setIsPlaying(true);
      triggerCameraPreset('studio');

      const mt = finalScene.motionTrack;
      if (mt) {
        setNotice(
          `Tracked ${mt.frames.length} frames at ${mt.captureFps} FPS (${mt.durationSec.toFixed(1)}s) · 3D travel ${mt.totalDistance3D.toFixed(2)}u · peak ${mt.peakSpeed3D.toFixed(2)}u/s.`
        );
      }
    },
    [triggerCameraPreset]
  );

  // A scan of one thing that stood on the floor: turned over and scanned again, it gets its bottom too
  const spot = scene?.id.startsWith('livescan-') ? scene.frames[0]?.scanItem : undefined;
  const canAddBottom = Boolean(spot && !spot.allSides && scene!.frames.every((f) => f.distance));
  const offerScan = async () => {
    if (!keptScan || !scene || packing) return;
    let recording: Blob;
    setPacking(true);
    try {
      recording = typeof keptScan.get === 'function' ? await keptScan.get() : keptScan.get;
    } catch (err) {
      console.warn('Packing the scan failed:', err);
      setNotice("The scan couldn't be packed. Try again");
      return;
    } finally {
      setPacking(false);
    }
    const made = recallFusedSurface(scene.frames, settings);
    const when = new Date();
    const two = (n: number) => String(n).padStart(2, '0');
    const name = `scan-${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())}-${two(when.getHours())}${two(when.getMinutes())}.dfscan`;
    const note = { app: APP_VERSION, title: scene.title, ...tookRef.current, views: scene.frames.length, triangles: made?.triangleCount, item: made?.item, spot: scene.frames[0]?.scanItem };
    setScanToSave(new File([withResult(recording, note, made && { positions: made.positions, indices: made.indices, colors: made.colors })], name, { type: recording.type }));
  };
  const livePreviewActive = liveScanOpen && liveScanFrames.length > 0;
  const motionPreviewActive = motionTrackOpen && Boolean(motionPreviewFrame);
  const modalHudActive = liveScanOpen || motionTrackOpen;

  return (
    <div className="relative h-dvh w-screen overflow-hidden bg-[#090B0F] text-slate-100 select-none">
      {/* Full-bleed 100% Unobstructed 3D Studio Viewport (Also serves as real-time Live Scan & Motion Track baseline canvas) */}
      <Viewport3D
        frame={
          motionPreviewActive
            ? motionPreviewFrame
            : livePreviewActive
              ? null
              : isCombinedVideoActive
                ? null
                : activeFrame
        }
        combinedFrames={
          motionPreviewActive
            ? null
            : livePreviewActive
              ? liveScanFrames
              : isCombinedVideoActive
                ? scene?.frames ?? null
                : null
        }
        motionTrack={
          !livePreviewActive && !motionTrackOpen ? (scene?.motionTrack ?? null) : null
        }
        showMotionOverlay={showMotionOverlay}
        activeFrameIndex={livePreviewActive ? liveScanIndex : frameIndex}
        followCaptureCamera={
          livePreviewActive || motionTrackOpen ? false : isCombinedVideoActive && followCaptureCamera
        }
        showPathOverlay={livePreviewActive}
        livePointCloudPreview={livePreviewActive}
        liveSensorQuatRef={liveSensorQuatRef}
        onUserCameraTakeover={() => setFollowCaptureCamera(false)}
        settings={settings}
        touchMode={touchMode}
        cameraAction={cameraAction}
        onStatsChange={setStats}
        resting={liveScanOpen && inHand}
      />

      {/* Minimal 3-Zone Top App Bar (Hidden while LiveScanner or MotionTracker overlay is active) */}
      {!modalHudActive && (
        <header className="pointer-events-none fixed inset-x-0 top-0 z-30 flex items-center justify-between gap-2 sm:gap-4 bg-[#090B0F]/92 px-3 sm:px-4 py-2.5 border-b border-white/8 pt-[max(0.625rem,env(safe-area-inset-top))]">
          {/* Zone 1: Single-line Brand Wordmark */}
          <div className="pointer-events-auto flex items-center gap-2 shrink-0">
            <span className="text-sm sm:text-base font-bold tracking-tight text-slate-50 whitespace-nowrap">
              DepthForge 3D
            </span>
            {/* The tap area is taller and wider than it looks, so a thumb can hit it */}
            <button
              type="button"
              onClick={() => setAboutOpen(true)}
              aria-label={`About this app, version ${APP_VERSION.slice(1)}`}
              className="-my-2 -ml-2 flex min-h-[44px] items-center gap-1 rounded-lg px-2 text-[11px] font-medium text-slate-400 hover:text-cyan-300"
            >
              <span>{APP_VERSION}</span>
              <Info className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          {/* Zone 2: Quiet Unboxed Scene Metadata (Zero Pills) */}
          <div className="hidden min-w-0 items-center gap-2 text-xs text-slate-400 md:flex">
            <span className="truncate font-medium text-slate-200">{scene?.title ?? 'Studio Scene'}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums whitespace-nowrap">
              {stats.pointCount.toLocaleString()} pts
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums whitespace-nowrap">
              {stats.triangleCount.toLocaleString()} tris
            </span>
            <span aria-hidden="true">·</span>
            <span className="whitespace-nowrap text-slate-400">{stats.engineLabel}</span>
          </div>

          {/* Zone 3: Motion Track + Live Scan Shortcuts + Conditional PWA Install + Primary Import CTA */}
          <div className="pointer-events-auto flex items-center gap-1 min-[380px]:gap-1.5 sm:gap-2 shrink-0">
            <PWAInstallButton />
            <button
              type="button"
              onClick={handleStartMotionTrack}
              title="3D Motion Tracker (10 FPS)"
              aria-label="Motion tracker"
              className="flex min-h-[38px] sm:min-h-[40px] items-center gap-1.5 rounded-lg border border-amber-400/40 bg-[#1B1914] px-2 min-[380px]:px-2.5 sm:px-3 py-1.5 sm:py-2 text-xs font-medium text-amber-200 whitespace-nowrap shrink-0 transition-colors hover:border-amber-300 hover:bg-[#242118]"
            >
              <Crosshair className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
              <span className="hidden min-[560px]:inline">Track</span>
            </button>
            <button
              type="button"
              onClick={handleStartLiveScan}
              className="flex min-h-[38px] sm:min-h-[40px] items-center gap-1.5 rounded-lg border border-cyan-400/40 bg-[#121C25] px-2 min-[380px]:px-2.5 sm:px-3 py-1.5 sm:py-2 text-xs font-medium text-cyan-200 whitespace-nowrap shrink-0 transition-colors hover:border-cyan-300 hover:bg-[#162633]"
            >
              <Scan className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
              <span>
                <span className="hidden min-[560px]:inline">Live </span>Scan
              </span>
            </button>
            <button
              type="button"
              onClick={() => setImportOpen(true)}
              className="flex min-h-[38px] sm:min-h-[40px] items-center gap-1.5 sm:gap-2 rounded-lg bg-cyan-400 px-2 min-[380px]:px-2.5 sm:px-3.5 py-1.5 sm:py-2 text-xs font-semibold text-slate-950 whitespace-nowrap shrink-0 transition-colors hover:bg-cyan-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
            >
              <Camera className="h-3.5 w-3.5 sm:h-4 sm:w-4" aria-hidden="true" />
              <span>
                <span className="hidden min-[480px]:inline">Capture / </span>Import
              </span>
            </button>
          </div>
        </header>
      )}

      {aboutOpen && <AboutBox version={APP_VERSION} onClose={closeAbout} />}

      {/* Non-intrusive Offline Mode Banner (No pulsating dots) */}
      {!isOnline && (
        <div className="pointer-events-auto fixed top-16 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-lg border border-amber-400/30 bg-[#1B1710] px-3 py-1.5 text-xs text-amber-200 shadow-lg">
          <WifiOff className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
          <span>Offline — Using local on-device depth diffusion</span>
        </div>
      )}

      {unfinishedHand && !notice && !processing.active && !liveScanOpen && (
        <div
          className={`pointer-events-auto fixed left-1/2 z-30 flex w-max max-w-[92vw] -translate-x-1/2 items-center gap-2 rounded-xl border border-white/12 bg-[#12161E] py-2 pr-2 pl-4 text-sm text-slate-200 shadow-xl ${
            !isOnline ? 'top-28' : 'top-16'
          }`}
        >
          <span>Your last in-hand scan isn't finished</span>
          <button type="button" onClick={handleStartLiveScan} className="min-h-[36px] shrink-0 rounded-lg bg-cyan-400 px-3 text-xs font-semibold text-slate-950">
            Open
          </button>
          <button
            type="button"
            onClick={() => setUnfinishedHand(false)}
            aria-label="Not now"
            className="flex h-8 w-8 items-center justify-center rounded-md text-slate-400 hover:bg-white/8 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Dismissible Contextual Notice Toast */}
      {notice && !processing.active && (
        <div
          className={`pointer-events-auto fixed left-1/2 z-30 flex w-max max-w-[92vw] -translate-x-1/2 items-center gap-3 rounded-xl border border-white/12 bg-[#12161E] px-4 py-2.5 text-xs text-slate-200 shadow-xl ${
            !isOnline ? 'top-28' : 'top-16'
          }`}
        >
          <span>{notice}</span>
          {canRetryAi && (
            <button
              type="button"
              onClick={handleRetryAi}
              className="min-h-[36px] shrink-0 rounded-lg bg-cyan-400 px-3 text-xs font-semibold text-slate-950"
            >
              Try again
            </button>
          )}
          <button
            type="button"
            onClick={() => setNotice(null)}
            aria-label="Dismiss notice"
            className="flex h-7 w-7 items-center justify-center rounded-md text-slate-400 hover:bg-white/8 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {scene?.id.startsWith('livescan-') && (canAddBottom || keptScan) && !modalHudActive && !processing.active && dockCollapsed && (
        <div className="pointer-events-none fixed inset-x-0 bottom-[calc(max(0.85rem,env(safe-area-inset-bottom))+72px)] z-20 flex justify-center gap-2 px-3">
          {canAddBottom && (
            <button
              type="button"
              onClick={() => openScanner(scene)}
              className="pointer-events-auto flex min-h-[44px] items-center gap-2 rounded-xl border border-cyan-400/40 bg-[#121C25] px-4 text-sm font-medium text-cyan-200 whitespace-nowrap shadow-xl hover:border-cyan-300"
            >
              <Scan className="h-4 w-4 text-cyan-400" aria-hidden="true" />
              <span>Add the bottom</span>
            </button>
          )}
          {keptScan && (
            <button
              type="button"
              disabled={packing}
              onClick={() => void offerScan()}
              className="pointer-events-auto flex min-h-[44px] items-center rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100 whitespace-nowrap shadow-xl hover:border-white/30"
            >
              {packing ? 'Packing it' : 'Save scan'}
            </button>
          )}
        </div>
      )}
      {scanToSave && <SaveScan file={scanToSave} onClose={() => setScanToSave(null)} />}

      {/* Processing Progress Modal (Photo AI Depth or Multi-Frame Video Baking) */}
      {processing.active && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/72 p-4">
          <div className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5 shadow-2xl">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-100">{processing.stage}</h3>
              <span className="font-mono text-xs tabular-nums text-cyan-300">
                {Math.round(processing.progress * 100)}%
              </span>
            </div>
            {processing.detail && (
              <p className="mt-1 truncate text-xs text-slate-400">{processing.detail}</p>
            )}
            <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-cyan-400 transition-all duration-150"
                style={{ width: `${Math.max(4, Math.min(100, processing.progress * 100))}%` }}
              />
            </div>
            {processing.cancellable && (
              <button
                type="button"
                onClick={() => abortControllerRef.current?.abort()}
                className="mt-4 min-h-[42px] w-full rounded-xl border border-white/12 bg-[#191F2B] text-xs font-medium text-slate-200 transition-colors hover:bg-white/8"
              >
                Cancel Conversion
              </button>
            )}
          </div>
        </div>
      )}

      {/* Unified Collapsible Bottom Studio Control Dock (Hidden while LiveScanner or MotionTracker dock is active) */}
      {!modalHudActive && (
        <StudioDock
          scene={scene}
          settings={settings}
          onUpdateSettings={handleUpdateSettings}
          onRebuildDensity={handleRebuildDensity}
          activeTab={activeTab}
          onTabChange={setActiveTab}
          collapsed={dockCollapsed}
          onToggleCollapse={() => setDockCollapsed((c) => !c)}
          touchMode={touchMode}
          onTouchModeChange={setTouchMode}
          onCameraPreset={triggerCameraPreset}
          onCameraStep={triggerCameraStep}
          isPlaying={isPlaying}
          onTogglePlay={() => setIsPlaying((p) => !p)}
          frameIndex={frameIndex}
          onSeekFrame={(idx) => {
            setIsPlaying(false);
            setFrameIndex(idx);
          }}
          playbackRate={playbackRate}
          onPlaybackRateChange={setPlaybackRate}
          loop={loop}
          onToggleLoop={() => setLoop((l) => !l)}
          videoRenderMode={videoRenderMode}
          onVideoRenderModeChange={handleVideoRenderModeChange}
          followCaptureCamera={followCaptureCamera}
          onResumeCaptureCamera={() => setFollowCaptureCamera(true)}
          showMotionOverlay={showMotionOverlay}
          onToggleMotionOverlay={() => setShowMotionOverlay((v) => !v)}
          onExportOBJ={handleExportOBJ}
          onExportPLY={handleExportPLY}
          loneItem={stats.loneItem}
          onExportSolid={handleExportSolid}
          solidFile={solidFile}
          onForgetSolid={() => {
            setSolidFile(null);
            setExportFeedback(null);
          }}
          exportFeedback={exportFeedback}
        />
      )}

      {/* Live Multi-Sensor 3D Scanner Overlay (Streams smooth live point-cloud preview to Viewport3D) */}
      <LiveScanner
        open={liveScanOpen}
        appVersion={APP_VERSION}
        engineMode={settings.engineMode}
        depthScale={settings.depthScale}
        liveSensorQuatRef={liveSensorQuatRef}
        onEngineModeChange={(engineMode) => handleUpdateSettings({ engineMode })}
        onLiveFramesUpdate={handleLiveFramesUpdate}
        onFinishScan={handleFinishLiveScan}
        onCancel={() => {
          setLiveScanOpen(false);
          setLiveScanFrames([]);
        }}
        onInHand={setInHand}
        addTo={flipBase}
        onKeepScan={(get) => setKeptScan(get && { get })}
        onAddFailed={(why) => {
          setLiveScanOpen(false);
          setLiveScanFrames([]);
          setNotice(why);
        }}
      />

      {/* Steady-Cam 3D Motion Tracker Overlay (Static Scene Point Cloud + 10 FPS Trigger + 3D Rebuild) */}
      <MotionTrackerModal
        open={motionTrackOpen}
        engineMode={settings.engineMode}
        depthScale={settings.depthScale}
        onEngineModeChange={(engineMode) => handleUpdateSettings({ engineMode })}
        onStaticScenePreview={handleStaticScenePreview}
        onFinishMotionTrack={handleFinishMotionTrack}
        onCancel={() => {
          setMotionTrackOpen(false);
          setMotionPreviewFrame(null);
        }}
      />

      <ObjectPicker
        source={picking?.source ?? null}
        title={picking?.title ?? 'Photo'}
        onDone={(made) => {
          setPicking(null);
          showObject(made, 'Built from one photo. The sides the camera saw are real; the hidden ones are a best guess.');
        }}
        onWholePhoto={() => {
          const p = picking;
          setPicking(null);
          if (p && p.source instanceof File) {
            lastLoadedSourceRef.current = { kind: 'file', file: p.source };
            void runPhotoReconstruction(p.source, p.title, settings.gridDensity);
          }
        }}
        onCancel={() => setPicking(null)}
      />

      <FourSidePicker
        open={fourSidesOpen}
        onDone={(made, message) => {
          setFourSidesOpen(false);
          showObject(made, message);
        }}
        onCancel={() => setFourSidesOpen(false)}
      />

      {/* Capture / Upload / Video-to-3D Sheet */}
      <ImportSheet
        open={importOpen}
        engineMode={settings.engineMode}
        onEngineModeChange={(engineMode) => handleUpdateSettings({ engineMode })}
        photoDensity={settings.gridDensity}
        onPhotoDensityChange={(gridDensity) => handleUpdateSettings({ gridDensity })}
        onClose={() => setImportOpen(false)}
        onStartLiveScan={handleStartLiveScan}
        onStartFourSides={() => setFourSidesOpen(true)}
        onStartMotionTrack={handleStartMotionTrack}
        onSelectPhotoFile={handleSelectPhotoFile}
        onSelectSamplePhoto={handleSelectSamplePhoto}
        onFusePhotoSet={handleFusePhotoSet}
        onLoadDemoVideo={handleLoadDemoVideo}
        onCaptureVideoFrame={handleCaptureVideoFrame}
        onBakeVideoSequence={handleBakeVideoSequence}
      />
    </div>
  );
}

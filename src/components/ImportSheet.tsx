import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, Crosshair, Film, Image as ImageIcon, Layers, Play, Plus, RefreshCw, Rotate3d, Scan, X } from './icons';
import type { DepthEngineMode } from '../types/studio';
import { SAMPLE_PHOTOS } from '../engine/sampleScenes';

interface ImportSheetProps {
  open: boolean;
  engineMode: DepthEngineMode;
  onEngineModeChange: (mode: DepthEngineMode) => void;
  photoDensity: number;
  onPhotoDensityChange: (density: number) => void;
  onClose: () => void;
  onStartLiveScan: () => void;
  onStartFourSides: () => void;
  onStartMotionTrack: () => void;
  onSelectPhotoFile: (file: File) => void;
  onSelectSamplePhoto: (imageUrl: string, title: string) => void;
  onFusePhotoSet: (files: File[]) => void;
  onLoadDemoVideo: () => void;
  onCaptureVideoFrame: (file: File, timestampSec: number) => void;
  onBakeVideoSequence: (file: File, frameCount: number, maxDim: number) => void;
}

interface StagedFusionPhoto {
  id: string;
  file: File;
  url: string;
}

const MAX_FUSION_PHOTOS = 12;

export const ImportSheet: React.FC<ImportSheetProps> = ({
  open,
  engineMode,
  onEngineModeChange,
  photoDensity,
  onPhotoDensityChange,
  onClose,
  onStartLiveScan,
  onStartFourSides,
  onStartMotionTrack,
  onSelectPhotoFile,
  onSelectSamplePhoto,
  onFusePhotoSet,
  onLoadDemoVideo,
  onCaptureVideoFrame,
  onBakeVideoSequence,
}) => {
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const fusionCameraInputRef = useRef<HTMLInputElement | null>(null);
  const fusionGalleryInputRef = useRef<HTMLInputElement | null>(null);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);

  const [stagedVideoFile, setStagedVideoFile] = useState<File | null>(null);
  const [stagedVideoUrl, setStagedVideoUrl] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoTime, setVideoTime] = useState(0);
  const [frameCount, setFrameCount] = useState(48);
  const [videoGridDim, setVideoGridDim] = useState(144);
  const [fusionMode, setFusionMode] = useState(false);
  const [stagedFusionPhotos, setStagedFusionPhotos] = useState<StagedFusionPhoto[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // In-app camera shutter state (keeps Android Chrome foregrounded & avoids 50MP intent OOM resets)
  const [inAppCameraTarget, setInAppCameraTarget] = useState<'single' | 'fusion' | null>(null);
  const [cameraFacing, setCameraFacing] = useState<'environment' | 'user'>('environment');
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const quickCamVideoRef = useRef<HTMLVideoElement | null>(null);
  const quickCamStreamRef = useRef<MediaStream | null>(null);

  const stopQuickCamera = useCallback(() => {
    const stream = quickCamStreamRef.current;
    if (stream) {
      for (const track of stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      quickCamStreamRef.current = null;
    }
    if (quickCamVideoRef.current) {
      quickCamVideoRef.current.srcObject = null;
    }
    setCameraReady(false);
  }, []);

  useEffect(() => {
    if (!open) {
      stopQuickCamera();
      setInAppCameraTarget(null);
      return;
    }
  }, [open, stopQuickCamera]);

  useEffect(() => {
    if (!open || !inAppCameraTarget) {
      stopQuickCamera();
      return;
    }

    let cancelled = false;
    setCameraReady(false);
    setCameraBusy(false);

    const startCam = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        // Fallback silently to native capture input if getUserMedia is unavailable
        const target = inAppCameraTarget;
        setInAppCameraTarget(null);
        if (target === 'fusion') {
          fusionCameraInputRef.current?.click();
        } else {
          cameraInputRef.current?.click();
        }
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: cameraFacing },
            width: { ideal: 3840 },
            height: { ideal: 2160 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        quickCamStreamRef.current = stream;
        if (quickCamVideoRef.current) {
          quickCamVideoRef.current.srcObject = stream;
          await quickCamVideoRef.current.play().catch(() => {});
        }
        if (!cancelled) {
          setCameraReady(true);
          setErrorMsg(null);
        }
      } catch {
        if (cancelled) return;
        const target = inAppCameraTarget;
        setInAppCameraTarget(null);
        if (target === 'fusion') {
          fusionCameraInputRef.current?.click();
        } else {
          cameraInputRef.current?.click();
        }
      }
    };

    void startCam();
    return () => {
      cancelled = true;
      stopQuickCamera();
    };
  }, [open, inAppCameraTarget, cameraFacing, stopQuickCamera]);

  useEffect(() => {
    if (!stagedVideoFile) {
      setStagedVideoUrl(null);
      setVideoDuration(0);
      setVideoTime(0);
      return;
    }
    const url = URL.createObjectURL(stagedVideoFile);
    setStagedVideoUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [stagedVideoFile]);

  const stagedFusionRef = useRef<StagedFusionPhoto[]>([]);
  stagedFusionRef.current = stagedFusionPhotos;
  useEffect(() => {
    return () => {
      for (const item of stagedFusionRef.current) {
        URL.revokeObjectURL(item.url);
      }
    };
  }, []);

  if (!open) return null;

  const isValidImageFile = (file: File) =>
    file.type.startsWith('image/') ||
    /\.(jpe?g|png|webp|gif|bmp|heic|heif|avif)$/i.test(file.name);

  const handlePhotoChosen = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!isValidImageFile(file)) {
      setErrorMsg('Please select a valid image file (JPG, PNG, or WebP).');
      return;
    }
    setErrorMsg(null);
    onSelectPhotoFile(file);
    onClose();
  };

  const handleVideoChosen = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!file.type.startsWith('video/')) {
      setErrorMsg('Please select a valid video file (MP4, WebM, or MOV).');
      return;
    }
    setErrorMsg(null);
    setStagedVideoFile(file);
  };

  const handleScrubPreview = (val: number) => {
    setVideoTime(val);
    if (previewVideoRef.current) {
      previewVideoRef.current.currentTime = val;
    }
  };

  const clearVideoStage = () => {
    setStagedVideoFile(null);
    setErrorMsg(null);
  };

  const clearFusionStage = () => {
    for (const item of stagedFusionPhotos) {
      URL.revokeObjectURL(item.url);
    }
    setStagedFusionPhotos([]);
    setFusionMode(false);
    setErrorMsg(null);
  };

  const addFusionFiles = (validFiles: File[]) => {
    if (validFiles.length === 0) return;
    setErrorMsg(null);
    setStagedFusionPhotos((prev) => {
      const slotsLeft = Math.max(0, MAX_FUSION_PHOTOS - prev.length);
      const toAdd = validFiles.slice(0, slotsLeft).map((file, idx) => ({
        id: `${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 7)}`,
        file,
        url: URL.createObjectURL(file),
      }));
      if (validFiles.length > slotsLeft) {
        setErrorMsg(`Capped at ${MAX_FUSION_PHOTOS} photos to keep 720p fusion smooth on mobile.`);
      }
      return [...prev, ...toAdd];
    });
  };

  const handleFusionPhotosAdded = (e: React.ChangeEvent<HTMLInputElement>) => {
    // Copy first: clearing the input empties its live FileList too, which silently dropped every photo
    const fileList = Array.from(e.target.files ?? []);
    e.target.value = '';
    if (fileList.length === 0) return;

    const validFiles: File[] = [];
    for (let i = 0; i < fileList.length; i++) {
      const f = fileList[i];
      if (isValidImageFile(f)) {
        validFiles.push(f);
      }
    }
    if (validFiles.length === 0) {
      setErrorMsg('Please select valid image files (JPG, PNG, or WebP).');
      return;
    }

    addFusionFiles(validFiles);
  };

  const handleRemoveFusionPhoto = (id: string) => {
    setStagedFusionPhotos((prev) => {
      const target = prev.find((p) => p.id === id);
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((p) => p.id !== id);
    });
  };

  const handleSnapInAppPhoto = async () => {
    const video = quickCamVideoRef.current;
    if (!video || video.videoWidth < 16 || video.videoHeight < 16 || cameraBusy) return;
    setCameraBusy(true);
    try {
      const srcW = video.videoWidth;
      const srcH = video.videoHeight;
      const wantFullHd = inAppCameraTarget === 'fusion' || photoDensity >= 576;
      const maxSide = inAppCameraTarget === 'fusion' ? 1920 : 4096;
      const scale = Math.max(srcW, srcH) > maxSide ? maxSide / Math.max(srcW, srcH) : 1;
      const dstW = Math.max(32, Math.round(srcW * scale));
      const dstH = Math.max(32, Math.round(srcH * scale));

      const capCanvas = document.createElement('canvas');
      capCanvas.width = dstW;
      capCanvas.height = dstH;
      const ctx = capCanvas.getContext('2d');
      if (!ctx) throw new Error('Camera capture canvas unavailable');
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(video, 0, 0, dstW, dstH);

      const blob = await new Promise<Blob | null>((resolve) =>
        capCanvas.toBlob(resolve, 'image/jpeg', wantFullHd ? 0.94 : 0.92)
      );
      capCanvas.width = 0;
      capCanvas.height = 0;

      if (!blob) throw new Error('Failed to capture camera frame');
      const target = inAppCameraTarget;
      const file = new File([blob], `camera-photo-${Date.now()}.jpg`, { type: 'image/jpeg' });

      if (target === 'fusion') {
        stopQuickCamera();
        setInAppCameraTarget(null);
        addFusionFiles([file]);
      } else {
        stopQuickCamera();
        setInAppCameraTarget(null);
        onSelectPhotoFile(file);
        onClose();
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Camera capture failed.');
      setCameraBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-black/75 sm:items-center sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Capture or Import Media"
    >
      <div className="flex max-h-[90vh] w-full max-w-xl flex-col overflow-hidden rounded-t-3xl border border-white/10 bg-[#12161E] shadow-2xl sm:rounded-2xl">
        {/* Mobile grab handle */}
        <div className="mx-auto mt-3 h-1 w-10 rounded-full bg-white/15 sm:hidden" />

        <div className="flex items-center justify-between border-b border-white/8 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              {inAppCameraTarget
                ? inAppCameraTarget === 'fusion'
                  ? 'Snap Multi-Photo Angle'
                  : 'Take Photo for 3D'
                : stagedVideoFile
                  ? 'Convert Video to 3D'
                  : fusionMode
                    ? 'Multi-Photo HD Depth Fusion'
                    : 'Capture or Import Media'}
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              {inAppCameraTarget
                ? 'In-app Full HD shutter keeps the 3D studio active without leaving your browser tab.'
                : stagedVideoFile
                  ? 'Extract a single frame or bake the full clip into an interactive 3D scene.'
                  : fusionMode
                    ? 'Snap or select 2–12 overlapping photos — high-density alignment & up to 1080p HD textures.'
                    : 'Reconstruct any photo or video locally on device with depth diffusion.'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              stopQuickCamera();
              setInAppCameraTarget(null);
              clearVideoStage();
              clearFusionStage();
              onClose();
            }}
            aria-label="Close import sheet"
            className="flex h-11 w-11 items-center justify-center rounded-xl text-slate-400 transition-colors hover:bg-white/6 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="overflow-y-auto px-5 py-5">
          {errorMsg && (
            <div className="mb-4 rounded-xl border border-rose-500/35 bg-rose-950/50 px-4 py-3 text-xs text-rose-200">
              {errorMsg}
            </div>
          )}

          {/* Hidden native inputs for Android camera & gallery */}
          <input
            ref={cameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={handlePhotoChosen}
          />
          <input
            ref={photoInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={handlePhotoChosen}
          />
          <input
            ref={videoInputRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={handleVideoChosen}
          />
          <input
            ref={fusionCameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={handleFusionPhotosAdded}
          />
          <input
            ref={fusionGalleryInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={handleFusionPhotosAdded}
          />

          {/* Depth engine mode selector */}
          {!inAppCameraTarget && (
            <div className="mb-3 flex items-center justify-between gap-3 rounded-xl border border-white/8 bg-[#0D1017] p-3">
              <div className="min-w-0">
                <div className="text-xs font-medium text-slate-200">Depth Engine</div>
                <div className="text-[11px] text-slate-400">
                  {engineMode === 'auto'
                    ? 'On-device AI Depth Anything V2 with local fallback'
                    : 'Instant local depth diffusion (fastest for long videos)'}
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1 rounded-lg bg-[#161B26] p-1">
                <button
                  type="button"
                  onClick={() => onEngineModeChange('auto')}
                  className={`min-h-[34px] rounded-md px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                    engineMode === 'auto'
                      ? 'bg-cyan-400 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  AI Auto
                </button>
                <button
                  type="button"
                  onClick={() => onEngineModeChange('local')}
                  className={`min-h-[34px] rounded-md px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                    engineMode === 'local'
                      ? 'bg-cyan-400 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Fast Local
                </button>
              </div>
            </div>
          )}

          {/* Photo / Single-Frame Resolution Selector (hidden during multi-photo fusion where HD is always on) */}
          {!inAppCameraTarget && !fusionMode && !stagedVideoFile && (
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/8 bg-[#0D1017] p-3">
              <div className="min-w-0">
                <div className="text-xs font-medium text-slate-200">Photo Quality</div>
                <div className="text-[11px] text-slate-400">
                  {photoDensity >= 768
                    ? 'Densest 3D mesh + full 4K photo colors (whole-photo mode)'
                    : photoDensity >= 576
                    ? 'Max-density 1080p 3D mesh + crisp 1920×1080 Full HD texture'
                    : photoDensity >= 384
                      ? 'Dense 720p 3D mesh + crisp 1280×720 HD texture (crash-safe)'
                      : 'Fast single-image 3D mesh grid'}
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1 rounded-lg bg-[#161B26] p-1">
                {[
                  { val: 176, label: 'Std' },
                  { val: 224, label: 'High' },
                  { val: 448, label: '720p HD' },
                  { val: 640, label: '1080p HD' },
                  { val: 800, label: '4K' },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => onPhotoDensityChange(opt.val)}
                    className={`min-h-[34px] rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      photoDensity === opt.val
                        ? 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {inAppCameraTarget ? (
            /* In-App Crash-Safe HD Camera Shutter View */
            <div className="space-y-3.5">
              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-2xl border border-white/12 bg-black">
                <video
                  ref={quickCamVideoRef}
                  autoPlay
                  playsInline
                  muted
                  className="h-full w-full object-cover"
                />
                {!cameraReady && (
                  <div className="absolute inset-0 flex items-center justify-center bg-black/70 text-xs text-slate-300">
                    Starting HD camera...
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => setCameraFacing((f) => (f === 'environment' ? 'user' : 'environment'))}
                  aria-label="Flip camera"
                  className="absolute top-3 right-3 flex h-10 w-10 items-center justify-center rounded-xl border border-white/15 bg-black/65 text-slate-100 hover:bg-black/85"
                >
                  <RefreshCw className="h-4 w-4" />
                </button>
              </div>

              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => {
                    stopQuickCamera();
                    setInAppCameraTarget(null);
                  }}
                  className="min-h-[48px] rounded-xl border border-white/12 px-4 text-xs font-medium text-slate-300 hover:bg-white/5"
                >
                  Back
                </button>
                <button
                  type="button"
                  disabled={!cameraReady || cameraBusy}
                  onClick={handleSnapInAppPhoto}
                  className="flex min-h-[48px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-300 disabled:opacity-45"
                >
                  <Camera className="h-4 w-4" aria-hidden="true" />
                  <span>{cameraBusy ? 'Capturing...' : 'Snap HD Photo'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const target = inAppCameraTarget;
                    stopQuickCamera();
                    setInAppCameraTarget(null);
                    if (target === 'fusion') {
                      fusionCameraInputRef.current?.click();
                    } else {
                      cameraInputRef.current?.click();
                    }
                  }}
                  className="min-h-[48px] rounded-xl border border-white/12 bg-[#171C26] px-3 text-[11px] font-medium text-slate-300 hover:text-white"
                >
                  System Cam
                </button>
              </div>
            </div>
          ) : fusionMode ? (
            /* Multi-Photo 720p Fusion Staging View */
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  disabled={stagedFusionPhotos.length >= MAX_FUSION_PHOTOS}
                  onClick={() => setInAppCameraTarget('fusion')}
                  className="flex min-h-[54px] items-center justify-center gap-2 rounded-xl border border-cyan-400/45 bg-[#122230] px-3 text-xs font-semibold text-cyan-200 transition-colors hover:border-cyan-300 hover:bg-[#162C3E] disabled:opacity-40"
                >
                  <Camera className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                  <span>Take Photo (+1)</span>
                </button>
                <button
                  type="button"
                  disabled={stagedFusionPhotos.length >= MAX_FUSION_PHOTOS}
                  onClick={() => fusionGalleryInputRef.current?.click()}
                  className="flex min-h-[54px] items-center justify-center gap-2 rounded-xl border border-white/12 bg-[#191F2B] px-3 text-xs font-semibold text-slate-100 transition-colors hover:border-cyan-400/50 hover:bg-[#202736] disabled:opacity-40"
                >
                  <Plus className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                  <span>Add From Gallery</span>
                </button>
              </div>

              <div className="rounded-xl border border-white/8 bg-[#0D1017] p-3.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">Captured Angles (High-Density HD)</span>
                  <span className="font-mono tabular-nums text-cyan-300">
                    {stagedFusionPhotos.length}/{MAX_FUSION_PHOTOS} photos
                  </span>
                </div>

                {stagedFusionPhotos.length === 0 ? (
                  <p className="mt-3 text-center text-xs leading-relaxed text-slate-400 py-5">
                    Snap or pick 2–12 photos moving around your subject with ~50% overlap between shots. Every angle is auto-aligned with photogrammetry and fused at high density with crisp HD/1080p textures.
                  </p>
                ) : (
                  <div className="mt-3 grid grid-cols-3 gap-2.5 sm:grid-cols-4">
                    {stagedFusionPhotos.map((item, idx) => (
                      <div
                        key={item.id}
                        className="group relative aspect-[4/3] overflow-hidden rounded-lg border border-white/12 bg-black"
                      >
                        <img
                          src={item.url}
                          alt={`Fusion angle ${idx + 1}`}
                          className="h-full w-full object-cover"
                        />
                        <div className="absolute bottom-1 left-1 rounded bg-[#090B0F]/85 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
                          {idx === 0 ? '#1 Anchor' : `#${idx + 1}`}
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRemoveFusionPhoto(item.id)}
                          aria-label={`Remove photo ${idx + 1}`}
                          className="absolute top-1 right-1 flex h-6 w-6 items-center justify-center rounded-md bg-[#090B0F]/85 text-slate-200 hover:bg-rose-500 hover:text-white"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex gap-2.5">
                <button
                  type="button"
                  onClick={clearFusionStage}
                  className="min-h-[46px] rounded-xl border border-white/12 px-4 text-xs font-medium text-slate-300 hover:bg-white/5"
                >
                  Back
                </button>
                <button
                  type="button"
                  disabled={stagedFusionPhotos.length < 2}
                  onClick={() => {
                    const files = stagedFusionPhotos.map((p) => p.file);
                    clearFusionStage();
                    onClose();
                    onFusePhotoSet(files);
                  }}
                  className="flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-300 disabled:opacity-40"
                >
                  <Layers className="h-4 w-4" aria-hidden="true" />
                  <span>
                    {stagedFusionPhotos.length < 2
                      ? 'Add at least 2 photos'
                      : `Auto-Align & Fuse HD (${stagedFusionPhotos.length})`}
                  </span>
                </button>
              </div>
            </div>
          ) : !stagedVideoFile ? (
            <>
              {/* Hero Live 3D Sensor Scan Trigger */}
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onStartLiveScan();
                }}
                className="mb-2.5 flex min-h-[64px] w-full items-center justify-between gap-3 rounded-xl border border-cyan-400/50 bg-[#10202C] px-4 py-3 text-left transition-colors hover:border-cyan-300 hover:bg-[#142938]"
              >
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-cyan-400 text-slate-950">
                    <Scan className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-slate-50">
                      Live 3D Sensor Scan
                    </div>
                    <div className="text-[11px] text-cyan-200/80">
                      Uses phone Gyro, Accelerometer &amp; Camera with live high-res 3D build preview
                    </div>
                  </div>
                </div>
                <span className="text-xs font-semibold text-cyan-300 whitespace-nowrap">Start</span>
              </button>

              {/* 3D Motion Tracker (Steady-Cam 10 FPS Trigger) */}
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onStartMotionTrack();
                }}
                className="mb-2.5 flex min-h-[64px] w-full items-center justify-between gap-3 rounded-xl border border-amber-400/40 bg-[#1A1916] px-4 py-3 text-left transition-colors hover:border-amber-300/75 hover:bg-[#222019]"
              >
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-amber-400/45 bg-amber-400/15 text-amber-300">
                    <Crosshair className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-slate-50">
                      3D Motion Tracker (10 FPS)
                    </div>
                    <div className="text-[11px] text-slate-300">
                      Scans static 3D point cloud, waits steady for motion, rebuilds &amp; tracks object in 3D
                    </div>
                  </div>
                </div>
                <span className="text-xs font-semibold text-amber-300 whitespace-nowrap">Arm</span>
              </button>

              {/* Four photos, a quarter turn apart */}
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onStartFourSides();
                }}
                className="mb-3 flex min-h-[64px] w-full items-center justify-between gap-3 rounded-xl border border-cyan-400/60 bg-[#12222E] px-4 py-3 text-left transition-colors hover:border-cyan-300 hover:bg-[#172B3A]"
              >
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-400/40 bg-cyan-400/15 text-cyan-300">
                    <Rotate3d className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-slate-50">4 or 8 Photos to 3D Object</div>
                    <div className="text-[11px] text-slate-300">Walk around it and take 4 pictures, or 8 for a closer shape</div>
                  </div>
                </div>
                <span className="text-xs font-semibold text-cyan-300 whitespace-nowrap">Start</span>
              </button>

              {/* Multi-Photo 720p HD Fusion Trigger */}
              <button
                type="button"
                onClick={() => {
                  setErrorMsg(null);
                  setFusionMode(true);
                }}
                className="mb-3 flex min-h-[64px] w-full items-center justify-between gap-3 rounded-xl border border-cyan-400/35 bg-[#121A26] px-4 py-3 text-left transition-colors hover:border-cyan-300/70 hover:bg-[#172233]"
              >
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-400/40 bg-cyan-400/15 text-cyan-300">
                    <Layers className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-slate-50">
                      Multi-Photo HD Depth Fusion
                    </div>
                    <div className="text-[11px] text-slate-300">
                      Combine overlapping photos into a high-density 3D mesh with up to 1080p textures
                    </div>
                  </div>
                </div>
                <span className="text-xs font-semibold text-cyan-300 whitespace-nowrap">Combine</span>
              </button>

              {/* Primary capture & upload actions */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <button
                  type="button"
                  onClick={() => setInAppCameraTarget('single')}
                  className="flex min-h-[84px] flex-col items-start justify-between rounded-xl border border-cyan-400/35 bg-[#131C26] p-4 text-left transition-colors hover:border-cyan-400/70 hover:bg-[#162330]"
                >
                  <Camera className="h-5 w-5 text-cyan-400" aria-hidden="true" />
                  <div>
                    <div className="text-sm font-semibold text-slate-100">Take Photo</div>
                    <div className="text-[11px] text-slate-400">Quick camera, up to 4K video quality</div>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => photoInputRef.current?.click()}
                  className="flex min-h-[84px] flex-col items-start justify-between rounded-xl border border-white/10 bg-[#171C26] p-4 text-left transition-colors hover:border-white/25 hover:bg-[#1D2330]"
                >
                  <ImageIcon className="h-5 w-5 text-slate-200" aria-hidden="true" />
                  <div>
                    <div className="text-sm font-semibold text-slate-100">Upload Photo</div>
                    <div className="text-[11px] text-slate-400">Best quality: tap this, then Take Photo. Keeps full 4K</div>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => videoInputRef.current?.click()}
                  className="flex min-h-[84px] flex-col items-start justify-between rounded-xl border border-white/10 bg-[#171C26] p-4 text-left transition-colors hover:border-white/25 hover:bg-[#1D2330]"
                >
                  <Film className="h-5 w-5 text-slate-200" aria-hidden="true" />
                  <div>
                    <div className="text-sm font-semibold text-slate-100">Upload Video</div>
                    <div className="text-[11px] text-slate-400">3D scene or frame</div>
                  </div>
                </button>
              </div>

              {/* Studio sample scenes */}
              <div className="mt-6">
                <h3 className="text-xs font-semibold text-slate-300">Studio Samples</h3>
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {SAMPLE_PHOTOS.map((sample) => (
                    <button
                      key={sample.id}
                      type="button"
                      onClick={() => {
                        onSelectSamplePhoto(sample.imageUrl, sample.title);
                        onClose();
                      }}
                      className="group flex items-center gap-3 rounded-xl border border-white/8 bg-[#0D1017] p-2.5 text-left transition-colors hover:border-cyan-400/45 hover:bg-[#141A24]"
                    >
                      <div className="h-14 w-16 shrink-0 overflow-hidden rounded-lg bg-[#191F2B]">
                        <img
                          src={sample.imageUrl}
                          alt={sample.title}
                          referrerPolicy="no-referrer"
                          className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-105"
                        />
                      </div>
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium text-slate-100">
                          {sample.title}
                        </div>
                        <div className="mt-0.5 truncate text-[11px] text-slate-400">
                          {sample.subtitle}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>

                {/* Built-in interactive 3D video sequence demo */}
                <button
                  type="button"
                  onClick={() => {
                    onLoadDemoVideo();
                    onClose();
                  }}
                  className="mt-3 flex min-h-[56px] w-full items-center justify-between gap-3 rounded-xl border border-white/10 bg-[#0D1017] px-4 py-3 text-left transition-colors hover:border-cyan-400/45 hover:bg-[#141A24]"
                >
                  <div className="flex items-center gap-3">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-300">
                      <Play className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div>
                      <div className="text-sm font-medium text-slate-100">
                        Sculpted Monument Orbit (40-Frame 3D Clip)
                      </div>
                      <div className="text-[11px] text-slate-400">
                        Geometrically aligned 3D capture path with volumetric fusion
                      </div>
                    </div>
                  </div>
                  <span className="text-xs font-medium text-cyan-300 whitespace-nowrap">Load</span>
                </button>
              </div>
            </>
          ) : (
            /* Staged Video Preview: Single Frame vs Full 3D Sequence */
            <div className="space-y-4">
              {stagedVideoUrl && (
                <div className="overflow-hidden rounded-xl border border-white/10 bg-black">
                  <video
                    ref={previewVideoRef}
                    src={stagedVideoUrl}
                    muted
                    playsInline
                    preload="metadata"
                    onLoadedMetadata={(e) => {
                      const d = e.currentTarget.duration;
                      const safeDur = Number.isFinite(d) && d > 0 ? d : 0;
                      setVideoDuration(safeDur);
                      setVideoTime(0);
                      if (safeDur > 0) {
                        // Recommend ~8 FPS dense sampling (40-108 frames) for high-overlap 3D alignment
                        const recommended = Math.min(108, Math.max(40, Math.round(safeDur * 8)));
                        setFrameCount(recommended);
                      }
                    }}
                    className="max-h-52 w-full object-contain"
                  />
                </div>
              )}

              {/* Scrub slider for single-frame capture */}
              <div className="rounded-xl border border-white/8 bg-[#0D1017] p-3.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">Pick Frame Timestamp</span>
                  <span className="font-mono tabular-nums text-cyan-300">
                    {videoTime.toFixed(2)}s / {videoDuration.toFixed(2)}s
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0.1, videoDuration)}
                  step={0.05}
                  value={videoTime}
                  onChange={(e) => handleScrubPreview(Number(e.target.value))}
                  className="timeline-slider mt-3 w-full"
                  aria-label="Video frame timestamp"
                />
                <button
                  type="button"
                  onClick={() => {
                    const file = stagedVideoFile;
                    clearVideoStage();
                    onClose();
                    onCaptureVideoFrame(file, videoTime);
                  }}
                  className="mt-3 flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-[#191F2B] px-4 py-2 text-xs font-semibold text-slate-100 transition-colors hover:border-cyan-400/50 hover:text-cyan-200"
                >
                  <Layers className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                  <span>Convert This Single Frame to 3D</span>
                </button>
              </div>

              {/* Full Video 3D Sequence Baking Config */}
              <div className="rounded-xl border border-cyan-400/25 bg-[#111924] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-100">
                    Bake Full Interactive 3D Sequence
                  </span>
                  <span className="font-mono text-xs tabular-nums text-cyan-300">
                    {frameCount} frames
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  Dense frame sampling ensures high overlap for accurate 6-DoF 3D alignment and seamless volumetric fusion.
                </p>

                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <div className="flex items-center justify-between text-[11px] text-slate-300">
                      <span>Sampled Frames (High Overlap)</span>
                      <span className="font-mono tabular-nums">{frameCount}</span>
                    </div>
                    <input
                      type="range"
                      min={24}
                      max={120}
                      step={4}
                      value={frameCount}
                      onChange={(e) => setFrameCount(Number(e.target.value))}
                      className="studio-slider mt-2 w-full"
                    />
                  </div>
                  <div>
                    <div className="flex items-center justify-between text-[11px] text-slate-300">
                      <span>Frame Mesh Grid</span>
                      <span className="font-mono tabular-nums">{videoGridDim}px</span>
                    </div>
                    <div className="mt-1.5 flex gap-1">
                      {[112, 144, 176].map((dim) => (
                        <button
                          key={dim}
                          type="button"
                          onClick={() => setVideoGridDim(dim)}
                          className={`min-h-[34px] flex-1 rounded-lg text-xs font-medium transition-colors ${
                            videoGridDim === dim
                              ? 'bg-cyan-400 text-slate-950'
                              : 'bg-[#191F2B] text-slate-300 hover:text-white'
                          }`}
                        >
                          {dim === 112 ? 'Fast' : dim === 144 ? 'Balanced' : 'Detail'}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="mt-4 flex gap-2.5">
                  <button
                    type="button"
                    onClick={clearVideoStage}
                    className="min-h-[44px] rounded-xl border border-white/12 px-4 text-xs font-medium text-slate-300 hover:bg-white/5"
                  >
                    Back
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const file = stagedVideoFile;
                      clearVideoStage();
                      onClose();
                      onBakeVideoSequence(file, frameCount, videoGridDim);
                    }}
                    className="flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-300"
                  >
                    <Film className="h-4 w-4" aria-hidden="true" />
                    <span>Build 3D Video Scene</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

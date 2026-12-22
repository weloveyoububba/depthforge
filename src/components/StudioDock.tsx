import React, { useEffect, useRef } from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Box,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Crosshair,
  Download,
  Eye,
  Grid3x3,
  Hand,
  Layers,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SkipBack,
  SkipForward,
  Sliders,
  Video,
  Wand2,
  ZoomIn,
  ZoomOut,
} from './icons';
import type {
  CameraPreset,
  CameraStepType,
  DockTab,
  ReconstructionSettings,
  ShadingFinish,
  StudioScene,
  TouchControlMode,
  VideoRenderMode,
  ViewMode,
} from '../types/studio';
import { SolidExport } from './SolidExport';

interface StudioDockProps {
  scene: StudioScene | null;
  settings: ReconstructionSettings;
  onUpdateSettings: (patch: Partial<ReconstructionSettings>) => void;
  onRebuildDensity: (newDensity: number) => void;
  activeTab: DockTab;
  onTabChange: (tab: DockTab) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  touchMode: TouchControlMode;
  onTouchModeChange: (mode: TouchControlMode) => void;
  onCameraPreset: (preset: CameraPreset) => void;
  onCameraStep: (type: CameraStepType) => void;
  // Video playback controls
  isPlaying: boolean;
  onTogglePlay: () => void;
  frameIndex: number;
  onSeekFrame: (index: number) => void;
  playbackRate: number;
  onPlaybackRateChange: (rate: number) => void;
  loop: boolean;
  onToggleLoop: () => void;
  // Combined 3D video scene fusion controls
  videoRenderMode: VideoRenderMode;
  onVideoRenderModeChange: (mode: VideoRenderMode) => void;
  followCaptureCamera: boolean;
  onResumeCaptureCamera: () => void;
  // 3D Motion Track overlay toggle
  showMotionOverlay?: boolean;
  onToggleMotionOverlay?: () => void;
  // Export actions
  onExportOBJ: (withMaterial: boolean) => void;
  onExportPLY: (mode: 'mesh' | 'points') => void;
  /** Set while one item is shown on its own */
  loneItem?: { mmPerUnit?: number };
  onExportSolid: (heightMm: number) => void;
  solidFile: File | null;
  onForgetSolid: () => void;
  exportFeedback: string | null;
}

const VIEW_MODES: { id: ViewMode; label: string }[] = [
  { id: 'mesh', label: 'Realistic Mesh' },
  { id: 'points', label: 'Point Cloud' },
  { id: 'wireframe', label: 'Wireframe' },
  { id: 'depth', label: 'Depth Map' },
];

const FINISHES: { id: ShadingFinish; label: string }[] = [
  { id: 'realistic', label: 'Studio PBR' },
  { id: 'matte', label: 'Clay Matte' },
  { id: 'gloss', label: 'Polished' },
];

const CAMERA_PRESETS: { id: CameraPreset; label: string }[] = [
  { id: 'front', label: 'Front' },
  { id: 'studio', label: '3/4 Orbit' },
  { id: 'side', label: 'Side' },
  { id: 'top', label: 'Top' },
  { id: 'reset', label: 'Reset' },
];

interface RepeatCameraButtonProps {
  label: string;
  onStep: () => void;
  children: React.ReactNode;
}

const RepeatCameraButton: React.FC<RepeatCameraButtonProps> = ({ label, onStep, children }) => {
  const onStepRef = useRef(onStep);
  onStepRef.current = onStep;
  const delayRef = useRef<number | null>(null);
  const intervalRef = useRef<number | null>(null);

  const stopRepeat = () => {
    if (delayRef.current !== null) {
      window.clearTimeout(delayRef.current);
      delayRef.current = null;
    }
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  };

  useEffect(() => stopRepeat, []);

  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onPointerDown={(e) => {
        if (e.button !== 0 && e.pointerType === 'mouse') return;
        e.preventDefault();
        stopRepeat();
        onStepRef.current();
        delayRef.current = window.setTimeout(() => {
          intervalRef.current = window.setInterval(() => {
            onStepRef.current();
          }, 95);
        }, 210);
      }}
      onPointerUp={stopRepeat}
      onPointerLeave={stopRepeat}
      onPointerCancel={stopRepeat}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onStepRef.current();
        }
      }}
      className="flex h-9 w-9 touch-none items-center justify-center rounded-lg bg-[#191F2B] text-slate-200 transition-colors hover:bg-[#232C3D] hover:text-cyan-300 active:bg-cyan-400 active:text-slate-950"
    >
      {children}
    </button>
  );
};

export const StudioDock: React.FC<StudioDockProps> = ({
  scene,
  settings,
  onUpdateSettings,
  onRebuildDensity,
  activeTab,
  onTabChange,
  collapsed,
  onToggleCollapse,
  touchMode,
  onTouchModeChange,
  onCameraPreset,
  onCameraStep,
  isPlaying,
  onTogglePlay,
  frameIndex,
  onSeekFrame,
  playbackRate,
  onPlaybackRateChange,
  loop,
  onToggleLoop,
  videoRenderMode,
  onVideoRenderModeChange,
  followCaptureCamera,
  onResumeCaptureCamera,
  showMotionOverlay = true,
  onToggleMotionOverlay,
  onExportOBJ,
  onExportPLY,
  loneItem,
  onExportSolid,
  solidFile,
  onForgetSolid,
  exportFeedback,
}) => {
  const isMotionTrack = Boolean(scene?.motionTrack && scene.motionTrack.frames.length > 0);
  const totalFrames = isMotionTrack
    ? scene!.motionTrack!.frames.length
    : (scene?.frames[0]?.photoObject ? 1 : (scene?.frames.length ?? 1));
  const isVideo = totalFrames > 1;
  const activeFrame =
    scene && scene.frames.length > 0
      ? scene.frames[Math.min(frameIndex, scene.frames.length - 1)]
      : undefined;
  const activeMotionFrame = isMotionTrack
    ? scene!.motionTrack!.frames[Math.min(frameIndex, totalFrames - 1)]
    : null;
  const activeTimestamp = activeMotionFrame
    ? activeMotionFrame.timestamp
    : (activeFrame?.timestamp ?? 0);

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-0 z-30 flex flex-col items-center px-2.5 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
      {/* Attached Collapse / Expand Dock Handle */}
      <button
        type="button"
        onClick={onToggleCollapse}
        aria-expanded={!collapsed}
        className="pointer-events-auto mb-1.5 flex min-h-[34px] items-center gap-1.5 rounded-t-xl rounded-b-lg border border-white/10 bg-[#12161E]/95 px-3.5 py-1 text-xs font-medium text-slate-300 shadow-lg transition-colors hover:border-cyan-400/40 hover:text-white"
      >
        {collapsed ? (
          <>
            <ChevronUp className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            <span>Show Controls</span>
          </>
        ) : (
          <>
            <ChevronDown className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            <span>Hide Controls</span>
          </>
        )}
      </button>

      {/* Main Unified Studio Dock Container (Solid/RGBA dark graphite — zero backdrop-blur over WebGL) */}
      <div
        className={`pointer-events-auto w-full max-w-[820px] overflow-hidden rounded-2xl border border-white/10 bg-[#12161E]/95 shadow-2xl transition-transform duration-200 ease-out ${
          collapsed ? 'translate-y-[120%] hidden' : 'translate-y-0'
        }`}
      >
        {/* Interactive 3D Video Transport & Timeline Scrubber (when multi-frame video scene is active) */}
        {isVideo && (
          <div className="border-b border-white/8 bg-[#0D1017]/95 px-3.5 py-2.5">
            <div className="flex flex-wrap items-center gap-2 sm:flex-nowrap">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => onSeekFrame(Math.max(0, frameIndex - 1))}
                  aria-label="Previous 3D frame"
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-slate-300 transition-colors hover:bg-white/8 hover:text-white"
                >
                  <SkipBack className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={onTogglePlay}
                  aria-label={isPlaying ? 'Pause 3D video' : 'Play 3D video'}
                  className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400 text-slate-950 transition-colors hover:bg-cyan-300"
                >
                  {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 ml-0.5" />}
                </button>
                <button
                  type="button"
                  onClick={() => onSeekFrame(Math.min(totalFrames - 1, frameIndex + 1))}
                  aria-label="Next 3D frame"
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-slate-300 transition-colors hover:bg-white/8 hover:text-white"
                >
                  <SkipForward className="h-4 w-4" />
                </button>
              </div>

              <div className="flex min-w-[160px] flex-1 items-center gap-3">
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, totalFrames - 1)}
                  step={1}
                  value={frameIndex}
                  onChange={(e) => onSeekFrame(Number(e.target.value))}
                  aria-label="3D Video Timeline Scrubber"
                  className="timeline-slider w-full"
                />
                <span className="font-mono text-xs tabular-nums text-slate-300 whitespace-nowrap shrink-0">
                  {String(frameIndex + 1).padStart(2, '0')}/{totalFrames} ·{' '}
                  {activeTimestamp.toFixed(2)}s
                </span>
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => {
                    const next = isMotionTrack
                      ? playbackRate === 0.25
                        ? 0.5
                        : playbackRate === 0.5
                          ? 1
                          : playbackRate === 1
                            ? 1.5
                            : 0.25
                      : playbackRate === 0.5
                        ? 1
                        : playbackRate === 1
                          ? 1.5
                          : 0.5;
                    onPlaybackRateChange(next);
                  }}
                  className="min-h-[36px] rounded-lg border border-white/10 bg-[#161B26] px-2.5 font-mono text-xs tabular-nums text-slate-200 hover:border-cyan-400/40"
                >
                  {playbackRate}×
                </button>
                <button
                  type="button"
                  onClick={onToggleLoop}
                  aria-label={loop ? 'Disable loop' : 'Enable loop'}
                  className={`flex h-9 w-9 items-center justify-center rounded-lg border transition-colors ${
                    loop
                      ? 'border-cyan-400/45 bg-cyan-400/15 text-cyan-300'
                      : 'border-white/10 bg-[#161B26] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Repeat className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {/* Motion Track 3D Telemetry & Overlay Row OR Combined Multi-Frame Video Scene Switcher */}
            {isMotionTrack && scene?.motionTrack && activeMotionFrame ? (
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/6 pt-2">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums text-slate-300">
                  <span className="text-cyan-300 font-semibold">
                    {scene.motionTrack.captureFps} FPS Track
                  </span>
                  <span>
                    XYZ ({activeMotionFrame.centroid3D[0].toFixed(2)},{' '}
                    {activeMotionFrame.centroid3D[1].toFixed(2)},{' '}
                    {activeMotionFrame.centroid3D[2].toFixed(2)})
                  </span>
                  <span>
                    Spd <strong className="text-amber-300">{activeMotionFrame.speed3D.toFixed(2)}</strong> u/s
                  </span>
                  <span>
                    Dist {scene.motionTrack.totalDistance3D.toFixed(2)}u
                  </span>
                </div>

                {onToggleMotionOverlay && (
                  <button
                    type="button"
                    onClick={onToggleMotionOverlay}
                    aria-pressed={showMotionOverlay}
                    className={`flex min-h-[32px] items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      showMotionOverlay
                        ? 'border-cyan-400/45 bg-cyan-400/15 text-cyan-200'
                        : 'border-white/12 bg-[#161B26] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Crosshair className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{showMotionOverlay ? '3D Track Path: On' : '3D Track Path: Off'}</span>
                  </button>
                )}
              </div>
            ) : (
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/6 pt-2">
                <div className="flex items-center gap-1 rounded-lg bg-[#161B26] p-0.5">
                  <button
                    type="button"
                    onClick={() => onVideoRenderModeChange('sequence')}
                    className={`min-h-[32px] rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      videoRenderMode === 'sequence'
                        ? 'bg-[#252E40] text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Frame Sequence
                  </button>
                  <button
                    type="button"
                    onClick={() => onVideoRenderModeChange('combined')}
                    className={`flex min-h-[32px] items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      videoRenderMode === 'combined'
                        ? 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Combine into 1 Scene</span>
                  </button>
                </div>

                {videoRenderMode === 'combined' && (
                  <button
                    type="button"
                    onClick={onResumeCaptureCamera}
                    className={`flex min-h-[32px] items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      followCaptureCamera
                        ? 'border-cyan-400/45 bg-cyan-400/15 text-cyan-200'
                        : 'border-white/12 bg-[#161B26] text-slate-300 hover:border-cyan-400/45 hover:text-cyan-200'
                    }`}
                  >
                    <Video className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>
                      {followCaptureCamera
                        ? 'Following Capture Angle · Drag to Pan'
                        : 'Return to Capture Angle'}
                    </span>
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {/* Active Tab Control Body */}
        <div className="px-4 py-3">
          {activeTab === 'view' && (
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              {/* Render Mode Selector */}
              <div className="flex flex-wrap gap-1.5">
                {VIEW_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onUpdateSettings({ viewMode: m.id })}
                    className={`min-h-[40px] rounded-lg px-3.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      settings.viewMode === m.id
                        ? 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'bg-[#191F2B] text-slate-300 hover:bg-[#222A3A] hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {/* Surface Material Finish / Point Size & Floor Grid */}
              <div className="flex flex-wrap items-center gap-2">
                {settings.viewMode === 'points' ? (
                  <div className="flex items-center gap-2.5 rounded-lg bg-[#191F2B] px-3 py-1.5">
                    <span className="text-xs text-slate-300 whitespace-nowrap">Point Size</span>
                    <input
                      type="range"
                      min={1}
                      max={6}
                      step={0.2}
                      value={settings.pointSize}
                      onChange={(e) => onUpdateSettings({ pointSize: Number(e.target.value) })}
                      className="studio-slider w-24"
                      aria-label="Point cloud size"
                    />
                    <span className="w-7 text-right font-mono text-xs tabular-nums text-cyan-300">
                      {settings.pointSize.toFixed(1)}
                    </span>
                  </div>
                ) : (
                  <div className="flex items-center gap-1 rounded-lg bg-[#0D1017] p-1">
                    {FINISHES.map((f) => (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => onUpdateSettings({ shadingFinish: f.id })}
                        className={`min-h-[34px] rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                          settings.shadingFinish === f.id
                            ? 'bg-[#222A3A] text-cyan-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {f.label}
                      </button>
                    ))}
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ fillHoles: !settings.fillHoles })}
                  aria-pressed={settings.fillHoles}
                  className={`flex min-h-[40px] items-center gap-1.5 rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                    settings.fillHoles
                      ? 'border-cyan-400/55 bg-cyan-400/18 text-cyan-200'
                      : 'border-white/10 bg-[#191F2B] text-slate-300 hover:border-cyan-400/40 hover:text-white'
                  }`}
                >
                  <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{settings.fillHoles ? 'Fill Holes: On' : 'Fill Holes'}</span>
                </button>

                {isVideo && videoRenderMode === 'combined' && scene?.frames.some((f) => f.focusMask) && (
                  <button
                    type="button"
                    onClick={() => onUpdateSettings({ itemOnly: !settings.itemOnly })}
                    aria-pressed={settings.itemOnly}
                    className={`flex min-h-[40px] items-center rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                      settings.itemOnly
                        ? 'border-cyan-400/55 bg-cyan-400/18 text-cyan-200'
                        : 'border-white/10 bg-[#191F2B] text-slate-300'
                    }`}
                  >
                    {settings.itemOnly ? 'Item Only: On' : 'Item Only'}
                  </button>
                )}

                {isVideo && videoRenderMode === 'combined' && (
                  <button
                    type="button"
                    onClick={() => onUpdateSettings({ trimBackground: !settings.trimBackground })}
                    aria-pressed={settings.trimBackground}
                    className={`flex min-h-[40px] items-center rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                      settings.trimBackground
                        ? 'border-cyan-400/55 bg-cyan-400/18 text-cyan-200'
                        : 'border-white/10 bg-[#191F2B] text-slate-300'
                    }`}
                  >
                    {settings.trimBackground ? 'Trim Edges: On' : 'Trim Edges'}
                  </button>
                )}

                {scene?.frames[0]?.photoObject?.relief && (
                  <label className="flex min-h-[40px] items-center gap-2 rounded-lg border border-cyan-400/30 bg-[#191F2B] px-2.5">
                    <span className="text-xs whitespace-nowrap text-slate-300">Engraving depth</span>
                    <input
                      type="range"
                      min={0}
                      max={2}
                      step={0.25}
                      value={settings.engraving}
                      onChange={(e) => onUpdateSettings({ engraving: Number(e.target.value) })}
                      className="h-1.5 w-24 accent-cyan-400"
                    />
                    <span className="w-9 text-right font-mono text-xs tabular-nums text-cyan-300">{Math.round(settings.engraving * 100)}%</span>
                  </label>
                )}

                {settings.fillHoles && (
                  <div className="flex min-h-[40px] items-center gap-2 rounded-lg border border-cyan-400/30 bg-[#191F2B] px-2.5">
                    <span className="text-xs text-slate-300 whitespace-nowrap">Strength</span>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={settings.fillHoleStrength}
                      onChange={(e) => onUpdateSettings({ fillHoleStrength: Number(e.target.value) })}
                      className="studio-slider w-20"
                      aria-label="Fill holes strength"
                    />
                    <span className="w-9 text-right font-mono text-xs tabular-nums text-cyan-300">
                      {Math.round(settings.fillHoleStrength * 100)}%
                    </span>
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ showGrid: !settings.showGrid })}
                  aria-pressed={settings.showGrid}
                  className={`flex min-h-[40px] items-center gap-1.5 rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                    settings.showGrid
                      ? 'border-cyan-400/40 bg-cyan-400/12 text-cyan-200'
                      : 'border-white/10 bg-[#191F2B] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Grid3x3 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Grid</span>
                </button>
              </div>
            </div>
          )}

          {activeTab === 'depth' && (
            <div className="grid grid-cols-1 gap-x-5 gap-y-3 sm:grid-cols-3">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">Depth Relief</span>
                  <span className="font-mono tabular-nums text-cyan-300">
                    {settings.depthScale.toFixed(2)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={2.4}
                  step={0.05}
                  value={settings.depthScale}
                  onChange={(e) => onUpdateSettings({ depthScale: Number(e.target.value) })}
                  className="studio-slider mt-2 w-full"
                  aria-label="Depth relief intensity"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">Diffusion Smoothing</span>
                  <span className="font-mono tabular-nums text-cyan-300">
                    {settings.diffusionPasses} {settings.diffusionPasses === 1 ? 'pass' : 'passes'}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={6}
                  step={1}
                  value={settings.diffusionPasses}
                  onChange={(e) => onUpdateSettings({ diffusionPasses: Number(e.target.value) })}
                  className="studio-slider mt-2 w-full"
                  aria-label="Bilateral depth diffusion passes"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">Edge Tear Cut</span>
                  <span className="font-mono tabular-nums text-cyan-300">
                    {Math.round(settings.edgeThreshold * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.04}
                  max={0.4}
                  step={0.01}
                  value={settings.edgeThreshold}
                  onChange={(e) => onUpdateSettings({ edgeThreshold: Number(e.target.value) })}
                  className="studio-slider mt-2 w-full"
                  aria-label="Mesh edge discontinuity threshold"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-white/8 pt-2.5 sm:col-span-3">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onUpdateSettings({ fillHoles: !settings.fillHoles })}
                    aria-pressed={settings.fillHoles}
                    className={`flex min-h-[36px] items-center gap-1.5 rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                      settings.fillHoles
                        ? 'border-cyan-400/55 bg-cyan-400/18 text-cyan-200'
                        : 'border-white/10 bg-[#191F2B] text-slate-300 hover:border-cyan-400/40 hover:text-white'
                    }`}
                  >
                    <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{settings.fillHoles ? 'Fill Holes: On' : 'Fill Holes'}</span>
                  </button>

                  {settings.fillHoles && (
                    <div className="flex min-h-[36px] items-center gap-2 rounded-lg border border-cyan-400/30 bg-[#191F2B] px-2.5">
                      <span className="text-xs text-slate-300 whitespace-nowrap">Fill Strength</span>
                      <input
                        type="range"
                        min={0.1}
                        max={1.0}
                        step={0.05}
                        value={settings.fillHoleStrength}
                        onChange={(e) => onUpdateSettings({ fillHoleStrength: Number(e.target.value) })}
                        className="studio-slider w-24"
                        aria-label="Fill holes strength"
                      />
                      <span className="w-9 text-right font-mono text-xs tabular-nums text-cyan-300">
                        {Math.round(settings.fillHoleStrength * 100)}%
                      </span>
                    </div>
                  )}

                  {!(isVideo && videoRenderMode === 'combined') && (
                    <>
                      <button
                        type="button"
                        onClick={() => onUpdateSettings({ autoBackside: !settings.autoBackside })}
                        aria-pressed={settings.autoBackside}
                        className={`min-h-[36px] rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-colors ${
                          settings.autoBackside
                            ? 'border-cyan-400/50 bg-cyan-400/15 text-cyan-200'
                            : 'border-white/10 bg-[#191F2B] text-slate-300 hover:text-white'
                        }`}
                      >
                        {settings.autoBackside ? 'Auto Backside: On' : 'Auto Backside: Off'}
                      </button>

                      {settings.autoBackside && (
                        <div className="flex items-center gap-2 rounded-lg bg-[#191F2B] px-2.5 py-1">
                          <span className="text-xs text-slate-300 whitespace-nowrap">Back Depth</span>
                          <input
                            type="range"
                            min={0.25}
                            max={1.5}
                            step={0.05}
                            value={settings.backsideDepth}
                            onChange={(e) =>
                              onUpdateSettings({ backsideDepth: Number(e.target.value) })
                            }
                            className="studio-slider w-20"
                            aria-label="Auto-generated backside thickness"
                          />
                          <span className="w-8 text-right font-mono text-xs tabular-nums text-cyan-300">
                            {Math.round(settings.backsideDepth * 100)}%
                          </span>
                        </div>
                      )}
                    </>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {!isVideo && (
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs text-slate-400">Grid:</span>
                      {[176, 224, 448, 640, 800].map((d) => (
                        <button
                          key={d}
                          type="button"
                          onClick={() => onRebuildDensity(d)}
                          className={`min-h-[34px] rounded-md px-2 font-mono text-xs tabular-nums transition-colors ${
                            settings.gridDensity === d
                              ? 'bg-cyan-400 text-slate-950 font-semibold'
                              : 'bg-[#191F2B] text-slate-300 hover:text-white'
                          }`}
                        >
                          {d === 800 ? '4K' : d === 640 ? '1080p' : d === 448 ? '720p' : `${d}px`}
                        </button>
                      ))}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => onUpdateSettings({ invertDepth: !settings.invertDepth })}
                    className={`min-h-[36px] rounded-lg border px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      settings.invertDepth
                        ? 'border-cyan-400/50 bg-cyan-400/15 text-cyan-200'
                        : 'border-white/10 bg-[#191F2B] text-slate-300 hover:text-white'
                    }`}
                  >
                    {settings.invertDepth ? 'Inverted' : 'Invert'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'camera' && (
            <div className="flex flex-col gap-2.5">
              {/* Row 1: Camera View Presets + Touch Gesture Mode */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  {CAMERA_PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => onCameraPreset(p.id)}
                      className="flex min-h-[36px] items-center gap-1.5 rounded-lg bg-[#191F2B] px-2.5 text-xs font-medium text-slate-200 whitespace-nowrap transition-colors hover:bg-[#232C3D] hover:text-cyan-200"
                    >
                      {p.id === 'reset' && <RotateCcw className="h-3.5 w-3.5 text-cyan-400" />}
                      <span>{p.label}</span>
                    </button>
                  ))}
                </div>

                {/* 1-Finger Drag Mode Switch: Orbit/Tilt vs Pan */}
                <div className="flex items-center gap-1 rounded-lg bg-[#0D1017] p-1">
                  <button
                    type="button"
                    onClick={() => onTouchModeChange('orbit')}
                    className={`flex min-h-[32px] items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      touchMode === 'orbit'
                        ? 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Compass className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Orbit / Tilt</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onTouchModeChange('pan')}
                    className={`flex min-h-[32px] items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                      touchMode === 'pan'
                        ? 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Hand className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Pan</span>
                  </button>
                </div>
              </div>

              {/* Row 2: Hold-to-Move Precision Tilt/Orbit, Pan, and Zoom Controls */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/8 pt-2">
                <div className="flex items-center gap-1">
                  <span className="mr-1 text-[11px] font-medium text-slate-400">Tilt</span>
                  <RepeatCameraButton label="Orbit camera left" onStep={() => onCameraStep('orbitLeft')}>
                    <ChevronLeft className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Tilt camera up" onStep={() => onCameraStep('tiltUp')}>
                    <ChevronUp className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Tilt camera down" onStep={() => onCameraStep('tiltDown')}>
                    <ChevronDown className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Orbit camera right" onStep={() => onCameraStep('orbitRight')}>
                    <ChevronRight className="h-4 w-4" />
                  </RepeatCameraButton>
                </div>

                <div className="flex items-center gap-1">
                  <span className="mr-1 text-[11px] font-medium text-slate-400">Pan</span>
                  <RepeatCameraButton label="Pan camera left" onStep={() => onCameraStep('panLeft')}>
                    <ArrowLeft className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Pan camera up" onStep={() => onCameraStep('panUp')}>
                    <ArrowUp className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Pan camera down" onStep={() => onCameraStep('panDown')}>
                    <ArrowDown className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Pan camera right" onStep={() => onCameraStep('panRight')}>
                    <ArrowRight className="h-4 w-4" />
                  </RepeatCameraButton>
                </div>

                <div className="flex items-center gap-1">
                  <span className="mr-1 text-[11px] font-medium text-slate-400">Zoom</span>
                  <RepeatCameraButton label="Zoom in" onStep={() => onCameraStep('zoomIn')}>
                    <ZoomIn className="h-4 w-4" />
                  </RepeatCameraButton>
                  <RepeatCameraButton label="Zoom out" onStep={() => onCameraStep('zoomOut')}>
                    <ZoomOut className="h-4 w-4" />
                  </RepeatCameraButton>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'export' && (
            <div className="space-y-2.5">
              {loneItem && <SolidExport key={scene?.id} sizeKnown={Boolean(loneItem.mmPerUnit)} onExport={onExportSolid} ready={solidFile} onForget={onForgetSolid} />}
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                <button
                  type="button"
                  disabled={!activeFrame}
                  onClick={() => onExportOBJ(false)}
                  className="flex min-h-[48px] items-center justify-between rounded-xl border border-cyan-400/35 bg-[#131D27] px-3.5 py-2 text-left transition-colors hover:border-cyan-400/75 hover:bg-[#162533] disabled:opacity-40"
                >
                  <div>
                    <div className="text-xs font-semibold text-slate-100">Export Mesh (.OBJ)</div>
                    <div className="text-[11px] text-slate-400">Vertex color + normals + UVs</div>
                  </div>
                  <Download className="h-4 w-4 shrink-0 text-cyan-400" aria-hidden="true" />
                </button>

                <button
                  type="button"
                  disabled={!activeFrame}
                  onClick={() => onExportPLY('mesh')}
                  className="flex min-h-[48px] items-center justify-between rounded-xl border border-white/12 bg-[#191F2B] px-3.5 py-2 text-left transition-colors hover:border-cyan-400/50 hover:bg-[#202838] disabled:opacity-40"
                >
                  <div>
                    <div className="text-xs font-semibold text-slate-100">Export Mesh (.PLY)</div>
                    <div className="text-[11px] text-slate-400">Stanford colored triangles</div>
                  </div>
                  <Box className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
                </button>

                <button
                  type="button"
                  disabled={!activeFrame}
                  onClick={() => onExportPLY('points')}
                  className="flex min-h-[48px] items-center justify-between rounded-xl border border-white/12 bg-[#191F2B] px-3.5 py-2 text-left transition-colors hover:border-cyan-400/50 hover:bg-[#202838] disabled:opacity-40"
                >
                  <div>
                    <div className="text-xs font-semibold text-slate-100">Point Cloud (.PLY)</div>
                    <div className="text-[11px] text-slate-400">Dense RGB XYZ points</div>
                  </div>
                  <Download className="h-4 w-4 shrink-0 text-slate-300" aria-hidden="true" />
                </button>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                <span>
                  {isMotionTrack
                    ? 'Exports the static 3D scene baseline mesh / point cloud'
                    : isVideo && videoRenderMode === 'combined'
                      ? `Exports all ${totalFrames} aligned views combined into 1 unified 3D model`
                      : isVideo
                        ? `Exports active frame ${frameIndex + 1} of ${totalFrames} (${activeTimestamp.toFixed(2)}s)`
                        : 'Compatible with Blender, MeshLab, Unity, and Unreal Engine'}
                </span>
                {!(isVideo && videoRenderMode === 'combined') && (
                  <button
                    type="button"
                    disabled={!activeFrame}
                    onClick={() => onExportOBJ(true)}
                    className="font-medium text-cyan-300 underline-offset-4 hover:underline disabled:opacity-40"
                  >
                    Download OBJ + MTL + Texture Bundle
                  </button>
                )}
              </div>

              {exportFeedback && (
                <div className="rounded-lg border border-cyan-400/25 bg-cyan-950/40 px-3 py-1.5 text-xs text-cyan-200">
                  {exportFeedback}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Bottom Dock Tab Bar (Thumb-Ergonomic 4-Tab Bar) */}
        <div className="grid grid-cols-4 border-t border-white/8 bg-[#0D1017]">
          {(
            [
              { id: 'view', label: 'View', Icon: Eye },
              { id: 'depth', label: 'Diffusion', Icon: Sliders },
              { id: 'camera', label: 'Camera', Icon: Compass },
              { id: 'export', label: 'Export', Icon: Download },
            ] as const
          ).map(({ id, label, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                className={`flex min-h-[48px] items-center justify-center gap-2 text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'border-t-2 border-cyan-400 bg-[#141A24] text-cyan-300'
                    : 'border-t-2 border-transparent text-slate-400 hover:bg-white/4 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};

import type { CombinedBuiltGeometryData } from '../engine/sceneFusion';
import type { FocusMask } from '../engine/focusObject';
export type ViewMode = 'mesh' | 'points' | 'wireframe' | 'depth';

export type ShadingFinish = 'realistic' | 'matte' | 'gloss';

export type DepthEngineMode = 'auto' | 'local';

export type DepthEngineSource = 'ai' | 'local' | 'synthetic';

export type CameraPreset = 'front' | 'studio' | 'top' | 'side' | 'reset';

export type TouchControlMode = 'orbit' | 'pan';

export type DockTab = 'view' | 'depth' | 'camera' | 'export';

export type VideoRenderMode = 'sequence' | 'combined';

export interface CapturePose {
  /** Exact 6-DoF world-space camera origin */
  position: [number, number, number];
  /** Exact camera-to-world orientation quaternion [x, y, z, w] */
  quaternion: [number, number, number, number];
  /** World-space look-at target along camera optical axis */
  target: [number, number, number];
  /** Affine depth consistency calibration [scale, bias] relative to frame 0 */
  depthCalibration: [number, number];
  /** Optional linear depth plane tilt [tiltX, tiltY] removing monocular X/Y slant drift */
  depthTilt?: [number, number];
  /** Optional calibrated camera long-axis FOV in degrees (defaults to 64 deg) */
  fovLongDeg?: number;
  /** Optional smooth 6x6 non-rigid disparity warp residual lattice (36 floats) */
  depthWarpGrid?: number[];
  /** RANSAC 3D correspondence inlier ratio [0, 1] */
  confidence: number;
}

export interface DepthFrame {
  width: number;
  height: number;
  /** Normalized depth values in [0, 1], where 1 is closest to camera */
  rawDepth: Float32Array;
  /** RGBA or RGB packed as 3 bytes per pixel (width * height * 3) */
  rgb: Uint8ClampedArray;
  /** Timestamp in seconds for video sequences */
  timestamp: number;
  /** Engine that produced this depth map */
  source: DepthEngineSource;
  /** Estimated original camera pose for multi-frame scene fusion */
  capturePose?: CapturePose;
  /** Pixels with exactly triangulated distance, as packed (x, y, 1 / distance) triples */
  solvedPoints?: Float32Array;
  /** Measured distance of every pixel; replaces rawDepth and its calibration where present */
  distance?: Float32Array;
  /**
   * A scan made by walking round one thing: where it stands and how big it is.
   * allSides: two scans joined, seen from below too, so there is no floor to cut it at
   * turned: the item was turned in front of a still phone, so the light stood still as seen from the phone
   */
  scanItem?: { centre: [number, number, number]; radius: number; up: [number, number, number]; floor: number; allSides?: boolean; turned?: boolean };
  /** With an item turned in the hand, on its first picture only: what the outlines in all pictures prove about where it is not */
  shadows?: import('../engine/solidItem').Shadow[];
  /** Likewise: solved spots on it. Place, direction they were seen from, and how sure each is; seven numbers each */
  spots?: Float32Array;
  /** Taken from close by, for print and small shapes: shows only part of the item, but sharper than the others */
  detail?: boolean;
  /** In a joined scan: the floor the item stood on for this picture, below which its camera can say nothing */
  ground?: { up: [number, number, number]; floor: number };
  /** In a joined scan: how far each blanked (non-item) pixel saw before meeting something, so empty space still counts. Half size each way */
  clearTo?: Float32Array;
  /** A scan of a whole place: keep everything, however far */
  wholeRoom?: boolean;
  /** Pixels of the item picked in Focus mode (set on the picture that was tapped) */
  focusMask?: FocusMask;
  /** Complete object built from this one picture */
  photoObject?: CombinedBuiltGeometryData;
  /** Optional true 720p HD photo data URL mapped onto front mesh triangles in Ultra 720p mode */
  hdTextureUrl?: string;
  /** Native pixel dimensions of hdTextureUrl */
  hdWidth?: number;
  hdHeight?: number;
}

export interface MotionTrackedFrame {
  /** Capture timestamp in seconds relative to motion trigger */
  timestamp: number;
  /** Downsampled RGB grid of this 10 FPS frame */
  rgb: Uint8ClampedArray;
  /** Background-calibrated normalized depth map aligned to the static scene */
  calibratedDepth: Float32Array;
  /** Binary foreground motion mask (1 = moving object, 0 = static scene) */
  fgMask: Uint8Array;
  /** 2D bounding box in grid pixel coordinates [minX, minY, maxX, maxY] */
  bbox2D: [number, number, number, number];
  /** Smoothed 3D centroid in scene coordinates [x, y, z] */
  centroid3D: [number, number, number];
  /** 3D bounding box min corner [x, y, z] */
  bboxMin3D: [number, number, number];
  /** 3D bounding box max corner [x, y, z] */
  bboxMax3D: [number, number, number];
  /** Instantaneous 3D velocity vector (scene units/sec) */
  velocity3D: [number, number, number];
  /** Instantaneous 3D speed (scene units/sec) */
  speed3D: number;
  /** Number of segmented foreground pixels in this frame */
  fgPixelCount: number;
}

export interface MotionTrackData {
  /** Shared grid width/height for tracked foreground frames */
  gridWidth: number;
  gridHeight: number;
  /** Capture frame rate (locked 10 FPS) */
  captureFps: number;
  /** Per-frame 3D segmented object & trajectory data */
  frames: MotionTrackedFrame[];
  /** Total 3D distance traveled along the tracked trajectory (scene units) */
  totalDistance3D: number;
  /** Peak instantaneous 3D speed (scene units/sec) */
  peakSpeed3D: number;
  /** Total duration of tracked motion in seconds */
  durationSec: number;
  /** Depth engine used for background & moving object reconstruction */
  source: DepthEngineSource;
}

export interface StudioScene {
  id: string;
  title: string;
  kind: 'photo' | 'video';
  aspectRatio: number;
  frames: DepthFrame[];
  fps: number;
  duration: number;
  sourcePreviewUrl?: string;
  /** Present when scene was captured with the Steady-Cam 3D Motion Tracker */
  motionTrack?: MotionTrackData;
}

export interface ReconstructionSettings {
  viewMode: ViewMode;
  shadingFinish: ShadingFinish;
  depthScale: number;
  diffusionPasses: number;
  edgeThreshold: number;
  pointSize: number;
  gridDensity: number;
  engineMode: DepthEngineMode;
  showGrid: boolean;
  invertDepth: boolean;
  autoBackside: boolean;
  backsideDepth: number;
  fillHoles: boolean;
  /** Cut away far-off and barely seen surfaces around a scanned subject */
  trimBackground: boolean;
  /** In Focus mode scans, show just the picked item */
  itemOnly: boolean;
  /** How deep the photo's grooves are pressed into a one-photo object (0 to 2) */
  engraving: number;
  fillHoleStrength: number;
}

export interface ProcessingStatus {
  active: boolean;
  stage: string;
  progress: number;
  detail?: string;
  currentFrame?: number;
  totalFrames?: number;
  cancellable?: boolean;
}

export interface SceneStats {
  pointCount: number;
  triangleCount: number;
  engineLabel: string;
  gridSize: string;
  /** Set while the model shown is one item on its own, which can be saved as a solid */
  loneItem?: { mmPerUnit?: number };
}

export type CameraStepType =
  | 'zoomIn'
  | 'zoomOut'
  | 'tiltUp'
  | 'tiltDown'
  | 'orbitLeft'
  | 'orbitRight'
  | 'panLeft'
  | 'panRight'
  | 'panUp'
  | 'panDown';

export interface CameraAction {
  id: number;
  type: 'preset' | CameraStepType;
  preset?: CameraPreset;
}

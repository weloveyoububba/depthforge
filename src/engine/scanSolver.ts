import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import {
  alignFrameToMap,
  alignPhotoSetForFusion,
  BASE_LOOK_DIST,
  computeFrameSharpness,
  DEFAULT_FOV_LONG_DEG,
  finalizeLiveScanForHDMesh,
  measureSurfaceDisagreement,
  pruneRedundantFusionFrames,
  type PhotogrammetryReport,
} from './sceneFusion';

/**
 * solid  - views were solved from real parallax and their surfaces agree
 * rough  - a fused model was built, but overlapping surfaces visibly disagree
 * single - views could not be joined reliably, so only the sharpest one is used
 */
export type FusionQuality = 'solid' | 'rough' | 'single';

/** Why a consistent-looking model still can't be called solid */
export type FusionLimit = 'basic-depth' | 'little-movement';

export interface FusionGrade {
  quality: FusionQuality;
  /** Gap between overlapping surfaces for the worst view, as a percentage of distance */
  surfaceGapPct: number | null;
  limit?: FusionLimit;
}

export interface ScanSolveResult extends FusionGrade {
  frames: DepthFrame[];
  photogrammetry: PhotogrammetryReport;
}

export interface ScanOutcome extends FusionGrade {
  /** Two scans of the item were joined, so it was seen from below too */
  allSides?: boolean;
  /** The item was turned in the hand in front of the phone */
  inHand?: boolean;
  /** Seconds each step of building it took on this phone, and which AIs had to do without the graphics chip. Saved with the scan */
  took?: number[];
  slow?: string[];
  scannedViews: number;
  /** Set when the phone was followed through the whole scan */
  kind?: 'item' | 'room';
  /** How many of the pictures could be placed */
  followed?: number;
  /** The scan was made in Focus mode */
  focusWanted?: boolean;
  /** The picture the item was picked on */
  focusPicture?: DepthFrame;
}

const SOLID_GAP = 0.035;
const ROUGH_GAP = 0.08;
const MIN_ANCHORS = 12;
/** Camera travel relative to subject distance below which parallax can't pin down true depth */
const MIN_TRAVEL = 0.2;
const MAX_FINAL_VIEWS = 30;

const emptyReport = (): PhotogrammetryReport => ({
  triangulatedPoints: 0,
  refinedCameras: 0,
  calibratedDepthMaps: 0,
  meanReprojPx: 0,
  calibratedFovDeg: DEFAULT_FOV_LONG_DEG,
});

const cloneUnposed = (frames: DepthFrame[]): DepthFrame[] =>
  frames.map((f) => ({ ...f, capturePose: undefined }));

export function gradeFusion(
  frames: DepthFrame[],
  report: PhotogrammetryReport,
  depthScale: number
): FusionGrade {
  if (frames.length < 2) return { quality: 'single', surfaceGapPct: null };
  const gap = measureSurfaceDisagreement(frames, depthScale);
  const surfaceGapPct = gap === null ? null : gap * 100;
  if (gap === null || report.triangulatedPoints < MIN_ANCHORS) return { quality: 'single', surfaceGapPct };
  if (gap > ROUGH_GAP) return { quality: 'single', surfaceGapPct };

  // Views can agree with each other and still share the same wrong shape in these two cases
  if (frames.some((f) => f.source === 'local')) {
    return { quality: 'rough', surfaceGapPct, limit: 'basic-depth' };
  }
  const [a, b] = widestPair(frames);
  const travel = new THREE.Vector3(...a.capturePose!.position).distanceTo(
    new THREE.Vector3(...b.capturePose!.position)
  );
  if (travel < MIN_TRAVEL * BASE_LOOK_DIST) {
    return { quality: 'rough', surfaceGapPct, limit: 'little-movement' };
  }
  return { quality: report.jointlySolved && gap <= SOLID_GAP ? 'solid' : 'rough', surfaceGapPct };
}

function widestPair(frames: DepthFrame[]): DepthFrame[] {
  let pair = [frames[0], frames[1]];
  let widest = -1;
  for (let i = 0; i < frames.length; i++) {
    for (let j = i + 1; j < frames.length; j++) {
      const a = frames[i].capturePose;
      const b = frames[j].capturePose;
      if (!a || !b) continue;
      const gap = new THREE.Vector3(...a.position).distanceTo(new THREE.Vector3(...b.position));
      if (gap > widest) {
        widest = gap;
        pair = [frames[i], frames[j]];
      }
    }
  }
  return pair;
}

/** Frame-after-frame alignment helped by the phone's motion sensors. Used when photo matching falls short. */
function alignSequentially(
  frames: DepthFrame[],
  sensorQuats: (THREE.Quaternion | null)[],
  depthScale: number
): DepthFrame[] {
  const first: DepthFrame = {
    ...frames[0],
    capturePose: {
      position: [0, 0, 0],
      quaternion: [0, 0, 0, 1],
      target: [0, 0, -BASE_LOOK_DIST],
      depthCalibration: [1, 0],
      depthTilt: [0, 0],
      fovLongDeg: DEFAULT_FOV_LONG_DEG,
      confidence: 1,
    },
  };
  const rebuilt = [first];
  let prevQuat = sensorQuats[0] ?? null;
  for (let i = 1; i < frames.length; i++) {
    const cand: DepthFrame = { ...frames[i], capturePose: undefined };
    const currQuat = sensorQuats[i] ?? null;
    const delta =
      currQuat && prevQuat ? prevQuat.clone().invert().multiply(currQuat).normalize() : undefined;
    let res = alignFrameToMap(rebuilt, cand, {
      depthScale,
      fovLongDeg: DEFAULT_FOV_LONG_DEG,
      sensorHint: delta ? { hasOrientation: true, deltaQuat: delta } : undefined,
    });
    if (!res.accepted) {
      res = alignFrameToMap(rebuilt, cand, {
        depthScale,
        fovLongDeg: DEFAULT_FOV_LONG_DEG,
        tryAllAnchors: true,
      });
    }
    if (!res.accepted) continue;
    cand.capturePose = res.pose;
    rebuilt.push(cand);
    prevQuat = currQuat;
  }
  return rebuilt;
}

/**
 * Turns selected scan keyframes into one consistent set of posed, depth-calibrated views.
 *
 * Order-free photo matching plus the joint solver runs first. The sequential sensor-assisted path
 * is a fallback, because it has to trust a guessed depth range while it locks each frame, and that
 * error snowballs along the scan. If neither produces surfaces that agree, one clean view is
 * returned in place of a torn multi-view model.
 */
export async function solveScanViews(
  frames: DepthFrame[],
  sensorQuats: (THREE.Quaternion | null)[],
  depthScale: number,
  onStage: (stage: string) => Promise<boolean>,
  between: DepthFrame[] = []
): Promise<ScanSolveResult | null> {
  if (frames.length < 2) {
    return { frames: frames.slice(), photogrammetry: emptyReport(), quality: 'single', surfaceGapPct: null };
  }

  const candidates: ScanSolveResult[] = [];

  if (!(await onStage('Finding how the views fit together'))) return null;
  const wide = alignPhotoSetForFusion(cloneUnposed(frames), depthScale, (done, total) => {
    if (done > 1 && total > 4) void onStage(`Lined up view ${done} of ${total}`);
  }, between);
  candidates.push({
    frames: wide.alignedFrames,
    photogrammetry: wide.photogrammetry,
    ...gradeFusion(wide.alignedFrames, wide.photogrammetry, depthScale),
  });

  const primary = candidates[0];
  if (primary.quality === 'single' || primary.frames.length < Math.ceil(frames.length * 0.6)) {
    if (!(await onStage('Trying motion-sensor alignment...'))) return null;
    const rebuilt = alignSequentially(frames, sensorQuats, depthScale);
    if (rebuilt.length > 1) {
      const fin = finalizeLiveScanForHDMesh(rebuilt, depthScale, MAX_FINAL_VIEWS);
      candidates.push({
        frames: fin.frames,
        photogrammetry: fin.photogrammetry,
        ...gradeFusion(fin.frames, fin.photogrammetry, depthScale),
      });
    }
  }

  const rank = { solid: 2, rough: 1, single: 0 } as const;
  candidates.sort((a, b) => rank[b.quality] - rank[a.quality] || b.frames.length - a.frames.length);
  const best = candidates[0];

  if (best.quality === 'single') {
    const sharpest = frames.reduce((a, b) => (computeFrameSharpness(b) > computeFrameSharpness(a) ? b : a));
    return {
      frames: [
        {
          ...sharpest,
          capturePose: {
            position: [0, 0, 0],
            quaternion: [0, 0, 0, 1],
            target: [0, 0, -BASE_LOOK_DIST],
            depthCalibration: [1, 0],
            depthTilt: [0, 0],
            fovLongDeg: DEFAULT_FOV_LONG_DEG,
            confidence: 1,
          },
        },
      ],
      photogrammetry: emptyReport(),
      quality: 'single',
      surfaceGapPct: null,
    };
  }

  // Volumetric fusion averages overlapping views, so redundancy improves the result: keep them all
  if (best.frames.length > MAX_FINAL_VIEWS) {
    best.frames = pruneRedundantFusionFrames(best.frames, depthScale, MAX_FINAL_VIEWS).frames;
  }
  best.frames = best.frames.slice().sort((a, b) => a.timestamp - b.timestamp);
  return best;
}

/** Plain-language result message. Reports surface agreement, never the (misleading) 2D pixel error. */
export function describeFusion(opts: FusionGrade & {
  usedViews: number;
  totalViews: number;
  noun: 'views' | 'photos';
  resolution: string;
  fovDeg?: number;
}): string {
  const { quality, surfaceGapPct, limit, usedViews, totalViews, noun, resolution, fovDeg } = opts;
  if (quality === 'single') {
    return `Couldn't join these ${totalViews} ${noun} reliably, so this is one clean view. Try again moving sideways around the subject, slowly, with plenty of overlap.`;
  }
  const base = `${resolution} model from ${usedViews} ${noun}`;
  if (limit === 'basic-depth') {
    return `Rough ${base}, using basic depth because the AI depth model didn't run. Check Finish is set to AI Depth, then scan again.`;
  }
  if (limit === 'little-movement') {
    return `${base[0].toUpperCase()}${base.slice(1)}. The camera barely moved sideways, so depth is partly a guess. Step around the subject for true shape.`;
  }
  const gap = surfaceGapPct === null ? '' : ` Surfaces agree within ${Math.max(0.1, surfaceGapPct).toFixed(1)}%.`;
  const lens = fovDeg ? ` · ${Math.round(fovDeg)}° lens` : '';
  return quality === 'solid'
    ? `Solid ${base}${lens}.${gap}`
    : `Rough ${base}${lens}.${gap} Expect some seams; more overlap and slower movement will help.`;
}

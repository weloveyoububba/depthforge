import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import { alignPhotoSetForFusion, type CombinedBuiltGeometryData, type PhotogrammetryReport } from './sceneFusion';
import { buildPhotoObject, type PhotoObjectInput } from './objectFromPhoto';
import type { Across, TurnInput } from './handSolve';
import type { HandTrack } from './handTrack';
import type { AlignInput, Aligned } from './outlineAlign';
import { applyJoin, type JoinFit } from './scanJoin';
import type { MeasureRequest, TrackAnswer, TrackRequest } from './scanMeasure';
import type { RealSize } from './realSize';
import type { SolidOptions } from './solidMesh';
import type { SideView } from './fourSides';
import type { SidesBuild } from './photoSides';
import { gradeFusion, solveScanViews, type FusionGrade, type ScanSolveResult } from './scanSolver';
import { rememberFusedSurface, type FuseSettings } from './surfaceFusion';

type Stage = (text: string, done?: number, total?: number) => void;

/** The background process did start, so trying the same again on the page would only freeze it */
class StoppedPartway extends Error {}

function runInWorker<T>(request: Record<string, unknown>, onStage?: Stage, signal?: AbortSignal, answer?: (question: any) => Promise<unknown>): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new StoppedPartway('Stopped'));
    let started = false;
    const worker = new Worker(new URL('./fusionWorker.ts', import.meta.url), { type: 'module' });
    const finish = (act: () => void) => {
      worker.terminate();
      signal?.removeEventListener('abort', stop);
      act();
    };
    const stop = () => finish(() => reject(new StoppedPartway('Stopped')));
    signal?.addEventListener('abort', stop);
    const fail = (text: string) => finish(() => reject(started ? new StoppedPartway(text) : new Error(text)));
    worker.onerror = (e) => {
      e.preventDefault?.();
      fail(e.message || 'background 3D process stopped');
    };
    worker.onmessage = (event: MessageEvent<any>) => {
      const m = event.data;
      if (m.type === 'ready') {
        started = true;
      } else if (m.type === 'stage') onStage?.(m.text, m.done, m.total);
      else if (m.type === 'ask')
        void (answer ? answer(m.question) : Promise.reject(new Error('no one to ask'))).catch(() => null).then((value) => worker.postMessage({ type: 'answer', id: m.id, value }));
      else if (m.type === 'done') finish(() => resolve(m.value));
      else if (m.type === 'failed') fail(m.message);
    };
    worker.postMessage(request);
  });
}

/** Photos themselves stay behind: the 3D math only needs the small color and depth grids. */
const pack = (frames: DepthFrame[]) => frames.map((f, tag) => ({ ...f, tag, hdTextureUrl: undefined, photoObject: undefined }));

interface View {
  tag: number;
  capturePose?: DepthFrame['capturePose'];
  solvedPoints?: Float32Array;
}
const unpack = (views: View[], frames: DepthFrame[]): DepthFrame[] =>
  views.map((v) => ({ ...frames[v.tag], capturePose: v.capturePose, solvedPoints: v.solvedPoints }));

export async function solveScanInBackground(
  frames: DepthFrame[],
  quats: (THREE.Quaternion | null)[],
  depthScale: number,
  onStage: (text: string) => void,
  between: DepthFrame[] = []
): Promise<ScanSolveResult | null> {
  try {
    const r = await runInWorker<any>(
      { type: 'solveScan', frames: pack(frames), quats: quats.map((q) => (q ? [q.x, q.y, q.z, q.w] : null)), depthScale, between: pack(between) },
      onStage
    );
    const { views, ...rest } = r;
    return { ...rest, frames: unpack(views, frames) };
  } catch (err) {
    console.warn('Background solve unavailable, running on the page:', err);
    return solveScanViews(frames, quats, depthScale, async (text) => {
      onStage(text);
      await new Promise((r) => setTimeout(r, 30));
      return true;
    }, between);
  }
}

/** Runs in the background only: on the page it would freeze the phone for a minute */
export const trackScanInBackground = (request: TrackRequest, onStage: (text: string) => void): Promise<TrackAnswer | null> =>
  runInWorker({ type: 'trackScan', request }, onStage);
/**
 * Each view is measured on its own, so the views are shared out between a few workers that run at once on the
 * phone's spare cores. Same results as one worker, in a fraction of the time. Falls back to one worker if the
 * phone refuses (for instance when short of memory).
 */
export async function measureScanInBackground(request: MeasureRequest, onStage: (text: string) => void): Promise<(Float32Array | null)[]> {
  const n = request.views.length;
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 2;
  const k = Math.max(1, Math.min(3, cores - 1, Math.ceil(n / 4)));
  if (k < 2) return runInWorker({ type: 'measureScan', request }, onStage);
  // Every k-th view to each worker, so slow and quick parts of the walk are spread evenly
  const shares = Array.from({ length: k }, (_, s) => Array.from({ length: n }, (_, i) => i).filter((i) => i % k === s));
  const round = async (label: string, found?: (Float32Array | null)[]): Promise<(Float32Array | null)[]> => {
    let done = 0;
    onStage(`${label}, view 1 of ${n}`);
    const parts = await Promise.all(
      shares.map((only) =>
        runInWorker<(Float32Array | null)[]>({ type: 'measurePart', request, only, found }, (text) => {
          if (text === 'view') onStage(`${label}, view ${Math.min(n, ++done)} of ${n}`);
        })
      )
    );
    const all: (Float32Array | null)[] = new Array(n).fill(null);
    shares.forEach((only, s) => only.forEach((a, j) => (all[a] = parts[s][j] ?? null)));
    if (parts.some((p, s) => p.length < shares[s].length)) throw new Error('measuring stopped partway');
    return all;
  };
  try {
    const found = await round('Measuring true distances');
    return await round('Comparing views', found);
  } catch (err) {
    console.warn('Measuring in parallel failed, using one worker:', err);
    return runInWorker({ type: 'measureScan', request }, onStage);
  }
}

/** How an item was turned in the hand, worked out from the spots that were followed and the details in each picture */
export const solveHandInBackground = (input: TurnInput, onStep: (label: string, share: number) => void, across?: Across): Promise<HandTrack | null> =>
  runInWorker<HandTrack | null>({ type: 'handSolve', input, ask: Boolean(across) }, (label, done, total) => onStep(label, (done ?? 0) / (total || 1)), undefined, across);

/** The pictures of a turned item put exactly in place by its outlines. Null when it fails: the first guess has to do then */
export async function alignOutlinesInBackground(input: AlignInput, onStep: (share: number) => void): Promise<Aligned | null> {
  try {
    return await runInWorker<Aligned | null>({ type: 'alignOutlines', input }, (_, done, total) => onStep((done ?? 0) / (total || 1)));
  } catch (err) {
    console.warn('Fitting the outlines together stopped:', err);
    return null;
  }
}

/**
 * Two scans of one item, set down differently each time, as one set of pictures of the item from all sides.
 * Null when they don't fit together.
 */
export async function joinScansInBackground(first: DepthFrame[], second: DepthFrame[]): Promise<DepthFrame[] | null> {
  const spotA = first[0]?.scanItem;
  const spotB = second[0]?.scanItem;
  if (!spotA || !spotB) return null;
  // Matching needs only where each picture was taken, its colors and its distances
  const bare = (frames: DepthFrame[]) =>
    frames.map((f) => ({ width: f.width, height: f.height, rgb: f.rgb, distance: f.distance, capturePose: f.capturePose }));
  const fit = await runInWorker<JoinFit | null>({ type: 'joinScans', a: bare(first), spotA, b: bare(second), spotB });
  if (!fit) return null;
  let last = performance.now();
  return applyJoin(first, second, fit, async () => {
    if (performance.now() - last < 60) return;
    await rest(0);
    last = performance.now();
  });
}

export async function alignPhotosInBackground(
  frames: DepthFrame[],
  depthScale: number,
  onStage: Stage
): Promise<{ alignedFrames: DepthFrame[]; photogrammetry: PhotogrammetryReport; grade: FusionGrade }> {
  try {
    const r = await runInWorker<any>({ type: 'alignPhotos', frames: pack(frames), depthScale }, onStage);
    return { alignedFrames: unpack(r.views, frames), photogrammetry: r.photogrammetry, grade: r.grade };
  } catch (err) {
    console.warn('Background alignment unavailable, running on the page:', err);
    const r = alignPhotoSetForFusion(frames, depthScale, (done, total, detail) => onStage(detail, done, total));
    return { ...r, grade: gradeFusion(r.alignedFrames, r.photogrammetry, depthScale) };
  }
}

/** Builds the merged surface ahead of time; the viewport then picks it up instantly. */
export async function buildPhotoObjectInBackground(input: PhotoObjectInput): Promise<CombinedBuiltGeometryData | null> {
  try {
    return await runInWorker<CombinedBuiltGeometryData | null>({ type: 'photoObject', input });
  } catch (err) {
    console.warn('Background object build unavailable, running on the page:', err);
    return buildPhotoObject(input);
  }
}

const rest = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * Builds an object from the photos around an item. Phones sometimes stop it halfway, mostly right at the start,
 * when the AI's memory has not been handed back yet. So: wait a moment, and if it stops, try again lighter.
 */
export async function buildSidesInBackground(
  views: SideView[],
  onStage: (text: string) => void,
  size?: RealSize,
  signal?: AbortSignal
): Promise<(SidesBuild & { lighter?: string }) | null> {
  const main = views.flatMap((v, i) => (v.turn % 90 === 0 ? [i] : []));
  const all = views.map((_, i) => i);
  const tries = [
    { use: all, light: false, wait: 700, say: '' },
    { use: all, light: true, wait: 2500, say: 'It stopped early. Trying again with less detail' },
    { use: main, light: true, wait: 4000, say: 'Once more, with only the four main photos' },
  ];
  const why: string[] = [];
  for (const { use, light, wait, say } of tries) {
    if (say) onStage(say);
    await rest(wait);
    let step = 'start';
    try {
      const made = await runInWorker<SidesBuild | null>(
        { type: 'sides', views: use.map((i) => views[i]), size, light },
        (text) => {
          step = text;
          onStage(text);
        },
        signal
      );
      return made && { ...made, used: made.used.map((i) => use[i]), lighter: light ? why[0] : undefined };
    } catch (err) {
      if (signal?.aborted) throw err;
      console.warn(`Background photo build stopped (${light ? 'light' : 'full'}, ${use.length} photos):`, err);
      why.push(`${err instanceof Error ? err.message : String(err)} at "${step}"`);
    }
  }
  throw new Error(`Building stopped three times. Please send a screenshot of this, it tells what went wrong: ${[...new Set(why)].join('; ')}`);
}

export async function buildSurfaceInBackground(frames: DepthFrame[], settings: FuseSettings): Promise<Pick<CombinedBuiltGeometryData, 'item' | 'aroundDeg'> | undefined> {
  if (frames.length < 2) return undefined;
  try {
    const plain = JSON.parse(JSON.stringify(settings)) as FuseSettings;
    const geometry = await runInWorker<CombinedBuiltGeometryData>({ type: 'mesh', frames: pack(frames), settings: plain });
    rememberFusedSurface(frames, plain, geometry);
    return { item: geometry.item, aroundDeg: geometry.aroundDeg };
  } catch (err) {
    console.warn('Background surface build unavailable; the viewport will build it:', err);
    return undefined;
  }
}

export interface SolidFile {
  stl: ArrayBuffer;
  /** Width, depth and height of the solid, in millimetres */
  sizeMm: [number, number, number];
}
/**
 * Seals an item into one solid, as an STL file. Only in the background: on the page it would freeze the phone.
 * Null when there is too little surface to close. If the phone stops it for lack of memory, once more with less detail.
 */
export async function buildSolidInBackground(
  item: Pick<CombinedBuiltGeometryData, 'positions' | 'indices'>,
  options: SolidOptions,
  size: { mmPerUnit: number } | { heightMm: number },
  signal?: AbortSignal
): Promise<SolidFile | null> {
  const run = (detail?: number) =>
    runInWorker<SolidFile | null>(
      { type: 'solid', positions: item.positions, indices: item.indices, options: { ...options, detail }, ...size },
      undefined,
      signal
    );
  try {
    return await run();
  } catch (err) {
    if (signal?.aborted) throw err;
    console.warn('Making a solid stopped, trying again with less detail:', err);
    await rest(1000);
    return run(110);
  }
}

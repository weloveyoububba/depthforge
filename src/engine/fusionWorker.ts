/// <reference lib="webworker" />
import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import { alignPhotoSetForFusion } from './sceneFusion';
import { gradeFusion, solveScanViews } from './scanSolver';
import { buildPhotoObject } from './objectFromPhoto';
import { buildFromSpots } from './photoSides';
import { fuseSurface } from './surfaceFusion';
import { solveTurning } from './handSolve';
import { alignOutlines } from './outlineAlign';
import { findJoin } from './scanJoin';
import { makeSolid, solidToStl } from './solidMesh';
import { measureFirst, measureSecond, measureViews, trackAndPlan } from './scanMeasure';
import type { Crossed } from './spotTrack';

/** Runs the heavy 3D work off the page so the screen keeps responding and progress keeps moving. */
const scope = self as unknown as DedicatedWorkerGlobalScope;
type Tagged = DepthFrame & { tag: number };

const slim = (frames: DepthFrame[]) =>
  frames.map((f) => ({ tag: (f as Tagged).tag, capturePose: f.capturePose, solvedPoints: f.solvedPoints }));

/** Waiting for the page to answer a question: it holds the tracking AI */
const asked = new Map<number, (value: any) => void>();
let asks = 0;
const ask = <T,>(question: unknown): Promise<T | null> =>
  new Promise((done) => {
    asked.set(++asks, done);
    scope.postMessage({ type: 'ask', id: asks, question });
  });

scope.onmessage = async (event: MessageEvent<any>) => {
  const m = event.data;
  if (m.type === 'answer') {
    asked.get(m.id)?.(m.value);
    asked.delete(m.id);
    return;
  }
  const stage = (text: string) => scope.postMessage({ type: 'stage', text });
  try {
    if (m.type === 'solveScan') {
      const quats = (m.quats as (number[] | null)[]).map((q) => (q ? new THREE.Quaternion(q[0], q[1], q[2], q[3]) : null));
      const r = await solveScanViews(m.frames, quats, m.depthScale, async (text) => {
        stage(text);
        return true;
      }, m.between ?? []);
      if (!r) throw new Error('cancelled');
      const { frames, ...rest } = r;
      scope.postMessage({ type: 'done', value: { ...rest, views: slim(frames) } });
    } else if (m.type === 'trackScan') {
      scope.postMessage({ type: 'done', value: await trackAndPlan(m.request, async (text) => (stage(text), true)) });
    } else if (m.type === 'measureScan') {
      scope.postMessage({ type: 'done', value: await measureViews(m.request, async (text) => (stage(text), true)) });
    } else if (m.type === 'measurePart') {
      // One share of the views, so several workers can measure at once
      const tick = async (a: number) => (scope.postMessage({ type: 'stage', text: 'view', done: a }), true);
      const value = m.found ? await measureSecond(m.request, m.found, m.only, tick) : await measureFirst(m.request, m.only, tick);
      scope.postMessage({ type: 'done', value });
    } else if (m.type === 'handSolve') {
      const say = async (label: string, share: number) => (scope.postMessage({ type: 'stage', text: label, done: Math.round(share * 1000), total: 1000 }), true);
      const track = await solveTurning(m.input, say, m.ask ? (moments) => ask<Crossed>(moments) : undefined);
      scope.postMessage({ type: 'done', value: track });
    } else if (m.type === 'alignOutlines') {
      scope.postMessage({ type: 'done', value: await alignOutlines(m.input, async (done, total) => (scope.postMessage({ type: 'stage', text: '', done, total }), true)) });
    } else if (m.type === 'joinScans') {
      scope.postMessage({ type: 'done', value: findJoin(m.a, m.spotA, m.b, m.spotB) });
    } else if (m.type === 'alignPhotos') {
      const r = alignPhotoSetForFusion(m.frames, m.depthScale, (done, total, detail) =>
        scope.postMessage({ type: 'stage', text: detail, done, total })
      );
      const grade = gradeFusion(r.alignedFrames, r.photogrammetry, m.depthScale);
      scope.postMessage({
        type: 'done',
        value: { views: slim(r.alignedFrames), skippedCount: r.skippedCount, photogrammetry: r.photogrammetry, grade },
      });
    } else if (m.type === 'photoObject') {
      scope.postMessage({ type: 'done', value: buildPhotoObject(m.input) });
    } else if (m.type === 'sides') {
      const made = buildFromSpots(m.views, stage, m.size, m.light);
      // Hand the arrays over instead of copying them: phones have little room to spare
      const move = made ? Object.values(made.geometry).flatMap((a) => (ArrayBuffer.isView(a) ? [a.buffer as ArrayBuffer] : [])) : [];
      scope.postMessage({ type: 'done', value: made }, [...new Set(move)]);
    } else if (m.type === 'solid') {
      const solid = makeSolid(m.positions, m.indices, m.options);
      if (!solid) {
        scope.postMessage({ type: 'done', value: null });
        return;
      }
      const span = [0, 1, 2].map((k) => {
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = k; i < solid.positions.length; i += 3) {
          lo = Math.min(lo, solid.positions[i]);
          hi = Math.max(hi, solid.positions[i]);
        }
        return hi - lo;
      });
      // The typed height is the height of the finished solid, base and all
      const scale: number = m.mmPerUnit ?? m.heightMm / span[2];
      const stl = solidToStl(solid, scale);
      scope.postMessage({ type: 'done', value: { stl, sizeMm: span.map((s) => s * scale) } }, [stl]);
    } else if (m.type === 'mesh') {
      const g = fuseSurface(m.frames, m.settings, true);
      const move = [g.positions, g.normals, g.uvs, g.colors, g.depthColors, g.indices, g.textureTint]
        .filter(Boolean)
        .map((a) => a!.buffer as ArrayBuffer);
      scope.postMessage({ type: 'done', value: g }, [...new Set(move)]);
    }
  } catch (err) {
    scope.postMessage({ type: 'failed', message: err instanceof Error ? err.message : String(err) });
  }
};
scope.postMessage({ type: 'ready' });

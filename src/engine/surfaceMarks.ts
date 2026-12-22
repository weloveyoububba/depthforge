/**
 * Printed marks (letters, logos, corners of a pattern) found on an item's surface, and matched between two scans.
 *
 * Shape alone cannot say which way round a box, can or mug is; its printing can. The scan knows where the surface is
 * and which way it faces, so each mark is looked at as if from straight in front, at its real size. That makes the
 * same mark look the same however it was filmed, and gives it a full direction in space: one good match is enough to
 * say how the whole item was turned.
 */
import * as THREE from 'three';
import type { DepthFrame } from '../types/studio';
import { getFovTanXY } from './sceneFusion';

export interface Mark {
  p: THREE.Vector3;
  /** Directions of the mark in space: along its strongest edge, across it, out of the surface */
  turn: THREE.Quaternion;
  n: THREE.Vector3;
  look: Float32Array;
}

const GRID = 16;
const TAU = Math.PI * 2;

/** Marks on the item, from frames whose non-item pixels are blanked. `size` is half the width of the piece looked at */
export function findMarks(frames: DepthFrame[], size: number, perFrame: number): Mark[] {
  const out: Mark[] = [];
  for (const f of frames) {
    const { width: w, height: h, distance, capturePose: pose, rgb } = f;
    if (!distance || !pose) continue;
    const gray = new Float32Array(w * h);
    for (let i = 0; i < gray.length; i++) gray[i] = 0.3 * rgb[i * 3] + 0.59 * rgb[i * 3 + 1] + 0.11 * rgb[i * 3 + 2];
    const { tanX, tanY } = getFovTanXY(w, h, pose.fovLongDeg);
    const q = new THREE.Quaternion(...pose.quaternion).normalize();
    const cam = new THREE.Vector3(...pose.position);
    /** Point on the surface at a pixel, in the camera's own directions */
    const at = (x: number, y: number, into: THREE.Vector3): boolean => {
      const z = distance[y * w + x];
      if (!(z < 1e5)) return false;
      into.set(((x / (w - 1)) * 2 - 1) * tanX * z, (1 - (y / (h - 1)) * 2) * tanY * z, -z);
      return true;
    };
    // --- corners: places whose surroundings change in every direction
    const strength = new Float32Array(w * h);
    const gx = new Float32Array(w * h);
    const gy = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++)
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        gx[i] = (gray[i + 1] - gray[i - 1]) / 2;
        gy[i] = (gray[i + w] - gray[i - w]) / 2;
      }
    const spots: { i: number; s: number }[] = [];
    for (let y = 8; y < h - 8; y++)
      for (let x = 8; x < w - 8; x++) {
        const i = y * w + x;
        if (!(distance[i] < 1e5)) continue;
        let a = 0;
        let b = 0;
        let c = 0;
        for (let dy = -2; dy <= 2; dy++)
          for (let dx = -2; dx <= 2; dx++) {
            const j = i + dy * w + dx;
            a += gx[j] * gx[j];
            b += gx[j] * gy[j];
            c += gy[j] * gy[j];
          }
        const s = (a + c) / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b);
        strength[i] = s;
        if (s > 120) spots.push({ i, s });
      }
    spots.sort((x, y) => y.s - x.s);
    const taken = new Uint8Array(w * h);
    let kept = 0;
    const p = new THREE.Vector3();
    const l = new THREE.Vector3();
    const r = new THREE.Vector3();
    const u = new THREE.Vector3();
    const d = new THREE.Vector3();
    for (const { i } of spots) {
      if (kept >= perFrame) break;
      if (taken[i]) continue;
      const x = i % w;
      const y = (i / w) | 0;
      if (strength[i] < strength[i - 1] || strength[i] < strength[i + 1] || strength[i] < strength[i - w] || strength[i] < strength[i + w]) continue;
      for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) taken[i + dy * w + dx] = 1;
      const e = 6;
      if (!at(x, y, p) || !at(x - e, y, l) || !at(x + e, y, r) || !at(x, y - e, u) || !at(x, y + e, d)) continue;
      const n = r.clone().sub(l).cross(u.clone().sub(d)).normalize();
      const facing = -n.dot(p) / p.length();
      if (facing < 0.4) continue;
      // Flat enough here for "seen from in front" to mean something
      if (Math.abs(l.clone().add(r).multiplyScalar(0.5).sub(p).dot(n)) > size * 0.25) continue;
      if (Math.abs(u.clone().add(d).multiplyScalar(0.5).sub(p).dot(n)) > size * 0.25) continue;
      const e1 = new THREE.Vector3(1, 0, 0).addScaledVector(n, -n.x).normalize();
      const e2 = new THREE.Vector3().crossVectors(n, e1);
      const sample = (a: number, b: number): number => {
        const X = p.x + e1.x * a + e2.x * b;
        const Y = p.y + e1.y * a + e2.y * b;
        const Z = -(p.z + e1.z * a + e2.z * b);
        const fx = ((X / (Z * tanX) + 1) / 2) * (w - 1);
        const fy = ((1 - Y / (Z * tanY)) / 2) * (h - 1);
        const ix = Math.floor(fx);
        const iy = Math.floor(fy);
        if (!(ix >= 0 && iy >= 0 && ix < w - 1 && iy < h - 1)) return NaN;
        const j = iy * w + ix;
        const k = fx - ix;
        const m = fy - iy;
        return (gray[j] * (1 - k) + gray[j + 1] * k) * (1 - m) + (gray[j + w] * (1 - k) + gray[j + w + 1] * k) * m;
      };
      const patch = (angle: number): { a: Float32Array; g: Float32Array } | null => {
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        const v = new Float32Array((GRID + 2) * (GRID + 2));
        for (let b = 0; b < GRID + 2; b++)
          for (let a = 0; a < GRID + 2; a++) {
            const X = ((a - (GRID + 1) / 2) / (GRID / 2)) * size;
            const Y = ((b - (GRID + 1) / 2) / (GRID / 2)) * size;
            const o = sample(X * c - Y * s, X * s + Y * c);
            if (Number.isNaN(o)) return null;
            v[b * (GRID + 2) + a] = o;
          }
        const dir = new Float32Array(GRID * GRID);
        const mag = new Float32Array(GRID * GRID);
        for (let b = 0; b < GRID; b++)
          for (let a = 0; a < GRID; a++) {
            const j = (b + 1) * (GRID + 2) + a + 1;
            const dx = v[j + 1] - v[j - 1];
            const dy = v[j + GRID + 2] - v[j - GRID - 2];
            const X = (a - (GRID - 1) / 2) / (GRID / 2);
            const Y = (b - (GRID - 1) / 2) / (GRID / 2);
            dir[b * GRID + a] = Math.atan2(dy, dx);
            mag[b * GRID + a] = Math.hypot(dx, dy) * Math.exp(-(X * X + Y * Y) * 1.2);
          }
        return { a: dir, g: mag };
      };
      const first = patch(0);
      if (!first) continue;
      const hist = new Float32Array(36);
      for (let j = 0; j < first.a.length; j++) hist[Math.floor(((first.a[j] + TAU) % TAU) / TAU * 36) % 36] += first.g[j];
      const smooth = hist.map((_, k) => hist[(k + 34) % 36] + 4 * hist[(k + 35) % 36] + 6 * hist[k] + 4 * hist[(k + 1) % 36] + hist[(k + 2) % 36]);
      const top = Math.max(...smooth);
      if (!(top > 0)) continue;
      kept++;
      // A mark with two equally strong directions is entered under both
      let ways = 0;
      for (let k = 0; k < 36 && ways < 2; k++) {
        const v = smooth[k];
        const v0 = smooth[(k + 35) % 36];
        const v1 = smooth[(k + 1) % 36];
        if (v < top * 0.85 || v < v0 || v <= v1) continue;
        ways++;
        const angle = ((k + 0.5 + (0.5 * (v0 - v1)) / Math.max(1e-6, v0 - 2 * v + v1)) / 36) * TAU;
        const g = patch(angle);
        if (!g) continue;
        const look = new Float32Array(128);
        for (let b = 0; b < GRID; b++)
          for (let a = 0; a < GRID; a++) {
            const j = b * GRID + a;
            // Each reading is shared between neighbouring cells and directions, so a small slip changes little
            const cx = (a + 0.5) / 4 - 0.5;
            const cy = (b + 0.5) / 4 - 0.5;
            const co = (((g.a[j] + TAU) % TAU) / TAU) * 8;
            const x0 = Math.floor(cx);
            const y0 = Math.floor(cy);
            const o0 = Math.floor(co);
            for (let yy = 0; yy < 2; yy++)
              for (let xx = 0; xx < 2; xx++)
                for (let oo = 0; oo < 2; oo++) {
                  const X = x0 + xx;
                  const Y = y0 + yy;
                  if (X < 0 || Y < 0 || X > 3 || Y > 3) continue;
                  look[(Y * 4 + X) * 8 + ((o0 + oo) % 8)] +=
                    g.g[j] * (xx ? cx - x0 : 1 - cx + x0) * (yy ? cy - y0 : 1 - cy + y0) * (oo ? co - o0 : 1 - co + o0);
                }
          }
        for (let pass = 0; pass < 2; pass++) {
          let sum = 0;
          for (const o of look) sum += o * o;
          sum = Math.sqrt(sum) || 1;
          for (let j = 0; j < 128; j++) look[j] = pass ? look[j] / sum : Math.min(0.2, look[j] / sum);
        }
        const along = e1.clone().multiplyScalar(Math.cos(angle)).addScaledVector(e2, Math.sin(angle));
        const across = new THREE.Vector3().crossVectors(n, along);
        const turn = q.clone().multiply(new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(along, across, n)));
        out.push({ p: p.clone().applyQuaternion(q).add(cam), turn, n: n.clone().applyQuaternion(q), look });
      }
    }
  }
  return out;
}

export interface MarkMatch {
  a: Mark;
  b: Mark;
  /** How much better than the best different place, 0..1 (lower is surer) */
  doubt: number;
}

/** For each of the second scan's marks, the first scan's most like it, when clearly better than any other place */
export function matchMarks(A: Mark[], B: Mark[], apart: number): MarkMatch[] {
  const out: MarkMatch[] = [];
  const likeness = new Float32Array(A.length);
  for (const b of B) {
    let best = -1;
    let bs = -1;
    for (let i = 0; i < A.length; i++) {
      const l = A[i].look;
      let s = 0;
      for (let k = 0; k < 128; k++) s += l[k] * b.look[k];
      likeness[i] = s;
      if (s > bs) {
        bs = s;
        best = i;
      }
    }
    if (best < 0 || bs < 0.7) continue;
    let second = -1;
    for (let i = 0; i < A.length; i++) if (likeness[i] > second && A[i].p.distanceTo(A[best].p) > apart) second = likeness[i];
    const doubt = Math.sqrt((1 - bs) / Math.max(1e-6, 1 - second));
    if (doubt < 0.92) out.push({ a: A[best], b, doubt });
  }
  return out;
}

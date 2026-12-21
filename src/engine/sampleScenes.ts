import * as THREE from 'three';
import type { DepthFrame, StudioScene } from '../types/studio';
import { cameraDistToNormDepth, getFovTanXY } from './sceneFusion';

export interface SamplePhotoPreset {
  id: string;
  title: string;
  subtitle: string;
  imageUrl: string;
}

export const SAMPLE_PHOTOS: SamplePhotoPreset[] = [
  {
    id: 'marble-bust',
    title: 'Classical Marble Bust',
    subtitle: 'Studio sculpture · High volumetric relief',
    imageUrl: import.meta.env.BASE_URL + 'src/assets/images/sample_marble_bust_1797397359944.jpg',
  },
  {
    id: 'vintage-camera',
    title: 'Rangefinder Camera',
    subtitle: 'Product macro · Protruding lens depth',
    imageUrl: import.meta.env.BASE_URL + 'src/assets/images/sample_vintage_camera_1797397360459.jpg',
  },
];

/**
 * Signed distance field of a stationary 3D sculptural canyon & monument world
 * centered at (0, 0, -3.14) so ray-marched synthetic video frames share 100%
 * geometrically consistent 3D coordinates when fused into one combined 3D scene.
 */
function evalMonumentSDF(px: number, py: number, pz: number): { d: number; mat: number } {
  const cx = px;
  const cy = py;
  const cz = pz + 3.14;

  // Sculpted ground terrain plinth
  const hill =
    Math.sin(cx * 1.45) * Math.cos(cz * 1.35) * 0.22 +
    Math.exp(-(cx * cx + cz * cz) * 0.45) * 0.48;
  const groundD = cy - (-0.82 + hill);

  // Central carved obsidian/marble monument dome
  const domeD = Math.hypot(cx, (cy + 0.05) * 1.15, cz) - 0.68;

  // Flanking architectural columns left & right (revealed as camera sweeps)
  const colLeftD = Math.max(
    Math.hypot(cx + 1.28, cz - 0.12) - 0.26,
    Math.abs(cy + 0.1) - 0.72
  );
  const colRightD = Math.max(
    Math.hypot(cx - 1.28, cz + 0.14) - 0.26,
    Math.abs(cy + 0.05) - 0.78
  );

  // Subtle floating architectural ring around central monument
  const ringR = Math.hypot(cx, cz) - 0.96;
  const ringD = Math.hypot(ringR, cy - 0.22) - 0.11;

  let minD = groundD;
  let mat = 0;
  if (domeD < minD) {
    minD = domeD;
    mat = 1;
  }
  if (colLeftD < minD) {
    minD = colLeftD;
    mat = 2;
  }
  if (colRightD < minD) {
    minD = colRightD;
    mat = 2;
  }
  if (ringD < minD) {
    minD = ringD;
    mat = 3;
  }
  return { d: minD, mat };
}

/**
 * Generates an instant 40-frame geometrically consistent 3D video sequence filmed
 * by a smoothly sweeping pinhole camera around a stationary 3D monument & terrain.
 * Every frame aligns cleanly to sub-millimeter precision when combined into 1 big 3D scene.
 */
export function generateDemoVideoSequence(width = 136, height = 102, frameCount = 40): StudioScene {
  const frames: DepthFrame[] = [];
  const fps = 16;
  const { tanX, tanY } = getFovTanXY(width, height);

  const targetCenter = new THREE.Vector3(0, -0.05, -3.14);
  const upVec = new THREE.Vector3(0, 1, 0);
  const lightDir = new THREE.Vector3(0.52, 0.72, 0.46).normalize();

  const lookMat = new THREE.Matrix4();
  const camPos = new THREE.Vector3();
  const camQuat = new THREE.Quaternion();
  const rayDir = new THREE.Vector3();
  const hitPt = new THREE.Vector3();
  const norm = new THREE.Vector3();

  for (let f = 0; f < frameCount; f++) {
    const t = frameCount > 1 ? f / (frameCount - 1) - 0.5 : 0;
    const sweepAngle = t * 1.05; // ~60 deg smooth camera arc around monument
    const orbitRadius = 3.14;

    camPos.set(
      Math.sin(sweepAngle) * orbitRadius,
      0.24 + Math.sin(t * Math.PI * 2) * 0.14,
      -3.14 + Math.cos(sweepAngle) * orbitRadius
    );
    lookMat.lookAt(camPos, targetCenter, upVec);
    camQuat.setFromRotationMatrix(lookMat);

    const rawDepth = new Float32Array(width * height);
    const rgb = new Uint8ClampedArray(width * height * 3);

    for (let y = 0; y < height; y++) {
      const ndcY = 1 - (y / (height - 1)) * 2;
      for (let x = 0; x < width; x++) {
        const ndcX = (x / (width - 1)) * 2 - 1;

        // Camera-space ray along -Z
        rayDir.set(ndcX * tanX, ndcY * tanY, -1).normalize();
        const zCos = -rayDir.z;
        rayDir.applyQuaternion(camQuat);

        // Sphere-trace stationary 3D world
        let rayT = 1.2;
        let hitMat = -1;
        for (let step = 0; step < 34; step++) {
          hitPt.copy(camPos).addScaledVector(rayDir, rayT);
          const res = evalMonumentSDF(hitPt.x, hitPt.y, hitPt.z);
          if (res.d < 0.008) {
            hitMat = res.mat;
            break;
          }
          rayT += res.d * 0.85;
          if (rayT > 5.4) break;
        }

        const idx = y * width + x;
        const p = idx * 3;

        if (hitMat >= 0) {
          // Camera-space Z distance along optical axis encoded in exact inverse-depth space
          const camZDist = rayT * zCos;
          const normDepth = cameraDistToNormDepth(camZDist, 1.0);
          rawDepth[idx] = Math.max(0.02, Math.min(0.98, normDepth));

          // Finite-difference surface normal for crisp studio shading
          const eps = 0.015;
          const dX = evalMonumentSDF(hitPt.x + eps, hitPt.y, hitPt.z).d - evalMonumentSDF(hitPt.x - eps, hitPt.y, hitPt.z).d;
          const dY = evalMonumentSDF(hitPt.x, hitPt.y + eps, hitPt.z).d - evalMonumentSDF(hitPt.x, hitPt.y - eps, hitPt.z).d;
          const dZ = evalMonumentSDF(hitPt.x, hitPt.y, hitPt.z + eps).d - evalMonumentSDF(hitPt.x, hitPt.y, hitPt.z - eps).d;
          norm.set(dX, dY, dZ).normalize();

          const diff = Math.max(0.16, norm.dot(lightDir));
          const rim = Math.pow(Math.max(0, 1 - Math.abs(norm.dot(rayDir))), 2.2) * 0.32;

          let br = 72, bg = 82, bb = 98;
          if (hitMat === 1) {
            // Warm travertine/marble central dome
            br = 216; bg = 208; bb = 194;
          } else if (hitMat === 2) {
            // Brushed architectural limestone columns
            br = 158; bg = 168; bb = 182;
          } else if (hitMat === 3) {
            // Spatial cyan anodized halo ring
            br = 46; bg = 196; bb = 224;
          } else {
            // Dark sculpted basalt floor with subtle contour bands
            const band = 0.88 + 0.12 * Math.sin(hitPt.y * 28);
            br = 68 * band; bg = 78 * band; bb = 94 * band;
          }

          rgb[p] = Math.min(255, Math.round(br * diff + rim * 90));
          rgb[p + 1] = Math.min(255, Math.round(bg * diff + rim * 190));
          rgb[p + 2] = Math.min(255, Math.round(bb * diff + rim * 220));
        } else {
          // Far studio backdrop
          rawDepth[idx] = 0.02;
          rgb[p] = 14;
          rgb[p + 1] = 18;
          rgb[p + 2] = 26;
        }
      }
    }

    frames.push({
      width,
      height,
      rawDepth,
      rgb,
      timestamp: f / fps,
      source: 'synthetic',
      capturePose: {
        position: [camPos.x, camPos.y, camPos.z],
        quaternion: [camQuat.x, camQuat.y, camQuat.z, camQuat.w],
        target: [targetCenter.x, targetCenter.y, targetCenter.z],
        depthCalibration: [1, 0],
        confidence: 1,
      },
    });
  }

  return {
    id: `demo-seq-${Date.now()}`,
    title: 'Sculpted Monument Orbit (40-Frame 3D Clip)',
    kind: 'video',
    aspectRatio: width / height,
    frames,
    fps,
    duration: frameCount / fps,
  };
}

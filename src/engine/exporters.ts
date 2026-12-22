import type { DepthFrame, ReconstructionSettings } from '../types/studio';
import { buildDepthGeometryData } from './meshBuilder';
import { fillTopologicalMeshHoles } from './meshPostProcess';
import { buildSolidInBackground, buildSurfaceInBackground } from './fusionClient';
import { buildCombinedSceneGeometry, type CombinedBuiltGeometryData } from './sceneFusion';
import { recallFusedSurface } from './surfaceFusion';

function sanitizeFilename(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 40) || 'depthforge_model'
  );
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

/**
 * Exports the active 3D frame as a Wavefront .OBJ file (with vertex positions,
 * vertex RGB colors for Blender/MeshLab, UVs, smooth normals, and triangulated faces).
 * Optionally also downloads a companion .MTL + PNG texture map.
 */
export function exportFrameToOBJ(
  frame: DepthFrame,
  settings: ReconstructionSettings,
  sceneTitle: string,
  includeMaterialBundle = false
): { filename: string; vertices: number; triangles: number } {
  const rawGeo = buildDepthGeometryData(frame, settings, false);
  const geo = settings.fillHoles
    ? fillTopologicalMeshHoles(rawGeo, { strength: settings.fillHoleStrength })
    : rawGeo;
  const baseName = sanitizeFilename(sceneTitle);
  const objFilename = `${baseName}.obj`;
  const mtlFilename = `${baseName}.mtl`;
  const texFilename = `${baseName}_albedo.png`;

  const lines: string[] = [
    '# DepthForge 3D — Wavefront OBJ Export',
    `# Vertices: ${geo.pointCount}, Triangles: ${geo.triangleCount}`,
    `o ${baseName}`,
  ];

  if (includeMaterialBundle) {
    lines.push(`mtllib ${mtlFilename}`);
    lines.push('usemtl depthforge_material');
  }

  const { positions, colors, uvs, normals, indices, pointCount } = geo;

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    lines.push(
      `v ${positions[p3].toFixed(5)} ${positions[p3 + 1].toFixed(5)} ${positions[p3 + 2].toFixed(5)} ${colors[p3].toFixed(4)} ${colors[p3 + 1].toFixed(4)} ${colors[p3 + 2].toFixed(4)}`
    );
  }

  for (let i = 0; i < pointCount; i++) {
    const p2 = i * 2;
    lines.push(`vt ${uvs[p2].toFixed(5)} ${uvs[p2 + 1].toFixed(5)}`);
  }

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    lines.push(
      `vn ${normals[p3].toFixed(5)} ${normals[p3 + 1].toFixed(5)} ${normals[p3 + 2].toFixed(5)}`
    );
  }

  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] + 1;
    const b = indices[i + 1] + 1;
    const c = indices[i + 2] + 1;
    lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
  }

  const objBlob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  triggerBlobDownload(objBlob, objFilename);

  if (includeMaterialBundle) {
    const mtlContent = [
      '# DepthForge 3D Material Definition',
      'newmtl depthforge_material',
      'Ka 0.150 0.150 0.150',
      'Kd 1.000 1.000 1.000',
      'Ks 0.250 0.250 0.250',
      'Ns 64.000',
      'd 1.000',
      'illum 2',
      `map_Kd ${texFilename}`,
    ].join('\n');

    window.setTimeout(() => {
      triggerBlobDownload(new Blob([mtlContent], { type: 'text/plain;charset=utf-8' }), mtlFilename);
    }, 250);

    // Export albedo PNG texture (full 720p HD photo if available, otherwise frame RGB buffer)
    if (frame.hdTextureUrl) {
      const hdImg = new Image();
      hdImg.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = hdImg.naturalWidth;
        canvas.height = hdImg.naturalHeight;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(hdImg, 0, 0);
          canvas.toBlob((pngBlob) => {
            if (pngBlob) {
              window.setTimeout(() => triggerBlobDownload(pngBlob, texFilename), 500);
            }
          }, 'image/png');
        }
      };
      hdImg.src = frame.hdTextureUrl;
    } else {
      const canvas = document.createElement('canvas');
      canvas.width = frame.width;
      canvas.height = frame.height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const imgData = ctx.createImageData(frame.width, frame.height);
        for (let i = 0, j = 0; i < frame.rgb.length; i += 3, j += 4) {
          imgData.data[j] = frame.rgb[i];
          imgData.data[j + 1] = frame.rgb[i + 1];
          imgData.data[j + 2] = frame.rgb[i + 2];
          imgData.data[j + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);
        canvas.toBlob((pngBlob) => {
          if (pngBlob) {
            window.setTimeout(() => triggerBlobDownload(pngBlob, texFilename), 500);
          }
        }, 'image/png');
      }
    }
  }

  return {
    filename: objFilename,
    vertices: pointCount,
    triangles: geo.triangleCount,
  };
}

/**
 * Exports the active 3D frame as a Stanford .PLY file — either as a pure colored
 * 3D Point Cloud PLY or as a triangulated Vertex-Colored 3D Mesh PLY.
 */
export function exportFrameToPLY(
  frame: DepthFrame,
  settings: ReconstructionSettings,
  sceneTitle: string,
  mode: 'mesh' | 'points'
): { filename: string; vertices: number; triangles: number } {
  const rawGeo = buildDepthGeometryData(frame, settings, false);
  const geo =
    settings.fillHoles && mode === 'mesh'
      ? fillTopologicalMeshHoles(rawGeo, { strength: settings.fillHoleStrength })
      : rawGeo;
  const baseName = sanitizeFilename(sceneTitle);
  const suffix = mode === 'points' ? 'pointcloud' : 'mesh';
  const plyFilename = `${baseName}_${suffix}.ply`;

  const { positions, normals, colors, indices, pointCount, triangleCount } = geo;
  const headerLines = [
    'ply',
    'format ascii 1.0',
    'comment Generated by DepthForge 3D Studio',
    `element vertex ${pointCount}`,
    'property float x',
    'property float y',
    'property float z',
    'property float nx',
    'property float ny',
    'property float nz',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
  ];

  if (mode === 'mesh') {
    headerLines.push(`element face ${triangleCount}`);
    headerLines.push('property list uchar int vertex_indices');
  }
  headerLines.push('end_header');

  const lines: string[] = [...headerLines];

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    const r = Math.min(255, Math.max(0, Math.round(colors[p3] * 255)));
    const g = Math.min(255, Math.max(0, Math.round(colors[p3 + 1] * 255)));
    const b = Math.min(255, Math.max(0, Math.round(colors[p3 + 2] * 255)));
    lines.push(
      `${positions[p3].toFixed(5)} ${positions[p3 + 1].toFixed(5)} ${positions[p3 + 2].toFixed(5)} ${normals[p3].toFixed(4)} ${normals[p3 + 1].toFixed(4)} ${normals[p3 + 2].toFixed(4)} ${r} ${g} ${b}`
    );
  }

  if (mode === 'mesh') {
    for (let i = 0; i < indices.length; i += 3) {
      lines.push(`3 ${indices[i]} ${indices[i + 1]} ${indices[i + 2]}`);
    }
  }

  const blob = new Blob([lines.join('\n')], { type: 'application/octet-stream' });
  triggerBlobDownload(blob, plyFilename);

  return {
    filename: plyFilename,
    vertices: pointCount,
    triangles: mode === 'mesh' ? triangleCount : 0,
  };
}

/** Models with a known real size are saved at that size, in millimetres, as 3D printers and CAD apps expect */
function inMillimetres(geo: CombinedBuiltGeometryData): CombinedBuiltGeometryData {
  const mm = geo.mmPerUnit;
  return mm ? { ...geo, positions: geo.positions.map((v) => v * mm) } : geo;
}

/**
 * Exports ALL combined 3D video frames fused into a single unified Wavefront .OBJ model.
 */
export function exportCombinedSceneToOBJ(
  frames: DepthFrame[],
  settings: ReconstructionSettings,
  sceneTitle: string
): { filename: string; vertices: number; triangles: number } {
  const geo = inMillimetres(buildCombinedSceneGeometry(frames, settings, false));
  const baseName = `${sanitizeFilename(sceneTitle)}_combined_scene`;
  const objFilename = `${baseName}.obj`;

  const lines: string[] = [
    '# DepthForge 3D — Combined Multi-Frame 3D Scene (Wavefront OBJ)',
    `# Fused Frames: ${frames.length}, Vertices: ${geo.pointCount}, Triangles: ${geo.triangleCount}`,
    ...(geo.mmPerUnit ? ['# Units: millimetres'] : []),
    `o ${baseName}`,
  ];

  const { positions, colors, uvs, normals, indices, pointCount } = geo;

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    lines.push(
      `v ${positions[p3].toFixed(5)} ${positions[p3 + 1].toFixed(5)} ${positions[p3 + 2].toFixed(5)} ${colors[p3].toFixed(4)} ${colors[p3 + 1].toFixed(4)} ${colors[p3 + 2].toFixed(4)}`
    );
  }

  for (let i = 0; i < pointCount; i++) {
    const p2 = i * 2;
    lines.push(`vt ${uvs[p2].toFixed(5)} ${uvs[p2 + 1].toFixed(5)}`);
  }

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    lines.push(
      `vn ${normals[p3].toFixed(5)} ${normals[p3 + 1].toFixed(5)} ${normals[p3 + 2].toFixed(5)}`
    );
  }

  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] + 1;
    const b = indices[i + 1] + 1;
    const c = indices[i + 2] + 1;
    lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
  }

  const objBlob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  triggerBlobDownload(objBlob, objFilename);

  return {
    filename: objFilename,
    vertices: pointCount,
    triangles: geo.triangleCount,
  };
}

/**
 * Exports ALL combined 3D video frames fused into a single unified Stanford .PLY model
 * (either as a unified colored point cloud or unified triangulated mesh).
 */
export function exportCombinedSceneToPLY(
  frames: DepthFrame[],
  settings: ReconstructionSettings,
  sceneTitle: string,
  mode: 'mesh' | 'points'
): { filename: string; vertices: number; triangles: number } {
  const geo = inMillimetres(buildCombinedSceneGeometry(frames, settings, false));
  const baseName = `${sanitizeFilename(sceneTitle)}_combined_${mode === 'points' ? 'pointcloud' : 'mesh'}`;
  const plyFilename = `${baseName}.ply`;

  const { positions, normals, colors, indices, pointCount, triangleCount } = geo;
  const headerLines = [
    'ply',
    'format ascii 1.0',
    `comment Generated by DepthForge 3D Studio (Combined ${frames.length}-frame scene)`,
    `element vertex ${pointCount}`,
    'property float x',
    'property float y',
    'property float z',
    'property float nx',
    'property float ny',
    'property float nz',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
  ];

  if (mode === 'mesh') {
    headerLines.push(`element face ${triangleCount}`);
    headerLines.push('property list uchar int vertex_indices');
  }
  headerLines.push('end_header');

  const lines: string[] = [...headerLines];

  for (let i = 0; i < pointCount; i++) {
    const p3 = i * 3;
    const r = Math.min(255, Math.max(0, Math.round(colors[p3] * 255)));
    const g = Math.min(255, Math.max(0, Math.round(colors[p3 + 1] * 255)));
    const b = Math.min(255, Math.max(0, Math.round(colors[p3 + 2] * 255)));
    lines.push(
      `${positions[p3].toFixed(5)} ${positions[p3 + 1].toFixed(5)} ${positions[p3 + 2].toFixed(5)} ${normals[p3].toFixed(4)} ${normals[p3 + 1].toFixed(4)} ${normals[p3 + 2].toFixed(4)} ${r} ${g} ${b}`
    );
  }

  if (mode === 'mesh') {
    for (let i = 0; i < indices.length; i += 3) {
      lines.push(`3 ${indices[i]} ${indices[i + 1]} ${indices[i + 2]}`);
    }
  }

  const blob = new Blob([lines.join('\n')], { type: 'application/octet-stream' });
  triggerBlobDownload(blob, plyFilename);

  return {
    filename: plyFilename,
    vertices: pointCount,
    triangles: mode === 'mesh' ? triangleCount : 0,
  };
}

/**
 * Saves an item on its own as one sealed solid for 3D printing (.STL, millimetres, standing upright).
 * `heightMm` is the height the user typed; it is only used when the item's real size isn't known.
 */
export async function exportItemToSolidSTL(
  frames: DepthFrame[],
  settings: ReconstructionSettings,
  sceneTitle: string,
  heightMm: number,
  signal?: AbortSignal
): Promise<{ file: File; sizeMm: [number, number, number] } | null> {
  // A scan's surface is normally still at hand from showing it. If not, rebuild it off the page
  if (!frames[0].photoObject && !recallFusedSurface(frames, settings)) await buildSurfaceInBackground(frames, settings);
  if (signal?.aborted) throw new Error('Stopped');
  const geo = buildCombinedSceneGeometry(frames, settings);
  if (geo.item !== 'isolated') return null;
  const spot = frames[0].photoObject ? undefined : frames[0].scanItem;
  const made = await buildSolidInBackground(
    geo,
    // A single scan never saw the underside: it gets a flat base on the floor the item stood on
    { up: geo.up, base: spot && !spot.allSides ? { up: spot.up, floor: spot.floor } : undefined },
    geo.mmPerUnit ? { mmPerUnit: geo.mmPerUnit } : { heightMm },
    signal
  );
  if (!made) return null;
  return { file: new File([made.stl], `${sanitizeFilename(sceneTitle)}_solid.stl`, { type: 'model/stl' }), sizeMm: made.sizeMm };
}

import type { BuiltGeometryData } from './meshBuilder';

export interface HoleFillOptions {
  /** User-controlled hole fill strength in [0.1, 1.0] (default 0.45) */
  strength?: number;
  /** Maximum boundary edges in a closed loop eligible for capping (prevents bridging outer open backgrounds) */
  maxLoopEdges?: number;
  /** Maximum 3D radius (world units) of a hole loop eligible for capping */
  maxHoleRadius?: number;
}

export interface ResolvedHoleFillParams {
  strength: number;
  maxLoopEdges: number;
  maxHoleRadius: number;
  maxGridHoleRatio: number;
  harmonicIters: number;
  cliffRelax: number;
}

/**
 * Maps user-facing Fill Holes Strength [0.1..1.0] smoothly to both 2D depth-grid inpainting
 * and 3D topological loop-capping limits so small values seal tiny pinholes conservatively
 * while higher values close wide missing cavities cleanly without flat stretched spokes.
 */
export function resolveHoleFillParams(strength = 0.45): ResolvedHoleFillParams {
  const s = Math.max(0.1, Math.min(1.0, Number.isFinite(strength) ? strength : 0.45));
  const curved = Math.pow(s, 1.35);
  return {
    strength: s,
    maxLoopEdges: Math.round(24 + curved * 256), // 24..280 edges
    maxHoleRadius: 0.25 + curved * 1.6, // 0.29..1.85 world units
    maxGridHoleRatio: 0.02 + curved * 0.16, // 2%..18% of view pixels
    harmonicIters: Math.round(14 + s * 20), // 16..34 SOR passes
    cliffRelax: 1.18 + s * 0.67, // 1.25..1.85x depth jump relaxation
  };
}

/**
 * Pure 3D topological mesh hole-filling post-processor:
 * Finds closed interior open-boundary edge loops (edges belonging to exactly 1 triangle,
 * excluding the outer rectangular frame border) and seals them with smooth radial caps
 * (2-ring subdivided smooth dome for larger cavities) interpolating positions, UVs, colors,
 * depth colors, and recomputed area-weighted normals.
 */
export function fillTopologicalMeshHoles(
  geo: BuiltGeometryData,
  options: HoleFillOptions = {}
): BuiltGeometryData {
  const { positions, uvs, colors, depthColors, indices, pointCount } = geo;
  if (pointCount < 3 || indices.length < 3) return geo;

  const resolved = resolveHoleFillParams(options.strength ?? 0.45);
  const maxLoopEdges = options.maxLoopEdges ?? resolved.maxLoopEdges;
  const maxHoleRadius = options.maxHoleRadius ?? resolved.maxHoleRadius;

  // 1. Track directed half-edges (u -> v) via a zero-allocation open-addressed Int32Array hash table
  // (avoids V8 HeapNumber float boxing from `a * stride + b` in a JS Set<number>, preventing GC freezes!)
  const triCount = Math.floor(indices.length / 3);
  const edgeCount = triCount * 3;
  let htCap = 64;
  const targetCap = Math.max(64, edgeCount * 2);
  while (htCap < targetCap) htCap <<= 1;
  const htMask = htCap - 1;
  const htU = new Int32Array(htCap);
  const htV = new Int32Array(htCap);
  htU.fill(-1);

  const insertHalfEdge = (u: number, v: number) => {
    let slot = (Math.imul(u, 73856093) ^ Math.imul(v, 19349663)) & htMask;
    while (true) {
      const eu = htU[slot];
      if (eu === -1) {
        htU[slot] = u;
        htV[slot] = v;
        return;
      }
      if (eu === u && htV[slot] === v) return;
      slot = (slot + 1) & htMask;
    }
  };

  const hasHalfEdge = (u: number, v: number): boolean => {
    let slot = (Math.imul(u, 73856093) ^ Math.imul(v, 19349663)) & htMask;
    while (true) {
      const eu = htU[slot];
      if (eu === -1) return false;
      if (eu === u && htV[slot] === v) return true;
      slot = (slot + 1) & htMask;
    }
  };

  for (let t = 0; t < triCount; t++) {
    const o = t * 3;
    const a = indices[o];
    const b = indices[o + 1];
    const c = indices[o + 2];
    insertHalfEdge(a, b);
    insertHalfEdge(b, c);
    insertHalfEdge(c, a);
  }

  // 2. Collect open boundary half-edges (u -> v where reverse v -> u is missing)
  // Store outgoing boundary adjacency as nextBoundary (u -> v) — skip non-manifold pinch junctions
  const nextBoundary = new Int32Array(pointCount);
  const outDeg = new Uint8Array(pointCount);
  nextBoundary.fill(-1);

  const registerBoundary = (u: number, v: number) => {
    if (hasHalfEdge(v, u)) return;
    if (outDeg[u] === 0) {
      nextBoundary[u] = v;
    }
    outDeg[u]++;
  };

  for (let t = 0; t < triCount; t++) {
    const o = t * 3;
    const a = indices[o];
    const b = indices[o + 1];
    const c = indices[o + 2];
    registerBoundary(a, b);
    registerBoundary(b, c);
    registerBoundary(c, a);
  }

  const visited = new Uint8Array(pointCount);
  const extraPos: number[] = [];
  const extraUv: number[] = [];
  const extraCol: number[] = [];
  const extraDCol: number[] = [];
  const extraTris: number[] = [];

  const isOuterBorder = (vid: number): boolean => {
    const u = uvs[vid * 2];
    const v = uvs[vid * 2 + 1];
    return u <= 0.004 || u >= 0.996 || v <= 0.004 || v >= 0.996;
  };

  // 3. Trace closed boundary loops and cap eligible interior holes
  for (let start = 0; start < pointCount; start++) {
    if (visited[start] === 1 || outDeg[start] !== 1) continue;

    const loop: number[] = [];
    let cur = start;
    let validLoop = true;

    while (cur >= 0 && visited[cur] === 0) {
      visited[cur] = 1;
      if (outDeg[cur] !== 1 || isOuterBorder(cur)) {
        validLoop = false;
      }
      loop.push(cur);
      if (loop.length > maxLoopEdges) {
        validLoop = false;
        break;
      }
      cur = nextBoundary[cur];
    }

    if (!validLoop || cur !== start || loop.length < 3) continue;

    // Check 3D radius so giant exterior voids are never bridged across unrelated objects
    let cx = 0;
    let cy = 0;
    let cz = 0;
    let cu = 0;
    let cv = 0;
    let cr = 0;
    let cg = 0;
    let cb = 0;
    let dr = 0;
    let dg = 0;
    let db = 0;

    for (let k = 0; k < loop.length; k++) {
      const vid = loop[k];
      const p3 = vid * 3;
      const p2 = vid * 2;
      cx += positions[p3];
      cy += positions[p3 + 1];
      cz += positions[p3 + 2];
      cu += uvs[p2];
      cv += uvs[p2 + 1];
      cr += colors[p3];
      cg += colors[p3 + 1];
      cb += colors[p3 + 2];
      dr += depthColors[p3];
      dg += depthColors[p3 + 1];
      db += depthColors[p3 + 2];
    }

    const invN = 1 / loop.length;
    cx *= invN;
    cy *= invN;
    cz *= invN;
    cu *= invN;
    cv *= invN;
    cr *= invN;
    cg *= invN;
    cb *= invN;
    dr *= invN;
    dg *= invN;
    db *= invN;

    let maxDistSq = 0;
    const maxRadSq = maxHoleRadius * maxHoleRadius;
    for (let k = 0; k < loop.length; k++) {
      const p3 = loop[k] * 3;
      const dx = positions[p3] - cx;
      const dy = positions[p3 + 1] - cy;
      const dz = positions[p3 + 2] - cz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq > maxDistSq) maxDistSq = dSq;
    }
    if (maxDistSq > maxRadSq) continue;

    // Boundary half-edge goes u -> v around the hole, so cap triangles use reverse winding
    // to match the outward normal orientation of the surrounding mesh!
    const L = loop.length;
    if (L === 3) {
      extraTris.push(loop[0], loop[2], loop[1]);
    } else if (L >= 10) {
      // Smooth 2-ring radial subdivision cap for medium/large cavities
      const ringStart = pointCount + extraPos.length / 3;
      const tRing = 0.54;
      const tInv = 1 - tRing;

      for (let k = 0; k < L; k++) {
        const prev = loop[(k - 1 + L) % L];
        const curr = loop[k];
        const next = loop[(k + 1) % L];
        const pPrev3 = prev * 3;
        const pCurr3 = curr * 3;
        const pNext3 = next * 3;
        const pPrev2 = prev * 2;
        const pCurr2 = curr * 2;
        const pNext2 = next * 2;

        // Smooth local rim average before pulling inward toward centroid
        const rx = 0.25 * positions[pPrev3] + 0.5 * positions[pCurr3] + 0.25 * positions[pNext3];
        const ry = 0.25 * positions[pPrev3 + 1] + 0.5 * positions[pCurr3 + 1] + 0.25 * positions[pNext3 + 1];
        const rz = 0.25 * positions[pPrev3 + 2] + 0.5 * positions[pCurr3 + 2] + 0.25 * positions[pNext3 + 2];

        const ru = 0.25 * uvs[pPrev2] + 0.5 * uvs[pCurr2] + 0.25 * uvs[pNext2];
        const rv = 0.25 * uvs[pPrev2 + 1] + 0.5 * uvs[pCurr2 + 1] + 0.25 * uvs[pNext2 + 1];

        const rr = 0.25 * colors[pPrev3] + 0.5 * colors[pCurr3] + 0.25 * colors[pNext3];
        const rg = 0.25 * colors[pPrev3 + 1] + 0.5 * colors[pCurr3 + 1] + 0.25 * colors[pNext3 + 1];
        const rb = 0.25 * colors[pPrev3 + 2] + 0.5 * colors[pCurr3 + 2] + 0.25 * colors[pNext3 + 2];

        const rdr = 0.25 * depthColors[pPrev3] + 0.5 * depthColors[pCurr3] + 0.25 * depthColors[pNext3];
        const rdg = 0.25 * depthColors[pPrev3 + 1] + 0.5 * depthColors[pCurr3 + 1] + 0.25 * depthColors[pNext3 + 1];
        const rdb = 0.25 * depthColors[pPrev3 + 2] + 0.5 * depthColors[pCurr3 + 2] + 0.25 * depthColors[pNext3 + 2];

        extraPos.push(rx * tInv + cx * tRing, ry * tInv + cy * tRing, rz * tInv + cz * tRing);
        extraUv.push(ru * tInv + cu * tRing, rv * tInv + cv * tRing);
        extraCol.push(rr * tInv + cr * tRing, rg * tInv + cg * tRing, rb * tInv + cb * tRing);
        extraDCol.push(rdr * tInv + dr * tRing, rdg * tInv + dg * tRing, rdb * tInv + db * tRing);
      }

      const centerVid = pointCount + extraPos.length / 3;
      extraPos.push(cx, cy, cz);
      extraUv.push(cu, cv);
      extraCol.push(cr, cg, cb);
      extraDCol.push(dr, dg, db);

      for (let k = 0; k < L; k++) {
        const kn = (k + 1) % L;
        const u = loop[k];
        const v = loop[kn];
        const ru = ringStart + k;
        const rv = ringStart + kn;
        // Outer quad strip (rim -> inner ring)
        extraTris.push(v, u, ru);
        extraTris.push(v, ru, rv);
        // Inner fan (inner ring -> center)
        extraTris.push(rv, ru, centerVid);
      }
    } else {
      const centerVid = pointCount + extraPos.length / 3;
      extraPos.push(cx, cy, cz);
      extraUv.push(cu, cv);
      extraCol.push(cr, cg, cb);
      extraDCol.push(dr, dg, db);

      for (let k = 0; k < L; k++) {
        const u = loop[k];
        const v = loop[(k + 1) % L];
        extraTris.push(v, u, centerVid);
      }
    }
  }

  if (extraTris.length === 0) return geo;

  // 4. Pack merged buffers and recompute smooth area-weighted vertex normals
  const extraVerts = extraPos.length / 3;
  const totalVerts = pointCount + extraVerts;

  const outPositions = new Float32Array(totalVerts * 3);
  outPositions.set(positions);
  outPositions.set(extraPos, pointCount * 3);

  const outUvs = new Float32Array(totalVerts * 2);
  outUvs.set(uvs);
  outUvs.set(extraUv, pointCount * 2);

  const outColors = new Float32Array(totalVerts * 3);
  outColors.set(colors);
  outColors.set(extraCol, pointCount * 3);

  const outDepthColors = new Float32Array(totalVerts * 3);
  outDepthColors.set(depthColors);
  outDepthColors.set(extraDCol, pointCount * 3);

  const outIndices = new Uint32Array(indices.length + extraTris.length);
  outIndices.set(indices);
  outIndices.set(extraTris, indices.length);

  const outNormals = new Float32Array(totalVerts * 3);
  for (let t = 0; t < outIndices.length; t += 3) {
    const a3 = outIndices[t] * 3;
    const b3 = outIndices[t + 1] * 3;
    const c3 = outIndices[t + 2] * 3;

    const abx = outPositions[b3] - outPositions[a3];
    const aby = outPositions[b3 + 1] - outPositions[a3 + 1];
    const abz = outPositions[b3 + 2] - outPositions[a3 + 2];

    const acx = outPositions[c3] - outPositions[a3];
    const acy = outPositions[c3 + 1] - outPositions[a3 + 1];
    const acz = outPositions[c3 + 2] - outPositions[a3 + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    outNormals[a3] += nx;
    outNormals[a3 + 1] += ny;
    outNormals[a3 + 2] += nz;

    outNormals[b3] += nx;
    outNormals[b3 + 1] += ny;
    outNormals[b3 + 2] += nz;

    outNormals[c3] += nx;
    outNormals[c3 + 1] += ny;
    outNormals[c3 + 2] += nz;
  }

  for (let i = 0; i < totalVerts; i++) {
    const p3 = i * 3;
    const len = Math.hypot(outNormals[p3], outNormals[p3 + 1], outNormals[p3 + 2]);
    if (len > 1e-6) {
      outNormals[p3] /= len;
      outNormals[p3 + 1] /= len;
      outNormals[p3 + 2] /= len;
    } else if (i < pointCount) {
      outNormals[p3] = geo.normals[p3];
      outNormals[p3 + 1] = geo.normals[p3 + 1];
      outNormals[p3 + 2] = geo.normals[p3 + 2];
    } else {
      outNormals[p3 + 2] = 1;
    }
  }

  return {
    ...geo,
    positions: outPositions,
    normals: outNormals,
    uvs: outUvs,
    colors: outColors,
    depthColors: outDepthColors,
    indices: outIndices,
    pointCount: totalVerts,
    triangleCount: Math.floor(outIndices.length / 3),
  };
}

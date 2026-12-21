import * as THREE from 'three';

/**
 * Joint self-calibrating bundle adjustment.
 *
 * Monocular depth networks output *relative* disparity: every photo has its own unknown scale and
 * offset. Pinning the first photo to a guessed depth range bends the whole reconstruction, and the
 * remaining cameras then settle into that bent world with a deceptively small pixel error.
 *
 * This solver releases that guess. It refines camera poses, lens focal length, 3D points AND each
 * photo's disparity mapping (1/z = a * d + b) together, so parallax decides the true shape.
 */
export interface BundleObservation {
  cam: number;
  x: number;
  y: number;
  /** Raw normalized network disparity at (x, y) */
  d: number;
  weight: number;
}

export interface BundleInput {
  width: number;
  height: number;
  /** Image-plane half extents at unit depth for the current lens estimate */
  tanX: number;
  tanY: number;
  positions: THREE.Vector3[];
  quaternions: THREE.Quaternion[];
  /** Initial per-camera disparity mapping, 1/z = a * d + b */
  disparity: [number, number][];
  points: { point: THREE.Vector3; obs: BundleObservation[] }[];
  /** Expected relative noise of the depth maps (0.04 for AI depth, large for heuristic depth) */
  depthSigma: number;
}

export interface BundleResult {
  positions: THREE.Vector3[];
  quaternions: THREE.Quaternion[];
  disparity: [number, number][];
  points: THREE.Vector3[];
  /** Multiply the input tanX / tanY by this to get the refined lens */
  tanScale: number;
  /** Per-point flag: false when the point was rejected as an outlier */
  inlier: boolean[];
  medianReprojPx: number;
  /** Median relative disagreement between calibrated depth maps and solved points */
  medianDepthErr: number;
}

const PIXEL_SIGMA = 0.8;
const FOCAL_PRIOR_SIGMA = 0.09;

/** In-place Cholesky solve of a symmetric positive-definite system. Returns false if singular. */
function choleskySolve(A: Float64Array, b: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j];
    for (let k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
    if (!(s > 1e-14)) return false;
    const l = Math.sqrt(s);
    A[j * n + j] = l;
    for (let i = j + 1; i < n; i++) {
      let t = A[i * n + j];
      for (let k = 0; k < j; k++) t -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = t / l;
    }
  }
  for (let i = 0; i < n; i++) {
    let t = b[i];
    for (let k = 0; k < i; k++) t -= A[i * n + k] * b[k];
    b[i] = t / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let t = b[i];
    for (let k = i + 1; k < n; k++) t -= A[k * n + i] * b[k];
    b[i] = t / A[i * n + i];
  }
  return true;
}

const median = (v: number[]): number => {
  if (v.length === 0) return 0;
  const s = v.slice().sort((a, b) => a - b);
  return s[s.length >> 1];
};

export function solveJointBundle(input: BundleInput, iterations = 40): BundleResult | null {
  const { width: w, height: h, depthSigma } = input;
  const nCam = input.positions.length;
  const nPt = input.points.length;
  if (nCam < 2 || nPt < 12) return null;

  // Layout: cameras 1..n-1 (rotation 3, centre 3) | disparity a,b for every camera | log focal
  const poseOff = (c: number) => (c - 1) * 6;
  const dispOff = (c: number) => (nCam - 1) * 6 + c * 2;
  const focalOff = (nCam - 1) * 6 + nCam * 2;
  const N = focalOff + 1;

  const fx0 = (w - 1) / (2 * input.tanX);
  const fy0 = (h - 1) / (2 * input.tanY);
  const cx = (w - 1) / 2;
  const cy = (h - 1) / 2;

  let pos = input.positions.map((p) => p.clone());
  let quat = input.quaternions.map((q) => q.clone().normalize());
  let disp = input.disparity.map((d) => [d[0], d[1]] as [number, number]);
  let pts = new Float64Array(nPt * 3);
  input.points.forEach((p, i) => {
    pts[i * 3] = p.point.x;
    pts[i * 3 + 1] = p.point.y;
    pts[i * 3 + 2] = p.point.z;
  });
  let logF = 0;
  const disp0 = disp.map((d) => [d[0], d[1]] as [number, number]);
  const inlier = new Array<boolean>(nPt).fill(true);

  const rotOf = (q: THREE.Quaternion) => new THREE.Matrix4().makeRotationFromQuaternion(q).elements;

  type State = {
    pos: THREE.Vector3[];
    quat: THREE.Quaternion[];
    disp: [number, number][];
    pts: Float64Array;
    logF: number;
  };

  // Residuals for one observation: [du, dv, dDepth]; camera-space point goes in pc
  const pc = new Float64Array(3);
  const res = new Float64Array(3);
  const evalObs = (s: State, R: ArrayLike<number>, pi: number, o: BundleObservation): boolean => {
    const c = s.pos[o.cam];
    const dx = s.pts[pi * 3] - c.x;
    const dy = s.pts[pi * 3 + 1] - c.y;
    const dz = s.pts[pi * 3 + 2] - c.z;
    pc[0] = R[0] * dx + R[1] * dy + R[2] * dz;
    pc[1] = R[4] * dx + R[5] * dy + R[6] * dz;
    pc[2] = R[8] * dx + R[9] * dy + R[10] * dz;
    const z = -pc[2];
    if (z < 0.05) return false;
    const f = Math.exp(s.logF);
    res[0] = (cx + (fx0 * f * pc[0]) / z - o.x) / PIXEL_SIGMA;
    res[1] = (cy - (fy0 * f * pc[1]) / z - o.y) / PIXEL_SIGMA;
    const ab = s.disp[o.cam];
    res[2] = ((ab[0] * o.d + ab[1]) * z - 1) / depthSigma;
    return true;
  };

  const priorCost = (s: State): number => {
    let c = (s.logF / FOCAL_PRIOR_SIGMA) ** 2;
    for (let i = 0; i < nCam; i++) {
      const ref = Math.max(0.05, Math.abs(disp0[i][0]));
      c += ((s.disp[i][0] - disp0[i][0]) / ref) ** 2 + ((s.disp[i][1] - disp0[i][1]) / ref) ** 2;
    }
    return c;
  };

  // Cauchy-robust cost
  const cost = (s: State): number => {
    const Rs = s.quat.map(rotOf);
    let c = priorCost(s);
    for (let p = 0; p < nPt; p++) {
      if (!inlier[p]) continue;
      for (const o of input.points[p].obs) {
        if (!evalObs(s, Rs[o.cam], p, o)) {
          c += 20;
          continue;
        }
        const e2 = res[0] * res[0] + res[1] * res[1];
        c += o.weight * (4 * Math.log1p(e2 / 4) + Math.log1p(res[2] * res[2]));
      }
    }
    return c;
  };

  let state: State = { pos, quat, disp, pts, logF };
  let current = cost(state);
  let lambda = 1e-3;

  const Hcc = new Float64Array(N * N);
  const bc = new Float64Array(N);
  const Hpp = new Float64Array(nPt * 9);
  const bp = new Float64Array(nPt * 3);
  // Camera/point coupling rows stored per observation (9 camera params: pose 6, disparity 2, focal 1)
  const obsTotal = input.points.reduce((a, p) => a + p.obs.length, 0);
  const W = new Float64Array(obsTotal * 27);

  const Jc = new Float64Array(27);
  const Jp = new Float64Array(9);
  const idx = new Int32Array(9);
  const fillIdx = (cam: number) => {
    for (let k = 0; k < 6; k++) idx[k] = cam > 0 ? poseOff(cam) + k : -1;
    idx[6] = dispOff(cam);
    idx[7] = dispOff(cam) + 1;
    idx[8] = focalOff;
  };

  const linearize = () => {
    Hcc.fill(0);
    bc.fill(0);
    Hpp.fill(0);
    bp.fill(0);
    W.fill(0);
    const Rs = state.quat.map(rotOf);
    const f = Math.exp(state.logF);
    let oi = -1;
    for (let p = 0; p < nPt; p++) {
      for (const o of input.points[p].obs) {
        oi++;
        if (!inlier[p]) continue;
        const R = Rs[o.cam];
        if (!evalObs(state, R, p, o)) continue;
        const z = -pc[2];
        const iz = 1 / z;
        const wPix = o.weight / (1 + (res[0] * res[0] + res[1] * res[1]) / 4);
        const wDep = o.weight / (1 + res[2] * res[2]);
        const ab = state.disp[o.cam];
        const dispVal = ab[0] * o.d + ab[1];

        // d(residual)/d(camera-space point)
        const fx = (fx0 * f) / PIXEL_SIGMA;
        const fy = (fy0 * f) / PIXEL_SIGMA;
        const D = [
          fx * iz, 0, fx * pc[0] * iz * iz,
          0, -fy * iz, -fy * pc[1] * iz * iz,
          0, 0, -dispVal / depthSigma,
        ];
        for (let r = 0; r < 3; r++) {
          const a = D[r * 3];
          const b = D[r * 3 + 1];
          const c = D[r * 3 + 2];
          // point: R^T columns
          const gx = a * R[0] + b * R[4] + c * R[8];
          const gy = a * R[1] + b * R[5] + c * R[9];
          const gz = a * R[2] + b * R[6] + c * R[10];
          Jp[r * 3] = gx;
          Jp[r * 3 + 1] = gy;
          Jp[r * 3 + 2] = gz;
          // local rotation q <- q * exp(delta): dp = p x delta
          Jc[r * 9] = b * pc[2] - c * pc[1];
          Jc[r * 9 + 1] = c * pc[0] - a * pc[2];
          Jc[r * 9 + 2] = a * pc[1] - b * pc[0];
          Jc[r * 9 + 3] = -gx;
          Jc[r * 9 + 4] = -gy;
          Jc[r * 9 + 5] = -gz;
          Jc[r * 9 + 6] = r === 2 ? (o.d * z) / depthSigma : 0;
          Jc[r * 9 + 7] = r === 2 ? z / depthSigma : 0;
          Jc[r * 9 + 8] = r === 0 ? fx * pc[0] * iz : r === 1 ? -fy * pc[1] * iz : 0;
        }

        fillIdx(o.cam);
        for (let r = 0; r < 3; r++) {
          const wr = r < 2 ? wPix : wDep;
          for (let i = 0; i < 9; i++) {
            const ji = Jc[r * 9 + i] * wr;
            const gi = idx[i];
            if (gi < 0 || ji === 0) continue;
            bc[gi] -= ji * res[r];
            for (let j = 0; j < 9; j++) if (idx[j] >= 0) Hcc[gi * N + idx[j]] += ji * Jc[r * 9 + j];
            for (let j = 0; j < 3; j++) W[oi * 27 + i * 3 + j] += ji * Jp[r * 3 + j];
          }
          for (let i = 0; i < 3; i++) {
            const ji = Jp[r * 3 + i] * wr;
            bp[p * 3 + i] -= ji * res[r];
            for (let j = 0; j < 3; j++) Hpp[p * 9 + i * 3 + j] += ji * Jp[r * 3 + j];
          }
        }
      }
    }
    // Weak priors keep low-parallax scans well-posed and fix the free overall scale
    Hcc[focalOff * N + focalOff] += 1 / FOCAL_PRIOR_SIGMA ** 2;
    bc[focalOff] -= state.logF / FOCAL_PRIOR_SIGMA ** 2;
    for (let i = 0; i < nCam; i++) {
      const ref = Math.max(0.05, Math.abs(disp0[i][0]));
      for (let k = 0; k < 2; k++) {
        const g = dispOff(i) + k;
        Hcc[g * N + g] += 1 / (ref * ref);
        bc[g] -= (state.disp[i][k] - disp0[i][k]) / (ref * ref);
      }
    }
  };

  const S = new Float64Array(N * N);
  const rhs = new Float64Array(N);
  const Hinv = new Float64Array(nPt * 9);

  const trySolve = (lam: number): State | null => {
    S.set(Hcc);
    rhs.set(bc);
    for (let i = 0; i < N; i++) S[i * N + i] += lam * Hcc[i * N + i] + 1e-9;

    let oi = 0;
    const Y = new Float64Array(27);
    for (let p = 0; p < nPt; p++) {
      const obs = input.points[p].obs;
      if (!inlier[p]) {
        oi += obs.length;
        continue;
      }
      const o9 = p * 9;
      const a = Hpp[o9] * (1 + lam) + 1e-9;
      const b = Hpp[o9 + 1];
      const c = Hpp[o9 + 2];
      const d = Hpp[o9 + 4] * (1 + lam) + 1e-9;
      const e = Hpp[o9 + 5];
      const g = Hpp[o9 + 8] * (1 + lam) + 1e-9;
      const A = d * g - e * e;
      const B = c * e - b * g;
      const C = b * e - c * d;
      const det = a * A + b * B + c * C;
      if (!(Math.abs(det) > 1e-18)) {
        Hinv.fill(0, o9, o9 + 9);
        oi += obs.length;
        continue;
      }
      const id = 1 / det;
      Hinv[o9] = A * id;
      Hinv[o9 + 1] = Hinv[o9 + 3] = B * id;
      Hinv[o9 + 2] = Hinv[o9 + 6] = C * id;
      Hinv[o9 + 4] = (a * g - c * c) * id;
      Hinv[o9 + 5] = Hinv[o9 + 7] = (b * c - a * e) * id;
      Hinv[o9 + 8] = (a * d - b * b) * id;

      for (let k = 0; k < obs.length; k++) {
        const wk = (oi + k) * 27;
        fillIdx(obs[k].cam);
        const rows = Int32Array.from(idx);
        for (let i = 0; i < 9; i++)
          for (let j = 0; j < 3; j++)
            Y[i * 3 + j] =
              W[wk + i * 3] * Hinv[o9 + j] +
              W[wk + i * 3 + 1] * Hinv[o9 + 3 + j] +
              W[wk + i * 3 + 2] * Hinv[o9 + 6 + j];
        for (let i = 0; i < 9; i++) {
          if (rows[i] < 0) continue;
          rhs[rows[i]] -= Y[i * 3] * bp[p * 3] + Y[i * 3 + 1] * bp[p * 3 + 1] + Y[i * 3 + 2] * bp[p * 3 + 2];
        }
        for (let m = 0; m < obs.length; m++) {
          const wm = (oi + m) * 27;
          fillIdx(obs[m].cam);
          for (let i = 0; i < 9; i++) {
            if (rows[i] < 0) continue;
            const row = rows[i] * N;
            for (let j = 0; j < 9; j++) {
              if (idx[j] < 0) continue;
              S[row + idx[j]] -=
                Y[i * 3] * W[wm + j * 3] + Y[i * 3 + 1] * W[wm + j * 3 + 1] + Y[i * 3 + 2] * W[wm + j * 3 + 2];
            }
          }
        }
      }
      oi += obs.length;
    }
    if (!choleskySolve(S, rhs, N)) return null;

    const next: State = {
      pos: state.pos.map((p) => p.clone()),
      quat: state.quat.map((q) => q.clone()),
      disp: state.disp.map((d) => [d[0], d[1]] as [number, number]),
      pts: new Float64Array(state.pts),
      logF: state.logF + rhs[focalOff],
    };
    const dq = new THREE.Quaternion();
    const ax = new THREE.Vector3();
    for (let c = 0; c < nCam; c++) {
      next.disp[c][0] += rhs[dispOff(c)];
      next.disp[c][1] += rhs[dispOff(c) + 1];
      if (c === 0) continue;
      const g = poseOff(c);
      ax.set(rhs[g], rhs[g + 1], rhs[g + 2]);
      const ang = ax.length();
      if (ang > 0.6) return null;
      if (ang > 1e-12) next.quat[c].multiply(dq.setFromAxisAngle(ax.divideScalar(ang), ang)).normalize();
      next.pos[c].x += rhs[g + 3];
      next.pos[c].y += rhs[g + 4];
      next.pos[c].z += rhs[g + 5];
    }
    oi = 0;
    for (let p = 0; p < nPt; p++) {
      const obs = input.points[p].obs;
      if (!inlier[p]) {
        oi += obs.length;
        continue;
      }
      const t = [bp[p * 3], bp[p * 3 + 1], bp[p * 3 + 2]];
      for (let k = 0; k < obs.length; k++) {
        const wk = (oi + k) * 27;
        fillIdx(obs[k].cam);
        for (let i = 0; i < 9; i++) {
          if (idx[i] < 0) continue;
          const dv = rhs[idx[i]];
          for (let j = 0; j < 3; j++) t[j] -= W[wk + i * 3 + j] * dv;
        }
      }
      for (let j = 0; j < 3; j++)
        next.pts[p * 3 + j] +=
          Hinv[p * 9 + j * 3] * t[0] + Hinv[p * 9 + j * 3 + 1] * t[1] + Hinv[p * 9 + j * 3 + 2] * t[2];
      oi += obs.length;
    }
    return next;
  };

  const optimize = (maxIter: number) => {
    current = cost(state);
    for (let it = 0; it < maxIter; it++) {
      linearize();
      let improved = false;
      for (let attempt = 0; attempt < 7; attempt++) {
        const cand = trySolve(lambda);
        const cc = cand ? cost(cand) : Infinity;
        if (cand && cc < current) {
          const gain = (current - cc) / Math.max(1e-9, current);
          state = cand;
          current = cc;
          lambda = Math.max(1e-8, lambda * 0.25);
          improved = gain > 1e-5;
          break;
        }
        lambda = Math.min(1e6, lambda * 6);
      }
      if (!improved) break;
    }
  };

  const measure = (): { px: number[]; dep: number[] } => {
    const Rs = state.quat.map(rotOf);
    const px: number[] = [];
    const dep: number[] = [];
    for (let p = 0; p < nPt; p++) {
      let good = 0;
      const obs = input.points[p].obs;
      for (const o of obs) {
        if (o.weight <= 0) continue;
        if (!evalObs(state, Rs[o.cam], p, o)) {
          o.weight = 0;
          continue;
        }
        const e = Math.hypot(res[0], res[1]) * PIXEL_SIGMA;
        if (inlier[p]) {
          px.push(e);
          dep.push(Math.abs(res[2]) * depthSigma);
        }
        // Drop the one bad sighting, not the whole track
        if (e >= 3.2) o.weight = 0;
        else good++;
      }
      inlier[p] = good >= 2;
    }
    return { px, dep };
  };

  optimize(iterations);
  measure();
  if (inlier.filter(Boolean).length < 12) return null;
  lambda = 1e-4;
  optimize(Math.ceil(iterations / 2));
  const stats = measure();

  if (state.disp.some((d) => !(d[0] > 0) || !Number.isFinite(d[1]))) return null;

  return {
    positions: state.pos,
    quaternions: state.quat,
    disparity: state.disp,
    points: Array.from({ length: nPt }, (_, i) => new THREE.Vector3(state.pts[i * 3], state.pts[i * 3 + 1], state.pts[i * 3 + 2])),
    tanScale: Math.exp(-state.logF),
    inlier,
    medianReprojPx: median(stats.px),
    medianDepthErr: median(stats.dep),
  };
}

/**
 * Fits the smooth residual bend a depth network leaves behind (linear + quadratic in image
 * position) against solved 3D points, and samples it onto an n x n lattice of disparity offsets.
 * Ridge-regularized and robust, so sparse or uneven points shrink it toward zero, never blow up.
 */
export function fitSmoothDisparityBend(
  samples: { u: number; v: number; residual: number }[],
  n: number,
  limit: number
): number[] | undefined {
  if (samples.length < 24) return undefined;
  const K = 6;
  const basis = (u: number, v: number) => [1, u, v, u * u, u * v, v * v];
  let coef = new Float64Array(K);
  const scale = Math.max(1e-5, 1.5 * median(samples.map((s) => Math.abs(s.residual))));
  for (let it = 0; it < 6; it++) {
    const A = new Float64Array(K * K);
    const b = new Float64Array(K);
    let wTot = 0;
    for (const s of samples) {
      const f = basis(s.u, s.v);
      const r = s.residual - f.reduce((acc, x, k) => acc + x * coef[k], 0);
      const wt = 1 / (1 + (r / scale) ** 2);
      wTot += wt;
      for (let i = 0; i < K; i++) {
        b[i] += wt * f[i] * s.residual;
        for (let j = 0; j < K; j++) A[i * K + j] += wt * f[i] * f[j];
      }
    }
    for (let i = 0; i < K; i++) A[i * K + i] += 0.02 * wTot + 1e-9;
    if (!choleskySolve(A, b, K)) return undefined;
    coef = b;
  }
  const grid: number[] = [];
  for (let gy = 0; gy < n; gy++) {
    for (let gx = 0; gx < n; gx++) {
      const u = (gx / (n - 1)) * 2 - 1;
      const v = 1 - (gy / (n - 1)) * 2;
      const val = basis(u, v).reduce((acc, x, k) => acc + x * coef[k], 0);
      grid.push(Math.max(-limit, Math.min(limit, val)));
    }
  }
  return grid;
}

/**
 * Free-form version of fitSmoothDisparityBend for views with hundreds of solved points: every lattice
 * node moves on its own, held together by a smoothness term. Robust to mismatched points.
 */
export function fitDisparityLattice(
  samples: { u: number; v: number; residual: number }[],
  n: number,
  limit: number
): number[] | undefined {
  if (samples.length < 60) return fitSmoothDisparityBend(samples, n, limit);
  const N = n * n;
  let x = new Float64Array(N);
  const scale = Math.max(2e-4, 1.5 * median(samples.map((s) => Math.abs(s.residual))));
  const smooth = (samples.length / N) * 0.5;
  for (let it = 0; it < 6; it++) {
    const A = new Float64Array(N * N);
    const b = new Float64Array(N);
    for (const s of samples) {
      const gx = Math.max(0, Math.min(n - 1.0001, (s.u + 1) * 0.5 * (n - 1)));
      const gy = Math.max(0, Math.min(n - 1.0001, (1 - s.v) * 0.5 * (n - 1)));
      const x0 = gx | 0;
      const y0 = gy | 0;
      const fx = gx - x0;
      const fy = gy - y0;
      const id = [y0 * n + x0, y0 * n + x0 + 1, (y0 + 1) * n + x0, (y0 + 1) * n + x0 + 1];
      const wt = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy];
      let r = s.residual;
      for (let k = 0; k < 4; k++) r -= wt[k] * x[id[k]];
      const rob = 1 / (1 + (r / scale) ** 2);
      for (let i = 0; i < 4; i++) {
        b[id[i]] += rob * wt[i] * s.residual;
        for (let j = 0; j < 4; j++) A[id[i] * N + id[j]] += rob * wt[i] * wt[j];
      }
    }
    const tie = (p: number, q: number) => {
      A[p * N + p] += smooth;
      A[q * N + q] += smooth;
      A[p * N + q] -= smooth;
      A[q * N + p] -= smooth;
    };
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        A[(j * n + i) * N + j * n + i] += smooth * 0.02 + 1e-9;
        if (i + 1 < n) tie(j * n + i, j * n + i + 1);
        if (j + 1 < n) tie(j * n + i, (j + 1) * n + i);
      }
    if (!choleskySolve(A, b, N)) return fitSmoothDisparityBend(samples, n, limit);
    x = b;
  }
  return Array.from(x, (v) => Math.max(-limit, Math.min(limit, v)));
}

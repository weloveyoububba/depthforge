import type { CombinedBuiltGeometryData, CombinedViewGroup } from './sceneFusion';
import { blur, clamp, holesOf, colorClash, outlineOf, outsideBy, pixelX, pixelY, rayX, rayY, reachOf, sample, solveLinear, solveSides, type Outline, type SideCamera, type SideView } from './fourSides';
import { sampleDepthColormap } from './meshBuilder';
import { giveRealSize, type RealSize } from './realSize';
import { FLOOR, matchFloor, type FloorPair } from './floorMatch';
import { fitSides, fitSidesWell, joinSides, plainLens, withLens, type JoinedSurface, type Lens } from './sideDepth';
import { paintFromSides } from './sidePaint';
import { biggestPiece, carvings, fair, finer, surfaceOf } from './objectFromPhoto';

export interface FourSidesResult {
  geometry: CombinedBuiltGeometryData;
  /** How well the outlines agree, as a share of the item's size. Above about 0.02 the photos don't fit together. */
  misfit: number;
  /** Whether the given real size matched what the photos show */
  sizeFits?: boolean;
  /** The photos turned out to go around the other way */
  turned: boolean;
  /** Photos that went into it, by their place in the list */
  used: number[];
}

/** Where a spot lands in photo `o`: pixel position and distance from the lens. Not valid behind the lens. */
function project(o: Outline, cam: SideCamera, x: number, y: number, z: number, to: Float64Array): void {
  const { rot: R, shift: S } = cam;
  const far = -(R[6] * x + R[7] * y + R[8] * z + S[2]);
  to[2] = far;
  to[0] = pixelX(o, (R[0] * x + R[1] * y + R[2] * z + S[0]) / far);
  to[1] = pixelY(o, (R[3] * x + R[4] * y + R[5] * z + S[1]) / far);
}

/**
 * Photos of the item from several sides -> one closed object. The outlines carve the overall shape, the
 * AI's depth then works the hollows and curves the outlines can't show, and every side is painted from the
 * photo that saw it best.
 */
export function buildFromSides(
  views: SideView[],
  linearColors = true,
  stage: (text: string) => void = () => {},
  size?: RealSize,
  /** Coarser, for a phone that is short of memory */
  light = false
): FourSidesResult | null {
  stage('Working out where each photo was taken');
  let plain = views.map(outlineOf);
  let outlines = plain;
  if (outlines.some((o) => o.box[2] - o.box[0] < 12 || o.box[3] - o.box[1] < 12)) return null;
  let n = views.length;
  // The four sides first: they are the most different, so they pin each other down. Corners slot in after
  const main = views.flatMap((v, i) => (v.turn % 90 === 0 ? [i] : []));
  const corners = n > main.length && main.length === 4;
  const some = (from: Outline[]) => (corners ? main.map((i) => from[i]) : from);
  const first = standpoints(some(outlines), size);
  let found = first;
  let turned = false;
  if (n >= 4 && first.solved.cost > 0.1 && !first.onFloor) {
    // Walked around the other way? Then left and right trade places. Only act when it is plain
    const other = plain.map((o) => ({ ...o, view: { ...o.view, turn: (360 - o.view.turn) % 360 } }));
    const quick = solveSides(some(other), size);
    if (quick.cost < first.solved.cost * 0.7) {
      const again = standpoints(some(other), size, quick);
      if (again.onFloor || again.doubt < first.doubt - 0.25) {
        found = again;
        turned = true;
        plain = other;
        outlines = other;
      }
    }
  }
  const { misfit } = found.solved;
  if (corners) stage('Fitting in the corner photos');
  let { onFloor, place } = found;
  let used = views.map((_, i) => i);
  if (corners) {
    const slotted = slotCorners(outlines, main, found);
    ({ onFloor, place, used } = slotted);
    plain = used.map((i) => plain[i]);
    outlines = plain;
    n = used.length;
  }
  stage('Lining up the surfaces');
  const fitted = fitSidesWell(outlines, place.cameras, place.ground, { floor: onFloor?.floor, slack: 0.015, hold: !!onFloor, lens: place.lens });
  const cameras = fitted?.cameras ?? place.cameras;
  if (fitted) outlines = withLens(plain, fitted.lens);
  let ground = -9;

  stage('Carving the shape');
  /** Distance outside the solid all the outlines allow, in item units; negative inside */
  const hull = (x: number, y: number, z: number): number => {
    let most = ground - y;
    for (let j = 0; j < n; j++) {
      const { rot: R, shift: S } = cameras[j];
      const far = -(R[6] * x + R[7] * y + R[8] * z + S[2]);
      if (far < 0.05) return 9;
      const e = outsideBy(outlines[j], (R[0] * x + R[1] * y + R[2] * z + S[0]) / far, (R[3] * x + R[4] * y + R[5] * z + S[1]) / far, outlines[j].wall) * far;
      if (e > most) most = e;
    }
    return most;
  };
  let reach = 0;
  outlines.forEach((o, j) => {
    reach = Math.max(reach, (Math.hypot(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px * -cameras[j].shift[2]) / 2);
  });
  reach *= 1.6;
  ground = onFloor && fitted ? fitted.ground : footOf(outlines, cameras, hull, reach);
  // Where in space the item is
  const lo = [9, 9, 9];
  const hi = [-9, -9, -9];
  const M = 72;
  for (let k = 0; k <= M; k++)
    for (let j = 0; j <= M; j++)
      for (let i = 0; i <= M; i++) {
        const at = [i, j, k].map((v) => (v / M - 0.5) * 2 * reach);
        if (hull(at[0], at[1], at[2]) > (reach / M) * 0.8) continue;
        for (let c = 0; c < 3; c++) {
          lo[c] = Math.min(lo[c], at[c]);
          hi[c] = Math.max(hi[c], at[c]);
        }
      }
  if (hi[0] < lo[0]) return null;
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const room = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  const g = light ? Math.max(span / 165, Math.cbrt(room / 1_000_000)) : Math.max(span / 230, Math.cbrt(room / 2_600_000));
  const pad = 4;
  const from = lo.map((v) => v - pad * g);
  const [nx, ny, nz] = [0, 1, 2].map((c) => Math.ceil((hi[c] - lo[c]) / g) + 2 * pad + 1);
  let field: Float32Array = new Float32Array(nx * ny * nz);
  for (let k = 0, q = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++, q++) field[q] = hull(from[0] + i * g, from[1] + j * g, from[2] + k * g);

  if (fitted) {
    const open = openings(outlines, cameras, span);
    const surface = joinSides(plain, fitted.lens, cameras, fitted.fits, span);
    keepOutlines(outlines, cameras, field, surface, from, g, [nx, ny, nz], span);
    for (let k = 0, q = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++, q++) {
          let f = field[q];
          if (f < 4 * g) {
            const s = surface.at(from[0] + i * g, from[1] + j * g, from[2] + k * g);
            if (s > f) f = s;
            if (open && f < 0) f = Math.max(f, open.between(from[0] + i * g, from[1] + j * g, from[2] + k * g));
          }
          if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) f = Math.max(f, g);
          field[q] = clamp(f, -4 * g, 4 * g);
        }
  } else {
  // --- Corners. Four outlines a quarter turn apart leave everything square. The AI's depth is too rough to
  // carve with, but good at telling a round side from a flat one, so it only sets how round each height is.
  // Wide, low things are mostly top, which outlines say little about: those are carved instead
  const standing = hi[1] - ground > span * 0.68;
  if (standing) {
    const rounder = cornerRounder(outlines, cameras);
    for (let j = 0; j < ny; j++) {
      const y = from[1] + j * g;
      for (let k = 0; k < nz; k++)
        for (let i = 0; i < nx; i++) {
          const q = (k * ny + j) * nx + i;
          if (field[q] < 3 * g) field[q] = Math.max(field[q], rounder(from[0] + i * g, y, from[2] + k * g));
        }
    }
  }

  const cut = hollows(outlines, cameras, hull, field, from, g, [nx, ny, nz], span);
  // Seen from above at an angle, a broad flat top turns into a low tent: there, and only there, the depth
  // also works on standing things
  const broad = standing ? topWidth(field, from, g, [nx, ny, nz], hi[1]) : 0;
  const tent = broad > span * 0.3 ? broad * 0.3 : 0;
  for (let k = 0, q = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++, q++) {
        let f = field[q];
        const y = from[1] + j * g;
        const worked = standing ? (tent > 0 ? clamp((y - (hi[1] - tent)) / (tent * 0.35), 0, 1) : 0) : 1;
        if (worked > 0 && f < 4 * g) {
          const deeper = cut(from[0] + i * g, y, from[2] + k * g);
          if (deeper > f) f += (Math.min(deeper, 4 * g) - f) * worked;
        }
        if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) f = Math.max(f, g);
        field[q] = clamp(f, -4 * g, 4 * g);
      }
  }
  if (fitted) {
    const open = openings(outlines, cameras, span);
    if (open) trimFlaps(field, nx, ny, nz, g, Math.max(2, Math.round((span * 0.011) / g)), (i, j, k) => open.beside(from[0] + i * g, from[1] + j * g, from[2] + k * g));
    // Inside a cup the photos' surfaces meet in thin fins and a post. Nothing that far in from the outlines shows
    // up in them, so nothing says those are real
    trimFlaps(field, nx, ny, nz, g, Math.max(3, Math.round((span * 0.05) / g)), (i, j, k) => hull(from[0] + i * g, from[1] + j * g, from[2] + k * g) < -span * 0.06);
  }
  for (let pass = 0; pass < 2; pass++)
    for (const [stride, count] of [[1, nx], [nx, ny], [nx * ny, nz]] as const) {
      const src = field;
      const dst = src.slice();
      for (let i = 0; i < src.length; i++) {
        const at = ((i / stride) | 0) % count;
        if (at > 0 && at < count - 1) dst[i] = (src[i - stride] + 2 * src[i] + src[i + stride]) / 4;
      }
      field = dst;
    }

  const coarse = surfaceOf(field, nx, ny, nz);
  const skin = coarse.tri.length < 600000 ? finer(coarse) : coarse;
  if (skin.tri.length < 300) return null;
  const tri = biggestPiece(skin.tri, skin.pos.length / 3, 0.05);
  const nv = skin.pos.length / 3;
  const own = new Float64Array(nv * 3);
  for (let i = 0; i < nv * 3; i++) own[i] = from[i % 3] + skin.pos[i] * g;
  fair(own, tri, nv, 18);

  stage('Painting every side from its photo');
  const painted = paint(outlines, cameras, own, tri, nv, span, ground, linearColors);
  const sized = size ? giveRealSize(painted, size, 1.4) : null;
  return { geometry: sized?.object ?? painted, misfit, turned, sizeFits: sized?.fits, used };
}

/** Removes thin sheets left standing where `at` says so: whatever a small block doesn't fit into */
function trimFlaps(field: Float32Array, nx: number, ny: number, nz: number, g: number, r: number, at: (i: number, j: number, k: number) => boolean): void {
  let core: Uint8Array = Uint8Array.from(field, (v) => (v < 0 ? 1 : 0));
  const spread = (src: Uint8Array, stride: number, count: number, by: number, want: 0 | 1): Uint8Array => {
    const dst = src.slice();
    for (let q = 0; q < src.length; q++) {
      if (src[q] !== want) continue;
      const here = ((q / stride) | 0) % count;
      for (let d = -by; d <= by; d++) if (here + d >= 0 && here + d < count) dst[q + d * stride] = want;
    }
    return dst;
  };
  const ways = [[1, nx], [nx, ny], [nx * ny, nz]] as const;
  for (const [stride, count] of ways) core = spread(core, stride, count, r, 0);
  for (const [stride, count] of ways) core = spread(core, stride, count, r + 1, 1);
  for (let k = 0, q = 0; k < nz; k++)
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++, q++) if (field[q] < 0 && core[q] === 0 && at(i, j, k)) field[q] = 0.7 * g;
}

/**
 * Under a handle, the front photo and the back photo each show an opening, but from above neither shows all of
 * it, and a bar stays standing between the two. Where opposite photos both see through, right next to a spot,
 * that spot is open too. Returns how far inside the opening a spot is (negative = not), or null without any.
 */
function openings(outlines: Outline[], cameras: SideCamera[], span: number): { between: (x: number, y: number, z: number) => number; beside: (x: number, y: number, z: number) => boolean } | null {
  const holes = outlines.map((o) => {
    const hole = holesOf(o.on, o.w, o.h);
    return hole ? reachOf(Uint8Array.from(hole, (v) => 1 - v), o.w, o.h) : null;
  });
  if (holes.filter((v) => v).length < 2) return null;
  const near = span * 0.08;
  const at = new Float64Array(3);
  const between = (x: number, y: number, z: number): number => {
    let best = -9;
    const close: [number, number, number][] = [];
    holes.forEach((map, k) => {
      if (!map) return;
      const o = outlines[k];
      project(o, cameras[k], x, y, z, at);
      if (at[0] < 0 || at[1] < 0 || at[0] > o.w - 1 || at[1] > o.h - 1) return;
      const d = near - sample(map, o.w, o.h, at[0], at[1]) * o.px * at[2];
      if (d <= 0) return;
      const v = clamp(at[1], 3, o.h - 4);
      close.push([d, o.view.turn, sample(map, o.w, o.h, at[0], v + 2) - sample(map, o.w, o.h, at[0], v - 2)]);
    });
    // Between the two: one opening lies above the spot, the other below. Around a handle both lie on the same side
    for (const [a, ta, wa] of close)
      for (const [b, tb, wb] of close) {
        if (wa * wb > 0 || Math.min(Math.abs(wa), Math.abs(wb)) < 2.6) continue;
        const turn = Math.abs(ta - tb) % 360;
        if (Math.min(turn, 360 - turn) > 120) best = Math.max(best, Math.min(a, b));
      }
    return best;
  };
  // Parts that look narrow in some photo, like the handle itself: those are real
  const narrow = outlines.map((o) => {
    const R = Math.max(3, Math.min(o.box[2] - o.box[0], o.box[3] - o.box[1]) * 0.07);
    const core = reachOf(Uint8Array.from(o.edge, (v) => (v < -R ? 0 : 1)), o.w, o.h);
    return Float32Array.from(core, (v, i) => (o.on[i] && v > R * 1.3 ? 1 : 0));
  });
  const beside = (x: number, y: number, z: number): boolean => {
    let near = false;
    for (let k = 0; k < outlines.length; k++) {
      const o = outlines[k];
      project(o, cameras[k], x, y, z, at);
      if (at[0] < 1 || at[1] < 1 || at[0] > o.w - 2 || at[1] > o.h - 2) return false;
      if (sample(narrow[k], o.w, o.h, at[0], at[1]) > 0.3) return false;
      const map = holes[k];
      if (map && sample(map, o.w, o.h, at[0], at[1]) * o.px * at[2] < span * 0.07) near = true;
    }
    return near;
  };
  return { between, beside };
}

/**
 * The AI's depth is vague about thin parts: a handle or a spout may come out carved away. The outlines prove
 * such parts are there, so wherever a photo shows the item and the carved solid has nothing, give back as
 * little as it takes, where the surfaces object least.
 */
function keepOutlines(outlines: Outline[], cameras: SideCamera[], hull: Float32Array, surface: JoinedSurface, from: number[], g: number, dims: number[], span: number): void {
  const [nx, ny, nz] = dims;
  for (let pass = 0; pass < 7; pass++) {
    let broken = 0;
    let rays = 0;
    outlines.forEach((o, n) => {
      const { rot: Q, shift: S } = cameras[n];
      const eye = [0, 1, 2].map((c) => -(Q[c] * S[0] + Q[3 + c] * S[1] + Q[6 + c] * S[2]));
      const step = Math.max(2, Math.round((g / (o.px * -S[2])) * 1.5));
      const wide = Math.floor((o.box[2] - o.box[0]) / step) + 1;
      const tall = Math.floor((o.box[3] - o.box[1]) / step) + 1;
      const gone = new Float32Array(wide * tall);
      for (let y = o.box[1]; y <= o.box[3]; y += step)
        for (let x = o.box[0]; x <= o.box[2]; x += step) {
          const e = o.edge[y * o.w + x];
          // Further in, the outline's own photo has seen the item there
          if (e > -1) continue;
          const r = [rayX(o, x), rayY(o, y), -1];
          const d = [0, 1, 2].map((c) => Q[c] * r[0] + Q[3 + c] * r[1] + Q[6 + c] * r[2]);
          let least = 9;
          let at = 0;
          let solid = false;
          let holds = false;
          const hop = (g * 1.2) / Math.hypot(d[0], d[1], d[2]);
          for (let t = Math.max(0.05, -S[2] - span * 0.95); t < -S[2] + span * 0.95; t += hop) {
            const [X, Y, Z] = [eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t];
            const i = Math.round((X - from[0]) / g);
            const j = Math.round((Y - from[1]) / g);
            const k = Math.round((Z - from[2]) / g);
            if (i < 1 || j < 1 || k < 1 || i > nx - 2 || j > ny - 2 || k > nz - 2) continue;
            const deep = hull[(k * ny + j) * nx + i];
            if (deep > -0.2 * g) continue;
            solid = true;
            const s = surface.at(X, Y, Z);
            if (Number.isNaN(s) || s < -0.4 * g) {
              holds = true;
              break;
            }
            const doubt = s + 0.15 * Math.max(deep, -4 * g);
            if (doubt < least) {
              least = doubt;
              at = t;
            }
          }
          if (!solid) continue;
          rays++;
          if (holds) continue;
          gone[((y - o.box[1]) / step) * wide + (x - o.box[0]) / step] = at;
        }
      // Handles, spouts, antennas: narrower than about a seventh of the item
      const R = (Math.min(o.box[2] - o.box[0], o.box[3] - o.box[1]) * 0.07) | 0;
      const core = reachOf(Uint8Array.from(o.edge, (v) => (v < -R ? 0 : 1)), o.w, o.h);
      // A sliver along the edge is only an outline drawn a little wide; a real part is missing in one piece
      const thick = Math.max(1, Math.round((span * 0.009) / (step * o.px * -S[2])));
      for (let y = 0; y < tall; y++)
        for (let x = 0; x < wide; x++) {
          const t = gone[y * wide + x];
          if (t === 0) continue;
          let whole = false;
          for (let b = y - thick; b <= y + thick && !whole; b++)
            for (let a = x - thick; a <= x + thick && !whole; a++) {
              whole = true;
              for (let v = b - thick; v <= b + thick && whole; v++)
                for (let u = a - thick; u <= a + thick && whole; u++) whole = u >= 0 && v >= 0 && u < wide && v < tall && gone[v * wide + u] > 0;
            }
          if (!whole) continue;
          broken++;
          const r = [rayX(o, o.box[0] + x * step), rayY(o, o.box[1] + y * step), -1];
          const d = [0, 1, 2].map((c) => Q[c] * r[0] + Q[3 + c] * r[1] + Q[6 + c] * r[2]);
          const [X, Y, Z] = [eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t];
          // The body itself is there already: what it lacks by more than a little is a fault in the outline
          const narrow = core[(o.box[1] + y * step) * o.w + o.box[0] + x * step] > R * 1.6;
          if (!narrow && surface.at(X, Y, Z) > span * 0.018) continue;
          surface.lift(X, Y, Z, 1.2 * g);
        }
    });
    if (broken < rays * 0.004) break;
    surface.settle();
  }
}

interface Standpoints {
  solved: ReturnType<typeof solveSides>;
  onFloor: ReturnType<typeof settleOnFloor>;
  place: { cameras: SideCamera[]; ground: number; lens?: Lens };
  doubt: number;
}

/** Where every photo was taken from: outlines first, then the surfaces, then the floor */
function standpoints(outlines: Outline[], size?: RealSize, known?: ReturnType<typeof solveSides> | null): Standpoints {
  const n = outlines.length;
  const solved = known ?? solveSides(outlines, size);
  // How steeply the phone looked down barely changes whether the outlines fit. Try several angles, and see where
  // the surfaces seen in the photos agree best
  const angles = [solved, ...solved.other.filter((_, i) => i % 2 === 0)]
    .map((s) => fitSides(outlines, s.cameras, s.ground, { rounds: 8 }))
    .filter((s) => s !== null)
    .map((s) => {
      const { clash, gap } = colorClash(outlines, s.cameras, s.ground, size);
      const down = s.cameras.reduce((a, c) => a + Math.asin(clamp(c.rot[7], -1, 1)) / n, 0);
      // Hardly anyone photographs an item from flat along the table, or from right above
      return { ...s, doubt: Math.log(s.cost) + 0.3 * Math.log(clash + 0.005) + 3 * gap + 0.12 * ((down - 0.54) / 0.21) ** 2 };
    })
    .sort((a, b) => a.doubt - b.doubt);
  const onFloor = settleOnFloor(outlines, solved, angles.slice(0, 2));
  return { solved, onFloor, place: onFloor ?? angles[0] ?? solved, doubt: angles[0]?.doubt ?? 99 };
}

/** Adds the corner photos between the four sides, whose places are known: by outline first, then by the floor */
function slotCorners(outlines: Outline[], main: number[], found: Standpoints): Pick<Standpoints, 'onFloor' | 'place'> & { used: number[] } {
  const n = outlines.length;
  const { place, onFloor } = found;
  const turns = outlines.map((o) => ((o.view.turn % 360) + 360) % 360);
  const known = new Map(main.map((i, k) => [i, place.cameras[k]]));
  const numbers = (c: SideCamera) => [Math.asin(clamp(c.rot[7], -1, 1)), c.shift[0] / -c.shift[2], c.shift[1] / -c.shift[2], Math.log(-c.shift[2])];
  const heading = (c: SideCamera) => Math.atan2(c.rot[6], c.rot[8]);
  const cameras = outlines.map((_, i): SideCamera => {
    const own = known.get(i);
    if (own) return own;
    const gap = (j: number) => (turns[j] - turns[i] + 360) % 360;
    const after = main.reduce((a, b) => (gap(b) < gap(a) ? b : a));
    const before = main.reduce((a, b) => (360 - gap(b) < 360 - gap(a) ? b : a));
    const [A, B] = [known.get(before)!, known.get(after)!];
    const [a, b] = [numbers(A), numbers(B)];
    const [tilt, ax, ay, far] = a.map((v, c) => (v + b[c]) / 2);
    let wide = heading(B) - heading(A);
    if (wide < 0) wide += 2 * Math.PI;
    const turn = heading(A) + wide / 2;
    const [cy, sy, ct, st] = [Math.cos(turn), Math.sin(turn), Math.cos(tilt), Math.sin(tilt)];
    const d = Math.exp(far);
    return { rot: [cy, 0, -sy, -st * sy, ct, -st * cy, ct * sy, st, ct * cy], shift: [ax * d, ay * d, -d], depth: null };
  });
  const lens: Lens = { zoom: place.lens?.zoom ?? 1, shift: outlines.map((_, i) => place.lens?.shift[main.indexOf(i)] ?? [0, 0]) };
  const still = outlines.map((_, i) => known.has(i));
  let now = fitSides(outlines, cameras, place.ground, { depth: false, lens, still, rounds: 10 });
  if (!now) return { onFloor, place, used: main };
  const guess = now;
  if (onFloor) {
    const half = 1.9 * Math.max(...outlines.map((o, k) => (Math.max(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px * -cameras[k].shift[2]) / 2));
    const index = new Map(main.map((i, k) => [k, i]));
    const own = onFloor.floor.map((f) => ({ ...f, a: index.get(f.a)!, b: index.get(f.b)! }));
    const close = (a: number, b: number) => {
      const t = Math.abs(turns[a] - turns[b]);
      return !(still[a] && still[b]) && Math.min(t, 360 - t) <= 90;
    };
    let floor: FloorPair[] = [];
    for (const [level, slack] of [[0, 0.05], [1, 0.02], [2, 0.012]]) {
      floor = matchFloor(outlines, now.cameras, now.ground, [0, 0], half, level, now.lens, close);
      const next = fitSides(outlines, now.cameras, now.ground, { depth: false, lens: now.lens, still, floor, slack, rounds: 8 });
      if (!next) break;
      now = next;
    }
    // A corner photo that doesn't find its floor does more harm than good
    const { settledBy } = now;
    const used = outlines.flatMap((_, i) => (still[i] || settledBy[i] > 0.6 ? [i] : []));
    if (used.length === main.length) return { onFloor, place, used: main };
    const to = new Map(used.map((i, k) => [i, k]));
    const kept = [...own, ...floor].flatMap((f) => (to.has(f.a) && to.has(f.b) ? [{ ...f, a: to.get(f.a)!, b: to.get(f.b)! }] : []));
    const pick = <T>(from: T[]) => used.map((i) => from[i]);
    const settled = { ...now, cameras: pick(now.cameras), fits: pick(now.fits), settledBy: pick(settledBy), lens: { zoom: now.lens.zoom, shift: pick(now.lens.shift) }, floor: kept };
    return { onFloor: settled, place: settled, used };
  }
  // No floor to go by: the surfaces have to do it
  const bySurface = fitSides(outlines, guess.cameras, guess.ground, { lens: guess.lens, still, rounds: 10 }) ?? guess;
  return { onFloor: null, place: bySurface, used: outlines.map((_, i) => i) };
}

/** Ties the photos together by the pattern of whatever the item stands on. Null when that can't be recognized. */
function settleOnFloor(outlines: Outline[], solved: ReturnType<typeof solveSides>, likely: { cameras: SideCamera[]; ground: number; lens: Lens }[]): { cameras: SideCamera[]; ground: number; floor: FloorPair[]; lens: Lens } | null {
  const half = 1.9 * Math.max(...outlines.map((o, k) => (Math.max(o.box[2] - o.box[0], o.box[3] - o.box[1]) * o.px * -solved.cameras[k].shift[2]) / 2));
  const look = (from: { cameras: SideCamera[]; ground: number; lens?: Lens }, level: number) => {
    const lens = from.lens ?? plainLens(outlines.length);
    const floor = matchFloor(outlines, from.cameras, from.ground, [0, 0], half, level, lens);
    const spots = floor.reduce((a, q) => a + q.spots.length / FLOOR, 0);
    if (floor.length < 3 || spots < 24) return null;
    let next: ReturnType<typeof fitSides> = null;
    // Generous first, then strict: so the spots that agree win from the ones that merely look alike
    for (const slack of [[0.06, 0.02], [0.03, 0.012], [0.015]][level]) {
      const at = next ?? { ...from, lens };
      next = fitSides(outlines, at.cameras, at.ground, { depth: false, lens: at.lens, freeLens: level > 0, floor, slack, rounds: 10 });
      if (!next) return null;
    }
    return next && { ...next, floor, sure: next.settled * spots, spots };
  };
  // How steeply the phone looked down is the least certain: start from a few angles and see which one clicks
  const starts = [...likely, solved, ...solved.other.filter((_, i) => i % 2 === 1)];
  const clear = (s: ReturnType<typeof look>) => s !== null && s.settled > 0.68 && s.sure > 90;
  let found: NonNullable<ReturnType<typeof look>>[] = [];
  for (const start of starts) {
    const got = look(start, 0);
    if (got) found.push(got);
    if (clear(got)) break;
  }
  found.sort((a, b) => b.sure - a.sure);
  if (!clear(found[0] ?? null)) {
    found = found.slice(0, 4).map((s) => look(s, 0) ?? s);
    found.sort((a, b) => b.sure - a.sure);
  }
  let best: (typeof found)[0] | null = found[0] ?? null;
  if (!best || best.settled < 0.3 || best.sure < 20) return null;
  let level = 0;
  for (let round = 0; round < 6 && best; round++) {
    const next = look(best, Math.min(2, level));
    if (!next) break;
    best = next;
    if (best.settled > 0.55 || round === 2) level++;
    if (level > 3) break;
  }
  return best.settled > 0.72 && best.sure > 40 ? best : null;
}

/** Height of the table: the lowest spots in each photo are the item's near bottom edge */
function footOf(outlines: Outline[], cameras: SideCamera[], hull: (x: number, y: number, z: number) => number, reach: number): number {
  const found: number[] = [];
  outlines.forEach((o, n) => {
    const { rot: R, shift: S } = cameras[n];
    const eye = [0, 1, 2].map((c) => -(R[c] * S[0] + R[3 + c] * S[1] + R[6 + c] * S[2]));
    const here: number[] = [];
    const y = o.box[3] - 1.5;
    for (let x = o.box[0]; x <= o.box[2]; x += 2) {
      if (!o.on[Math.floor(y) * o.w + x]) continue;
      const r = [rayX(o, x), rayY(o, y), -1];
      const d = [0, 1, 2].map((c) => R[c] * r[0] + R[3 + c] * r[1] + R[6 + c] * r[2]);
      for (let k = 0; k <= 240; k++) {
        const t = Math.max(0.05, -S[2] - reach) + (2 * reach * k) / 240;
        if (hull(eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t) < reach * 0.002) {
          here.push(eye[1] + d[1] * t);
          break;
        }
      }
    }
    if (here.length > 0) found.push(here.sort((a, b) => a - b)[here.length >> 1]);
  });
  // One photo whose outline caught some shadow must not pull the foot down for all
  found.sort((a, b) => a - b);
  return found.length > 3 ? (found[1] + found[2]) / 2 : found.length > 2 ? found[1] : (found[0] ?? -9);
}

/**
 * The sheet that leaves only `share` of the values below it: a + b x + c y + d x² + e y². It may bend to undo
 * the AI's habit of dishing flat faces in (d, e below 0), but never to flatten something really round.
 */
function lowSheet(v: [number, number, number][], share: number): number[] {
  const sorted = v.map((q) => q[0]).sort((p, q) => p - q);
  const scale = Math.max(1e-6, sorted[Math.floor(v.length * 0.8)] - sorted[Math.floor(v.length * 0.2)]) * 0.02;
  let use = [0, 1, 2, 3, 4];
  let c = [sorted[Math.floor(v.length * share)], 0, 0, 0, 0];
  for (let round = 0; round < 3; round++) {
    for (let it = 0; it < 40; it++) {
      const n = use.length;
      const m = new Float64Array(n * n);
      const r = new Float64Array(n);
      for (const [g, x, y] of v) {
        const f = [1, x, y, x * x, y * y];
        let e = g;
        for (const k of use) e -= c[k] * f[k];
        const w = (e > 0 ? share : 1 - share) / Math.max(scale, Math.abs(e));
        for (let i = 0; i < n; i++) {
          r[i] += w * f[use[i]] * g;
          for (let j = 0; j < n; j++) m[i * n + j] += w * f[use[i]] * f[use[j]];
        }
      }
      const x = solveLinear(m, r, n, 1e-7);
      c = [0, 0, 0, 0, 0];
      use.forEach((k, i) => (c[k] = x[i]));
    }
    const keep = use.filter((k) => k < 3 || c[k] < 0);
    if (keep.length === use.length) break;
    use = keep;
    for (const k of [3, 4]) if (!use.includes(k)) c[k] = 0;
  }
  return c;
}

/** For every pixel inside the outline: how far it is from the side edges of its row, and half that row's width */
function sideways(o: Outline): { gap: Float32Array; half: Float32Array } {
  const { w, h, edge } = o;
  let gap = new Float32Array(w * h);
  let half = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 1; x < w; x++) {
      if (edge[y * w + x] >= 0 || edge[y * w + x - 1] < 0) continue;
      let end = x;
      while (end < w - 1 && edge[y * w + end + 1] < 0) end++;
      const a = x - 1 + edge[y * w + x - 1] / (edge[y * w + x - 1] - edge[y * w + x]);
      const last = end + 1 < w ? edge[y * w + end + 1] : 1;
      const b = end + edge[y * w + end] / (edge[y * w + end] - last);
      for (let q = x; q <= end; q++) {
        gap[y * w + q] = Math.min(q - a, b - q);
        half[y * w + q] = (b - a) / 2;
      }
      x = end;
    }
  // Heights change smoothly: even out rows, but only among spots inside the outline
  for (let pass = 0; pass < 10; pass++) {
    const g2 = gap.slice();
    const h2 = half.slice();
    for (let y = 1; y < h - 1; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (half[i] === 0) continue;
        const up = half[i - w] > 0 && Math.abs(half[i - w] - half[i]) < half[i] * 0.3 ? i - w : i;
        const down = half[i + w] > 0 && Math.abs(half[i + w] - half[i]) < half[i] * 0.3 ? i + w : i;
        g2[i] = (gap[up] + 2 * gap[i] + gap[down]) / 4;
        h2[i] = (half[up] + 2 * half[i] + half[down]) / 4;
      }
    gap = g2;
    half = h2;
  }
  return { gap, half };
}

/**
 * Four outlines a quarter turn apart leave every upright corner square. This rounds them, and returns the
 * distance outside the rounded corner. Round things are as wide from the side as from the front, so a part
 * like that becomes truly round; one that is much wider than deep is a box and only gets soft corners.
 */
function cornerRounder(outlines: Outline[], cameras: SideCamera[]): (x: number, y: number, z: number) => number {
  const n = outlines.length;
  const side = outlines.map(sideways);
  const at = new Float64Array(3);
  const a = new Float64Array(n);
  const half = new Float64Array(n);
  return (x, y, z) => {
    for (let k = 0; k < n; k++) {
      const o = outlines[k];
      project(o, cameras[k], x, y, z, at);
      const u = clamp(Math.round(at[0]), 0, o.w - 1);
      const v = clamp(at[1], 0, o.h - 1.001);
      const i = (v | 0) * o.w;
      const f = v - (v | 0);
      const near = side[k].half[i + u] > 0;
      const far = side[k].half[i + o.w + u] > 0;
      const m = !near ? 1 : !far ? 0 : f;
      const unit = o.px * at[2];
      const slide = at[0] - u;
      half[k] = (side[k].half[i + u] * (1 - m) + side[k].half[i + o.w + u] * m) * unit;
      const here = side[k].gap[i + u] * (1 - m) + side[k].gap[i + o.w + u] * m;
      const u2 = clamp(u + (slide < 0 ? -1 : 1), 0, o.w - 1);
      const next = side[k].half[i + u2] > 0 && side[k].half[i + o.w + u2] > 0 ? side[k].gap[i + u2] * (1 - m) + side[k].gap[i + o.w + u2] * m : here;
      a[k] = (here + (next - here) * Math.abs(slide)) * unit;
    }
    let most = -9;
    for (let k = 0; k < n; k++)
      for (let j = k + 1; j < n; j++) {
        const turn = Math.abs(outlines[k].view.turn - outlines[j].view.turn) % 180;
        if (Math.abs(turn - 90) > 30 || half[k] <= 0 || half[j] <= 0) continue;
        const alike = clamp((Math.min(half[k], half[j]) / Math.max(half[k], half[j]) - 0.62) / 0.2, 0, 1);
        const r = (0.5 + 0.5 * alike * alike * (3 - 2 * alike)) * Math.min(half[k], half[j]);
        const p = r - a[k];
        const q = r - a[j];
        if (p <= 0 || q <= 0) continue;
        most = Math.max(most, Math.hypot(p, q) - r);
      }
    return most;
  };
}

/** The narrower width of the item a little below its very top */
function topWidth(field: Float32Array, from: number[], g: number, dims: number[], top: number): number {
  const [nx, ny, nz] = dims;
  const widths: number[] = [];
  for (const down of [0.06, 0.1, 0.14]) {
    const j = clamp(Math.round((top - down * ny * g - from[1]) / g), 0, ny - 1);
    let [x0, x1, z0, z1] = [nx, -1, nz, -1];
    for (let k = 0; k < nz; k++)
      for (let i = 0; i < nx; i++)
        if (field[(k * ny + j) * nx + i] < 0) {
          x0 = Math.min(x0, i);
          x1 = Math.max(x1, i);
          z0 = Math.min(z0, k);
          z1 = Math.max(z1, k);
        }
    widths.push(Math.max(0, Math.min(x1 - x0, z1 - z0)) * g);
  }
  return Math.min(...widths);
}

/** Hollows and curves for things lying flat. Each photo's depth may cut into the solid from its own side. */
function hollows(
  outlines: Outline[],
  cameras: SideCamera[],
  hull: (x: number, y: number, z: number) => number,
  field: Float32Array,
  from: number[],
  g: number,
  dims: number[],
  span: number
): (x: number, y: number, z: number) => number {
  const { cut, ease, settle } = sculpt(outlines, cameras, field, from, g, dims, span);
  // The outlines always win: wherever the carving would make the item narrower than a photo shows it, take it back
  for (let pass = 0; pass < 5; pass++) {
    let broken = 0;
    let rays = 0;
    outlines.forEach((o, k) => {
      const { rot: R, shift: S } = cameras[k];
      const eye = [0, 1, 2].map((c) => -(R[c] * S[0] + R[3 + c] * S[1] + R[6 + c] * S[2]));
      for (let y = 1; y < o.h - 1; y += 2)
        for (let x = 1; x < o.w - 1; x += 2) {
          const e = o.edge[y * o.w + x];
          if (e > -1.2 || e < -4) continue;
          const r = [rayX(o, x), rayY(o, y), -1];
          const d = [0, 1, 2].map((c) => R[c] * r[0] + R[3 + c] * r[1] + R[6 + c] * r[2]);
          // Of all the spots along the ray that could carry the outline, prefer the middle of the item: it is
          // where neighbours along the outline agree, so the repair stays smooth
          let least = 9;
          let pick = 9;
          let solid = false;
          let at = 0;
          const centre = -S[2];
          for (let t = Math.max(0.05, -S[2] - span * 0.95), q = 0; q <= 150; q++, t += (span * 1.9) / 150) {
            const [X, Y, Z] = [eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t];
            if (hull(X, Y, Z) > 0) continue;
            solid = true;
            const c = cut(X, Y, Z);
            least = Math.min(least, c);
            const worth = Math.max(c, -g) + 0.35 * Math.abs(t - centre);
            if (worth < pick) {
              pick = worth;
              at = t;
            }
            if (least < -0.5 * g) break;
          }
          if (!solid) continue;
          rays++;
          if (least > -0.5 * g) {
            broken++;
            ease(eye[0] + d[0] * at, eye[1] + d[1] * at, eye[2] + d[2] * at, g);
          }
        }
    });
    settle();
    if (broken < rays * 0.01) break;
  }
  return cut;
}

/** Turns every photo's depth into a limit: how far in from that side the surface really starts. */
function sculpt(
  outlines: Outline[],
  cameras: SideCamera[],
  field: Float32Array,
  from: number[],
  g: number,
  dims: number[],
  span: number
): { cut: (x: number, y: number, z: number) => number; ease: (x: number, y: number, z: number, by: number) => void; settle: () => void } {
  const [nx, ny, nz] = dims;
  const inside = (x: number, y: number, z: number): number => {
    const a = (x - from[0]) / g;
    const b = (y - from[1]) / g;
    const c = (z - from[2]) / g;
    if (a < 0 || b < 0 || c < 0 || a >= nx - 1 || b >= ny - 1 || c >= nz - 1) return 9;
    const i = a | 0, j = b | 0, k = c | 0;
    const fx = a - i, fy = b - j, fz = c - k;
    const q = (k * ny + j) * nx + i;
    const s = nx * ny;
    const e = (o: number) => (field[o] * (1 - fx) + field[o + 1] * fx) * (1 - fy) + (field[o + nx] * (1 - fx) + field[o + nx + 1] * fx) * fy;
    return e(q) * (1 - fz) + e(q + s) * fz;
  };
  const STEP = 2;
  const walls = outlines.map((o, n) => {
    const cam = cameras[n];
    if (!cam.depth) return null;
    const w = Math.ceil(o.w / STEP);
    const h = Math.ceil(o.h / STEP);
    const enter = new Float32Array(w * h);
    const leave = new Float32Array(w * h);
    const seen = new Float32Array(w * h);
    const { rot: R, shift: S } = cam;
    const eye = [0, 1, 2].map((c) => -(R[c] * S[0] + R[3 + c] * S[1] + R[6 + c] * S[2]));
    const gaps: [number, number, number][] = [];
    const steps = 110;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const px = Math.min(o.w - 1, x * STEP);
        const py = Math.min(o.h - 1, y * STEP);
        const i = y * w + x;
        if (o.edge[py * o.w + px] > -1) continue;
        const r = [rayX(o, px), rayY(o, py), -1];
        const d = [0, 1, 2].map((c) => R[c] * r[0] + R[3 + c] * r[1] + R[6 + c] * r[2]);
        const a = Math.max(0.05, -S[2] - span * 0.95);
        const len = span * 1.9;
        let first = 0;
        let last = 0;
        let before = 9;
        for (let k = 0; k <= steps; k++) {
          const t = a + (len * k) / steps;
          const f = inside(eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t);
          if (f < 0) {
            if (first === 0) first = k > 0 && before < 8 ? t - ((len / steps) * -f) / (before - f) : t;
            last = t;
          } else if (first > 0) break;
          before = f;
        }
        if (first === 0) continue;
        const z = cam.depth!.gain / Math.max(1e-9, o.view.nearness[py * o.w + px] - cam.depth!.zero);
        enter[i] = first;
        leave[i] = last;
        seen[i] = z;
        if (o.edge[py * o.w + px] < -4) gaps.push([1 / first - 1 / z, px / o.w - 0.5, py / o.h - 0.5]);
      }
    if (gaps.length < 50) return null;
    // The solid can only be too big, never too small, and touches the real surface somewhere: line the two up there
    // The AI's depth also tends to lean, so line up a tilted sheet, not just one number
    const touch = lowSheet(gaps, 0.15);
    // Better still, height by height: the side photos show exactly how far the item reaches toward this lens
    // at every height, so in every row of the picture something touches the solid's front
    const rows: number[][] = Array.from({ length: h }, () => []);
    for (const [gap, x, y] of gaps) rows[Math.round(((y + 0.5) * o.h) / STEP)]?.push(gap - touch[1] * x - touch[3] * x * x);
    const reachRows = Math.max(1, Math.round(((o.box[3] - o.box[1]) / STEP) * 0.012));
    let level = new Float32Array(h);
    let known = -1;
    for (let y = 0; y < h; y++) {
      const near: number[] = [];
      for (let k = -reachRows; k <= reachRows; k++) near.push(...(rows[y + k] ?? []));
      if (near.length < 6) {
        level[y] = known >= 0 ? level[known] : NaN;
        continue;
      }
      level[y] = near.sort((p, q) => p - q)[Math.floor(near.length * 0.12)];
      known = y;
    }
    for (let y = h - 2; y >= 0; y--) if (Number.isNaN(level[y])) level[y] = level[y + 1];
    for (let pass = 0; pass < 6; pass++) level = level.map((v, y) => (level[Math.max(0, y - 1)] + 2 * v + level[Math.min(h - 1, y + 1)]) / 4);
    // Right at the outline the AI's depth blends into the background: carry on what it says a little further in
    {
      let ring: number[] = [];
      const sure = new Uint8Array(w * h);
      for (let i = 0; i < seen.length; i++) {
        const e = o.edge[Math.min(o.h - 1, ((i / w) | 0) * STEP) * o.w + Math.min(o.w - 1, (i % w) * STEP)];
        if (enter[i] > 0 && e < -4.5) {
          sure[i] = 1;
          ring.push(i);
        }
      }
      while (ring.length > 0) {
        const next: number[] = [];
        for (const i of ring)
          for (const j of [i - 1, i + 1, i - w, i + w])
            if (enter[j] > 0 && !sure[j]) {
              sure[j] = 1;
              seen[j] = seen[i];
              // A ray that only grazes the solid says nothing about how thick it is there
              leave[j] = enter[j] + (leave[i] - enter[i]);
              next.push(j);
            }
        ring = next;
      }
    }
    const wall = new Float32Array(w * h);
    for (let i = 0; i < wall.length; i++) {
      if (enter[i] === 0) continue;
      const x = ((i % w) * STEP) / o.w - 0.5;
      const real = 1 / Math.max(1e-6, 1 / seen[i] + level[(i / w) | 0] + touch[1] * x + touch[3] * x * x);
      const thick = leave[i] - enter[i];
      const deep = clamp(real - enter[i] - span * 0.008, 0, Math.min(thick * 0.33, span * 0.2));
      // Shallow dips are mostly noise, deep hollows are real
      wall[i] = (deep * deep) / (deep + span * 0.025);
    }
    // Carry it a little past the outline, so the corners right on it are worked too
    let ring: number[] = [];
    for (let i = 0; i < enter.length; i++) if (enter[i] > 0) ring.push(i);
    for (let pass = 0; pass < 5; pass++) {
      const next: number[] = [];
      for (const i of ring)
        for (const j of [i - 1, i + 1, i - w, i + w])
          if (j >= 0 && j < enter.length && enter[j] === 0) {
            enter[j] = enter[i];
            wall[j] = wall[i];
            next.push(j);
          }
      ring = next;
    }
    return { w, h, enter, wall: blur(wall, w, h, 4) };
  });
  const at = new Float64Array(3);
  const cut = (x: number, y: number, z: number): number => {
    let most = -9;
    for (let n = 0; n < outlines.length; n++) most = Math.max(most, cutBy(n, x, y, z));
    return most;
  };
  const cutBy = (n: number, x: number, y: number, z: number): number => {
    const wall = walls[n];
    if (!wall) return -9;
    project(outlines[n], cameras[n], x, y, z, at);
    const u = at[0] / STEP;
    const v = at[1] / STEP;
    if (u < 0 || v < 0 || u > wall.w - 1 || v > wall.h - 1) return -9;
    const i = Math.round(v) * wall.w + Math.round(u);
    if (wall.enter[i] === 0) return -9;
    const deep = sample(wall.wall, wall.w, wall.h, u, v);
    return deep <= 0 ? -9 : (wall.enter[i] + deep - at[2]) * 0.8;
  };
  // Takes back part of the cut around a spot, smoothly
  const back = walls.map((wall) => (wall ? new Float32Array(wall.w * wall.h) : null));
  const ease = (x: number, y: number, z: number, by: number): void => {
    for (let n = 0; n < outlines.length; n++) {
      const wall = walls[n];
      const give = back[n];
      if (!wall || !give) continue;
      const over = cutBy(n, x, y, z) + by;
      if (over <= 0) continue;
      const need = over / 0.8;
      const [cu, cv] = [Math.round(at[0] / STEP), Math.round(at[1] / STEP)];
      const spread = Math.max(3, (outlines[n].box[3] - outlines[n].box[1]) / STEP / 9);
      const R = Math.ceil(spread * 2.2);
      for (let b = Math.max(0, cv - R); b <= Math.min(wall.h - 1, cv + R); b++)
        for (let a = Math.max(0, cu - R); a <= Math.min(wall.w - 1, cu + R); a++) {
          const k = need * Math.exp(-((a - cu) ** 2 + (b - cv) ** 2) / (2 * spread * spread));
          if (k > give[b * wall.w + a]) give[b * wall.w + a] = k;
        }
    }
  };
  const settle = (): void => {
    walls.forEach((wall, n) => {
      const give = back[n];
      if (!wall || !give) return;
      const even = blur(give, wall.w, wall.h, 6);
      for (let i = 0; i < give.length; i++) wall.wall[i] = Math.max(0, wall.wall[i] - even[i]);
      give.fill(0);
    });
  };
  return { cut, ease, settle };
}

/** Picks the best photo for every spot, evens out the light between photos, and presses in the grooves. */
function paint(
  outlines: Outline[],
  cameras: SideCamera[],
  own: Float64Array,
  tri: Uint32Array,
  nv: number,
  span: number,
  ground: number,
  linearColors: boolean
): CombinedBuiltGeometryData {
  const n = outlines.length;
  const nt = tri.length / 3;
  const nor = new Float32Array(nv * 3);
  for (let t = 0; t < tri.length; t += 3) {
    const [a, b, c] = [tri[t] * 3, tri[t + 1] * 3, tri[t + 2] * 3];
    const ux = own[b] - own[a], uy = own[b + 1] - own[a + 1], uz = own[b + 2] - own[a + 2];
    const vx = own[c] - own[a], vy = own[c + 1] - own[a + 1], vz = own[c + 2] - own[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const e of [a, b, c]) {
      nor[e] += x;
      nor[e + 1] += y;
      nor[e + 2] += z;
    }
  }
  for (let i = 0; i < nor.length; i += 3) {
    const l = Math.hypot(nor[i], nor[i + 1], nor[i + 2]) || 1;
    for (let c = 0; c < 3; c++) nor[i + c] /= l;
  }

  // Things that stand up carry labels; small things lying down carry engravings
  let top = -Infinity;
  for (let i = 1; i < own.length; i += 3) top = Math.max(top, own[i]);
  const labelled = top - ground > span * 0.45;

  const { label, spots, score, light, share, color } = paintFromSides(outlines, cameras, own, nor, tri, nv, span);

  // --- Points, one copy per photo that uses them
  const ids = outlines.map(() => new Int32Array(nv).fill(-1));
  const vert: number[] = [];
  const of: number[] = [];
  const indices = new Uint32Array(tri.length);
  const viewGroups: CombinedViewGroup[] = [];
  let w = 0;
  for (let k = 0; k < n; k++) {
    const start = w;
    for (let t = 0; t < nt; t++) {
      if (label[t] !== k) continue;
      for (let e = 0; e < 3; e++) {
        const v = tri[t * 3 + e];
        if (ids[k][v] < 0) {
          ids[k][v] = vert.length;
          vert.push(v);
          of.push(k);
        }
        indices[w++] = ids[k][v];
      }
    }
    if (w > start) viewGroups.push({ frameIndex: k, start, count: w - start });
  }
  const count = vert.length;
  const WORK = 3 / span;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const uvs = new Float32Array(count * 2);
  const tint = new Float32Array(count * 4);
  const relief = new Float32Array(count);

  const grooves = outlines.map((o) => (o.view.detail ? carvings(o.view.detail, labelled) : null));
  for (let i = 0; i < count; i++) {
    const v = vert[i];
    const k = of[i];
    const o = outlines[k];
    for (let c = 0; c < 3; c++) {
      positions[i * 3 + c] = own[v * 3 + c] * WORK;
      normals[i * 3 + c] = nor[v * 3 + c];
    }
    const x = clamp(spots[k][v * 3], 0, o.w - 1);
    const y = clamp(spots[k][v * 3 + 1], 0, o.h - 1);
    uvs[i * 2] = x / (o.w - 1);
    uvs[i * 2 + 1] = 1 - y / (o.h - 1);
    for (let c = 0; c < 3; c++) tint[i * 4 + c] = light[k][v * 3 + c];
    tint[i * 4 + 3] = share[k][v];
    const cut = grooves[k];
    const d = o.view.detail;
    if (cut && d && score[k][v] > 0) {
      const deep = sample(cut, d.width, d.height, (x / (o.w - 1)) * (d.width - 1), (y / (o.h - 1)) * (d.height - 1));
      const inside = clamp((-sample(o.edge, o.w, o.h, x, y) - 5) / 6, 0, 1);
      relief[i] = deep * (labelled ? 0.35 : 1) * Math.max(o.w, o.h) * o.px * spots[k][v * 3 + 2] * WORK * inside * clamp((score[k][v] - 0.25) / 0.2, 0, 1);
    }
  }
  const weld = Uint32Array.from(vert);
  const least = new Float32Array(nv).fill(Infinity);
  for (let i = 0; i < count; i++) least[weld[i]] = Math.min(least[weld[i]], relief[i]);
  for (let i = 0; i < count; i++) relief[i] = least[weld[i]];

  const colors = new Float32Array(count * 3);
  const depthColors = new Float32Array(count * 3);
  let zLo = Infinity;
  let zHi = -Infinity;
  for (let i = 0; i < count; i++) {
    zLo = Math.min(zLo, positions[i * 3 + 2]);
    zHi = Math.max(zHi, positions[i * 3 + 2]);
  }
  const back = (v: number) => (linearColors ? v : v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < 3; c++) colors[i * 3 + c] = back(clamp(color[vert[i] * 3 + c], 0, 1));
    sampleDepthColormap(clamp((positions[i * 3 + 2] - zLo) / Math.max(1e-6, zHi - zLo), 0, 1), depthColors, i * 3);
  }
  return {
    width: count,
    height: 1,
    positions,
    normals,
    uvs,
    colors,
    depthColors,
    indices,
    pointCount: count,
    triangleCount: nt,
    diffusedDepth: new Float32Array(0),
    viewGroups,
    textureTint: tint,
    item: 'isolated',
    relief,
    weld,
    up: [0, 1, 0],
    aroundDeg: Math.round((360 * n) / 4),
  };
}

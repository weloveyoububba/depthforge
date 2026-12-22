import * as THREE from 'three';
import { checkPair, mapPairs, type HandPair } from './handTrack';
import { tell } from './log';
import { lookForMarks, matchPictureMarks } from './pictureMarks';
import type { TrackedScan } from './scanTrack';

/** Details per picture. Fewer are quicker, but then the end of the walk is not recognised as its beginning */
const DETAILS = 450;

/**
 * The walk round something big, like a car, worked out once more from details that are recognised by their looks.
 *
 * Following small patches from picture to picture is quick, but every step round a car is long, so a patch is soon out of
 * reach and the walk drifts: the end lies beside the beginning and one side of the car comes out broken. A detail is
 * recognised from much farther away, also between the last pictures and the first. Null when that finds too little, or
 * something quite different from the walk known so far.
 */
export async function walkFromDetails(
  track: TrackedScan,
  grays: Uint8Array[],
  nears: Map<number, Float32Array>,
  w: number,
  h: number,
  fit: (d: number[], g: number[]) => [number, number] | null,
  onStage: (text: string) => Promise<boolean>
): Promise<TrackedScan | null> {
  const n = grays.length;
  const say = (share: number) => onStage(`Checking your walk, ${Math.round(share * 100)} %`);
  const marks = [];
  for (let i = 0; i < n; i++) {
    if (i % 8 === 0 && !(await say((0.4 * i) / n))) return null;
    marks.push(lookForMarks(grays[i], w, h, null)(() => true, DETAILS));
  }
  // --- neighbours, now and then one further off, and everything between the end of the walk and its beginning
  const look = track.quaternion.map((q) => new THREE.Vector3(0, 0, -1).applyQuaternion(q));
  const plan: [number, number][] = [];
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
    const near = b - a <= 3;
    const known = track.placed[a] && track.placed[b];
    if (near || (known && look[a].angleTo(look[b]) < (b - a > n / 2 ? 0.8 : (b - a) % 4 === 0 ? 0.5 : 0))) plan.push([a, b]);
  }
  const long = Math.max(w, h);
  const f = long / 2 / Math.tan((track.fovLongDeg * Math.PI) / 360);
  const cx = w / 2 - 0.5;
  const cy = h / 2 - 0.5;
  const pairs: HandPair[] = [];
  let closing = 0;
  for (const [i, [a, b]] of plan.entries()) {
    if (i % 25 === 0 && !(await say(0.4 + (0.5 * i) / plan.length))) return null;
    const r = checkPair(marks[a], marks[b], matchPictureMarks(marks[a], marks[b]), f, cx, cy, b - a > 12 ? 16 : 15);
    if (!r) continue;
    pairs.push({ a, b, ...r });
    if (b - a > n / 2) closing++;
  }
  const got = await mapPairs(marks, pairs, f, cx, cy, () => say(0.92));
  const count = got ? got.placed.filter(Boolean).length : 0;
  tell(`walk from details: ${pairs.length} pairs, ${closing} from end to beginning, ${count} of ${n} placed`);
  if (!got || count < 0.95 * track.placed.filter(Boolean).length) return null;

  // --- back into the world the scan had so far. Cameras here look along +z with y down
  const turns: THREE.Quaternion[] = [];
  const places: THREE.Vector3[] = [];
  for (let c = 0; c < n; c++) {
    const r = (a: number, b: number) => got.R[c * 9 + a * 3 + b];
    const t = [0, 1, 2].map((k) => got.t[c * 3 + k]);
    turns.push(new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(r(0, 0), -r(1, 0), -r(2, 0), 0, r(0, 1), -r(1, 1), -r(2, 1), 0, r(0, 2), -r(1, 2), -r(2, 2), 0, 0, 0, 0, 1)));
    places.push(new THREE.Vector3(...[0, 1, 2].map((k) => -(r(0, k) * t[0] + r(1, k) * t[1] + r(2, k) * t[2]))));
  }
  const both = turns.flatMap((_, i) => (got.placed[i] && track.placed[i] ? [i] : []));
  // The turn between the two worlds that most pictures agree on
  const ways = both.map((i) => track.quaternion[i].clone().multiply(turns[i].clone().invert()));
  const off = (q: THREE.Quaternion) => ways.map((v) => v.angleTo(q)).sort((a, b) => a - b);
  const middle = (a: number[]) => a[a.length >> 1];
  const over = ways.reduce((a, b) => (middle(off(b)) < middle(off(a)) ? b : a));
  if (middle(off(over)) > 0.1) return null;
  const mean = (l: THREE.Vector3[]) => l.reduce((s, v) => s.add(v), new THREE.Vector3()).divideScalar(l.length);
  const here = both.map((i) => places[i].clone().applyQuaternion(over));
  const there = both.map((i) => track.position[i]);
  const [m0, m1] = [mean(here), mean(there)];
  const size = Math.sqrt(there.reduce((s, v) => s + v.distanceToSquared(m1), 0) / here.reduce((s, v) => s + v.distanceToSquared(m0), 0));
  const placed = got.placed.slice();
  const seen = got.seen.map((s, c) => {
    const o: number[] = [];
    if (placed[c]) for (let q = 0; q < s.length; q += 4) o.push(s[q], s[q + 1], s[q + 2] / size);
    return Float32Array.from(o);
  });
  return {
    ...track,
    placed,
    position: places.map((p, i) => (placed[i] ? p.applyQuaternion(over).sub(m0).multiplyScalar(size).add(m1) : track.position[i])),
    quaternion: turns.map((q, i) => (placed[i] ? q.premultiply(over).normalize() : track.quaternion[i])),
    fovLongDeg: (2 * Math.atan((long - 1) / 2 / got.f) * 180) / Math.PI,
    medianPx: got.medianPx,
    points: got.points.length / 3,
    // Where a picture's AI depth sits in the scene, from the details it shows
    scale: track.scale.map((old, c) => {
      const near = nears.get(c);
      if (!near || !placed[c]) return old;
      const d: number[] = [];
      const g: number[] = [];
      for (let q = 0; q < seen[c].length; q += 3) {
        d.push(near[Math.round(seen[c][q + 1]) * w + Math.round(seen[c][q])]);
        g.push(seen[c][q + 2]);
      }
      return fit(d, g) ?? old;
    }),
    seen,
  };
}

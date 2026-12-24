/**
 * Watches the camera while an item is turned in front of it, and says what would help most right now.
 *
 * Everything is worked out from two small brightness pictures: the whole view, shrunk, for what moves and how
 * fast, and a piece around the item at half size, for how crisp it is. That takes a few milliseconds, so it
 * never holds up the recording. The phone is about still here, so whatever moves is the item and the hand.
 */

/** A brightness picture */
export interface Grey {
  data: Uint8Array;
  width: number;
  height: number;
}

/** Long side of the small picture of the whole view, and of the squares its movement is measured in */
export const VIEW_LONG = 96;
const CELL = 6;

export interface Look {
  /** Brightness around the item, 0 to 255 */
  light: number;
  /** Fine detail around the item. Higher is crisper; only comparable within one recording */
  sharp: number;
  /** How smeared the item looks, whatever is printed on it: about 0.35 crisp, 0.6 clearly blurred */
  smear: number;
  /** Speed of the item over the picture, in picture widths per second */
  speed: number;
  /** How the whole view shifts, the phone's own movement, in picture widths per second */
  drift: number;
  /** Share of the picture that moves: item, hand and arm */
  share: number;
  /** Which edges the moving part runs into */
  edges: { top: boolean; bottom: boolean; left: boolean; right: boolean };
}

const middle = (v: number[]): number => (v.length ? v.sort((a, b) => a - b)[v.length >> 1] : 0);

/**
 * How far each square of the picture moved since the one before, found from its brightness slopes (Lucas-Kanade).
 * Squares without enough detail to tell give NaN.
 */
function shifts(was: Grey, now: Grey, cols: number, rows: number): { u: Float32Array; v: Float32Array } {
  const { width: w, height: h, data: b } = now;
  const a = was.data;
  const u = new Float32Array(cols * rows).fill(NaN);
  const v = new Float32Array(cols * rows).fill(NaN);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const x0 = Math.max(1, c * CELL - 1);
      const x1 = Math.min(w - 1, (c + 1) * CELL + 1);
      const y0 = Math.max(1, r * CELL - 1);
      const y1 = Math.min(h - 1, (r + 1) * CELL + 1);
      let du = 0;
      let dv = 0;
      let known = false;
      for (let pass = 0; pass < 4; pass++) {
        let n = 0, sx = 0, sy = 0, st = 0, xx = 0, xy = 0, yy = 0, xt = 0, yt = 0;
        for (let y = y0; y < y1; y++)
          for (let x = x0; x < x1; x++) {
            const fx = Math.max(0, Math.min(w - 1.01, x - du));
            const fy = Math.max(0, Math.min(h - 1.01, y - dv));
            const i = (fy | 0) * w + (fx | 0);
            const p = fx - (fx | 0);
            const q = fy - (fy | 0);
            const old = (a[i] * (1 - p) + a[i + 1] * p) * (1 - q) + (a[i + w] * (1 - p) + a[i + w + 1] * p) * q;
            const j = y * w + x;
            const gx = (b[j + 1] - b[j - 1]) / 2;
            const gy = (b[j + w] - b[j - w]) / 2;
            const t = b[j] - old;
            n++;
            sx += gx;
            sy += gy;
            st += t;
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
            xt += gx * t;
            yt += gy * t;
          }
        // Taking the means out makes a change of exposure count for nothing
        xx -= (sx * sx) / n;
        xy -= (sx * sy) / n;
        yy -= (sy * sy) / n;
        xt -= (sx * st) / n;
        yt -= (sy * st) / n;
        const det = xx * yy - xy * xy;
        known = (xx + yy) / 2 - Math.sqrt(Math.max(0, ((xx + yy) / 2) ** 2 - det)) > n * 0.6;
        if (!known) break;
        du -= (yy * xt - xy * yt) / det;
        dv -= (xx * yt - xy * xt) / det;
        if (Math.hypot(du, dv) > CELL) {
          known = false;
          break;
        }
      }
      if (known) {
        u[r * cols + c] = du;
        v[r * cols + c] = dv;
      }
    }
  return { u, v };
}

/** Fine detail, and how much of it a further blur would take away: little when the picture is blurred already */
function crispness(g: Grey, use: (x: number, y: number) => boolean): { sharp: number; smear: number } {
  const { data, width: w, height: h } = g;
  const REACH = 4;
  let sum = 0;
  let n = 0;
  // Movement smears along one direction only, so both are measured and the worse one counts
  const was = [0, 0];
  const lost = [0, 0];
  for (let y = REACH + 1; y < h - REACH - 1; y += 2)
    for (let x = REACH + 1; x < w - REACH - 1; x += 2) {
      if (!use(x, y)) continue;
      const i = y * w + x;
      sum += (4 * data[i] - data[i - 1] - data[i + 1] - data[i - w] - data[i + w]) ** 2;
      n++;
      for (let d = 0; d < 2; d++) {
        const step = d ? w : 1;
        const change = Math.abs(data[i + step] - data[i]);
        const after = Math.abs(data[i + step * (REACH + 1)] - data[i - step * REACH]) / (2 * REACH + 1);
        was[d] += change;
        lost[d] += Math.max(0, change - after);
      }
    }
  if (n < 200) return { sharp: 0, smear: 0 };
  return { sharp: Math.sqrt(sum / n), smear: Math.max(...was.map((w0, d) => (w0 > n * 0.5 ? 1 - lost[d] / w0 : 0))) };
}

export class HandWatch {
  private before: { view: Grey; at: number } | null = null;
  /** How recently each square moved, 1 = just now */
  private moving = new Float32Array(0);
  private cols = 0;
  private rows = 0;
  /** Where the item is, from 0 to 1 across the picture: the tap at first, then wherever the movement is */
  spot = { x: 0.5, y: 0.5 };

  start(tap: { x: number; y: number } | null): void {
    this.before = null;
    this.moving = new Float32Array(0);
    this.spot = tap ? { ...tap } : { x: 0.5, y: 0.5 };
  }

  /**
   * view: the whole picture, long side VIEW_LONG. piece: a cut-out at half size whose middle was at `at`,
   * from 0 to 1 across the picture, and which is `wide` and `high` of it across.
   */
  look(view: Grey, piece: Grey, at: { x: number; y: number }, wide: number, high: number, time: number): Look {
    const { width: w, height: h } = view;
    const cols = Math.floor(w / CELL);
    const rows = Math.floor(h / CELL);
    if (this.moving.length !== cols * rows) {
      this.moving = new Float32Array(cols * rows);
      this.cols = cols;
      this.rows = rows;
      this.before = null;
    }
    let speed = 0;
    let drift = 0;
    const was = this.before;
    this.before = { view, at: time };
    if (was && was.view.width === w && was.view.height === h && time > was.at) {
      const { u, v } = shifts(was.view, view, cols, rows);
      const perSecond = 1 / (time - was.at) / w;
      // The rim of the picture is mostly background: what most of it does is the phone's doing
      const rim: number[] = [];
      for (let i = 0; i < u.length; i++) {
        const c = i % cols;
        const r = (i / cols) | 0;
        if ((c === 0 || c === cols - 1 || r < 2) && u[i] === u[i]) rim.push(i);
      }
      const bu = middle(rim.map((i) => u[i]));
      const bv = middle(rim.map((i) => v[i]));
      drift = Math.hypot(bu, bv) * perSecond;
      // A plain part shows no direction, but its edges and shading still change against the background's shift
      const change = new Float32Array(cols * rows);
      const old = was.view.data;
      for (let r = 0; r < rows; r++)
        for (let c = 0; c < cols; c++) {
          let sum = 0;
          for (let y = r * CELL; y < (r + 1) * CELL; y++)
            for (let x = c * CELL; x < (c + 1) * CELL; x++) {
              const fx = Math.max(0, Math.min(w - 1.01, x - bu));
              const fy = Math.max(0, Math.min(h - 1.01, y - bv));
              const i = (fy | 0) * w + (fx | 0);
              const p = fx - (fx | 0);
              const q = fy - (fy | 0);
              sum += Math.abs(view.data[y * w + x] - (old[i] * (1 - p) + old[i + 1] * p) * (1 - q) - (old[i + w] * (1 - p) + old[i + w + 1] * p) * q);
            }
          change[r * cols + c] = sum / (CELL * CELL);
        }
      // Noise, new exposure and a shaking phone change the background too. The item has to change more than that
      const usual = middle(rim.map((i) => change[i]));
      const fade = Math.exp(-(time - was.at) / 1.2);
      const steps: number[] = [];
      for (let i = 0; i < this.moving.length; i++) {
        const own = Math.max(0, Math.min(1, (change[i] - 1.6 * usual - 1) / 6));
        this.moving[i] = Math.max(this.moving[i] * fade, own);
        if (own > 0.3 && u[i] === u[i]) steps.push(Math.hypot(u[i] - bu, v[i] - bv));
      }
      speed = steps.length > 3 ? middle(steps) * perSecond : 0;
    }

    // The moving part, and its middle; an arm reaching in from the edge should not pull it along
    let n = 0;
    let mx = 0;
    let my = 0;
    let weight = 0;
    const on = (c: number, r: number) => this.moving[r * cols + c] > 0.3;
    const run = { top: 0, bottom: 0, left: 0, right: 0 };
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        if (!on(c, r)) continue;
        n++;
        if (r === 0) run.top++;
        if (r === rows - 1) run.bottom++;
        if (c === 0) run.left++;
        if (c === cols - 1) run.right++;
        const x = (c + 0.5) / cols;
        const y = (r + 0.5) / rows;
        const near = Math.exp(-(((x - this.spot.x) ** 2 * 1) / 0.08 + (y - this.spot.y) ** 2 / 0.05));
        mx += near * x;
        my += near * y;
        weight += near;
      }
    if (weight > 2) {
      this.spot = {
        x: Math.max(0.2, Math.min(0.8, this.spot.x + (mx / weight - this.spot.x) * 0.15)),
        y: Math.max(0.2, Math.min(0.8, this.spot.y + (my / weight - this.spot.y) * 0.15)),
      };
    }

    let light = 0;
    for (let i = 0; i < piece.data.length; i += 7) light += piece.data[i];
    light /= Math.ceil(piece.data.length / 7);
    const moved = (x: number, y: number) => {
      const c = Math.floor((at.x + (x / piece.width - 0.5) * wide) * cols);
      const r = Math.floor((at.y + (y / piece.height - 0.5) * high) * rows);
      return c >= 0 && r >= 0 && c < cols && r < rows && on(c, r);
    };
    const all = crispness(piece, () => true);
    const own = crispness(piece, moved);
    return {
      light,
      sharp: all.sharp,
      smear: own.smear,
      speed,
      drift,
      share: n / Math.max(1, cols * rows),
      edges: { top: run.top > 1, bottom: run.bottom > 1, left: run.left > 1, right: run.right > 1 },
    };
  }
}

export const TOO_DARK = 'Too dark. Turn on a light';

/** What can be wrong, worst first. Each has to last a moment before it is said */
const PROBLEMS: [string, (l: Look, phoneDegPerSec: number | null) => boolean][] = [
  [TOO_DARK, (l) => l.light < 42],
  ['Hold the phone still', (l, phone) => (phone === null ? l.drift > 0.25 : phone > 14)],
  ['Slower, the picture is blurring', (l) => l.smear > 0.57 && l.speed > 0.1],
  ['Too close to be sharp. Move it back a little', (l) => l.smear > 0.6 && l.speed <= 0.1],
  ['Keep all of it in the picture', (l) => l.share > 0.8 || l.edges.top],
  ['A bit closer', (l) => l.speed > 0 && l.share > 0.01 && l.share < 0.1],
];

/** What to do next while all is well, and for how many good seconds */
const STAGES: [string, number][] = [
  ['Turn it slowly, all the way round', 11],
  ['Now show the top and the bottom', 9],
  ['Change your grip to show what your hand covers', 10],
  ['Good. Keep going for more detail, or tap Finish', Infinity],
];

/** Picks one line of advice at a time, and leaves it up long enough to read */
export class HandCoach {
  private held = new Float32Array(PROBLEMS.length);
  private line = STAGES[0][0];
  private since = -9;
  private last = -1;
  private stage = 0;
  private good = 0;

  /** True once every side has had its turn */
  get done(): boolean {
    return this.stage === STAGES.length - 1;
  }

  say(l: Look, phoneDegPerSec: number | null, time: number): { line: string; warn: boolean } {
    const step = this.last < 0 ? 0 : Math.min(0.3, time - this.last);
    this.last = time;
    let problem = -1;
    PROBLEMS.forEach(([, is], i) => {
      this.held[i] = Math.max(0, Math.min(0.9, this.held[i] + (is(l, phoneDegPerSec) ? step : -1.5 * step)));
      if (problem < 0 && this.held[i] > 0.5) problem = i;
    });
    // Only seconds in which the item really turned, and could be seen well, bring the next step closer
    if (problem < 0 && l.speed > 0.02) this.good += step;
    if (this.good > STAGES[this.stage][1]) {
      this.stage++;
      this.good = 0;
    }
    const line = problem < 0 ? STAGES[this.stage][0] : PROBLEMS[problem][0];
    if (line !== this.line && time - this.since > 1.4) {
      this.line = line;
      this.since = time;
    }
    return { line: this.line, warn: PROBLEMS.some(([text]) => text === this.line) };
  }
}

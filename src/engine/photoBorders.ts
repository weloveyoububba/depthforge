/**
 * Which photo each bit of a hand-turned item is painted from, with borders that keep off the print.
 *
 * Every triangle has a cost per photo (how badly that photo shows it) and every edge a cost for changing photo there,
 * low on plain surface and high through letters and lines. The cheapest layout is found by growing one photo's area at
 * a time: a photo may take over any region at once when that lowers the total, so a border can jump across a whole word
 * instead of getting stuck in the middle of it.
 */

/**
 * How much a border between two photos would hurt at each edge of each triangle (0..1): most where the colour changes
 * within a step or two, that is through letters and lines and the gaps between them.
 */
export function printedEdges(tri: Uint32Array, color: Float32Array): Float32Array {
  let busy = new Float32Array(color.length / 3);
  for (let t = 0; t < tri.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = tri[t + e];
      const b = tri[t + ((e + 1) % 3)];
      let d = 0;
      for (let c = 0; c < 3; c++) d += Math.abs(color[a * 3 + c] - color[b * 3 + c]);
      const s = Math.max(0, Math.min(1, (d - 12) / 50));
      busy[a] = Math.max(busy[a], s);
      busy[b] = Math.max(busy[b], s);
    }
  for (let it = 0; it < 3; it++) {
    const wide = busy.slice();
    for (let t = 0; t < tri.length; t += 3) {
      const most = 0.8 * Math.max(busy[tri[t]], busy[tri[t + 1]], busy[tri[t + 2]]);
      for (let e = 0; e < 3; e++) wide[tri[t + e]] = Math.max(wide[tri[t + e]], most);
    }
    busy = wide;
  }
  const out = new Float32Array(tri.length);
  for (let i = 0; i < tri.length; i++) out[i] = (busy[tri[i]] + busy[tri[i % 3 === 2 ? i - 2 : i + 1]]) / 2;
  return out;
}

/** Splits a network in two where it is cheapest to cut (largest flow, Dinic). 1 = on the side of the drain */
class Splitter {
  private first: Int32Array;
  private next: Int32Array;
  private to: Int32Array;
  private room: Float32Array;
  private arcs = 0;
  private depth: Int32Array;
  private turn: Int32Array;
  private queue: Int32Array;
  constructor(private n: number, arcs: number, private fill: Float32Array, private drain: Float32Array) {
    this.first = new Int32Array(n).fill(-1);
    this.next = new Int32Array(arcs * 2);
    this.to = new Int32Array(arcs * 2);
    this.room = new Float32Array(arcs * 2);
    this.depth = new Int32Array(n);
    this.turn = new Int32Array(n);
    this.queue = new Int32Array(n);
  }
  link(a: number, b: number, there: number, back: number): void {
    for (const [from, to, room] of [[a, b, there], [b, a, back]]) {
      this.to[this.arcs] = to;
      this.room[this.arcs] = room;
      this.next[this.arcs] = this.first[from];
      this.first[from] = this.arcs++;
    }
  }
  private push(i: number, want: number): number {
    let left = want;
    if (this.drain[i] > 0) {
      const f = Math.min(left, this.drain[i]);
      this.drain[i] -= f;
      left -= f;
    }
    for (; this.turn[i] >= 0 && left > 1e-6; this.turn[i] = this.next[this.turn[i]]) {
      const a = this.turn[i];
      const j = this.to[a];
      if (this.room[a] <= 1e-6 || this.depth[j] !== this.depth[i] + 1) continue;
      const f = this.push(j, Math.min(left, this.room[a]));
      this.room[a] -= f;
      this.room[a ^ 1] += f;
      left -= f;
      if (left <= 1e-6) break;
    }
    return want - left;
  }
  split(): Uint8Array {
    const { n, fill, depth, queue } = this;
    const side = new Uint8Array(n);
    for (;;) {
      depth.fill(-1);
      let end = 0;
      for (let i = 0; i < n; i++)
        if (fill[i] > 1e-6) {
          depth[i] = 0;
          queue[end++] = i;
        }
      let open = false;
      for (let q = 0; q < end; q++) {
        const i = queue[q];
        if (this.drain[i] > 1e-6) open = true;
        for (let a = this.first[i]; a >= 0; a = this.next[a])
          if (this.room[a] > 1e-6 && depth[this.to[a]] < 0) {
            depth[this.to[a]] = depth[i] + 1;
            queue[end++] = this.to[a];
          }
      }
      if (!open) {
        for (let i = 0; i < n; i++) side[i] = depth[i] < 0 ? 1 : 0;
        return side;
      }
      this.turn.set(this.first);
      for (let i = 0; i < n; i++) if (fill[i] > 1e-6) fill[i] -= this.push(i, fill[i]);
    }
  }
}

/** `cost`: triangle x photo, `none` or more where a photo doesn't show it. `seam`: cost of photos k and l meeting at edge e of triangle t */
export function layOutPhotos(
  cost: Float32Array,
  nViews: number,
  adj: Int32Array,
  none: number,
  seam: (t: number, e: number, k: number, l: number) => number
): Int16Array {
  const nt = adj.length / 3;
  const label = new Int16Array(nt);
  for (let t = 0; t < nt; t++) for (let k = 1; k < nViews; k++) if (cost[t * nViews + k] < cost[t * nViews + label[t]]) label[t] = k;
  const id = new Int32Array(nt);
  for (let round = 0; round < 3; round++) {
    let moved = 0;
    for (let k = 0; k < nViews; k++) {
      const may: number[] = [];
      for (let t = 0; t < nt; t++) {
        id[t] = -1;
        if (label[t] !== k && cost[t * nViews + k] < none) {
          id[t] = may.length;
          may.push(t);
        }
      }
      if (!may.length) continue;
      const take = Float32Array.from(may, (t) => cost[t * nViews + k]);
      const stay = Float32Array.from(may, (t) => cost[t * nViews + label[t]]);
      const net = new Splitter(may.length, may.length * 3, take, stay);
      may.forEach((t, i) => {
        for (let e = 0; e < 3; e++) {
          const o = adj[t * 3 + e];
          if (o < 0) continue;
          const mine = label[t];
          const theirs = label[o];
          const both = mine === theirs ? 0 : seam(t, e, mine, theirs);
          if (id[o] < 0) {
            // The neighbour stays as it is
            stay[i] += both;
            if (theirs !== k) take[i] += seam(t, e, k, theirs);
          } else if (o > t) {
            const a = seam(t, e, mine, k);
            const b = seam(t, e, k, theirs);
            // cost of (stay, stay) = both, (take, stay) = b, (stay, take) = a, (take, take) = 0
            const u = b - both;
            if (u > 0) take[i] += u;
            else stay[i] -= u;
            stay[id[o]] += b;
            net.link(i, id[o], Math.max(0, a + b - both), 0);
          }
        }
      });
      // Only the difference between the two choices matters
      for (let i = 0; i < may.length; i++) {
        const m = Math.min(take[i], stay[i]);
        take[i] -= m;
        stay[i] -= m;
      }
      const side = net.split();
      for (let i = 0; i < may.length; i++)
        if (side[i]) {
          label[may[i]] = k;
          moved++;
        }
    }
    if (moved < nt * 0.002) break;
  }
  return label;
}

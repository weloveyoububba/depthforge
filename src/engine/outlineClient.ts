import { jot } from './journal';
import type { Followed, Outline, Tap } from './itemOutline';
import type { Crossed, Moments, Spot } from './spotTrack';

type OnStep = (done: number, all: number) => void;
type Which = 'outline' | 'spots';

/**
 * A phone that runs out of memory closes the whole page. So a note is kept while one of these AIs works on the graphics chip:
 * if the page comes back and the note is still there, that took it down, and the slower way is used from then on.
 */
const NOTE = 'depthforge-hand-ai-v37';
const read = (): Partial<Record<Which, 'busy' | 'no'>> => {
  try {
    return JSON.parse(localStorage.getItem(NOTE) ?? '{}');
  } catch {
    return {};
  }
};
const note = (which: Which, what: 'busy' | 'no' | null): void => {
  try {
    const all = read();
    if (what) all[which] = what;
    else delete all[which];
    localStorage.setItem(NOTE, JSON.stringify(all));
  } catch {
    // Storage unavailable: then there is no such safety net
  }
};
if (typeof window !== 'undefined') {
  for (const which of ['outline', 'spots'] as const) if (read()[which] === 'busy') {
    note(which, 'no');
    jot(`the page was closed while the ${which} AI used the graphics chip`);
  }
  // Left on purpose, or put away in the app switcher: no crash
  let away: Which[] = [];
  const leave = () => {
    const busy = (['outline', 'spots'] as const).filter((which) => read()[which] === 'busy');
    away = [...new Set([...away, ...busy])];
    for (const which of busy) note(which, null);
  };
  window.addEventListener('pagehide', leave);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return leave();
    for (const which of away.splice(0)) if (working.has(which)) note(which, 'busy');
  });
}

/** Those at work on the graphics chip right now */
const working = new Set<Which>();

/** Whether one of them took the page down before, so the slower way is used now */
export const handAiCrashed = (): boolean => Object.values(read()).includes('no');

/** Forgets that, for another try on the graphics chip */
export const forgetHandAiCrash = (): void => {
  for (const which of ['outline', 'spots'] as const) note(which, null);
  jot('trying the graphics chip again');
};

/** When an AI was last closed. Its memory is given back a moment later, and only then is there room for the next */
let closedAt = -Infinity;
export const aiClosed = (): void => void (closedAt = performance.now());
const PAUSE_MS = 900;

/**
 * On an iPhone (iOS 18, Safari 27) both AIs take the whole page down within seconds of starting on the graphics chip, although
 * the depth AI runs well there. So iPhones and iPads use the processor from the start.
 */
export const isIPhone = (): boolean => /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

/** Whether the AIs of the in-hand scan have to do without the graphics chip here */
export const handAiIsSlow = (): boolean => HandAi.spared() || !(navigator as { gpu?: unknown }).gpu;

/** One of the two AIs of the in-hand scan, in the background. Closing it gives its memory back, which the next step needs */
class HandAi {
  protected worker: Worker | null = null;
  private waiting = new Map<number, { done: (v: any) => void; fail: (e: Error) => void }>();
  private lastId = 0;
  private opening: Promise<void> | null = null;
  /** Goes up with every opening and closing, so that one that was overtaken knows */
  private turn = 0;
  protected onStep: OnStep | null = null;
  /** Running without the graphics chip */
  slow = false;
  /** What the graphics chip said when it couldn't be used, empty after a crash */
  problem = '';

  constructor(private readonly which: Which) {}

  /** The graphics chip is not even tried */
  static spared(): boolean {
    return handAiCrashed() || isIPhone();
  }

  /** Tries the graphics chip first, then the processor */
  open(onProgress?: (share: number) => void): Promise<void> {
    if (this.opening) return this.opening;
    const turn = ++this.turn;
    const mine = (async () => {
      const wait = closedAt + PAUSE_MS - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      // Closed again meanwhile
      if (this.turn !== turn) throw new Error('closed');
      this.problem = '';
      if (HandAi.spared()) return this.start('wasm', onProgress);
      try {
        await this.start('webgpu', onProgress);
      } catch (err) {
        if (this.turn !== turn) throw err;
        console.warn(`The ${this.which} AI is not on the graphics chip:`, err);
        this.problem = err instanceof Error ? err.message : String(err);
        jot(`${this.which} AI not on the graphics chip: ${this.problem}`);
        await this.start('wasm', onProgress);
      }
    })();
    this.opening = mine;
    mine.catch(() => {
      if (this.turn === turn) this.opening = null;
    });
    return mine;
  }

  private start(device: 'webgpu' | 'wasm', onProgress?: (share: number) => void): Promise<void> {
    this.worker?.terminate();
    const began = performance.now();
    this.chip = device === 'webgpu';
    if (this.chip) this.toil();
    jot(`${this.which} AI starting, ${device}`);
    return new Promise((resolve, reject) => {
      const worker = new Worker(new URL('./outlineWorker.ts', import.meta.url), { type: 'module' });
      this.worker = worker;
      let ready = false;
      let timer = 0;
      const wait = (seconds = 60, what = 'connection timed out') => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => fail(what), seconds * 1000);
      };
      const fail = (text: string) => {
        window.clearTimeout(timer);
        this.calm();
        const err = new Error(text);
        if (!ready) {
          worker.terminate();
          reject(err);
        }
        this.giveUp(err);
      };
      wait();
      worker.onerror = (e) => {
        e.preventDefault?.();
        fail(e.message || `the ${this.which} AI stopped, probably out of memory`);
      };
      worker.onmessage = (event: MessageEvent<any>) => {
        const m = event.data;
        if (m.type === 'progress') {
          wait();
          onProgress?.(m.progress / 100);
        } else if (m.type === 'alive') {
          // The first run on a graphics chip prepares thousands of small steps. Giving up too soon would mean the slow way
          if (!ready) wait(240, 'the first run took too long');
        } else if (m.type === 'ready') {
          this.slow = device !== 'webgpu';
          window.clearTimeout(timer);
          ready = true;
          this.calm();
          jot(`${this.which} AI ready after ${Math.round((performance.now() - began) / 1000)} s`);
          resolve();
        } else if (m.type === 'step') this.onStep?.(m.done, m.all);
        else if (m.type === 'done') {
          const w = this.waiting.get(m.id);
          this.waiting.delete(m.id);
          if (!this.waiting.size) this.calm();
          w?.done(m.value);
        } else if (m.type === 'failed' && ready && this.waiting.has(m.id)) {
          this.waiting.get(m.id)!.fail(new Error(m.message));
          this.waiting.delete(m.id);
          if (!this.waiting.size) this.calm();
        } else if (m.type === 'failed') fail(m.message);
      };
      worker.postMessage({ type: 'load', which: this.which, device });
    });
  }

  /** On the graphics chip */
  private chip = false;

  /** Nothing is running, so a page that closes now was not closed by this AI */
  private calm(): void {
    if (!this.chip) return;
    working.delete(this.which);
    note(this.which, null);
  }

  private toil(): void {
    working.add(this.which);
    note(this.which, 'busy');
  }

  protected run<T>(request: Record<string, unknown>): Promise<T> {
    if (!this.worker) return Promise.reject(new Error(`the ${this.which} AI is closed`));
    if (this.chip) this.toil();
    return new Promise((done, fail) => {
      const id = ++this.lastId;
      this.waiting.set(id, { done, fail });
      this.worker!.postMessage({ ...request, id });
    });
  }

  private giveUp(err: Error): void {
    const all = [...this.waiting.values()];
    this.waiting.clear();
    for (const w of all) w.fail(err);
  }

  close(): void {
    if (this.worker) {
      this.worker.terminate();
      this.calm();
      aiClosed();
    }
    this.worker = null;
    this.turn++;
    this.opening = null;
    this.giveUp(new Error('closed'));
  }
}

/** Cuts the item out of the pictures */
export class Outliner extends HandAi {
  constructor() {
    super('outline');
  }

  /** What the taps mean, for showing before the recording */
  async outline(blob: Blob, taps: Tap[]): Promise<Outline | null> {
    await this.open();
    return this.run({ type: 'outline', blob, taps });
  }

  async follow(blobs: Blob[], taps: Tap[], onStep: OnStep): Promise<Followed | null> {
    await this.open();
    this.onStep = onStep;
    return this.run({ type: 'follow', blobs, taps });
  }
}

/** Follows spots on the item through the pictures */
export class SpotFollower extends HandAi {
  constructor() {
    super('spots');
  }

  /** The same AI again, for doing two things at once on the processor */
  private helper: SpotFollower | null = null;

  private async addHelper(): Promise<void> {
    const helper = new SpotFollower();
    this.helper = helper;
    try {
      await helper.open();
      if (!this.worker || !helper.worker) return;
      const line = new MessageChannel();
      helper.worker.postMessage({ type: 'serve', port: line.port1 }, [line.port1]);
      this.worker.postMessage({ type: 'second', port: line.port2 }, [line.port2]);
      jot('two tracking AIs side by side');
    } catch (err) {
      console.warn('No second tracking AI:', err);
      helper.close();
      this.helper = null;
    }
  }

  close(): void {
    super.close();
    this.helper?.close();
    this.helper = null;
  }

  /** `two`: with a second one at its side where that helps, which takes half the time but more memory */
  async follow(blobs: Blob[], sizes: { width: number; height: number }[], outlines: (Outline | null)[], two: boolean, onStep: OnStep): Promise<Spot[]> {
    await this.open();
    if (two && this.slow && (navigator.hardwareConcurrency || 2) >= 4) await this.addHelper();
    this.onStep = onStep;
    return this.run({ type: 'spots', blobs, sizes, outlines });
  }

  /** The spots of one moment looked for in another, once the pictures have been followed */
  across(moments: Moments): Promise<Crossed | null> {
    return this.run({ type: 'across', moments });
  }
}

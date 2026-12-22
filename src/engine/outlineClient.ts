import type { Followed, Outline, Tap } from './itemOutline';
import type { Crossed, Moments, Spot } from './spotTrack';

type OnStep = (done: number, all: number) => void;

/** One of the two AIs of the in-hand scan, in the background. Closing it gives its memory back, which the next step needs */
class HandAi {
  private worker: Worker | null = null;
  private waiting: { done: (v: any) => void; fail: (e: Error) => void } | null = null;
  private opening: Promise<void> | null = null;
  protected onStep: OnStep | null = null;
  /** Running without the graphics chip */
  slow = false;

  constructor(private readonly which: 'outline' | 'spots') {}

  /** Tries the graphics chip first, then the processor */
  open(onProgress?: (share: number) => void): Promise<void> {
    this.opening ??= this.start('webgpu', onProgress)
      .catch((err) => {
        console.warn(`The ${this.which} AI is not on the graphics chip:`, err);
        return this.start('wasm', onProgress);
      })
      .catch((err) => {
        this.opening = null;
        throw err;
      });
    return this.opening;
  }

  private start(device: 'webgpu' | 'wasm', onProgress?: (share: number) => void): Promise<void> {
    this.worker?.terminate();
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
        const err = new Error(text);
        if (!ready) {
          worker.terminate();
          reject(err);
        }
        this.waiting?.fail(err);
        this.waiting = null;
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
          resolve();
        } else if (m.type === 'step') this.onStep?.(m.done, m.all);
        else if (m.type === 'done') {
          this.waiting?.done(m.value);
          this.waiting = null;
        } else if (m.type === 'failed') fail(m.message);
      };
      worker.postMessage({ type: 'load', which: this.which, device });
    });
  }

  protected run<T>(request: Record<string, unknown>): Promise<T> {
    if (!this.worker) return Promise.reject(new Error(`the ${this.which} AI is closed`));
    return new Promise((done, fail) => {
      this.waiting = { done, fail };
      this.worker!.postMessage(request);
    });
  }

  close(): void {
    this.worker?.terminate();
    this.worker = null;
    this.opening = null;
    this.waiting?.fail(new Error('closed'));
    this.waiting = null;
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

  async follow(blobs: Blob[], sizes: { width: number; height: number }[], outlines: (Outline | null)[], onStep: OnStep): Promise<Spot[]> {
    await this.open();
    this.onStep = onStep;
    return this.run({ type: 'spots', blobs, sizes, outlines });
  }

  /** The spots of one moment looked for in another, once the pictures have been followed */
  across(moments: Moments): Promise<Crossed | null> {
    return this.run({ type: 'across', moments });
  }
}

/// <reference lib="webworker" />
import './wasmMemoryCap';

/**
 * The AI library comes from the web when the app runs, like the AI engine and model it downloads anyway.
 * Installed into the project, it would drag along 460 MB of desktop engines the app never uses.
 */
const LIBRARY = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm';
type Library = { env: any; pipeline: (task: string, model: string, options: Record<string, unknown>) => Promise<any> };
let library: Promise<Library> | null = null;
const getLibrary = (): Promise<Library> => {
  library ??= import(/* @vite-ignore */ LIBRARY).catch((err) => {
    library = null;
    throw err;
  }) as Promise<Library>;
  return library;
};

/**
 * Runs the depth model away from the page. Two reasons: the AI runtime cannot restart after a failed
 * start unless it gets a brand-new worker, and closing the worker hands all of its memory back
 * before the heavy 3D step begins.
 */
type Request =
  | { type: 'load'; device: 'webgpu' | 'wasm'; attempt: number; freshDownload: boolean }
  | { type: 'run'; id: number; url: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;
let pipe: ((input: unknown) => Promise<Record<string, any>>) | null = null;

async function load(device: 'webgpu' | 'wasm', attempt: number, freshDownload: boolean): Promise<void> {
  const { env, pipeline } = await getLibrary();
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  const wasm = (env.backends as any)?.onnx?.wasm;

  if (freshDownload) {
    // A half-finished download can be stored and then fail on every later visit: fetch it fresh
    try {
      await caches.delete(env.cacheKey ?? 'transformers-cache');
    } catch {
      // Cache storage unavailable: nothing to clear
    }
  }
  if (attempt >= 1 && wasm) wasm.numThreads = 1;
  if (attempt >= 2 && wasm) {
    // Last try uses the smaller, simpler build of the AI runtime
    env.useWasmCache = false;
    const paths = wasm.wasmPaths;
    if (paths && typeof paths === 'object') {
      wasm.wasmPaths = {
        mjs: String(paths.mjs).replace('.asyncify', ''),
        wasm: String(paths.wasm).replace('.asyncify', ''),
      };
    }
  }

  let dtype: string = 'q8';
  if (device === 'webgpu') {
    const adapter = await (navigator as any).gpu?.requestAdapter?.();
    if (!adapter) throw new Error('no graphics adapter');
    dtype = adapter.features.has('shader-f16') ? 'fp16' : 'fp32';
  }

  pipe = (await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', {
    device,
    dtype,
    progress_callback: (info: any) => {
      if (info?.status === 'progress' && typeof info.progress === 'number') {
        scope.postMessage({ type: 'progress', progress: info.progress });
      }
    },
  } as any)) as any;

  if (device === 'webgpu') {
    // Phone graphics chips can accept a model and then return nonsense: prove it on a sample first
    const c = new OffscreenCanvas(384, 512);
    const g = c.getContext('2d')!;
    g.fillStyle = '#456';
    g.fillRect(0, 0, 384, 260);
    g.fillStyle = '#a86';
    g.fillRect(0, 260, 384, 252);
    g.fillStyle = '#ed5';
    g.fillRect(130, 190, 120, 200);
    const url = new FileReaderSync().readAsDataURL(await c.convertToBlob({ type: 'image/jpeg' }));
    await pipe!(url);
    const t = performance.now();
    checkDepth((await pipe!(url))?.predicted_depth?.data);
    if (performance.now() - t > 5000) throw new Error('graphics chip slower than the processor');
  }
}

function checkDepth(d: ArrayLike<number> | undefined): void {
  if (!d?.length) throw new Error('the model returned no depth');
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < d.length; i += 37) {
    if (!Number.isFinite(d[i])) throw new Error('the model returned invalid depth');
    lo = Math.min(lo, d[i]);
    hi = Math.max(hi, d[i]);
  }
  if (!(hi - lo > 1e-4)) throw new Error('the model returned flat depth');
}

const text = (err: unknown) => (err instanceof Error ? `${err.name}: ${err.message}` : String(err));

scope.onmessage = async (event: MessageEvent<Request>) => {
  const msg = event.data;
  if (msg.type === 'load') {
    try {
      await load(msg.device, msg.attempt, msg.freshDownload);
      scope.postMessage({ type: 'ready' });
    } catch (err) {
      scope.postMessage({ type: 'failed', message: text(err) });
    }
    return;
  }
  try {
    const out = await pipe!(msg.url);
    const p = out?.predicted_depth;
    if (p?.data && p.dims?.length >= 2) {
      checkDepth(p.data);
      const data = Float32Array.from(p.data as ArrayLike<number>);
      scope.postMessage({ type: 'result', id: msg.id, data, dims: Array.from(p.dims as number[], Number) }, [data.buffer]);
    } else if (out?.depth?.data) {
      const data = Float32Array.from(out.depth.data as ArrayLike<number>);
      scope.postMessage({ type: 'result', id: msg.id, data, dims: [out.depth.height, out.depth.width] }, [data.buffer]);
    } else {
      scope.postMessage({ type: 'error', id: msg.id, message: 'the model returned no depth' });
    }
  } catch (err) {
    scope.postMessage({ type: 'error', id: msg.id, message: text(err) });
  }
};

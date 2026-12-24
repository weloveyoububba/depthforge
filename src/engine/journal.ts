/**
 * A few lines about what the app was doing, kept on this phone only. When a phone runs out of memory it closes the page
 * without a word, and afterwards nothing else tells what happened. It goes along in a recording that is saved for testing.
 */
const KEY = 'depthforge-journal';
const MOST = 60;

export function journal(): string[] {
  try {
    const kept: unknown = JSON.parse(localStorage.getItem(KEY) ?? '[]');
    return Array.isArray(kept) ? kept.map(String) : [];
  } catch {
    return [];
  }
}

export function jot(text: string): void {
  try {
    const line = `${new Date().toISOString().slice(5, 19)} ${text.slice(0, 160)}`;
    localStorage.setItem(KEY, JSON.stringify([...journal(), line].slice(-MOST)));
  } catch {
    // Storage unavailable: nothing depends on it
  }
}

/** What is being done right now, one line written over and over. If the page is closed in the middle of it, it is still there */
const NOW = 'depthforge-doing';
export function doing(text: string | null): void {
  try {
    if (text === null) localStorage.removeItem(NOW);
    else localStorage.setItem(NOW, text);
  } catch {
    // Storage unavailable
  }
}

/** Marks where the page begins and where it is left on purpose, so that an end without a mark stands out */
let version = '';
export function keepJournal(running: string): void {
  version = running;
  try {
    const last = localStorage.getItem(NOW);
    if (last) jot(`the page was closed during: ${last}`);
  } catch {
    // Storage unavailable
  }
  doing(null);
  jot(`page opened, ${version}`);
  addEventListener('pagehide', () => jot('page left'));
  document.addEventListener('visibilitychange', () => jot(document.visibilityState === 'visible' ? 'in front again' : 'put away'));
}

/** The log as text to hand on, with what the browser offers on top */
export async function logText(): Promise<string> {
  const lines = [`DepthForge ${version}`, navigator.userAgent];
  try {
    const gpu = (navigator as any).gpu;
    // Asking can hang on a phone whose graphics chip is in trouble
    const adapter = await Promise.race([gpu?.requestAdapter?.(), new Promise((r) => setTimeout(() => r('no answer'), 2000))]);
    if (!gpu) lines.push('graphics: not offered');
    else if (!adapter || adapter === 'no answer') lines.push(`graphics: ${adapter ?? 'no adapter'}`);
    else {
      const l = adapter.limits;
      lines.push(`graphics: buffer ${Math.round(l.maxBufferSize / 1e6)} MB, binding ${Math.round(l.maxStorageBufferBindingSize / 1e6)} MB, ${adapter.features.has('shader-f16') ? 'f16' : 'no f16'}`);
    }
  } catch (err) {
    lines.push(`graphics: ${String(err)}`);
  }
  for (const key of ['depthforge-gpu-v2', 'depthforge-hand-ai-v37']) {
    try {
      lines.push(`${key}: ${localStorage.getItem(key) ?? 'none'}`);
    } catch {
      // Storage unavailable
    }
  }
  return [...lines, ...journal()].join('\n');
}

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

/** Marks where the page begins and where it is left on purpose, so that an end without a mark stands out */
export function keepJournal(version: string): void {
  jot(`page opened, ${version}`);
  addEventListener('pagehide', () => jot('page left'));
  document.addEventListener('visibilitychange', () => jot(document.visibilityState === 'visible' ? 'in front again' : 'put away'));
}

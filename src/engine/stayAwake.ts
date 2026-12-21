/** Keeps the screen on during long work: a phone that falls asleep pauses the page. Call the result to let it sleep again. */
export function stayAwake(): () => void {
  let lock: WakeLockSentinel | null = null;
  let over = false;
  const hold = async () => {
    if (over || document.visibilityState !== 'visible') return;
    try {
      const got = await navigator.wakeLock?.request('screen');
      if (over) void got?.release();
      else lock = got ?? null;
    } catch {
      // Not allowed, for example in low power mode: the work still goes on while the screen is on
    }
  };
  void hold();
  document.addEventListener('visibilitychange', hold);
  return () => {
    over = true;
    document.removeEventListener('visibilitychange', hold);
    void lock?.release().catch(() => {});
  };
}

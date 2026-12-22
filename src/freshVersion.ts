/**
 * Home Screen apps on iPhone open the copy they already have and fetch a new one behind the scenes, which then only shows
 * the time after next. So when a new one has arrived the page starts over: by itself while nothing has been touched yet,
 * and otherwise with a small button, as a reload would throw away what is on the screen.
 */
export function showFreshVersion(): void {
  const sw = navigator.serviceWorker;
  // On the very first visit there is no older copy
  if (!sw?.controller) return;
  let touched = false;
  addEventListener('pointerdown', () => (touched = true), { once: true, capture: true });
  let done = false;
  sw.addEventListener('controllerchange', () => {
    if (done) return;
    done = true;
    if (touched) offer();
    else location.reload();
  });
  // An app that stays open for days never asks on its own
  const ask = () => void sw.getRegistration().then((r) => r?.update()).catch(() => undefined);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') ask();
  });
  ask();
}

function offer(): void {
  // Not over the camera
  if (document.querySelector('video')) return void setTimeout(offer, 4000);
  const b = document.createElement('button');
  b.textContent = 'New version ready. Tap to update';
  b.style.cssText =
    'position:fixed;left:50%;transform:translateX(-50%);bottom:calc(env(safe-area-inset-bottom) + 16px);z-index:9999;padding:12px 18px;border:0;border-radius:999px;background:#22d3ee;color:#05070a;font:600 14px system-ui;box-shadow:0 6px 24px #0009';
  b.onclick = () => location.reload();
  document.body.append(b);
}

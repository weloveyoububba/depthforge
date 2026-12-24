import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { jot } from '../engine/journal';

export type Flash = 'none' | 'off' | 'on';

/**
 * The light beside the rear camera. 'none' where the phone or the browser offers none.
 *
 * Which way it is gets remembered here: some iPhones report it wrongly when asked.
 */
export function useFlash(stream: RefObject<MediaStream | null>, cameraReady: boolean): { flash: Flash; toggleFlash: () => Promise<void> } {
  const [flash, setFlash] = useState<Flash>('none');
  const wanted = useRef(false);

  const shine = useCallback(
    async (on: boolean): Promise<boolean> => {
      const track = stream.current?.getVideoTracks()[0];
      if (!track || track.readyState !== 'live') return false;
      const light = [{ torch: on } as MediaTrackConstraintSet];
      try {
        // New wishes take the place of the old ones, so size and speed are asked for again
        await track.applyConstraints({ ...track.getConstraints(), advanced: light });
        return true;
      } catch (err) {
        console.warn('The flash did not switch:', err);
        return false;
      }
    },
    [stream]
  );

  useEffect(() => {
    if (!cameraReady) {
      // Switching the camera off switches the light off with it
      wanted.current = false;
      setFlash('none');
      return;
    }
    const look = () => {
      const can = stream.current?.getVideoTracks()[0]?.getCapabilities?.() as { torch?: boolean } | undefined;
      if (can?.torch) setFlash((was) => (was === 'none' ? 'off' : was));
    };
    look();
    // Some cameras only know what they can do once they have been running for a moment
    const later = window.setTimeout(look, 1200);
    // Another app in front switches it off
    const back = () => {
      if (document.visibilityState === 'visible' && wanted.current) void shine(true);
    };
    document.addEventListener('visibilitychange', back);
    return () => {
      window.clearTimeout(later);
      document.removeEventListener('visibilitychange', back);
    };
  }, [cameraReady, shine, stream]);

  const toggleFlash = useCallback(async () => {
    const on = !wanted.current;
    if (!(await shine(on))) return;
    wanted.current = on;
    setFlash(on ? 'on' : 'off');
    jot(`flash ${on ? 'on' : 'off'}`);
  }, [shine]);

  return { flash, toggleFlash };
}

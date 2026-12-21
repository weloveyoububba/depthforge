import React, { useCallback, useEffect, useRef, useState } from 'react';
import { X } from './icons';
import type { StudioScene } from '../types/studio';
import { allowAiRetry, prepareAi } from '../engine/depthEngine';
import { photoOfItem } from '../engine/itemLookupClient';
import type { RealSize } from '../engine/realSize';
import { ItemSizePanel } from './ItemSizePanel';
import { drawFocusOverlay, type FocusMask } from '../engine/focusObject';
import { makeObject, measureRegion, outlineTap, pictureFrom, type Measured } from '../engine/photoObjectFlow';

interface ObjectPickerProps {
  source: File | string | null;
  title: string;
  onDone: (scene: StudioScene) => void;
  /** Turn the whole picture into a 3D relief instead */
  onWholePhoto: () => void;
  onCancel: () => void;
}

/** One photo: tap the item, get a complete 3D object. */
export const ObjectPicker: React.FC<ObjectPickerProps> = ({ source, title, onDone, onWholePhoto, onCancel }) => {
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(true);
  const [failed, setFailed] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [pixels, setPixels] = useState('');
  const picture = useRef<HTMLCanvasElement | null>(null);
  const measured = useRef<Measured | null>(null);
  const mask = useRef<FocusMask | null>(null);
  const taps = useRef<[number, number][]>([]);
  const [size, setSize] = useState<RealSize | null>(null);
  const run = useRef(0);

  const clear = useCallback(() => {
    mask.current = null;
    taps.current = [];
    setOverlay(null);
    setNote('Tap the item you want in 3D');
  }, []);

  const start = useCallback(async () => {
    if (!source) return;
    const id = ++run.current;
    setBusy(true);
    setFailed(false);
    setNote('Opening the photo');
    try {
      if (!picture.current) {
        picture.current = await pictureFrom(source);
        if (id !== run.current) return;
        const c = picture.current;
        const k = Math.min(1, 1200 / Math.max(c.width, c.height));
        const s = document.createElement('canvas');
        s.width = Math.round(c.width * k);
        s.height = Math.round(c.height * k);
        s.getContext('2d')!.drawImage(c, 0, 0, s.width, s.height);
        setPixels(`${c.width} × ${c.height}${Math.max(c.width, c.height) >= 3800 ? ' · 4K' : ''}`);
        setPreview(s.toDataURL('image/jpeg', 0.88));
      }
      allowAiRetry();
      setNote('Loading the AI');
      const problem = await prepareAi((_s, _p, detail) => id === run.current && setNote(`Loading the AI. ${detail ?? ''}`));
      if (id !== run.current) return;
      if (problem) throw new Error(`The AI isn't available (${problem}).`);
      setNote('Looking at the photo. This can take several seconds');
      const m = await measureRegion(picture.current, { x: 0, y: 0, w: 1, h: 1 });
      if (id !== run.current) return;
      if (!m) throw new Error("The AI couldn't read this photo.");
      measured.current = m;
      clear();
    } catch (err) {
      if (id !== run.current) return;
      setFailed(true);
      setNote(err instanceof Error ? err.message : 'This photo could not be opened.');
    } finally {
      if (id === run.current) setBusy(false);
    }
  }, [source, clear]);

  useEffect(() => {
    picture.current = null;
    measured.current = null;
    mask.current = null;
    taps.current = [];
    setPreview(null);
    setOverlay(null);
    setPixels('');
    setSize(null);
    if (source) void start();
    return () => {
      run.current++;
    };
  }, [source, start]);

  if (!source) return null;

  const tap = (e: React.MouseEvent<HTMLElement>) => {
    const m = measured.current;
    if (busy || !m) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - box.left) / box.width;
    const y = (e.clientY - box.top) / box.height;
    const next = outlineTap(m, x, y, mask.current);
    if (!next) {
      setNote(mask.current ? "Couldn't add that part. Try another spot" : "That doesn't stand out from what's behind it. Tap the middle of the item");
      return;
    }
    mask.current = next;
    taps.current.push([x, y]);
    const c = document.createElement('canvas');
    drawFocusOverlay(next, c);
    setOverlay(c.toDataURL('image/png'));
    setNote('All of it outlined? If a part is missing, tap that part too');
  };

  const make = async () => {
    if (!picture.current || !mask.current) return;
    const id = ++run.current;
    setBusy(true);
    setNote('Building all sides of your item. This can take up to half a minute');
    try {
      const scene = await makeObject(picture.current, mask.current, taps.current, size?.name ?? title, size);
      if (id !== run.current) return;
      if (!scene) throw new Error("Couldn't make an object from that outline. Tap Clear and try again.");
      onDone(scene);
    } catch (err) {
      if (id !== run.current) return;
      setNote(err instanceof Error ? err.message : "Couldn't make an object from that outline.");
    } finally {
      if (id === run.current) setBusy(false);
    }
  };

  const aspect = picture.current ? picture.current.width / picture.current.height : 0.75;
  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-[#090B0F]" role="dialog" aria-modal="true" aria-label="Pick the item">
      <div className="flex items-center justify-between gap-3 px-4 py-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <div className="text-sm font-semibold text-slate-100">
          Photo to 3D object
          {pixels && <span className="ml-2 font-mono text-[11px] font-normal tabular-nums text-cyan-300">{pixels}</span>}
        </div>
        <button
          type="button"
          onClick={onCancel}
          aria-label="Close"
          className="flex h-11 w-11 items-center justify-center rounded-lg border border-white/12 bg-[#161B26] text-slate-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="flex min-h-0 flex-1 items-center justify-center px-3" style={{ containerType: 'size' }}>
        {preview && (
          <div
            data-testid="photo"
            onClick={tap}
            className="relative overflow-hidden rounded-xl"
            style={{ aspectRatio: String(aspect), width: `min(100cqw, calc(100cqh * ${aspect}))` }}
          >
            <img src={preview} alt="Your photo" className="absolute inset-0 h-full w-full" />
            {overlay && <img src={overlay} alt="Outline around the item" className="absolute inset-0 h-full w-full" />}
            {busy && <div className="absolute inset-0 animate-pulse bg-cyan-400/10" />}
          </div>
        )}
      </div>
      <div className="px-4 pt-3 pb-[max(0.85rem,env(safe-area-inset-bottom))]">
        <div className="min-h-[40px] text-sm leading-snug text-slate-200" role="status">
          {note}
        </div>
        {overlay && !busy && (
          <ItemSizePanel value={size} onChange={setSize} getPhoto={async () => picture.current && photoOfItem(picture.current, mask.current)} />
        )}
        <div className="mt-2 flex flex-wrap gap-2">
          {failed ? (
            <button type="button" onClick={() => void start()} className="min-h-[46px] flex-1 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950">
              Try again
            </button>
          ) : (
            <button
              type="button"
              disabled={busy || !overlay}
              onClick={() => void make()}
              className="min-h-[46px] flex-1 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 disabled:opacity-40"
            >
              Make 3D object
            </button>
          )}
          {overlay && (
            <button
              type="button"
              disabled={busy}
              onClick={clear}
              className="min-h-[46px] rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100 disabled:opacity-40"
            >
              Clear
            </button>
          )}
          <button
            type="button"
            onClick={onWholePhoto}
            className="min-h-[46px] rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
          >
            Whole photo
          </button>
        </div>
      </div>
    </div>
  );
};

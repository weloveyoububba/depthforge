import React, { useState } from 'react';
import { Box } from './icons';
import { SaveFileButton } from './SaveFileButton';
import { fromUnit, preferredUnit, rememberUnit, toUnit, type SizeUnit } from '../engine/realSize';

interface SolidExportProps {
  /** The item's real size is already known, so there is nothing to ask */
  sizeKnown: boolean;
  onExport: (heightMm: number) => void;
  /** The finished file, waiting to be saved */
  ready: File | null;
  onForget: () => void;
}

/** Saves an item as a solid for 3D printing. A scan has no real scale, so it asks how tall the item is first. */
export const SolidExport: React.FC<SolidExportProps> = ({ sizeKnown, onExport, ready, onForget }) => {
  const [asking, setAsking] = useState(false);
  const [unit, setUnit] = useState<SizeUnit>(preferredUnit);
  // Fist-sized, which fits any printer
  const [draft, setDraft] = useState(unit === 'in' ? '4' : '10');
  const height = fromUnit(Number(draft.replace(',', '.')), unit);
  const valid = Number.isFinite(height) && height >= 1 && height <= 5000;

  if (ready)
    return (
      <div className="flex gap-2">
        <SaveFileButton file={ready} shareLabel="Save solid" />
        <button
          type="button"
          onClick={() => {
            onForget();
            setAsking(!sizeKnown);
          }}
          className="min-h-[46px] rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium whitespace-nowrap text-slate-100"
        >
          {sizeKnown ? 'Close' : 'Change size'}
        </button>
      </div>
    );

  if (!asking || sizeKnown) {
    return (
      <button
        type="button"
        onClick={() => (sizeKnown ? onExport(0) : setAsking(true))}
        className="flex min-h-[48px] w-full items-center justify-between rounded-xl border border-cyan-400/35 bg-[#131D27] px-3.5 py-2 text-left transition-colors hover:border-cyan-400/75 hover:bg-[#162533]"
      >
        <div>
          <div className="text-xs font-semibold text-slate-100">Solid for 3D printing (.STL)</div>
          <div className="text-[11px] text-slate-400">Closed all around, no color{sizeKnown ? ', at the size set for this item' : ''}</div>
        </div>
        <Box className="h-4 w-4 shrink-0 text-cyan-400" aria-hidden="true" />
      </button>
    );
  }

  return (
    <form
      className="rounded-xl border border-cyan-400/35 bg-[#10151E] p-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (!valid) return;
        // Puts the phone's keyboard away, so the result can be seen
        (document.activeElement as HTMLElement | null)?.blur();
        setAsking(false);
        onExport(height);
      }}
    >
      <div className="flex items-end gap-2">
        <label className="min-w-0 flex-1 text-xs text-slate-300">
          How tall should it be?
          <input
            inputMode="decimal"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            className="mt-1 h-11 w-full rounded-lg border border-white/15 bg-[#090B0F] px-2.5 text-base tabular-nums text-slate-50 outline-none focus:border-cyan-400"
          />
        </label>
        <button
          type="button"
          aria-label={`Units: ${unit === 'in' ? 'inches' : 'centimetres'}. Tap to change`}
          onClick={() => {
            const next = unit === 'in' ? 'cm' : 'in';
            if (valid) setDraft(String(Math.round(toUnit(height, next) * 100) / 100));
            setUnit(next);
            rememberUnit(next);
          }}
          className="h-11 shrink-0 rounded-lg border border-white/15 bg-[#191F2B] px-3 text-sm font-medium text-cyan-200"
        >
          {unit}
        </button>
      </div>
      <p className="mt-2 text-xs leading-snug text-slate-400">
        The app knows the shape, not the real size. This is your number, not a measurement. For true size, measure the item&apos;s height the way it stood.
      </p>
      <div className="mt-2 flex gap-2">
        <button type="submit" disabled={!valid} className="min-h-[44px] flex-1 rounded-lg bg-cyan-400 text-sm font-semibold text-slate-950 disabled:opacity-40">
          Make solid
        </button>
        <button
          type="button"
          onClick={() => setAsking(false)}
          className="min-h-[44px] rounded-lg border border-white/12 bg-[#191F2B] px-3 text-[13px] font-medium text-slate-100"
        >
          Cancel
        </button>
      </div>
    </form>
  );
};

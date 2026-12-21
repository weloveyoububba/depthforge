import React, { useEffect, useRef, useState } from 'react';
import { Ruler, Search, X } from './icons';
import { lookUpItemSize, type FoundItem } from '../engine/itemLookupClient';
import { fromUnit, preferredUnit, rememberUnit, sizeText, toUnit, type RealSize, type SizeUnit } from '../engine/realSize';

interface ItemSizePanelProps {
  value: RealSize | null;
  onChange: (size: RealSize | null) => void;
  /** The photo to recognize the item in */
  getPhoto: () => Promise<string | null>;
  disabled?: boolean;
}

const SIDES = [
  ['height', 'Height'],
  ['width', 'Width'],
  ['depth', 'Depth'],
] as const;

/** Optional real measurements: looked up with Gemini, or typed in. They set the model's proportions and scale. */
export const ItemSizePanel: React.FC<ItemSizePanelProps> = ({ value, onChange, getPhoto, disabled }) => {
  const [mode, setMode] = useState<'closed' | 'looking' | 'typing'>('closed');
  const [unit, setUnit] = useState<SizeUnit>(preferredUnit);
  const [draft, setDraft] = useState({ height: '', width: '', depth: '' });
  const [found, setFound] = useState<FoundItem | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  const text = (mm: number, u: SizeUnit) => String(Math.round(toUnit(mm, u) * 100) / 100);
  const edit = (from: RealSize | null) => {
    setDraft(from ? { height: text(from.height, unit), width: text(from.width, unit), depth: text(from.depth, unit) } : { height: '', width: '', depth: '' });
    setProblem(null);
    setMode('typing');
  };
  const numbers = SIDES.map(([k]) => Number(draft[k].replace(',', '.')));
  const complete = numbers.every((n) => Number.isFinite(n) && n > 0 && fromUnit(n, unit) <= 5000);

  const look = async () => {
    request.current?.abort();
    const mine = new AbortController();
    request.current = mine;
    setProblem(null);
    setMode('looking');
    try {
      const photo = await getPhoto();
      if (!photo) throw new Error('Outline the item first.');
      const item = await lookUpItemSize(photo, mine.signal);
      if (mine.signal.aborted) return;
      setFound(item);
      onChange(item.size);
    } catch (err) {
      if (mine.signal.aborted) return;
      setProblem(err instanceof Error ? err.message : "The lookup didn't work this time.");
    }
    setMode('closed');
  };

  const chip = 'flex min-h-[44px] items-center gap-2 rounded-lg border border-white/12 bg-[#191F2B] px-3 text-[13px] font-medium text-slate-100 disabled:opacity-40';

  if (mode === 'typing') {
    return (
      <form
        className="mt-2 rounded-xl border border-white/12 bg-[#10151E] p-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (!complete) return;
          const [height, width, depth] = numbers.map((n) => fromUnit(n, unit));
          setFound(null);
          onChange({ height, width, depth, name: value?.name });
          setMode('closed');
        }}
      >
        <div className="flex items-end gap-2">
          {SIDES.map(([key, label]) => (
            <label key={key} className="min-w-0 flex-1 text-xs text-slate-300">
              {label}
              <input
                inputMode="decimal"
                value={draft[key]}
                onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))}
                className="mt-1 h-11 w-full rounded-lg border border-white/15 bg-[#090B0F] px-2.5 text-base tabular-nums text-slate-50 outline-none focus:border-cyan-400"
              />
            </label>
          ))}
          <button
            type="button"
            aria-label={`Units: ${unit === 'in' ? 'inches' : 'centimetres'}. Tap to change`}
            onClick={() => {
              const next = unit === 'in' ? 'cm' : 'in';
              setDraft((d) => {
                const turn = (v: string) => (v && Number.isFinite(Number(v.replace(',', '.'))) ? text(fromUnit(Number(v.replace(',', '.')), unit), next) : v);
                return { height: turn(d.height), width: turn(d.width), depth: turn(d.depth) };
              });
              setUnit(next);
              rememberUnit(next);
            }}
            className="h-11 shrink-0 rounded-lg border border-white/15 bg-[#191F2B] px-3 text-sm font-medium text-cyan-200"
          >
            {unit}
          </button>
        </div>
        <p className="mt-2 text-xs leading-snug text-slate-400">As it sits in the front photo: width is left to right, depth is front to back.</p>
        <div className="mt-2 flex gap-2">
          <button type="submit" disabled={!complete} className="min-h-[44px] flex-1 rounded-lg bg-cyan-400 text-sm font-semibold text-slate-950 disabled:opacity-40">
            Use this size
          </button>
          <button type="button" onClick={() => setMode('closed')} className={chip}>
            Cancel
          </button>
        </div>
      </form>
    );
  }

  if (mode === 'looking') {
    return (
      <div className="mt-2 flex items-center gap-2" role="status">
        <span className="flex min-h-[44px] flex-1 animate-pulse items-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-400/10 px-3 text-[13px] text-cyan-100">
          <Search className="h-4 w-4 shrink-0" aria-hidden="true" />
          Finding the item and its size
        </span>
        <button
          type="button"
          onClick={() => {
            request.current?.abort();
            setMode('closed');
          }}
          className={chip}
        >
          Stop
        </button>
      </div>
    );
  }

  if (value) {
    const guess = found?.basis === 'estimated';
    return (
      <div className="mt-2 rounded-xl border border-cyan-400/35 bg-[#0F1A22] px-3 py-2">
        <div className="flex items-center gap-2">
          <Ruler className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
          <button type="button" disabled={disabled} onClick={() => edit(value)} className="min-h-[44px] min-w-0 flex-1 text-left">
            {value.name && <span className="block truncate text-[13px] font-medium text-slate-50">{value.name}</span>}
            <span className="block text-[13px] tabular-nums text-cyan-200">
              {sizeText(value, unit)}
              <span className="ml-2 text-slate-400">{guess ? 'Gemini’s estimate. Tap to correct' : 'Tap to change'}</span>
            </span>
          </button>
          <button
            type="button"
            disabled={disabled}
            aria-label="Remove size"
            onClick={() => {
              setFound(null);
              onChange(null);
            }}
            className="flex h-11 w-11 shrink-0 items-center justify-center text-slate-300"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        {found && found.sources.length > 0 && (
          <div className="truncate pb-1 text-xs text-slate-400">
            From{' '}
            {found.sources.slice(0, 2).map((s, i) => (
              <React.Fragment key={s.url}>
                {i > 0 && ', '}
                <a href={s.url} target="_blank" rel="noreferrer" className="text-slate-200 underline underline-offset-2">
                  {s.title}
                </a>
              </React.Fragment>
            ))}
          </div>
        )}
        {guess && value.name && (
          <p className="pb-1.5 text-xs leading-snug text-slate-400">
            {found?.searchRefused ? "Your Gemini plan didn't allow a search, so this is a guess. " : ''}
            <a
              href={`https://www.google.com/search?q=${encodeURIComponent(`${value.name} product dimensions inches`)}`}
              target="_blank"
              rel="noreferrer"
              className="text-cyan-200 underline underline-offset-2"
            >
              Find the exact size on Google
            </a>
            , then tap the numbers to correct them.
          </p>
        )}
        {found?.searchHtml && (
          <iframe title="Google Search suggestions" sandbox="allow-popups allow-popups-to-escape-sandbox" srcDoc={found.searchHtml} className="h-12 w-full border-0" />
        )}
      </div>
    );
  }

  return (
    <div className="mt-2">
      {problem && (
        <p className="mb-2 text-[13px] leading-snug text-amber-200" role="alert">
          {problem}
        </p>
      )}
      <div className="flex gap-2">
        <button type="button" disabled={disabled} onClick={() => void look()} className={`${chip} flex-1 justify-center`}>
          <Search className="h-4 w-4 text-cyan-300" aria-hidden="true" />
          Look up real size
        </button>
        <button type="button" disabled={disabled} onClick={() => edit(null)} className={`${chip} flex-1 justify-center`}>
          <Ruler className="h-4 w-4 text-cyan-300" aria-hidden="true" />
          Type size in
        </button>
      </div>
      <p className="mt-1.5 text-xs leading-snug text-slate-400">Optional, for exact proportions. Looking it up sends this photo to Google Gemini.</p>
    </div>
  );
};

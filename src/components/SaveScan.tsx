import React, { useEffect, useRef, useState } from 'react';
import { X } from './icons';
import { SaveFileButton } from './SaveFileButton';
import { packScan, type PictureToSave, type ScanFileInfo } from '../engine/scanFile';

interface SaveScanProps {
  /** Waits for a picture still being taken, then hands over everything captured */
  collect: () => Promise<{ pictures: PictureToSave[]; info: ScanFileInfo }>;
  onClose: () => void;
}

/**
 * Packs the pictures just taken into one file and offers it to the person. The file is made first and
 * shared on a second tap, because iPhone opens its share sheet only straight from a tap.
 */
export const SaveScan: React.FC<SaveScanProps> = ({ collect, onClose }) => {
  const [share, setShare] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const collectRef = useRef(collect);
  collectRef.current = collect;

  useEffect(() => {
    let gone = false;
    void (async () => {
      try {
        const { pictures, info } = await collectRef.current();
        const blob = await packScan(pictures, info, (s) => !gone && setShare(s), () => gone);
        if (gone) return;
        if (!blob) {
          setNote('There is nothing to save yet.');
          return;
        }
        const when = new Date();
        const two = (n: number) => String(n).padStart(2, '0');
        const name = `scan-${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())}-${two(when.getHours())}${two(when.getMinutes())}.dfscan`;
        const made = new File([blob], name, { type: blob.type });
        setFile(made);
      } catch (err) {
        console.error('Saving the scan failed:', err);
        if (!gone) setNote("Couldn't make the file. Your scan is still here, so you can try again or tap Finish.");
      }
    })();
    return () => {
      gone = true;
    };
  }, []);

  return (
    <div className="pointer-events-auto fixed inset-0 z-40 flex items-center justify-center bg-[#090B0F]/90 px-5">
      <div role="dialog" aria-label="Save scan for testing" className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5">
        <div className="text-sm font-semibold text-slate-100">Save scan for testing</div>
        <p className="mt-2 text-xs leading-relaxed text-slate-300">
          This file holds the pictures you just took. It only goes where you send it.
        </p>
        {!file && !note && (
          <>
            <div className="mt-4 h-2 overflow-hidden rounded-full bg-white/10">
              <div className="h-full rounded-full bg-cyan-400" style={{ width: `${Math.round(share * 100)}%` }} />
            </div>
            <div className="mt-2 text-xs tabular-nums text-slate-400">Making the file, {Math.round(share * 100)}%</div>
          </>
        )}
        {note && <div role="status" className="mt-3 text-xs text-slate-200">{note}</div>}
        <div className="mt-4 flex gap-2">
          {file && <SaveFileButton file={file} onNote={setNote} />}
          <button
            type="button"
            onClick={onClose}
            className="flex min-h-[46px] items-center gap-1.5 rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
            {file ? 'Close' : 'Cancel'}
          </button>
        </div>
      </div>
    </div>
  );
};

import React, { useState } from 'react';
import { X } from './icons';
import { SaveFileButton } from './SaveFileButton';

interface SaveScanProps {
  file: File;
  onClose: () => void;
}

/** Offers the finished scan, its pictures and the model made from them, as one file */
export const SaveScan: React.FC<SaveScanProps> = ({ file, onClose }) => {
  const [note, setNote] = useState<string | null>(null);
  return (
    <div className="pointer-events-auto fixed inset-0 z-50 flex items-center justify-center bg-black/72 px-5">
      <div role="dialog" aria-modal="true" aria-label="Save scan for testing" className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5">
        <div className="text-sm font-semibold text-slate-100">Save scan for testing</div>
        <p className="mt-2 text-xs leading-relaxed text-slate-300">
          One file with the pictures you took and the model made from them. It only goes where you send it.
        </p>
        {note && <div role="status" className="mt-3 text-xs text-slate-200">{note}</div>}
        <div className="mt-4 flex gap-2">
          <SaveFileButton file={file} onNote={setNote} />
          <button
            type="button"
            onClick={onClose}
            className="flex min-h-[46px] items-center gap-1.5 rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
            Close
          </button>
        </div>
      </div>
    </div>
  );
};

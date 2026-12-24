import React, { useEffect, useRef } from 'react';
import { CopyLogButton } from './CopyLogButton';
import { X } from './icons';

interface AboutBoxProps {
  version: string;
  onClose: () => void;
}

/** A few words about the app and who made it */
export const AboutBox: React.FC<AboutBoxProps> = ({ version, onClose }) => {
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 p-5" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="about-title"
        onClick={(e) => e.stopPropagation()}
        className="relative w-full max-w-xs rounded-2xl border border-white/12 bg-[#12161E] p-5 shadow-2xl"
      >
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close"
          className="absolute top-2 right-2 flex h-11 w-11 items-center justify-center rounded-lg text-slate-400 hover:bg-white/8 hover:text-white"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
        <h2 id="about-title" className="pr-10 text-base font-bold tracking-tight text-slate-50">
          DepthForge 3D
        </h2>
        <div className="mt-0.5 text-xs text-slate-400">Version {version.replace(/^v/, '')}</div>
        <p className="mt-3 text-sm leading-relaxed text-slate-200">
          Turns photos and live camera scans into 3D models you can spin around, save and 3D print.
        </p>
        <p className="mt-4 border-t border-white/8 pt-3 text-sm text-slate-300">
          Made and developed by <span className="font-semibold text-slate-50">T&amp;T Apps</span>
        </p>
        <div className="mt-4">
          <CopyLogButton />
        </div>
        <p className="mt-2 text-xs leading-relaxed text-slate-400">For finding problems. It lists what the app did and when, no pictures.</p>
      </div>
    </div>
  );
};

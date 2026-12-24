import React, { useState } from 'react';
import { logText } from '../engine/journal';

/** Copies what the app did lately, for finding problems. Also shown, for a browser that does not allow copying */
export const CopyLogButton: React.FC = () => {
  const [log, setLog] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    const text = logText();
    try {
      // An iPhone only allows this straight from the tap, so it gets the text as a promise
      await navigator.clipboard.write([new ClipboardItem({ 'text/plain': text.then((t) => new Blob([t], { type: 'text/plain' })) })]);
      setCopied(true);
    } catch {
      // Not allowed here: it can still be picked by hand below
    }
    setLog(await text);
  };

  return (
    <div>
      <button
        type="button"
        onClick={() => void copy()}
        className="flex min-h-[46px] w-full items-center justify-center rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
      >
        {copied ? 'Copied. Paste it in a message' : 'Copy app log'}
      </button>
      {log !== null && !copied && (
        <pre className="mt-2 max-h-48 overflow-auto rounded-lg bg-black/40 p-2 text-[11px] leading-snug break-words whitespace-pre-wrap text-slate-300 select-text">{log}</pre>
      )}
    </div>
  );
};

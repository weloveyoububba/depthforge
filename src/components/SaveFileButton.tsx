import React, { useEffect, useState } from 'react';
import { Download } from './icons';

interface SaveFileButtonProps {
  file: File;
  /** What the button says on a phone, where it opens the share sheet */
  shareLabel?: string;
  /** Next to a more important button */
  quiet?: boolean;
  onNote?: (text: string) => void;
}

const megabytes = (bytes: number) => `${Math.max(0.1, bytes / 1e6).toFixed(1)} MB`;

/**
 * Hands over a finished file on its own tap. Making the file takes a while, and iPhone only opens its share sheet
 * (or accepts a download) straight from a tap, not some seconds after one.
 */
export const SaveFileButton: React.FC<SaveFileButtonProps> = ({ file, shareLabel = 'Share file', quiet = false, onNote }) => {
  const [link, setLink] = useState<string | null>(null);

  useEffect(() => {
    // Without a share sheet for files, a plain download
    setLink(navigator.canShare?.({ files: [file] }) ? null : URL.createObjectURL(file));
  }, [file]);
  useEffect(() => () => void (link && URL.revokeObjectURL(link)), [link]);

  const share = async () => {
    try {
      // Files only: with a title or text as well, iPhone saves those as a second file
      await navigator.share({ files: [file] });
      onNote?.('Done.');
    } catch (err) {
      // Closing the share sheet is not a problem; anything else gets the plain download
      if (err instanceof Error && err.name === 'AbortError') return;
      onNote?.("Sharing didn't work here. Download it instead.");
      setLink(URL.createObjectURL(file));
    }
  };

  const look = `flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl px-4 text-sm whitespace-nowrap ${
    quiet ? 'border border-white/12 bg-[#191F2B] font-medium text-slate-100' : 'bg-cyan-400 font-semibold text-slate-950'
  }`;
  return link ? (
    <a href={link} download={file.name} className={look}>
      <Download className="h-4 w-4" aria-hidden="true" />
      Download ({megabytes(file.size)})
    </a>
  ) : (
    <button type="button" onClick={() => void share()} className={look}>
      {shareLabel} ({megabytes(file.size)})
    </button>
  );
};

import type { FocusMask } from './focusObject';
import type { RealSize } from './realSize';

export interface FoundItem {
  size: RealSize;
  basis: 'listed' | 'estimated';
  sources: { title: string; url: string }[];
  searchHtml?: string;
  searchRefused?: boolean;
}

/** The outlined item with a little room around it, small enough to send quickly */
export function photoOfItem(picture: CanvasImageSource & { width: number; height: number }, mask: FocusMask | null): string {
  let [x0, y0, x1, y1] = [0, 0, 1, 1];
  if (mask) {
    [x0, y0, x1, y1] = [1, 1, 0, 0];
    for (let i = 0; i < mask.data.length; i++) {
      if (!mask.data[i]) continue;
      const x = (i % mask.width) / (mask.width - 1);
      const y = ((i / mask.width) | 0) / (mask.height - 1);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
    }
    const [px, py] = [(x1 - x0) * 0.08, (y1 - y0) * 0.08];
    [x0, y0, x1, y1] = [Math.max(0, x0 - px), Math.max(0, y0 - py), Math.min(1, x1 + px), Math.min(1, y1 + py)];
  }
  const [w, h] = [(x1 - x0) * picture.width, (y1 - y0) * picture.height];
  const k = Math.min(1, 1280 / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.max(8, Math.round(w * k));
  c.height = Math.max(8, Math.round(h * k));
  c.getContext('2d')!.drawImage(picture, x0 * picture.width, y0 * picture.height, w, h, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.85);
}

/** Asks the app's server what the item is and how big it is. Throws with a message for the person. */
export async function lookUpItemSize(photo: string, signal: AbortSignal): Promise<FoundItem> {
  let res: Response;
  try {
    res = await fetch(import.meta.env.BASE_URL + 'api/item-size', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ photo }), signal });
  } catch (err) {
    if (signal.aborted) throw err;
    throw new Error("Couldn't reach the lookup. Check your connection, or type the size in.");
  }
  const isJson = (res.headers.get('content-type') ?? '').includes('application/json');
  const body = isJson ? await res.json().catch(() => null) : null;
  if (!res.ok || !body?.size) {
    const why: Record<string, string> = {
      'no-key': 'This app has no Gemini key yet. Add GEMINI_API_KEY under Secrets in AI Studio, or type the size in.',
      key: 'Gemini refused the key. Check GEMINI_API_KEY under Secrets in AI Studio, or type the size in.',
      busy: 'The Gemini limit is used up for now. Try again later, or type the size in.',
      slow: 'Gemini took too long. Try again, or type the size in.',
      unknown: "Gemini couldn't tell what this is. Type the size in instead.",
    };
    throw new Error(why[body?.code] ?? (isJson ? "The lookup didn't work this time. Type the size in instead." : "Lookup isn't available here. Type the size in instead."));
  }
  return { size: { ...body.size, name: body.name }, basis: body.basis, sources: body.sources ?? [], searchHtml: body.searchHtml, searchRefused: body.searchRefused };
}

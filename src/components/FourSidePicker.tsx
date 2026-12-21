import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowLeftRight, Camera, Check, Footprints, Images, Scan, Square, X } from './icons';
import type { StudioScene } from '../types/studio';
import { allowAiRetry, prepareAi } from '../engine/depthEngine';
import { photoOfItem } from '../engine/itemLookupClient';
import { preferredUnit, sizeText, type RealSize } from '../engine/realSize';
import { ItemSizePanel } from './ItemSizePanel';
import { drawFocusOverlay, type FocusMask } from '../engine/focusObject';
import {
  SidePhotoProblem,
  makeFromSides,
  measureRegion,
  outlineMiddle,
  outlineTap,
  sidePicture,
  type Measured,
  type SidesProgress,
} from '../engine/photoObjectFlow';
import { AROUND, MAIN, SPOTS, hintFor, mirrored, photoWarning, spotName, spotsFor } from '../engine/photoSides';
import { stayAwake } from '../engine/stayAwake';
import { SpotMap, SpotMark } from './SpotMap';

interface FourSidePickerProps {
  open: boolean;
  onDone: (scene: StudioScene, message: string) => void;
  onCancel: () => void;
}

interface Side {
  file: File;
  preview: string;
  aspect: number;
  measured: Measured | null;
  outline: FocusMask | null;
  overlay: string | null;
  taps: [number, number][];
  /** Something that will cost quality, like a part that is cut off */
  warning: string | null;
}

const TIPS = [
  [Footprints, "Walk around the item. Don't turn it"],
  [Scan, 'Keep some floor or table in the picture'],
  [Square, "Use the whole photo, don't crop it"],
] as const;
const NONE: (Side | null)[] = SPOTS.map(() => null);
const clock = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;

/** How far the building has come. The bar creeps ahead within a step, so it never looks stuck. */
const BuildProgress: React.FC<{ step: SidesProgress; onStop: () => void }> = ({ step, onStop }) => {
  const [seconds, setSeconds] = useState(0);
  const [creep, setCreep] = useState(false);
  useEffect(() => {
    const began = Date.now();
    const timer = window.setInterval(() => setSeconds(Math.round((Date.now() - began) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    setCreep(false);
    const timer = window.setTimeout(() => setCreep(true), 350);
    return () => window.clearTimeout(timer);
  }, [step]);
  const share = creep ? step.from + (step.to - step.from) * 0.95 : step.from;
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-sm text-slate-100">
        <span role="status">{step.text}</span>
        <span className="shrink-0 tabular-nums text-slate-400">{clock(seconds)}</span>
      </div>
      <div className="mt-2.5 h-2 overflow-hidden rounded-full bg-[#1C2534]" role="progressbar" aria-label="Building" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(step.from * 100)}>
        <div
          className="h-full origin-left rounded-full bg-cyan-400"
          style={{ transform: `scaleX(${Math.max(0.02, share)})`, transition: creep ? `transform ${step.seconds}s cubic-bezier(0.2, 0.6, 0.4, 1)` : 'transform 0.3s' }}
        />
      </div>
      <div className="mt-3 flex items-center justify-between gap-3">
        <p className="text-[13px] leading-snug text-slate-300">This can take a few minutes. Keep this page open.</p>
        <button type="button" onClick={onStop} className="min-h-[46px] shrink-0 rounded-xl border border-white/12 bg-[#191F2B] px-5 text-sm font-medium text-slate-100">
          Stop
        </button>
      </div>
    </div>
  );
};

/** Four photos a quarter turn apart, or eight with the corners in between: real sides all the way around. */
export const FourSidePicker: React.FC<FourSidePickerProps> = ({ open, onDone, onCancel }) => {
  const [sides, setSides] = useState<(Side | null)[]>(NONE);
  const [at, setAt] = useState(0);
  const [eight, setEight] = useState(false);
  const [step, setStep] = useState<SidesProgress | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [size, setSize] = useState<RealSize | null>(null);
  const run = useRef(0);
  const building = useRef<AbortController | null>(null);
  const single = useRef<HTMLInputElement | null>(null);
  const several = useRef<HTMLInputElement | null>(null);

  const reset = useCallback(() => {
    run.current++;
    building.current?.abort();
    setSides(NONE);
    setAt(0);
    setEight(false);
    setStep(null);
    setSize(null);
    setBusy(null);
    setProblem(null);
  }, []);
  useEffect(() => {
    if (!open) reset();
  }, [open, reset]);
  useEffect(() => () => building.current?.abort(), []);

  if (!open) return null;

  const put = (index: number, side: Side | null) => setSides((was) => was.map((s, i) => (i === index ? side : s)));
  const draw = (mask: FocusMask): string => {
    const c = document.createElement('canvas');
    drawFocusOverlay(mask, c);
    return c.toDataURL('image/png');
  };

  /** Opens each photo, puts it at its spot and outlines the item. One bad photo doesn't stop the others. */
  const look = async (files: File[], spots: number[]) => {
    const id = ++run.current;
    const before = sides;
    setProblem(null);
    const bad: { spot: number; text: string }[] = [];
    try {
      setBusy('Loading the AI');
      allowAiRetry();
      const trouble = await prepareAi((_s, _p, detail) => id === run.current && setBusy(`Loading the AI. ${detail ?? ''}`));
      if (id !== run.current) return;
      if (trouble) throw new Error(`The AI isn't available (${trouble}).`);
      if (spots.some((i) => i >= MAIN)) setEight(true);
      for (let k = 0; k < files.length; k++) {
        const index = spots[k];
        const file = files[k];
        const name = SPOTS[index].name.toLowerCase();
        setAt(index);
        setBusy(`Finding your item in the ${name} photo${files.length > 1 ? `, ${k + 1} of ${files.length}` : ''}`);
        const same = files.slice(0, k).findIndex((f) => f.name === file.name && f.size === file.size);
        const twin = same >= 0 ? spots[same] : before.findIndex((s, i) => s && !spots.includes(i) && s.file.name === file.name && s.file.size === file.size);
        if (twin >= 0) {
          bad.push({ spot: index, text: `This is the same picture as the ${SPOTS[twin].name.toLowerCase()} photo. Pick another one for the ${name}.` });
          continue;
        }
        let picture: HTMLCanvasElement | null = null;
        try {
          picture = await sidePicture(file);
          const s = document.createElement('canvas');
          const scale = Math.min(1, 1000 / Math.max(picture.width, picture.height));
          s.width = Math.round(picture.width * scale);
          s.height = Math.round(picture.height * scale);
          s.getContext('2d')!.drawImage(picture, 0, 0, s.width, s.height);
          const side: Side = {
            file,
            preview: s.toDataURL('image/jpeg', 0.85),
            aspect: picture.width / picture.height,
            measured: null,
            outline: null,
            overlay: null,
            taps: [],
            warning: null,
          };
          s.width = 0;
          if (id !== run.current) return;
          put(index, side);
          const m = await measureRegion(picture, { x: 0, y: 0, w: 1, h: 1 }, 640);
          if (id !== run.current) return;
          if (!m) throw new Error("The AI couldn't read this photo. Try taking it again.");
          const found = outlineMiddle(m);
          put(index, {
            ...side,
            // Outlining only needs the depth. With eight photos the rest adds up
            measured: { ...m, rgb: new Uint8ClampedArray(0), detail: { width: 0, height: 0, light: new Uint8Array(0) } },
            outline: found?.mask ?? null,
            overlay: found ? draw(found.mask) : null,
            taps: found ? [found.tap] : [],
            warning: found ? photoWarning(found.mask, Math.max(picture.width, picture.height), Math.min(picture.width, picture.height)) : null,
          });
        } catch (err) {
          if (id !== run.current) return;
          const text = err instanceof Error ? err.message : 'This picture could not be opened.';
          // Whatever was there before is gone from view, so don't build from a photo that can't be read
          put(index, null);
          bad.push({ spot: index, text: files.length > 1 ? `The ${name} photo: ${text}` : text });
        } finally {
          if (picture) picture.width = 0;
        }
      }
      if (bad.length > 0) {
        setAt(bad[0].spot);
        setProblem(bad[0].text);
      }
    } catch (err) {
      if (id === run.current) setProblem(err instanceof Error ? err.message : 'This photo could not be opened.');
    } finally {
      if (id === run.current) setBusy(null);
    }
  };

  const tap = (e: React.MouseEvent<HTMLElement>) => {
    const side = sides[at];
    if (busy || !side?.measured) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - box.left) / box.width;
    const y = (e.clientY - box.top) / box.height;
    const next = outlineTap(side.measured, x, y, side.outline);
    if (!next) {
      setProblem(side.outline ? "Couldn't add that part. Try another spot" : "That doesn't stand out from what's behind it. Tap the middle of the item");
      return;
    }
    setProblem(null);
    put(at, { ...side, outline: next, overlay: draw(next), taps: [...side.taps, [x, y]] });
  };

  const build = async () => {
    const photos = sides.flatMap((s, i) => (s?.outline && order.includes(i) ? [{ file: s.file, outline: s.outline, taps: s.taps, turn: SPOTS[i].turn }] : []));
    if (!ready) return;
    const id = ++run.current;
    const stop = new AbortController();
    building.current = stop;
    const sleep = stayAwake();
    setProblem(null);
    setBusy('Getting started');
    setStep({ text: 'Getting started', from: 0, to: 0.02, seconds: 3 });
    try {
      const made = await makeFromSides(photos, size?.name ?? 'Photo object', (now) => id === run.current && setStep(now), size, stop.signal);
      if (id !== run.current) return;
      if (!made) throw new Error("These photos don't add up to one shape. Check that they are in order, going around to the right.");
      const left = made.leftOut.length > 0 ? ` I left out ${made.leftOut.length > 1 ? 'these photos, which' : 'one photo, which'} didn't work: ${made.leftOut.join(', ')}.` : '';
      onDone(
        made.scene,
        (made.misfit > 0.02
          ? `Built from ${made.photos} photos, but they only roughly fit together. Check the order, and keep the same height and distance for each one.`
          : `Built from ${made.photos} photos, with real sides all the way around.${
              size ? (made.sizeFits ? ` True to size: ${sizeText(size, preferredUnit())}.` : " The size didn't match what the photos show, so I kept the photos' shape.") : ''
            }${made.turned ? ' You went around to the left, so I swapped the sides.' : ''}`) + left + (made.lighter ? ` The full-detail build stopped early (${made.lighter}), so this one has a bit less detail.` : '')
      );
    } catch (err) {
      if (id === run.current) {
        if (err instanceof SidePhotoProblem) setAt(SPOTS.findIndex((s) => s.turn === err.turn));
        setProblem(err instanceof Error ? err.message : "Couldn't build this one.");
      }
    } finally {
      sleep();
      if (id === run.current) {
        setBusy(null);
        setStep(null);
      }
    }
  };

  const stopBuilding = () => {
    run.current++;
    building.current?.abort();
    setBusy(null);
    setStep(null);
  };

  const frontPhoto = async (): Promise<string | null> => {
    const front = sides[0];
    if (!front) return null;
    const picture = await sidePicture(front.file);
    const photo = photoOfItem(picture, front.outline);
    picture.width = 0;
    return photo;
  };

  const order = eight ? AROUND : AROUND.filter((i) => i < MAIN);
  const side = sides[at];
  const filled = order.filter((i) => sides[i]).length;
  const ready = sides.slice(0, MAIN).every((s) => s?.outline);
  const corner = at >= MAIN;
  // The next one to take, going on around from here
  const onward = [...order.slice(order.indexOf(at) + 1), ...order.slice(0, order.indexOf(at))];
  const nextEmpty = onward.find((i) => !sides[i]) ?? -1;
  const nextOpen = nextEmpty >= 0 ? nextEmpty : (onward.find((i) => !sides[i]?.outline) ?? -1);
  const complete = order.every((i) => sides[i]?.outline);
  const unclear = eight ? sides.findIndex((s, i) => i >= MAIN && s && !s.outline) : -1;
  const note =
    busy ??
    problem ??
    (!side
      ? hintFor(at, eight)
      : side.outline
        ? (side.warning ?? 'All of it outlined? Tap any part that is missing')
        : 'Tap the middle of your item');
  const careful = !busy && Boolean(problem || (side?.outline && side.warning));
  const tile = (i: number) => (
    <button
      key={SPOTS[i].turn}
      type="button"
      disabled={Boolean(busy)}
      onClick={() => {
        setAt(i);
        setProblem(null);
      }}
      aria-pressed={i === at}
      aria-label={`${SPOTS[i].name}${sides[i] ? (sides[i]!.outline ? ', done' : ', needs a tap') : ', empty'}`}
      className={`relative overflow-hidden rounded-lg border bg-[#131822] ${i === at ? 'border-cyan-400' : 'border-white/12'}`}
    >
      <span className={`block w-full ${eight ? 'h-11' : 'h-14'}`}>
        {sides[i] ? <img src={sides[i]!.preview} alt="" className="h-full w-full object-cover" /> : <span className="block h-full p-0.5"><SpotMark turn={SPOTS[i].turn} lit={i === at} /></span>}
      </span>
      <span className="flex items-center justify-center gap-1 py-1 text-xs font-medium whitespace-nowrap text-slate-200">
        {sides[i]?.outline && <Check className="h-3 w-3 shrink-0 text-cyan-300" aria-hidden="true" />}
        {SPOTS[i].name}
      </span>
    </button>
  );
  const quiet = 'min-h-[46px] rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100 disabled:opacity-40';
  const main = 'flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950 disabled:opacity-40';

  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-[#090B0F]" role="dialog" aria-modal="true" aria-label="Photos to 3D object">
      <input
        ref={single}
        type="file"
        accept="image/*"
        className="hidden"
        data-testid="side-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (file) void look([file], [at]);
        }}
      />
      <input
        ref={several}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        data-testid="sides-input"
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = '';
          if (files.length === 0) return;
          const spots = spotsFor(files.length, at, filled === 0);
          if (spots) void look(files, spots);
          else setProblem(`You picked ${files.length} photos. Pick 4 (front, right, back, left), or all 8 in the order you walked. You can also add them one at a time.`);
        }}
      />
      <div className="flex items-center justify-between gap-3 px-4 py-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <div className="text-sm font-semibold text-slate-100">{order.length} photos to 3D object</div>
        <button
          type="button"
          onClick={onCancel}
          aria-label="Close"
          className="flex h-11 w-11 items-center justify-center rounded-lg border border-white/12 bg-[#161B26] text-slate-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="mx-4 mb-2.5 grid grid-cols-2 gap-1 rounded-xl border border-white/12 bg-[#131822] p-1" role="radiogroup" aria-label="How many pictures">
        {[false, true].map((many) => (
          <button
            key={String(many)}
            type="button"
            role="radio"
            aria-checked={eight === many}
            disabled={Boolean(busy)}
            onClick={() => {
              if (eight === many) return;
              setEight(many);
              setProblem(null);
              if (!many && at >= MAIN) setAt(0);
            }}
            className={`min-h-[44px] rounded-lg text-sm font-semibold disabled:opacity-60 ${eight === many ? 'bg-cyan-400 text-slate-950' : 'text-slate-200'}`}
          >
            {many ? '8 pictures' : '4 pictures'}
          </button>
        ))}
      </div>
      <div className="grid grid-cols-4 gap-2 px-4 pb-2">{order.map(tile)}</div>
      <div className="flex min-h-0 flex-1 items-center justify-center px-3" style={{ containerType: 'size' }}>
        {side ? (
          <div
            data-testid="side-photo"
            onClick={tap}
            className="relative overflow-hidden rounded-xl"
            style={{ aspectRatio: String(side.aspect), width: `min(100cqw, calc(100cqh * ${side.aspect}))` }}
          >
            <img src={side.preview} alt={`${SPOTS[at].name} of your item`} className="absolute inset-0 h-full w-full" />
            {side.overlay && <img src={side.overlay} alt="Outline around the item" className="absolute inset-0 h-full w-full" />}
            {busy && <div className="absolute inset-0 animate-pulse bg-cyan-400/10" />}
          </div>
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-3">
            <SpotMap at={at} order={order} previews={sides.map((s) => s?.preview ?? null)} />
            <ul className="flex shrink-0 flex-col gap-1.5">
              {TIPS.map(([Icon, text]) => (
                <li key={text} className="flex items-center gap-2.5 text-[13px] text-slate-300">
                  <Icon className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
                  {text}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      <div className="px-4 pt-3 pb-[max(0.85rem,env(safe-area-inset-bottom))]">
        {step ? (
          <BuildProgress step={step} onStop={stopBuilding} />
        ) : (
          <>
            <div className={`min-h-[40px] text-sm leading-snug ${careful ? 'text-amber-200' : 'text-slate-200'}`} role="status">
              {note}
              {!busy && !problem && ready && unclear >= 0 && unclear !== at && (
                <span className="block text-slate-400">The {spotName(SPOTS[unclear].turn)} photo has no outline yet, so it will be left out.</span>
              )}
            </div>
            {complete && !busy && (
              <div className={corner ? 'hidden' : undefined}>
                <ItemSizePanel value={size} onChange={setSize} getPhoto={frontPhoto} />
              </div>
            )}
            <div className="mt-2 flex flex-wrap gap-2">
              {!side ? (
                <>
                  <button type="button" disabled={Boolean(busy)} onClick={() => single.current?.click()} className={ready ? `${main} basis-full` : main}>
                    <Camera className="h-4 w-4" aria-hidden="true" />
                    {SPOTS[at].name} photo
                  </button>
                  {filled === 0 && (
                    <button type="button" disabled={Boolean(busy)} onClick={() => several.current?.click()} className={`${quiet} flex items-center gap-2`}>
                      <Images className="h-4 w-4" aria-hidden="true" />
                      Pick {order.length}
                    </button>
                  )}
                  {ready && (
                    <button type="button" disabled={Boolean(busy)} onClick={() => void build()} className={`${quiet} flex-1`}>
                      Build with {order.filter((i) => sides[i]?.outline).length} now
                    </button>
                  )}
                </>
              ) : (
                <>
                  {complete ? (
                    <button type="button" disabled={Boolean(busy)} onClick={() => void build()} className={main}>
                      Build 3D object
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        disabled={Boolean(busy) || !side.outline || nextOpen < 0}
                        onClick={() => {
                          setProblem(null);
                          if (nextOpen >= 0) setAt(nextOpen);
                        }}
                        className={main}
                      >
                        Next side
                      </button>
                      {ready && (
                        <button type="button" disabled={Boolean(busy)} onClick={() => void build()} className={`${quiet} flex-1`}>
                          Build with {order.filter((i) => sides[i]?.outline).length} now
                        </button>
                      )}
                    </>
                  )}
                  <span className="h-0 basis-full" />
                  <button type="button" disabled={Boolean(busy)} onClick={() => single.current?.click()} className={quiet}>
                    Retake
                  </button>
                  {corner && (
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() => {
                        setProblem(null);
                        put(at, null);
                      }}
                      className={quiet}
                    >
                      Remove
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={Boolean(busy) || !side.outline}
                    onClick={() => {
                      setProblem(null);
                      put(at, { ...side, outline: null, overlay: null, taps: [], warning: null });
                    }}
                    className={quiet}
                  >
                    Clear
                  </button>
                  {complete && !corner && (
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() => setSides(mirrored)}
                      className={`${quiet} flex flex-1 items-center justify-center gap-2 px-2 whitespace-nowrap`}
                    >
                      <ArrowLeftRight className="h-4 w-4" aria-hidden="true" />
                      Swap left and right
                    </button>
                  )}
                </>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
